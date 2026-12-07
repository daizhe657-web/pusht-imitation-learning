"""Compare matched CNN+MLP fine-tuning with and without takeover demonstrations."""

import argparse
import csv
import math

import torch
from torch.utils.data import ConcatDataset, DataLoader, default_collate

from robot_agent.action_sequence import masked_action_mse
from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.policy_inputs import make_policy, make_policy_dataset
from robot_agent.recovery_dataset import RecoveryDataset
from robot_agent.rollout import timestamp
from scripts.compare_diffusion_recovery_training import (
    BATCH_SIZE, FORK_STEP, LR, MODES, RECOVERY, RECOVERY_SLOTS, SEED, UPDATES, WARMUP, training_batches,
)
from scripts.evaluate_action_scales import write_json
from scripts.evaluate_light_act import read_json, sha
from scripts.evaluate_zero_coverage_handoff import FIRST_STEP, LAST_STEP, MIN_MOTION, STUDENT


SOURCE = OUTPUTS / 'action_sequence_experiments/sequence_20261117_130830_664464'
BASE_RUN = SOURCE / 'sequence8'
SEEDS = list(range(860, 880))
ZERO_RECOVERY = OUTPUTS / 'zero_coverage_handoff/comparison_20261120_155510_977166'
ZERO_EVALUATION_SEEDS = list(range(1000, 1040))
STRATIFIED_EVALUATION_SEEDS = list(range(1040, 1080))
SAMPLING_GROUPS = ('uniform', 'stratified')
STRATIFIED_SAMPLER_SEED = SEED + 4
FIELDS = ('image', 'state', 'action_sequence', 'action_mask')


class RecoveryActionSequences(RecoveryDataset):
    def __init__(self, source, scale, *, include_verified_prefixes=False):
        super().__init__(source, include_verified_prefixes=include_verified_prefixes)
        self.scale = scale

    def __getitem__(self, index):
        row = super().__getitem__(index)
        return {'image': row['observation.image'], 'state': row['observation.state'] / self.scale,
                'action_sequence': row['action'][1:9] / self.scale,
                'action_mask': ~row['action_is_pad'][1:9]}


def collate(rows):
    return default_collate([{field: row[field] for field in FIELDS} for row in rows])


def lr_factor(step):
    if step < WARMUP:
        return step / WARMUP
    progress = (step - WARMUP) / (UPDATES - WARMUP)
    return (1 + math.cos(math.pi * progress)) / 2


def sampling_comparison(uniform, original_count, recovery):
    zero = torch.tensor([
        bool(recovery.episodes[episode]['coverage_before_action'][step] == 0)
        for episode, step in recovery.anchors
    ], dtype=torch.bool)
    buckets = (torch.where(zero)[0], torch.where(~zero)[0])
    if RECOVERY_SLOTS != 2 or any(not len(bucket) for bucket in buckets):
        raise ValueError('Stratified sampling needs two correction slots and both coverage categories.')
    generator = torch.Generator().manual_seed(STRATIFIED_SAMPLER_SEED)
    stratified = uniform.clone()
    for slot, bucket in enumerate(buckets, start=BATCH_SIZE - RECOVERY_SLOTS):
        stratified[:, slot] = original_count + bucket[torch.randint(len(bucket), (UPDATES,), generator=generator)]
    exposure = {}
    for label, schedule in zip(SAMPLING_GROUPS, (uniform, stratified), strict=True):
        zeros_per_batch = zero[schedule[:, -RECOVERY_SLOTS:] - original_count].sum(dim=1)
        exposure[label] = {'zero_samples_drawn': int(zeros_per_batch.sum()),
                           'batches_without_zero_sample': int((zeros_per_batch == 0).sum())}
    if (not torch.equal(uniform[:, :-2], stratified[:, :-2])
            or not torch.all(zero[stratified[:, -2] - original_count])
            or torch.any(zero[stratified[:, -1] - original_count])):
        raise ValueError('The stratified schedule violates the paired batch design.')
    return stratified, exposure


def fine_tune(start, dataset, validation, batches, directory, recovery_slots, *, seed=SEED):
    torch.manual_seed(seed)
    model = make_policy(start['config'])
    model.load_state_dict(start['model_state_dict'], strict=True)
    model.to('cuda').train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    loader = DataLoader(dataset, batch_sampler=batches.tolist(), collate_fn=collate, num_workers=0,
                        generator=torch.Generator().manual_seed(seed + 2))
    directory.mkdir()
    print(f'Fine-tuning {directory.name} with {len(loader)} full batches.', flush=True)
    recent = []
    with (directory / 'training.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['update', 'training_sequence_mse', 'learning_rate'])
        for update, batch in enumerate(loader, 1):
            images, states, targets, mask = (batch[key].to('cuda') for key in FIELDS)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_action_mse(model(images, states), targets, mask)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss at update {update}.')
            loss.backward()
            optimizer.step()
            scheduler.step()
            recent.append(loss.item())
            if update % (UPDATES // 3) == 0:
                average = sum(recent) / len(recent)
                writer.writerow([update, average, optimizer.param_groups[0]['lr']])
                f.flush()
                recent.clear()
                print(f'{directory.name} | {update}/{UPDATES} | sequence MSE {average:.6f}', flush=True)
    if update != UPDATES or all(torch.equal(value.cpu(), start['model_state_dict'][key])
                               for key, value in model.named_parameters()):
        raise ValueError('Expected the full update budget and changed model weights.')
    model.eval()
    val_sum = 0.
    with torch.inference_mode():
        for batch in validation:
            images, states, targets, mask = (batch[key].to('cuda') for key in FIELDS)
            val_sum += float(masked_action_mse(model(images, states), targets, mask)) * len(images)
    val_mse = val_sum / len(validation.dataset)
    if not math.isfinite(val_mse):
        raise ValueError('Nonfinite validation loss.')
    config = {**start['config'], 'training_mode': 'recovery_fine_tune', 'optimizer_steps': UPDATES,
              'training_examples_seen': UPDATES * BATCH_SIZE, 'lr': LR, 'seed': seed,
              'recovery_slots_per_batch': recovery_slots}
    path = directory / 'last.pt'
    torch.save({'config': config, 'epoch': None, 'optimizer_step': start['optimizer_step'] + UPDATES,
                'model_state_dict': model.state_dict()}, path)
    write_json(directory / 'training_summary.json', {'updates': UPDATES, 'validation_sequence_mse': val_mse,
                                                     'checkpoint_sha256': sha(path)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--zero-coverage', action='store_true',
                       help='Use recoveries from zero overlap and evaluate on similar states in new scenes.')
    modes.add_argument('--stratified-zero', action='store_true',
                       help='Compare uniform and one-zero-per-batch recovery sampling on new scenes.')
    args = parser.parse_args(argv)
    zero_coverage = args.zero_coverage or args.stratified_zero
    if not torch.cuda.is_available():
        raise RuntimeError('Use the existing CUDA PyTorch environment.')
    torch.set_num_threads(1)
    weight, manifest = BASE_RUN / 'best.pt', BASE_RUN / 'data_manifest.json'
    recovery_source, eval_seeds = RECOVERY, SEEDS
    expected = read_json(SOURCE / 'experiment.json')['groups']['sequence8']['sha256']
    if zero_coverage:
        weight = STUDENT / 'last.pt'
        collection = read_json(ZERO_RECOVERY / 'protocol.json')
        expected = collection['input_sha256'][str(weight)]
        recovery_source, eval_seeds = ZERO_RECOVERY, ZERO_EVALUATION_SEEDS
        if args.stratified_zero:
            eval_seeds = STRATIFIED_EVALUATION_SEEDS
        if set(collection['collection_scene_ids']).intersection(eval_seeds):
            raise ValueError('Evaluation scenes overlap the zero-coverage collection.')
    inputs = {path: sha(path) for path in (weight, manifest, PROJECT / 'policy_config.json')}
    if inputs[weight] != expected:
        raise ValueError('The starting checkpoint does not match the archived experiment.')
    start = torch.load(weight, map_location='cpu', weights_only=True)
    config = start['config']
    if (config['model'], config['action_horizon'], config['supervised_action_steps'], config['position_scale']) != (
        'ActionSequenceBehaviorCloningPolicy', 8, 8, 512.0
    ):
        raise ValueError('Expected the original eight-step CNN+MLP checkpoint.')
    base = make_policy_dataset('train', config, manifest)
    correction = RecoveryActionSequences(recovery_source, config['position_scale'])
    validation = DataLoader(make_policy_dataset('val', config, manifest), batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate, generator=torch.Generator().manual_seed(SEED + 3))
    recovery_scenes = sorted({row['seed'] for row in correction.episodes})
    if set(recovery_scenes).intersection(eval_seeds):
        raise ValueError('Recovery clips and evaluation scenes overlap.')
    schedules = training_batches(base, correction)
    mixed_data = ConcatDataset([base, correction])
    groups, datasets, slots = MODES, (base, mixed_data), (0, RECOVERY_SLOTS)
    prefix = 'zero_coverage' if zero_coverage else 'comparison'
    if args.stratified_zero:
        uniform = schedules[1]
        stratified, exposure = sampling_comparison(uniform, len(base), correction)
        schedules = uniform, stratified
        groups, datasets, slots = SAMPLING_GROUPS, (mixed_data, mixed_data), (RECOVERY_SLOTS, RECOVERY_SLOTS)
        prefix = 'stratified_zero'
    folder = OUTPUTS / 'cnn_recovery_training' / f'{prefix}_{timestamp()}'
    folder.mkdir(parents=True)
    protocol = {
        'architecture': 'cnn_mlp', 'start_checkpoint': str(weight), 'start_checkpoint_sha256': inputs[weight],
        'base_manifest_sha256': inputs[manifest], 'default_policy_config_sha256': inputs[PROJECT / 'policy_config.json'],
        'updates': UPDATES, 'batch_size': BATCH_SIZE, 'recovery_slots_per_mixed_batch': RECOVERY_SLOTS,
        'shared_original_slots_per_batch': BATCH_SIZE - RECOVERY_SLOTS, 'seed': SEED, 'learning_rate': LR,
        'warmup_updates': WARMUP, 'train_anchors': len(base), 'recovery_anchors': len(correction),
        'recovery_source': str(recovery_source), 'recovery_scene_ids': recovery_scenes,
        'recovery_clips': [{'seed': row['seed'], 'sampler_seed': row['sampler_seed'], 'actions': len(row['actions']),
                            'files': {str(path): sha(path) for path in row['source_paths']}}
                           for row in correction.episodes],
        'execution_steps': 2, 'evaluation_scene_ids': eval_seeds, 'evaluation_sampler_seed': 42,
        'evaluation_max_steps': 300, 'loss_of_progress_threshold': 0.05,
        'evaluation_checkpoint': 'last update, fixed before training',
    }
    if zero_coverage:
        protocol.update(
            fork_rule='zero_after_motion', fork_step_window=[FIRST_STEP, LAST_STEP],
            block_motion_threshold_world_units_or_degrees=MIN_MOTION,
            recovery_collection_scene_ids=collection['collection_scene_ids'],
        )
    else:
        protocol['common_prefix_steps'] = FORK_STEP
    if args.stratified_zero:
        protocol.update(training_groups=groups, recovery_sampling='uniform_vs_stratified',
                        stratified_sampler_seed=STRATIFIED_SAMPLER_SEED, sampling_exposure=exposure)
    write_json(folder / 'protocol.json', protocol)
    print('CNN+MLP recovery data comparison:', folder, flush=True)
    print(f'Loaded {len(correction)} correction examples from {len(recovery_scenes)} scenes.', flush=True)
    for mode, dataset, schedule, slot_count in zip(groups, datasets, schedules, slots, strict=True):
        fine_tune(start, dataset, validation, schedule, folder / mode, slot_count)
    if any(sha(path) != original for path, original in inputs.items()):
        raise ValueError('An archived input changed during the experiment.')
    from scripts.evaluate_diffusion_recovery_training import evaluate

    evaluate(folder, protocol)
    return folder


if __name__ == '__main__':
    main()
