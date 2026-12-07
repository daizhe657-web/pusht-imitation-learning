"""Fine-tune matched PushT policies with and without successful takeover data."""

import csv
from dataclasses import replace
import math
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.local_diffusion import MODEL_NAME, PushTDiffusionDataset, make_local_policy
from robot_agent.recovery_dataset import RecoveryDataset
from robot_agent.rollout import timestamp
from scripts.evaluate_action_scales import write_json
from scripts.evaluate_light_act import read_json, sha
from scripts.train_local_diffusion import move_batch, validation_loss


BASE_RUN = OUTPUTS / 'local_diffusion/vision_transfer_20261120_132750_792302/official'
START = BASE_RUN / 'last.pt'
RECOVERY = OUTPUTS / 'diffusion_handoff/comparison_20261120_140601_877976'
UPDATES, BATCH_SIZE, RECOVERY_SLOTS = 1620, 16, 2
SEED, SAMPLER_SEED = 43, 42
MODES = ('original_only', 'with_recovery')
EVALUATION_SEEDS = list(range(840, 860))
FORK_STEP = 120
LR, WARMUP = 3e-5, 100


def training_batches(base, recovery):
    original = torch.randint(len(base), (UPDATES, BATCH_SIZE), generator=torch.Generator().manual_seed(SEED))
    mixed = original.clone()
    new = torch.randint(len(recovery), (UPDATES, RECOVERY_SLOTS), generator=torch.Generator().manual_seed(SEED + 1))
    mixed[:, -RECOVERY_SLOTS:] = new + len(base)
    if not torch.equal(original[:, :-RECOVERY_SLOTS], mixed[:, :-RECOVERY_SLOTS]):
        raise ValueError('The shared training anchors differ.')
    return original, mixed


def fine_tune(start, dataset, batches, validation, directory):
    torch.manual_seed(SEED)
    policy = make_local_policy()
    policy.load_state_dict(start['model_state_dict'], strict=True)
    policy.to('cuda').train()
    optimizer_config = replace(policy.config.get_optimizer_preset(), lr=LR)
    optimizer = optimizer_config.build(policy.get_optim_params())
    scheduler = replace(policy.config.get_scheduler_preset(), num_warmup_steps=WARMUP).build(optimizer, UPDATES)
    loader = DataLoader(dataset, batch_sampler=batches.tolist(), num_workers=0,
                        generator=torch.Generator().manual_seed(SEED + 2))
    directory.mkdir()
    print(f'Fine-tuning {directory.name} with {len(batches)} full batches.', flush=True)
    start_time = time.perf_counter()
    recent_losses = []
    with (directory / 'training.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['update', 'training_noise_mse', 'learning_rate', 'elapsed_seconds'])
        for update, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = policy(move_batch(batch, 'cuda'))['loss']
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss at update {update}.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), optimizer_config.grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            recent_losses.append(loss.item())
            if update % (UPDATES // 3) == 0:
                average = sum(recent_losses) / len(recent_losses)
                writer.writerow([update, average, optimizer.param_groups[0]['lr'], time.perf_counter() - start_time])
                stream.flush()
                recent_losses.clear()
                print(f'{directory.name} | {update}/{UPDATES} | training noise MSE {average:.5f}', flush=True)
    if update != UPDATES:
        raise ValueError(f'Only {update} of {UPDATES} updates were completed.')
    validation_mse = validation_loss(policy, validation, 'cuda', SEED + 1000)
    if not math.isfinite(validation_mse) or all(
        torch.equal(value.cpu(), start['model_state_dict'][key]) for key, value in policy.named_parameters()
    ):
        raise ValueError('Expected finite validation and changed policy weights.')
    weight = directory / 'last.pt'
    torch.save({'model': MODEL_NAME, 'update': UPDATES, 'model_state_dict': policy.state_dict()}, weight)
    result = {'updates': UPDATES, 'validation_noise_mse': validation_mse, 'checkpoint_sha256': sha(weight)}
    write_json(directory / 'training_summary.json', result)
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Use the existing CUDA diffusion environment.')
    torch.set_num_threads(1)
    source_scores = read_json(BASE_RUN.parent / 'comparison.json')['development']['official']
    source_checkpoint = next(row for row in source_scores if row['update'] == 3240)
    manifest = BASE_RUN / 'data_manifest.json'
    inputs = {path: sha(path) for path in (START, manifest, PROJECT / 'policy_config.json')}
    if inputs[START] != source_checkpoint['checkpoint_sha256']:
        raise ValueError('The starting checkpoint does not match the archived run.')
    start = torch.load(START, map_location='cpu', weights_only=True)
    if start['model'] != MODEL_NAME or start['update'] != 3240:
        raise ValueError('The run must start from the small policy used in the teacher comparison.')
    base = PushTDiffusionDataset('train', manifest)
    validation = DataLoader(PushTDiffusionDataset('val', manifest), batch_size=BATCH_SIZE, shuffle=False,
                            generator=torch.Generator().manual_seed(SEED + 3))
    recovery = RecoveryDataset(RECOVERY)
    source_seeds = {episode['seed'] for episode in recovery.episodes}
    if source_seeds.intersection(EVALUATION_SEEDS):
        raise ValueError('Evaluation scene IDs overlap the recovery training scenes.')
    limits = read_json(BASE_RUN / 'normalization.json')['action']
    low, high = np.asarray(limits['min']), np.asarray(limits['max'])
    for episode in recovery.episodes:
        if np.any((episode['actions'] < low) | (episode['actions'] > high)):
            raise ValueError('A teacher action falls outside the starting policy normalization range.')
    batches = training_batches(base, recovery)
    folder = OUTPUTS / 'diffusion_recovery_training' / f'comparison_{timestamp()}'
    folder.mkdir(parents=True)
    protocol = {
        'start_checkpoint': str(START), 'start_checkpoint_sha256': inputs[START],
        'base_manifest_sha256': inputs[manifest], 'default_policy_config_sha256': inputs[PROJECT / 'policy_config.json'],
        'updates': UPDATES, 'batch_size': BATCH_SIZE, 'recovery_slots_per_mixed_batch': RECOVERY_SLOTS,
        'shared_original_slots_per_batch': BATCH_SIZE - RECOVERY_SLOTS, 'seed': SEED,
        'learning_rate': LR, 'warmup_updates': WARMUP, 'train_anchors': len(base), 'recovery_anchors': len(recovery),
        'recovery_source': str(RECOVERY), 'recovery_scene_ids': sorted(source_seeds),
        'recovery_clips': [{'seed': episode['seed'], 'sampler_seed': episode['sampler_seed'],
                            'actions': len(episode['actions']),
                            'files': {str(path): sha(path) for path in episode['source_paths']}}
                           for episode in recovery.episodes],
        'evaluation_scene_ids': EVALUATION_SEEDS, 'evaluation_sampler_seed': SAMPLER_SEED,
        'common_prefix_steps': FORK_STEP, 'evaluation_max_steps': 300,
        'evaluation_checkpoint': 'last update, fixed before training',
        'loss_of_progress_threshold': 0.05,
    }
    write_json(folder / 'protocol.json', protocol)
    print('Recovery data comparison:', folder, flush=True)
    print(f'Loaded {len(recovery)} usable anchors in {len(recovery.episodes)} clips.', flush=True)
    for mode, dataset, schedule in zip(MODES, (base, ConcatDataset([base, recovery])), batches, strict=True):
        fine_tune(start, dataset, schedule, validation, folder / mode)
    if any(sha(path) != expected for path, expected in inputs.items()):
        raise ValueError('An archived input changed during the experiment.')
    from scripts.evaluate_diffusion_recovery_training import evaluate

    evaluate(folder, protocol)
    return folder


if __name__ == '__main__':
    main()
