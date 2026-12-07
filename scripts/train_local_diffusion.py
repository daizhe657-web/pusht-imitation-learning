"""Train a narrow LeRobot Diffusion Policy using only the cached local data and code."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.local_diffusion import (
    MODEL_NAME, PushTDiffusionDataset, initialize_official_vision, make_local_policy, train_statistics,
)
from robot_agent.pretrained_diffusion import MODEL_DIR
from robot_agent.rollout import timestamp
from robot_agent.training_budget import fixed_update_loader
from scripts.evaluate_action_scales import write_json
from scripts.evaluate_light_act import read_json, sha
from scripts.prepare_pretrained_diffusion import MODEL_SHA256


def move_batch(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


def initial_state_hashes(policy):
    vision = hashlib.sha256()
    other = hashlib.sha256()
    for key, value in sorted(policy.state_dict().items()):
        digest = vision if key.startswith('diffusion.rgb_encoder.') else other
        digest.update(key.encode('utf-8'))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return {'vision': vision.hexdigest(), 'nonvision': other.hexdigest()}


@torch.inference_mode()
def validation_loss(policy, loader, device, seed):
    policy.eval()
    total = 0.
    count = 0
    devices = [torch.cuda.current_device()] if device == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        for batch in loader:
            size = len(batch['action'])
            total += policy(move_batch(batch, device))['loss'].item() * size
            count += size
    return total / count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--updates', type=int, default=6480)
    parser.add_argument('--eval-every', type=int, default=648)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--vision-init', choices=('random', 'official'), default='random')
    parser.add_argument('--snapshot-updates', type=int, nargs='+', default=[])
    args = parser.parse_args(argv)
    if min(args.updates, args.eval_every, args.batch_size) < 1:
        parser.error('Update counts and batch size must be positive.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('The existing CUDA environment is unavailable.')
    snapshots = set(args.snapshot_updates)
    if len(snapshots) != len(args.snapshot_updates) or any(not 1 <= update <= args.updates for update in snapshots):
        parser.error('Snapshot updates must be unique and within the training budget.')
    directory = (args.output_dir or OUTPUTS / 'local_diffusion' / f'run_{timestamp()}').resolve()
    if not directory.is_relative_to((OUTPUTS / 'local_diffusion').resolve()):
        parser.error('Save this experiment under outputs/local_diffusion on D:.')

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train = PushTDiffusionDataset('train', args.manifest)
    validation = PushTDiffusionDataset('val', args.manifest)
    if min(len(train), len(validation)) < 1:
        raise ValueError('Training and validation each need at least one valid anchor.')
    stats = train_statistics(train.history)
    policy = make_local_policy(stats)
    transferred = 0
    if args.vision_init == 'official':
        if sha(MODEL_DIR / 'model.safetensors') != MODEL_SHA256:
            raise ValueError('The cached official checkpoint checksum differs.')
        transferred = initialize_official_vision(policy)
    initial_hashes = initial_state_hashes(policy)
    policy.to(args.device)
    optimizer_config = policy.config.get_optimizer_preset()
    optimizer = optimizer_config.build(policy.get_optim_params())
    scheduler = policy.config.get_scheduler_preset().build(optimizer, args.updates)
    train_loader = fixed_update_loader(train, args.batch_size, args.updates, args.seed)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed))
    validation_seed = args.seed + 1000
    parameter_count = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = read_json(args.manifest)
    write_json(directory / 'data_manifest.json', manifest)
    protocol = {'model': MODEL_NAME, 'source_revision': '3c0a209', 'trainable_parameters': parameter_count,
                'initialization': 'random', 'vision_backbone': policy.config.vision_backbone,
                'unet_down_dims': list(policy.config.down_dims), 'diffusion_step_embed_dim': policy.config.diffusion_step_embed_dim,
                'optimizer': 'Adam', 'learning_rate': optimizer_config.lr, 'scheduler': 'cosine',
                'warmup_updates': policy.config.scheduler_warmup_steps, 'updates': args.updates, 'batch_size': args.batch_size,
                'seed': args.seed, 'device': args.device, 'eval_every': args.eval_every,
                'gradient_clip_norm': optimizer_config.grad_clip_norm, 'torch_version': str(torch.__version__),
                'validation_seed': validation_seed, 'validation_metric': 'fixed-noise epsilon MSE',
                'train_anchors': len(train), 'validation_anchors': len(validation),
                'train_episodes': len(train.history.episodes), 'validation_episodes': len(validation.history.episodes),
                'manifest_sha256': sha(args.manifest), 'action_offsets': policy.config.action_delta_indices,
                'executed_action_indices': list(range(1, 9)), 'dropped_tail_anchors_per_episode': policy.config.drop_n_last_frames,
                'normalization': 'official ImageNet RGB constants and train-only XY min/max',
                'evaluation_seeds': list(range(100, 110)) + list(range(200, 220)), 'sampler_seed': 42, 'max_steps': 300}
    protocol.update(vision_initialization=args.vision_init, initial_state_hashes=initial_hashes,
                    transferred_vision_tensors=transferred, snapshot_updates=sorted(snapshots))
    if transferred:
        protocol['initialization'] = 'official RGB encoder; random action network'
        protocol['vision_checkpoint_sha256'] = MODEL_SHA256
    write_json(directory / 'protocol.json', protocol)
    write_json(directory / 'normalization.json', {key: {name: tensor.tolist() for name, tensor in values.items()}
                                                  for key, values in stats.items()})
    print(f'Local Diffusion run: {directory} | {parameter_count:,} parameters | {len(train)} train / {len(validation)} val anchors', flush=True)

    started = time.perf_counter()
    best, best_update = math.inf, 0
    train_losses = []
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with (directory / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['update', 'train_noise_mse', 'val_noise_mse', 'learning_rate', 'elapsed_seconds'])

        def record(update):
            nonlocal best, best_update
            score = validation_loss(policy, val_loader, args.device, validation_seed)
            if not math.isfinite(score):
                raise ValueError(f'Nonfinite validation at update {update}.')
            average = sum(train_losses) / len(train_losses) if train_losses else None
            elapsed = time.perf_counter() - started
            writer.writerow([update, average, score, optimizer.param_groups[0]['lr'], elapsed])
            stream.flush()
            train_losses.clear()
            checkpoint = {'model': MODEL_NAME, 'update': update, 'val_noise_mse': score,
                          'model_state_dict': policy.state_dict()}
            if score < best:
                best, best_update = score, update
                torch.save(checkpoint, directory / 'best.pt')
            if update == args.updates:
                torch.save(checkpoint, directory / 'last.pt')
            if update in snapshots and update != args.updates:
                torch.save(checkpoint, directory / f'update_{update}.pt')
            print(f'Update {update}/{args.updates} | val noise MSE {score:.5f} | elapsed {elapsed:.1f}s', flush=True)
            return score

        initial = record(0)
        for update, batch in enumerate(train_loader, 1):
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            loss = policy(move_batch(batch, args.device))['loss']
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss at update {update}.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), optimizer_config.grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            train_losses.append(loss.item())
            if update % args.eval_every == 0 or update == args.updates or update in snapshots:
                record(update)

    checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
    policy.load_state_dict(checkpoint['model_state_dict'], strict=True)
    repeated = validation_loss(policy, val_loader, args.device, validation_seed)
    if not math.isclose(best, repeated, rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError('The reloaded checkpoint does not reproduce validation.')
    summary = {'status': 'training_complete', 'updates': args.updates, 'parameters': parameter_count,
               'initial_val_noise_mse': initial, 'best_val_noise_mse': best, 'reloaded_val_noise_mse': repeated,
               'best_update': best_update, 'best_sha256': sha(directory / 'best.pt'),
               'elapsed_seconds': time.perf_counter() - started,
               'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated() / 2**20 if args.device == 'cuda' else None}
    write_json(directory / 'training_summary.json', summary)
    print('Training summary:', summary, flush=True)
    return directory


if __name__ == '__main__':
    main()
