"""Train light ACT on the local cache, using a CVAE or fixed zero latent."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from robot_agent.act_model import act_losses, light_act_config, masked_action_l1
from robot_agent.action_sequence import masked_action_mse
from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import make_policy, make_policy_dataset
from robot_agent.rollout import timestamp
from robot_agent.training_budget import fixed_update_loader


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    totals = {'first_action_mse': 0., 'sequence_mse': 0., 'sequence_l1': 0.}
    count = 0
    for batch in loader:
        image, state, target, mask = (batch[name].to(device) for name in ('image', 'state', 'action_sequence', 'action_mask'))
        prediction = model(image, state)  # No expert action is passed to the policy at validation.
        size = len(image); count += size
        totals['first_action_mse'] += (prediction[:, 0] - target[:, 0]).square().mean().item() * size
        totals['sequence_mse'] += masked_action_mse(prediction, target, mask).item() * size
        totals['sequence_l1'] += masked_action_l1(prediction, target, mask).item() * size
    if not count:
        raise ValueError('Empty validation population.')
    return {key: value / count for key, value in totals.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/pusht/splits/nested_20_100_seed42/large_manifest.json'))
    parser.add_argument('--updates', type=int, default=16200)
    parser.add_argument('--eval-every', type=int, default=324)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--kl-weight', type=float, default=.001)
    parser.add_argument('--zero-latent', action='store_true',
                        help='Train the same policy with z=0 and masked L1 alone. Skip the posterior encoder.')
    parser.add_argument('--hidden-dim', type=int, default=128, help='Transformer feature width.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    if min(args.updates, args.eval_every, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.kl_weight) or args.kl_weight < 0:
        parser.error('Use positive budgets/lr and a finite nonnegative KL weight.')
    torch.set_num_threads(1); torch.manual_seed(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; no installation or download was attempted.')
    architecture = {**light_act_config(), 'hidden_dim': args.hidden_dim}
    if args.hidden_dim <= 0 or args.hidden_dim % architecture['nheads']:
        parser.error('hidden-dim must be positive and divisible by the number of attention heads.')
    train = make_policy_dataset('train', architecture, args.manifest)
    val = make_policy_dataset('val', architecture, args.manifest)
    for dataset in (train, val):
        for record in dataset.episodes:
            for name in ('images', 'states', 'actions'):
                if not (dataset.root / record['folder'] / f'{name}.npy').is_file():
                    raise FileNotFoundError('Local cache is incomplete; no automatic download is allowed.')
    model = make_policy(architecture).to(args.device)
    initial_parameters = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = fixed_update_loader(train, args.batch_size, args.updates, args.seed)
    validation_loader = DataLoader(val, batch_size=64, shuffle=False, num_workers=0)
    folder = (args.output_dir or OUTPUTS / 'act_experiments' / f'act_{timestamp()}').resolve()
    if not folder.is_relative_to(OUTPUTS.resolve()):
        parser.error('Save experiments under the existing D-drive project outputs.')
    folder.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    config = {**architecture, 'position_scale': train.scale, 'data_root': str(train.root),
              'train_episodes': manifest['train_episodes'], 'val_episodes': manifest['val_episodes'],
              'test_episodes_reserved': manifest.get('test_episodes', []), 'train_samples': len(train), 'val_samples': len(val),
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'optimizer': 'Adam', 'lr': args.lr, 'kl_weight': 0. if args.zero_latent else args.kl_weight, 'gradient_clip_norm': 1.,
              'optimizer_steps': args.updates, 'eval_every_updates': args.eval_every, 'batch_size': args.batch_size,
              'seed': args.seed, 'device': args.device, 'dtype': 'float32', 'torch_version': str(torch.__version__),
              'parameters': sum(p.numel() for p in model.parameters()), 'cpu_threads': 1,
              'training_latent': 'zero' if args.zero_latent else 'sampled_posterior',
              'loss': ('equal-anchor masked sequence L1' if args.zero_latent else
                       'equal-anchor masked sequence L1 + beta * sum-over-latents KL, mean over anchors'),
              'checkpoint_selection_metric': 'first_action_validation_mse_at_z_zero',
              'scope': 'Small ACT-style candidate, not an exact reproduction or a controlled Transformer-only ablation.'}
    write_json(folder / 'config.json', config); write_json(folder / 'data_manifest.json', manifest)
    write_json(folder / 'protocol.json', {'config': config, 'evaluation_seeds': list(range(100, 110)) + list(range(200, 220)),
               'max_steps': 300, 'evaluation_methods': ['replan1_z0', 'temporal_z0'], 'ensemble_window': 8, 'ensemble_decay': .01,
               'downloads_performed': False, 'local_reserved_test_evaluated': False, 'default_policy_changed': False})
    best, best_step, started = float('inf'), 0, time.perf_counter()
    interval, coordinates, history = [], 0, []
    last_mu = last_variance = None
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    fields = ['update', 'validation_first_mse', 'validation_sequence_mse', 'validation_sequence_l1',
              'training_loss', 'training_reconstruction_l1', 'training_kl', 'posterior_mean_abs', 'posterior_variance_mean',
              'valid_action_coordinates_seen', 'wall_seconds']
    print('ACT run:', folder, flush=True)
    print(f"Parameters {config['parameters']} | train {len(train)} | validation {len(val)} | updates {args.updates}", flush=True)
    with (folder / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        def evaluate_and_save(update):
            nonlocal best, best_step
            scores = validate(model, validation_loader, args.device)
            means = {name: sum(row[name] for row in interval) / len(interval)
                     if interval and name in interval[0] else None
                     for name in ('loss', 'reconstruction_l1', 'kl')}
            row = {'update': update, 'validation_first_mse': scores['first_action_mse'],
                   'validation_sequence_mse': scores['sequence_mse'], 'validation_sequence_l1': scores['sequence_l1'],
                   'training_loss': means['loss'], 'training_reconstruction_l1': means['reconstruction_l1'], 'training_kl': means['kl'],
                   'posterior_mean_abs': last_mu, 'posterior_variance_mean': last_variance,
                   'valid_action_coordinates_seen': coordinates, 'wall_seconds': time.perf_counter() - started}
            writer.writerow(row); stream.flush(); history.append(row); interval.clear()
            checkpoint = {'model_state_dict': model.state_dict(), 'config': config, 'optimizer_step': update,
                          'epoch': update * args.batch_size / len(train), 'val_mse': scores['first_action_mse']}
            if scores['first_action_mse'] < best:
                best, best_step = scores['first_action_mse'], update
                torch.save(checkpoint, folder / 'best.pt')
            if update == args.updates:
                torch.save(checkpoint, folder / 'last.pt')
            print(f"Update {update:05d}/{args.updates} | z0 val MSE {scores['first_action_mse']:.7f} | sequence L1 {scores['sequence_l1']:.5f} | train KL {means['kl']} | elapsed {row['wall_seconds']:.1f}s", flush=True)
        evaluate_and_save(0)
        for update, batch in enumerate(loader, 1):
            model.train(); optimizer.zero_grad(set_to_none=True)
            image, state, target, mask = (batch[name].to(args.device) for name in ('image', 'state', 'action_sequence', 'action_mask'))
            if args.zero_latent:
                reconstruction = masked_action_l1(model(image, state), target, mask)
                losses = {'loss': reconstruction, 'reconstruction_l1': reconstruction}
            else:
                prediction, mu, logvar = model.forward_train(image, state, target, mask)
                losses = act_losses(prediction, target, mask, mu, logvar, args.kl_weight)
                last_mu = mu.detach().abs().mean().item()
                last_variance = logvar.detach().exp().mean().item()
            if not torch.isfinite(losses['loss']):
                raise ValueError(f'Nonfinite loss at update {update}.')
            losses['loss'].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            interval.append({key: value.item() for key, value in losses.items()})
            coordinates += 2 * int(mask.sum())
            if update % args.eval_every == 0 or update == args.updates:
                evaluate_and_save(update)
    changed = any(not torch.equal(value.detach().cpu(), initial_parameters[key]) for key, value in model.state_dict().items())
    if not changed:
        raise ValueError('No parameters were updated.')
    if args.zero_latent:
        posterior_parameters = {name: value for name, value in model.state_dict().items() if name.startswith('posterior_')}
        if any(not torch.equal(value.detach().cpu(), initial_parameters[name]) for name, value in posterior_parameters.items()):
            raise ValueError('The fixed-zero training branch updated the unused posterior.')
    saved = torch.load(folder / 'best.pt', map_location=args.device, weights_only=True)
    reloaded = make_policy(saved['config']).to(args.device); reloaded.load_state_dict(saved['model_state_dict'])
    reproduced = validate(reloaded, validation_loader, args.device)['first_action_mse']
    if not math.isclose(best, reproduced, rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError('Reloaded checkpoint did not reproduce zero-latent validation.')
    summary = {'status': 'training_complete', 'parameters_updated': changed, 'best_update': best_step,
               'best_first_action_val_mse_z0': best, 'reload_val_mse': reproduced, 'initial_val_mse': history[0]['validation_first_mse'],
               'final_val_mse': history[-1]['validation_first_mse'], 'updates': args.updates, 'examples_seen': args.updates * args.batch_size,
               'valid_action_coordinates_seen': coordinates, 'wall_seconds': time.perf_counter() - started,
               'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated() / 2**20 if args.device == 'cuda' else None,
               'best_checkpoint': str(folder / 'best.pt'), 'test_evaluated': False, 'downloads_performed': False,
               'selected_policy_is_learned': best_step > 0, 'training_latent': config['training_latent']}
    write_json(folder / 'training_summary.json', summary)
    print(json.dumps(summary), flush=True)
    return folder


if __name__ == '__main__':
    main()
