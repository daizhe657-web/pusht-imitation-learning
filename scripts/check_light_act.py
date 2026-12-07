"""Real cached-data ACT checks and a disposable GPU resource probe; offline only."""

import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from robot_agent.act_model import act_losses, light_act_config
from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import make_policy, make_policy_dataset
from robot_agent.rollout import timestamp


def main():
    torch.set_num_threads(1); torch.manual_seed(42)
    config = light_act_config()
    manifest = Path('data/pusht/splits/nested_20_100_seed42/large_manifest.json').resolve()
    dataset = make_policy_dataset('train', config, manifest)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch = next(iter(DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)))
    image, state, actions, mask = (batch[name].to(device) for name in ('image', 'state', 'action_sequence', 'action_mask'))
    model = make_policy(config).to(device)
    model.eval()
    with torch.inference_mode():
        initial = model(image, state)
        torch.testing.assert_close(initial, state[:, -1:, :].expand(-1, 8, -1), rtol=0, atol=0)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    start = time.perf_counter()
    for _ in range(8):
        model.train(); optimizer.zero_grad(set_to_none=True)
        prediction, mu, logvar = model.forward_train(image, state, actions, mask)
        losses = act_losses(prediction, actions, mask, mu, logvar, .001)
        if not torch.isfinite(losses['loss']):
            raise ValueError('Nonfinite smoke-training loss.')
        losses['loss'].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
    if device == 'cuda':
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    model.eval()
    with torch.inference_mode():
        torch.manual_seed(1); first = model(image, state)
        torch.manual_seed(999); repeated = model(image, state)
        torch.testing.assert_close(first, repeated, rtol=0, atol=0)
        self_only = model(image[:1], state[:1])
        if self_only.shape != (1, 8, 2):
            raise ValueError('Batch-one shape failed.')
        tail = dataset[dataset.episodes[0]['length'] - 1]
        targets = tail['action_sequence'][None].to(device)
        valid = tail['action_mask'][None].to(device)
        position = tail['state'][None].to(device)
        mu1, var1 = model.posterior(position, targets, valid)
        changed = targets.clone(); changed[~valid] = float('nan')
        mu2, var2 = model.posterior(position, changed, valid)
        torch.testing.assert_close(mu1, mu2, rtol=0, atol=0)
        torch.testing.assert_close(var1, var2, rtol=0, atol=0)
    report = {'passed': True, 'model': config, 'device': device, 'parameters': sum(p.numel() for p in model.parameters()),
              'image_shape': list(image.shape), 'state_shape': list(state.shape), 'prediction_shape': list(first.shape),
              'posterior_shape': list(mu.shape), 'inference_uses_zero_latent': True,
              'invalid_future_labels_ignored_by_posterior': True, 'initial_policy_holds_current_position': True,
              'disposable_training_updates': 8, 'smoke_seconds': seconds, 'seconds_per_smoke_update': seconds / 8,
              'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated() / 2**20 if device == 'cuda' else None,
              'candidate_weights_saved': False, 'downloads_performed': False}
    folder = OUTPUTS / 'act_checks' / f'check_{timestamp()}'
    folder.mkdir(parents=True)
    (folder / 'check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report)); print('Check:', folder)


if __name__ == '__main__':
    main()
