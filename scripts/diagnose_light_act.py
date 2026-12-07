"""Post-training diagnostics; expert-conditioned predictions are explicitly not deployment scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from robot_agent.act_model import masked_action_l1
from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import make_policy, make_policy_dataset


def diagnose_checkpoint(run):
    if not (run / 'training_summary.json').is_file():
        raise ValueError('Finish training and checkpoint selection first.')
    torch.set_num_threads(1)
    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    config = checkpoint['config']
    model = make_policy(config); model.load_state_dict(checkpoint['model_state_dict']); model.eval()
    dataset = make_policy_dataset('val', config, run / 'data_manifest.json')
    indices = np.linspace(0, len(dataset) - 1, min(128, len(dataset))).astype(int)
    samples = [dataset[int(index)] for index in indices]
    image, state, target, mask = (torch.stack([sample[name] for sample in samples]) for name in ('image', 'state', 'action_sequence', 'action_mask'))
    with torch.inference_mode():
        z0 = model(image, state)
        shuffled = model(image.flip(0), state)
        cnn = model.cnn(image.flatten(0, 1)).reshape(len(image), 2, -1)

    def coordinate_mae(prediction):
        return ((prediction[:, 0] - target[:, 0]).abs().mean(dim=0) * dataset.scale).tolist()

    training_latent = config.get('training_latent', 'sampled_posterior')
    report = {'training_latent': training_latent, 'samples': len(samples), 'validation_indices': indices.tolist(),
              'selected_update': checkpoint['optimizer_step'],
              'inference_path_parameters': sum(parameter.numel() for name, parameter in model.named_parameters()
                                               if not name.startswith('posterior_')),
              'image_shape': list(image.shape), 'image_range': [image.min().item(), image.max().item()],
              'unique_image_histories': len({sample.numpy().tobytes() for sample in image}),
              'shuffled_image_mean_absolute_pixel_difference': (image - image.flip(0)).abs().mean().item(),
              'cnn_feature_abs_max': cnn.abs().max().item(),
              'cnn_all_zero_history_fraction': (cnn.abs().amax(dim=(1, 2)) == 0).float().mean().item(),
              'cnn_shuffled_feature_mean_abs_difference': (cnn - cnn.flip(0)).abs().mean().item(),
              'zero_latent_first_action_mae_world_xy': coordinate_mae(z0),
              'zero_latent_sequence_l1': masked_action_l1(z0, target, mask).item(),
              'first_action_mean_target_offset_world': ((z0[:, 0] - state[:, -1]).norm(dim=-1).mean() * dataset.scale).item(),
              'demonstration_mean_target_offset_world': ((target[:, 0] - state[:, -1]).norm(dim=-1).mean() * dataset.scale).item(),
              'image_shuffle_first_action_change_mean_world': ((shuffled[:, 0] - z0[:, 0]).abs().mean() * dataset.scale).item(),
              'image_shuffle_first_action_change_max_world': ((shuffled[:, 0] - z0[:, 0]).abs().max() * dataset.scale).item(),
              'checkpoint_selection_changed': False, 'reserved_test_used': False,
              'interpretation_limit': 'Image shuffling measures first-action sensitivity to an input perturbation.'}
    if training_latent == 'sampled_posterior':
        with torch.inference_mode():
            mu, logvar = model.posterior(state, target, mask)
            posterior_prediction = model.predict(image, state, mu)
        report.update(expert_conditioned_posterior_mean_first_action_mae_world_xy=coordinate_mae(posterior_prediction),
                      expert_conditioned_posterior_mean_sequence_l1=masked_action_l1(posterior_prediction, target, mask).item(),
                      posterior_mean_abs=mu.abs().mean().item(), posterior_variance_mean=logvar.exp().mean().item(),
                      posterior_kl=(-.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1).mean()).item())
        report['interpretation_limit'] += ' Posterior-conditioned metrics use expert targets and serve only as a training diagnostic.'
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if not run.is_relative_to((OUTPUTS / 'act_experiments').resolve()):
        parser.error('Use a local ACT experiment.')
    report = diagnose_checkpoint(run)
    filename = 'policy_diagnostics.json' if report['training_latent'] == 'zero' else 'posterior_diagnostics.json'
    (run / filename).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"Saved diagnostics for {report['samples']} validation samples to {run / filename}")
    return report


if __name__ == '__main__':
    main()
