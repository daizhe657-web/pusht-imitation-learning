"""CVAE masking, zero-prior inference, gradients and actual rollout integration."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from robot_agent.act_model import act_losses, light_act_config, masked_action_l1
from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import make_policy, checkpoint_observation_mode
from robot_agent.rollout import run_episode


class LightACTTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.config = {**light_act_config(), 'hidden_dim': 32, 'latent_dim': 4, 'encoder_layers': 1,
                       'decoder_layers': 1, 'posterior_layers': 1, 'dropout': 0., 'position_scale': 512.}
        self.model = make_policy(self.config).eval()
        self.image, self.state = torch.rand(2, 2, 3, 96, 96), torch.rand(2, 2, 2)
        self.target = torch.rand(2, 8, 2)
        self.mask = torch.tensor([[True] * 8, [True] + [False] * 7])

    def test_initial_absolute_predictions_hold_current_position(self):
        with torch.no_grad():
            prediction = self.model(self.image, self.state)
        self.assertEqual(tuple(prediction.shape), (2, 8, 2))
        torch.testing.assert_close(prediction, self.state[:, -1:, :].expand(-1, 8, -1), rtol=0, atol=0)

    def test_inference_never_reads_expert_targets_or_samples_latents(self):
        torch.nn.init.normal_(self.model.action_head.weight, std=.02)
        with patch.object(self.model, 'posterior', side_effect=AssertionError('No expert inputs at inference')), torch.no_grad():
            torch.manual_seed(1); a = self.model(self.image, self.state)
            torch.manual_seed(999); b = self.model(self.image, self.state)
            zero = self.model.predict(self.image, self.state, torch.zeros(2, 4))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, zero, rtol=0, atol=0)

    def test_posterior_ignores_invalid_tail_labels(self):
        with torch.no_grad():
            mu1, lv1 = self.model.posterior(self.state, self.target, self.mask)
            changed = self.target.clone(); changed[~self.mask] = float('nan')
            mu2, lv2 = self.model.posterior(self.state, changed, self.mask)
        torch.testing.assert_close(mu1, mu2, rtol=0, atol=0)
        torch.testing.assert_close(lv1, lv2, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.model.posterior(self.state, self.target, torch.zeros_like(self.mask))

    def test_reconstruction_and_kl_are_separate_and_masked(self):
        prediction = torch.zeros(2, 3, 2, requires_grad=True)
        target = torch.tensor([[[1., 1.]] * 3, [[3., 3.], [float('nan'), 99.], [99., 99.]]])
        mask = torch.tensor([[True] * 3, [True, False, False]])
        mu = torch.tensor([[1., 0.], [1., 0.]], requires_grad=True)
        lv = torch.zeros_like(mu, requires_grad=True)
        loss = act_losses(prediction, target, mask, mu, lv, .1)
        self.assertAlmostEqual(loss['reconstruction_l1'].item(), 2.)
        self.assertAlmostEqual(loss['kl'].item(), .5)
        self.assertAlmostEqual(loss['loss'].item(), 2.05, places=5)
        loss['loss'].backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(torch.count_nonzero(prediction.grad[1, 1:]).item(), 0)

    def test_joint_training_reaches_visual_policy_and_posterior_parameters(self):
        torch.nn.init.normal_(self.model.action_head.weight, std=.02)
        prediction, mu, lv = self.model.forward_train(self.image, self.state, self.target, self.mask)
        act_losses(prediction, self.target, self.mask, mu, lv, .001)['loss'].backward()
        for parameter in (self.model.cnn[0].weight, self.model.policy_decoder.layers[0].linear1.weight,
                          self.model.posterior_statistics.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)

    def test_checkpoint_must_record_inference_latent(self):
        with self.assertRaises(ValueError):
            checkpoint_observation_mode({**self.config, 'inference_latent': 'posterior_from_expert'})

    def test_real_rollout_uses_same_time_temporal_ensemble_and_z_zero(self):
        root = (OUTPUTS / 'test_tmp').resolve(); root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='act_rollout_', dir=root)
        folder = Path(temporary.name).resolve()
        self.assertTrue(folder.is_relative_to(root)); self.addCleanup(temporary.cleanup)
        with torch.no_grad():
            self.model.action_head.bias.copy_(torch.tensor([.01, .02]))
        checkpoint = folder / 'known.pt'
        torch.save({'config': self.config, 'model_state_dict': self.model.state_dict(), 'epoch': 0}, checkpoint)
        summary = run_episode(checkpoint_path=checkpoint, seed=100, max_steps=3, temporal_ensemble=True,
                              ensemble_window=8, save_video=False, output_dir=folder / 'rollout', verbose=False)
        self.assertEqual(summary['policy_calls'], 3)
        self.assertEqual(summary['model'], 'LightACTPolicy')
        with (folder / 'rollout/trajectory.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r['ensemble_count']) for r in rows], [1, 2, 3])
        for i, row in enumerate(rows):
            self.assertEqual(json.loads(row['ensemble_action_indices']), list(range(i, -1, -1)))
            self.assertEqual(int(row['input_current_observation_step']), i)


if __name__ == '__main__':
    unittest.main()
