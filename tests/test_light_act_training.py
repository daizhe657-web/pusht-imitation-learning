"""Validation must use z=0; a real tiny cache tests train/save/reload and reserved-data isolation."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.act_model import LightACTPolicy
from scripts.train_light_act import main as train_act, validate


class ZeroPriorPolicy(nn.Module):
    def forward(self, image, state):
        return torch.zeros(len(image), 8, 2)
    def forward_train(self, *args):
        raise AssertionError('Validation must not consume expert targets or posterior latents.')


class LightACTTrainingTests(unittest.TestCase):
    def test_validation_uses_zero_prior_and_equal_anchor_masks(self):
        samples = []
        for amount, count in ((1., 8), (3., 1)):
            targets = torch.full((8, 2), amount)
            targets[count:] = float('nan')
            samples.append({'image': torch.zeros(2, 3, 96, 96), 'state': torch.zeros(2, 2),
                            'action_sequence': targets, 'action_mask': torch.arange(8) < count})
        result = validate(ZeroPriorPolicy(), DataLoader(samples, batch_size=2), 'cpu')
        self.assertAlmostEqual(result['first_action_mse'], 5.)
        self.assertAlmostEqual(result['sequence_mse'], 5.)
        self.assertAlmostEqual(result['sequence_l1'], 2.)

    def test_real_training_and_reload_do_not_read_reserved_episode(self):
        base = (OUTPUTS / 'test_tmp').resolve(); base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='act_train_', dir=base)
        root = Path(temporary.name).resolve()
        self.assertTrue(root.is_relative_to(base)); self.addCleanup(temporary.cleanup)
        cache = root / 'cache'; cache.mkdir()
        records = []
        for episode in range(3):
            records.append({'episode_index': episode, 'length': 2, 'folder': f'episode_{episode:03d}'})
            if episode == 2:
                continue  # Any attempt to load the reserved test episode will fail.
            directory = cache / records[-1]['folder']; directory.mkdir()
            states = np.array([[100., 200.], [101., 201.]], dtype=np.float32)
            np.save(directory / 'states.npy', states)
            np.save(directory / 'actions.npy', states + np.array([8., -4.], dtype=np.float32))
            np.save(directory / 'images.npy', np.zeros((2, 96, 96, 3), dtype=np.uint8))
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps({'position_scale': 512., 'episodes': records,
                            'train_episodes': [0], 'val_episodes': [1], 'test_episodes': [2]}), encoding='utf-8')
        # The standard dataset accepts an explicit cache root; encode it via the current data default for this fixture.
        from robot_agent import dataset
        with patch.object(dataset, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()):
            run = train_act(['--manifest', str(manifest), '--updates', '2', '--eval-every', '2', '--batch-size', '2',
                             '--device', 'cpu', '--output-dir', str(root / 'trained')])
        summary = json.loads((run / 'training_summary.json').read_text(encoding='utf-8'))
        self.assertTrue(summary['parameters_updated'])
        self.assertFalse(summary['test_evaluated'])
        self.assertEqual(summary['updates'], 2)
        self.assertTrue((run / 'best.pt').is_file())
        self.assertTrue((run / 'last.pt').is_file())
        self.assertAlmostEqual(summary['reload_val_mse'], summary['best_first_action_val_mse_z0'], places=7)

        with patch.object(dataset, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(LightACTPolicy, 'posterior', side_effect=AssertionError('Fixed-zero training read the posterior')):
            zero_run = train_act(['--manifest', str(manifest), '--updates', '2', '--eval-every', '2', '--batch-size', '2',
                                  '--device', 'cpu', '--zero-latent', '--output-dir', str(root / 'trained_zero')])
        zero_config = json.loads((zero_run / 'config.json').read_text(encoding='utf-8'))
        self.assertEqual(zero_config['training_latent'], 'zero')
        with (zero_run / 'metrics.csv').open(newline='', encoding='utf-8') as stream:
            initial, last = list(csv.DictReader(stream))
        self.assertEqual(last['training_kl'], '')
        self.assertEqual(last['training_loss'], last['training_reconstruction_l1'])
        self.assertNotEqual(initial['validation_first_mse'], last['validation_first_mse'])


if __name__ == '__main__':
    unittest.main()
