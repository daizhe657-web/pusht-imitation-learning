import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from robot_agent.action_scaling import scale_and_clip_action
from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import action_sequence_config, make_policy, observation_config
from robot_agent.rollout import run_episode
from robot_agent.temporal_ensemble import TemporalActionEnsemble
from scripts.evaluate_temporal_ensemble import main as evaluate_experiment, read_csv, verify_trajectory


class TemporalEnsembleTests(unittest.TestCase):
    def setUp(self):
        location = OUTPUTS / 'test_tmp'
        location.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=location)
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(OUTPUTS.resolve()))
        self.addCleanup(self.temporary.cleanup)
        torch.set_num_threads(1)
        self.config = {**action_sequence_config(8), 'position_scale': 512.}
        model = make_policy(self.config)
        with torch.no_grad():
            model.action_head[-1].bias.copy_(torch.arange(1, 17) * .001)
        self.checkpoint = self.root / 'known.pt'
        torch.save({'config': self.config, 'epoch': 0, 'model_state_dict': model.state_dict()}, self.checkpoint)

    def test_only_same_execution_time_is_combined(self):
        buffer = TemporalActionEnsemble(window=3, decay=0)
        buffer.update([[1, 2], [10, 20], [100, 200]], 0)
        action, metadata = buffer.update([[30, 40], [300, 400], [3000, 4000]], 1)
        np.testing.assert_array_equal(action, [20, 30])
        self.assertEqual(metadata['ensemble_action_indices'], [1, 0])
        action, metadata = buffer.update([[500, 600], [5000, 6000], [50000, 60000]], 2)
        np.testing.assert_array_equal(action, [300, 400])
        self.assertEqual(metadata['ensemble_source_observation_steps'], [0, 1, 2])
        self.assertEqual(metadata['ensemble_action_indices'], [2, 1, 0])

    def test_oldest_weight_order_zero_coordinates_and_reset(self):
        buffer = TemporalActionEnsemble(window=2, decay=np.log(2.))
        first = np.array([[1., 2.], [0., 0.]])
        buffer.update(first, 0)
        first.fill(999)
        action, metadata = buffer.update([[30, 60], [300, 600]], 1)
        np.testing.assert_allclose(metadata['ensemble_weights'], [2/3, 1/3])
        np.testing.assert_allclose(action, [10, 20])
        _, metadata = buffer.update([[7, 8], [70, 80]], 2)
        self.assertEqual(metadata['ensemble_source_observation_steps'], [1, 2])
        buffer.reset()
        action, metadata = buffer.update([[0, 0], [1, 2]], 0)
        np.testing.assert_array_equal(action, [0, 0])
        self.assertEqual(metadata['ensemble_count'], 1)

    def test_clipping_is_after_fusing_absolute_targets(self):
        buffer = TemporalActionEnsemble(window=2, decay=0)
        buffer.update([[0, 0], [-100, 10]], 0)
        action, _ = buffer.update([[100, 20], [999, 999]], 1)
        sent, _, _ = scale_and_clip_action([300, 300], action, 1., [0, 0], [512, 512])
        np.testing.assert_array_equal(sent, [0, 15])

    def test_invalid_and_noncausal_updates_are_rejected(self):
        for window, decay in ((0, .01), (True, .01), (2, -.1), (2, float('nan')), (2, True)):
            with self.assertRaises(ValueError):
                TemporalActionEnsemble(window, decay)
        buffer = TemporalActionEnsemble(2)
        for plan, step in (([[0, 0]], 0), ([[0, 0], [float('nan'), 0]], 0), ([[0, 0], [0, 0]], 1)):
            with self.assertRaises(ValueError):
                buffer.update(plan, step)
        buffer.update([[0, 0], [0, 0]], 0)
        with self.assertRaises(ValueError):
            buffer.update([[0, 0], [0, 0]], 0)

    def test_actual_rollout_uses_original_anchors_and_causal_plan_indices(self):
        directory = self.root / 'ensemble'
        summary = run_episode(checkpoint_path=self.checkpoint, seed=100, max_steps=4, temporal_ensemble=True,
                              ensemble_window=2, ensemble_decay=.3, output_dir=directory, save_video=False, verbose=False)
        rows = read_csv(directory / 'trajectory.csv')
        self.assertEqual(summary['policy_calls'], 4)
        self.assertEqual([int(row['ensemble_count']) for row in rows], [1, 2, 2, 2])
        for time, row in enumerate(rows):
            sources = list(range(max(0, time-1), time+1))
            expected = []
            for source in sources:
                anchor = np.array([float(rows[source]['before_x']), float(rows[source]['before_y'])], dtype=np.float32) / 512
                index = time - source
                delta = np.array([2*index+1, 2*index+2], dtype=np.float32) * .001
                expected.append((anchor + delta) * 512)
            np.testing.assert_allclose(json.loads(row['ensemble_targets']), expected, rtol=0, atol=1e-4)
        verified = verify_trajectory(rows, summary, execution=1, temporal=True, window=2, decay=.3)
        self.assertEqual(verified['steps_checked'], 4)
        rows[2]['ensemble_action_indices'] = '[0, 1]'
        with self.assertRaises(ValueError):
            verify_trajectory(rows, summary, execution=1, temporal=True, window=2, decay=.3)

    def test_single_window_reproduces_first_action_and_illegal_modes_are_rejected(self):
        normal = run_episode(checkpoint_path=self.checkpoint, seed=100, max_steps=3, execution_steps=1,
                             output_dir=self.root/'normal', save_video=False, verbose=False)
        fused = run_episode(checkpoint_path=self.checkpoint, seed=100, max_steps=3, temporal_ensemble=True, ensemble_window=1,
                            output_dir=self.root/'fused', save_video=False, verbose=False)
        old, new = read_csv(self.root/'normal/trajectory.csv'), read_csv(self.root/'fused/trajectory.csv')
        for a, b in zip(old, new):
            for key in ('raw_target_x', 'raw_target_y', 'target_x', 'target_y', 'after_x', 'after_y', 'coverage'):
                self.assertEqual(a[key], b[key])
        self.assertEqual(normal['final_coverage'], fused['final_coverage'])
        for extra in ({'execution_steps': 2}, {'ensemble_window': 9}, {'policy': 'hold_position'}):
            with self.assertRaises(ValueError):
                run_episode(checkpoint_path=self.checkpoint, temporal_ensemble=True, output_dir=self.root/'invalid',
                            save_video=False, verbose=False, **extra)
        legacy_config = {**observation_config('two_frame'), 'position_scale': 512}
        legacy = self.root/'legacy.pt'
        torch.save({'config': legacy_config, 'epoch': 0, 'model_state_dict': make_policy(legacy_config).state_dict()}, legacy)
        with self.assertRaises(ValueError):
            run_episode(checkpoint_path=legacy, temporal_ensemble=True, output_dir=self.root/'invalid', save_video=False)

    def test_full_comparison_historical_replay_and_resume(self):
        reference = self.root/'reference'
        reference.mkdir()
        for cell, execution in (('sequence_execute1', 1), ('sequence_execute2', 2)):
            run_episode(checkpoint_path=self.checkpoint, seed=100, max_steps=3, execution_steps=execution,
                        output_dir=reference/'evaluation'/cell/'seed_100', save_video=False, verbose=False)
        (reference/'protocol.json').write_text(json.dumps({'max_steps': 3, 'evaluation_seeds': [100]}), encoding='utf-8')
        digest = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        (reference/'experiment.json').write_text(json.dumps({'status': 'complete', 'groups': {'sequence8': {'sha256': digest}}}), encoding='utf-8')
        baseline = self.root/'unchanged.pt'
        baseline.write_bytes(b'untouched baseline')
        with patch('scripts.evaluate_temporal_ensemble.DEFAULT_CHECKPOINT', baseline), contextlib.redirect_stdout(io.StringIO()):
            folder = evaluate_experiment(['--checkpoint', str(self.checkpoint), '--reference-experiment', str(reference),
                                          '--seeds', '100', '--max-steps', '3', '--ensemble-window', '2',
                                          '--output-dir', str(self.root/'experiment')])
            report = json.loads((folder/'experiment.json').read_text(encoding='utf-8'))
            verification = json.loads((folder/'verification.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'complete')
            self.assertFalse(report['training_performed'])
            self.assertEqual(verification['total_control_steps'], 9)
            self.assertEqual([x['max_abs_difference'] for x in verification['historical_control_checks']], [0, 0])
            before = (folder/'comparison.csv').read_bytes()
            evaluate_experiment(['--resume', str(folder)])
            self.assertEqual(before, (folder/'comparison.csv').read_bytes())
        self.assertEqual(hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(), digest)


if __name__ == '__main__':
    unittest.main()
