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

from robot_agent.action_sequence import ActionPlanBuffer, ActionSequenceDataset, first_action, masked_action_mse
from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import action_sequence_config, make_policy
from robot_agent.rollout import run_episode
from scripts.run_action_sequence_experiment import main as run_experiment


class ActionSequenceTests(unittest.TestCase):
    def setUp(self):
        location = OUTPUTS / "test_tmp"
        location.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=location)
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(OUTPUTS.resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        records = []
        for episode, length in enumerate((6, 4, 3, 1)):
            folder = self.cache / f"episode_{episode:03d}"
            records.append({"episode_index": episode, "length": length, "folder": folder.name})
            if episode == 3:
                continue
            folder.mkdir()
            images = np.stack([np.full((96, 96, 3), episode * 20 + frame, dtype=np.uint8) for frame in range(length)])
            states = np.array([[100 + frame, 200 + frame] for frame in range(length)], dtype=np.float32)
            actions = np.array([[200 + episode * 50 + frame, 100 + frame] for frame in range(length)], dtype=np.float32)
            for name, value in (("images", images), ("states", states), ("actions", actions)):
                np.save(folder / f"{name}.npy", value)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"position_scale": 512, "episodes": records,
                                           "train_episodes": [0, 1], "val_episodes": [2], "test_episodes": [3]}), encoding="utf-8")

    def dataset(self, supervised=8):
        return ActionSequenceDataset(root=self.cache, manifest_path=self.manifest, supervised_action_steps=supervised)

    def test_future_labels_never_cross_episode_and_history_is_causal(self):
        dataset = self.dataset()
        sample = dataset[5]
        self.assertEqual(sample["history_frame_indices"].tolist(), [4, 5])
        self.assertEqual(sample["action_frame_indices"].tolist(), [5] + [-1] * 7)
        self.assertEqual(sample["action_mask"].tolist(), [True] + [False] * 7)
        torch.testing.assert_close(sample["action_sequence"][0] * 512, torch.tensor([205., 105.]))
        self.assertEqual(torch.count_nonzero(sample["action_sequence"][1:]).item(), 0)
        next_episode = dataset[6]
        self.assertEqual(next_episode["episode_index"], 1)
        self.assertEqual(next_episode["history_frame_indices"].tolist(), [0, 0])
        self.assertEqual(next_episode["action_frame_indices"].tolist(), [0, 1, 2, 3] + [-1] * 4)

    def test_single_supervision_only_uses_the_current_action(self):
        sample = self.dataset(supervised=1)[0]
        self.assertEqual(sample["action_mask"].tolist(), [True] + [False] * 7)
        self.assertTrue(torch.equal(sample["action_sequence"][0], sample["action"]))
        self.assertEqual(len(self.dataset()), 10)

    def test_masked_loss_ignores_missing_targets_and_weights_anchors_equally(self):
        prediction = torch.zeros(2, 3, 2, requires_grad=True)
        target = torch.tensor([[[1., 1.], [1., 1.], [1., 1.]], [[3., 3.], [float("nan"), 999.], [999., 999.]]])
        mask = torch.tensor([[True, True, True], [True, False, False]])
        loss = masked_action_mse(prediction, target, mask)
        self.assertEqual(loss.item(), 5)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(torch.count_nonzero(prediction.grad[1, 1:]).item(), 0)
        with self.assertRaises(ValueError):
            masked_action_mse(prediction, target, torch.zeros_like(mask))

    def test_initial_sequence_is_current_position_and_first_action_is_selected(self):
        model = make_policy(action_sequence_config(8))
        image, state = torch.zeros(2, 2, 3, 96, 96), torch.rand(2, 2, 2)
        with torch.no_grad():
            prediction = model(image, state)
        self.assertEqual(tuple(prediction.shape), (2, 8, 2))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1206368)
        self.assertTrue(torch.equal(prediction, state[:, -1:, :].expand(-1, 8, -1)))
        self.assertTrue(torch.equal(first_action(prediction), state[:, -1]))

    def test_plan_keeps_absolute_targets_and_reset_discards_leftover_actions(self):
        plan = ActionPlanBuffer(2)
        targets = np.array([[100., 200.], [110., 210.], [120., 220.]])
        plan.set_plan(targets, 7)
        targets.fill(999)
        first, info = plan.pop()
        np.testing.assert_array_equal(first, [100, 200])
        self.assertEqual(info["plan_action_index"], 0)
        second, info = plan.pop()
        np.testing.assert_array_equal(second, [110, 210])
        self.assertEqual(info["plan_start_observation_step"], 7)
        self.assertFalse(plan)
        plan.set_plan(np.zeros((8, 2)), 9); plan.reset()
        with self.assertRaises(ValueError):
            plan.pop()

    def test_actual_rollout_uses_cached_absolute_target_and_logs_plan_observation(self):
        config = {**action_sequence_config(8), "position_scale": 512}
        model = make_policy(config)
        with torch.no_grad():
            model.action_head[-1].bias.copy_(torch.arange(1, 17) * 0.001)
        checkpoint = self.root / "known_plan.pt"
        torch.save({"config": config, "epoch": 0, "model_state_dict": model.state_dict()}, checkpoint)
        result = run_episode(checkpoint_path=checkpoint, seed=100, max_steps=3, execution_steps=2,
                             output_dir=self.root / "known_rollout", save_video=False, verbose=False)
        self.assertEqual(result["policy_calls"], 2)
        with (Path(result["output_dir"]) / "trajectory.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        anchor = np.array(result["initial_position"])
        np.testing.assert_allclose([float(rows[1]["raw_target_x"]), float(rows[1]["raw_target_y"])],
                                   anchor + np.array([.003, .004]) * 512, atol=1e-4)
        self.assertEqual([int(row["plan_action_index"]) for row in rows], [0, 1, 0])
        self.assertEqual([int(row["input_current_observation_step"]) for row in rows], [0, 0, 2])
        self.assertEqual([int(row["current_observation_step"]) for row in rows], [0, 1, 2])
        single = self.root / "single.pt"
        torch.save({"config": {**action_sequence_config(1), "position_scale": 512}, "epoch": 0,
                    "model_state_dict": model.state_dict()}, single)
        with self.assertRaises(ValueError):
            run_episode(checkpoint_path=single, execution_steps=2, output_dir=self.root / "invalid", save_video=False)

    def test_complete_training_three_cells_and_resume_without_extra_simulation(self):
        baseline = self.root / "unchanged_baseline.pt"
        baseline.write_bytes(b"test-only reference for immutability")
        with patch("scripts.run_action_sequence_experiment.DEFAULT_CHECKPOINT", baseline), contextlib.redirect_stdout(io.StringIO()):
            folder = run_experiment(["--manifest", str(self.manifest), "--probe-manifest", str(self.manifest),
                                     "--data-root", str(self.cache), "--output-dir", str(self.root / "experiment"),
                                     "--updates", "2", "--eval-every", "1", "--batch-size", "2", "--device", "cpu",
                                     "--cpu-threads", "1", "--seeds", "100", "--max-steps", "3"])
            report = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["completed_episodes"], 3)
            self.assertEqual(len(report["aggregate"]), 3)
            self.assertEqual(report["groups"]["sequence8"]["checkpoint"],
                             str(folder / "sequence8/best.pt"))
            configs = [json.loads((folder / name / "config.json").read_text()) for name in ("single_step", "sequence8")]
            self.assertEqual(configs[0]["initial_parameters_sha256"], configs[1]["initial_parameters_sha256"])
            before = (folder / "comparison.csv").read_bytes()
            run_experiment(["--resume-evaluation", str(folder)])
            self.assertEqual(before, (folder / "comparison.csv").read_bytes())
        self.assertFalse((self.cache / "episode_003").exists())


if __name__ == "__main__":
    unittest.main()
