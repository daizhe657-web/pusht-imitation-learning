import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from robot_agent.data_io import OUTPUTS
from robot_agent.history_dataset import PushTHistoryDataset
from robot_agent.policy_inputs import (HistoryObservationBuffer, checkpoint_observation_mode,
                                       make_policy, observation_config)
from robot_agent.rollout import run_episode
from scripts.train_history_experiment import main as train_experiment, verify_matched_runs


class HistoryPipelineTests(unittest.TestCase):
    def setUp(self):
        root = OUTPUTS / "test_tmp"
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=root)
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(OUTPUTS.resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.records = []
        for episode in (0, 1):
            folder = self.cache / f"episode_{episode:03d}"
            folder.mkdir()
            images = np.stack([np.full((96, 96, 3), episode * 20 + frame * 5, dtype=np.uint8) for frame in range(4)])
            states = np.array([[100 + frame * 2, 200 + frame] for frame in range(4)], dtype=np.float32)
            actions = states + np.array([20, -10], dtype=np.float32)
            for name, value in (("images", images), ("states", states), ("actions", actions)):
                np.save(folder / f"{name}.npy", value)
            self.records.append({"episode_index": episode, "length": 4, "folder": folder.name})
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"position_scale": 512, "episodes": self.records,
                                           "train_episodes": [0], "val_episodes": [1], "test_episodes": []}), encoding="utf-8")

    def test_online_inputs_match_offline_inputs_in_both_modes(self):
        images = np.load(self.cache / "episode_000/images.npy")
        states = np.load(self.cache / "episode_000/states.npy")
        for mode in ("repeat_current", "two_frame"):
            dataset = PushTHistoryDataset(root=self.cache, manifest_path=self.manifest, observation_mode=mode)
            buffer = HistoryObservationBuffer(mode)
            buffer.reset(images[0], states[0])
            for frame in range(4):
                if frame:
                    buffer.append(images[frame], states[frame])
                online_image, online_state = buffer.tensors(512)
                offline = dataset[frame]
                self.assertTrue(torch.equal(online_image[0], offline["image"]))
                self.assertTrue(torch.equal(online_state[0], offline["state"]))
                self.assertEqual(buffer.observation_steps(), offline["history_frame_indices"].tolist())

    def test_buffer_copies_observations_and_resets_between_episodes(self):
        pixels = np.zeros((96, 96, 3), dtype=np.uint8)
        state = np.array([10., 20.], dtype=np.float32)
        buffer = HistoryObservationBuffer()
        buffer.reset(pixels, state)
        pixels.fill(255); state.fill(300)
        image, position = buffer.tensors(512)
        self.assertEqual(image.max().item(), 0)
        torch.testing.assert_close(position[0, 0] * 512, torch.tensor([10., 20.]))
        buffer.append(pixels, state)
        buffer.reset(pixels, state)
        self.assertEqual(buffer.observation_steps(), [0, 0])
        self.assertEqual(buffer.tensors(512)[0].min().item(), 1)

    def test_legacy_checkpoint_defaults_and_incomplete_history_are_distinguished(self):
        self.assertEqual(checkpoint_observation_mode({"model": "ResidualBehaviorCloningPolicy"}), "single_frame")
        with self.assertRaises(ValueError):
            make_policy({"model": "HistoryResidualBehaviorCloningPolicy"})
        with self.assertRaises(ValueError):
            make_policy({**observation_config("two_frame"), "history_order": "current_to_oldest"})

    def test_paired_training_reload_and_real_environment_rollout(self):
        with contextlib.redirect_stdout(io.StringIO()):
            folder = train_experiment(["--manifest", str(self.manifest), "--probe-manifest", str(self.manifest),
                                       "--data-root", str(self.cache), "--output-dir", str(self.root / "experiment"),
                                       "--updates", "2", "--eval-every", "1", "--batch-size", "2", "--device", "cpu"])
        report = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "training_complete")
        configs = []
        for mode in ("repeat_current", "two_frame"):
            run = folder / mode
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            configs.append(config)
            training = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(training["parameters_updated"])
            self.assertEqual(training["optimizer_steps"], 2)
            # 使用 last.pt 验证真实更新过的权重可在环境运行，而非仅检查初始化 checkpoint。
            result = run_episode(checkpoint_path=run / "last.pt", seed=100, max_steps=3,
                                 output_dir=self.root / f"rollout_{mode}", save_video=False, verbose=False)
            self.assertEqual(result["observation_mode"], mode)
            with (Path(result["output_dir"]) / "trajectory.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            pairs = [[int(row["input_previous_observation_step"]), int(row["input_current_observation_step"])] for row in rows]
            self.assertEqual(pairs, [[0, 0], [1, 1], [2, 2]] if mode == "repeat_current" else [[0, 0], [0, 1], [1, 2]])
        self.assertEqual(configs[0]["initial_parameters_sha256"], configs[1]["initial_parameters_sha256"])
        self.assertEqual(configs[0]["parameters"], configs[1]["parameters"])
        changed = copy.deepcopy(configs[1]); changed["lr"] *= 2
        with self.assertRaises(ValueError):
            verify_matched_runs(configs[0], changed)


if __name__ == "__main__":
    unittest.main()
