import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from robot_agent.data_io import OUTPUTS
from robot_agent.history_indices import history_frame_indices
from robot_agent.policy_inputs import HistoryObservationBuffer, make_policy_dataset, make_policy, observation_config
from scripts.run_history_factorial import main as run_factorial


class HistoryFactorialTests(unittest.TestCase):
    def setUp(self):
        temporary_root = OUTPUTS / "test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(OUTPUTS.resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        records = []
        for episode in (0, 1):
            folder = self.cache / f"episode_{episode:03d}"
            folder.mkdir()
            images = np.stack([np.full((96, 96, 3), episode * 20 + frame, dtype=np.uint8) for frame in range(6)])
            states = np.array([[100 + frame, 200 + frame] for frame in range(6)], dtype=np.float32)
            actions = states + np.array([20, -10], dtype=np.float32)
            for name, value in (("images", images), ("states", states), ("actions", actions)):
                np.save(folder / f"{name}.npy", value)
            records.append({"episode_index": episode, "length": 6, "folder": folder.name})
        records.append({"episode_index": 2, "length": 1, "folder": "missing_reserved_test"})
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"position_scale": 512, "episodes": records,
                                           "train_episodes": [0], "val_episodes": [1], "test_episodes": [2]}), encoding="utf-8")

    def test_two_frame_control_does_not_receive_extra_history(self):
        self.assertEqual(history_frame_indices(10, 5, "two_frame_padded5"), [9, 9, 9, 9, 10])
        self.assertEqual(history_frame_indices(10, 5, "five_frame"), [6, 7, 8, 9, 10])
        self.assertEqual(history_frame_indices(2, 5, "five_frame"), [0, 0, 0, 1, 2])
        self.assertEqual(history_frame_indices(0, 5, "five_frame"), [0] * 5)

    def test_online_offline_pairing_labels_and_reset_for_five_slots(self):
        images = np.load(self.cache / "episode_000/images.npy")
        states = np.load(self.cache / "episode_000/states.npy")
        expected_end = {"two_frame_padded5": [4, 4, 4, 4, 5], "five_frame": [1, 2, 3, 4, 5]}
        for mode in expected_end:
            config = {**observation_config(mode), "data_root": self.cache}
            dataset = make_policy_dataset("train", config, self.manifest)
            buffer = HistoryObservationBuffer(mode)
            buffer.reset(images[0], states[0])
            for frame in range(6):
                if frame:
                    buffer.append(images[frame], states[frame])
                sample = dataset[frame]
                image, state = buffer.tensors(512)
                self.assertTrue(torch.equal(image[0], sample["image"]))
                self.assertTrue(torch.equal(state[0], sample["state"]))
                torch.testing.assert_close(sample["action"] * 512, torch.tensor([120. + frame, 190. + frame]))
            self.assertEqual(buffer.observation_steps(), expected_end[mode])
            buffer.reset(images[0], states[0])
            self.assertEqual(buffer.observation_steps(), [0] * 5)
            self.assertEqual(tuple(buffer.tensors(512)[0].shape), (1, 5, 3, 96, 96))
            model = make_policy(config)
            self.assertEqual(model.encoder[0].in_channels, 15)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 1206626)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(image, state), state[:, -1]))

    def test_full_factorial_training_and_four_cell_evaluation_can_resume(self):
        destination = self.root / "factorial"
        with contextlib.redirect_stdout(io.StringIO()):
            folder = run_factorial(["--manifest", str(self.manifest), "--probe-manifest", str(self.manifest),
                                    "--data-root", str(self.cache), "--output-dir", str(destination),
                                    "--updates", "2", "--eval-every", "1", "--batch-size", "2",
                                    "--device", "cpu", "--seeds", "100", "--max-steps", "3"])
            report = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["aggregate"]), 4)
            self.assertEqual(report["completed_episodes"], 4)
            self.assertTrue(report["checkpoint_unchanged"])
            for mode, expected in (("two_frame_padded5", [1, 1, 1, 1, 2]), ("five_frame", [0, 0, 0, 1, 2])):
                path = folder / "evaluation" / f"{mode}_scale_1" / "seed_100/trajectory.csv"
                with path.open(newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(json.loads(rows[-1]["input_history_observation_steps"]), expected)
            first = (folder / "comparison.csv").read_bytes()
            run_factorial(["--resume-evaluation", str(folder)])
            self.assertEqual(first, (folder / "comparison.csv").read_bytes())
        self.assertFalse((self.cache / "missing_reserved_test").exists())


if __name__ == "__main__":
    unittest.main()
