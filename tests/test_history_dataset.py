import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.dataset import PushTDataset
from robot_agent.history_dataset import PushTHistoryDataset


class HistoryDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary_root = OUTPUTS / "test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        records = []
        for episode, length in enumerate((3, 2, 2, 2)):
            folder = self.root / f"episode_{episode:03d}"
            records.append({"episode_index": episode, "length": length, "folder": folder.name})
            if episode == 3:
                continue  # reserved test cache deliberately missing: no test loading is allowed.
            folder.mkdir()
            images = np.stack([np.full((96, 96, 3), episode * 20 + frame, dtype=np.uint8)
                               for frame in range(length)])
            states = np.array([[episode * 10 + frame, 100 + frame] for frame in range(length)], dtype=np.float32)
            actions = np.array([[400 + episode * 10 + frame, 300 + frame] for frame in range(length)], dtype=np.float32)
            for name, value in (("images", images), ("states", states), ("actions", actions)):
                np.save(folder / f"{name}.npy", value)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"position_scale": 512, "episodes": records,
                                           "train_episodes": [0, 2], "val_episodes": [1],
                                           "test_episodes": [3]}), encoding="utf-8")

    def dataset(self, **kwargs):
        return PushTHistoryDataset(root=self.root, manifest_path=self.manifest, **kwargs)

    def test_first_frame_repeats_only_its_own_observation(self):
        sample = self.dataset()[0]
        self.assertEqual(sample["history_frame_indices"].tolist(), [0, 0])
        self.assertTrue(torch.equal(sample["image"][0], sample["image"][1]))
        self.assertTrue(torch.equal(sample["state"][0], sample["state"][1]))

    def test_history_order_and_current_label_are_causal(self):
        sample = self.dataset()[2]
        self.assertEqual(sample["history_frame_indices"].tolist(), [1, 2])
        self.assertAlmostEqual(sample["image"][0, 0, 0, 0].item(), 1 / 255)
        self.assertAlmostEqual(sample["image"][1, 0, 0, 0].item(), 2 / 255)
        torch.testing.assert_close(sample["state"] * 512, torch.tensor([[1., 101.], [2., 102.]]))
        torch.testing.assert_close(sample["action"] * 512, torch.tensor([402., 302.]))

    def test_episode_boundary_never_borrows_previous_episode(self):
        sample = self.dataset()[3]
        self.assertEqual(sample["episode_index"], 2)
        self.assertEqual(sample["history_frame_indices"].tolist(), [0, 0])
        self.assertAlmostEqual(sample["image"][0, 0, 0, 0].item(), 40 / 255)
        torch.testing.assert_close(sample["state"] * 512, torch.tensor([[20., 100.], [20., 100.]]))

    def test_same_population_and_single_history_compatibility(self):
        original = PushTDataset(root=self.root, manifest_path=self.manifest)
        history = self.dataset(history_steps=1)
        self.assertEqual(len(original), len(history))
        for index in range(len(original)):
            self.assertTrue(torch.equal(original[index]["image"], history[index]["image"][0]))
            self.assertTrue(torch.equal(original[index]["state"], history[index]["state"][0]))
            self.assertTrue(torch.equal(original[index]["action"], history[index]["action"]))

    def test_batch_shapes_and_validation_do_not_load_reserved_test(self):
        batch = next(iter(DataLoader(self.dataset(), batch_size=4)))
        self.assertEqual(tuple(batch["image"].shape), (4, 2, 3, 96, 96))
        self.assertEqual(tuple(batch["state"].shape), (4, 2, 2))
        self.assertEqual(tuple(batch["action"].shape), (4, 2))
        validation = self.dataset(split="val")
        self.assertEqual(len(validation), 2)
        self.assertEqual(validation[0]["episode_index"], 1)
        self.assertFalse((self.root / "episode_003").exists())

    def test_invalid_history_lengths_and_indices_are_rejected(self):
        for length in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                self.dataset(history_steps=length)
        dataset = self.dataset()
        for index in (-1, len(dataset)):
            with self.assertRaises(IndexError):
                dataset[index]


if __name__ == "__main__":
    unittest.main()
