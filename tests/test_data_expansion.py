import unittest

from robot_agent.data_splits import nested_episode_split, split_manifest, validate_episode_manifest
from robot_agent.training_budget import BatchWindow, fixed_update_loader


class DataExpansionTests(unittest.TestCase):
    def test_nested_splits_preserve_old_train_and_reserve_unseen_test_episodes(self):
        old = [i for i in range(21) if i != 3]
        split = nested_episode_split(list(range(206)), old)
        self.assertEqual(len(split["large_train"]), 100)
        self.assertEqual(len(split["val"]), 20)
        self.assertEqual(len(split["test"]), 20)
        self.assertTrue(set(old).issubset(split["large_train"]))
        self.assertFalse(set(old) & set(split["test"]))
        self.assertIn(3, split["val"])
        self.assertEqual(split, nested_episode_split(list(range(206)), old))
        self.assertFalse(set(split["large_train"]) & (set(split["val"]) | set(split["test"])))

    def test_manifest_rejects_test_leakage_and_unknown_ids(self):
        inventory = {"episodes": [{"episode_index": i, "length": 10} for i in range(6)]}
        valid = split_manifest(inventory, [0, 1], [2, 3], [4, 5])
        for invalid in ({**valid, "test_episodes": [0, 5]}, {**valid, "train_episodes": [0, 99]}):
            with self.assertRaises(ValueError):
                validate_episode_manifest(invalid)

    def test_old_manifests_without_test_split_remain_supported(self):
        validate_episode_manifest({"episodes": [{"episode_index": 0, "length": 2}, {"episode_index": 3, "length": 2}], "train_episodes": [0], "val_episodes": [3]})

    def test_full_batch_budget_is_identical_for_small_and_large_datasets(self):
        for size in (3, 101):
            batches = list(fixed_update_loader(list(range(size)), batch_size=4, updates=7, seed=42))
            self.assertEqual(len(batches), 7)
            self.assertEqual(sum(len(batch) for batch in batches), 28)
            self.assertTrue(all(len(batch) == 4 for batch in batches))

    def test_batch_windows_do_not_reset_or_skip_the_iterator(self):
        iterator = iter(range(7))
        self.assertEqual(list(BatchWindow(iterator, 3)), [0, 1, 2])
        self.assertEqual(list(BatchWindow(iterator, 4)), [3, 4, 5, 6])
        with self.assertRaises(RuntimeError):
            list(BatchWindow(iterator, 1))


if __name__ == "__main__":
    unittest.main()
