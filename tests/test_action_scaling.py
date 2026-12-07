"""动作缩放的坐标含义、原行为兼容性和任务指标检查。"""

import unittest

import numpy as np

from robot_agent.action_scaling import scale_and_clip_action
from scripts.evaluate_action_scales import aggregate_scale, assert_same_scene, paired_rows


class ActionScalingTests(unittest.TestCase):
    def test_scales_displacement_instead_of_absolute_coordinates(self):
        for factor, expected in [(0.7, [114, 186]), (1.0, [120, 180]), (1.5, [130, 170])]:
            action, _, clipped = scale_and_clip_action([100, 200], [120, 180], factor, [0, 0], [512, 512])
            np.testing.assert_allclose(action, expected)
            self.assertFalse(clipped)

    def test_scale_one_is_bitwise_compatible_with_original_clipping(self):
        rng = np.random.default_rng(42)
        low, high = np.array([0, 0], np.float32), np.array([512, 512], np.float32)
        for target in rng.uniform(-100, 600, size=(30, 2)).astype(np.float32):
            action, _, _ = scale_and_clip_action([100.1234567, 200.7654321], target, 1.0, low, high)
            self.assertTrue(np.array_equal(action, np.clip(target, low, high).astype(np.float32)))

    def test_zero_scale_holds_current_position(self):
        action, _, _ = scale_and_clip_action([100, 200], [500, 400], 0.0, [0, 0], [512, 512])
        np.testing.assert_array_equal(action, [100, 200])

    def test_clipping_happens_after_scaling(self):
        action, scaled, clipped = scale_and_clip_action([500, 1], [520, -1], 1.5, [0, 0], [512, 512])
        np.testing.assert_array_equal(scaled, [530, -2])
        np.testing.assert_array_equal(action, [512, 0])
        self.assertTrue(clipped)

    def test_invalid_scales_and_nonfinite_targets_are_rejected(self):
        for factor in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                scale_and_clip_action([100, 200], [120, 180], factor, [0, 0], [512, 512])
        with self.assertRaises(ValueError):
            scale_and_clip_action([100, 200], [float("nan"), 180], 1, [0, 0], [512, 512])

    def test_shorter_path_alone_is_a_tie_not_task_improvement(self):
        rows = [
            {"action_delta_scale": 1.0, "seed": 100, "final_coverage": 0.1, "coverage_gain": 0, "success": False, "pusher_path_length": 100},
            {"action_delta_scale": 0.7, "seed": 100, "final_coverage": 0.1, "coverage_gain": 0, "success": False, "pusher_path_length": 0},
        ]
        self.assertEqual(paired_rows(rows, [0.7, 1.0], [100])[0]["coverage_outcome"], "tied")

    def test_initial_image_is_checked_in_scene_pairing(self):
        control = {"initial_state": [1, 2, 3], "initial_image_sha256": "scene_a", "environment_max_steps": 300, "initial_coverage": 0.1}
        changed = {**control, "initial_image_sha256": "scene_b"}
        with self.assertRaises(ValueError):
            assert_same_scene(control, changed)

    def test_initial_coverage_roundoff_is_not_mistaken_for_a_different_scene(self):
        control = {"initial_state": [1, 2, 3], "initial_image_sha256": "scene_a", "environment_max_steps": 300, "initial_coverage": 0.1833174520837744}
        assert_same_scene(control, {**control, "initial_coverage": 0.18331745208377445})
        with self.assertRaises(ValueError):
            assert_same_scene(control, {**control, "initial_coverage": 0.184})

    def test_step_statistics_are_weighted_when_episode_lengths_differ(self):
        base = {"success": False, "initial_success": False, "final_coverage": 0.1, "coverage_gain": 0, "label": "object_static", "pusher_path_length": 0, "action_clipped_steps": 0}
        rows = [{**base, "steps": 1, "mean_requested_offset": 10, "mean_realized_step": 5}, {**base, "steps": 3, "mean_requested_offset": 2, "mean_realized_step": 1}]
        summary = aggregate_scale(rows)
        self.assertEqual(summary["mean_requested_offset"], 4)
        self.assertEqual(summary["mean_realized_step"], 2)
        self.assertEqual(summary["object_static_count"], 2)


if __name__ == "__main__":
    unittest.main()
