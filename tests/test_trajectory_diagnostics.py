import unittest

from robot_agent.trajectory_diagnostics import diagnose_trajectory


def example(positions, targets=None, blocks=None, coverage=None):
    n = len(positions) - 1
    coverage = coverage if coverage is not None else [0.1] * n
    blocks = blocks if blocks is not None else [(20, 20, 0)] * n
    targets = targets if targets is not None else positions[1:]
    rows = [{"step": i + 1, "before_x": positions[i][0], "before_y": positions[i][1],
             "after_x": positions[i + 1][0], "after_y": positions[i + 1][1],
             "target_x": targets[i][0], "target_y": targets[i][1],
             "block_x": blocks[i][0], "block_y": blocks[i][1], "block_angle": blocks[i][2],
             "coverage": coverage[i]} for i in range(n)]
    summary = {"steps_executed": n, "initial_position": positions[0],
               "initial_block_pose": [20, 20, 0], "initial_coverage": 0.1,
               "final_coverage": coverage[-1], "seed": 100, "policy": "model", "success": False}
    return summary, rows


class TrajectoryDiagnosticsTests(unittest.TestCase):
    def test_requested_target_is_separate_from_actual_movement(self):
        summary, rows = example([(0, 0)] * 5, targets=[(30, 40)] * 4)
        metrics, _ = diagnose_trajectory(summary, rows, tail_window=4)
        self.assertEqual(metrics["tail_mean_requested_offset"], 50)
        self.assertEqual(metrics["tail_mean_actual_step"], 0)
        self.assertTrue(metrics["near_static_tail"])

    def test_checks_first_transition_and_not_just_final_two_states(self):
        blocks = [(25, 20, 0)] * 4
        summary, rows = example([(0, 0)] * 5, blocks=blocks)
        metrics, _ = diagnose_trajectory(summary, rows, tail_window=4)
        self.assertEqual(metrics["tail_block_max_translation"], 5)
        self.assertFalse(metrics["near_static_tail"])

    def test_large_turns_ignore_tiny_motion(self):
        summary, rows = example([(0, 0), (2, 0), (0, 0), (0.01, 0), (0, 0)])
        metrics, _ = diagnose_trajectory(summary, rows, tail_window=2)
        self.assertEqual(metrics["large_turn_pairs"], 1)
        self.assertEqual(metrics["eligible_turn_pairs"], 1)
        self.assertEqual(metrics["terminal_low_motion_steps"], 2)

    def test_short_episode_does_not_satisfy_full_window(self):
        summary, rows = example([(0, 0)] * 5)
        metrics, _ = diagnose_trajectory(summary, rows, tail_window=30)
        self.assertFalse(metrics["full_tail_window_available"])
        self.assertFalse(metrics["near_static_tail"])

    def test_rejects_missing_steps_and_discontinuous_states(self):
        summary, rows = example([(0, 0)] * 5)
        rows[2]["step"] = 9
        with self.assertRaises(ValueError):
            diagnose_trajectory(summary, rows)
        rows[2]["step"] = 3
        rows[2]["before_x"] = 9
        with self.assertRaises(ValueError):
            diagnose_trajectory(summary, rows)


if __name__ == "__main__":
    unittest.main()
