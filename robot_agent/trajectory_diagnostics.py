"""量化闭环轨迹末段的运动与停滞；描述现象，不推断接触或失败原因。"""

import numpy as np


def diagnose_trajectory(summary, rows, tail_window=30):
    if tail_window < 2 or len(rows) != summary["steps_executed"] or not rows:
        raise ValueError("A nonempty complete trajectory and a window of at least two steps are required.")
    if [int(row["step"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Trajectory steps must be consecutive from one.")

    def columns(*names):
        value = np.array([[float(row[name]) for name in names] for row in rows])
        if not np.isfinite(value).all():
            raise ValueError("Trajectory contains nonfinite values.")
        return value

    before = columns("before_x", "before_y")
    after = columns("after_x", "after_y")
    target = columns("target_x", "target_y")
    block = columns("block_x", "block_y", "block_angle")
    coverage = columns("coverage")[:, 0]
    if not np.allclose(before[0], summary["initial_position"], rtol=0, atol=1e-3):
        raise ValueError("Initial position does not match the trajectory.")
    if not np.allclose(before[1:], after[:-1], rtol=0, atol=1e-3):
        raise ValueError("Trajectory has discontinuous pusher positions.")
    if np.any((coverage < 0) | (coverage > 1)):
        raise ValueError("Coverage must be a fraction between zero and one.")
    if not np.isclose(coverage[-1], summary["final_coverage"], rtol=0, atol=1e-8):
        raise ValueError("Final coverage does not match the summary.")
    initial_block = np.asarray(summary["initial_block_pose"], dtype=float)
    all_block = np.concatenate([initial_block[None], block])
    all_coverage = np.r_[summary["initial_coverage"], coverage]
    displacement = after - before
    realized = np.linalg.norm(displacement, axis=1)
    requested = np.linalg.norm(target - before, axis=1)
    block_drift = np.linalg.norm(all_block[:, :2] - initial_block[:2], axis=1)
    n = min(tail_window, len(rows))
    # 包括末段第一个动作执行前的物体位置和覆盖率，共 n+1 个状态。
    tail_block = all_block[-n - 1:]
    tail_coverage = all_coverage[-n - 1:]
    tail_translation = np.linalg.norm(tail_block[:, :2] - tail_block[0, :2], axis=1)
    angles = tail_block[:, 2] - tail_block[0, 2]
    tail_rotation = np.abs(np.degrees(np.arctan2(np.sin(angles), np.cos(angles))))
    terminal_low_motion_steps = 0
    for distance in realized[::-1]:
        if distance > 1.0:
            break
        terminal_low_motion_steps += 1
    # 仅对相邻两步都超过 1 单位的移动计算转向，避免把数值微动当成抖动。
    eligible = (realized[:-1] > 1.0) & (realized[1:] > 1.0)
    dots = np.sum(displacement[:-1] * displacement[1:], axis=1)
    cosines = dots[eligible] / (realized[:-1][eligible] * realized[1:][eligible])
    near_static_tail = bool(
        len(rows) >= tail_window and realized[-n:].max() <= 1.0
        and tail_translation.max() <= 1.0 and tail_rotation.max() <= 1.0
        and np.ptp(tail_coverage) <= 0.0001
    )
    metrics = {
        "seed": summary["seed"], "policy": summary["policy"],
        "success": summary["success"], "steps": len(rows),
        "initial_coverage": float(all_coverage[0]), "final_coverage": float(coverage[-1]),
        "max_coverage": float(all_coverage.max()),
        "coverage_gain": float(coverage[-1] - all_coverage[0]),
        "tail_steps": n, "full_tail_window_available": len(rows) >= tail_window,
        "tail_mean_requested_offset": float(requested[-n:].mean()),
        "tail_mean_actual_step": float(realized[-n:].mean()),
        "tail_max_actual_step": float(realized[-n:].max()),
        "tail_block_max_translation": float(tail_translation.max()),
        "tail_block_max_rotation_degrees": float(tail_rotation.max()),
        "tail_coverage_range": float(np.ptp(tail_coverage)),
        "tail_coverage_gain": float(tail_coverage[-1] - tail_coverage[0]),
        "terminal_low_motion_steps": terminal_low_motion_steps,
        "near_static_tail": near_static_tail,
        "large_turn_pairs": int(np.sum(cosines < -0.5)),
        "eligible_turn_pairs": int(eligible.sum()),
        "large_turn_fraction": float(np.mean(cosines < -0.5)) if len(cosines) else None,
    }
    series = {"step": np.arange(1, len(rows) + 1), "requested_offset": requested,
              "actual_step": realized, "state_step": np.arange(len(rows) + 1),
              "block_drift": block_drift, "coverage": all_coverage}
    return metrics, series
