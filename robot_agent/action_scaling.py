"""缩放目标相对当前位置的位移，最后使用原环境动作边界裁剪。"""

import math

import numpy as np


def scale_and_clip_action(current_position, model_target, factor, low, high):
    """返回 float32 动作、裁剪前目标、是否发生边界裁剪。factor=1 保留原路径。"""
    factor = float(factor)
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("Action delta scale must be finite and nonnegative.")
    current = np.asarray(current_position)
    target = np.asarray(model_target)
    low, high = np.asarray(low), np.asarray(high)
    if any(value.shape != (2,) or not np.isfinite(value).all() for value in (current, target, low, high)):
        raise ValueError("Positions, targets and bounds must be finite 2D vectors.")
    if np.any(low > high):
        raise ValueError("Invalid action bounds.")
    # 显式保留原始目标，避免在 1.0 组引入减法、加法的浮点舍入。
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = target.copy() if factor == 1.0 else current + factor * (target - current)
    if not np.isfinite(scaled).all():
        raise ValueError("Scaled target is not finite.")
    clipped = np.clip(scaled, low, high)
    was_clipped = bool(np.any(clipped != scaled))
    return clipped.astype(np.float32), scaled, was_clipped
