"""离线动作预测的可视化；输入为已还原到仿真坐标的数值。"""

import os
from pathlib import Path

import numpy as np

from .data_io import OUTPUTS


def plot_action_predictions(predictions, targets, baselines, *, save_path):
    """画 x/y 目标坐标及逐样本 MAE。此函数不执行推杆动作。"""
    predictions = np.asarray(predictions, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    baselines = np.asarray(baselines, dtype=np.float32)
    if targets.ndim != 2 or targets.shape[1] != 2 or len(targets) == 0:
        raise ValueError("需要非空的 [样本数, 2] 坐标列表。")
    if predictions.shape != targets.shape or baselines.shape != targets.shape:
        raise ValueError("预测、示范和基线列表必须具有相同的 [样本数, 2] 形状。")
    if not all(np.isfinite(values).all() for values in (predictions, targets, baselines)):
        raise ValueError("坐标中包含非有限数值。")

    # 包括字体缓存在内，绘图所需文件也放在 D 盘项目目录。
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    sample_indices = np.arange(len(targets))
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    for coordinate, label in enumerate(("X target coordinate", "Y target coordinate")):
        axes[coordinate].plot(sample_indices, targets[:, coordinate],
                              color="#2563eb", label="Demonstration target", linewidth=1.8)
        axes[coordinate].plot(sample_indices, predictions[:, coordinate],
                              color="#ea580c", label="Model prediction", linewidth=1.5)
        axes[coordinate].plot(sample_indices, baselines[:, coordinate],
                              color="#64748b", label="Current-position baseline",
                              linestyle="--", linewidth=1.2)
        axes[coordinate].set_ylabel(label)
        axes[coordinate].grid(alpha=0.2)
    model_mae = np.abs(predictions - targets).mean(axis=1)
    baseline_mae = np.abs(baselines - targets).mean(axis=1)
    axes[2].plot(sample_indices, model_mae, color="#ea580c", label="Model error")
    axes[2].plot(sample_indices, baseline_mae, color="#64748b",
                 linestyle="--", label="Baseline error")
    axes[2].set_ylabel("Mean absolute error (X and Y)")
    axes[2].set_xlabel("Sample index (dataset order)")
    axes[2].grid(alpha=0.2)
    axes[0].legend(loc="best")
    axes[2].legend(loc="best")
    fig.suptitle("Offline action prediction: model vs demonstration")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(save_path, dpi=150)
    finally:
        plt.close(fig)
    return save_path


def plot_simulation_step(before, after, action, *, save_path):
    """画一次实际仿真动作执行前后的画面；action 是仿真坐标。"""
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    action = np.asarray(action, dtype=np.float32)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("action 必须是有限的二维目标坐标。")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, observation, title in zip(axes, (before, after), ("Before one step", "After one step")):
        if observation["pixels"].shape != (96, 96, 3):
            raise ValueError("仿真图片必须与训练输入一致，为 96x96 RGB。")
        ax.imshow(observation["pixels"], extent=[0, 512, 512, 0])
        position = observation["agent_pos"]
        ax.scatter(position[0], position[1], color="#2563eb", s=40,
                   label="Observed pusher position", zorder=3)
        ax.scatter(action[0], action[1], color="#ea580c", marker="*", s=100,
                   label="Model action target", zorder=4)
        ax.set_title(title)
        ax.set_xlabel("World X")
        ax.set_ylabel("World Y")
        ax.set_xlim(0, 512)
        ax.set_ylim(512, 0)
        ax.set_aspect("equal")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("One actual simulator step (no demonstration target)")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(save_path, dpi=150)
    finally:
        plt.close(fig)
    return save_path
