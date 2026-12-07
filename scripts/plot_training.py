"""绘制某次训练的损失曲线，默认选择最近一次含完整训练记录的实验。"""

import argparse
import csv
import json
import os
from pathlib import Path

from robot_agent.data_io import OUTPUTS

# Matplotlib 的字体缓存也明确放进 D 盘项目输出目录。
os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="实验目录；省略时使用最近完成的实验")
    args = parser.parse_args()
    if args.run:
        run = args.run
    else:
        completed = sorted((OUTPUTS / "runs").glob("bc_*/summary.json"))
        if not completed:
            parser.error("No completed training run found.")
        run = completed[-1].parent
    with (run / "metrics.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    budget_mode = config.get("training_mode") == "fixed_updates"
    epochs = [int(row["optimizer_steps"]) if budget_mode else float(row["epoch"]) for row in rows]
    train = [float(row["train_mse"]) for row in rows]
    val = [float(row["val_mse"]) for row in rows]
    episode_count = len(config["train_episodes"]) + len(config["val_episodes"])

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.plot(epochs, train, label="Training", color="#2563eb", linewidth=2)
    ax.plot(epochs, val, label="Validation", color="#ea580c", linewidth=2)
    ax.scatter([summary["best_optimizer_step"] if budget_mode else summary["best_epoch"]], [summary["best_val_mse"]],
               color="#ea580c", marker="*", s=150, zorder=5, label="Best validation")
    ax.set_yscale("log")
    ax.set_xlabel("Optimizer update (0 = before training)" if budget_mode else "Epoch (0 = before training)")
    ax.set_ylabel("Normalized action MSE (log scale)")
    ax.set_title(f"PushT behavior cloning: {episode_count}-episode training check")
    ax.grid(alpha=0.2, which="both")
    ax.legend()
    fig.savefig(run / "loss_curve.png", dpi=160)
    fig.savefig(run / "loss_curve.svg")
    plt.close(fig)
    print("Saved:", run / "loss_curve.png")


if __name__ == "__main__":
    main()
