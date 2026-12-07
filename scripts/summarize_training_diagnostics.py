"""比较归档训练、视觉诊断与配对闭环结果，不调用大模型或重新训练。"""

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from robot_agent.data_io import OUTPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--evaluations", nargs="*", type=Path, default=[])
    parser.add_argument("--micro", type=Path)
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error("Provide at least two runs.")
    reports, histories = [], []
    compare_keys = ("epochs", "batch_size", "seed", "device", "model", "optimizer", "loss",
                    "train_episodes", "val_episodes", "train_samples", "val_samples",
                    "position_scale", "torch_version", "optimizer_steps")
    reference_settings = None
    reference_manifest = None
    for folder in args.runs:
        folder = folder.resolve()
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        settings = {key: config[key] for key in compare_keys}
        manifest_hash = hashlib.sha256((folder / "data_manifest.json").read_bytes()).hexdigest()
        if reference_settings is None:
            reference_settings, reference_manifest = settings, manifest_hash
        elif settings != reference_settings or manifest_hash != reference_manifest:
            raise ValueError("These runs differ in settings other than the learning rate or data manifest.")
        reports.append({"run": str(folder), "lr": config["lr"], **summary})
        with (folder / "metrics.csv").open(newline="", encoding="utf-8") as file:
            histories.append(list(csv.DictReader(file)))
    evaluations = []
    for folder in args.evaluations:
        folder = folder.resolve()
        result = json.loads((folder / "batch_summary.json").read_text(encoding="utf-8"))
        if result["status"] != "complete" or not result["paired_initial_states_verified"]:
            raise ValueError("Only completed, scene-paired evaluations can be compared.")
        if Path(result["checkpoint"]).resolve().parent not in [Path(item["run"]) for item in reports]:
            raise ValueError("Evaluation does not belong to one of these training runs.")
        evaluations.append({"folder": str(folder), "checkpoint": result["checkpoint"],
                            "seeds": result["seeds"], "max_steps": result["max_steps"],
                            "model_metrics": result["aggregate"]["model"], "episodes": result["episodes"]})
    if evaluations and any((item["seeds"], item["max_steps"]) != (evaluations[0]["seeds"], evaluations[0]["max_steps"]) for item in evaluations):
        raise ValueError("Evaluation seeds and horizons differ.")
    folder = OUTPUTS / "training_diagnostics" / datetime.now(timezone(timedelta(hours=8))).strftime("comparison_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    output = {"settings_matched_except_lr": True, "data_manifest_sha256": reference_manifest,
              "runs": reports, "evaluations": evaluations,
              "micro_diagnostic": json.loads((args.micro / "summary.json").read_text(encoding="utf-8")) if args.micro else None,
              "limitations": ["One validation trajectory; five repeatedly used pilot seeds are not an independent final test.",
                              "A nonzero encoder or shuffled-image response does not prove correct visual understanding."]}
    (folder / "comparison.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for report, history in zip(reports, histories):
        epoch = [float(row["epoch"]) for row in history]
        label = f"lr={report['lr']:g}"
        axes[0, 0].plot(epoch, [float(row["train_mse"]) for row in history], label=label)
        axes[0, 1].plot(epoch, [float(row["val_mse"]) for row in history], label=label)
        axes[1, 0].plot(epoch, [float(row["train_zero_feature_fraction"]) for row in history], label=label)
        axes[1, 1].plot(epoch, [float(row["image_dependency"]) for row in history], label=label)
    for axis in axes.flat:
        axis.set_xlabel("Epoch"); axis.grid(alpha=0.2); axis.legend()
    axes[0, 0].set(title="Training MSE", ylabel="Normalized coordinate MSE", yscale="log")
    axes[0, 1].set(title=f"Validation MSE ({len(reference_settings['val_episodes'])} episode(s))", ylabel="Normalized coordinate MSE")
    axes[1, 0].set(title="Samples with an all-zero encoder vector", ylabel="Training samples", ylim=(-0.05, 1.05))
    axes[1, 0].set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    axes[1, 1].set(title="Change images while keeping states fixed", ylabel="Mean coordinate difference (world units)")
    figure.savefig(folder / "training_diagnostics.png", dpi=160)
    plt.close(figure)
    lines = ["# 训练诊断与重训结果", "", "## 同结构、同数据、同更新次数的学习率对照", "",
             f"各组均使用 {len(reference_settings['train_episodes'])} 条训练轨迹 / {reference_settings['train_samples']} 帧、验证轨迹 {reference_settings['val_episodes']} / {reference_settings['val_samples']} 帧，seed {reference_settings['seed']}，{reference_settings['epochs']} 轮、{reference_settings['optimizer_steps']} 次参数更新。",
             "旧模型权重没有被覆盖；本轮没有扩大数据，也没有替换网络结构。", "",
             "| 学习率 | 最后训练 MSE | 最低验证 MSE | 最优轮次 | 最后全零图像特征样本占比 | 最后图片置换影响 |",
             "|---|---|---|---|---|---|"]
    for item in reports:
        diag = item["last_diagnostics"]
        lines.append(f"| {item['lr']:g} | {item['final_train_mse']:.7f} | {item['best_val_mse']:.7f} | {item['best_epoch']} | {diag['train_encoder']['zero_feature_fraction']:.0%} | {diag['image_dependency']['mean_abs_coordinate_difference']:.3f} |")
    lines.extend(["", "图片置换影响是在推杆状态不变时仅交换图片，比较动作坐标的平均绝对变化，单位为仿真坐标。它不是动作预测误差，也不是成功率。", "",
                  "## 闭环评测", "", "| 权重 | 成功数 | 平均最终覆盖率 | 平均覆盖率增量 |", "|---|---|---|---|"])
    for item in evaluations:
        metrics = item["model_metrics"]
        checkpoint_path = Path(item['checkpoint'])
        lines.append(f"| {checkpoint_path.parent.name}/{checkpoint_path.name} | {metrics['successes']}/{metrics['episodes']} | {metrics['mean_final_coverage']:.6f} | {metrics['mean_coverage_gain']:+.6f} |")
    lower = min(reports, key=lambda item: item["lr"])
    higher = max(reports, key=lambda item: item["lr"])
    visual_recovered = (lower["last_diagnostics"]["train_encoder"]["zero_feature_fraction"] < higher["last_diagnostics"]["train_encoder"]["zero_feature_fraction"])
    fitted_better = lower["final_train_mse"] < higher["final_train_mse"]
    lines.extend(["", "## 解读与后续", "",
                  "- 小样本拟合结果应单独查看，不能将记住少量示范当作泛化能力。",
                  f"- 本组较低学习率的训练拟合是否更好：{fitted_better}；全零视觉特征样本比例是否更低：{visual_recovered}。验证误差须另行比较，不能据训练误差认定任务改善。",
                  "- best.pt 仅表示当前单条验证轨迹上 MSE 最小，不代表闭环任务最优。",
                  "- 下一阶段应扩大示范覆盖，使用多条完整验证轨迹并保留独立测试集，同时评测闭环覆盖率和成功情况。",
                  "- 本轮仍为训练诊断与小规模试验，不将某一个有进展的场景视为可靠成功。", "",
                  f"[诊断图](<{(folder / 'training_diagnostics.png').as_posix()}>)；[完整记录](<{(folder / 'comparison.json').as_posix()}>)。", ""])
    (folder / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved:", folder)


if __name__ == "__main__":
    main()
