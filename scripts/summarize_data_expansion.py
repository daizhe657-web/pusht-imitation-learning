"""汇总相同训练预算下的嵌套数据规模对照，只读取归档结果。"""

import argparse
import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from robot_agent.data_io import OUTPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--large", type=Path, required=True)
    parser.add_argument("--longer-training", type=Path, help="可选：相同大数据集、更多更新的补充实验")
    parser.add_argument("--evaluations", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    runs = []
    for path in (args.small.resolve(), args.large.resolve()):
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        with (path / "metrics.csv").open(newline="", encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        runs.append({"path": str(path), "config": config, "summary": summary, "history": history})
    small, large = runs
    equal_keys = ("training_mode", "initial_parameters_sha256", "optimizer_steps", "training_examples_seen",
                  "eval_every_updates", "sampler", "lr", "seed", "batch_size", "model", "optimizer", "loss",
                  "val_episodes", "test_episodes_reserved", "probe_manifest", "torch_version", "device")
    if any(small["config"][key] != large["config"][key] for key in equal_keys):
        raise ValueError("Training budgets, initialization or held-out settings do not match.")
    if not set(small["config"]["train_episodes"]) < set(large["config"]["train_episodes"]):
        raise ValueError("Training sets must be properly nested.")
    if any(item["summary"]["test_evaluated"] for item in runs):
        raise ValueError("Reserved test set was used; this is not the declared development comparison.")
    longer = None
    if args.longer_training:
        path = args.longer_training.resolve()
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        with (path / "metrics.csv").open(newline="", encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        for key in (*equal_keys, "train_episodes"):
            if key not in ("optimizer_steps", "training_examples_seen") and config[key] != large["config"][key]:
                raise ValueError("The longer training run changed settings other than its update budget.")
        if config["optimizer_steps"] <= large["config"]["optimizer_steps"] or summary["test_evaluated"]:
            raise ValueError("The supplementary run must have a larger budget and leave the test set reserved.")
        longer = {"path": str(path), "config": config, "summary": summary, "history": history}
    all_runs = runs + ([longer] if longer else [])
    evaluations = []
    for path in args.evaluations:
        data = json.loads((path / "batch_summary.json").read_text(encoding="utf-8"))
        if data["status"] != "complete" or not data["paired_initial_states_verified"]:
            raise ValueError("Only complete paired evaluations can be included.")
        checkpoint = Path(data["checkpoint"]).resolve()
        matches = [item for item in all_runs if Path(item["path"]) == checkpoint.parent]
        if len(matches) != 1:
            raise ValueError("Evaluation checkpoint is not from a compared run.")
        evaluations.append({"path": str(path.resolve()), "checkpoint": str(checkpoint),
                            "train_episodes": len(matches[0]["config"]["train_episodes"]),
                            "training_updates": matches[0]["config"]["optimizer_steps"],
                            "seeds": data["seeds"], "max_steps": data["max_steps"],
                            "model_metrics": data["aggregate"]["model"], "episodes": data["episodes"]})
    if evaluations and any((item["seeds"], item["max_steps"]) != (evaluations[0]["seeds"], evaluations[0]["max_steps"]) for item in evaluations):
        raise ValueError("Evaluation scene sets and horizons differ.")
    reduction = 1 - large["summary"]["best_val_mse"] / small["summary"]["best_val_mse"]
    folder = OUTPUTS / "data_expansion" / datetime.now(timezone(timedelta(hours=8))).strftime("comparison_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    record = {"matched_settings": list(equal_keys), "runs": runs, "longer_training_run": longer, "evaluations": evaluations,
              "relative_validation_mse_reduction": reduction, "test_evaluated": False,
              "note": "Single-initialization matched-update study; diagnostic rollout seeds are not a final independent test."}
    (folder / "comparison.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for item in runs:
        updates = [int(row["optimizer_steps"]) for row in item["history"]]
        name = f"{len(item['config']['train_episodes'])} training episodes"
        axes[0].plot(updates, [float(row["val_mse"]) for row in item["history"]], label=name)
        axes[1].plot(updates, [float(row["train_mse"]) for row in item["history"]], label=name)
    axes[0].axhline(small["summary"]["initial_val_mse"], color="gray", linestyle=":", label="Initial hold-position predictor")
    axes[0].set_title(f"Same {len(small['config']['val_episodes'])}-episode validation set")
    axes[1].set_title("Training loss (different training sets)")
    for axis in axes:
        axis.set_xlabel("Optimizer updates"); axis.set_ylabel("Normalized coordinate MSE")
        axis.grid(alpha=0.2); axis.legend()
    figure.savefig(folder / "comparison.png", dpi=160); plt.close(figure)
    if longer:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
        for item, color in ((large, "#ea580c"), (longer, "#16a34a")):
            updates = [int(row["optimizer_steps"]) for row in item["history"]]
            label = f"{item['config']['optimizer_steps']} updates"
            axes[0].plot(updates, [float(row["val_mse"]) for row in item["history"]], color=color, label=label)
            axes[1].plot(updates, [float(row["train_mse"]) for row in item["history"]], color=color, label=label)
        count = len(large["config"]["train_episodes"])
        axes[0].set_title(f"Same {count}-episode data: validation")
        axes[1].set_title(f"Same {count}-episode data: training")
        for axis in axes:
            axis.axvline(large["config"]["optimizer_steps"], color="gray", linestyle=":")
            axis.set_xlabel("Optimizer updates"); axis.set_ylabel("Normalized coordinate MSE")
            axis.grid(alpha=0.2); axis.legend()
        figure.savefig(folder / "longer_training.png", dpi=160); plt.close(figure)
    lines = ["# 扩大训练数据的受控实验", "", "## 划分与预算", "",
             f"两组使用相同网络、初始化、学习率 {small['config']['lr']}、batch size {small['config']['batch_size']}。",
             f"每组 {small['config']['optimizer_steps']} 次更新，共 {small['config']['training_examples_seen']} 个训练样本批次项；采用相同的均匀有放回采样，每批完整。",
             f"共用 {len(small['config']['val_episodes'])} 条验证轨迹 / {small['config']['val_samples']} 帧；预留 {len(small['config']['test_episodes_reserved'])} 条独立测试轨迹，本轮未参与训练、选模或模型评估。", "",
             "| 训练轨迹 | 训练帧 | 最低共同验证 MSE | 最优更新步 | 最后训练 MSE |", "|---|---|---|---|---|"]
    for item in runs:
        config, summary = item["config"], item["summary"]
        lines.append(f"| {len(config['train_episodes'])} | {config['train_samples']} | {summary['best_val_mse']:.7f} | {summary['best_optimizer_step']} | {summary['final_train_mse']:.7f} |")
    lines.extend(["", f"扩大数据组的最低共同验证 MSE 相对降低 {reduction:.1%}。不同训练集上的训练误差不应单独作为泛化优劣的判据。", "",
                  "## 补充训练预算", ""])
    if longer:
        metrics = longer["summary"]
        additional = 1 - metrics["best_val_mse"] / large["summary"]["best_val_mse"]
        lines.extend([f"同一大数据集补充到 {longer['config']['optimizer_steps']} 次更新，最低验证 MSE 为 {metrics['best_val_mse']:.7f}（相对短预算组再降低 {additional:.1%}）。这部分效果不能归因于训练数据变多。", ""])
    else:
        lines.extend(["未进行更长训练的补充组。", ""])
    lines.extend(["## 闭环诊断", "", "| 训练轨迹 | 更新预算 | 权重 | 成功数 | 平均最终覆盖率 | 平均覆盖率变化 |", "|---|---|---|---|---|---|"])
    for item in evaluations:
        metrics = item["model_metrics"]
        lines.append(f"| {item['train_episodes']} | {item['training_updates']} | {Path(item['checkpoint']).name} | {metrics['successes']}/{metrics['episodes']} | {metrics['mean_final_coverage']:.6f} | {metrics['mean_coverage_gain']:+.6f} |")
    lines.extend(["", "## 解释限制", "",
                  "- 20/100 条等预算对照控制了更新次数、训练样本批次项数量和选模检查次数，比较该预算下的数据规模效果。补充长训练组使用相同检查间隔，因此有更多选模检查机会，效果单独报告。",
                  "- 有效遍历次数不同：大数据每条示范平均见到的次数更少，不能将此对照直接称为大数据已经训练充分。",
                  "- 验证误差改善不等于任务完成；闭环仍需看环境成功标志和覆盖率。",
                  "- 诊断初始种子用于开发比较，不能替代独立最终测试。本轮只比较一个初始化种子。", "",
                  f"[学习曲线](<{(folder / 'comparison.png').as_posix()}>) · [完整记录](<{(folder / 'comparison.json').as_posix()}>)", ""])
    (folder / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved:", folder)


if __name__ == "__main__":
    main()
