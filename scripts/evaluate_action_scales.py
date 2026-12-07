"""同一权重、场景和步数下比较动作位移缩放，逐步验证 1.0 对照轨迹。"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from robot_agent.data_io import OUTPUTS
from robot_agent.failure_analysis import analyze_episode, contained_path
from robot_agent.rollout import DEFAULT_CHECKPOINT, run_episode, timestamp


DEFAULT_REFERENCE = OUTPUTS / "batch_evaluations" / "batch_20261117_111520_475617"
COVERAGE_TOLERANCE = 1e-6


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assert_same_scene(control, treatment):
    for key in ("initial_state", "initial_image_sha256", "environment_max_steps"):
        if control[key] != treatment[key]:
            raise ValueError(f"Scene pairing failed: {key}")
    # 相同几何状态的多边形面积运算可能仅在最后几个二进制位有差异。
    if not math.isclose(control["initial_coverage"], treatment["initial_coverage"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Scene pairing failed: initial_coverage")


def check_reference_trajectory(reference, actual_dir, reference_trajectory):
    """所有旧列都必须复现；不把只复现初始位置当作完整对照。"""
    actual = json.loads((actual_dir / "summary.json").read_text(encoding="utf-8"))
    assert_same_scene(reference, actual)
    with Path(reference_trajectory).open(newline="", encoding="utf-8") as file:
        old = list(csv.DictReader(file))
    with (actual_dir / "trajectory.csv").open(newline="", encoding="utf-8") as file:
        new = list(csv.DictReader(file))
    if len(old) != len(new):
        raise ValueError("Control trajectory length differs from historical reference.")
    max_difference = 0.0
    for expected, observed in zip(old, new):
        for key, value in expected.items():
            if key in ("success", "terminated", "truncated", "action_clipped", "input_history_observation_steps"):
                if value != observed[key]:
                    raise ValueError(f"Control flag differs: {key}")
            else:
                difference = abs(float(value) - float(observed[key]))
                max_difference = max(max_difference, difference)
                if difference > 1e-6:
                    raise ValueError(f"Control trajectory differs: step {expected['step']}, field {key}")
    return {"seed": actual["seed"], "steps_compared": len(old), "max_absolute_difference": max_difference, "passed": True}


def aggregate_scale(rows):
    if not rows or any(row["steps"] < 1 for row in rows):
        raise ValueError("Aggregation needs nonempty, completed episodes.")
    steps = sum(row["steps"] for row in rows)
    return {
        "episodes": len(rows), "successes": sum(row["success"] for row in rows),
        "success_rate": sum(row["success"] for row in rows) / len(rows),
        "initially_successful_episodes": sum(row["initial_success"] for row in rows),
        "mean_steps": float(np.mean([row["steps"] for row in rows])),
        "mean_final_coverage": float(np.mean([row["final_coverage"] for row in rows])),
        "mean_coverage_gain": float(np.mean([row["coverage_gain"] for row in rows])),
        "object_static_count": sum(row["label"] == "object_static" for row in rows),
        "mean_requested_offset": sum(row["mean_requested_offset"] * row["steps"] for row in rows) / steps,
        "mean_realized_step": sum(row["mean_realized_step"] * row["steps"] for row in rows) / steps,
        "mean_pusher_path_length": float(np.mean([row["pusher_path_length"] for row in rows])),
        "action_clipped_steps": sum(row["action_clipped_steps"] for row in rows),
    }


def paired_rows(episodes, factors, seeds):
    lookup = {(row["action_delta_scale"], row["seed"]): row for row in episodes}
    if len(lookup) != len(episodes):
        raise ValueError("Duplicate scale/seed results cannot be paired.")
    pairs = []
    for factor in factors:
        if factor == 1.0:
            continue
        for seed in seeds:
            control, treatment = lookup[(1.0, seed)], lookup[(factor, seed)]
            delta = treatment["final_coverage"] - control["final_coverage"]
            outcome = "improved" if delta > COVERAGE_TOLERANCE else "worsened" if delta < -COVERAGE_TOLERANCE else "tied"
            pairs.append({
                "action_delta_scale": factor, "seed": seed,
                "control_final_coverage": control["final_coverage"],
                "treatment_final_coverage": treatment["final_coverage"],
                "final_coverage_difference": delta,
                "coverage_gain_difference": treatment["coverage_gain"] - control["coverage_gain"],
                "control_success": control["success"], "treatment_success": treatment["success"],
                "coverage_outcome": outcome,
            })
    return pairs


def plot_comparison(folder, episodes, comparison, factors, seeds):
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    x = np.arange(len(seeds))
    width = 0.8 / len(factors)
    lookup = {(row["action_delta_scale"], row["seed"]): row for row in episodes}
    for i, factor in enumerate(factors):
        values = [lookup[(factor, seed)]["final_coverage"] for seed in seeds]
        axes[0].bar(x + (i - (len(factors) - 1) / 2) * width, values, width=width, label=f"scale {factor:g}")
    axes[0].set_xticks(x, seeds)
    axes[0].set_xlabel("Initial seed")
    axes[0].set_ylabel("Final coverage (0-1)")
    axes[0].set_title("Same scenes, same checkpoint, same horizon")
    axes[0].legend()
    gains = [row["mean_coverage_gain"] for row in comparison]
    bars = axes[1].bar([str(value) for value in factors], gains,
                       color=[plt.get_cmap("tab10")(i) for i in range(len(factors))])
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].bar_label(bars, fmt="%.4f", padding=3)
    axes[1].margins(y=0.18)
    axes[1].set_xlabel("Action delta scale")
    axes[1].set_ylabel("Mean final - initial coverage")
    axes[1].set_title(f"Pilot evaluation: {len(seeds)} seeds per scale")
    figure.savefig(folder / "comparison.png", dpi=160)
    plt.close(figure)


def write_results_report(folder, report):
    lines = [
        "# 动作缩放对照实验", "",
        f"实验：`{report['experiment_id']}`。固定种子：`{report['seeds']}`，每场最多 {report['max_steps']} 步。",
        f"权重：`{Path(report['checkpoint']).as_posix()}`。本次只改变动作目标相对当前位置的位移缩放。", "",
        "`action = clip(current + scale * (model_target - current))`", "",
        "| 缩放 | 成功数 | 平均最终覆盖率 | 平均覆盖率变化 | 物体未明显移动 |",
        "|---|---|---|---|---|",
    ]
    for factor in report["scales"]:
        metrics = report["aggregate"][str(factor)]
        lines.append(f"| {factor:g} | {metrics['successes']}/{metrics['episodes']} | {metrics['mean_final_coverage']:.6f} | {metrics['mean_coverage_gain']:+.6f} | {metrics['object_static_count']} |")
    lines.extend(["", "覆盖率是 0～1 之间的重合比例；变化为最终减去初始。负数表示平均重合程度比初始更低。", "", "## 与 1.0 逐场配对", ""])
    for factor, counts in report["paired_comparison"].items():
        lines.append(f"- 缩放 {factor}：最终覆盖率更高 {counts['improved']} 场、相同 {counts['tied']} 场、更低 {counts['worsened']} 场。")
    common_static = set(report["seeds"])
    for factor in report["scales"]:
        common_static &= {row["seed"] for row in report["episodes"] if row["action_delta_scale"] == factor and row["label"] == "object_static"}
    if common_static:
        lines.append(f"- 各组都未明显推动物体的种子：{sorted(common_static)}。")
    lines.extend([
        "", "## 核对与解读", "",
        f"- 原权重 SHA256：`{report['checkpoint_sha256']}`；实验前后文件一致。",
        "- 每个种子的初始推杆位置、物体姿态、图片哈希、覆盖率和环境步数上限一致。",
        "- 1.0 组全部旧轨迹列与历史记录逐步对比，通过绝对差不大于 1e-6 的检查。",
        "- 路径长度仅为辅助指标；不能以路径变短代替覆盖率或成功情况改善。",
        "- 缩小或放大是否有利，只能根据本次每个场景和任务指标解读；不能由动作距离变化单独确认失败根因。",
        "- 这些是 5 个固定种子的试验性结果，不能代表整体泛化表现。", "",
        f"图表：[comparison.png](<{(folder / 'comparison.png').resolve().as_posix()}>)。逐场差值：[paired_differences.csv](<{(folder / 'paired_differences.csv').resolve().as_posix()}>)。",
        "原始轨迹、初始/最终图片和视频位于各缩放、各 seed 子目录。", "",
    ])
    (folder / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--reference-batch", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--scales", nargs="+", type=float, default=[0.7, 1.0, 1.5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102, 103, 104])
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--gif", action="store_true")
    args = parser.parse_args()
    if (len(args.scales) < 2 or 1.0 not in args.scales or len(set(args.scales)) != len(args.scales)
            or any(not math.isfinite(value) or value < 0 for value in args.scales)):
        parser.error("scales must be finite, unique, nonnegative, and include control 1.0.")
    if args.max_steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique and max-steps positive.")
    if args.gif and args.no_video:
        parser.error("--gif requires video recording.")
    checkpoint = args.checkpoint.resolve()
    reference_dir = args.reference_batch.resolve()
    reference = json.loads((reference_dir / "batch_summary.json").read_text(encoding="utf-8"))
    if (reference["status"] != "complete" or Path(reference["checkpoint"]).resolve() != checkpoint
            or reference["max_steps"] != args.max_steps or not set(args.seeds).issubset(reference["seeds"])):
        parser.error("Reference checkpoint, horizon and seeds must match the experiment.")
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    folder = OUTPUTS / "scale_evaluations" / f"scale_{timestamp()}"
    folder.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1, "experiment_id": folder.name, "status": "running",
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
        "reference_batch": str(reference_dir), "scales": args.scales, "seeds": args.seeds,
        "max_steps": args.max_steps, "formula": "clip(current + scale * (model_target - current))",
        "comparison_tolerance": COVERAGE_TOLERANCE,
        "thresholds": {"position_threshold": 1.0, "angle_threshold_degrees": 1.0, "coverage_threshold": 0.0001},
        "episodes": [], "aggregate": {}, "reference_checks": [],
        "note": "Fixed-seed diagnostic; no training. Shorter paths alone are not task improvement.",
    }
    write_json(folder / "experiment_summary.json", report)
    print("Experiment:", folder, flush=True)
    execution_order = [1.0] + [value for value in args.scales if value != 1.0]
    try:
        for seed in args.seeds:
            control = None
            for factor in execution_order:
                print(f"Running scale={factor:g}, seed={seed} ...", flush=True)
                key = "scale_" + str(factor).replace(".", "p")
                episode_dir = folder / key / f"seed_{seed}"
                result = run_episode(
                    checkpoint_path=checkpoint, seed=seed, max_steps=args.max_steps,
                    output_dir=episode_dir, save_video=not args.no_video, save_gif=args.gif,
                    verbose=False, action_delta_scale=factor,
                )
                if factor == 1.0:
                    control = result
                    old_row = next(row for row in reference["episodes"] if row["policy"] == "model" and row["seed"] == seed)
                    old_path = contained_path(reference_dir, old_row["episode_summary"])
                    old_summary = json.loads(old_path.read_text(encoding="utf-8"))
                    report["reference_checks"].append(check_reference_trajectory(old_summary, episode_dir, old_path.with_name("trajectory.csv")))
                else:
                    assert_same_scene(control, result)
                relative_summary = str((episode_dir / "summary.json").relative_to(folder))
                row = {"episode_summary": relative_summary, "seed": seed, "policy": "model"}
                if result["video"]:
                    row["video"] = str((episode_dir / result["video"]).relative_to(folder))
                if result["gif_preview"]:
                    row["gif_preview"] = str((episode_dir / result["gif_preview"]).relative_to(folder))
                case, _, _ = analyze_episode(folder, row)
                case.update(case_id=f"{folder.name}/{key}/seed_{seed}", action_delta_scale=factor)
                write_json(episode_dir / "failure_analysis.json", case)
                evidence = case["evidence"]
                report["episodes"].append({
                    "action_delta_scale": factor, "seed": seed, "steps": result["steps_executed"],
                    "success": result["success"], "initial_success": result["initial_success"],
                    "initial_coverage": result["initial_coverage"], "final_coverage": result["final_coverage"],
                    "coverage_gain": result["coverage_gain"], "label": case["label"],
                    "mean_requested_offset": evidence["requested_offset"]["mean_distance"],
                    "mean_realized_step": evidence["realized_step"]["mean_distance"],
                    "pusher_path_length": evidence["pusher_path_length"],
                    "action_clipped_steps": result["action_clipped_steps"],
                    "episode_summary": relative_summary,
                })
                write_json(folder / "experiment_summary.json", report)
                print(f"  success={result['success']} | coverage {result['initial_coverage']:.4f} -> {result['final_coverage']:.4f} | {case['label']}", flush=True)

        comparison = []
        for factor in args.scales:
            metrics = aggregate_scale([row for row in report["episodes"] if row["action_delta_scale"] == factor])
            report["aggregate"][str(factor)] = metrics
            comparison.append({"action_delta_scale": factor, **metrics})
        pairs = paired_rows(report["episodes"], args.scales, args.seeds)
        report["paired_comparison"] = {
            str(factor): {outcome: sum(row["coverage_outcome"] == outcome for row in pairs if row["action_delta_scale"] == factor) for outcome in ("improved", "tied", "worsened")}
            for factor in args.scales if factor != 1.0
        }
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
            raise RuntimeError("Checkpoint file changed during the experiment.")
        write_csv(folder / "episodes.csv", report["episodes"])
        write_csv(folder / "comparison.csv", comparison)
        write_csv(folder / "paired_differences.csv", pairs)
        plot_comparison(folder, report["episodes"], comparison, args.scales, args.seeds)
        report.update(status="complete", paired_initial_states_verified=True, historical_control_verified=True, checkpoint_unchanged=True)
        write_results_report(folder, report)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(folder / "experiment_summary.json", report)
        raise
    write_json(folder / "experiment_summary.json", report)
    for row in comparison:
        print(f"scale={row['action_delta_scale']:g}: success {row['successes']}/{row['episodes']} | final coverage={row['mean_final_coverage']:.4f} | gain={row['mean_coverage_gain']:+.4f} | object_static={row['object_static_count']}")
    print("Paired comparison:", report["paired_comparison"])
    print("Saved:", folder)
    return report


if __name__ == "__main__":
    main()
