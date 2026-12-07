"""同两帧 CNN 和八步头：单步监督 / 八步监督，以及执行 1 步 / 2 步后重规划。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from robot_agent.data_io import OUTPUTS, ROOT
from robot_agent.failure_analysis import analyze_episode
from robot_agent.rollout import DEFAULT_CHECKPOINT, run_episode, timestamp
from scripts.evaluate_action_scales import aggregate_scale, assert_same_scene, write_json
from scripts.run_history_factorial import sha256, write_csv
from scripts.train_fixed_budget import main as train_fixed_budget
from scripts.train_history_experiment import verify_matched_runs


GROUPS = {"single_step": 1, "sequence8": 8}
CELLS = (("single_execute1", "single_step", 1), ("sequence_execute1", "sequence8", 1),
         ("sequence_execute2", "sequence8", 2))


def evaluate_experiment(folder, protocol, report):
    configs = [json.loads((folder / group / "config.json").read_text(encoding="utf-8")) for group in GROUPS]
    report["matched_training_fields"] = verify_matched_runs(*configs, expected_modes=("two_frame", "two_frame"))
    for key in ("cpu_threads", "action_horizon", "checkpoint_selection_metric"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"Comparison setting differs: {key}")
    if [cfg["supervised_action_steps"] for cfg in configs] != [1, 8]:
        raise ValueError("Expected one-step and eight-step supervision.")
    manifests = [json.loads((folder / group / "data_manifest.json").read_text(encoding="utf-8")) for group in GROUPS]
    if manifests[0] != manifests[1]:
        raise ValueError("Training and validation populations differ.")
    for group in GROUPS:
        if sha256(report["groups"][group]["checkpoint"]) != report["groups"][group]["sha256"]:
            raise ValueError("Selected checkpoint changed before evaluation.")
    single = torch.load(report["groups"]["single_step"]["checkpoint"], map_location="cpu", weights_only=True)
    if torch.count_nonzero(single["model_state_dict"]["action_head.2.weight"][2:]) or torch.count_nonzero(single["model_state_dict"]["action_head.2.bias"][2:]):
        raise ValueError("Unsupervised future outputs in the single-step control were unexpectedly trained.")
    report["status"] = "evaluating"
    write_json(folder / "experiment.json", report)
    rows = []
    for seed in protocol["evaluation_seeds"]:
        reference = None
        for cell, group, execution in CELLS:
            checkpoint = report["groups"][group]["checkpoint"]
            directory = folder / "evaluation" / cell / f"seed_{seed}"
            source = directory / "summary.json"
            if source.is_file():
                summary = json.loads(source.read_text(encoding="utf-8"))
            else:
                print(f"Evaluate {cell} / seed {seed}", flush=True)
                summary = run_episode(checkpoint_path=checkpoint, seed=seed, max_steps=protocol["max_steps"],
                                      execution_steps=execution, output_dir=directory,
                                      save_video=protocol["save_video"], verbose=False)
            if (Path(summary["checkpoint"]).resolve() != Path(checkpoint).resolve()
                    or summary["execution_steps"] != execution or summary["seed"] != seed
                    or summary["requested_steps"] != protocol["max_steps"] or summary["action_delta_scale"] != 1.0):
                raise ValueError("Evaluation record differs from the frozen configuration.")
            if reference is None:
                reference = summary
            else:
                assert_same_scene(reference, summary)
            with source.with_name("trajectory.csv").open(newline="", encoding="utf-8") as file:
                trajectory = list(csv.DictReader(file))
            for step, item in enumerate(trajectory):
                planned_at = step - step % execution
                if (int(item["plan_start_observation_step"]) != planned_at
                        or int(item["plan_action_index"]) != step % execution
                        or int(item["plan_id"]) != step // execution + 1
                        or int(item["current_observation_step"]) != step
                        or int(item["input_current_observation_step"]) != planned_at
                        or int(item["input_previous_observation_step"]) != max(0, planned_at - 1)
                        or (item["policy_called"] == "True") != (step % execution == 0)):
                    raise ValueError("Plan execution or observation timing is inconsistent.")
            if summary["policy_calls"] != (len(trajectory) + execution - 1) // execution:
                raise ValueError("Policy call count does not match the receding horizon.")
            if summary["success"] != (float(trajectory[-1]["coverage"]) > 0.95):
                raise ValueError("Success flag disagrees with coverage.")
            entry = {"policy": "model", "seed": seed, "episode_summary": str(source.relative_to(folder))}
            case, requested, realized = analyze_episode(folder, entry)
            drop = summary["max_coverage"] - summary["final_coverage"]
            rows.append({"cell": cell, "group": group, "execution_steps": execution, "seed": seed,
                         "steps": summary["steps_executed"], "policy_calls": summary["policy_calls"],
                         "success": summary["success"], "initial_success": summary["initial_success"],
                         "initial_coverage": summary["initial_coverage"], "final_coverage": summary["final_coverage"],
                         "max_coverage": summary["max_coverage"], "coverage_gain": summary["coverage_gain"],
                         "peak_to_final_drop": drop, "lost_progress": not summary["success"] and drop >= 0.05,
                         "label": case["label"], "mean_requested_offset": float(np.linalg.norm(requested, axis=1).mean()),
                         "mean_realized_step": float(np.linalg.norm(realized, axis=1).mean()),
                         "pusher_path_length": case["evidence"]["pusher_path_length"],
                         "action_clipped_steps": summary["action_clipped_steps"], "source_summary": str(source)})
            report["completed_episodes"] = len(rows)
            write_json(folder / "experiment.json", report)
            print(f"  {cell}: success={summary['success']} | final={summary['final_coverage']:.4f} | policy calls={summary['policy_calls']}", flush=True)
    aggregate = []
    for cell, _, _ in CELLS:
        chosen = [row for row in rows if row["cell"] == cell]
        aggregate.append({"cell": cell, **aggregate_scale(chosen),
                          "mean_policy_calls": float(np.mean([row["policy_calls"] for row in chosen])),
                          "mean_peak_to_final_drop": float(np.mean([row["peak_to_final_drop"] for row in chosen])),
                          "lost_progress_count": sum(row["lost_progress"] for row in chosen)})
    lookup = {(row["cell"], row["seed"]): row for row in rows}
    pairs = []
    for first, second, effect in (("single_execute1", "sequence_execute1", "future_supervision"),
                                  ("sequence_execute1", "sequence_execute2", "execution_horizon")):
        for seed in protocol["evaluation_seeds"]:
            control, treatment = lookup[first, seed], lookup[second, seed]
            difference = treatment["final_coverage"] - control["final_coverage"]
            pairs.append({"effect": effect, "seed": seed, "control_cell": first, "treatment_cell": second,
                          "control_success": control["success"], "treatment_success": treatment["success"],
                          "final_coverage_difference": difference,
                          "outcome": "improved" if difference > 1e-6 else ("worsened" if difference < -1e-6 else "tied")})
    for group in GROUPS:
        if sha256(report["groups"][group]["checkpoint"]) != report["groups"][group]["sha256"]:
            raise ValueError("Checkpoint changed during evaluation.")
    if sha256(protocol["existing_baseline"]["checkpoint"]) != protocol["existing_baseline"]["sha256"]:
        raise ValueError("The existing default baseline checkpoint changed.")
    write_csv(folder / "episodes.csv", rows); write_csv(folder / "comparison.csv", aggregate)
    write_csv(folder / "paired_effects.csv", pairs)
    report.update(status="complete", aggregate=aggregate, paired_scenes_verified=True,
                  observation_and_plan_timing_verified=True, checkpoint_unchanged=True, test_evaluated=False)
    write_json(folder / "experiment.json", report)
    make_plot(folder, aggregate)
    lines = ["# 单步监督与动作序列对照", "",
             "输入保持两帧，CNN 相同，两组都用 8 步输出头。单步对照只监督和执行第 1 步，其他 7 步不参与损失；序列组监督当前及后续共 8 步的有效动作。轨迹末尾用掩码排除缺失标签。", "",
             "| 组别 | 成功数 | 平均最终覆盖率 | 覆盖率增量 | 平均策略调用数 |",
             "|---|---:|---:|---:|---:|"]
    for item in aggregate:
        lines.append(f"| {item['cell']} | {item['successes']}/{item['episodes']} | {item['mean_final_coverage']:.4f} | {item['mean_coverage_gain']:+.4f} | {item['mean_policy_calls']:.1f} |")
    lines += ["", "两组初始化、数据、锚点样本抽取顺序、更新预算和验证计划相同；序列组使用更多未来动作标签，这正是本轮的监督改动。",
              "选模仅依据共同的当前第 1 步验证 MSE，完整序列 MSE 仅在各自训练目标内解释。两种执行方式使用同一份序列组权重。",
              "执行 2 步后重新规划不会把控制步数上限减半；期间仍接收并缓存观测，但不额外调用模型。",
              "每场最多 300 步，动作比例 1.0。一个训练 seed、重复使用的开发场景；不是独立最终测试。旧两槽成功权重和默认设置均未替换。"]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nAction sequence experiment complete:", folder, flush=True)
    for item in aggregate:
        print(f"{item['cell']}: success {item['successes']}/{item['episodes']} | final {item['mean_final_coverage']:.4f} | gain {item['mean_coverage_gain']:+.4f}", flush=True)


def make_plot(folder, aggregate):
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for group, label in (("single_step", "Current action supervision"), ("sequence8", "Eight-action supervision")):
        with (folder / group / "metrics.csv").open(newline="", encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        axes[0].plot([int(row["optimizer_steps"]) for row in history], [float(row["val_mse"]) for row in history], label=label)
    axes[0].set_xlabel("Parameter updates"); axes[0].set_ylabel("Common first-action validation MSE"); axes[0].legend(fontsize=7)
    labels = ["1 label / exec 1", "8 labels / exec 1", "8 labels / exec 2"]
    for ax, values, title, fmt in ((axes[1], [item["successes"] for item in aggregate], "Successful development scenes", "%.0f"),
                                   (axes[2], [item["mean_final_coverage"] * 100 for item in aggregate], "Mean final coverage (%)", "%.2f")):
        bars = ax.bar(labels, values, color=["#64748b", "#2563eb", "#60a5fa"])
        ax.bar_label(bars, fmt=fmt, padding=3); ax.set_title(title); ax.margins(y=0.18); ax.tick_params(axis="x", labelsize=8)
    axes[1].set_ylim(0, max(item["episodes"] for item in aggregate) + 1)
    initial = (aggregate[0]["mean_final_coverage"] - aggregate[0]["mean_coverage_gain"]) * 100
    axes[2].axhline(initial, linestyle="--", color="gray", label=f"Initial mean: {initial:.2f}%"); axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(folder / "comparison.png", dpi=150); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "splits/nested_20_100_seed42/large_manifest.json")
    parser.add_argument("--probe-manifest", type=Path, default=ROOT / "splits/nested_20_100_seed42/small_manifest.json")
    parser.add_argument("--updates", type=int, default=16200)
    parser.add_argument("--eval-every", type=int, default=324)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)) + list(range(200, 220)))
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    locations = parser.add_mutually_exclusive_group()
    locations.add_argument("--output-dir", type=Path)
    locations.add_argument("--resume-evaluation", type=Path)
    args = parser.parse_args(argv)
    if args.resume_evaluation:
        folder = args.resume_evaluation.resolve()
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        torch.set_num_threads(protocol["cpu_threads"])
        report = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
        if set(report.get("groups", {})) != set(GROUPS):
            raise ValueError("Both trained groups are required.")
        evaluate_experiment(folder, protocol, report)
        return folder
    if min(args.updates, args.eval_every, args.batch_size, args.max_steps, args.cpu_threads) < 1 or not np.isfinite(args.lr) or args.lr <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive budgets/rate and unique evaluation seeds.")
    for path in (args.manifest, args.probe_manifest):
        if not path.is_file():
            parser.error(f"Manifest not found: {path}")
    torch.set_num_threads(args.cpu_threads)
    folder = (args.output_dir or OUTPUTS / "action_sequence_experiments" / f"sequence_{timestamp()}").resolve()
    folder.mkdir(parents=True, exist_ok=False)
    protocol = {"schema_version": 1, "history_steps": 2, "action_horizon": 8,
                "supervised_action_steps": GROUPS, "cells": list(CELLS), "action_delta_scale": 1.0,
                "updates_per_group": args.updates, "eval_every_updates": args.eval_every, "batch_size": args.batch_size,
                "lr": args.lr, "seed": args.seed, "cpu_threads": args.cpu_threads,
                "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
                "probe_manifest": str(args.probe_manifest.resolve()), "probe_manifest_sha256": sha256(args.probe_manifest),
                "evaluation_seeds": args.seeds, "max_steps": args.max_steps, "save_video": args.save_video,
                "selection_metric": "minimum complete first-action validation MSE at the fixed schedule",
                "loss": "per-anchor masked action MSE, current action labels included, invalid episode tails excluded",
                "test_evaluated": False, "scope": "one training seed, previously used development scenes",
                "existing_baseline": {"checkpoint": str(DEFAULT_CHECKPOINT.resolve()), "sha256": sha256(DEFAULT_CHECKPOINT)}}
    write_json(folder / "protocol.json", protocol)
    report = {"schema_version": 1, "status": "training", "groups": {}, "test_evaluated": False}
    write_json(folder / "experiment.json", report)
    print("Action sequence experiment:", folder, flush=True)
    try:
        for group, supervised in GROUPS.items():
            command = ["--manifest", str(args.manifest), "--probe-manifest", str(args.probe_manifest),
                       "--updates", str(args.updates), "--eval-every", str(args.eval_every), "--batch-size", str(args.batch_size),
                       "--lr", str(args.lr), "--seed", str(args.seed), "--device", args.device,
                       "--cpu-threads", str(args.cpu_threads), "--observation-mode", "two_frame", "--action-horizon", "8",
                       "--supervised-action-steps", str(supervised), "--output-dir", str(folder / group)]
            if args.data_root:
                command += ["--data-root", str(args.data_root)]
            run = train_fixed_budget(command)
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            checkpoint = run / "best.pt"
            report["groups"][group] = {"run": str(run), "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                                       "best_first_action_val_mse": summary["best_val_mse"],
                                       "best_optimizer_step": summary["best_optimizer_step"]}
            write_json(folder / "experiment.json", report)
        report["status"] = "training_complete"
        write_json(folder / "experiment.json", report)
        if not args.train_only:
            evaluate_experiment(folder, protocol, report)
    except Exception as error:
        report.update(status="failed", error=repr(error)); write_json(folder / "experiment.json", report)
        raise
    return folder


if __name__ == "__main__":
    main()
