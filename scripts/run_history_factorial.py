"""五槽同网络：两帧/五帧历史 × 位移比例 1.0/0.7，训练、配对评测与归档。"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from robot_agent.data_io import OUTPUTS, ROOT
from robot_agent.failure_analysis import analyze_episode
from robot_agent.rollout import run_episode, timestamp
from scripts.evaluate_action_scales import aggregate_scale, assert_same_scene, write_json
from scripts.train_fixed_budget import main as train_fixed_budget
from scripts.train_history_experiment import verify_matched_runs


MODES = ("two_frame_padded5", "five_frame")
SCALES = (1.0, 0.7)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def evaluate_factorial(folder, protocol, report):
    configs = [json.loads((folder / mode / "config.json").read_text(encoding="utf-8")) for mode in MODES]
    report["matched_training_fields"] = verify_matched_runs(*configs, expected_modes=MODES)
    if json.loads((folder / MODES[0] / "data_manifest.json").read_text(encoding="utf-8")) != json.loads((folder / MODES[1] / "data_manifest.json").read_text(encoding="utf-8")):
        raise ValueError("The groups' archived data manifests differ.")
    for mode in MODES:
        if sha256(report["groups"][mode]["checkpoint"]) != report["groups"][mode]["sha256"]:
            raise ValueError("Selected checkpoint changed before evaluation.")
    report["status"] = "evaluating"
    write_json(folder / "experiment.json", report)
    rows = []
    for seed in protocol["evaluation_seeds"]:
        reference = None
        for mode in MODES:
            for scale in SCALES:
                cell = f"{mode}_scale_{scale:g}"
                episode_dir = folder / "evaluation" / cell / f"seed_{seed}"
                source = episode_dir / "summary.json"
                if source.is_file():
                    summary = json.loads(source.read_text(encoding="utf-8"))
                else:
                    print(f"Evaluate {cell} / seed {seed}", flush=True)
                    summary = run_episode(checkpoint_path=report["groups"][mode]["checkpoint"], seed=seed,
                                          max_steps=protocol["max_steps"], output_dir=episode_dir,
                                          save_video=protocol["save_video"], verbose=False,
                                          action_delta_scale=scale)
                if (summary["seed"] != seed or summary["observation_mode"] != mode
                        or summary["requested_steps"] != protocol["max_steps"]
                        or summary["action_delta_scale"] != scale
                        or Path(summary["checkpoint"]).resolve() != Path(report["groups"][mode]["checkpoint"]).resolve()):
                    raise ValueError("Evaluation summary does not match the frozen cell configuration.")
                if reference is None:
                    reference = summary
                else:
                    assert_same_scene(reference, summary)
                entry = {"episode_summary": str(source.relative_to(folder)), "seed": seed,
                         "policy": "model", "video": str((episode_dir / summary["video"]).relative_to(folder)) if summary["video"] else None}
                case, requested, realized = analyze_episode(folder, entry)
                with source.with_name("trajectory.csv").open(newline="", encoding="utf-8") as file:
                    trajectory = list(csv.DictReader(file))
                for step, item in enumerate(trajectory):
                    expected = [max(0, step - 1)] * 4 + [step] if mode == MODES[0] else [max(0, step - lag) for lag in (4, 3, 2, 1, 0)]
                    if json.loads(item["input_history_observation_steps"]) != expected:
                        raise ValueError("Online history differs from the declared observation window.")
                if summary["success"] != (float(trajectory[-1]["coverage"]) > protocol["success_threshold"]):
                    raise ValueError("Success flag disagrees with recorded coverage.")
                drop = summary["max_coverage"] - summary["final_coverage"]
                rows.append({"mode": mode, "action_delta_scale": scale, "cell": cell, "seed": seed,
                             "steps": summary["steps_executed"], "success": summary["success"],
                             "initial_success": summary["initial_success"], "initial_coverage": summary["initial_coverage"],
                             "final_coverage": summary["final_coverage"], "max_coverage": summary["max_coverage"],
                             "coverage_gain": summary["coverage_gain"], "peak_to_final_drop": drop,
                             "lost_progress": not summary["success"] and drop >= protocol["progress_loss_threshold"],
                             "label": case["label"], "mean_requested_offset": float(np.linalg.norm(requested, axis=1).mean()),
                             "mean_realized_step": float(np.linalg.norm(realized, axis=1).mean()),
                             "pusher_path_length": case["evidence"]["pusher_path_length"],
                             "action_clipped_steps": summary["action_clipped_steps"], "source_summary": str(source)})
                print(f"  {cell}: success={summary['success']} | final={summary['final_coverage']:.4f} | peak={summary['max_coverage']:.4f}", flush=True)
                report["completed_episodes"] = len(rows)
                write_json(folder / "experiment.json", report)
    aggregates = []
    for mode in MODES:
        for scale in SCALES:
            selected = [row for row in rows if row["mode"] == mode and row["action_delta_scale"] == scale]
            metrics = {"mode": mode, "action_delta_scale": scale, **aggregate_scale(selected),
                       "mean_max_coverage": float(np.mean([row["max_coverage"] for row in selected])),
                       "mean_peak_to_final_drop": float(np.mean([row["peak_to_final_drop"] for row in selected])),
                       "lost_progress_count": sum(row["lost_progress"] for row in selected)}
            aggregates.append(metrics)
    lookup = {(row["mode"], row["action_delta_scale"], row["seed"]): row for row in rows}
    pairs = []
    for seed in protocol["evaluation_seeds"]:
        comparisons = [("scale", mode, lookup[mode, 1.0, seed], lookup[mode, 0.7, seed]) for mode in MODES]
        comparisons += [("history", str(scale), lookup[MODES[0], scale, seed], lookup[MODES[1], scale, seed]) for scale in SCALES]
        for effect, fixed, control, treatment in comparisons:
            difference = treatment["final_coverage"] - control["final_coverage"]
            pairs.append({"effect": effect, "fixed": fixed, "seed": seed,
                          "control_cell": control["cell"], "treatment_cell": treatment["cell"],
                          "control_success": control["success"], "treatment_success": treatment["success"],
                          "final_coverage_difference": difference,
                          "outcome": "improved" if difference > 1e-6 else ("worsened" if difference < -1e-6 else "tied")})
    for mode in MODES:
        if sha256(report["groups"][mode]["checkpoint"]) != report["groups"][mode]["sha256"]:
            raise ValueError("Selected checkpoint changed during evaluation.")
    write_csv(folder / "episodes.csv", rows)
    write_csv(folder / "comparison.csv", aggregates)
    write_csv(folder / "paired_effects.csv", pairs)
    report.update(status="complete", aggregate=aggregates, paired_initial_scenes_verified=True,
                  history_indices_verified=True, checkpoint_unchanged=True, test_evaluated=False)
    report["cohorts"] = {}
    for name, subset in (("original_development", set(range(100, 110))), ("additional_development", set(range(200, 220)))):
        cohort = []
        for mode in MODES:
            for scale in SCALES:
                chosen = [row for row in rows if row["mode"] == mode and row["action_delta_scale"] == scale and row["seed"] in subset]
                if chosen:
                    cohort.append({"mode": mode, "scale": scale, **aggregate_scale(chosen)})
        report["cohorts"][name] = cohort
    write_json(folder / "experiment.json", report)
    make_plot(folder, aggregates)
    lines = ["# History length × action scaling", "",
             "Both groups have the same five-slot CNN+MLP, initialization, data population, update budget and validation selection schedule.",
             "Two-frame control: [t-1,t-1,t-1,t-1,t]. Five-frame treatment: [t-4,t-3,t-2,t-1,t]. Episode starts repeat frame 0.", "",
             "| History | Scale | Successes | Final coverage | Coverage gain | Lost progress cases |",
             "|---|---:|---:|---:|---:|---:|"]
    for item in aggregates:
        lines.append(f"| {item['mode']} | {item['action_delta_scale']:g} | {item['successes']}/{item['episodes']} | {item['mean_final_coverage']:.4f} | {item['mean_coverage_gain']:+.4f} | {item['lost_progress_count']} |")
    lines += ["", "Primary endpoint: closed-loop successes. Secondary: final coverage/gain. Lost progress means a failed run loses at least 0.05 absolute coverage from its peak; this describes behavior, not a cause.",
              "Checkpoints were selected by validation MSE before rollout. No model was selected or retrained based on these rollout results.",
              "One training seed; all scenes are development scenes. No reserved dataset test trajectories were loaded. A benefit here still requires confirmation.",
              "The five-slot two-frame control is newly trained and is not numerically the earlier two-slot checkpoint."]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nFactorial evaluation complete:", folder, flush=True)
    for item in aggregates:
        print(f"{item['mode']} / scale {item['action_delta_scale']:g}: {item['successes']}/{item['episodes']} | final {item['mean_final_coverage']:.4f} | gain {item['mean_coverage_gain']:+.4f}", flush=True)
    return report


def make_plot(folder, aggregates):
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for mode, label in zip(MODES, ("2 observed frames / 5 slots", "5 observed frames / 5 slots")):
        with (folder / mode / "metrics.csv").open(newline="", encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        axes[0].plot([int(row["optimizer_steps"]) for row in history], [float(row["val_mse"]) for row in history], label=label)
    axes[0].set_xlabel("Parameter updates"); axes[0].set_ylabel("Validation MSE"); axes[0].legend(fontsize=7)
    labels = [f"{'2f' if item['mode'] == MODES[0] else '5f'} / {item['action_delta_scale']:g}" for item in aggregates]
    for ax, values, title in ((axes[1], [item["successes"] for item in aggregates], "Successful development scenes"),
                              (axes[2], [item["mean_final_coverage"] * 100 for item in aggregates], "Mean final coverage (%)")):
        bars = ax.bar(labels, values, color=["#64748b", "#94a3b8", "#2563eb", "#60a5fa"])
        ax.bar_label(bars, fmt="%.0f" if ax is axes[1] else "%.2f", padding=3)
        ax.set_title(title); ax.margins(y=0.18)
    from matplotlib.ticker import MaxNLocator
    axes[1].set_ylim(0, max(item["episodes"] for item in aggregates) + 1)
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].set_ylabel("Success count")
    initial_mean = (aggregates[0]["mean_final_coverage"] - aggregates[0]["mean_coverage_gain"]) * 100
    axes[2].axhline(initial_mean, color="#475569", linestyle="--", linewidth=1,
                    label=f"Mean initial coverage: {initial_mean:.2f}%")
    axes[2].legend(fontsize=7)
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
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)) + list(range(200, 220)))
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output-dir", type=Path)
    group.add_argument("--resume-evaluation", type=Path)
    args = parser.parse_args(argv)
    if args.resume_evaluation:
        folder = args.resume_evaluation.resolve()
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        report = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
        if set(report.get("groups", {})) != set(MODES):
            raise ValueError("Both trained groups are required before resuming evaluation.")
        evaluate_factorial(folder, protocol, report)
        return folder
    if min(args.updates, args.eval_every, args.batch_size, args.max_steps) < 1 or not math.isfinite(args.lr) or args.lr <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive budgets/rate and unique evaluation seeds.")
    for path in (args.manifest, args.probe_manifest):
        if not path.is_file():
            parser.error(f"Manifest not found: {path}")
    folder = (args.output_dir or OUTPUTS / "history_factorial" / f"factorial_{timestamp()}").resolve()
    folder.mkdir(parents=True, exist_ok=False)
    protocol = {"schema_version": 1, "model": "HistoryResidualBehaviorCloningPolicy", "input_slots": 5,
                "modes": list(MODES), "scales": list(SCALES), "updates_per_group": args.updates,
                "eval_every_updates": args.eval_every, "batch_size": args.batch_size, "lr": args.lr,
                "training_seed": args.seed, "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
                "probe_manifest": str(args.probe_manifest.resolve()), "probe_manifest_sha256": sha256(args.probe_manifest),
                "evaluation_seeds": args.seeds, "max_steps": args.max_steps, "save_video": args.save_video,
                "success_threshold": 0.95, "progress_loss_threshold": 0.05,
                "checkpoint_selection": "minimum complete validation MSE at fixed update schedule, including initialization",
                "primary_metric": "successes on the same development seeds", "secondary_metrics": ["mean_final_coverage", "mean_coverage_gain", "peak_to_final_drop"],
                "test_evaluated": False, "scope": "exploratory, one training seed, previously used development scenes"}
    write_json(folder / "protocol.json", protocol)
    report = {"schema_version": 1, "experiment_id": folder.name, "status": "training", "groups": {}, "test_evaluated": False}
    write_json(folder / "experiment.json", report)
    print("Factorial experiment:", folder, flush=True)
    try:
        configs = []
        for mode in MODES:
            command = ["--manifest", str(args.manifest), "--probe-manifest", str(args.probe_manifest),
                       "--updates", str(args.updates), "--eval-every", str(args.eval_every), "--batch-size", str(args.batch_size),
                       "--lr", str(args.lr), "--seed", str(args.seed), "--device", args.device,
                       "--observation-mode", mode, "--output-dir", str(folder / mode)]
            if args.data_root:
                command += ["--data-root", str(args.data_root)]
            run = train_fixed_budget(command)
            config = json.loads((run / "config.json").read_text(encoding="utf-8")); configs.append(config)
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            checkpoint = run / "best.pt"
            report["groups"][mode] = {"run": str(run), "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                                      "best_val_mse": summary["best_val_mse"], "best_optimizer_step": summary["best_optimizer_step"]}
            write_json(folder / "experiment.json", report)
        report["matched_training_fields"] = verify_matched_runs(*configs, expected_modes=MODES)
        report["status"] = "training_complete"
        write_json(folder / "experiment.json", report)
        if not args.train_only:
            evaluate_factorial(folder, protocol, report)
    except Exception as error:
        report.update(status="failed", error=repr(error))
        write_json(folder / "experiment.json", report)
        raise
    return folder


if __name__ == "__main__":
    main()
