"""同网络、同初始化、同预算：重复当前帧控制组与真实两帧历史组。"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from robot_agent.data_io import OUTPUTS, ROOT
from scripts.train_fixed_budget import main as train_fixed_budget


def save_report(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


def verify_matched_runs(control, history, expected_modes=("repeat_current", "two_frame")):
    common = ("model", "parameters", "initial_parameters_sha256", "optimizer_steps",
              "eval_every_updates", "batch_size", "training_examples_seen", "sampler", "lr", "seed",
              "device", "torch_version", "optimizer", "loss", "position_scale", "data_root",
              "train_episodes", "val_episodes", "test_episodes_reserved", "train_samples", "val_samples",
              "probe_manifest", "image_probe_indices", "history_steps", "history_order", "history_padding")
    for key in common:
        if control[key] != history[key]:
            raise ValueError(f"Comparison settings differ: {key}")
    if (control["observation_mode"], history["observation_mode"]) != tuple(expected_modes):
        raise ValueError(f"Expected observation modes: {expected_modes}")
    return list(common)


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
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if min(args.updates, args.eval_every, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Budgets and learning rate must be positive.")
    # 在创建实验目录前核对输入文件存在，避免把输入错误误当作运行中的实验。
    for path in (args.manifest, args.probe_manifest):
        if not path.is_file():
            parser.error(f"Manifest not found: {path}")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    folder = (args.output_dir or (OUTPUTS / "history_experiments" / f"history_{stamp}")).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "experiment_id": folder.name, "status": "starting",
              "hypothesis": "Adding the preceding recorded image and position may reduce closed-loop stagnation.",
              "manifest": str(args.manifest.resolve()), "updates_per_group": args.updates,
              "group_order": ["repeat_current", "two_frame"], "groups": {},
              "closed_loop_evaluated": False, "test_evaluated": False,
              "note": "Both groups use the same two-slot network; only the preceding observation differs. Validation MSE is not task success."}
    save_report(folder / "experiment.json", report)
    print("Experiment:", folder, flush=True)
    print("Both groups train from scratch. Reserved test episodes remain unused.", flush=True)
    configs = []
    try:
        for mode in report["group_order"]:
            report["status"] = f"training_{mode}"
            save_report(folder / "experiment.json", report)
            print(f"\n=== Training group: {mode} ===", flush=True)
            command = ["--manifest", str(args.manifest), "--probe-manifest", str(args.probe_manifest),
                       "--updates", str(args.updates), "--eval-every", str(args.eval_every),
                       "--batch-size", str(args.batch_size), "--lr", str(args.lr), "--seed", str(args.seed),
                       "--device", args.device, "--observation-mode", mode,
                       "--output-dir", str(folder / mode)]
            if args.data_root:
                command += ["--data-root", str(args.data_root)]
            run = train_fixed_budget(command)
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            if summary["optimizer_steps"] != args.updates or not summary["parameters_updated"]:
                raise ValueError("Incomplete training or no parameter update.")
            configs.append(config)
            report["groups"][mode] = {"run": str(run), "best_checkpoint": str(run / "best.pt"),
                                      "last_checkpoint": str(run / "last.pt"),
                                      "best_val_mse": summary["best_val_mse"],
                                      "best_optimizer_step": summary["best_optimizer_step"]}
            save_report(folder / "experiment.json", report)
        report["matched_fields_verified"] = verify_matched_runs(*configs)
        manifests = [json.loads((folder / mode / "data_manifest.json").read_text(encoding="utf-8"))
                     for mode in report["group_order"]]
        if manifests[0] != manifests[1]:
            raise ValueError("Archived data manifests differ between groups.")
        report["status"] = "training_complete"
        save_report(folder / "experiment.json", report)
    except Exception as error:
        report.update(status="failed", error=repr(error))
        save_report(folder / "experiment.json", report)
        raise
    lines = ["# Two-frame history experiment: training complete", "",
             "Both groups use identical architecture, initialization, sample population, sampler seed, update budget and validation schedule.",
             "The control repeats the current image and position; the treatment uses preceding and current observations.", "",
             "| Group | Best validation MSE | Selected update |", "|---|---:|---:|"]
    for mode, group in report["groups"].items():
        lines.append(f"| {mode} | {group['best_val_mse']:.9f} | {group['best_optimizer_step']} |")
    lines += ["", "No closed-loop evaluation was performed by this command. These losses do not establish task success or a benefit from history.",
              "Reserved test trajectories were not loaded for training or checkpoint selection.", "",
              "Next: evaluate each group's best.pt on the same development seeds and horizon with scripts.batch_evaluate."]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nMatched comparison checks passed. Both groups have completed training.", flush=True)
    for mode, group in report["groups"].items():
        print(f"{mode}: best validation MSE {group['best_val_mse']:.7f} at update {group['best_optimizer_step']}", flush=True)
        print("Checkpoint:", group["best_checkpoint"], flush=True)
    print("Experiment report:", folder / "experiment.json", flush=True)
    print("Next evaluate both checkpoints on the same scenes; MSE is not a success rate.", flush=True)
    return folder


if __name__ == "__main__":
    main()
