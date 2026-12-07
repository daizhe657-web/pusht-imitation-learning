"""读取已完成批次，绘制动作、实际位移、物体移动及覆盖率的时间曲线；不训练。"""

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone

from robot_agent.data_io import OUTPUTS
from robot_agent.failure_analysis import contained_path
from robot_agent.trajectory_diagnostics import diagnose_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 109], help="绘图种子；所有记录仍会量化")
    parser.add_argument("--tail-window", type=int, default=30)
    args = parser.parse_args()
    if not re.fullmatch(r"batch_\d{8}_\d{6}_\d{6}", args.batch_id):
        parser.error("Invalid batch ID.")
    if args.tail_window < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a window >= 2 and unique seeds.")
    folder = OUTPUTS / "batch_evaluations" / args.batch_id
    batch = json.loads((folder / "batch_summary.json").read_text(encoding="utf-8"))
    if batch["status"] != "complete" or batch["batch_id"] != args.batch_id:
        raise ValueError("A matching completed batch is required.")
    if not set(args.seeds).issubset(batch["seeds"]):
        parser.error("Selected plot seeds must be present in the batch.")
    metrics, plots, sources = [], {}, []
    identities = set()
    for entry in batch["episodes"]:
        path = contained_path(folder, entry["episode_summary"])
        trajectory = contained_path(folder, str(path.parent.relative_to(folder) / "trajectory.csv"))
        summary = json.loads(path.read_text(encoding="utf-8"))
        identity = (summary["policy"], summary["seed"])
        if identity != (entry["policy"], entry["seed"]) or identity in identities:
            raise ValueError("Duplicate or mismatched episode identity.")
        identities.add(identity)
        if summary["policy"] == "model" and summary["checkpoint"] != batch["checkpoint"]:
            raise ValueError("Episode checkpoint does not match the batch.")
        with trajectory.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        item, series = diagnose_trajectory(summary, rows, args.tail_window)
        metrics.append(item)
        if summary["policy"] == "model" and summary["seed"] in args.seeds:
            plots[summary["seed"]] = (series, float(summary["video_fps"]))
        sources.append({"policy": identity[0], "seed": identity[1],
                        "summary": str(path), "trajectory": str(trajectory),
                        "trajectory_sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest()})
    expected = {(policy, seed) for policy in batch["policies"] for seed in batch["seeds"]}
    if identities != expected or set(plots) != set(args.seeds):
        raise ValueError("The batch is missing expected episodes.")

    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output = OUTPUTS / "trajectory_diagnostics" / f"diagnostic_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "batch_id": args.batch_id, "checkpoint": batch["checkpoint"],
              "tail_window": args.tail_window, "plot_seeds": args.seeds,
              "definitions": {
                  "distance_unit": "PushT world coordinates, not 96x96 image pixels",
                  "requested_offset": "distance from current pusher position to requested target",
                  "actual_step": "pusher displacement after one env.step",
                  "near_static_tail": "Full final window: every pusher step <= 1 unit; block excursion <= 1 unit and 1 degree; coverage range <= 0.0001",
                  "large_turn": "Adjacent actual steps both > 1 unit, direction changes by more than 120 degrees",
                  "terminal_low_motion_steps": "Number of consecutive final pusher steps <= 1 unit"},
              "notes": ["Thresholds describe behavior; they do not prove contact, a root cause, or a need for history inputs.",
                        "Read-only analysis of existing development rollouts; no weights updated or independent test data loaded.",
                        "A moving pusher can still fail to push the object. Large turns can also be legitimate."],
              "episodes": metrics, "sources": sources}
    (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(4, len(args.seeds), figsize=(5.6 * len(args.seeds), 10),
                             sharex="col", squeeze=False, layout="constrained")
    for column, seed in enumerate(args.seeds):
        series, control_hz = plots[seed]
        axes[0, column].plot(series["step"], series["requested_offset"], color="#2563eb")
        axes[0, column].set_title(f"Model / seed {seed}")
        axes[0, column].set_ylabel("Requested offset (units)")
        axes[1, column].plot(series["step"], series["actual_step"], color="#ea580c")
        axes[1, column].axhline(1, color="gray", linestyle=":", label="1 unit / step")
        axes[1, column].set_ylabel("Actual pusher step (units)")
        axes[1, column].legend(fontsize=8)
        axes[2, column].plot(series["state_step"], series["block_drift"], color="#7c3aed")
        axes[2, column].set_ylabel("Block center from start (units)")
        axes[3, column].plot(series["state_step"], series["coverage"] * 100, color="#059669")
        axes[3, column].axhline(95, color="gray", linestyle="--", label="Success requires >95%")
        axes[3, column].set_ylim(-2, 102)
        axes[3, column].set_ylabel("Goal coverage (%)")
        axes[3, column].set_xlabel(f"Environment step ({control_hz:g} steps = 1 second)")
        axes[3, column].legend(fontsize=8)
        for row in range(4):
            ax = axes[row, column]
            ax.axvspan(max(0, len(series["step"]) - args.tail_window), len(series["step"]),
                       color="#94a3b8", alpha=0.15)
            ax.grid(alpha=0.2)
    fig.suptitle("Recorded behavior over time | shaded region: final diagnostic window")
    fig.savefig(output / "diagnostics.png", dpi=150)
    plt.close(fig)
    print("Existing rollouts only; no training performed.")
    print("seed | coverage start -> end | tail requested / actual | low-motion suffix | near-static tail")
    for item in metrics:
        if item["policy"] == "model":
            print(f"{item['seed']} | {item['initial_coverage']:.4f} -> {item['final_coverage']:.4f} | "
                  f"{item['tail_mean_requested_offset']:.4f} / {item['tail_mean_actual_step']:.4f} | "
                  f"{item['terminal_low_motion_steps']} | {item['near_static_tail']}")
    print("Output:", output)
    print("Chart:", output / "diagnostics.png")


if __name__ == "__main__":
    main()
