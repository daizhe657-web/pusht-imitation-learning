"""相同初始种子下比较模型与保持当前位置基线；为 Agent 提供结构化结果。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from robot_agent.data_io import OUTPUTS
from robot_agent.rollout import run_episode, timestamp
from robot_agent.current_policy import select_policy, use_isolated_runtime


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="默认使用当前策略；可显式选择历史权重")
    parser.add_argument('--device', choices=('cuda','cpu'))
    parser.add_argument('--sampler-seed', type=int)
    parser.add_argument('--batch-size', type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--execution-steps", type=int, help="每次规划后执行几步，本地序列默认 1，官方扩散默认 8")
    parser.add_argument("--temporal-ensemble", action="store_true")
    parser.add_argument("--ensemble-window", type=int)
    parser.add_argument("--ensemble-decay", type=float, default=0.01)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--gif", action="store_true", help="为视频额外生成可直接查看的 GIF")
    args = parser.parse_args()
    if args.max_steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("max-steps must be positive and seeds must be unique.")
    if args.gif and args.no_video:
        parser.error("--gif cannot be combined with --no-video.")
    selection = select_policy(args.checkpoint)
    if selection['backend'] == 'pretrained_diffusion':
        use_isolated_runtime('scripts.batch_evaluate', selection)
        if args.temporal_ensemble or args.ensemble_window is not None:
            parser.error('官方扩散策略不使用旧模型的时间集成参数。')
        from scripts.batch_diffusion_policy import main as diffusion_batch
        command=['--seeds',*[str(seed) for seed in args.seeds],'--max-steps',str(args.max_steps),
                 '--device',args.device or selection['device'],'--batch-size',str(args.batch_size),
                 '--sampler-seed',str(selection['sampler_seed'] if args.sampler_seed is None else args.sampler_seed)]
        if args.execution_steps is not None: command.extend(['--execution-steps', str(args.execution_steps)])
        if args.no_video: command.append('--no-video')
        if args.gif: command.append('--gif')
        return diffusion_batch(command)
    checkpoint = selection['checkpoint']
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    folder = OUTPUTS / "batch_evaluations" / f"batch_{timestamp()}"
    folder.mkdir(parents=True, exist_ok=False)
    policies = ["model", "hold_position"]
    report = {"schema_version": 1, "batch_id": folder.name, "status": "running",
              "checkpoint": str(checkpoint), "seeds": args.seeds, "max_steps": args.max_steps,
              "policies": policies, "save_video": not args.no_video, "save_gif": args.gif,
              "execution_steps_override": args.execution_steps,
              "temporal_ensemble": args.temporal_ensemble, "ensemble_window": args.ensemble_window,
              "ensemble_decay": args.ensemble_decay if args.temporal_ensemble else None,
              "episodes": [], "aggregate": {},
              "note": "A small fixed-seed pilot evaluation; results apply to these scenes and this horizon."}
    write_json(folder / "batch_summary.json", report)
    print("Batch:", folder, flush=True)
    print("Seeds:", args.seeds, "| maximum steps:", args.max_steps, flush=True)

    fields = ["policy", "seed", "steps", "success", "initial_success", "initial_coverage",
              "final_coverage", "max_coverage", "coverage_gain", "stop_reason",
              "episode_summary", "video", "gif_preview"]
    with (folder / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for seed in args.seeds:
            paired = []
            for policy in policies:
                print(f"Running policy={policy}, seed={seed} ...", flush=True)
                episode_dir = folder / policy / f"seed_{seed}"
                try:
                    result = run_episode(checkpoint_path=checkpoint, seed=seed,
                                         max_steps=args.max_steps, policy=policy,
                                         output_dir=episode_dir, save_video=not args.no_video,
                                         save_gif=args.gif, verbose=False,
                                         execution_steps=args.execution_steps if policy == "model" else None,
                                         temporal_ensemble=args.temporal_ensemble and policy == "model",
                                         ensemble_window=args.ensemble_window if policy == "model" else None,
                                         ensemble_decay=args.ensemble_decay)
                except Exception as error:
                    report.update(status="failed", error=repr(error),
                                  failed_episode={"policy": policy, "seed": seed})
                    write_json(folder / "batch_summary.json", report)
                    raise
                paired.append(result)
                row = {"policy": policy, "seed": seed, "steps": result["steps_executed"],
                       "success": result["success"], "initial_success": result["initial_success"],
                       "initial_coverage": result["initial_coverage"],
                       "final_coverage": result["final_coverage"], "max_coverage": result["max_coverage"],
                       "coverage_gain": result["coverage_gain"], "stop_reason": result["stop_reason"],
                       "episode_summary": str((episode_dir / "summary.json").relative_to(folder)),
                       "video": str((episode_dir / result["video"]).relative_to(folder)) if result["video"] else None,
                       "gif_preview": str((episode_dir / result["gif_preview"]).relative_to(folder)) if result["gif_preview"] else None}
                report["episodes"].append(row)
                writer.writerow(row)
                file.flush()
                write_json(folder / "batch_summary.json", report)
                print(f"  success={result['success']} | steps={result['steps_executed']} | "
                      f"coverage {result['initial_coverage']:.4f} -> {result['final_coverage']:.4f}", flush=True)

            # 同种子不仅要推杆位置一致，物体姿态和初始图片也要一致。
            if (paired[0]["initial_state"] != paired[1]["initial_state"]
                    or paired[0]["initial_image_sha256"] != paired[1]["initial_image_sha256"]
                    or paired[0]["environment_max_steps"] != paired[1]["environment_max_steps"]):
                report.update(status="failed", error=f"Initial scene mismatch for seed {seed}")
                write_json(folder / "batch_summary.json", report)
                raise RuntimeError(report["error"])

    for policy in policies:
        episodes = [row for row in report["episodes"] if row["policy"] == policy]
        successes = sum(row["success"] for row in episodes)
        report["aggregate"][policy] = {
            "episodes": len(episodes), "successes": successes,
            "success_rate": successes / len(episodes),
            "initially_successful_episodes": sum(row["initial_success"] for row in episodes),
            "mean_steps": float(np.mean([row["steps"] for row in episodes])),
            "mean_initial_coverage": float(np.mean([row["initial_coverage"] for row in episodes])),
            "mean_final_coverage": float(np.mean([row["final_coverage"] for row in episodes])),
            "mean_max_coverage": float(np.mean([row["max_coverage"] for row in episodes])),
            "mean_coverage_gain": float(np.mean([row["coverage_gain"] for row in episodes])),
        }
    report["status"] = "complete"
    report["paired_initial_states_verified"] = True
    write_json(folder / "batch_summary.json", report)
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["policy", *report["aggregate"]["model"].keys()])
        writer.writeheader()
        for policy, metrics in report["aggregate"].items():
            writer.writerow({"policy": policy, **metrics})
            print(f"{policy}: success {metrics['successes']}/{metrics['episodes']} "
                  f"({metrics['success_rate']:.1%}) | mean final coverage "
                  f"{metrics['mean_final_coverage']:.4f} | mean gain {metrics['mean_coverage_gain']:+.4f}", flush=True)
    print("Comparison:", folder / "comparison.csv")
    print("Agent-readable report:", folder / "batch_summary.json")


if __name__ == "__main__":
    main()
