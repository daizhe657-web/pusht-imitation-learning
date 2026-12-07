"""比较同一离线观测下的示范/模型动作幅度，并索引批量评测的失败案例。"""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS
from robot_agent.failure_analysis import LABELS, analyze_episode, vector_statistics, index_batch_failures
from robot_agent.policy_inputs import make_policy, make_policy_dataset
from robot_agent.action_sequence import first_action


def find_batch():
    for path in sorted((OUTPUTS / "batch_evaluations").glob("batch_*/batch_summary.json"), reverse=True):
        if json.loads(path.read_text(encoding="utf-8"))["status"] == "complete":
            return path.parent
    raise FileNotFoundError("No completed batch evaluation found.")


def plot_distributions(values, destination):
    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, split in zip(axes, ("train", "val")):
        demo, prediction = values[split]
        for vectors, label, color in [(demo, "Demonstration", "#2563eb"),
                                       (prediction, "Model on same observations", "#ea580c")]:
            distances = np.sort(np.linalg.norm(vectors, axis=1))
            fractions = np.arange(1, len(distances) + 1) / len(distances)
            ax.step(distances, fractions, where="post", label=label, color=color)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("Target offset distance (world units; symlog scale)")
        ax.set_ylabel("Fraction of samples at or below this distance")
        ax.set_title(f"{split}: {len(demo)} observations")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.2, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Action magnitude comparison on identical recorded observations")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, help="批次目录；默认最近完成的批次")
    args = parser.parse_args()
    batch_dir = (args.batch or find_batch()).resolve()
    batch = json.loads((batch_dir / "batch_summary.json").read_text(encoding="utf-8"))
    if batch["status"] != "complete":
        raise ValueError("Analyze a completed batch evaluation.")
    checkpoint_path = Path(batch["checkpoint"])
    if batch.get('policy_backend')=='pretrained_diffusion' or checkpoint_path.suffix=='.safetensors':
        result=index_batch_failures(batch_dir)
        print('已索引当前扩散策略的闭环失败案例：',sum(result['counts'].get('model',{}).values()))
        print('官方权重未使用本地冻结数据划分，本次只分析闭环记录，不混入旧模型的离线 MSE 指标。')
        print('索引：',batch_dir/'analysis/failure_cases.json')
        return
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = make_policy(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    manifest_path = checkpoint_path.parent / "data_manifest.json"
    output = batch_dir / "analysis"
    output.mkdir(exist_ok=True)
    report = {"schema_version": 1, "batch_id": batch["batch_id"],
              "checkpoint": str(checkpoint_path), "model": config["model"],
              "checkpoint_epoch": checkpoint["epoch"], "data_manifest": str(manifest_path),
              "distance_definition": "Euclidean norm of target minus current pusher position",
              "units": "PushT world coordinate units", "offline": {}, "closed_loop": {},
              "notes": ["Offline expert/model offsets use the same recorded observations.",
                        "Closed-loop states have no expert action labels.",
                        "Small action magnitude is an observation, not proof of the sole failure cause."]}
    values = {}
    fields = ["split", "episode_index", "frame_index", "demo_dx", "demo_dy",
              "model_dx", "model_dy", "demo_distance", "model_distance"]
    with (output / "offline_actions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "val"):
            dataset = make_policy_dataset(split, config, manifest_path)
            ids = sorted(r["episode_index"] for r in dataset.episodes)
            if ids != sorted(config[f"{split}_episodes"]) or dataset.scale != config["position_scale"]:
                raise ValueError("Dataset split or coordinate scale disagrees with checkpoint.")
            demonstrations, predictions = [], []
            with torch.no_grad():
                for data in DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0):
                    predicted_target = first_action(model(data["image"], data["state"]))
                    # 模型对外已输出目标坐标，减去当前位置才得到位移。
                    current_state = data["state"][:, -1, :] if data["state"].ndim == 3 else data["state"]
                    demo = ((data["action"] - current_state) * dataset.scale).numpy()
                    prediction = ((predicted_target - current_state) * dataset.scale).numpy()
                    demonstrations.append(demo)
                    predictions.append(prediction)
                    for i in range(len(demo)):
                        writer.writerow({"split": split, "episode_index": data["episode_index"][i].item(),
                                         "frame_index": data["frame_index"][i].item(),
                                         "demo_dx": float(demo[i, 0]), "demo_dy": float(demo[i, 1]),
                                         "model_dx": float(prediction[i, 0]), "model_dy": float(prediction[i, 1]),
                                         "demo_distance": float(np.linalg.norm(demo[i])),
                                         "model_distance": float(np.linalg.norm(prediction[i]))})
            demo = np.concatenate(demonstrations)
            prediction = np.concatenate(predictions)
            demo_stats = vector_statistics(demo)
            prediction_stats = vector_statistics(prediction)
            report["offline"][split] = {
                "episodes": ids, "demonstration": demo_stats, "model": prediction_stats,
                "mean_distance_ratio": prediction_stats["mean_distance"] / demo_stats["mean_distance"]
                if demo_stats["mean_distance"] else None}
            values[split] = (demo, prediction)
            print(f"{split}: demo mean/median={demo_stats['mean_distance']:.3f}/{demo_stats['median_distance']:.3f} | "
                  f"model mean/median={prediction_stats['mean_distance']:.3f}/{prediction_stats['median_distance']:.3f}", flush=True)

    thresholds = {"position_threshold": 1.0, "angle_threshold_degrees": 1.0, "coverage_threshold": 0.0001}
    cases = []
    offsets = {}
    realized_steps = {}
    for episode in batch["episodes"]:
        case, requested, realized = analyze_episode(batch_dir, episode, **thresholds)
        policy = episode["policy"]
        offsets.setdefault(policy, []).append(requested)
        realized_steps.setdefault(policy, []).append(realized)
        if not case["success"]:
            cases.append(case)
    counts = {}
    for policy in batch["policies"]:
        counts[policy] = dict(Counter(case["label"] for case in cases if case["policy"] == policy))
        report["closed_loop"][policy] = {
            "requested_offset": vector_statistics(np.concatenate(offsets[policy])),
            "realized_step": vector_statistics(np.concatenate(realized_steps[policy]))}
    report["failure_counts"] = counts
    failure_index = {"schema_version": 1, "batch_id": batch["batch_id"],
                     "batch_directory": str(batch_dir), "thresholds": thresholds,
                     "labels": LABELS, "counts": counts, "failures": cases,
                     "note": "Labels describe recorded phenomena, not causal explanations or proof of contact."}
    (output / "failure_cases.json").write_text(json.dumps(failure_index, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "displacement_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_distributions(values, output / "displacement_distributions.png")
    print("Failure labels:", json.dumps(counts, ensure_ascii=False))
    print("Batch analyzed:", batch_dir)
    print("Reports:", output)


if __name__ == "__main__":
    main()
