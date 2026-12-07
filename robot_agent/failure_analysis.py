"""根据轨迹标注可观察的失败现象，不把现象自动当成原因。"""

import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np


LABELS = {
    "object_static": "物体未明显移动",
    "coverage_worsened": "物体移动但最终覆盖率下降",
    "incomplete_progress": "最终覆盖率改善但未成功",
    "temporary_progress_lost": "中途有进展但最后丢失",
    "moved_without_progress": "物体移动但覆盖率未改善",
}


def vector_statistics(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Expected non-empty finite [N, 2] vectors.")
    norms = np.linalg.norm(vectors, axis=1)
    return {"samples": len(norms), "mean_distance": float(norms.mean()),
            "median_distance": float(np.median(norms)),
            "p90_distance": float(np.quantile(norms, 0.9)),
            "max_distance": float(norms.max()),
            "fraction_below_2": float(np.mean(norms < 2)),
            "mean_vector_xy": vectors.mean(axis=0).tolist()}


def contained_path(folder, relative):
    folder = Path(folder).resolve()
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"Evidence path leaves batch directory: {relative}")
    return path


def analyze_episode(batch_dir, row, *, position_threshold=1.0,
                    angle_threshold_degrees=1.0, coverage_threshold=0.0001):
    path = contained_path(batch_dir, row["episode_summary"])
    summary = json.loads(path.read_text(encoding="utf-8"))
    trajectory_path = path.with_name("trajectory.csv")
    with trajectory_path.open(newline="", encoding="utf-8") as file:
        steps = list(csv.DictReader(file))
    if len(steps) != summary["steps_executed"] or summary["seed"] != row["seed"]:
        raise ValueError("Episode summary does not match its trajectory.")
    before = np.array([[float(r["before_x"]), float(r["before_y"])] for r in steps])
    after = np.array([[float(r["after_x"]), float(r["after_y"])] for r in steps])
    targets = np.array([[float(r["target_x"]), float(r["target_y"])] for r in steps])
    block = np.array([[float(r["block_x"]), float(r["block_y"]), float(r["block_angle"])] for r in steps])
    initial_block = np.asarray(summary["initial_block_pose"])
    max_translation = float(np.linalg.norm(block[:, :2] - initial_block[:2], axis=1).max())
    angle_difference = block[:, 2] - initial_block[2]
    rotation = np.abs(np.arctan2(np.sin(angle_difference), np.cos(angle_difference)))
    max_rotation = float(np.degrees(rotation).max())
    gain = summary["final_coverage"] - summary["initial_coverage"]
    max_gain = summary["max_coverage"] - summary["initial_coverage"]
    if summary["success"]:
        label = "success"
    elif max_translation <= position_threshold and max_rotation <= angle_threshold_degrees:
        label = "object_static"
    elif gain < -coverage_threshold:
        label = "coverage_worsened"
    elif gain > coverage_threshold:
        label = "incomplete_progress"
    elif max_gain > coverage_threshold:
        label = "temporary_progress_lost"
    else:
        label = "moved_without_progress"

    evidence = {"steps": len(steps), "initial_coverage": summary["initial_coverage"],
                "final_coverage": summary["final_coverage"], "coverage_gain": gain,
                "max_coverage_gain": max_gain, "max_block_translation": max_translation,
                "max_block_rotation_degrees": max_rotation,
                "requested_offset": vector_statistics(targets - before),
                "realized_step": vector_statistics(after - before),
                "pusher_path_length": float(np.linalg.norm(after - before, axis=1).sum())}
    case = {"case_id": f"{Path(batch_dir).name}/{row['policy']}/seed_{row['seed']}",
            "policy": row["policy"], "seed": row["seed"], "success": summary["success"],
            "label": label, "label_description": LABELS.get(label, "任务成功"),
            "evidence": evidence,
            "source_summary": str(path), "trajectory": str(trajectory_path),
            "video": str(contained_path(batch_dir, row["video"])) if row.get("video") else None,
            "gif_preview": str(contained_path(batch_dir, row["gif_preview"])) if row.get("gif_preview") else None}
    return case, targets - before, after - before


def index_batch_failures(batch_dir):
    """Index closed-loop evidence for any policy, without loading weights or datasets."""
    folder = Path(batch_dir).resolve()
    batch = json.loads((folder / 'batch_summary.json').read_text(encoding='utf-8'))
    if batch['status'] != 'complete':
        raise ValueError('Only completed batches can be indexed.')
    thresholds = {'position_threshold': 1.0, 'angle_threshold_degrees': 1.0, 'coverage_threshold': .0001}
    cases = [analyze_episode(folder, row, **thresholds)[0] for row in batch['episodes']]
    failures = [case for case in cases if not case['success']]
    result = {'schema_version': 1, 'batch_id': batch['batch_id'], 'batch_directory': str(folder),
              'thresholds': thresholds, 'labels': LABELS,
              'counts': {policy: dict(Counter(c['label'] for c in failures if c['policy'] == policy)) for policy in batch['policies']},
              'failures': failures,
              'note': 'Labels describe observations, not causal explanations. No offline expert labels are inferred.'}
    destination = folder / 'analysis'
    destination.mkdir(exist_ok=True)
    (destination / 'failure_cases.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result
