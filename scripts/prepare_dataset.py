"""Prepare a synchronized RGB cache using the robot-agent environment.

步骤 5：python -m scripts.prepare_dataset --max-episodes 4
For expanded experiments, use --output-manifest and prepare_expanded_splits;
the default one-validation-episode split is retained only for the introductory workflow.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from robot_agent.data_io import ROOT, VIDEO_KEY, download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-episodes", type=int, default=4)
    parser.add_argument("--output-manifest", type=Path, help="另存清单，保留默认缓存划分")
    parser.add_argument("--reuse-cache", action="store_true", help="检查来源和数组后复用已有轨迹缓存")
    args = parser.parse_args()
    if args.max_episodes < 2:
        parser.error("At least two episodes are needed for an episode-level split.")

    info_path = ROOT / "info.json"
    if not info_path.exists():
        info_path = download("meta/info.json")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    metadata_path = download("meta/episodes/chunk-000/file-000.parquet")
    metadata = sorted(pq.read_table(metadata_path).to_pylist(),
                      key=lambda item: item["episode_index"])
    if len(metadata) < args.max_episodes:
        raise ValueError("Requested episodes exceed the downloaded metadata shard.")
    metadata = metadata[:args.max_episodes]
    fps = float(info["features"][VIDEO_KEY]["video_info"]["video.fps"])
    shape = tuple(info["features"][VIDEO_KEY]["shape"])
    output = ROOT / "cache"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    legacy_records = {}
    if (output / "manifest.json").is_file():
        legacy_records = {record["episode_index"]: record for record in json.loads((output / "manifest.json").read_text(encoding="utf-8"))["episodes"]}
    tables = {}
    capture = None
    current_video = None
    next_video_frame = 0

    try:
        for episode in metadata:
            episode_id = episode["episode_index"]
            key = (episode["data/chunk_index"], episode["data/file_index"])
            if key not in tables:
                legacy = ROOT / "file-000.parquet"
                path = legacy if key == (0, 0) and legacy.exists() else download(
                    info["data_path"].format(chunk_index=key[0], file_index=key[1]))
                grouped = {}
                for row in pq.read_table(path).to_pylist():
                    grouped.setdefault(row["episode_index"], []).append(row)
                tables[key] = grouped
            rows = tables[key].get(episode_id, [])
            rows.sort(key=lambda row: row["frame_index"])
            count = episode["length"]
            if len(rows) != count or [r["frame_index"] for r in rows] != list(range(count)):
                raise ValueError(f"Missing or duplicate rows in episode {episode_id}.")
            video = download(info["video_path"].format(
                video_key=VIDEO_KEY,
                chunk_index=episode[f"videos/{VIDEO_KEY}/chunk_index"],
                file_index=episode[f"videos/{VIDEO_KEY}/file_index"]))
            offset = episode[f"videos/{VIDEO_KEY}/from_timestamp"]
            targets_float = np.array([offset + r["timestamp"] for r in rows]) * fps
            targets = np.rint(targets_float).astype(np.int64)
            if np.max(np.abs(targets_float - targets)) > 0.01:
                raise ValueError("A timestamp does not match the video frame grid.")
            if not np.all(np.diff(targets) == 1):
                raise ValueError("This introductory cache expects consecutive video frames.")
            states = np.asarray([r["observation.state"] for r in rows], dtype=np.float32)
            actions = np.asarray([r["action"] for r in rows], dtype=np.float32)
            folder = output / f"episode_{episode_id:03d}"
            record = {"episode_index": episode_id, "length": count,
                      "folder": folder.name, "video_source": str(video.relative_to(ROOT)),
                      "video_from_frame": int(targets[0])}
            marker = folder / "cache_metadata.json"
            origin = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else legacy_records.get(episode_id)
            reusable = False
            if args.reuse_cache and origin == record:
                try:
                    cached_images = np.load(folder / "images.npy", mmap_mode="r")
                    cached_states = np.load(folder / "states.npy", mmap_mode="r")
                    cached_actions = np.load(folder / "actions.npy", mmap_mode="r")
                    reusable = (cached_images.shape == (count, *shape) and cached_images.dtype == np.uint8
                                and cached_states.dtype == cached_actions.dtype == np.float32
                                and np.array_equal(cached_states, states) and np.array_equal(cached_actions, actions))
                    del cached_images, cached_states, cached_actions
                except (OSError, ValueError):
                    reusable = False
            if reusable:
                marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
                records.append(record)
                print(f"Reused episode {episode_id}: {count} frames", flush=True)
                continue
            if video != current_video or targets[0] < next_video_frame:
                if capture is not None:
                    capture.release()
                capture = cv2.VideoCapture(str(video))
                current_video = video
                next_video_frame = 0
                if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
                    raise RuntimeError("Cannot open video with the expected FPS.")
            while next_video_frame < targets[0]:
                if not capture.grab():
                    raise RuntimeError("Video ended while skipping to the next episode.")
                next_video_frame += 1

            # Arrays contain original RGB pixels, never the annotated previews.
            images = np.empty((count, *shape), dtype=np.uint8)
            for i in range(count):
                ok, bgr = capture.read()
                if not ok or bgr.shape != shape:
                    raise RuntimeError(f"Invalid video frame in episode {episode_id}, frame {i}.")
                images[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                next_video_frame += 1
            if states.shape != (count, 2) or actions.shape != (count, 2):
                raise ValueError("Expected two-dimensional states and actions.")
            folder.mkdir(exist_ok=True)
            for name, array in [("images", images), ("states", states), ("actions", actions)]:
                np.save(folder / f"{name}.npy", array)
            marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
            records.append(record)
            print(f"Cached episode {episode_id}: {count} frames", flush=True)
    finally:
        if capture is not None:
            capture.release()

    # Fix the split by complete episodes so adjacent frames never leak across sets.
    seed = 42
    ids = [r["episode_index"] for r in records]

    # 固定轨迹 3 用于验证
    val_ids = [3]

    # 其余轨迹用于训练
    train_ids = [
        episode_id
        for episode_id in ids
        if episode_id not in val_ids
    ]

    if not set(val_ids).issubset(ids):
        raise ValueError("准备的数据必须包含验证轨迹 3")
    manifest = {"dataset": "lerobot/pusht", "image_layout": "NHWC", "color": "RGB",
                "position_scale": 512.0, "split_seed": seed, "episodes": records,
                "train_episodes": sorted(train_ids),
                "val_episodes": sorted(val_ids)}
    destination = args.output_manifest.resolve() if args.output_manifest else output / "manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(destination)
    print("Train episodes:", manifest["train_episodes"])
    print("Validation episodes:", manifest["val_episodes"])
    print("Manifest:", destination)
    print("This is a cache inventory/introductory split; expanded experiments use frozen multi-episode splits.")


if __name__ == "__main__":
    main()
