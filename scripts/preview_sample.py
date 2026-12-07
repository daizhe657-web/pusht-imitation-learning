"""Read a synchronized PushT image/state/action sample without installing LeRobot.

步骤 4：python -m scripts.preview_sample --episode 0 --frame 0
All downloads and generated files stay inside this D-drive project.
"""

import argparse
import json

import cv2
import numpy as np
import pyarrow.parquet as pq

from robot_agent.data_io import PROJECT, ROOT, VIDEO_KEY, download


def write_png(path, bgr):
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()

    info = json.loads(download("info.json" if (ROOT / "info.json").exists()
                               else "meta/info.json").read_text(encoding="utf-8"))
    metadata_path = download("meta/episodes/chunk-000/file-000.parquet")
    episodes = pq.read_table(metadata_path).to_pylist()
    metadata = next((r for r in episodes if r["episode_index"] == args.episode), None)
    if metadata is None:
        raise ValueError(f"Episode {args.episode} is absent from the downloaded index.")
    if not 0 <= args.frame < metadata["length"]:
        raise ValueError(f"Frame must be between 0 and {metadata['length'] - 1}.")

    data_relative = info["data_path"].format(
        chunk_index=metadata["data/chunk_index"],
        file_index=metadata["data/file_index"],
    )
    # Reuse the flattened Parquet file from the previous learning step.
    legacy = ROOT / "file-000.parquet"
    use_legacy = (metadata["data/chunk_index"], metadata["data/file_index"]) == (0, 0)
    data_path = legacy if use_legacy and legacy.is_file() else download(data_relative)
    rows = pq.read_table(data_path, filters=[
        ("episode_index", "=", args.episode), ("frame_index", "=", args.frame)
    ]).to_pylist()
    if len(rows) != 1:
        raise ValueError(f"Expected one matching data row, found {len(rows)}.")
    row = rows[0]

    video_relative = info["video_path"].format(
        video_key=VIDEO_KEY,
        chunk_index=metadata[f"videos/{VIDEO_KEY}/chunk_index"],
        file_index=metadata[f"videos/{VIDEO_KEY}/file_index"],
    )
    video_path = download(video_relative)
    # A v3 video can contain many episodes. Each row's timestamp starts at zero
    # within its own episode, so add that episode's offset into the shared video.
    offset = metadata[f"videos/{VIDEO_KEY}/from_timestamp"]
    timestamp = offset + row["timestamp"]
    fps = float(info["features"][VIDEO_KEY]["video_info"]["video.fps"])
    video_frame_index = round(timestamp * fps)
    if abs(timestamp * fps - video_frame_index) > 0.01:
        raise ValueError("The sample timestamp is not on the video frame grid.")

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError("OpenCV cannot open the downloaded video.")
        if abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
            raise ValueError("Video FPS disagrees with the dataset metadata.")
        # Sequential decoding avoids inaccurate keyframe seeking for this preview.
        for _ in range(video_frame_index):
            if not capture.grab():
                raise RuntimeError("Video ended before the requested frame.")
        ok, bgr = capture.read()
        if not ok:
            raise RuntimeError("Cannot decode video frame; check OpenCV codec support.")
    finally:
        capture.release()

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    expected_shape = tuple(info["features"][VIDEO_KEY]["shape"])
    if rgb.shape != expected_shape:
        raise ValueError(f"Unexpected image shape: {rgb.shape}; expected {expected_shape}.")
    state = np.asarray(row["observation.state"], dtype=np.float32)
    action = np.asarray(row["action"], dtype=np.float32)
    if state.shape != (2,) or action.shape != (2,):
        raise ValueError("Expected a two-dimensional state and action.")

    output = PROJECT / "outputs" / "samples" / f"episode_{args.episode:03d}_frame_{args.frame:04d}"
    output.mkdir(parents=True, exist_ok=True)
    write_png(output / "image.png", bgr)
    np.savez_compressed(output / "sample.npz", image=rgb, state=state, action=action)

    # Preview annotations are separate from the unmodified training image.
    preview = cv2.resize(bgr, (576, 576), interpolation=cv2.INTER_NEAREST)
    scale = 576 / 512  # PushT positions are in the 512 x 512 world coordinate system.
    current = tuple(np.rint(state * scale).astype(int))
    target = tuple(np.rint(action * scale).astype(int))
    cv2.circle(preview, current, 9, (0, 150, 0), 2)
    cv2.drawMarker(preview, target, (0, 0, 220), cv2.MARKER_CROSS, 18, 2)
    cv2.arrowedLine(preview, current, target, (0, 0, 220), 2, tipLength=0.25)
    panel = np.full((120, 576, 3), 255, dtype=np.uint8)
    lines = [f"Episode {args.episode} / frame {args.frame}",
             f"Green: current [{state[0]:.2f}, {state[1]:.2f}]",
             f"Red: target [{action[0]:.2f}, {action[1]:.2f}]",
             f"Video frame {video_frame_index} / time {timestamp:.2f}s"]
    for i, line in enumerate(lines):
        cv2.putText(panel, line, (12, 24 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (35, 35, 35), 1, cv2.LINE_AA)
    write_png(output / "preview.png", np.vstack([preview, panel]))

    record = {
        "dataset": "lerobot/pusht", "episode_index": args.episode,
        "frame_index": args.frame, "episode_length": metadata["length"],
        "episode_timestamp": row["timestamp"], "video_offset_seconds": offset,
        "video_timestamp": timestamp, "video_frame_index": video_frame_index,
        "video_source": video_relative, "video_fps": fps,
        "image_shape_hwc": list(rgb.shape), "image_color_order": "RGB",
        "observation.state": state.tolist(), "action": action.tolist(),
    }
    (output / "sample.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    print(f"Saved: {output}")
    print("image.png = original image; preview.png = annotated display")
    print("sample.npz = RGB image + state + action; sample.json = source metadata")


if __name__ == "__main__":
    main()
