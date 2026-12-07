"""检查两帧输入的时间顺序、轨迹边界、图像/状态对齐与当前动作标签；不训练。"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from robot_agent.data_io import OUTPUTS, ROOT
from robot_agent.dataset import PushTDataset
from robot_agent.history_dataset import PushTHistoryDataset


DEFAULT_MANIFEST = ROOT / "splits/nested_20_100_seed42/large_manifest.json"


def check_pair(dataset, index, record, frame):
    sample = dataset[index]
    expected = [max(0, frame - 1), frame]
    if sample["episode_index"] != record["episode_index"] or sample["history_frame_indices"].tolist() != expected:
        raise RuntimeError("Wrong episode, temporal order, or history padding.")
    folder = dataset.root / record["folder"]
    images, states, actions = (np.load(folder / f"{name}.npy", mmap_mode="r")
                               for name in ("images", "states", "actions"))
    for slot, source in enumerate(expected):
        reference_image = torch.from_numpy(np.ascontiguousarray(
            images[source].transpose(2, 0, 1), dtype=np.float32) / 255.0)
        reference_state = torch.from_numpy(np.array(states[source], copy=True) / dataset.scale)
        if not torch.equal(sample["image"][slot], reference_image) or not torch.equal(sample["state"][slot], reference_state):
            raise RuntimeError("Image or state does not match the recorded history frame.")
    reference_action = torch.from_numpy(np.array(actions[frame], copy=True) / dataset.scale)
    if not torch.equal(sample["action"], reference_action):
        raise RuntimeError("The label must be the CURRENT frame's action.")
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    datasets, checks = {}, 0
    for split in ("train", "val"):
        dataset = PushTHistoryDataset(split, manifest_path=args.manifest)
        original = PushTDataset(split, manifest_path=args.manifest)
        if not len(dataset) or len(dataset) != len(original) or dataset.episodes != original.episodes:
            raise RuntimeError("History inputs must preserve the sample population and episode split.")
        start = 0
        for record in dataset.episodes:
            length = record["length"]
            for frame in sorted({0, min(1, length - 1), length // 2, length - 1}):
                check_pair(dataset, start + frame, record, frame)
                checks += 1
            start += length
        datasets[split] = dataset
        print(f"{split}: {len(dataset.episodes)} episodes | {len(dataset)} samples (same as single-frame)")
    train_ids = {r["episode_index"] for r in datasets["train"].episodes}
    val_ids = {r["episode_index"] for r in datasets["val"].episodes}
    test_ids = set(manifest.get("test_episodes", []))
    if train_ids & val_ids or (train_ids | val_ids) & test_ids:
        raise RuntimeError("Training, validation and reserved test episodes overlap.")

    batch = next(iter(DataLoader(datasets["train"], batch_size=4, shuffle=True, num_workers=0,
                                generator=torch.Generator().manual_seed(42))))
    expected_shapes = {"image": (4, 2, 3, 96, 96), "state": (4, 2, 2), "action": (4, 2)}
    for key, shape in expected_shapes.items():
        value = batch[key]
        if tuple(value.shape) != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise RuntimeError(f"Invalid batch tensor: {key}")
        print(f"{key}: {list(value.shape)} | {value.dtype}")
    if batch["image"].min() < 0 or batch["image"].max() > 1:
        raise RuntimeError("RGB inputs must be normalized into [0, 1].")

    first = datasets["train"].episodes[0]
    frame = min(80, first["length"] - 1)
    example = check_pair(datasets["train"], frame, first, frame)
    first_sample = datasets["train"][0]
    print("Boundary and image/state/action alignment checks passed:", checks)
    print(f"Example: episode {first['episode_index']}, current frame {frame}, history {example['history_frame_indices'].tolist()}")
    print("Episode start history:", first_sample["history_frame_indices"].tolist())
    print("Label: current-frame demonstration target, not a future action.")
    print(f"Reserved test episodes: {len(test_ids)}; not loaded.")

    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output = OUTPUTS / "history_checks" / f"check_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    report = {"manifest": str(args.manifest.resolve()), "history_steps": 2,
              "history_order": "oldest_to_current", "start_padding": "repeat_episode_first_frame",
              "label": "action_at_current_frame", "alignment_checks": checks,
              "train_samples": len(datasets["train"]), "val_samples": len(datasets["val"]),
              "train_episodes": sorted(train_ids), "val_episodes": sorted(val_ids),
              "test_episodes_reserved": sorted(test_ids), "test_loaded": False,
              "batch_shapes": {key: list(value) for key, value in expected_shapes.items()},
              "example": {"episode_index": first["episode_index"], "frame_index": frame,
                          "history_frame_indices": example["history_frame_indices"].tolist()},
              "training_performed": False}
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    os.environ["MPLCONFIGDIR"] = str(OUTPUTS / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    for slot, ax in enumerate(axes):
        image = example["image"][slot].permute(1, 2, 0).numpy()
        state = example["state"][slot].numpy() * datasets["train"].scale
        ax.imshow(image, extent=(0, 512, 512, 0))
        ax.scatter(*state, color="#2563eb", s=35, label="Pusher position")
        ax.set_title(f"{'Previous' if slot == 0 else 'Current'} / frame {example['history_frame_indices'][slot].item()}")
        ax.set_xlim(0, 512); ax.set_ylim(512, 0)
        if slot == 1:
            action = example["action"].numpy() * datasets["train"].scale
            ax.scatter(*action, color="#ef4444", marker="x", s=65, label="Current action label")
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Episode {first['episode_index']}: two observations -> one current action label")
    fig.savefig(output / "two_frame_example.png", dpi=150)
    plt.close(fig)
    print("History DataLoader check passed. No model has been trained.")
    print("Output:", output)
    print("Preview:", output / "two_frame_example.png")


if __name__ == "__main__":
    main()
