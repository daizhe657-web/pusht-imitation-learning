"""步骤 6：使用 PyTorch 环境执行 python -m scripts.check_dataloader，验证批量读取。"""

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from robot_agent.dataset import PushTDataset
from robot_agent.data_io import PROJECT


def main():
    train = PushTDataset("train")
    val = PushTDataset("val")
    train_ids = {r["episode_index"] for r in train.episodes}
    val_ids = {r["episode_index"] for r in val.episodes}
    assert train_ids and val_ids and train_ids.isdisjoint(val_ids)
    print("Train episodes:", sorted(train_ids), "| samples:", len(train))
    print("Validation episodes:", sorted(val_ids), "| samples:", len(val))

    # Cross-check the cache against independently saved previews, including a
    # second episode (non-zero video offset) and a middle frame of episode 0.
    checks = 0
    for dataset in (train, val):
        start = 0
        for episode in dataset.episodes:
            for frame in (0, 80):
                preview = PROJECT / "outputs/samples" / (
                    f"episode_{episode['episode_index']:03d}_frame_{frame:04d}/sample.npz")
                if frame < episode["length"] and preview.exists():
                    sample = dataset[start + frame]
                    with np.load(preview) as reference:
                        np.testing.assert_allclose(sample["image"].numpy(),
                            reference["image"].transpose(2, 0, 1).astype(np.float32) / 255.0)
                        np.testing.assert_allclose(sample["state"].numpy(), reference["state"] / 512.0)
                        np.testing.assert_allclose(sample["action"].numpy(), reference["action"] / 512.0)
                    checks += 1
            start += episode["length"]
    assert checks > 0, "No saved preview available to cross-check alignment."
    print("Image/state/action alignment checks passed:", checks)

    loader = DataLoader(train, batch_size=4, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(42))
    batch = next(iter(loader))
    for name in ("image", "state", "action"):
        value = batch[name]
        assert value.dtype == torch.float32 and torch.isfinite(value).all()
        print(f"{name}: shape={list(value.shape)}, dtype={value.dtype}, "
              f"range=[{value.min().item():.4f}, {value.max().item():.4f}]")
    assert tuple(batch["image"].shape) == (4, 3, 96, 96)
    assert tuple(batch["state"].shape) == tuple(batch["action"].shape) == (4, 2)
    print("CUDA available:", torch.cuda.is_available())
    print("DataLoader check passed. No model has been trained.")
    result = {"train_samples": len(train), "val_samples": len(val),
              "train_episodes": sorted(train_ids), "val_episodes": sorted(val_ids),
              "preview_alignment_checks": checks, "batch_size": 4,
              "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()}
    output = PROJECT / "outputs" / "dataloader_check.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
