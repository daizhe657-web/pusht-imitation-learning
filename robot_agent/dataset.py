"""PyTorch Dataset reading the local cache; no video dependencies or downloads."""

import bisect
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data_io import ROOT
from .data_splits import validate_episode_manifest

class PushTDataset(Dataset):
    def __init__(self, split="train", root=None, manifest_path=None):
        self.root = Path(root) if root else ROOT / "cache"
        # 分析旧实验时可使用其保存的划分，避免当前缓存扩容后改变评测样本。
        manifest_file = Path(manifest_path) if manifest_path else self.root / "manifest.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        validate_episode_manifest(manifest)
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'.")
        self.scale = float(manifest["position_scale"])
        ids = set(manifest[f"{split}_episodes"])
        self.episodes = [r for r in manifest["episodes"] if r["episode_index"] in ids]
        self.ends = np.cumsum([r["length"] for r in self.episodes]).tolist()
        self._arrays = {}

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_position = bisect.bisect_right(self.ends, index)
        start = 0 if episode_position == 0 else self.ends[episode_position - 1]
        frame = index - start
        episode = self.episodes[episode_position]
        episode_id = episode["episode_index"]
        if episode_id not in self._arrays:
            folder = self.root / episode["folder"]
            self._arrays[episode_id] = tuple(
                np.load(folder / f"{name}.npy", mmap_mode="r")
                for name in ("images", "states", "actions")
            )
        images, states, actions = self._arrays[episode_id]
        # CNN input: HWC uint8 -> CHW float32, pixel values in [0, 1].
        image = np.ascontiguousarray(images[frame].transpose(2, 0, 1), dtype=np.float32) / 255.0
        return {
            "image": torch.from_numpy(image),
            "state": torch.from_numpy(np.array(states[frame], copy=True) / self.scale),
            "action": torch.from_numpy(np.array(actions[frame], copy=True) / self.scale),
            "episode_index": episode_id,
            "frame_index": frame,
        }
