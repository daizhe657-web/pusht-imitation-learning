"""同一轨迹内的历史观测：从旧到新排列，答案始终为当前帧的动作。"""

import torch

from .dataset import PushTDataset
from .history_indices import history_frame_indices


class PushTHistoryDataset(PushTDataset):
    """单样本 image=[T,3,96,96]、state=[T,2]、action=[2]。

    不足 T 帧时重复本轨迹第 0 帧，保留原来的样本数量与 train/val 划分。
    history_frame_indices 记录实际读取的本轨迹帧号，便于检查配对。
    """

    def __init__(self, split="train", root=None, manifest_path=None, history_steps=2,
                 observation_mode="two_frame"):
        if isinstance(history_steps, bool) or not isinstance(history_steps, int) or history_steps < 1:
            raise ValueError("history_steps must be a positive integer.")
        history_frame_indices(0, history_steps, observation_mode)
        super().__init__(split, root=root, manifest_path=manifest_path)
        self.history_steps = history_steps
        self.observation_mode = observation_mode

    def __getitem__(self, index):
        current = super().__getitem__(index)
        frame = current["frame_index"]
        episode_start = index - frame
        indices = history_frame_indices(frame, self.history_steps, self.observation_mode)
        samples = {frame: current}
        for previous in set(indices):
            if previous not in samples:
                samples[previous] = super().__getitem__(episode_start + previous)
        history = [samples[previous] for previous in indices]
        return {
            **current,
            "image": torch.stack([sample["image"] for sample in history]),
            "state": torch.stack([sample["state"] for sample in history]),
            "history_frame_indices": torch.tensor(indices, dtype=torch.int64),
        }
