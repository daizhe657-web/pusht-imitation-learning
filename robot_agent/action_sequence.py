"""动作序列监督、残差序列头及只执行前若干步的滚动规划缓存。"""

from collections import deque

import numpy as np
import torch
from torch import nn

from .history_dataset import PushTHistoryDataset
from .history_model import HistoryResidualBehaviorCloningPolicy


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


class ActionSequenceDataset(PushTHistoryDataset):
    def __init__(self, split="train", root=None, manifest_path=None,
                 action_horizon=8, supervised_action_steps=8):
        positive_integer(action_horizon, "action_horizon")
        positive_integer(supervised_action_steps, "supervised_action_steps")
        if supervised_action_steps > action_horizon:
            raise ValueError("Supervision cannot exceed the output horizon.")
        super().__init__(split, root=root, manifest_path=manifest_path,
                         history_steps=2, observation_mode="two_frame")
        self.action_horizon = action_horizon
        self.supervised_action_steps = supervised_action_steps
        self.lengths = {record["episode_index"]: record["length"] for record in self.episodes}

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        episode, frame = sample["episode_index"], sample["frame_index"]
        available = min(self.supervised_action_steps, self.lengths[episode] - frame)
        actions = self._arrays[episode][2]
        target = np.zeros((self.action_horizon, 2), dtype=np.float32)
        target[:available] = np.asarray(actions[frame:frame + available], dtype=np.float32) / self.scale
        mask = torch.arange(self.action_horizon) < available
        indices = torch.full((self.action_horizon,), -1, dtype=torch.int64)
        indices[:available] = torch.arange(frame, frame + available)
        return {**sample, "action_sequence": torch.from_numpy(target),
                "action_mask": mask, "action_frame_indices": indices}


class ActionSequenceBehaviorCloningPolicy(HistoryResidualBehaviorCloningPolicy):
    """输出 [B,H,2] 绝对目标，所有预测位移都相对规划时的当前位置。"""

    def __init__(self, history_steps=2, action_horizon=8):
        positive_integer(action_horizon, "action_horizon")
        super().__init__(history_steps=history_steps)
        self.action_horizon = action_horizon
        self.action_head[-1] = nn.Linear(128, 2 * action_horizon)
        nn.init.zeros_(self.action_head[-1].weight)
        nn.init.zeros_(self.action_head[-1].bias)

    def forward(self, image, state):
        if state.ndim != 3 or tuple(state.shape[1:]) != (self.history_steps, 2):
            raise ValueError(f"Expected state [B,{self.history_steps},2].")
        if image.ndim < 1 or image.shape[0] != state.shape[0]:
            raise ValueError("Image and state batch sizes must match.")
        features = self.encoder(image)
        combined = torch.cat([features, state.flatten(start_dim=1)], dim=1)
        delta = self.action_head(combined).reshape(-1, self.action_horizon, 2)
        return state[:, -1:, :] + delta


def first_action(prediction):
    if prediction.ndim == 3 and prediction.shape[-1] == 2:
        return prediction[:, 0, :]
    if prediction.ndim == 2 and prediction.shape[-1] == 2:
        return prediction
    raise ValueError("Expected [B,2] or [B,H,2] policy output.")


def masked_action_mse(prediction, target, mask):
    """每个锚点先按其有效标签求均值，再对锚点平均；缺失尾标签不降低样本权重。"""
    if (prediction.ndim != 3 or prediction.shape[-1] != 2 or prediction.shape != target.shape
            or mask.shape != prediction.shape[:2] or mask.dtype != torch.bool):
        raise ValueError("Expected matching [B,H,2] predictions/targets and boolean [B,H] mask.")
    valid = mask.sum(dim=1)
    if torch.any(valid == 0):
        raise ValueError("Every anchor must have at least one valid action label.")
    error = torch.where(mask.unsqueeze(-1), prediction - target, torch.zeros_like(prediction))
    return (error.square().sum(dim=(1, 2)) / (2 * valid)).mean()


class ActionPlanBuffer:
    """只缓存计划的前 E 个绝对目标；每场 reset，不把后续目标再次加当前状态。"""

    def __init__(self, execution_steps):
        positive_integer(execution_steps, "execution_steps")
        self.execution_steps = execution_steps
        self.reset()

    def reset(self):
        self.pending = deque()
        self.plan_id = 0

    def __bool__(self):
        return bool(self.pending)

    def set_plan(self, targets, observation_step):
        targets = np.asarray(targets)
        if (targets.ndim != 2 or targets.shape[1] != 2 or len(targets) < self.execution_steps
                or not np.isfinite(targets).all() or observation_step < 0 or self.pending):
            raise ValueError("Expected a finite, sufficiently long new plan and an empty plan buffer.")
        self.plan_id += 1
        for index in range(self.execution_steps):
            self.pending.append((targets[index].copy(), {"plan_id": self.plan_id,
                                 "plan_start_observation_step": observation_step,
                                 "plan_action_index": index}))

    def pop(self):
        if not self.pending:
            raise ValueError("Plan buffer is empty; observe and plan before acting.")
        return self.pending.popleft()
