"""历史观测残差策略：按时间堆叠 RGB 图片和位置，预测当前动作目标。"""

import torch
from torch import nn


def validate_history_steps(history_steps):
    if isinstance(history_steps, bool) or not isinstance(history_steps, int) or history_steps < 1:
        raise ValueError("history_steps must be a positive integer.")


class HistoryImageEncoder(nn.Sequential):
    """[B,T,3,96,96] -> [B,3*T,96,96] -> [B,9216]。

    每帧保持 RGB 顺序，时间按从旧到新排列；不把时间混入 batch 维。
    """

    def __init__(self, history_steps=2):
        validate_history_steps(history_steps)
        super().__init__(
            nn.Conv2d(3 * history_steps, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(start_dim=1),
        )
        self.history_steps = history_steps

    def forward(self, image):
        if image.ndim != 5 or tuple(image.shape[1:]) != (self.history_steps, 3, 96, 96):
            raise ValueError(f"Expected image [B,{self.history_steps},3,96,96].")
        # 两帧时通道依次是 R_previous,G_previous,B_previous,R_current,G_current,B_current。
        return super().forward(image.flatten(start_dim=1, end_dim=2))


class HistoryResidualBehaviorCloningPolicy(nn.Module):
    """图像/位置均从旧到新排列，最终输出 CURRENT position + predicted delta。

    图片 [B,T,3,96,96] 已 /255，位置 [B,T,2] 已 /512。
    输出 [B,2] 是归一化目标坐标，不能再额外加一次当前位置。
    """

    def __init__(self, history_steps=2):
        super().__init__()
        validate_history_steps(history_steps)
        self.history_steps = history_steps
        self.encoder = HistoryImageEncoder(history_steps)
        self.action_head = nn.Sequential(
            nn.Linear(64 * 12 * 12 + 2 * history_steps, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )
        # 与旧残差策略一致：初始位移为零，初始输出是当前的位置。
        nn.init.zeros_(self.action_head[-1].weight)
        nn.init.zeros_(self.action_head[-1].bias)

    def forward(self, image, state):
        if state.ndim != 3 or tuple(state.shape[1:]) != (self.history_steps, 2):
            raise ValueError(f"Expected state [B,{self.history_steps},2].")
        if image.ndim < 1 or image.shape[0] != state.shape[0]:
            raise ValueError("Image and state batch sizes must match.")
        image_features = self.encoder(image)
        combined = torch.cat([image_features, state.flatten(start_dim=1)], dim=1)
        delta = self.action_head(combined)
        return state[:, -1, :] + delta
