"""小型视觉行为克隆策略：场景图片 + 推杆位置 -> 二维目标位置。"""

import torch
from torch import nn


class BehaviorCloningPolicy(nn.Module):
    """图片为 RGB [B,3,96,96]；位置和目标坐标沿用 Dataset 的 /512 缩放。"""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            # padding=1 保持高宽；每个池化层把高宽减半。
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B,16,48,48]
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B,32,24,24]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B,64,12,12]
            nn.Flatten(start_dim=1),  # [B,9216]
        )
        self.action_head = nn.Sequential(
            nn.Linear(64 * 12 * 12 + 2, 128),  # 图片特征 + 当前位置
            nn.ReLU(),
            nn.Linear(128, 2),  # 连续坐标回归，不使用分类 softmax
        )

    def forward(self, image, state):
        image_features = self.encoder(image)
        combined = torch.cat([image_features, state], dim=1)
        return self.action_head(combined)
class ResidualBehaviorCloningPolicy(BehaviorCloningPolicy):
    def __init__(self):
        super().__init__()

        # 只把最后一层的权重和偏置初始化为 0
        nn.init.zeros_(self.action_head[-1].weight)
        nn.init.zeros_(self.action_head[-1].bias)

    def forward(self, image, state):
        # 复用原来的 CNN＋MLP，把网络输出解释为位移
        delta = super().forward(image, state)

        # 你来补：目标位置 = 当前位置 + 预测位移
        return state + delta