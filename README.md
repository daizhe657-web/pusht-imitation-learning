# PushT 视觉模仿学习与两阶段控制

让模拟推杆根据图像和自身位置，将 T 形物块推入目标区域并对齐朝向。项目实现了视觉行为克隆、教师纠偏微调和近目标策略切换，并通过同初态闭环评测验证效果。

## 核心方法

- **CNN＋MLP 动作序列策略**　输入最近两帧 RGB 图像和推杆坐标，预测未来 8 步目标，每执行 2 步重新规划。
- **监督微调**　利用官方 Diffusion Policy 生成恢复与近目标示范，混合原始示范，用带掩码的 MSE 继续训练。
- **两阶段控制**　81 号策略负责普通开局推进。在第 240 步及以前，覆盖率达到 65% 且物块位置误差不超过 20 个仿真单位时，切换到 111 号策略完成对齐。
- **配对评测**　使用相同初态；交接时复放并核对仿真状态及历史观测，比较不同策略的最终表现。

```mermaid
flowchart LR
    A[两帧图像与推杆位置] --> B[81 号 CNN＋MLP 推进]
    B --> C{达到近目标条件}
    C -->|是| D[111 号 CNN＋MLP 对齐]
    C -->|否| B
    D --> E[记录最终覆盖率与成功状态]
```

## 实验结果

固定两份权重和切换规则，在 **300 个新的普通开局**上进行评测，每场最多 300 步，覆盖率严格超过 95% 判定成功。

| 统计范围与指标 | 81 号全程 | 81→111 两阶段 |
|---|---:|---:|
| 实际触发切换的 32 场，平均最终覆盖率 | 59.99% | **77.30%** |
| 全部 300 场，平均最终覆盖率 | 16.54% | **18.38%** |
| 全部 300 场，整场成功 | 6/300 | **8/300** |

32 场的配对平均增益为 **17.31 个百分点**，95% 重采样区间约为 **+2.53 至 +31.91 个百分点**。近目标接手改善了平均对齐效果；普通开局到达交接区的比例为 10.7%，整场成功率仍低。切换判断使用仿真器的物块位姿与覆盖率。

[完整评测](outputs/cnn_recovery_training/near_goal_switch_replication_20261121_133320_305862/results.md) · [逐场数据](outputs/cnn_recovery_training/near_goal_switch_replication_20261121_133320_305862/paired_results.csv) · [实验协议](outputs/cnn_recovery_training/near_goal_switch_replication_20261121_133320_305862/protocol.json)

项目还比较了轻量 ACT、小型 Diffusion Policy、状态版 SAC、动作缩放和不同重规划频率。实验过程和报告索引见 [PROJECT_STATUS.md](PROJECT_STATUS.md)。

## 技术与目录

**Python · PyTorch · NumPy · Gymnasium · gym-pusht · LeRobot · OpenCV**

```text
robot_agent/        模型、数据集、控制与评测实现
scripts/            训练、诊断、仿真和对照实验入口
tests/              自动化测试
outputs/            已归档的部分关键实验报告
policy_config.json 默认策略配置
```

## 运行说明

运行需要现有 Python 环境及对应依赖，并准备脚本引用的数据缓存、模型权重和第三方源码。相关资源在原实验机器上由本地目录管理，路径与哈希见实验协议。

```bash
# 默认演示使用本地缓存的官方预训练 Diffusion Policy
python -m scripts.rollout_policy --seed 100 --gif

# 两阶段切换的 300 场复验，需要原实验的权重及存档资源
python -m scripts.replicate_near_goal_switch
```

默认演示配置见 [policy_config.json](policy_config.json)。官方策略在另一批 30 个开发场景上成功 14/30、平均最终覆盖率 85.85%；该结果的模型训练来源和评测场景与上表不同。详见 [官方策略参考报告](outputs/batch_evaluations/batch_20261117_185004_515063/analysis_zh.md)。
