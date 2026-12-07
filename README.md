# PushT 视觉模仿学习与闭环评测

## 仓库内容与本地运行

仓库保存源代码、测试及部分关键实验记录。数据集、模型权重、第三方源码、隔离环境和回放视频由本地目录管理。复现相关训练或推理前，需要准备脚本引用的本地资源。

项目进展和主要实验见 [项目状态](PROJECT_STATUS.md)。文档中的 D 盘绝对路径对应原实验机器，历史报告引用的完整产物保存在本地。现有默认推理入口使用官方预训练 Diffusion Policy；自训两阶段版本的权重与参数记录在下方切换复验协议中。

## 2026-11-21 收尾结论

本项目在 PushT 仿真中训练视觉动作序列策略，并通过同初态闭环对照，检验教师纠偏、近目标微调和分阶段控制。自训 CNN＋MLP 使用两帧图像预测八步动作，每执行两步重新规划。官方预训练 Diffusion Policy 用于生成教师示范，也可通过默认入口单独运行。

| 实验 | 结果 |
|---|---|
| [近目标微调](outputs/cnn_recovery_training/near_goal_20261121_121941_229531/results.md) | 三个训练种子在同一批 30 个近目标场景上，平均最终覆盖率均提高，成功场数分别为 10→10、3→8、4→8。 |
| [两阶段切换独立复验](outputs/cnn_recovery_training/near_goal_switch_replication_20261121_133320_305862/results.md) | 在 300 个新普通开局中，32 场触发较宽的交接规则。这些场景的配对平均最终覆盖率从 59.99% 升至 77.30%。全体场景的整场成功数从 6/300 变为 8/300。 |
| [交接前推进训练](outputs/cnn_recovery_training/approach_prefixes_20261121_140517_130732/results.md) | 在复用的 300 个初态、相同训练预算和同一个接手策略下，加入交接前示范使到达交接点的场次从 29 增至 38，整场成功数从 8 降至 5。 |

定向示范改善了近目标阶段的表现。整场成功率仍低，切换依赖仿真器提供的位姿与覆盖率，实验结论限于 PushT 仿真。逐场数据、实验协议和复验脚本见[最终项目状态](PROJECT_STATUS.md)。

## 历史实验与运行说明

**当前默认运行模型已切换为官方预训练 Diffusion Policy。** 在原来相同的 30 个开发场景中成功 14/30（46.7%），平均最终覆盖率 85.85%。此前本地 CNN＋MLP 八步候选执行两步时为 0/30、19.49%。新模型仍有 16 场失败，尚未达到可靠执行要求；官方训练数据与预算不同，不能仅归因为网络结构。

本次完全复用 D 盘已有权重、源码和隔离环境，没有额外下载、安装或训练。旧模型、数据和结果全部保留。当前配置见 [policy_config.json](D:/codepy/robot_agent/policy_config.json)，[完整结果与限制](D:/codepy/robot_agent/outputs/batch_evaluations/batch_20261117_185004_515063/analysis_zh.md) 和 [PROJECT_STATUS.md](D:/codepy/robot_agent/PROJECT_STATUS.md)。

2026-11-19 新增轻量 ACT 候选试验：已从本地数据训练并完成两种执行方式各 30 场评测，均为 0/30 成功，平均最终覆盖率分别为 7.94% 和 6.97%，不切换默认策略。[ACT 试验报告、曲线与回放](D:/codepy/robot_agent/outputs/act_experiments/act_20261119_231524_878867/analysis_zh.md)。

## 现在运行这个入口

在 Anaconda Prompt 中执行：

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.rollout_policy --seed 100 --gif
```

入口会自动调用 D 盘已有的 `external/diffusion_runtime/Scripts/python.exe`。默认使用两帧观测、100 次 DDPM 去噪、16 步预测并执行其中八步；本机单场规划约 2.3 秒，运行速度慢于仿真时间。结果保存在新建的 `outputs/rollouts` 子目录。只执行一步可改为 `-m scripts.one_step_policy --seed 100`。

`scripts.batch_evaluate` 也默认使用新策略，Agent 默认查询本次 30 场评测的 16 条失败记录。批量大小、场景列表及其顺序都会影响扩散采样的随机数，单场与批量的同 seed 轨迹不保证相同。复现正式 30 场配置的指令见上面的完整报告。

下面的训练教程和离线 MAE 属于保留的本地 CNN＋MLP 实验。复现旧模型时显式指定 `--checkpoint`；`scripts.evaluate_policy` 也要求指定旧 `.pt` 权重，不会把旧模型的 MAE 误报成新策略成绩。本地训练使用 100 条轨迹、20 条验证，另留 20 条独立测试；这些划分不适用于外部官方权重的训练来源。

## 轻量 ACT 候选入口

本地实现为小型共享 CNN＋Transformer 编码/解码器＋CVAE 后验编码器，约 137 万参数。两帧观测、八步动作，训练时使用有效专家动作学习潜变量，验证与执行固定 z＝0；可复用已有时间集成。全部使用现有 PyTorch 和 D 盘缓存，不需要预训练权重。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.check_light_act
D:\conda-envs\pytorch\python.exe -m scripts.train_light_act
```

训练默认 16200 次更新，产生新的 `outputs/act_experiments/act_...` 目录；已有本轮结果时无需重复训练。对某次完成的实验，用 `scripts.evaluate_light_act --run` 加上其绝对路径，可进行固定 30 场的每步重规划与时间集成评测。`scripts.diagnose_light_act --run` 提供后验与 z＝0 的差距和图片敏感性诊断，其中使用专家动作的后验预测不算可部署成绩。

训练、验证和预留测试的划分保持原样。本候选是 ACT 风格轻量变体，不是原论文完整复现；只固定数据和更新预算仍不能把效果归因于 Transformer。当前默认 Diffusion Policy 和 Agent 的原比较对象均保留。

## Agent 比较两种策略

继续使用现有 LangChain／GLM 连接。比较对象是本地八步 CNN＋MLP 候选（执行两步）和当前官方 Diffusion Policy，复用相同 30 个场景的完整结果，不重新训练或运行仿真。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.compare_models
```

默认完全离线：核对初态配对、完整场景数量、逐步轨迹、成功判定和汇总数据，在 D 盘 `outputs/agent_comparisons` 生成 `facts.md`、`comparison.json`、`run.json`。展示成功、相对退步和剩余失败案例，不用失败集合推算总体成功率。

离线入口还会实际调用 `compare_policy_runs` 和 `get_paired_cases` 两个本地工具，保存 `prepared_report.md`、`prepared_context.json`、`preparation_trace.json` 和 `review_tasks.json`。新增统计区分接近成功、低覆盖率和从最高值回落的场景，检查清单附带两种策略的证据路径。工具调用由 Python 固定安排，尚未让大模型选择或解释，逐帧复盘任务也尚未实施。

轨迹数值复盘及关键帧导出已接入：`D:\conda-envs\pytorch\python.exe -m scripts.review_comparison` 只读取既有记录，在 D 盘 `outputs/agent_reviews` 生成末段运动诊断、峰值回落时间、两策略曲线和关键帧拼图，不运行新仿真。完成后两个 Agent 查询工具会自动附加这些诊断；源文件指纹不一致时不引用旧结果。[当前复盘报告](D:/codepy/robot_agent/outputs/agent_reviews/local_sequence2_vs_pretrained_diffusion/review_20261117_222304_941079/review.md)。GLM 解读和因果验证仍未执行。

需要大模型解读时，自己在终端运行：

```bat
D:\conda-envs\pytorch\python.exe -m scripts.compare_models --llm --direct
```

在本机隐藏输入 Key；不需要把 Key 发到聊天或保存到项目。Agent 通过 `compare_policy_runs` 查总体，再用 `get_paired_cases` 查最多三个同场景案例，然后生成带引用的定性解释。最多三次 API 请求、不自动重试，不上传图片、视频或权重。新增文件为 `analysis.md`、`interpretation.json`、`validation.json`、`model_response.txt` 和 `tool_trace.json`；失败时完整事实报告仍然保留。

如果回答已经保存但检查失败，可以离线重检，不需要重新发送 API 请求：

```bat
D:\conda-envs\pytorch\python.exe -m scripts.compare_models --recheck D:\codepy\robot_agent\outputs\agent_comparisons\comparison_20261117_224353_486132
```

把路径替换成自己的已有运行目录。重检产物写到其 `rechecks` 子目录，原回答和旧检查文件保留。检查器会显示具体字段及数量问题；限制说明允许 2～8 条，与提示词一致。`validation.json` 的 `passed` 表示结构和案例引用通过，若 `content_review_required=true`，运行状态仍标为 `needs_content_revision`；照抄模板的评价和下一步不会当作有效分析展示。提示词已移除容易被照抄的答案样例，但结构检查仍不能证明自然语言判断正确。

Python 计算量化事实，大模型提出待验证解释。模型间训练数据、预算、网络和执行方式同时变化，Agent 不能把差异归因于网络结构，也不会自动实施建议。原单批次失败分析入口 `scripts.run_agent` 保留。

## 先理解目录

```text
robot_agent/                         项目根目录：D:\codepy\robot_agent
├── README.md                        项目说明，从这里开始阅读
├── policy_config.json               当前运行策略和默认评测批次
├── scripts/                         你主动运行的步骤脚本
│   ├── demo_pusht.py                 ① 跑通仿真
│   ├── inspect_dataset.py            ② 看数据有哪些字段
│   ├── read_episode.py               ③ 看一条轨迹的状态和动作
│   ├── preview_sample.py             ④ 看图片与状态、动作是否配对
│   ├── prepare_dataset.py            ⑤ 准备批量数据缓存和训练/验证划分
│   ├── check_dataloader.py           ⑥ 检查 PyTorch 批量读取
│   ├── check_model.py                ⑦ 检查 CNN + MLP 的输入输出与损失计算
│   ├── train_policy.py               ⑧ 训练模型、验证、保存权重和实验记录
│   ├── batch_evaluate.py             相同种子下批量比较模型与保持当前位置基线
│   ├── batch_diffusion_policy.py     离线使用官方权重，固定批次进行扩散推理评测
│   ├── review_diffusion_switch.py    核对已保存的评测轨迹、视频及对照报告
│   ├── analyze_failures.py           比较动作幅度，生成有证据路径的失败索引
│   ├── check_tools.py                检查模型失败案例的查询和筛选
│   ├── check_llm.py                  在本机输入密钥，验证 GLM API 文本调用
│   ├── run_agent.py                  让模型查询失败记录，显示工具过程并保存分析
│   ├── compare_models.py             离线生成两策略比较；--llm 才调用 Agent 解读
│   ├── check_light_act.py            真实缓存上的 CVAE/推理检查和显存探针
│   ├── train_light_act.py            本地轻量 ACT 训练，按 z＝0 验证选模
│   ├── evaluate_light_act.py         固定场景评测、时间集成及可观看回放
│   ├── diagnose_light_act.py         后验/先验差距与图像敏感性诊断
│   ├── review_comparison.py          复盘已有轨迹，导出关键帧和两策略曲线
│   ├── evaluate_action_scales.py     在相同场景下比较 0.7/1.0/1.5 动作位移缩放
│   ├── diagnose_training.py          固定小样本，检查拟合能力、特征和梯度
│   ├── summarize_training_diagnostics.py 对照训练与闭环记录，生成诊断图和报告
│   ├── prepare_expanded_splits.py     固定嵌套的 20/100 轨迹及共同验证、测试划分
│   ├── train_fixed_budget.py         固定更新次数与完整 minibatch 进行数据规模对照
│   ├── summarize_data_expansion.py   汇总数据规模、训练预算及闭环结果
│   ├── plot_training.py              绘制某次训练的损失曲线
│   └── evaluate_policy.py            ⑨ 加载模型，比较验证集动作预测与简单基线
├── robot_agent/                      供脚本导入、复用的 Python 模块
│   ├── data_io.py                    统一数据路径和下载函数
│   ├── dataset.py                    定义 PushTDataset，按编号取训练样本
│   ├── model.py                      定义绝对坐标和残差两种策略
│   ├── act_model.py                  小型 CNN、Transformer、CVAE 与掩码损失
│   ├── rollout.py                    可复用的单场评测、视频与 GIF 导出
│   ├── current_policy.py             读取当前配置，调用已有的 D 盘隔离环境
│   ├── pretrained_diffusion.py       官方策略适配、归一化和八步计划缓存
│   ├── failure_analysis.py           动作幅度统计与基于轨迹的失败现象分类
│   ├── tools.py                      供未来 Agent 调用的实验查询函数
│   ├── llm.py                        智谱 GLM 的 LangChain 连接配置和密钥输入
│   ├── agent.py                      失败查询工具包装、提示词和 Agent 调用上限
│   ├── agent_report.py               生成完整事实表、校验方案并输出报告
│   ├── model_comparison.py           核对两份完整评测、计算指标并配对案例
│   ├── comparison_agent.py           两个只读比较工具、调用上限和解释引用检查
│   ├── comparison_preparation.py     离线执行真实工具、整理失败分组与复盘清单
│   ├── comparison_review.py          末段运动、峰值回落和复盘证据指纹核对
│   ├── action_scaling.py             缩放目标相对当前位置的位移，并沿用动作边界
│   ├── training_diagnostics.py       检查图像特征、视觉梯度及图片依赖
│   ├── data_splits.py                嵌套轨迹划分和 train/val/test 无泄漏检查
│   └── training_budget.py            固定更新预算的采样与分段训练
├── data/pusht/                       下载的示范数据及生成的缓存
│   ├── info.json                     数据字段说明（前面步骤下载）
│   ├── file-000.parquet              状态、动作等表格记录（前面步骤下载）
│   ├── meta/episodes/                轨迹索引，记录每条轨迹的视频偏移
│   ├── videos/                      示范图片所在的视频
│   └── cache/                       训练读取用的 NumPy 文件和 manifest.json
└── outputs/                         程序生成、供你查看的结果
    ├── samples/                     图片预览与配对样本
    ├── dataloader_check.json         最近一次批量读取的检查结果
    ├── model_check.json              模型前向计算的检查结果
    └── runs/                        每次训练的独立实验目录
```

两个代码文件夹里的 `__init__.py` 标识 Python 包，不需要手动运行。
编辑器配置 `.vscode` 和 Python 自动生成的 `__pycache__` 不属于学习步骤。

## 各文件解决什么问题

| 顺序 | 文件 | 输入 | 作用与结果 |
|---|---|---|---|
| 1 | `scripts/demo_pusht.py` | 随机动作 | 打开 PushT 窗口，确认仿真能正常运行 |
| 2 | `scripts/inspect_dataset.py` | 数据集字段说明 | 打印轨迹数量、字段、形状和类型 |
| 3 | `scripts/read_episode.py` | 状态和动作表格 | 打印第一条轨迹前五帧的实际数值 |
| 4 | `scripts/preview_sample.py` | 轨迹编号、帧编号、视频与表格 | 配对同一时刻的图像、位置、动作，保存预览和原始样本 |
| 5 | `scripts/prepare_dataset.py` | 多条轨迹的原始数据 | 解码原始 RGB 图片，保存 NumPy 缓存，并按轨迹划分训练集与验证集 |
| 6 | `scripts/check_dataloader.py` | 数据缓存 | 使用 Dataset 和 DataLoader 取一批样本，检查形状、数值与配对 |
| 7 | `scripts/check_model.py` | 一批样本 | 检查模型前向计算和 MSE 损失，不更新模型参数 |
| 8 | `scripts/train_policy.py` | 训练集、验证集和模型 | 执行训练循环，保存最佳及最终权重、配置和损失记录 |
| 9 | `scripts/evaluate_policy.py` | 最佳模型、验证集 | 计算动作坐标 MAE，与保持当前位置的基线比较，不执行仿真动作 |
| 展示 | `scripts/plot_training.py` | 某次实验的 metrics.csv | 画出训练和验证损失，默认展示最近完成的实验 |
| 复用模块 | `robot_agent/data_io.py` | 数据文件的相对路径 | 管理项目路径，下载缺失文件，复用已有下载 |
| 复用模块 | `robot_agent/dataset.py` | 缓存与样本编号 | 将一个样本转换成 PyTorch 张量；由检查脚本及未来训练代码导入 |
| 复用模块 | `robot_agent/model.py` | 图片和推杆位置 | 定义小型 CNN + MLP，输出二维目标位置 |

`preview_sample.py` 用于看清一个样本；`prepare_dataset.py` 用于批量准备样本；`dataset.py` 用于在训练时取样本。三者各自负责一个环节。

## 数据如何流动

```text
公开示范数据（表格 + 视频 + 轨迹索引）
        ↓ prepare_dataset.py
本地 NumPy 缓存 + manifest.json（轨迹划分）
        ↓ robot_agent/dataset.py 中的 PushTDataset
单个样本：图片 + 推杆位置 + 示范动作
        ↓ PyTorch DataLoader
一批样本：图片 [4,3,96,96]、位置 [4,2]、动作 [4,2]
        ↓ train_policy.py
CNN + MLP 策略模型训练
```

仿真脚本是独立的环境检查，不会自动生成这里使用的示范训练数据。
`check_dataloader.py` 只检查批量读取，没有训练模型。

## 怎么运行

文件整理后，统一从项目根目录使用 `python -m scripts.模块名`，不要直接运行脚本文件路径。`-m` 后面不加 `.py`。

在 Anaconda Prompt 中执行：

```bat
cd /d D:\codepy\robot_agent
conda activate robot-agent
python -m scripts.demo_pusht
python -m scripts.inspect_dataset
python -m scripts.read_episode
python -m scripts.preview_sample --episode 0 --frame 80
python -m scripts.prepare_dataset --max-episodes 4
```

第 6 步使用你已有的 PyTorch 环境：

```bat
D:\conda-envs\pytorch\python.exe -m scripts.check_dataloader
```

不需要每次重复所有步骤。已保存的数据和缓存可以继续使用。
未来训练代码导入 Dataset 的方式：

```python
from robot_agent.dataset import PushTDataset
from torch.utils.data import DataLoader

dataset = PushTDataset(split="train")
loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
batch = next(iter(loader))
```

## 最初四轨流程检查（历史记录）

前 4 条轨迹共 579 帧：训练轨迹 0、1、2 共 420 帧，验证轨迹 3 共 159 帧。
这是小规模流程检查；正式训练前应扩大数据量，并预留独立测试轨迹。

- 图片：原始 RGB，从 HWC 转成 CHW，转浮点并除以 255。
- 本地 CNN＋MLP 的推杆位置和动作：除以 512；预测动作送入环境前乘回 512 并裁剪。当前官方 Diffusion Policy 使用自身 checkpoint 的归一化统计，不能套用此规则。
- 按完整轨迹划分训练与验证，随机种子 42，划分保存在 `data/pusht/cache/manifest.json`。
- 配对检查覆盖 3 个之前保存的样本，其中包括不同轨迹和轨迹中间帧。
- `image.png` 是原始图像；`preview.png` 有人工添加的标记，只供查看，不作为训练输入。
- LeRobot v3 多条轨迹可共享一个视频，因此定位时需要加上轨迹的起始时间偏移。

## 环境与存储约定

- 用户要求：非必要不在 C 盘安装或保存软件、依赖、数据和缓存，优先 D 盘。
- 数据工具解释器：`D:\anaconda3\envs\robot-agent\python.exe`，已有 NumPy、OpenCV、PyArrow，目前没有 PyTorch。
- PyTorch 解释器：`D:\conda-envs\pytorch\python.exe`，GPU 已验证可用。当前复用它，无需重复安装。
- 为进行模型控制仿真的练习，此环境已补充 gym-pusht 0.1.8 及其仿真依赖；安装缓存和临时文件指定到 D 盘。它现在可运行模型与 PushT，PyArrow 数据准备仍使用原 robot-agent 环境。
- 如后续需要安装依赖，指定 D 盘缓存：`python -m pip install --cache-dir D:\anaconda3\pip-cache <package>`。
- 项目数据统一写入本项目的 `data` 和 `outputs`，路径在 `robot_agent/data_io.py` 中定义。

## 数据来源与后续工作

- [公开 PushT 数据集](https://huggingface.co/datasets/lerobot/pusht)
- [LeRobot v3 数据格式](https://huggingface.co/docs/lerobot/main/en/lerobot-dataset-v3)

当前代码处理该数据集首个轨迹索引分片。用 `--max-episodes 206` 可以扩大缓存，预计在 D 盘生成约 0.7 GB 的解码图片。

小型 CNN + MLP 已实现并完成小规模训练；后续扩大数据和完善测试集，再实现仿真评估与实验分析 Agent。

## 第 7 步：先理解模型，再训练

模型文件：`robot_agent/model.py`；检查脚本：`scripts/check_model.py`。
从项目根目录使用现有的 PyTorch 解释器运行：

```bat
D:\conda-envs\pytorch\python.exe -m scripts.check_model
```

```text
图片 [B,3,96,96]
  → 卷积/ReLU/池化 [B,16,48,48]
  → 卷积/ReLU/池化 [B,32,24,24]
  → 卷积/ReLU/池化 [B,64,12,12]
  → 展平 [B,9216]
  → 与位置 [B,2] 拼接 [B,9218]
  → 全连接 128 + ReLU
  → 全连接 2
预测动作 [B,2]
```

`B` 是一批样本的数量；这里运行时取 4。
损失采用 MSE，计算预测坐标和示范坐标之间的平方误差均值。
两个坐标沿用 Dataset 的 /512 缩放；未训练时预测可能超出 0～1。
检查脚本的损失只用来验证计算是否通畅，不代表训练结果或任务成功率。
脚本使用 `torch.no_grad()`，没有优化器，也不会保存模型权重。
检查摘要保存到 `outputs/model_check.json`。

第 7 步只检查前向计算；第 8 步才执行训练循环，实际更新参数。

## 第 8 步：小规模训练

从项目根目录运行，每次训练会创建新的实验目录，不覆盖旧结果：

```bat
D:\conda-envs\pytorch\python.exe -m scripts.train_policy --epochs 20 --batch-size 16
D:\conda-envs\pytorch\python.exe -m scripts.plot_training
```

- 一轮 epoch 表示模型把训练集完整学习一遍。第 0 轮是尚未训练的基线。
- 使用 Adam 优化器，默认学习率 0.001；损失为归一化动作坐标的 MSE。
- 每个 batch：清空梯度 → 前向计算 → 计算损失 → 反向传播 → 更新参数。
- 每轮训练结束后，以固定参数分别评估完整训练集和验证集，记录按坐标平均的 MSE。
- 验证阶段使用 `model.eval()` 和 `torch.no_grad()`，不使用验证数据更新模型参数。
- 按验证损失选择 `best.pt`，同时保存最后一轮的 `last.pt`。
- 训练结束会验证参数确实改变，并重新加载最佳权重核对验证损失。

每次实验位于 `outputs/runs/bc_时间戳/`（UTC+8）：

| 文件 | 内容 |
|---|---|
| `config.json` | 模型、超参数、数据数量和解释器框架版本 |
| `data_manifest.json` | 本次训练使用的数据轨迹与划分副本 |
| `metrics.csv` | 第 0～20 轮的训练与验证损失 |
| `best.pt` | 验证损失最低时的模型权重和配置 |
| `last.pt` | 最后一轮的模型权重和配置 |
| `summary.json` | 训练前后损失、最佳轮次和重新加载检查结果 |
| `loss_curve.png/.svg` | 使用绘图脚本生成的损失曲线 |

已完成的首次 20 轮训练：

- 第 0 轮：训练 MSE 约 0.223135，验证 MSE 约 0.347535。
- 第 20 轮：训练 MSE 约 0.000168，验证 MSE 约 0.016901。
- 验证表现最佳在第 3 轮，MSE 约 0.013515；因此最佳模型和最后一轮模型不同。

这些损失说明在当前小规模数据上动作预测误差有所下降。训练误差继续下降时，验证误差并未持续下降；仅有 1 条验证轨迹，不能据此推断整体泛化表现，也不能把 MSE 当作仿真成功率。
上面是早期训练实验的结果；后续闭环检查见后文。模型预测坐标在交给仿真环境前需要乘回 512，并按环境动作范围限制数值。

## 第 9 步：离线动作预测与基线检查

```bat
D:\conda-envs\pytorch\python.exe -m scripts.evaluate_policy
```

2026-11-09 检查时，磁盘脚本尚未包含保持当前位置的基线，现已补上循环前初始化、循环内计算并累加、循环后求平均。
基线必须使用 `sample["state"]`，如果用 `sample["action"]` 就会拿示范答案与自己比较，产生虚假的零误差。

早期 3 条训练轨迹的模型，验证数据为轨迹 3 的 159 帧：

| 方法 | x 坐标 MAE | y 坐标 MAE |
|---|---:|---:|
| 已训练的 CNN + MLP | 54.54173 | 33.27297 |
| 保持当前位置 | 13.12182 | 10.98302 |

早期结果保存到 `outputs/offline_evaluation.json`；后续手写评估脚本已改变，当前只打印 MAE 和保存图片，不会自动更新这个历史 JSON。
后续同一验证轨迹上，20 条训练轨迹的绝对坐标模型 MAE 约为 `[22.64,14.43]`，残差模型 MAE 约为 `[12.13,10.45]`；保持当前位置基线约为 `[13.12,10.98]`。
离线误差不能直接推断任务成功率。闭环检查和批量评测见后文，大模型 Agent 尚未接入。

本次已检查：全部 Python 源文件语法、数据批量读取、模型加载与预测、159 帧 MAE 和基线计算。
基线结果另外直接从原始 Parquet 数值重算，确认与脚本一致。

## 单步仿真控制练习（已完成）

`scripts/one_step_policy.py` 中学习者已补齐两行并运行成功：

1. 用 `model(image, state)` 得到预测。
2. 用 `env.step(action)` 真正执行动作。

完成后运行：

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.one_step_policy
```

这个练习加载残差模型 `bc_20261115_181206_344825/best.pt`，使用环境当前观测；图片仍为 RGB 96×96，按训练方式归一化。模型预测乘回 512 后限制在环境动作范围内，再交给仿真。
输出保存到 `outputs/one_step/seed_100/`，包括执行前后对比图和一步结果 JSON。
单步结果确认动作已实际执行。后续多步练习见下节。

## 连续控制练习（已完成 100 步检查）

`scripts/rollout_policy.py` 加入了多步循环、每步日志和视频记录。观测更新已补齐为 `observation = next_observation`，使每一轮基于新的画面和位置进行预测。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.rollout_policy --max-steps 100 --seed 100
```

数据都来自环境实时返回的 RGB 图片和推杆位置，沿用训练时的输入预处理与坐标还原。
程序会自动根据 checkpoint 配置选择绝对坐标模型或残差模型；默认使用本次残差模型的最佳权重。
每次运行保存到 `outputs/rollouts/rollout_时间戳_seed_100/`：

- `rollout.mp4`：初始画面和每次动作后的画面。
- `trajectory.csv`：每步执行前位置、模型目标、执行后位置、奖励、覆盖率和结束标志。
- `initial.png`、`final.png`：执行前后的场景。
- `summary.json`：实际步数、停止原因、最高与最终覆盖率、是否成功、使用的权重。

最多 100 步，也会在环境报告结束时提前停止。达到用户步数上限与环境报告截断分开记录。
这只是一个初始种子的连续控制案例，不是整体任务成功率。
基础框架先完成过 3 步检查；补齐后又实际运行了 100 步，确认轨迹逐步衔接、101 帧视频可正常解码。
本次输出目录：`outputs/rollouts/rollout_20261115_194714_534509_seed_100`。
该案例达到 100 步上限停止，未成功；奖励始终约 0.140146，尚未看到任务评分改善。这是闭环执行检查的结果，不代表整体成功率。

## 批量闭环评测：模型与保持当前位置基线

`robot_agent/rollout.py` 提供 `run_episode()`。单场命令行和批量脚本共用它，便于之后将评测接入 Agent。
模型类型由 checkpoint 的配置自动选择。保持当前位置基线直接使用实时推杆位置，不读取模型或示范答案。

正式小规模实验命令（5 个固定种子，每种策略最多 300 步，共 10 场）：

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.batch_evaluate --seeds 100 101 102 103 104 --max-steps 300 --gif
```

这条命令评测现有权重，不更新模型参数。`--gif` 会额外生成方便查看的动画；不需要时可省略。
结果保存到 `outputs/batch_evaluations/batch_时间戳/`：

| 文件 | 内容 |
|---|---|
| `comparison.csv` | 每种策略的成功数、成功率、平均步数、平均最终与最高覆盖率、平均覆盖率变化 |
| `episodes.csv` | 每个种子下的单场结果与证据文件路径 |
| `batch_summary.json` | 同样指标的结构化报告，供后续 Agent 工具读取 |
| `model/seed_*/` | 模型各场的轨迹、图片、视频、可选 GIF 和 summary |
| `hold_position/seed_*/` | 保持当前位置基线的相同记录 |

程序核对同种子的推杆位置、物体姿态、初始图片和环境步数上限一致，才认定场景配对正确。
`coverage` 为物体与目标的重合比例，`coverage_gain` 是最终比例减去初始比例；它们与环境归一化奖励、成功率分别记录。
若初始画面本来就满足成功条件，报告会单独统计 `initially_successful_episodes`，便于解读。
`batch_summary.json` 中 `status=complete` 才表示整批成功执行；中途异常会记录 `status=failed`，不会生成完整比较表。

本次已完成的框架检查使用 1 个种子、每种策略 3 步，属于快速检查：确认场景配对、基线动作、闭环反馈、MP4/GIF 记录和汇总一致。
另外通过单场命令行验证了环境的 300 步截断。学习者随后完成了正式 5 种子评测，结果见下节的失败分析。

5 个种子仍属于试验性评测，先据此检查任务进展和失败案例，后续再扩大场景数；Agent 的当前接入进度见最后一节。

## 动作幅度诊断与失败案例索引

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.analyze_failures
```

默认分析最近完成的批次，终端会打印批次路径；也可用 `--batch 完整批次目录` 明确选择。
本次分析的是 `batch_20261116_140713_758858`，报告位于该目录下的 `analysis/`。
诊断读取已有权重和记录，不重新训练或运行仿真。

在相同离线观测上比较示范目标与模型目标距当前位置的欧氏距离：

| 观测数据 | 示范平均目标距离 | 模型平均目标距离 |
|---|---:|---:|
| 2581 帧训练数据 | 20.0837 | 3.5501 |
| 159 帧验证数据 | 19.2358 | 4.0721 |

这是动作幅度，不是预测 MAE。闭环 1500 个模型动作的平均目标距离约 1.1606，实际每步推杆位移约 0.4721；这两种量也应分别解读。
离线比较使用 checkpoint 同目录保存的 `data_manifest.json`，以重现该实验的数据划分，避免当前缓存划分变动后静默更换样本。
`PushTDataset` 因此新增可选参数 `manifest_path`，默认用法保持原样。

生成文件：

- `offline_actions.csv`：每帧的示范位移、模型位移及距离，方便复核。
- `displacement_report.json`：训练、验证及闭环动作的均值、中位数、90 分位数等统计。
- `displacement_distributions.png`：同一离线观测上两种动作幅度的累积分布图。
- `failure_cases.json`：带场景编号、分类、数值证据及轨迹/视频/GIF 路径的失败索引，供后续 Agent 工具读取。

本批模型的 5 个失败案例：3 场物体未明显移动（100、101、103）；2 场移动后最终覆盖率下降（102、104）。
基线的 5 个失败案例也单独保存在索引中，可按 `policy` 区分。
分类检查整段轨迹中的最大物体位置和角度变化，默认阈值为 1 个坐标单位和 1 度；覆盖率变化阈值为 0.0001。阈值保存在报告中。
“物体未明显移动”不能证明没有发生接触；这些标签是可观察现象，不能直接作为根因结论。
目前证据支持动作幅度偏小，仍需对照实验判断训练设置、输入信息等因素各自的影响。

## 大模型连接检查：LangChain + GLM-4.7-Flash

这一节记录文本连接检查，实验工具的 Agent 接入见下一节。`robot_agent/llm.py` 使用智谱 BigModel 的兼容接口；类名 `ChatOpenAI` 是协议适配器，实际服务为智谱，连接检查的默认模型为 `glm-4.7-flash`。
官方资料：[免费模型列表](https://docs.bigmodel.cn/cn/guide/start/model-overview)、[兼容接口](https://docs.bigmodel.cn/cn/guide/develop/openai/introduction)。免费政策和账号限额以平台为准。

依赖记录在 `requirements-agent.txt`，安装到 `D:\conda-envs\pytorch`，pip 缓存位于 `D:\anaconda3\pip-cache`，安装临时目录位于本项目 `outputs/install_tmp`。

在 Anaconda Prompt 中执行：

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.check_llm
```

脚本优先读取本机环境变量 `ZAI_API_KEY`；未设置时会提示输入 API Key，输入隐藏，按回车提交。密钥只在本次进程内使用，脚本不会写入代码或结果文件。不需要把密钥发送到聊天中。
当前终端不支持隐藏输入时，脚本会停止；请换用 Anaconda Prompt 或普通终端，不会退回明文输入。

脚本通过 LangChain 发送一条要求回复“API 连接成功”的测试消息，不发送实验数据，不训练模型。请求超时默认 120 秒，不自动重试；错误只显示类别和处理提示，不输出原始认证响应。可用 `--timeout 秒数` 调整等待时间，超时时会显示耗时和已知的超时阶段。
首次真实调用曾在 45 秒超时。未携带密钥的网络检查中，系统代理与直连均能快速收到接口响应；这只能确认当时的 HTTPS 链路可响应，不能证明密钥有效或模型生成服务正常。
可运行 `D:\conda-envs\pytorch\python.exe -m scripts.check_llm --direct` 对比本次请求直连的情况。它只影响脚本自己的客户端，不修改系统或其他程序的代理设置。
随后真实调用收到过 HTTP 429。HTTP 429 本身不能区分请求频率/并发限制、服务过载和账号配额问题；脚本现会额外显示经过格式检查的四位业务错误码，并在服务提供合法 `Retry-After` 秒数时显示建议等待时间，不输出原始错误正文。
例如，`1302` 表示账号限流，`1305` 表示模型服务过载，`1308` 表示用量达到限制，`1113` 表示平台报告账户欠费。先结合业务码检查账号与免费模型状态，不据 HTTP 429 直接决定充值或购买套餐。
参考：[平台错误码](https://docs.bigmodel.cn/cn/api/api-code)、[速率限制](https://docs.bigmodel.cn/cn/api/rate-limit)、[账号模型限额](https://bigmodel.cn/usercenter/proj-mgmt/rate-limits)。
后续真实调用返回过 `1305`，表示平台报告模型服务过载。立即返回此错误与 120 秒超时设置不矛盾：超时是等待上限，服务器可以提前返回错误。
可手动使用同平台另一款官方列出的免费文本模型做连接检查：

```bat
D:\conda-envs\pytorch\python.exe -m scripts.check_llm --direct --model glm-4-flash-250414
```

仍使用本人 BigModel 通用 API 密钥；可用性和权限以账号实际返回为准，不保证另一模型一定空闲。此操作只更换本次待测的聊天模型，不修改 PushT 策略或默认聊天模型。脚本不会自动重试或切换模型，也不接受免费列表之外的模型名称。
GLM-4-Flash-250414 的请求不包含 `thinking` 参数。参考：[官方免费模型列表](https://docs.bigmodel.cn/cn/guide/start/model-overview)、[GLM-4 模型及工具调用能力](https://docs.bigmodel.cn/cn/guide/models/text/glm-4)。
成功时应看到模型文本回复和“API 文本调用检查通过”。本地可验证依赖、请求配置及模拟响应；真实平台连接必须由持有密钥的学习者在本机运行确认。
学习者随后确认文本连接成功，接下来验证下面的真实工具调用。

## 首个 Agent：查询失败记录并分析

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.run_agent --direct
```

本步骤默认使用刚用于连接测试的免费模型 `glm-4-flash-250414`，批次为 `batch_20261116_140713_758858`，策略为 `model`。仍在本机隐藏输入本人 API Key。可以用 `--model`、`--batch-id`、`--policy`、`--timeout` 指定这些选项。

运行流程：

1. 模型根据问题请求调用 `get_failure_cases(batch_id, policy)`。
2. LangChain 执行本地工具，复用学习者已经完成的失败筛选函数。
3. 工具读取已有 JSON，返回真实失败记录与分类计数。
4. 模型依据返回结果填写实验方案 JSON；Python 自动生成完整事实表，检查方案后输出中文报告。终端同时显示工具参数、实际计数与检查结果。

正常需要两次模型请求；每次运行最多允许两次模型调用，单次失败不自动重试，也不会自动换模型。仅开放选定批次的失败查询，模型没有训练、仿真、执行命令或任意文件读取工具。
如果模型没有真正查询工具、返回了错误批次/策略，或没有最终文本，程序不会将其认定为完成的 Agent 分析。

成功时在 `outputs/agent_analyses/agent_时间戳/` 保存：

- `analysis.md`：Python 根据工具生成的事实表，以及通过检查的大模型实验方案；未通过时明确标记报告不完整。
- `tool_trace.json`：模型名称、批次、策略、工具调用参数及返回的证据数据，不含 API Key。
- `model_response.txt`：保留模型原始回答，用于检查格式与内容。
- `validation.json`：结构和案例引用检查的结果，及未通过的原因。
- `proposal.json`：仅在通过检查时保存的结构化实验方案。

首次运行时重点核对：模型策略查询结果应为 5 条失败记录，其中 3 条“物体未明显移动”、2 条“物体移动但最终覆盖率下降”。失败索引并不包含完整实验分母，不能只凭它算总体成功率。
提示词要求区分现象与根因假设；工具中的视频路径不能证明模型实际观看了视频。自然语言分析仍需要对照工具记录检查，不能因为工具循环跑通就认定所有结论正确。
本地检查使用真实 LangChain 循环、真实失败索引和模拟模型回复，验证工具查询、参数范围、输出保存及调用上限。模拟输出单独保存在 `outputs/agent_checks/`，不作为真实大模型实验结果。

首次真实 Agent 运行已完成：`outputs/agent_analyses/agent_20261116_161030_514868/`，模型为 `glm-4-flash-250414`，终端记录耗时约 12.1 秒。工具参数为本批次、`policy=model`，正确返回 5 条失败记录和 3/2 分类计数；返回的 20 个证据文件路径均存在。
该报告正确汇总了数量，但没有按类别完整对应 seed，且只引用了 seed 100 的证据，遗漏第二类失败的证据示例。“优化算法”的建议也没有明确的修改项和验证方法。因此目前确认的是实际工具调用与报告生成已跑通，不能把报告生成成功等同于分析质量已达标。

### 报告完整性与实验方案检查（新版）

运行命令保持不变。事实表按真实工具记录列出每类数量、全部 seed、至少一个存在的证据文件，以及代表案例的覆盖率变化，不让模型自行重写数量或选择是否遗漏某类。
工具额外返回原批次的 checkpoint、seeds 和 max_steps，方便明确对照条件。

大模型只填写一项待验证方案，包含：假设、来自本次查询的 case_id、一个修改项及不同的对照/实验设置、具体操作、固定条件、比较指标及判定方法。
固定条件必须包含场景种子、最大步数、观测预处理；任务指标必须包含平均最终覆盖率和平均覆盖率增量。数值相同但写法不同（例如 `1.0` 与 `1`）不能作为两个不同实验设置。
方案必须标记为 `proposed_unverified`；字段缺失、错误案例引用、泛泛的修改项、遗漏关键指标等不能通过检查。

没有通过时，程序仍保存完整事实表、原始回答及失败原因，返回未完成状态，不自动重试或执行方案。通过只代表结构和引用满足要求，不能证明建议合理、确定了根因或一定改善任务；具体参数与操作仍需人工审阅。
当前不自动训练或执行对照实验。先让报告提供可以核对、可以实施的方案，再决定下一步实验。

离线检查命令（不会读取本人密钥或调用真实模型）：

```bat
D:\conda-envs\pytorch\python.exe -m unittest discover -s tests -v
```

检查使用临时文件与模拟模型响应，覆盖完整分类、缺失证据、旧自由文本、缺字段、错误引用、相同设置、任务指标要求及真实 LangChain 两次请求的处理流程。检查文件位于 D 盘本项目 `outputs/agent_checks` 下的临时子目录。

新版首次真实运行位于 `outputs/agent_analyses/agent_20261116_163816_412576/`，事实表完整，方案通过结构与引用检查。模型提出将 `action_delta_scale` 从 1.0 降至 0.7，但其“累计路径长”的解释缺乏单步动作过大的证据，并把“路径长度减少”单独作为支持条件，不能直接采用为任务改善结论。
审查记录另存为同目录 `review.md`，原始回答、方案和结构检查结果均保留。审查提出仅改变缩放因子，对比 0.7、1.0、1.5，以相同场景的覆盖率与成功情况作为主要比较对象；后续完成的对照结果见下一节。

## 动作缩放对照实验（已完成）

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.evaluate_action_scales
```

固定本次残差模型的最佳 checkpoint、seed 100～104、每场最多 300 步，比较缩放 0.7、1.0、1.5，共 15 场。只评测，不训练；输出均位于 D 盘 `outputs/scale_evaluations/scale_时间戳`。
默认记录视频，可用 `--no-video` 关闭；`--gif` 可额外导出动画。脚本要求历史参考批次与本次权重路径、种子和步数匹配。

动作定义为 `clip(current_position + scale * (model_target - current_position))`，目标和当前位置均为同一仿真坐标单位。它缩放的是目标位移，并不保证物理执行后的实际位移严格按比例变化。
默认 1.0 保持原行为；每个种子先运行 1.0 组并核对旧轨迹全部已有列，再执行另两组。轨迹新增原始模型目标、缩放后未裁剪目标、最终动作、缩放值及是否裁剪，便于复查。
单场也可使用 `scripts.rollout_policy --action-delta-scale 0.7`；此参数仅用于模型策略。原有脚本不传参数时仍为 1.0。

本次结果目录：`outputs/scale_evaluations/scale_20261116_165636_524140/`。

| 缩放 | 成功数 | 平均最终覆盖率 | 平均覆盖率增量 | 物体未明显移动 |
|---|---|---|---|---|
| 0.7 | 0/5 | 0.080012 | -0.005267 | 3 |
| 1.0 | 0/5 | 0.075941 | -0.009338 | 3 |
| 1.5 | 0/5 | 0.062963 | -0.022317 | 3 |

相对 1.0，0.7 在 seed 102、104 中最终覆盖率更高，另 3 场相同；1.5 在这两场更低，另 3 场相同。所有组中的 seed 100、101、103 仍为物体未明显移动。
0.7 减轻的是原本两场覆盖率下降的幅度，并未让它们相对初始场景取得正增长，也没有改善 Agent 引用的三个静止案例。因此只支持局部相对改善，不能确认其原始根因解释，或认定缩放已解决任务。
1.5 在本次场景未改善任务，也不能把动作幅度偏小直接当作可以通过简单放大解决的问题。

本次检查包括：5 个 1.0 对照轨迹逐步复现（最大数值差约 1.18e-16，容限 1e-6）、相同种子的初始状态与图片匹配、权重 SHA256 不变、4500 行动作符合缩放公式、15 段 MP4 共 4515 帧均可解码。所有组均未发生动作边界裁剪。

主要输出：

- `experiment_summary.json`：配置、分组统计、场景配对和历史对照核对结果。
- `comparison.csv`、`comparison.png`：三组汇总表和图。
- `paired_differences.csv`：相对 1.0 的逐种子差值。
- `episodes.csv`：全部 15 场指标。
- `results.md`：可直接阅读的结果说明。
- `scale_*/seed_*/`：每场轨迹、图片、视频、summary 和失败现象分析。

新实验属于独立的缩放评测结果，尚未自动接入当前只查询原批次失败索引的 Agent 工具。小规模结论限于这 5 个固定场景，未证明总体泛化效果。

## 训练诊断：现有残差模型的视觉特征为零

在决定扩充训练数据前，对 `bc_20261115_181206_344825/best.pt` 做了只读诊断。按其归档划分检查全部 2581 个训练样本和 159 个验证样本，CNN 编码器输出的 9216 维向量在所有 2740 个样本上均为零；同结构、seed 42 的新初始化模型在相同首批输入上有非零且随图片变化的特征。
记录位于 `outputs/training_diagnostics/residual_bc_20261115_181206_344825_encoder.json`，检查使用现有 CUDA 环境，没有更新权重或重新划分数据。

这意味着该 checkpoint 在已检查的这些观测上没有通过图像特征利用物体场景信息，动作头仍可依靠推杆位置产生不同输出。它不能证明对所有可能图片都忽略视觉，也不能单独证明最初为何出现全零特征。
训练记录同时显示，原数据上最佳训练 MSE 相对初始化仅下降约 3.38%。因此应优先排查训练过程和视觉分支，先在少量示范上验证拟合能力，再用相同结构、重新初始化参数进行受控重训。较低学习率可作为待验证设置，不能未经实验就认定学习率是唯一原因。
确认视觉特征和训练拟合恢复后，再扩大示范轨迹，并采用多轨验证及独立测试划分。直接扩数据或替换更大网络目前都无法保证解决已发现的问题。

## 小样本检查与原数据重训（已完成）

小样本检查：`D:\conda-envs\pytorch\python.exe -m scripts.diagnose_training`。固定原训练集 episode 0 的 32 帧和初始化，学习率 0.001/0.0001 各训练 400 次更新，均可拟合；结果位于 `outputs/training_diagnostics/micro_20261116_183744_116213`。
第一步 CNN 梯度为零是末层零初始化的预期现象，之后应检查是否出现非零梯度。记录同时检查整张图像的特征向量是否全零，并在推杆状态不变时只交换图片，测量动作输出变化。后者不证明视觉理解正确，也不等于动作误差。

原数据学习率对照仍使用归档划分。`train_policy.py` 新增 `--manifest`，不会改写当前缓存划分；默认学习率改为 0.0001，0.001 对照可显式指定。

```bat
D:\conda-envs\pytorch\python.exe -m scripts.train_policy --epochs 20 --batch-size 16 --lr 0.0001 --seed 42 --manifest D:\codepy\robot_agent\outputs\runs\bc_20261115_181206_344825\data_manifest.json
```

两组均为 2581 帧训练、159 帧验证，20 轮 / 3240 次更新，网络结构未变：

| 学习率 | 运行目录 | 最后训练 MSE | 最低验证 MSE | 最优轮次 | 最后训练样本全零视觉比例 |
|---|---|---|---|---|---|
| 0.001 | bc_20261116_184132_470922 | 0.0011951 | 0.0011743 | 19 | 100% |
| 0.0001 | bc_20261116_184236_319135 | 0.0002233 | 0.0012401 | 3 | 0% |

旧学习率首轮结束即出现全部训练样本特征归零；新学习率保持非零视觉特征，最后训练拟合误差下降约 82%，但验证误差没有改善。小样本上两种学习率都能拟合，因此不能泛化为“大学习率在任何数据上都会失效”。
`metrics.csv` 新增视觉特征全零比例、固定状态的图片置换影响、最后一批梯度范数和累计更新步数。checkpoint 保存对应诊断，`summary.json` 包含 best/last 的诊断及更新预算。旧权重文件保持不变。

低学习率 best.pt（第 3 轮）与 last.pt（第 20 轮）的 5 种子 / 300 步评测：

| 权重 | 批次 | 成功数 | 平均最终覆盖率 | 平均覆盖率增量 |
|---|---|---|---|---|
| best.pt | batch_20261116_184549_524042 | 0/5 | 0.078106 | -0.007173 |
| last.pt | batch_20261116_184621_207485 | 0/5 | 0.155367 | +0.070088 |

第 20 轮在 seed 100 中覆盖率从 0.133139 提高到 0.483577，但尚未成功；另外四场物体未明显移动。不能以这一场或平均值提升认定已泛化。best.pt 只是验证 MSE 最低，不代表闭环任务最优。
两个批次均已生成失败索引和动作幅度诊断，当前 Agent 可用 `--batch-id` 查询相应批次；训练诊断与跨实验结果比较仍需后续工具接入。

综合结果位于 `outputs/training_diagnostics/comparison_20261116_185430_012230`，包含 `results.md`、`comparison.json` 与 `training_diagnostics.png`。本轮通过 24 项离线检查，闭环初始状态与历史场景一致；原权重 SHA256 未变。

## 数据规模对照：20 → 100 条训练轨迹（已完成）

全部 206 条轨迹已缓存到 D 盘，原来的 21 条记录复用，未覆盖默认旧划分。新轨迹抽查 episode 21、123、204 的中间帧，独立随机定位原视频后与缓存逐像素一致。

新清单位于 `data/pusht/splits/nested_20_100_seed42/`：

- `small_manifest.json`：原 20 条训练轨迹，2581 帧。
- `large_manifest.json`：嵌套扩展到 100 条训练轨迹，12344 帧。
- 两组共用 20 条验证轨迹，2538 帧，其中保留原验证轨迹 3。
- 另留 20 条独立测试轨迹，2392 帧，未参与训练、选模和本轮模型评估。
- `split_plan.json` 冻结 seed 42 的轨迹编号。余下 66 条为未用训练池，不混入验证或测试。

准备方法（清单目录已存在时直接复用，不重复生成）：

```bat
D:\anaconda3\envs\robot-agent\python.exe -m scripts.prepare_dataset --max-episodes 206 --reuse-cache --output-manifest D:\codepy\robot_agent\data\pusht\cache\inventory_206.json
D:\conda-envs\pytorch\python.exe -m scripts.prepare_expanded_splits --inventory D:\codepy\robot_agent\data\pusht\cache\inventory_206.json --output D:\codepy\robot_agent\data\pusht\splits\nested_20_100_seed42
```

`inventory_206.json` 是缓存清单，保留入门划分字段，不用于新实验训练。新实验应明确指定冻结的 `small_manifest.json` 或 `large_manifest.json`，默认旧 `cache/manifest.json` 仍只有原 20 条训练轨迹。

数据规模比较固定相同初始化、学习率 0.0001、batch size 16、3240 次更新、每 324 次更新验证。使用均匀有放回抽样，每批完整，确保两组都训练 51840 个样本批次项。视觉探针也使用相同的原训练图片。

```bat
D:\conda-envs\pytorch\python.exe -m scripts.train_fixed_budget --manifest D:\codepy\robot_agent\data\pusht\splits\nested_20_100_seed42\large_manifest.json --probe-manifest D:\codepy\robot_agent\data\pusht\splits\nested_20_100_seed42\small_manifest.json --updates 3240 --eval-every 324
```

固定预算下，“epoch”记录样本累计曝光量除以训练集帧数的等效遍历量，主要应看 `optimizer_step` 和预算。checkpoint 和单场 summary 均保留所选更新步数。另以同样大数据和设置补充至 16200 次更新，单独观察更长训练，未把它混同为数据增加的效果。

| 实验 | 运行目录 | 最低共同验证 MSE | 最优更新步 | 10 种子成功数 | 平均覆盖率增量 |
|---|---|---|---|---|---|
| 20 条 / 3240 更新 | bc_20261116_191947_828140 | 0.0014550 | 324 | 0/10 | +0.000000 |
| 100 条 / 3240 更新 | bc_20261116_192031_762173 | 0.0010043 | 2916 | 0/10 | -0.004829 |
| 100 条 / 16200 更新 | bc_20261116_193452_801036 | 0.0009650 | 5832 | 0/10 | +0.069049 |

前两组最低共同验证误差相对降低约 31%；补充训练组再降低约 3.9%。所有组的训练和验证观测均未出现整张图片编码特征全零。训练误差较低不能单独说明泛化更好，不同训练集之间尤其如此。
闭环固定 seed 100～109、每场最多 300 步，每个模型均有同场景保持当前位置基线。补充组在 102、103、104、109 中提高重合比例，但仍没有完成任务。这些是开发诊断种子，不是最终独立测试。

评测批次：`batch_20261116_192439_366309`、`batch_20261116_192521_550779`、`batch_20261116_194154_310421`，均已完成并生成失败索引，可由 Agent 的已有查询工具读取。新的训练与跨实验指标查询仍需后续工具接入。
综合报告位于 `outputs/data_expansion/comparison_20261116_194808_419969`，含 `results.md`、`comparison.json`、等预算曲线 `comparison.png` 和补充训练曲线 `longer_training.png`。

本轮 29 项检查通过，验证了轨迹级不重叠、预算完全相同、采样不跳步、保留旧划分等。另对训练 episode 0 的一步自由推杆运动进行核对，环境结果与数据下一帧位置差小于 1e-5；记录在 `outputs/data_expansion/free_motion_check.json`，只验证这一步的坐标和控制时序一致性，不证明全部接触动力学一致。

## 连续两帧输入：先检查数据配对

`robot_agent/history_dataset.py` 的 `PushTHistoryDataset` 在原缓存上读取历史，不重新下载数据。默认使用两帧，按“上一帧、当前帧”排列；第 0 帧重复为 `[0, 0]`，不会借用前一条轨迹。标签仍是当前帧的二维示范动作，样本数量与冻结的 100 条训练 / 20 条验证划分保持一致。20 条预留测试轨迹不加载。

在 Anaconda Prompt 运行：

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.check_history_dataloader
```

应看到 `image: [4, 2, 3, 96, 96]`、`state: [4, 2, 2]`、`action: [4, 2]`，其中图片的第 2 个维度是时间，不是颜色通道。检查脚本默认显式使用 `large_manifest.json`，并逐轨迹抽查开头、第二帧、中间及结尾，共 480 个配对样本；同时与缓存的图像、位置和动作核对。输出为 `outputs/history_checks/check_.../summary.json` 与 `two_frame_example.png`。

该检查脚本只准备和检查数据，五维图片张量应传入下节的历史网络。训练与仿真采用相同的历史顺序和开头补齐规则。新增 6 项测试覆盖时间顺序、标签时刻、跨轨迹边界、单帧兼容和测试集隔离。

## 连续两帧输入：网络前向检查

新增独立的 `robot_agent/history_model.py`，保留旧模型。`HistoryResidualBehaviorCloningPolicy` 默认接收 `image=[B,2,3,96,96]` 和 `state=[B,2,2]`。先把图片按时间顺序整理成 `[B,6,96,96]`，通过同样三组 CNN/ReLU/池化得到 9216 个特征；拼接两次位置的 4 个坐标，经 `9220 → 128 → 2` 的 MLP 预测位移，再加当前帧的位置输出目标。每张图片仍有 3 个 RGB 通道，6 是两张图片的通道数合计。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.check_history_model
```

真实训练样本的 batch size 4 和 1 均通过前向检查，参数数为 1204562。最后一层仍为零初始化，初始预测等于 `state[:, -1, :]`，不能把初始 MSE 当作训练或成功的结果。检查仅保存 `outputs/history_model_checks/check_.../summary.json`，不会保存候选权重。6 项新测试覆盖通道时间顺序、当前帧残差基准、历史信息通路、单帧权重兼容、保存加载与错误形状。

相对旧单帧模型，第一层卷积增加 432 个参数、MLP 增加 256 个参数，共 688 个。为避免这一差异混入历史信息的效果，下节正式对照采用相同网络并重复当前帧作为控制组。

## 连续两帧输入：正式训练入口（2026-11-17）

`scripts/train_history_experiment.py` 顺序训练两组，每组从相同初始化重新训练：

| 组别 | 图片与位置输入 | 参数数 |
|---|---|---:|
| `repeat_current` 控制组 | 当前帧、当前帧 | 1204562 |
| `two_frame` 历史组 | 上一帧、当前帧；开头重复第 0 帧 | 1204562 |

两组采用相同的 100 条训练轨迹 / 20 条验证轨迹、seed 42、均匀有放回采样顺序、Adam、学习率 0.0001、batch size 16、16200 次参数更新、每 324 次更新验证。每组共训练 259200 个样本批次项。按最低完整验证 MSE 保存 `best.pt`，最终更新保存 `last.pt`。20 条预留测试轨迹不加载，也不按闭环诊断结果选择 checkpoint。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.train_history_experiment --updates 16200
```

输出位于 `D:\codepy\robot_agent\outputs\history_experiments\history_...`，其中两组各有 `config.json`、`data_manifest.json`、`metrics.csv`、`best.pt`、`last.pt` 和 `summary.json`。顶层 `experiment.json` 保存状态、选模结果、相同初始化 SHA256 等对照核对结果，`results.md` 是训练比较。再次运行会创建新目录。

本命令只完成训练，尚不能判断两帧是否改善任务成功率。训练后须分别使用两组打印的 `best.pt` 路径运行 `scripts.batch_evaluate --checkpoint ... --seeds 100 101 102 103 104 105 106 107 108 109 --max-steps 300`，比较成功数、覆盖率增量和末段停滞；保留独立最终测试。应显式指定新权重，旧脚本的默认权重仍指向历史实验。

`robot_agent/policy_inputs.py` 统一模型配置、离线 Dataset 与在线历史缓冲区，拒绝缺少历史顺序或模式的历史 checkpoint。`robot_agent/rollout.py` 在 reset 时清空历史，执行动作前读取已发生的观测，动作执行后才追加新帧，并在历史策略 CSV 中保存输入观测步号。`scripts/analyze_failures.py` 已适配历史策略，计算位移时只减当前帧位置。

联通测试在模拟数据上每组训练 2 次更新，验证参数确实改变、选中权重重载 MSE 一致、初始化 SHA256 相同、在线输入与离线输入逐项一致，并用更新后的权重执行真实环境 3 步。测试临时数据均在 D 盘项目输出目录，测试已清理；不是正式实验结果。完整 50 项测试通过。正式 100 条轨迹对照训练由用户启动，本次准备阶段未运行。

## 两帧候选的训练、复现与新场景评测结果

用户已完成正式训练 `outputs/history_experiments/history_20261117_104804_349840`。重复当前帧 / 两帧组的最低验证 MSE 为 0.0009661509 / 0.0003044963，分别选自更新 5184 / 10368。

原开发 seed 100～109 的配对闭环结果为 0/10 与 1/10；两帧组 seed 109 第 287 步达到 95.622% 覆盖率。在固定权重重跑后成功再次出现，整份 CSV 与原记录完全一致。两个失败案例 102、104 则曾有约 50% 覆盖率，但随后失去进展。复现及关键帧报告位于 `outputs/history_experiments/history_20261117_104804_349840/progress_review_20261117_113401_217889`。

预先冻结此前未使用的 seed 200～219、两份 checkpoint 哈希及 300 步上限后，新增开发评测两组均为 0/20 成功。控制组 / 两帧组平均最终覆盖率为 19.96% / 6.14%，两帧组逐场结果 3 场更好、13 场更差、4 场相同。权重哈希、场景配对、历史时刻与统计重算均已核对，两组已生成可供 Agent 查询的失败索引。新评测报告、协议及曲线位于 `outputs/history_experiments/history_20261117_104804_349840/new_scene_evaluation_20261117_113533_120296`。

本阶段只仿真、读取已保存记录及离线推理，不训练。单场成功可复现不能代替跨场景可靠性；新场景属于后续可用于开发的诊断数据，预留测试轨迹仍未参与训练、选模或最终测试。下一项可检验的改动是当前权重的动作位移缩放对照，仍需先冻结协议再执行，不能预先保证有效。

## 五槽网络的四组实验：历史长度 × 动作比例

`scripts/run_history_factorial.py` 先训练两个参数量相同的五槽网络，再做四组配对评测：

| 输入模式 | 五槽图像及位置的帧号 | 执行比例 |
|---|---|---|
| `two_frame_padded5` | `[t-1,t-1,t-1,t-1,t]`，只包含两帧信息 | 1.0、0.7 |
| `five_frame` | `[t-4,t-3,t-2,t-1,t]`，连续五帧信息 | 1.0、0.7 |

每组均为 1206626 个参数；不够历史时重复轨迹第 0 帧，答案为 `action[t]`。五帧仍然只预测当前一步目标。两份权重均重新训练，使用冻结的 100 条训练 / 20 条验证划分、相同初始化、采样顺序、Adam、学习率 0.0001、batch size 16、seed 42、16200 次更新，每 324 次更新验证。0.7 只用于执行 `current + 0.7 * (model_target - current)`，不改变监督答案或训练损失。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.run_history_factorial --updates 16200 --eval-every 324 --device cuda
```

默认顺序训练两组，再分别评测比例 1.0、0.7，使用相同 30 个开发 seed（100～109、200～219），每场最多 300 步，默认不录视频，保存完整 CSV 和首尾图片。主要指标是成功数，辅助指标包括最终覆盖率、覆盖率增量，以及失败场景从峰值到最终丢失至少 5 个百分点的数量。覆盖率仅用于评测，不作为策略输入。

输出目录为 `outputs/history_factorial/factorial_...`，训练前保存 `protocol.json`，两组权重各自保存在模式子目录；最终生成 `experiment.json`、`results.md`、`episodes.csv`、`comparison.csv`、`paired_effects.csv` 和 `comparison.png`。已完成训练的实验可用 `--resume-evaluation D:\codepy\robot_agent\outputs\history_factorial\具体目录` 继续评测，已保存且匹配协议的完整 episode 会复用；部分写入的目录不会被自动覆盖。

五槽支持保留了旧两槽与单帧权重加载方式，新增 CSV 字段 `input_history_observation_steps` 记录每步真实输入帧号。场景配对仍严格检查完整状态、图像与环境上限；仅初始覆盖率允许 1e-12 的面积浮点舍入。54 项测试与 960 个真实缓存配对检查通过，预留测试轨迹不参与本实验。此为单训练 seed 的开发实验，不能直接据此声称可靠泛化。

本轮已完成于 `outputs/history_factorial/factorial_20261117_115550_031572`。两帧五槽对照 / 五帧组的最低验证 MSE 为 0.0002884959 / 0.0004476618，选自更新 14904 / 10368。

| 观察历史 | 动作比例 | 成功数 | 平均最终覆盖率 | 丢失进展场景数 |
|---|---:|---:|---:|---:|
| 两帧信息补齐五槽 | 1.0 | 0/30 | 3.69% | 19 |
| 两帧信息补齐五槽 | 0.7 | 0/30 | 7.24% | 3 |
| 连续五帧 | 1.0 | 0/30 | 6.88% | 9 |
| 连续五帧 | 0.7 | 0/30 | 7.61% | 5 |

丢失进展指失败场景从峰值到最终下降至少 5 个百分点。降低比例减少部分进展丢失，但物体未明显移动的场景数分别从 0 增至 7、从 3 增至 11；全体平均初始覆盖率约 7.14%。四组均没有成功，不能将这些辅助指标改善认定为解决任务。原两槽成功 checkpoint 保留且哈希未变；新两帧五槽对照是重新训练的不同模型。

完整中文解读位于实验目录 `analysis_zh.md`；`verification.json` 核对了 120 场、36000 步、权重哈希与汇总结果。该结果仅适用于本轮架构、训练预算、训练 seed 和开发场景，不是独立最终测试。

## 当前工作基线：恢复原两槽两帧候选

当前默认仿真与离线预测权重是 `D:\codepy\robot_agent\outputs\history_experiments\history_20261117_104804_349840\two_frame\best.pt`，使用真实上一帧和当前帧、动作比例 1.0。它是原来的两槽模型，不是五槽补齐对照。默认入口已统一，并适配正确的历史输入和 checkpoint 归档数据划分；上文各阶段关于旧默认权重的说明属于历史记录。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.rollout_policy --seed 109 --max-steps 300 --gif
```

无需手动填写 checkpoint 即可运行当前基线。`scripts.one_step_policy` 也支持 `--checkpoint` 与 `--seed`，每次保存独立目录；`scripts.evaluate_policy` 支持 `--checkpoint` 与 `--split train/val`，默认使用当前权重的验证划分、2538 帧。`scripts.evaluate_action_scales` 的默认参考批次同步为两帧权重对应的 `batch_20261117_111520_475617`；重放旧缩放实验时须同时显式指定旧权重及旧参考批次。

切换后已验证默认 seed 109 仍在 287 步成功，单步入口和离线预测均完成，权重 SHA256 未变。检查记录见 `outputs/baseline_checks/check_20261117_124221_750425/summary.json`。所有五槽实验保留；本次没有重新训练，也不把可复现的一场成功视为可靠泛化。

## 单步监督与八步动作序列对照

`scripts/run_action_sequence_experiment.py` 保持两帧输入和 CNN，统一 8 步输出头后训练两组。单步对照只计算第 1 个动作的损失，其他 7 个输出不监督、不执行；序列组使用本轨迹 `action[t:t+8]` 的有效标签，越过轨迹结尾的位置置零并用掩码排除。单个锚点先对有效标签求平均，再对锚点平均，避免末尾样本因可用标签较少被降权。数据样本数量和标签的当前时间对齐均保留。

两组都是 1206368 个参数，初始化 SHA256、锚点采样顺序、100 条训练 / 20 条验证划分、Adam、学习率 0.0001、batch size 16、seed 42、16200 次更新、每 324 次验证都相同。CPU 张量线程固定为 1，GPU 仍用于训练。两组只按相同的第 1 步验证 MSE 选模；完整序列 MSE 是各自训练目标内的监测量。序列组使用更多未来动作标签，这正是待检验的监督改动，不声称标签坐标预算相同；指标中记录实际监督坐标数。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.run_action_sequence_experiment --updates 16200 --eval-every 324 --device cuda --cpu-threads 1
```

训练后自动在 30 个固定开发 seed（100～109、200～219）、最多 300 步、动作比例 1.0 下配对评测：

| 组别 | 标签 | 执行方式 |
|---|---|---|
| `single_execute1` | 只监督当前动作 | 每个控制步重新规划 |
| `sequence_execute1` | 监督未来有效 8 步 | 每次只执行第 1 步再重新规划 |
| `sequence_execute2` | 同一份 8 步权重 | 执行前 2 步再重新规划 |

输出目录为 `outputs/action_sequence_experiments/sequence_...`，含冻结协议、两组 checkpoint、指标 CSV、逐场结果、配对效果及图表。`--train-only` 只训练；`--resume-evaluation D:\codepy\robot_agent\outputs\action_sequence_experiments\具体目录` 可复用已完成的逐场结果继续评测。默认不录视频，保存初始/最终图片与完整轨迹。

序列目标是相对规划时位置预测出来的绝对目标坐标，执行第 2 步时不会再加一次新当前位置。执行 2 步不会把仿真步数上限减半；每步仍接收观测并更新两帧缓冲，只是每 2 步调用一次模型。日志同时记录 `plan_id`、`plan_start_observation_step`、`plan_action_index`、`current_observation_step` 和 `policy_called`；`input_*_observation_step` 表示生成该动作计划时真正使用的观测，而非当前已收到但未参与规划的新观测。

旧策略、默认权重及两槽输入仍保留，普通单次/批量仿真可用 `--execution-steps 2` 执行经过多步监督的序列策略；单步监督对照禁止执行未监督输出。离线预测和失败分析对序列模型默认比较第 1 步动作。实现通过 61 项测试和 960 个真实序列标签检查，包含跨轨迹边界、掩码、缓存重置、绝对坐标、计划时刻与三组评测。此为一个训练 seed 的开发实验，独立测试仍保留。

已完成的正式实验：`outputs/action_sequence_experiments/sequence_20261117_130830_664464`。单步组最低共同第 1 步验证 MSE 为 0.0002940517，八步组为 0.0004267413。三组在相同 30 个开发场景各运行最多 300 步：

| 组别 | 成功数 | 平均最终覆盖率 | 平均覆盖率增量 |
|---|---:|---:|---:|
| 单步监督，每步重规划 | 0/30 | 6.19% | -0.96 个百分点 |
| 八步监督，每步重规划 | 0/30 | 15.10% | +7.96 个百分点 |
| 八步监督，执行两步后重规划 | 0/30 | 19.49% | +12.35 个百分点 |

这是部分覆盖率改善，尚无新增成功。多步监督逐场最终覆盖率为 15 场提高、5 场下降、10 场相同；同一八步权重执行两步相对执行一步为 12 场提高、10 场下降、8 场相同。90 场、27000 步的初态配对、执行计划、共同选模指标、监督坐标预算、checkpoint 重载和权重哈希核对均通过。保留原默认基线。详情及显式候选权重回放命令见 [实验解读](D:/codepy/robot_agent/outputs/action_sequence_experiments/sequence_20261117_130830_664464/analysis_zh.md)。

## 固定八步权重的 ACT 式时间集成

`robot_agent/temporal_ensemble.py` 保存最近若干份绝对目标计划。执行时刻 `t` 对产生于 `s` 的计划取第 `t-s` 个目标，只融合对同一执行时刻的预测。每步接收两帧输入并调用模型；不重新叠加当前位置，不把合法零坐标误当成缺失，也不将不同动作时刻直接平均。过期计划自动移除，每场清空缓存。目标先加权融合，再使用原有动作缩放与边界裁剪。

参照 [ACT 第 IV-A 节及 Algorithm 2](https://arxiv.org/pdf/2304.13705)，最早到最新的计划按 `exp(-m*i)` 归一化加权；最早的 i=0，默认 m=0.01。完整 ACT 的 Transformer 和 CVAE 没有在此实现，本轮继续使用已训练的 CNN＋MLP。`--temporal-ensemble` 只能配合动作序列权重及每步模型调用，不能同时使用 `--execution-steps 2`；窗口不得超过已监督的动作数量。

```bat
cd /d D:\codepy\robot_agent
D:\conda-envs\pytorch\python.exe -m scripts.evaluate_temporal_ensemble --ensemble-window 8 --ensemble-decay 0.01 --cpu-threads 1
```

程序冻结配置后重新评测同一份八步权重的三种执行方式，逐列核对两种旧方式与历史证据，逐步核对时间集成的源计划、目标、权重和裁剪。`--resume` 加实验目录可以继续或重新核对完整记录。单次和批量仿真入口也支持 `--temporal-ensemble`、`--ensemble-window`、`--ensemble-decay`。新日志记录原始八步预测及参与加权的源计划，旧方式保持原 CSV 列。

正式结果目录 `outputs/temporal_ensemble_experiments/ensemble_20261117_170920_665010`：每步重规划 / 执行两步 / 时间集成分别为 0/30、0/30、0/30 成功，平均最终覆盖率 15.10%、19.49%、18.23%。68 项测试和 27000 步核对通过，旧对照全部 60 场与历史轨迹最大数值差 4.45e-16。时间集成没有超过执行两步的平均覆盖率，默认基线保留。详情及改善/退步回放见 [本轮解读](D:/codepy/robot_agent/outputs/temporal_ensemble_experiments/ensemble_20261117_170920_665010/analysis_zh.md)。

## 官方预训练 Diffusion Policy：单场推理参照

单独的 `scripts.prepare_pretrained_diffusion` 将官方 `lerobot/diffusion_pusht` 固定版本权重及模型卡对应源码下载到 D 盘 `external` 目录，校验权重 SHA256 并保留许可证。推理只使用该版本的官方网络、归一化和计划缓存实现，不安装完整 LeRobot 的训练/数据/硬件依赖。`robot_agent/pretrained_diffusion.py` 处理运行字段兼容、严格权重载入和输入/缓存核对；旧本地模型及默认入口保留。

依赖使用 `external/diffusion_runtime` 中的 system-site-packages venv，复用原 D 盘 PyTorch。额外依赖固定于 `requirements-pretrained-diffusion.txt`，安装清单存于 `external/diffusion_runtime/installed-packages.txt`。权重、源码以及 HF/Torch/CUDA 缓存均在 D 盘。

已准备好的环境可直接运行：

```bat
cd /d D:\codepy\robot_agent
D:\codepy\robot_agent\external\diffusion_runtime\Scripts\python.exe -m scripts.check_pretrained_diffusion --seeds 100 --sampler-seed 42 --device cuda --max-steps 300
```

官方输入采用 RGB /255 后按 checkpoint 均值/标准差归一化，位置以原始坐标传入，由官方 min/max 映射；不能复用旧策略的状态除以 512。官方策略预测 16 个时间位置，从索引 1 起取 8 个绝对目标依次执行，每步都更新观测缓冲。每份计划做 100 次 DDPM 去噪，该计算次数与环境控制步数不同。

实际单场检查 `outputs/pretrained_diffusion_checks/check_20261117_175255_435833`：seed 100 在第 185 步成功，覆盖率 95.27%，24 份计划、2400 次去噪计算。PyTorch 峰值分配显存约 1.07 GiB，平均规划耗时 2.218 秒，总运行约 54.85 秒；这一 FP32、100 次去噪配置尚未达到环境 10Hz 的实时速度。72 项测试通过，输入队列、动作缓存、预测时刻和初态一致性均已核对。

这只是一个固定场景的外部预训练能力参照，没有重新训练，不能估计总体成功率。官方权重训练的数据划分、模型规模和训练预算与本地不同，不作为本地独立测试成绩或受控架构比较。详细结果与成功 GIF 见 [本轮报告](D:/codepy/robot_agent/outputs/pretrained_diffusion_checks/check_20261117_175255_435833/analysis_zh.md)。
