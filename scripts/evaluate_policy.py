import argparse
from pathlib import Path
from robot_agent.plotting import plot_action_predictions
import torch
from robot_agent.policy_inputs import make_policy, make_policy_dataset
from robot_agent.action_sequence import first_action
from robot_agent.current_policy import select_policy

parser = argparse.ArgumentParser(description="离线比较本地 MSE 策略与示范动作；当前扩散策略请使用闭环评测。")
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--split", choices=["train", "val"], default="val")
args = parser.parse_args()
selection=select_policy(args.checkpoint)
if selection['backend']=='pretrained_diffusion':
    parser.error('当前策略是官方扩散模型。请用 scripts.batch_evaluate 做闭环评测；检查历史 MSE 模型时须显式传入 --checkpoint 旧权重路径。')
checkpoint_path = selection['checkpoint']
print("正在加载：", checkpoint_path)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)


model = make_policy(checkpoint["config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(model)
print("保存时的轮次：", checkpoint["epoch"])
# 1. 从验证集中取一个样本
split = args.split
dataset = make_policy_dataset(split, checkpoint["config"], checkpoint_path.parent / "data_manifest.json")
sample = dataset[0]

# 2. 给单个样本增加“批次”这一维
image = sample["image"].unsqueeze(0)
state = sample["state"].unsqueeze(0)

print("图片形状：", image.shape)
print("位置形状：", state.shape)

# 3. 用模型预测，你来补这一行
with torch.no_grad():
    prediction = first_action(model(image, state))

# 4. 坐标之前除以了 512，现在还原，你来补乘数
predicted_action = prediction.squeeze(0) * 512
target_action = sample["action"] * 512

print("模型预测的目标位置：", predicted_action.tolist())
print("示范者的目标位置：", target_action.tolist())

error = predicted_action - target_action
print("两个坐标的预测误差：", error.tolist())
print("两个坐标的绝对误差：", error.abs().tolist())

total_abs_error = torch.zeros(2)
total_baseline_error = torch.zeros(2) 
predictions = []
targets = []
baselines = []
with torch.no_grad():
    for index in range(len(dataset)):
        sample = dataset[index]

        image = sample["image"].unsqueeze(0)
        state = sample["state"].unsqueeze(0)

        prediction = first_action(model(image, state))
        predicted_action = prediction.squeeze(0) * 512
        target_action = sample["action"] * 512
        # 用 sample 中的当前位置，乘回 512
        current_state = sample["state"][-1] if sample["state"].ndim == 2 else sample["state"]
        baseline_action = current_state * 512
        predictions.append(predicted_action.tolist())  # predicted_action 转成列表
        targets.append(target_action.tolist())      # target_action 转成列表
        baselines.append(baseline_action.tolist())
        total_baseline_error += (baseline_action - target_action).abs()

        error = predicted_action - target_action

        # 填空 1：累加当前样本的绝对误差
        total_abs_error += error.abs()
    baseline_mae = total_baseline_error / len(dataset)
    print("保持当前位置的平均绝对误差：", baseline_mae.tolist())

# 填空 2：用累计误差除以样本数
mean_abs_error = total_abs_error / len(dataset)

print("当前数据划分：", split)
print("样本数：", len(dataset))
print("x、y 坐标的平均绝对误差：", mean_abs_error.tolist())

figure_path = plot_action_predictions(
    predictions,
    targets,
    baselines,
    save_path=checkpoint_path.parent / f"{checkpoint_path.stem}_{split}_predictions.png",
)

print("曲线已保存：", figure_path)
frame_errors = (
    torch.tensor(predictions) - torch.tensor(targets)
).abs().mean(dim=1)

worst_index = frame_errors.argmax().item()

print("误差最大帧：", worst_index)
print("该帧平均绝对误差：", frame_errors[worst_index].item())

from matplotlib import pyplot as plt

# 取出误差最大帧的原始图片
sample = dataset[worst_index]
current_image = sample["image"][-1] if sample["image"].ndim == 4 else sample["image"]
image = current_image.permute(1, 2, 0).numpy()

current = baselines[worst_index]
target = targets[worst_index]
predicted = predictions[worst_index]

fig, ax = plt.subplots(figsize=(7, 7))

# 让图片坐标与仿真的 0～512 坐标对应
ax.imshow(image, extent=[0, 512, 512, 0])

ax.scatter(current[0], current[1],
           color="blue", marker="o", s=80, label="Current position")

ax.scatter(target[0], target[1],
           color="red", marker="x", s=100, label="Demonstration target")

ax.scatter(predicted[0], predicted[1],
           color="orange", marker="*", s=150, label="Model prediction")

ax.legend()
ax.set_title(f"Episode {sample['episode_index']} / frame {sample['frame_index']}")

save_path = checkpoint_path.parent / "worst_frame_comparison.png"
fig.savefig(save_path, dpi=150, bbox_inches="tight")
plt.close(fig)

print("对比图片已保存：", save_path)
