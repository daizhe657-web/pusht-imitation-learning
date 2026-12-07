"""使用当前策略执行一次真实的 PushT 动作；旧模型保留两处学习练习。

运行：D:/conda-envs/pytorch/python.exe -m scripts.one_step_policy
"""

import argparse
import json
import os
from pathlib import Path

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import gymnasium as gym
import gym_pusht  # 注册 PushT 环境
import numpy as np
import torch

from robot_agent.data_io import OUTPUTS
from robot_agent.policy_inputs import HistoryObservationBuffer, checkpoint_observation_mode, make_policy
from robot_agent.plotting import plot_simulation_step
from robot_agent.rollout import timestamp
from robot_agent.action_sequence import first_action
from robot_agent.current_policy import select_policy, use_isolated_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="默认使用当前策略；显式路径用于旧模型")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument('--sampler-seed', type=int)
    args = parser.parse_args()
    selection=select_policy(args.checkpoint)
    if selection['backend']=='pretrained_diffusion':
        use_isolated_runtime('scripts.one_step_policy',selection)
        import csv
        import cv2
        from robot_agent.rollout import run_episode
        folder=OUTPUTS/'one_step'/f'step_{timestamp()}_seed_{args.seed}'
        result=run_episode(checkpoint_path=selection['checkpoint'],seed=args.seed,max_steps=1,output_dir=folder,
                           save_video=False,save_gif=False,sampler_seed=args.sampler_seed)
        with (folder/'trajectory.csv').open(newline='',encoding='utf-8') as stream:
            row=next(csv.DictReader(stream))
        before={'pixels':cv2.cvtColor(cv2.imread(str(folder/'observation_initial.png')),cv2.COLOR_BGR2RGB),
                'agent_pos':np.array(result['initial_position'])}
        after={'pixels':cv2.cvtColor(cv2.imread(str(folder/'observation_final.png')),cv2.COLOR_BGR2RGB),
               'agent_pos':np.array(result['final_position'])}
        target=np.array([float(row['target_x']),float(row['target_y'])])
        plot_simulation_step(before,after,target,save_path=folder/'comparison.png')
        (folder/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('当前策略：官方 Diffusion Policy')
        print('执行前位置：',result['initial_position'])
        print('目标位置：',target.tolist())
        print('执行后位置：',result['final_position'])
        print('对比图：',folder/'comparison.png')
        return
    checkpoint_path = selection['checkpoint']
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    scale = float(checkpoint["config"]["position_scale"])
    observation_mode = checkpoint_observation_mode(checkpoint["config"])
    model = make_policy(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 使用与训练一致的 RGB 图片和推杆位置，不再读取录制好的 Dataset。
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos",
                   render_mode="rgb_array", observation_width=96, observation_height=96)
    seed = args.seed
    try:
        before, _ = env.reset(seed=seed)
        if observation_mode == "single_frame":
            image = torch.from_numpy(before["pixels"]).permute(2, 0, 1).float().unsqueeze(0) / 255
            state = torch.from_numpy(before["agent_pos"]).float().unsqueeze(0) / scale
        else:
            history = HistoryObservationBuffer(observation_mode)
            history.reset(before["pixels"], before["agent_pos"])
            image, state = history.tensors(scale)
        print("权重：", checkpoint_path)
        print("观察模式：", observation_mode)
        print("图片形状：", list(image.shape))
        print("位置形状：", list(state.shape))
        print("执行前位置：", before["agent_pos"].tolist())

        with torch.no_grad():
            # TODO 1：调用 model，输入 image 和 state。
            prediction = first_action(model(image, state))
        if prediction is Ellipsis:
            raise NotImplementedError("请先补齐 TODO 1：prediction = 模型调用。")

        # 模型输出是归一化的目标坐标，先还原，再限制在环境允许的范围内。
        raw_action = prediction.squeeze(0).numpy() * scale
        action = np.clip(raw_action, env.action_space.low, env.action_space.high).astype(np.float32)
        if not np.isfinite(action).all() or not env.action_space.contains(action):
            raise ValueError("模型产生了无效的动作。")
        print("模型目标位置：", raw_action.tolist())
        print("实际发送的目标：", action.tolist())

        # TODO 2：调用 env.step，将 action 交给仿真环境执行一次。
        result = env.step(action)
        if result is Ellipsis:
            raise NotImplementedError("请先补齐 TODO 2：result = 环境执行动作。")
        after, reward, terminated, truncated, info = result

        print("执行后位置：", after["agent_pos"].tolist())
        print("实际位移：", (after["agent_pos"] - before["agent_pos"]).tolist())
        print("本步奖励：", float(reward))
        print("是否成功：", bool(info.get("is_success", False)))
        folder = OUTPUTS / "one_step" / f"step_{timestamp()}_seed_{seed}"
        image_path = plot_simulation_step(before, after, action, save_path=folder / "comparison.png")
        record = {"checkpoint": str(checkpoint_path), "checkpoint_epoch": checkpoint["epoch"],
                  "observation_mode": observation_mode, "history_steps": checkpoint["config"].get("history_steps", 1),
                  "seed": seed, "steps_executed": 1, "position_scale": scale,
                  "position_before": before["agent_pos"].tolist(),
                  "position_after": after["agent_pos"].tolist(),
                  "raw_target": raw_action.tolist(), "sent_target": action.tolist(),
                  "reward": float(reward), "coverage": float(info["coverage"]),
                  "terminated": bool(terminated), "truncated": bool(truncated),
                  "is_success": bool(info["is_success"])}
        (folder / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("执行前后对比图：", image_path)
    finally:
        env.close()


if __name__ == "__main__":
    main()
