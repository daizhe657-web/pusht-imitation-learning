"""步骤 1：python -m scripts.demo_pusht，打开窗口并执行随机动作。"""

import gymnasium as gym
import gym_pusht  # 注册仿真环境

def main():
    env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="human")
    try:
        observation, info = env.reset(seed=42)
        env.action_space.seed(42)
        print("观测空间：", env.observation_space)
        print("动作空间：", env.action_space)
        print("初始状态：", observation)
        for _ in range(300):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                print("本轮结束，最后一步奖励：", reward)
                observation, info = env.reset()
    finally:
        env.close()


if __name__ == "__main__":
    main()
