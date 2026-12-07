"""单次闭环评测命令行入口；共享实现位于 robot_agent/rollout.py。"""

import argparse
import math
from pathlib import Path

from robot_agent.rollout import run_episode
from robot_agent.current_policy import select_policy, use_isolated_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="默认读取当前策略配置；显式路径可复现旧模型")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument('--device', choices=('cuda','cpu'))
    parser.add_argument('--sampler-seed', type=int)
    parser.add_argument("--policy", choices=["model", "hold_position"], default="model")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--action-delta-scale", type=float, default=1.0)
    parser.add_argument("--execution-steps", type=int, help="每次规划后执行几步，本地序列默认 1，官方扩散默认 8")
    parser.add_argument("--temporal-ensemble", action="store_true", help="每步预测并融合对同一执行时刻的目标")
    parser.add_argument("--ensemble-window", type=int, help="融合最近多少份计划，默认使用全部已监督动作")
    parser.add_argument("--ensemble-decay", type=float, default=0.01, help="ACT 顺序：最早计划权重最大，0 为均匀权重")
    args = parser.parse_args()
    if args.policy == 'model':
        use_isolated_runtime('scripts.rollout_policy', select_policy(args.checkpoint))
    if args.max_steps < 1:
        parser.error("max-steps must be positive.")
    if args.gif and args.no_video:
        parser.error("--gif cannot be combined with --no-video.")
    if not math.isfinite(args.action_delta_scale) or args.action_delta_scale < 0:
        parser.error("action-delta-scale must be finite and nonnegative.")
    if args.policy == "hold_position" and args.action_delta_scale != 1.0:
        parser.error("action scaling only applies to the model policy.")
    run_episode(checkpoint_path=args.checkpoint, seed=args.seed, max_steps=args.max_steps,
                policy=args.policy, save_video=not args.no_video, save_gif=args.gif,
                action_delta_scale=args.action_delta_scale, execution_steps=args.execution_steps,
                temporal_ensemble=args.temporal_ensemble, ensemble_window=args.ensemble_window,
                ensemble_decay=args.ensemble_decay, device=args.device, sampler_seed=args.sampler_seed)


if __name__ == "__main__":
    main()
