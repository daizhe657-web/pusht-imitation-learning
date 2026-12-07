"""Train and evaluate a state-only Soft Actor-Critic baseline on local PushT."""

import argparse
import csv
from copy import deepcopy
from importlib.metadata import version
import math
from pathlib import Path
from statistics import mean
import time

import gymnasium as gym
import gym_pusht
import numpy as np
import torch

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.rollout import timestamp
from robot_agent.state_sac import Actor, ReplayBuffer, SoftActorCritic, encode_state, world_action
from scripts.evaluate_action_scales import write_csv, write_json
from scripts.evaluate_light_act import sha


MAX_STEPS = 300
DEV_SEEDS = list(range(1100, 1110))
TEST_SEEDS = list(range(1200, 1230))
WIDTH, BATCH_SIZE = 128, 256
LR, GAMMA, TAU = 3e-4, 0.99, 0.005
APPROACH_DISTANCE = 128.0


def make_env():
    return gym.make('gym_pusht/PushT-v0', obs_type='state', render_mode=None, max_episode_steps=MAX_STEPS)


def check_result(reward, terminated, truncated, info, step):
    coverage = float(info['coverage'])
    success = bool(info['is_success'])
    if (not math.isfinite(coverage) or success != (coverage > 0.95) or success != terminated
            or not math.isclose(float(reward), min(1.0, max(0.0, coverage / 0.95)), abs_tol=1e-9)
            or (not terminated and truncated != (step == MAX_STEPS))):
        raise ValueError('The environment returned an inconsistent reward or episode boundary.')
    return coverage, success


def approach_potential(env, scale):
    """Measure from the pusher surface to the nearest part of the T block."""
    pusher_shape, = env.agent.shapes
    center_distance = min(shape.point_query(env.agent.position).distance for shape in env.block.shapes)
    gap = max(0.0, center_distance - pusher_shape.radius)
    return scale * math.exp(-gap / APPROACH_DISTANCE)


def shaped_reward(reward, previous_potential, next_potential, terminated):
    # Time limits bootstrap in SAC and retain the final state's potential.
    return reward + GAMMA * (0.0 if terminated else next_potential) - previous_potential


@torch.inference_mode()
def evaluate(actor, seeds):
    """A missing actor denotes the same-scene hold-position baseline."""
    env = make_env()
    rows = []
    try:
        for seed in seeds:
            observation, info = env.reset(seed=seed)
            initial_state = observation.tolist()
            initial = float(env.unwrapped._get_coverage())
            peak = initial
            total_reward = 0.
            for step in range(1, MAX_STEPS + 1):
                if actor is None:
                    action = observation[:2].astype(np.float32)
                else:
                    state = encode_state(observation, info, env.unwrapped.block)
                    action = world_action(actor(torch.from_numpy(state), deterministic=True).numpy())
                observation, reward, terminated, truncated, info = env.step(action)
                coverage, success = check_result(reward, terminated, truncated, info, step)
                total_reward += float(reward)
                peak = max(peak, coverage)
                if terminated or truncated:
                    break
            rows.append({'seed': seed, 'initial_state': initial_state, 'initial_coverage': initial,
                         'final_coverage': coverage, 'peak_coverage': peak, 'success': success,
                         'steps': step, 'episode_return': total_reward})
    finally:
        env.close()
    return rows


def summarize(rows):
    return {
        'episodes': len(rows), 'successes': sum(row['success'] for row in rows),
        'mean_initial_coverage': mean(row['initial_coverage'] for row in rows),
        'mean_final_coverage': mean(row['final_coverage'] for row in rows),
        'mean_peak_coverage': mean(row['peak_coverage'] for row in rows),
        'mean_return': mean(row['episode_return'] for row in rows),
    }


def load_actor(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    actor = Actor(data['width'])
    actor.load_state_dict(data['actor'], strict=True)
    return actor.eval()


def render_report(protocol, development, selected, test, updates, elapsed):
    approach_scale = protocol.get('approach_scale', 0.0)
    reward_description = (
        f'训练奖励在原环境奖励上加入推杆接近 T 块的势函数项，系数为 {approach_scale:g}。'
        if approach_scale else '使用原有环境奖励在线训练。'
    )
    lines = [
        '# PushT 状态版 SAC 基线', '',
        '策略使用仿真的推杆和 T 块位置、角度及速度，输出绝对推杆目标。'
        f'{reward_description}评测使用原有环境奖励，成功条件为覆盖率严格大于 95%。', '',
        f"前 {protocol['warmup_steps']:,} 步均匀随机采样动作。",
        f"训练交互 {protocol['steps']:,} 步，更新 {updates:,} 次，用时 {elapsed:.1f} 秒。"
        '用开发场景的成功数和平均最终覆盖率选择训练检查点，再在保留的仿真初态上评测。', '',
        '| 开发检查点 | 成功场次 | 平均最终覆盖率 | 平均最高覆盖率 |',
        '|---:|---:|---:|---:|',
    ]
    for row in development:
        lines.append(f"| {row['training_step']:,} | {row['successes']}/{row['episodes']} | "
                     f"{row['mean_final_coverage']:.2%} | {row['mean_peak_coverage']:.2%} |")
    lines.extend([
        '', f"选中的检查点为第 **{selected['training_step']:,}** 个环境步。", '',
        '| 新场景策略 | 成功场次 | 平均最终覆盖率 | 平均最高覆盖率 |',
        '|---|---:|---:|---:|',
    ])
    for key, name in (('hold_position', '保持位置'), ('untrained', '初始随机权重'), ('state_sac', '训练后的状态版 SAC')):
        row = test[key]
        lines.append(f"| {name} | {row['successes']}/{row['episodes']} | "
                     f"{row['mean_final_coverage']:.2%} | {row['mean_peak_coverage']:.2%} |")
    lines.extend([
        '', '本轮使用一个训练随机种子。状态策略利用仿真真值，视觉模仿学习的观察条件不同。', '',
        '[逐场评测](test_episodes.csv) · [开发曲线数据](development.csv) · [训练记录](training_episodes.csv) · '
        '[实验配置](protocol.json) · [汇总](comparison.json)', '',
    ])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--warmup', type=int, default=1_000)
    parser.add_argument('--approach-scale', type=float, default=0.0,
                        help='Weight of the discounted pusher-to-block approach potential, zero to disable.')
    parser.add_argument('--eval-every', type=int, default=20_000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--smoke', action='store_true', help='Use a small budget to verify the full pipeline.')
    args = parser.parse_args(argv)
    if args.smoke:
        args.steps, args.warmup, args.eval_every = 800, 300, 800
    if not (BATCH_SIZE <= args.warmup < args.steps and args.eval_every > 0 and args.seed >= 0):
        parser.error('Require batch size <= warmup < steps, positive eval interval and nonnegative seed.')
    if not math.isfinite(args.approach_scale) or args.approach_scale < 0:
        parser.error('Require a finite and nonnegative approach weight.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in the existing environment.')
    development_seeds = DEV_SEEDS[:2] if args.smoke else DEV_SEEDS
    test_seeds = TEST_SEEDS[:2] if args.smoke else TEST_SEEDS
    training_seed_start = 100_000 + args.seed * 100_000
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    exploration = np.random.default_rng(args.seed)
    buffer = ReplayBuffer(args.steps, args.seed + 1)
    sac = SoftActorCritic(WIDTH, LR, GAMMA, TAU, args.device)
    policy_config = PROJECT / 'policy_config.json'
    initial_config_hash = sha(policy_config)
    output = OUTPUTS / 'state_sac' / f"{'smoke' if args.smoke else 'run'}_{timestamp()}"
    output.mkdir(parents=True)
    protocol = {
        'algorithm': 'SAC with learned entropy temperature and twin Q critics', 'device': args.device, 'smoke': args.smoke,
        'seed': args.seed, 'steps': args.steps, 'warmup_steps': args.warmup, 'eval_every': args.eval_every,
        'lr': LR, 'gamma': GAMMA, 'tau': TAU, 'batch_size': BATCH_SIZE, 'width': WIDTH,
        'state': 'ground-truth position, angle as sine/cosine, and velocities',
        'reward': 'PushT plus discounted approach potential' if args.approach_scale else 'unmodified PushT reward',
        'approach_scale': args.approach_scale, 'approach_distance': APPROACH_DISTANCE,
        'max_episode_steps': MAX_STEPS, 'training_episode_seed_start': training_seed_start,
        'development_seeds': development_seeds, 'test_seeds': test_seeds,
        'selection': ['success_count', 'mean_final_coverage', 'earlier_step'],
        'gym_pusht_version': version('gym-pusht'), 'torch_version': str(torch.__version__),
        'policy_config_sha256': initial_config_hash,
    }
    write_json(output / 'protocol.json', protocol)
    print('State SAC baseline:', output, flush=True)
    start = time.perf_counter()
    development = []

    def record(step):
        actor = deepcopy(sac.actor).cpu().eval()
        path = output / f'actor_{step}.pt'
        torch.save({'width': WIDTH, 'actor': actor.state_dict(), 'training_step': step}, path)
        rows = evaluate(actor, development_seeds)
        stats = summarize(rows)
        development.append({'training_step': step, 'checkpoint': path.name,
                            'checkpoint_sha256': sha(path), **stats})
        write_csv(output / 'development.csv', development)
        print(f"Step {step:,}/{args.steps:,} | dev {stats['successes']}/{stats['episodes']} "
              f"| mean final coverage {stats['mean_final_coverage']:.2%} "
              f"| elapsed {time.perf_counter() - start:.1f}s", flush=True)

    record(0)
    env = make_env()
    episode, episode_step, updates = 0, 0, 0
    episode_return = learning_return = 0.
    try:
        observation, info = env.reset(seed=training_seed_start)
        state = encode_state(observation, info, env.unwrapped.block)
        potential = approach_potential(env.unwrapped, args.approach_scale) if args.approach_scale else 0.0
        with (output / 'training_episodes.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['training_step', 'scene_seed', 'steps', 'episode_return', 'success', 'final_coverage',
                             'learning_return'])
            for step in range(1, args.steps + 1):
                action = (exploration.uniform(-1, 1, size=2).astype(np.float32)
                          if step <= args.warmup else sac.action(state))
                observation, reward, terminated, truncated, info = env.step(world_action(action))
                episode_step += 1
                coverage, success = check_result(reward, terminated, truncated, info, episode_step)
                next_state = encode_state(observation, info, env.unwrapped.block)
                training_reward = float(reward)
                if args.approach_scale:
                    next_potential = approach_potential(env.unwrapped, args.approach_scale)
                    training_reward = shaped_reward(training_reward, potential, next_potential, terminated)
                    potential = next_potential
                buffer.add(state, action, training_reward, next_state, terminated)
                episode_return += float(reward)
                learning_return += training_reward
                state = next_state
                if step > args.warmup:
                    losses = sac.update(buffer.sample(BATCH_SIZE, sac.device))
                    updates += 1
                    if updates % 500 == 0 and not all(math.isfinite(float(loss)) for loss in losses):
                        raise ValueError(f'Nonfinite SAC loss at step {step}.')
                if terminated or truncated:
                    writer.writerow([step, training_seed_start + episode, episode_step, episode_return, success, coverage,
                                     learning_return])
                    stream.flush()
                    episode += 1
                    episode_step, episode_return, learning_return = 0, 0., 0.
                    observation, info = env.reset(seed=training_seed_start + episode)
                    state = encode_state(observation, info, env.unwrapped.block)
                    potential = approach_potential(env.unwrapped, args.approach_scale) if args.approach_scale else 0.0
                if step % args.eval_every == 0 or step == args.steps:
                    record(step)
    finally:
        env.close()
    if updates != args.steps - args.warmup:
        raise ValueError('The number of SAC updates does not match the protocol.')
    chosen = max(development[1:], key=lambda row: (row['successes'], row['mean_final_coverage'], -row['training_step']))
    checkpoint = output / chosen['checkpoint']
    if sha(checkpoint) != chosen['checkpoint_sha256'] or sha(policy_config) != initial_config_hash:
        raise ValueError('An archived configuration or chosen checkpoint changed.')
    trained_actor = load_actor(checkpoint)
    repeated = summarize(evaluate(trained_actor, development_seeds))
    if repeated['successes'] != chosen['successes'] or not math.isclose(
            repeated['mean_final_coverage'], chosen['mean_final_coverage'], abs_tol=1e-10
    ):
        raise ValueError('The selected checkpoint did not reproduce its score.')
    tests = {'hold_position': evaluate(None, test_seeds),
             'untrained': evaluate(load_actor(output / 'actor_0.pt'), test_seeds),
             'state_sac': evaluate(trained_actor, test_seeds)}
    for group, rows in tests.items():
        for baseline, candidate in zip(tests['hold_position'], rows, strict=True):
            if baseline['seed'] != candidate['seed'] or baseline['initial_state'] != candidate['initial_state']:
                raise ValueError(f'The test initial states for {group} do not match.')
    write_csv(output / 'test_episodes.csv', [{'policy': group, **row} for group, rows in tests.items() for row in rows])
    test = {group: summarize(rows) for group, rows in tests.items()}
    elapsed = time.perf_counter() - start
    write_json(output / 'comparison.json', {'status': 'complete', 'updates': updates, 'selected': chosen,
                                            'test': test, 'elapsed_seconds': elapsed})
    (output / 'results.md').write_text(render_report(protocol, development, chosen, test, updates, elapsed), encoding='utf-8')
    print('Results:', output / 'results.md', flush=True)
    return output


if __name__ == '__main__':
    main()
