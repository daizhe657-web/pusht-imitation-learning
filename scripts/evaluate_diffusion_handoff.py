"""Replay a small PushT policy up to a fixed step and test official-policy takeovers."""

import csv
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from statistics import mean

import gymnasium as gym
import gym_pusht
import numpy as np
import torch

from robot_agent.action_scaling import scale_and_clip_action
from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.pretrained_diffusion import MODEL_DIR, OfficialDiffusionAdapter, load_official_policy
from robot_agent.rollout import timestamp
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.evaluate_action_scales import write_csv, write_json
from scripts.evaluate_light_act import read_json, sha
from scripts.prepare_pretrained_diffusion import MODEL_SHA256


SOURCE = OUTPUTS / 'local_diffusion/vision_transfer_20261120_132750_792302/official/development_3240/model'
MAX_STEPS = 300
SAMPLER_SEEDS = (42, 43)
SELECTION_WINDOW = 150
MIN_COVERAGE = 0.25
MIN_PROGRESS = 0.10


@dataclass
class Case:
    seed: int
    fork_step: int
    source: Path
    summary: dict
    rows: list

    @property
    def fork_coverage(self):
        return float(self.rows[self.fork_step - 1]['coverage'])


def choose_cases():
    cases = []
    for seed in range(200, 220):
        source = SOURCE / f'seed_{seed}'
        summary = read_json(source / 'summary.json')
        with (source / 'trajectory.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        if (summary['seed'], summary['requested_steps'], summary['steps_executed'], summary['success'], len(rows)) != (
            seed, MAX_STEPS, MAX_STEPS, False, MAX_STEPS
        ):
            raise ValueError(f'Invalid source rollout for scene {seed}.')
        peak = max(rows[:SELECTION_WINDOW], key=lambda row: float(row['coverage']))
        coverage = float(peak['coverage'])
        if (coverage >= MIN_COVERAGE and coverage - summary['initial_coverage'] >= MIN_PROGRESS
                and coverage - summary['final_coverage'] >= MIN_PROGRESS):
            cases.append(Case(seed, int(peak['step']), source, summary, rows))
    if not cases:
        raise ValueError('No source rollouts met the stated handoff criteria.')
    return cases


def image_hash(observation):
    return hashlib.sha256(observation['pixels'].tobytes()).hexdigest()


def replay_rows(env, observation, info, rows):
    previous = observation
    error = 0.0
    for expected in rows:
        previous = observation
        action = np.array([expected['target_x'], expected['target_y']], dtype=np.float32)
        observation, _, terminated, truncated, info = env.step(action)
        actual = np.r_[observation['agent_pos'], info['block_pose'], info['coverage']]
        reference = [float(expected[key]) for key in ('after_x', 'after_y', 'block_x', 'block_y', 'block_angle', 'coverage')]
        error = max(error, float(np.max(np.abs(actual - reference))))
        if (error > 1e-9 or terminated != (expected['terminated'] == 'True')
                or truncated != (expected['truncated'] == 'True')):
            raise ValueError(f"Replay diverged at step {expected['step']}.")
    return previous, observation, info, error


def replay_to_fork(case, stack):
    env = gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array',
                   observation_width=96, observation_height=96, visualization_width=384, visualization_height=384)
    stack.callback(env.close)
    observation, info = env.reset(seed=case.seed)
    initial_state = np.r_[observation['agent_pos'], info['block_pose']].tolist()
    if (initial_state != case.summary['initial_state']
            or image_hash(observation) != case.summary['initial_image_sha256']
            or env.spec.max_episode_steps != MAX_STEPS):
        raise ValueError(f'Incorrect initial environment for scene {case.seed}.')
    previous, observation, info, error = replay_rows(env, observation, info, case.rows[:case.fork_step])
    coverage = env.unwrapped._get_coverage() if case.fork_step == 0 else info['coverage']
    fork = {
        'step': case.fork_step, 'coverage': float(coverage),
        'state': np.r_[observation['agent_pos'], info['block_pose']].tolist(),
        'previous_frame_sha256': image_hash(previous), 'current_frame_sha256': image_hash(observation),
        'replay_max_absolute_error': error,
    }
    return env, previous, observation, info, fork


def replay_controls(cases, folder):
    controls = {}
    for case in cases:
        with ExitStack() as stack:
            env, _, observation, info, fork = replay_to_fork(case, stack)
            _, _, info, error = replay_rows(env, observation, info, case.rows[case.fork_step:])
        controls[case.seed] = {
            'fork': fork, 'final_coverage': float(info['coverage']), 'success': bool(info['is_success']),
            'source_trajectory': str(case.source / 'trajectory.csv'), 'suffix_max_absolute_error': error,
        }
    write_json(folder / 'controls.json', controls)
    return controls


def capture_frame(observation):
    return observation['pixels'].copy(), observation['agent_pos'].copy()


def run_takeovers(policy, cases, controls, folder, sampler_seed, *, label='teacher', save_observations=True,
                  restore_case=replay_to_fork):
    torch.manual_seed(sampler_seed)
    adapter = OfficialDiffusionAdapter(policy, execution_steps=8)
    with ExitStack() as stack:
        envs, previous, observations, forks = [], [], [], []
        for case in cases:
            env, before, observation, _, fork = restore_case(case, stack)
            control = controls[case.seed]['fork']
            exact_keys = ('step', 'state', 'previous_frame_sha256', 'current_frame_sha256')
            if (any(fork[key] != control[key] for key in exact_keys)
                    or not math.isclose(fork['coverage'], control['coverage'], rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f'The two branches do not share the same replayed state for scene {case.seed}.')
            envs.append(env)
            previous.append(before)
            observations.append(observation)
            forks.append(fork)
        frames = ([[capture_frame(before), capture_frame(now)] for before, now in zip(previous, observations, strict=True)]
                  if save_observations else None)
        trajectories = [[] for _ in cases]
        active = [True] * len(cases)
        for offset in range(MAX_STEPS - min(case.fork_step for case in cases)):
            if not any(active):
                break
            actions, trace = adapter.select_actions(observations, offset,
                                                    previous_observations=previous if offset == 0 else None)
            for slot, (case, env) in enumerate(zip(cases, envs, strict=True)):
                if not active[slot]:
                    continue
                before = observations[slot]['agent_pos'].copy()
                action, _, clipped = scale_and_clip_action(before, actions[slot], 1.0,
                                                          env.action_space.low, env.action_space.high)
                step = case.fork_step + offset + 1
                observation, _, terminated, truncated, info = env.step(action)
                coverage, success = float(info['coverage']), bool(info['is_success'])
                if (step > MAX_STEPS or success != (coverage > 0.95) or not env.action_space.contains(action)
                        or (terminated or truncated) != (success or step == MAX_STEPS)):
                    raise ValueError(f'Inconsistent action or termination for scene {case.seed} at step {step}.')
                trajectory = trajectories[slot]
                trajectory.append({
                    'step': step, 'before_x': float(before[0]), 'before_y': float(before[1]),
                    'target_x': float(action[0]), 'target_y': float(action[1]),
                    'block_x': float(info['block_pose'][0]), 'block_y': float(info['block_pose'][1]),
                    'block_angle': float(info['block_pose'][2]), 'coverage': coverage, 'success': success,
                    'action_clipped': clipped, 'plan_generated': trace['plan_generated'],
                    'plan_previous_observation_step': case.fork_step + trace['input_previous_observation_step'],
                    'plan_current_observation_step': case.fork_step + trace['input_current_observation_step'],
                })
                observations[slot] = observation
                if frames is not None:
                    frames[slot].append(capture_frame(observation))
                active[slot] = not (terminated or truncated)
            if trace['plan_generated'] and (offset % 40 == 0):
                print(f'Sampler {sampler_seed} | {label} steps {offset + 1} | active scenes {sum(active)}', flush=True)
        if any(active):
            raise ValueError('Some takeover scenes did not finish within the original horizon.')
    results = []
    for slot, (case, fork, trajectory) in enumerate(zip(cases, forks, trajectories, strict=True)):
        directory = folder / f'sampler_{sampler_seed}' / f'seed_{case.seed}'
        directory.mkdir(parents=True)
        write_csv(directory / 'trajectory.csv', trajectory)
        if frames is not None:
            pixels, positions = zip(*frames[slot], strict=True)
            np.savez_compressed(directory / 'observations.npz', pixels=np.stack(pixels),
                                pusher_xy=np.stack(positions),
                                observation_steps=np.arange(case.fork_step - 1, trajectory[-1]['step'] + 1))
        result = {
            'seed': case.seed, 'sampler_seed': sampler_seed, 'fork_step': case.fork_step,
            'fork_coverage': fork['coverage'], 'control_final': controls[case.seed]['final_coverage'],
            f'{label}_final': trajectory[-1]['coverage'], f'{label}_success': trajectory[-1]['success'],
            f'{label}_peak_after_fork': max(fork['coverage'], *(row['coverage'] for row in trajectory)),
            f'{label}_steps': len(trajectory), 'source_fork_verified': True,
            'fork_max_absolute_replay_error': fork['replay_max_absolute_error'],
        }
        write_json(directory / 'summary.json', result)
        results.append(result)
    return results


def render_report(cases, results):
    lines = [
        '# 小模型轨迹的官方策略接管测试', '',
        '从 20 个已用过的开发场景中，选出前 150 步内覆盖率至少 25%、较初始提升至少 10 个百分点，'
        '且最终回落至少 10 个百分点的场景。交接点为各场前 150 步的首次最高覆盖率。'
        '筛选使用了事后已知的失败轨迹。', '',
        '对照组重放小模型的完整动作。接管组复现到交接点，完整官方策略读取交接前后两帧并在线生成动作。'
        '两组沿用原回合的 300 步上限。官方组用两个固定扩散采样种子分别运行。', '',
        '| 场景 | 交接步 | 交接覆盖率 | 小模型最终 | 官方最终（采样 42） | 官方最终（采样 43） |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for case in cases:
        runs = [row for row in results if row['seed'] == case.seed]
        score = [f"{row['teacher_final']:.2%}" + (' ✓' if row['teacher_success'] else '') for row in runs]
        lines.append(f'| {case.seed} | {case.fork_step} | {case.fork_coverage:.2%} | '
                     f"{runs[0]['control_final']:.2%} | {' | '.join(score)} |")
    lines.extend(['', f"官方接管成功 {sum(row['teacher_success'] for row in results)}/{len(results)} 次。"
                  f"平均最终覆盖率 {mean(row['teacher_final'] for row in results):.2%}，"
                  f"小模型对应的平均最终覆盖率 {mean(row['control_final'] for row in results):.2%}。", '',
                  '这里的完成条件为覆盖率严格大于 95%。试验衡量已选状态的可恢复性，'
                  '接管时刻和场景均来自有过明显进展的历史个案。', '',
                  '[预设协议](protocol.json) · [逐场记录](paired_results.csv) · [对照回放验证](controls.json)', ''])
    return '\n'.join(lines)


def main():
    validate_provenance()
    weights = MODEL_DIR / 'model.safetensors'
    policy_config = PROJECT / 'policy_config.json'
    config_hash = sha(policy_config)
    if not torch.cuda.is_available() or sha(weights) != MODEL_SHA256:
        raise RuntimeError('The cached CUDA policy checkpoint is required.')
    cases = choose_cases()
    folder = OUTPUTS / 'diffusion_handoff' / f'comparison_{timestamp()}'
    folder.mkdir(parents=True)
    write_json(folder / 'protocol.json', {
        'source': str(SOURCE), 'source_environment_seeds': list(range(200, 220)),
        'selection_window': SELECTION_WINDOW, 'min_fork_coverage': MIN_COVERAGE, 'min_progress_and_loss': MIN_PROGRESS,
        'max_steps': MAX_STEPS, 'teacher_sampler_seeds': SAMPLER_SEEDS, 'teacher_execution_steps': 8,
        'teacher_checkpoint_sha256': MODEL_SHA256, 'default_policy_config_sha256': config_hash,
        'cases': [{'seed': c.seed, 'fork_step': c.fork_step, 'fork_coverage': c.fork_coverage,
                   'trajectory_sha256': sha(c.source / 'trajectory.csv')} for c in cases],
    })
    print('Same-state handoff comparison:', folder, flush=True)
    controls = replay_controls(cases, folder)
    print('Exact control replay verified for scenes:', list(controls), flush=True)
    torch.set_num_threads(1)
    teacher, _ = load_official_policy(device='cuda')
    results = []
    for seed in SAMPLER_SEEDS:
        rows = run_takeovers(teacher, cases, controls, folder, seed)
        results.extend(rows)
        print(f'Finished sampler {seed} | successes {sum(r["teacher_success"] for r in rows)}/{len(rows)}', flush=True)
    if sha(weights) != MODEL_SHA256 or sha(policy_config) != config_hash:
        raise ValueError('Cached weights or default configuration changed during the experiment.')
    write_csv(folder / 'paired_results.csv', results)
    (folder / 'results.md').write_text(render_report(cases, results), encoding='utf-8')
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
