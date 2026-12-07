"""Compare native eight-step execution with a four-step replan on the same PushT scenes."""

import csv
import json
from statistics import mean

import torch

from robot_agent.data_io import OUTPUTS, PROJECT
from robot_agent.pretrained_diffusion import MODEL_DIR, load_official_policy
from robot_agent.rollout import timestamp
from scripts.batch_diffusion_policy import run_chunk
from scripts.check_pretrained_diffusion import validate_provenance
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.prepare_pretrained_diffusion import MODEL_SHA256, sha


REFERENCE = OUTPUTS / 'batch_evaluations' / 'batch_20261117_185004_515063'
DROP_THRESHOLD = 0.05


def summarize(episodes):
    drops = [row['max_coverage'] - row['final_coverage'] for row in episodes]
    return {
        'scenes': len(episodes),
        'successes': sum(row['success'] for row in episodes),
        'mean_final_coverage': mean(row['final_coverage'] for row in episodes),
        'mean_peak_coverage': mean(row['max_coverage'] for row in episodes),
        'mean_peak_to_final_drop': mean(drops),
        'drop_at_least_5pp_scenes': sum(drop >= DROP_THRESHOLD for drop in drops),
        'mean_steps': mean(row['steps_executed'] for row in episodes),
    }


def pair_episodes(control, treatment):
    if control['seed'] != treatment['seed']:
        raise ValueError('The paired scenes use different seeds.')
    assert_same_scene(control, treatment)
    # Both runs must apply the same first plan until the four-step variant replans.
    keys = ('raw_target_x', 'raw_target_y', 'after_x', 'after_y', 'coverage')
    prefixes = []
    for episode in (control, treatment):
        trajectory = PROJECT / episode['output_dir'] / episode['trajectory']
        with trajectory.open(newline='', encoding='utf-8') as file:
            prefixes.append([tuple(float(row[key]) for key in keys) for row in csv.DictReader(file)][:4])
    if len(prefixes[0]) != len(prefixes[1]) or any(
        abs(left - right) > 1e-4
        for a, b in zip(*prefixes, strict=True)
        for left, right in zip(a, b, strict=True)
    ):
        raise ValueError(f"First-plan actions or observations diverged in seed {control['seed']}.")
    pair = {'seed': control['seed'], 'initial_coverage': control['initial_coverage']}
    for name, row in (('execute8', control), ('execute4', treatment)):
        for key in ('success', 'steps_executed', 'final_coverage', 'max_coverage', 'policy_calls'):
            pair[f'{name}_{key}'] = row[key]
        pair[f'{name}_peak_to_final_drop'] = row['max_coverage'] - row['final_coverage']
    pair['final_coverage_change'] = treatment['final_coverage'] - control['final_coverage']
    return pair


def render_report(aggregate, pairs):
    lines = [
        '# Diffusion Policy 重规划频率对照',
        '',
        '官方权重、观测、16 步预测、100 次 DDPM 去噪和裁剪规则一致。两组使用相同的 30 个开发初态，'
        '每场最多 300 步，初始采样种子均为 42。执行 4 步的一组丢弃计划剩余动作，用最新观测重新规划。',
        '',
        '| 指标 | 执行 8 步 | 执行 4 步 |',
        '|---|---:|---:|',
    ]
    groups = [aggregate[name] for name in ('execute8', 'execute4')]
    for title, key, spec in (
        ('成功场次', 'successes', 'd'),
        ('平均最终覆盖率', 'mean_final_coverage', '.2%'),
        ('平均最高覆盖率', 'mean_peak_coverage', '.2%'),
        ('峰值到最终平均回落', 'mean_peak_to_final_drop', '.2%'),
        ('回落至少 5 个百分点的场次', 'drop_at_least_5pp_scenes', 'd'),
        ('批次规划次数', 'batch_plan_calls', 'd'),
        ('批次推理总耗时（秒）', 'select_action_seconds', '.2f'),
        ('批次运行总耗时（秒）', 'wall_seconds', '.2f'),
    ):
        values = [format(row[key], spec) for row in groups]
        if key == 'successes':
            values = [f"{value}/{row['scenes']}" for value, row in zip(values, groups, strict=True)]
        lines.append(f'| {title} | {values[0]} | {values[1]} |')
    improved = sum(row['final_coverage_change'] > 1e-6 for row in pairs)
    worsened = sum(row['final_coverage_change'] < -1e-6 for row in pairs)
    gained = [row['seed'] for row in pairs if row['execute4_success'] and not row['execute8_success']]
    lost = [row['seed'] for row in pairs if row['execute8_success'] and not row['execute4_success']]
    lines.extend([
        '',
        f'改为执行 4 步后，最终覆盖率提高 {improved} 场、下降 {worsened} 场、相当 {len(pairs) - improved - worsened} 场。',
        f'新增成功场景 {gained}，失去成功的场景 {lost}。',
        '',
        '耗时为同一 GPU 进程中固定批次的实测值。推理耗时累计 GPU 同步后的选动作时间，运行耗时还含环境和记录开销。',
        '两组第一份计划核对一致。重规划开始错开后，随机噪声与环境时刻的对应关系会改变。本轮使用一个采样种子，'
        '成绩来自开发场景。',
        '',
        '[逐场对照](paired_results.csv) · [汇总与检查](comparison.json) · [预设协议](protocol.json)',
        '',
    ])
    return '\n'.join(lines)


def main():
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('The timed comparison requires the existing CUDA diffusion runtime.')
    provenance = validate_provenance()
    reference = json.loads((REFERENCE / 'batch_summary.json').read_text(encoding='utf-8'))
    seeds = reference['seeds']
    max_steps = reference['max_steps']
    sampler_seed = reference['sampler_seed']
    if len(seeds) != 30 or len(set(seeds)) != 30 or (max_steps, sampler_seed) != (300, 42):
        raise ValueError('The cached reference no longer matches the planned evaluation.')
    source_config = PROJECT / 'policy_config.json'
    original_config_hash = sha(source_config)
    weights = MODEL_DIR / 'model.safetensors'
    folder = OUTPUTS / 'diffusion_replanning' / f'comparison_{timestamp()}'
    folder.mkdir(parents=True)
    write_json(folder / 'protocol.json', {
        'checkpoint': str(weights), 'checkpoint_sha256': MODEL_SHA256, 'device': 'cuda',
        'gpu': torch.cuda.get_device_name(), 'seeds': seeds, 'max_steps': max_steps,
        'sampler_seed': sampler_seed, 'batch_size': len(seeds), 'execution_steps': [8, 4],
        'history_steps': 2, 'action_horizon': 16, 'denoising_steps': 100, 'save_video': False,
        'success_coverage_threshold_exclusive': 0.95, 'drop_threshold_inclusive': DROP_THRESHOLD,
        'reference': str(REFERENCE), 'training_performed': False,
    })
    write_json(folder / 'provenance_snapshot.json', provenance)
    print('Offline replanning comparison:', folder, flush=True)
    policy, _ = load_official_policy(device='cuda')
    results, aggregate = {}, {}
    for steps in (8, 4):
        name = f'execute{steps}'
        print(f'Starting {name}.', flush=True)
        results[name], runtime = run_chunk(policy, folder / name, seeds, max_steps, sampler_seed,
                                           save_video=False, execution_steps=steps)
        aggregate[name] = {**summarize(results[name]), **runtime}
        write_json(folder / f'{name}_summary.json', aggregate[name])
    pairs = [pair_episodes(control, treatment)
             for control, treatment in zip(results['execute8'], results['execute4'], strict=True)]
    if sha(weights) != MODEL_SHA256 or sha(source_config) != original_config_hash:
        raise ValueError('The checkpoint or default policy configuration changed.')
    write_csv(folder / 'paired_results.csv', pairs)
    write_json(folder / 'comparison.json', {
        'status': 'complete', 'aggregate': aggregate, 'paired_scenes_verified': len(pairs),
        'same_first_actions_verified': True, 'checkpoint_and_default_config_unchanged': True,
    })
    (folder / 'results.md').write_text(render_report(aggregate, pairs), encoding='utf-8')
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
