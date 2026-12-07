"""Re-evaluate the frozen two-stage PushT policy on additional initial states."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from robot_agent.data_io import OUTPUTS
from robot_agent.rollout import run_episode, timestamp
from scripts.compare_handoff_recovery_sampling import read_csv
from scripts.compare_near_goal_training import pose_errors
from scripts.evaluate_action_scales import write_csv, write_json
from scripts.evaluate_diffusion_handoff import Case, replay_controls
from scripts.evaluate_diffusion_recovery_training import run_cnn_takeovers
from scripts.evaluate_light_act import read_json, sha


PREVIOUS = OUTPUTS / 'cnn_recovery_training/near_goal_switch_20261121_124852_507452'
SCENE_SEEDS = list(range(13200, 13500))
WORKERS = 3
RESAMPLES = 10_000
RESAMPLE_SEED = 20261121
LABELS = {'baseline': '81 号全程', 'all_near': '到近目标区就切换', 'one_small': '至少一项误差小才切换'}


def switch_points(rows, protocol):
    first, guarded = None, None
    for row in rows:
        step = int(row['step'])
        if step > protocol['latest_switch'] or row['terminated'] != 'False' or row['truncated'] != 'False':
            break
        if step < protocol['earliest_check'] or step % protocol['execution_steps']:
            continue
        coverage = float(row['coverage'])
        if coverage < protocol['minimum_coverage']:
            continue
        position, angle = pose_errors(tuple(float(row[key]) for key in ('block_x', 'block_y', 'block_angle')))
        if position > protocol['maximum_position_error']:
            continue
        small = position <= protocol['guard_position_error_at_most'] or angle <= protocol['guard_angle_error_degrees_at_most']
        candidate = {'step': step, 'coverage': coverage, 'position_error': position, 'angle_error_degrees': angle,
                     'both_errors_large': not small}
        if first is None:
            first = candidate
        if small:
            guarded = candidate
            break
    return {'all_near': first, 'one_small': guarded}


def verify_previous_rules(protocol):
    for row in read_csv(PREVIOUS / 'paired_results.csv'):
        seed = int(row['seed'])
        trajectory = read_csv(PREVIOUS / 'baseline' / f'seed_{seed}' / 'trajectory.csv')
        found = switch_points(trajectory, protocol)
        for mode, point in found.items():
            before = row[f'{mode}_switch_step']
            after = str(point['step']) if point else ''
            if before != after:
                raise ValueError(f'Switch timing differs from the previous experiment in scene {seed}.')


def limit_threads():
    torch.set_num_threads(1)


def run_baseline(job):
    seed, path, folder, cap, horizon = job
    source = folder / f'seed_{seed}'
    rollout = run_episode(checkpoint_path=path, seed=seed, max_steps=cap, output_dir=source, execution_steps=horizon,
                          save_video=False, verbose=False)
    return rollout


def collect_baseline(folder, protocol):
    jobs = [(seed, Path(protocol['baseline']), folder / 'baseline', protocol['episode_cap'], protocol['execution_steps'])
            for seed in SCENE_SEEDS]
    episodes = []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=limit_threads) as workers:
        for index, summary in enumerate(workers.map(run_baseline, jobs), 1):
            episodes.append(summary)
            if index % 50 == 0:
                print(f'Baseline complete on {index}/{len(jobs)} scenes.', flush=True)
    return episodes


def collect_switches(folder, protocol, episodes):
    plain, all_points = {}, {}
    groups = {'first_near_goal': [], 'later_guarded_switch': []}
    for episode in episodes:
        seed = episode['seed']
        source = Path(episode['output_dir'])
        trajectory = read_csv(source / episode['trajectory'])
        points = switch_points(trajectory, protocol)
        first, guarded = points['all_near'], points['one_small']
        plain[seed] = {'success': episode['success'], 'final': episode['final_coverage']}
        all_points[seed] = points
        if first is not None:
            groups['first_near_goal'].append(Case(seed, first['step'], source, episode, trajectory))
        if guarded is not None and guarded['step'] != first['step']:
            groups['later_guarded_switch'].append(Case(seed, guarded['step'], source, episode, trajectory))

    branches = {}
    print(f"Found {len(groups['first_near_goal'])} eligible near-goal scenes.", flush=True)
    for label, cases in groups.items():
        if not cases:
            continue
        destination = folder / label
        destination.mkdir()
        controls = replay_controls(cases, destination)
        continued = run_cnn_takeovers(Path(protocol['specialist']), cases, controls, destination / 'specialist', 'specialist',
                                      {'execution_steps': protocol['execution_steps'], 'evaluation_max_steps': protocol['episode_cap']})
        for row in continued:
            if not row['source_fork_verified']:
                raise ValueError('A handoff state was not verified.')
            branches[(row['seed'], row['fork']['step'])] = {'success': row['specialist_success'], 'final': row['specialist_final']}
        print(f'Verified {len(cases)} paired switch branches for {label}.', flush=True)

    rows = []
    for seed in SCENE_SEEDS:
        row = {'seed': seed, **{f'baseline_{key}': val for key, val in plain[seed].items()}}
        for label, point in all_points[seed].items():
            state = point or dict.fromkeys(('step', 'coverage', 'position_error', 'angle_error_degrees', 'both_errors_large'))
            chosen = branches[(seed, point['step'])] if point is not None else plain[seed]
            row.update({f'{label}_switch_step': state['step'], f'{label}_switch_coverage': state['coverage'],
                        f'{label}_position_error': state['position_error'], f'{label}_angle_error_degrees': state['angle_error_degrees'],
                        f'{label}_both_errors_large': state['both_errors_large'],
                        f'{label}_success': chosen['success'], f'{label}_final': chosen['final']})
        rows.append(row)
    return rows


def summarize(rows, label):
    return {'episodes': len(rows), 'successes': sum(row[f'{label}_success'] for row in rows),
            'mean_final': mean(row[f'{label}_final'] for row in rows),
            'new_successes': [row['seed'] for row in rows if row[f'{label}_success'] and not row['baseline_success']],
            'lost_successes': [row['seed'] for row in rows if row['baseline_success'] and not row[f'{label}_success']]}


def handoff_effect(rows, label):
    matches = [row for row in rows if row[f'{label}_switch_step'] is not None]
    if not matches:
        return {'episodes': 0}
    deltas = np.asarray([row[f'{label}_final'] - row['baseline_final'] for row in matches])
    rng = np.random.default_rng(RESAMPLE_SEED)
    indices = rng.integers(len(deltas), size=(RESAMPLES, len(deltas)))
    lower, upper = np.quantile(deltas[indices].mean(axis=1), [.025, .975])
    return {'baseline': summarize(matches, 'baseline'), 'switched': summarize(matches, label), 'episodes': len(matches),
            'mean_at_handoff': mean(row[f'{label}_switch_coverage'] for row in matches), 'mean_paired_delta': float(deltas.mean()),
            'paired_delta_bootstrap_95': [float(lower), float(upper)],
            'higher': int(np.sum(deltas > 1e-6)), 'lower': int(np.sum(deltas < -1e-6)),
            'tied': int(np.sum(np.abs(deltas) <= 1e-6))}


def report(folder, overall, effects):
    lines = [
        '# PushT 两阶段切换的独立复验', '',
        '固定上一轮的 81 号推进权重、111 号近目标权重、原有两套切换规则。'
        '在 300 个新的普通开局上分别评测，切换时逐步复现前缀和最近两帧。', '',
        '## 实际切换的场次', '',
        '| 切换规则 | 场次 | 交接时覆盖率 | 同场景让 81 号继续 | 111 号接手后 | 配对差（百分点） | 成功（81 号 / 切换） |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for label, row in effects.items():
        n = row['episodes']
        if n:
            baseline, switched = row['baseline'], row['switched']
            lines.append(f"| {LABELS[label]} | {n} | {row['mean_at_handoff']:.2%} | {baseline['mean_final']:.2%} | "
                         f"{switched['mean_final']:.2%} | {100 * row['mean_paired_delta']:+.2f} | "
                         f"{baseline['successes']}/{n} / {switched['successes']}/{n} |")
        else:
            lines.append(f'| {LABELS[label]} | 0 | — | — | — | — | — |')
    lines.extend(['', '## 全部普通开局', '', '| 控制方式 | 实际切换场次 | 整场成功 | 平均最终覆盖率 |',
                  '|---|---:|---:|---:|'])
    for label, row in overall.items():
        n = effects.get(label, {}).get('episodes', 0)
        lines.append(f"| {LABELS[label]} | {n} | {row['successes']}/{row['episodes']} | {row['mean_final']:.2%} |")
    lines.extend(['', '两个切换规则对应的实际场景可能不同，各自和同场景下的 81 号继续推配对。'
                  '差值的 95% 重采样区间见汇总文件。', '',
                  '[逐场结果](paired_results.csv) · [配对统计](summary.json) · [预设协议](protocol.json)', ''])
    (folder / 'results.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    torch.set_num_threads(1)
    reference = read_json(PREVIOUS / 'protocol.json')
    if set(SCENE_SEEDS) & set(reference['scene_seeds']):
        raise ValueError('Replication scenes overlap the first switch experiment.')
    fingerprints = dict(reference['input_sha256'])
    fingerprints[str(PREVIOUS / 'protocol.json')] = sha(PREVIOUS / 'protocol.json')
    for path, expected in fingerprints.items():
        if sha(Path(path)) != expected:
            raise ValueError('A frozen checkpoint or evaluation input differs from the previous run.')
    verify_previous_rules(reference)
    protocol = {**reference, 'scene_seeds': SCENE_SEEDS, 'reference': str(PREVIOUS), 'input_sha256': fingerprints,
                'paired_resamples': RESAMPLES, 'paired_resampling_seed': RESAMPLE_SEED}
    folder = OUTPUTS / 'cnn_recovery_training' / f'near_goal_switch_replication_{timestamp()}'
    folder.mkdir()
    write_json(folder / 'protocol.json', protocol)
    print('Switch replication:', folder, flush=True)
    episodes = collect_baseline(folder, protocol)
    rows = collect_switches(folder, protocol, episodes)
    if any(sha(Path(path)) != expected for path, expected in fingerprints.items()):
        raise ValueError('A frozen input changed during evaluation.')
    write_csv(folder / 'paired_results.csv', rows)
    overall = {label: summarize(rows, label) for label in LABELS}
    effects = {label: handoff_effect(rows, label) for label in ('all_near', 'one_small')}
    write_json(folder / 'summary.json', {'status': 'complete', 'by_strategy': overall, 'actual_handoffs': effects})
    report(folder, overall, effects)
    print('Results:', folder / 'results.md', flush=True)
    return folder


if __name__ == '__main__':
    main()
