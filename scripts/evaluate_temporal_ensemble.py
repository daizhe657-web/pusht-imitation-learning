"""同一八步权重：每步重规划 / 执行两步 / ACT 式时间集成；不训练。"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from robot_agent.data_io import OUTPUTS
from robot_agent.failure_analysis import analyze_episode
from robot_agent.rollout import DEFAULT_CHECKPOINT, run_episode, timestamp
from robot_agent.temporal_ensemble import TemporalActionEnsemble
from scripts.evaluate_action_scales import aggregate_scale, assert_same_scene, write_csv, write_json


DEFAULT_REFERENCE = OUTPUTS / 'action_sequence_experiments/sequence_20261117_130830_664464'
SEQUENCE_CHECKPOINT = DEFAULT_REFERENCE / 'sequence8/best.pt'
CELLS = (('replan1', 1, False, 'sequence_execute1'),
         ('execute2', 2, False, 'sequence_execute2'),
         ('temporal', 1, True, None))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def compare_reference(expected, actual):
    if len(expected) != len(actual):
        raise ValueError('Control trajectory length differs from the historical reference.')
    maximum = 0.
    for old, new in zip(expected, actual):
        if old.keys() != new.keys():
            raise ValueError('Control CSV columns changed.')
        for key in old:
            if old[key] in ('True', 'False'):
                if old[key] != new[key]:
                    raise ValueError(f'Control flag changed: {key}')
            else:
                difference = abs(float(old[key]) - float(new[key]))
                maximum = max(maximum, difference)
                if not math.isfinite(difference) or difference > 1e-8:
                    raise ValueError(f'Control numeric value changed: {key}')
    return maximum


def verify_trajectory(rows, summary, *, execution, temporal, window, decay):
    if not rows or len(rows) != summary['steps_executed']:
        raise ValueError('Incomplete trajectory.')
    plans = []
    counts = []
    before = np.asarray(summary['initial_position'])
    for i, row in enumerate(rows):
        if int(row['step']) != i + 1:
            raise ValueError('Control step mismatch.')
        np.testing.assert_allclose([float(row['before_x']), float(row['before_y'])], before, rtol=0, atol=1e-9)
        before = np.array([float(row['after_x']), float(row['after_y'])])
        raw = np.array([float(row['raw_target_x']), float(row['raw_target_y'])])
        np.testing.assert_array_equal([float(row['scaled_target_x']), float(row['scaled_target_y'])], raw)
        np.testing.assert_array_equal([float(row['target_x']), float(row['target_y'])], raw.clip(0, 512).astype(np.float32))
        if (row['success'] == 'True') != (float(row['coverage']) > .95):
            raise ValueError('Success disagrees with coverage.')
        if temporal:
            plan = np.asarray(json.loads(row['prediction_targets']))
            if plan.shape != (summary['action_horizon'], 2) or not np.isfinite(plan).all():
                raise ValueError('Invalid logged prediction.')
            plans.append(plan)
            sources = list(range(max(0, i - window + 1), i + 1))
            indices = [i - source for source in sources]
            if json.loads(row['ensemble_source_observation_steps']) != sources or json.loads(row['ensemble_action_indices']) != indices:
                raise ValueError('Predictions from different execution times were combined.')
            weights = np.exp(-decay * np.arange(len(sources), dtype=np.float64))
            weights /= weights.sum()
            targets = np.array([plans[source][index] for source, index in zip(sources, indices)])
            np.testing.assert_allclose(json.loads(row['ensemble_weights']), weights, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(json.loads(row['ensemble_targets']), targets)
            np.testing.assert_allclose(raw, (weights[:, None] * targets).sum(axis=0), rtol=0, atol=1e-9)
            if (int(row['ensemble_count']) != len(sources) or int(row['current_observation_step']) != i
                    or int(row['input_current_observation_step']) != i
                    or int(row['input_previous_observation_step']) != max(0, i - 1)
                    or row['policy_called'] != 'True'):
                raise ValueError('Ensemble observation timing mismatch.')
            counts.append(len(sources))
        else:
            origin = i - i % execution
            if (int(row['plan_start_observation_step']) != origin
                    or int(row['plan_action_index']) != i % execution
                    or int(row['plan_id']) != i // execution + 1
                    or int(row['current_observation_step']) != i
                    or int(row['input_current_observation_step']) != origin
                    or int(row['input_previous_observation_step']) != max(0, origin - 1)
                    or (row['policy_called'] == 'True') != (i % execution == 0)):
                raise ValueError('Control plan timing mismatch.')
    if summary['policy_calls'] != (len(rows) + execution - 1) // execution:
        raise ValueError('Model call count mismatch.')
    if summary['success'] != (rows[-1]['success'] == 'True'):
        raise ValueError('Success summary mismatch.')
    if not math.isclose(summary['final_coverage'], float(rows[-1]['coverage']), abs_tol=1e-12):
        raise ValueError('Final coverage summary mismatch.')
    return {'steps_checked': len(rows), 'ensemble_max_count': max(counts, default=0)}


def make_plot(folder, episodes, aggregate, seeds):
    os.environ['MPLCONFIGDIR'] = str(OUTPUTS / 'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained')
    names = ['Replan every step', 'Execute 2 steps', 'Temporal ensemble']
    bars = axes[0].bar(names, [a['mean_final_coverage'] * 100 for a in aggregate])
    axes[0].bar_label(bars, fmt='%.2f', padding=3)
    axes[0].axhline(aggregate[0]['mean_initial_coverage'] * 100, color='gray', linestyle='--', label='Initial mean')
    axes[0].set_title('Mean final coverage (%)'); axes[0].legend(fontsize=8)
    bars = axes[1].bar(names, [a['successes'] for a in aggregate])
    axes[1].bar_label(bars, padding=3); axes[1].set_ylim(0, len(seeds) + 1)
    axes[1].set_title('Successful development scenes')
    lookup = {(r['cell'], r['seed']): r for r in episodes}
    for (cell, _, _, _), label in zip(CELLS, names):
        axes[2].plot(range(len(seeds)), [lookup[cell, s]['final_coverage'] * 100 for s in seeds], 'o-', markersize=3, linewidth=1, label=label)
    stride = max(1, len(seeds) // 10)
    axes[2].set_xticks(range(0, len(seeds), stride), seeds[::stride], rotation=45)
    axes[2].set_title('Paired final coverage (%)'); axes[2].set_xlabel('Scene seed'); axes[2].legend(fontsize=7)
    for axis in axes[:2]:
        axis.tick_params(axis='x', labelsize=7)
        axis.margins(y=.18)
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
    figure.savefig(folder / 'comparison.png', dpi=150); plt.close(figure)


def evaluate(folder, protocol, report):
    torch.set_num_threads(protocol['cpu_threads'])
    if sha(protocol['checkpoint']) != protocol['checkpoint_sha256']:
        raise ValueError('Candidate checkpoint changed.')
    for path, digest in protocol['reference_file_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Historical control evidence changed.')
    report.update(status='evaluating')
    write_json(folder / 'experiment.json', report)
    episodes, checks, reference_checks = [], [], []
    reference_dir = Path(protocol['reference_experiment'])
    for seed in protocol['seeds']:
        paired = None
        for cell, execution, temporal, old_cell in CELLS:
            directory = folder / 'evaluation' / cell / f'seed_{seed}'
            summary_path = directory / 'summary.json'
            if summary_path.is_file():
                summary = read_json(summary_path)
            else:
                print(f'Running {cell} / seed {seed}', flush=True)
                summary = run_episode(checkpoint_path=protocol['checkpoint'], seed=seed, max_steps=protocol['max_steps'],
                                      execution_steps=execution, temporal_ensemble=temporal,
                                      ensemble_window=protocol['ensemble_window'] if temporal else None,
                                      ensemble_decay=protocol['ensemble_decay'], output_dir=directory,
                                      save_video=False, verbose=False)
            if (Path(summary['checkpoint']).resolve() != Path(protocol['checkpoint']).resolve()
                    or summary['seed'] != seed or summary['requested_steps'] != protocol['max_steps']
                    or summary['execution_steps'] != execution or summary['action_delta_scale'] != 1.0
                    or bool(summary.get('temporal_ensemble', False)) != temporal):
                raise ValueError('Episode configuration differs from protocol.')
            if temporal and (summary['ensemble_window'] != protocol['ensemble_window'] or summary['ensemble_decay'] != protocol['ensemble_decay']):
                raise ValueError('Temporal configuration differs from protocol.')
            if paired is None:
                paired = summary
            else:
                assert_same_scene(paired, summary)
            rows = read_csv(directory / 'trajectory.csv')
            check = verify_trajectory(rows, summary, execution=execution, temporal=temporal,
                                      window=protocol['ensemble_window'], decay=protocol['ensemble_decay'])
            checks.append({'cell': cell, 'seed': seed, **check})
            if old_cell:
                old_dir = reference_dir / 'evaluation' / old_cell / f'seed_{seed}'
                assert_same_scene(read_json(old_dir / 'summary.json'), summary)
                reference_checks.append({'cell': cell, 'seed': seed,
                                         'max_abs_difference': compare_reference(read_csv(old_dir / 'trajectory.csv'), rows)})
            case, requested, realized = analyze_episode(folder, {'policy': 'model', 'seed': seed,
                                                   'episode_summary': str(summary_path.relative_to(folder))})
            drop = summary['max_coverage'] - summary['final_coverage']
            targets = np.array([[float(r['target_x']), float(r['target_y'])] for r in rows])
            jumps = np.linalg.norm(np.diff(targets, axis=0), axis=1)
            episodes.append({'cell': cell, 'seed': seed, 'steps': summary['steps_executed'],
                             'success': summary['success'], 'initial_success': summary['initial_success'],
                             'initial_coverage': summary['initial_coverage'], 'final_coverage': summary['final_coverage'],
                             'max_coverage': summary['max_coverage'], 'coverage_gain': summary['coverage_gain'],
                             'peak_to_final_drop': drop, 'lost_progress': not summary['success'] and drop >= .05,
                             'policy_calls': summary['policy_calls'], 'label': case['label'],
                             'mean_requested_offset': float(np.linalg.norm(requested, axis=1).mean()),
                             'mean_realized_step': float(np.linalg.norm(realized, axis=1).mean()),
                             'pusher_path_length': case['evidence']['pusher_path_length'],
                             'mean_target_jump': float(jumps.mean()) if len(jumps) else 0.,
                             'action_clipped_steps': summary['action_clipped_steps'], 'source_summary': str(summary_path)})
            report['completed_episodes'] = len(episodes)
            write_json(folder / 'experiment.json', report)
            print(f"  success={summary['success']} final={summary['final_coverage']:.4f} calls={summary['policy_calls']}", flush=True)
    aggregate = []
    for cell, _, _, _ in CELLS:
        rows = [r for r in episodes if r['cell'] == cell]
        aggregate.append({'cell': cell, **aggregate_scale(rows),
                          'mean_initial_coverage': float(np.mean([r['initial_coverage'] for r in rows])),
                          'mean_policy_calls': float(np.mean([r['policy_calls'] for r in rows])),
                          'mean_peak_to_final_drop': float(np.mean([r['peak_to_final_drop'] for r in rows])),
                          'mean_target_jump': float(np.mean([r['mean_target_jump'] for r in rows])),
                          'lost_progress_count': sum(r['lost_progress'] for r in rows)})
    lookup = {(r['cell'], r['seed']): r for r in episodes}
    pairs = []
    for control in ('replan1', 'execute2'):
        for seed in protocol['seeds']:
            difference = lookup['temporal', seed]['final_coverage'] - lookup[control, seed]['final_coverage']
            pairs.append({'control': control, 'seed': seed, 'final_coverage_difference': difference,
                          'control_success': lookup[control, seed]['success'], 'temporal_success': lookup['temporal', seed]['success'],
                          'outcome': 'improved' if difference > 1e-6 else ('worsened' if difference < -1e-6 else 'tied')})
    if sha(protocol['checkpoint']) != protocol['checkpoint_sha256'] or sha(protocol['existing_baseline']['checkpoint']) != protocol['existing_baseline']['sha256']:
        raise ValueError('A checkpoint changed during evaluation.')
    for name, rows in (('episodes.csv', episodes), ('comparison.csv', aggregate), ('paired_differences.csv', pairs)):
        write_csv(folder / name, rows)
    verification = {'status': 'passed', 'episode_checks': checks, 'historical_control_checks': reference_checks,
                    'total_control_steps': sum(r['steps'] for r in episodes), 'paired_initial_scenes': True,
                    'same_execution_time_targets_verified': True, 'raw_absolute_predictions_verified': True,
                    'checkpoint_unchanged': True, 'existing_baseline_unchanged': True, 'parameters_updated': False,
                    'test_evaluated': False}
    write_json(folder / 'verification.json', verification)
    paired_counts = {cell: dict(Counter(r['outcome'] for r in pairs if r['control'] == cell)) for cell in ('replan1', 'execute2')}
    report.update(status='complete', aggregate=aggregate, paired_final_coverage_counts=paired_counts, training_performed=False,
                  checkpoint_unchanged=True, test_evaluated=False)
    make_plot(folder, episodes, aggregate, protocol['seeds'])
    lines = ['# ACT 式时间集成对照', '', '沿用同一份 CNN＋MLP 八步权重，仅修改推理执行规则。本轮没有训练。', '',
             f"窗口 {protocol['ensemble_window']}，衰减系数 {protocol['ensemble_decay']}。最早到最新计划按 exp(-m*i) 加权；只融合对同一执行时刻的绝对目标，再执行边界裁剪。", '',
             '| 方法 | 成功数 | 平均最终覆盖率 | 平均覆盖率增量 | 平均模型调用数 |', '|---|---:|---:|---:|---:|']
    for row in aggregate:
        lines.append(f"| {row['cell']} | {row['successes']}/{row['episodes']} | {row['mean_final_coverage']:.2%} | {row['mean_coverage_gain']*100:+.2f} 个百分点 | {row['mean_policy_calls']:.1f} |")
    lines += ['', f'时间集成相对两组的逐场最终覆盖率差异：{paired_counts}。', '',
              '两组旧执行方式均重跑，并与历史轨迹全部列逐步核对。时间集成不代表完整 ACT，未加入 Transformer 或 CVAE。',
              '一个训练 seed 的固定权重、重复开发场景；未使用独立测试轨迹。辅助动作平滑指标不能代替成功率和覆盖率。',
              '时间融合可能增加反应滞后或混合不同动作意图，效果由本轮实际结果判断。默认基线保留。', '',
              '[ACT 原文，第 IV-A 节](https://arxiv.org/pdf/2304.13705)；具体配置见 protocol.json，逐步核对见 verification.json。']
    (folder / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(folder / 'experiment.json', report)
    print('\nExperiment complete:', folder, flush=True)
    for row in aggregate:
        print(f"{row['cell']}: success {row['successes']}/{row['episodes']} | final={row['mean_final_coverage']:.4f}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=SEQUENCE_CHECKPOINT)
    parser.add_argument('--reference-experiment', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(100, 110)) + list(range(200, 220)))
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--ensemble-window', type=int, default=8)
    parser.add_argument('--ensemble-decay', type=float, default=.01)
    parser.add_argument('--cpu-threads', type=int, default=1)
    locations = parser.add_mutually_exclusive_group()
    locations.add_argument('--output-dir', type=Path)
    locations.add_argument('--resume', type=Path)
    args = parser.parse_args(argv)
    if args.resume:
        folder = args.resume.resolve()
        evaluate(folder, read_json(folder / 'protocol.json'), read_json(folder / 'experiment.json'))
        return folder
    TemporalActionEnsemble(args.ensemble_window, args.ensemble_decay)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.max_steps, args.cpu_threads) < 1:
        parser.error('Use unique seeds and positive budgets.')
    checkpoint = args.checkpoint.resolve()
    source = args.reference_experiment.resolve()
    old_protocol, old_report = read_json(source / 'protocol.json'), read_json(source / 'experiment.json')
    digest = sha(checkpoint)
    if old_report['status'] != 'complete' or digest != old_report['groups']['sequence8']['sha256']:
        parser.error('The historical reference must use exactly this completed sequence checkpoint.')
    if args.max_steps != old_protocol['max_steps'] or not set(args.seeds) <= set(old_protocol['evaluation_seeds']):
        parser.error('Use the historical horizon and a subset of its scenes for matched replay.')
    cfg = torch.load(checkpoint, map_location='cpu', weights_only=True)['config']
    if cfg['model'] != 'ActionSequenceBehaviorCloningPolicy' or args.ensemble_window > cfg['supervised_action_steps']:
        parser.error('The ensemble window exceeds supervised action outputs.')
    references = {}
    for seed in args.seeds:
        for cell in ('sequence_execute1', 'sequence_execute2'):
            for name in ('summary.json', 'trajectory.csv'):
                path = source / 'evaluation' / cell / f'seed_{seed}' / name
                references[str(path)] = sha(path)
    folder = (args.output_dir or OUTPUTS / 'temporal_ensemble_experiments' / f'ensemble_{timestamp()}').resolve()
    folder.mkdir(parents=True, exist_ok=False)
    protocol = {'schema_version': 1, 'checkpoint': str(checkpoint), 'checkpoint_sha256': digest,
                'reference_experiment': str(source), 'reference_file_sha256': references,
                'seeds': args.seeds, 'max_steps': args.max_steps, 'cpu_threads': args.cpu_threads,
                'ensemble_window': args.ensemble_window, 'ensemble_decay': args.ensemble_decay,
                'weight_order': 'oldest_to_newest_exp_minus_decay_rank', 'action_delta_scale': 1.,
                'source_paper': 'https://arxiv.org/pdf/2304.13705',
                'parameters_updated': False, 'test_evaluated': False,
                'scope': 'one fixed training seed checkpoint, previously used development scenes, no hyperparameter sweep',
                'existing_baseline': {'checkpoint': str(DEFAULT_CHECKPOINT.resolve()), 'sha256': sha(DEFAULT_CHECKPOINT)}}
    write_json(folder / 'protocol.json', protocol)
    report = {'status': 'starting', 'training_performed': False, 'completed_episodes': 0}
    write_json(folder / 'experiment.json', report)
    print('Temporal ensemble experiment:', folder, flush=True)
    try:
        evaluate(folder, protocol, report)
    except Exception as error:
        report.update(status='failed', error=repr(error)); write_json(folder / 'experiment.json', report)
        raise
    return folder


if __name__ == '__main__':
    main()
