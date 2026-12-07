"""Compare ACT runs that vary latent training or Transformer width."""

import argparse
from pathlib import Path

import numpy as np

from robot_agent.data_io import OUTPUTS
from scripts.diagnose_light_act import diagnose_checkpoint
from scripts.evaluate_action_scales import assert_same_scene, write_csv, write_json
from scripts.evaluate_light_act import read_csv, read_json, sha


METHODS = {'replan1_z0': '每步重规划', 'temporal_z0': '时间集成'}
TRAINING_DIFFERENCES = {'training_latent', 'kl_weight', 'loss', 'manifest_sha256'}


def check_training(reference, candidate, *, factor='latent'):
    original = read_json(reference / 'config.json')
    fixed = read_json(candidate / 'config.json')
    reference_mode = 'zero' if factor == 'width' else 'sampled_posterior'
    if original.get('training_latent', 'sampled_posterior') != reference_mode or fixed.get('training_latent') != 'zero':
        raise ValueError(f'Expected a {reference_mode} reference and a fixed-zero candidate.')
    if factor == 'width':
        if original['hidden_dim'] >= fixed['hidden_dim']:
            raise ValueError('The width candidate must be wider than the reference.')
        differences = {'hidden_dim', 'parameters', 'manifest_sha256'}
    else:
        differences = TRAINING_DIFFERENCES
    keys = (original.keys() | fixed.keys()) - differences
    mismatches = sorted(key for key in keys if original.get(key) != fixed.get(key))
    if mismatches:
        raise ValueError(f'Training configurations differ in {mismatches}.')
    if read_json(reference / 'data_manifest.json') != read_json(candidate / 'data_manifest.json'):
        raise ValueError('Training and validation data manifests differ.')
    original_protocol = read_json(reference / 'protocol.json')
    fixed_protocol = read_json(candidate / 'protocol.json')
    if {k: v for k, v in original_protocol.items() if k != 'config'} != {k: v for k, v in fixed_protocol.items() if k != 'config'}:
        raise ValueError('Evaluation protocols differ.')
    old_log = read_csv(reference / 'metrics.csv')
    new_log = read_csv(candidate / 'metrics.csv')
    for field in ('update', 'valid_action_coordinates_seen'):
        if [r[field] for r in old_log] != [r[field] for r in new_log]:
            raise ValueError(f'Training budgets differ in {field}.')
    if old_log[0]['validation_first_mse'] != new_log[0]['validation_first_mse']:
        raise ValueError('Initial zero-latent validation differs.')
    if any(row['training_kl'] or row['posterior_mean_abs'] or row['posterior_variance_mean'] for row in new_log):
        raise ValueError('Posterior metrics were logged for fixed-zero training.')
    return original_protocol['evaluation_seeds'], sorted(keys)


def compare_runs(reference, candidate, *, factor='latent'):
    seeds, matched_fields = check_training(reference, candidate, factor=factor)
    control, treatment = ('narrow', 'wide') if factor == 'width' else ('cvae', 'zero')
    runs = {control: reference, treatment: candidate}
    evaluations = {key: read_json(path / 'evaluation_summary.json') for key, path in runs.items()}
    training = {key: read_json(path / 'training_summary.json') for key, path in runs.items()}
    record_keys = {(method, seed) for method in METHODS for seed in seeds}
    episodes = {}
    for key, evaluation in evaluations.items():
        if evaluation['status'] != 'complete' or evaluation['checkpoint_sha256'] != sha(runs[key] / 'best.pt'):
            raise ValueError(f'The {key} evaluation is incomplete or its checkpoint hash differs.')
        records = {(row['method'], row['seed']): row for row in evaluation['episodes']}
        if len(evaluation['episodes']) != len(record_keys) or records.keys() != record_keys:
            raise ValueError(f'The {key} evaluation has missing or duplicate episodes.')
        episodes[key] = records

    pairs = []
    for method in METHODS:
        for seed in seeds:
            old = episodes[control][method, seed]
            new = episodes[treatment][method, seed]
            assert_same_scene(read_json(reference / old['episode_summary']), read_json(candidate / new['episode_summary']))
            pairs.append({'method': method, 'seed': seed, f'{control}_success': old['success'], f'{treatment}_success': new['success'],
                          f'{control}_final_coverage': old['final_coverage'], f'{treatment}_final_coverage': new['final_coverage'],
                          'coverage_difference': new['final_coverage'] - old['final_coverage']})

    diagnostics = {key: diagnose_checkpoint(path) for key, path in runs.items()}
    if diagnostics[control]['validation_indices'] != diagnostics[treatment]['validation_indices']:
        raise ValueError('Visual diagnostics used different samples.')
    counts = {}
    for method in METHODS:
        diff = np.array([row['coverage_difference'] for row in pairs if row['method'] == method])
        counts[method] = {'higher': int((diff > 1e-6).sum()), 'lower': int((diff < -1e-6).sum()),
                          'tied': int((np.abs(diff) <= 1e-6).sum()), 'mean_change': float(diff.mean())}
    output = {'status': 'complete', 'factor': factor, 'reference_run': str(reference), 'fixed_zero_run': str(candidate),
              'matched_training_fields': matched_fields, 'matched_initial_validation': True,
              'matched_data_manifest': True, 'matched_action_coordinate_budget': True, 'seeds': seeds,
              'steps_checked': sum(row['steps'] for row in evaluations[treatment]['episodes']),
              'paired_scenes_checked': len(pairs), 'training': training, 'visual_diagnostics': diagnostics,
              'evaluation': {key: e['aggregate'] for key, e in evaluations.items()}, 'paired_changes': counts,
              'checkpoint_sha256': {key: e['checkpoint_sha256'] for key, e in evaluations.items()},
              'training_seed_count': 1}
    write_csv(candidate / f'paired_{factor}_results.csv', pairs)
    write_json(candidate / f'{factor}_comparison.json', output)
    write_report(candidate, output, control, treatment)
    print('Paired comparison:', candidate / f'{factor}_comparison.md', flush=True)
    return output


def write_report(candidate, data, control, treatment):
    old_training, new_training = (data['training'][key] for key in (control, treatment))
    old_diagnostic, new_diagnostic = (data['visual_diagnostics'][key] for key in (control, treatment))
    scores = data['evaluation']
    factor = data['factor']
    if factor == 'width':
        configs = [read_json(Path(data[key]) / 'config.json') for key in ('reference_run', 'fixed_zero_run')]
        title = '轻量 ACT 的 Transformer 宽度对照'
        description = '两版都固定 z＝0，使用相同的 CNN、数据划分、采样顺序、训练步数和评测条件。改变 Transformer 隐藏维度时，前馈层和输入输出投影也随之加宽。'
        labels = [f"宽度 {config['hidden_dim']}" for config in configs]
        caveat = '同样的更新次数下，较宽的网络每次需要更多计算。初始化种子相同，两种宽度分别从头初始化。'
    else:
        title = '轻量 ACT 的固定零潜变量对照'
        description = '两版使用相同 CNN、Transformer、初始化种子、数据划分、采样顺序与训练预算。新版训练时固定 z＝0，两组推理时都固定 z＝0。'
        labels = ['CVAE', '训练固定 z＝0']
        caveat = '这次对照一起移除了训练时的后验采样与 KL 损失，因此衡量的是整套 CVAE 训练方式。'
    lines = [f'# {title}', '', description, '',
             f'| 指标 | {labels[0]} | {labels[1]} |', '|---|---:|---:|',
             f"| 推理路径参数量 | {old_diagnostic['inference_path_parameters']:,} | {new_diagnostic['inference_path_parameters']:,} |",
             f"| 最佳第一步验证 MSE | {old_training['best_first_action_val_mse_z0']:.7f} | {new_training['best_first_action_val_mse_z0']:.7f} |",
             f"| 打乱图像后的平均预测坐标变化 | {old_diagnostic['image_shuffle_first_action_change_mean_world']:.4f} | {new_diagnostic['image_shuffle_first_action_change_mean_world']:.4f} |",
             f"| 验证样本平均目标距离 | {old_diagnostic['first_action_mean_target_offset_world']:.2f} | {new_diagnostic['first_action_mean_target_offset_world']:.2f} |"]
    for method, label in METHODS.items():
        old, new = scores[control][method], scores[treatment][method]
        lines.append(f"| {label}成功数 | {old['successes']}/{old['episodes']} | {new['successes']}/{new['episodes']} |")
        lines.append(f"| {label}平均最终覆盖率 | {old['mean_final_coverage']:.2%} | {new['mean_final_coverage']:.2%} |")
        lines.append(f"| {label}物体未明显移动场次 | {old['object_static_count']} | {new['object_static_count']} |")
    lines.extend(['', f"图像诊断沿用相同 {new_diagnostic['samples']} 个验证样本。专家目标距当前位置平均 {new_diagnostic['demonstration_mean_target_offset_world']:.2f} 个坐标单位。", ''])
    for method, label in METHODS.items():
        counts = data['paired_changes'][method]
        lines.append(f"- {label}的逐场比较中，新版最终覆盖率提高 {counts['higher']} 场、下降 {counts['lower']} 场、相当 {counts['tied']} 场。")
    lines.extend(['', caveat + ' 两版各使用一个训练种子，闭环成绩来自同一批开发场景。', '',
                  f"已核对 {data['paired_scenes_checked']} 对场景的初始状态和图像，以及 {data['steps_checked']:,} 个新控制步。", '',
                  f'[候选模型评测和回放](analysis_zh.md) · [逐场结果](paired_{factor}_results.csv) · [训练与诊断数据]({factor}_comparison.json)', ''])
    (candidate / f'{factor}_comparison.md').write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--fixed-zero-run', type=Path, required=True)
    parser.add_argument('--factor', choices=('latent', 'width'), default='latent')
    args = parser.parse_args(argv)
    reference, candidate = args.reference_run.resolve(), args.fixed_zero_run.resolve()
    root = (OUTPUTS / 'act_experiments').resolve()
    if not all(path.is_relative_to(root) for path in (reference, candidate)) or reference == candidate:
        parser.error('Choose two different ACT runs under the project outputs.')
    return compare_runs(reference, candidate, factor=args.factor)


if __name__ == '__main__':
    main()
