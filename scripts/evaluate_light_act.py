"""Evaluate one trained light ACT checkpoint with z=0, with and without temporal ensembling."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from robot_agent.current_policy import CONFIG_PATH, LEGACY_CHECKPOINT
from robot_agent.data_io import OUTPUTS
from robot_agent.failure_analysis import analyze_episode
from robot_agent.rollout import run_episode
from scripts.evaluate_action_scales import aggregate_scale, assert_same_scene, write_csv, write_json
from scripts.evaluate_temporal_ensemble import verify_trajectory


LOCAL_SEQUENCE = OUTPUTS / 'action_sequence_experiments/sequence_20261117_130830_664464'
LOCAL_TEMPORAL = OUTPUTS / 'temporal_ensemble_experiments/ensemble_20261117_170920_665010'
DIFFUSION_BATCH = OUTPUTS / 'batch_evaluations/batch_20261117_185004_515063'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_replay(expected, actual):
    if len(expected) != len(actual):
        raise ValueError('Replay length differs.')
    maximum = 0.
    for old, new in zip(expected, actual):
        if old.keys() != new.keys():
            raise ValueError('Replay schema differs.')
        for key, value in old.items():
            if value in ('True', 'False'):
                if value != new[key]:
                    raise ValueError('Replay flag differs.')
            else:
                left = np.asarray(json.loads(value) if value.startswith('[') else float(value))
                right = np.asarray(json.loads(new[key]) if new[key].startswith('[') else float(new[key]))
                maximum = max(maximum, float(np.abs(left - right).max(initial=0.)))
                np.testing.assert_allclose(left, right, rtol=0, atol=1e-8)
    return maximum


def plot_results(run, report, old_replan, old_temporal, diffusion):
    os.environ['MPLCONFIGDIR'] = str(OUTPUTS / 'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = read_csv(run / 'metrics.csv')
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    axes[0, 0].plot([int(r['update']) for r in metrics], [float(r['validation_first_mse']) for r in metrics])
    axes[0, 0].set(title='Zero-latent validation first-action MSE', xlabel='Optimizer updates')
    rows = [row for row in metrics if row['training_reconstruction_l1']]
    kl_trained = any(row['training_kl'] for row in rows)
    field = 'training_kl' if kl_trained else 'training_reconstruction_l1'
    title = 'Training posterior KL (unweighted)' if kl_trained else 'Training masked action L1, z=0'
    axes[0, 1].plot([int(r['update']) for r in rows], [float(r[field]) for r in rows])
    axes[0, 1].set(title=title, xlabel='Optimizer updates')
    values = [old_replan, old_temporal, report['aggregate']['replan1_z0'], report['aggregate']['temporal_z0'], diffusion]
    names = ['CNN replan1', 'CNN temporal', 'Light ACT replan1', 'Light ACT temporal', 'External diffusion']
    bars = axes[1, 0].bar(names, [r['mean_final_coverage'] * 100 for r in values], color=['#999999', '#777777', '#5b9cb3', '#3176a8', '#d49443'])
    axes[1, 0].bar_label(bars, fmt='%.1f'); axes[1, 0].tick_params(axis='x', labelsize=7, rotation=15)
    axes[1, 0].set(title='Same development scenes; external training differs', ylabel='Mean final coverage (%)', ylim=(0, 105))
    for method in ('replan1_z0', 'temporal_z0'):
        values = [r for r in report['episodes'] if r['method'] == method]
        axes[1, 1].plot(range(len(values)), [r['final_coverage'] * 100 for r in values], 'o-', markersize=3, label=method)
    axes[1, 1].axhline(95, color='gray', linestyle=':')
    axes[1, 1].set(title='Light ACT closed-loop results', xlabel='Development scene index', ylabel='Final coverage (%)', ylim=(0, 102))
    axes[1, 1].legend(fontsize=8)
    figure.savefig(run / 'comparison.png', dpi=150); plt.close(figure)


def make_report(run, report, old_replan, old_temporal, diffusion, replays):
    training, config = read_json(run / 'training_summary.json'), read_json(run / 'config.json')
    fixed_zero = config.get('training_latent') == 'zero'
    training_description = (
        '训练、验证与闭环推理统一使用 z＝0。训练使用掩码 L1。'
        if fixed_zero else
        '训练专用编码器读取当前位置与有效专家动作并学习潜变量分布。训练时采样，验证和闭环推理固定 z＝0。'
    )
    current = [report['aggregate'][name] for name in ('replan1_z0', 'temporal_z0')]
    outcome = (f"本轮每步重规划成功 {current[0]['successes']}/{current[0]['episodes']}，平均最终覆盖率 {current[0]['mean_final_coverage']:.2%}；"
               f"时间集成成功 {current[1]['successes']}/{current[1]['episodes']}，平均最终覆盖率 {current[1]['mean_final_coverage']:.2%}。")
    if not any(row['successes'] for row in current):
        outcome += ' 本轮没有得到成功执行，当前候选不提升为默认策略。'
    lines = ['# 轻量 ACT 候选试验', '',
             '**使用 D 盘已有缓存从头训练，无下载；默认 Diffusion Policy 与旧权重保留。**', '',
             outcome, '',
             '## 这次实现了什么', '',
             f'共享小型 CNN 逐帧提取空间特征。Transformer 编码观测并解码八步动作。{training_description}', '',
             f"模型总参数 {config['parameters']:,}，隐藏维度 {config['hidden_dim']}，潜变量维度 {config['latent_dim']}，注意力头 {config['nheads']}。", '',
             '## 数据、损失与预算', '',
             f"沿用 100 条训练轨迹（{config['train_samples']} 帧）、20 条验证轨迹（{config['val_samples']} 帧），预留测试未加载。Adam，学习率 0.0001，batch 16，seed 42，{training['updates']} 次更新。", '',
             f"训练损失为有效动作的逐样本平均 L1{'' if fixed_zero else '＋' + str(config['kl_weight']) + '×KL'}。梯度范数裁剪为 1。坐标沿用 /512，CNN 图像 /255。", '',
             f"仅按 z＝0 的第一步验证 MSE 选权重：最佳更新 {training['best_update']}，MSE {training['best_first_action_val_mse_z0']:.8f}；初始保持位置 MSE {training['initial_val_mse']:.8f}。最佳权重重载已核对。训练耗时约 {training['wall_seconds'] / 60:.1f} 分钟。", '',
             '## 闭环评测', '',
             '固定旧 30 个开发 seed（100～109、200～219），每场最多 300 个控制步。两种方式均用同一最佳权重、z＝0、动作比例 1；每步重规划只执行第一步，时间集成每步查询后对同一执行时刻的目标融合，窗口 8、衰减 0.01。', '',
             '| 策略 | 成功数 | 平均最终覆盖率 |', '|---|---:|---:|']
    for name, row in [('旧 CNN＋MLP 八步候选：每步重规划', old_replan), ('旧 CNN＋MLP 八步候选：时间集成', old_temporal),
                      ('轻量 ACT：每步重规划', report['aggregate']['replan1_z0']), ('轻量 ACT：时间集成', report['aggregate']['temporal_z0']),
                      ('外部官方 Diffusion Policy（训练来源不同）', diffusion)]:
        lines.append(f"| {name} | {row['successes']}/{row['episodes']} | {row['mean_final_coverage']:.2%} |")
    lines.extend(['', '![训练与闭环结果](comparison.png)', '', '## 结论边界', '',
                  '- 相同训练划分和更新次数不代表等计算量；网络、逐帧特征融合、损失、CVAE 和位置编码同时变化，不能把差异单独归因于 Transformer。',
                  '- 此轮使用一个训练种子和预设超参数。',
                  '- 评测复用开发场景，不是独立测试或可靠泛化证明。外部 Diffusion 数据、预算及采样协议不同。',
                  '- 低验证误差、有限显存开销或实现检查通过，都不等于推物成功。',
                  '## 可观看回放', '', '回放来自已评测场景，不增加评测分母；与原始轨迹逐列核对。', ''])
    for replay in replays:
        path = Path(replay['directory'])
        lines.append(f"- seed {replay['seed']}：最终覆盖率 {replay['final_coverage']:.2%}，[GIF](<{(path / 'rollout_preview.gif').as_posix()}>)、[视频](<{(path / 'rollout.mp4').as_posix()}>)。")
    diagnostic_path = run / 'posterior_diagnostics.json'
    if diagnostic_path.is_file():
        diagnostic = read_json(diagnostic_path)
        lines.extend(['', '## 训练潜变量与执行潜变量的差距诊断', '',
                      f"在固定抽取的 {diagnostic['samples']} 个验证锚点上，z＝0 的第一步坐标 MAE 为 {diagnostic['zero_latent_first_action_mae_world_xy']}；把专家动作输入后验编码器、使用其均值时为 {diagnostic['expert_conditioned_posterior_mean_first_action_mae_world_xy']}。", '',
                      '**后者看到了专家答案，只是诊断，不能作为部署成绩、选模指标或闭环成功率。**', '',
                      f"固定位置、仅把图片按批次逆序时，第一步预测平均改变约 {diagnostic['image_shuffle_first_action_change_mean_world']:.5f} 个世界坐标单位。这仅是图片敏感性探针，不证明视觉理解或失败根因。", '',
                      f"输入核对：{diagnostic.get('unique_image_histories')} 个不同图像历史，像素范围 {diagnostic.get('image_range')}；CNN 全零历史比例 {diagnostic.get('cnn_all_zero_history_fraction')}。当前低敏感性不能简单归因为样本图像相同或 CNN 全部输出零。", '',
                      '这些诊断没有改变已冻结的 checkpoint 或超参数；若训练重建与 z＝0 推理差距明显，需要后续用独立对照检验 KL 约束和视觉依赖。'])
    lines.extend(['', '## 文件', '', '- `protocol.json`：训练与评测预设。', '- `metrics.csv`：训练损失、KL 与 z＝0 验证。',
                  '- `best.pt`、`last.pt`：权重。', '- `evaluation_summary.json`、`evaluation_episodes.csv`：全部评测结果。',
                  '- `verification.json`：时间对齐、场景配对、回放与权重保留检查。', ''])
    (run / 'analysis_zh.md').write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if not run.is_relative_to((OUTPUTS / 'act_experiments').resolve()):
        parser.error('Use an existing local ACT experiment directory.')
    training, protocol = read_json(run / 'training_summary.json'), read_json(run / 'protocol.json')
    if training['status'] != 'training_complete':
        raise ValueError('Complete training and checkpoint validation first.')
    torch.set_num_threads(1)
    checkpoint = run / 'best.pt'
    checkpoint_hash = sha(checkpoint)
    preserved = {str(path): sha(path) for path in (CONFIG_PATH, LEGACY_CHECKPOINT, LOCAL_SEQUENCE / 'sequence8/best.pt')}
    record = run / 'evaluation_summary.json'
    if record.is_file():
        report = read_json(record)
        if report['checkpoint_sha256'] != checkpoint_hash:
            raise ValueError('The selected checkpoint changed.')
    else:
        report = {'schema_version': 1, 'status': 'evaluating', 'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash,
                  'seeds': protocol['evaluation_seeds'], 'max_steps': protocol['max_steps'], 'inference_latent': 'zero',
                  'evaluation_device': 'cpu', 'cpu_threads': 1, 'episodes': [], 'aggregate': {}, 'reserved_test_evaluated': False}
        write_json(run / 'evaluation_protocol.json', report.copy()); write_json(record, report)
    episodes, checks = [], []
    for seed in protocol['evaluation_seeds']:
        reference = read_json(LOCAL_SEQUENCE / 'evaluation/sequence_execute1' / f'seed_{seed}/summary.json')
        for method, temporal in (('replan1_z0', False), ('temporal_z0', True)):
            directory = run / 'evaluation' / method / f'seed_{seed}'
            path = directory / 'summary.json'
            if path.is_file():
                summary = read_json(path)
            else:
                print(f'Evaluate light ACT {method} / seed {seed}', flush=True)
                summary = run_episode(checkpoint_path=checkpoint, seed=seed, max_steps=300, execution_steps=1,
                                      temporal_ensemble=temporal, ensemble_window=8 if temporal else None,
                                      ensemble_decay=.01, save_video=False, verbose=False, output_dir=directory)
            if (Path(summary['checkpoint']).resolve() != checkpoint or summary['model'] != 'LightACTPolicy'
                    or summary['requested_steps'] != 300 or summary['seed'] != seed
                    or bool(summary.get('temporal_ensemble', False)) != temporal):
                raise ValueError('Episode differs from frozen ACT evaluation protocol.')
            assert_same_scene(reference, summary)
            rows = read_csv(directory / 'trajectory.csv')
            verification = verify_trajectory(rows, summary, execution=1, temporal=temporal, window=8, decay=.01)
            case, _, _ = analyze_episode(run, {'policy': method, 'seed': seed,
                'episode_summary': str(path.relative_to(run)), 'video': None, 'gif_preview': None})
            episode = {'cell': method, 'method': method, 'seed': seed, 'steps': summary['steps_executed'],
                       'success': summary['success'], 'initial_success': summary['initial_success'],
                       'initial_coverage': summary['initial_coverage'], 'final_coverage': summary['final_coverage'],
                       'max_coverage': summary['max_coverage'], 'coverage_gain': summary['coverage_gain'],
                       'label': case['label'], 'mean_requested_offset': case['evidence']['requested_offset']['mean_distance'],
                       'mean_realized_step': case['evidence']['realized_step']['mean_distance'],
                       'pusher_path_length': case['evidence']['pusher_path_length'],
                       'action_clipped_steps': summary['action_clipped_steps'], 'policy_calls': summary['policy_calls'],
                       'episode_summary': str(path.relative_to(run)), 'failure_case': case}
            episodes.append(episode); checks.append(verification)
            report['episodes'] = episodes; write_json(record, report)
            print(f"  success={summary['success']} | final={summary['final_coverage']:.4f}", flush=True)
    report['aggregate'] = {method: aggregate_scale([row for row in episodes if row['method'] == method])
                           for method in ('replan1_z0', 'temporal_z0')}
    write_csv(run / 'evaluation_episodes.csv', [{key: value for key, value in row.items() if key != 'failure_case'} for row in episodes])
    write_json(run / 'failure_cases.json', {'failures': [row['failure_case'] for row in episodes if not row['success']]})
    old = read_json(LOCAL_TEMPORAL / 'experiment.json')['aggregate']
    old_replan = next(row for row in old if row['cell'] == 'replan1')
    old_temporal = next(row for row in old if row['cell'] == 'temporal')
    diffusion = read_json(DIFFUSION_BATCH / 'batch_summary.json')['aggregate']['model']
    temporal_episodes = [row for row in episodes if row['method'] == 'temporal_z0']
    selected = [max(temporal_episodes, key=lambda row: row['final_coverage']), min(temporal_episodes, key=lambda row: row['final_coverage'])]
    replays = []
    for row in selected:
        if row['seed'] in [r['seed'] for r in replays]:
            continue
        directory = run / 'replays' / f"seed_{row['seed']}"
        summary = read_json(directory / 'summary.json') if (directory / 'summary.json').is_file() else run_episode(
            checkpoint_path=checkpoint, seed=row['seed'], max_steps=300, temporal_ensemble=True, ensemble_window=8,
            ensemble_decay=.01, save_video=True, save_gif=True, verbose=False, output_dir=directory)
        difference = compare_replay(read_csv(run / Path(row['episode_summary']).parent / 'trajectory.csv'), read_csv(directory / 'trajectory.csv'))
        replays.append({'seed': row['seed'], 'final_coverage': summary['final_coverage'], 'directory': str(directory), 'max_replay_difference': difference})
    if sha(checkpoint) != checkpoint_hash or any(sha(path) != digest for path, digest in preserved.items()):
        raise ValueError('A preserved checkpoint or default policy configuration changed.')
    report.update(status='complete', replays=replays, preserved_default_and_legacy=True)
    write_json(record, report)
    plot_results(run, report, old_replan, old_temporal, diffusion)
    make_report(run, report, old_replan, old_temporal, diffusion, replays)
    write_json(run / 'verification.json', {'passed': True, 'episodes': len(episodes), 'steps_checked': sum(r['steps_checked'] for r in checks),
               'same_initial_states_as_legacy': True, 'observation_and_action_time_alignment_verified': True,
               'same_execution_time_ensemble_verified': True, 'checkpoint_unchanged': True,
               'preserved_default_and_legacy_sha256': preserved, 'replay_checks': replays,
               'test_evaluated': False, 'downloads_performed': False})
    print(json.dumps(report['aggregate']), flush=True); print('Report:', run / 'analysis_zh.md', flush=True)
    return run


if __name__ == '__main__':
    main()
