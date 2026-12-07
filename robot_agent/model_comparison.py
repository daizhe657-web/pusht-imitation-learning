"""Read-only comparison of registered, completed policy runs; never loads model weights."""

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .data_io import OUTPUTS
from .failure_analysis import analyze_episode, contained_path


DEFAULT_COMPARISON_ID = 'local_sequence2_vs_pretrained_diffusion'
COMPARISONS = {
    DEFAULT_COMPARISON_ID: {
        'local_root': OUTPUTS / 'action_sequence_experiments/sequence_20261117_130830_664464',
        'diffusion_root': OUTPUTS / 'batch_evaluations/batch_20261117_185004_515063',
    }
}
LABELS = {'local': '本地 CNN＋MLP 八步候选（执行两步）', 'diffusion': '官方预训练 Diffusion Policy'}
LIMITATIONS = [
    '这是已使用过的开发场景比较；不是新场景或独立测试成绩。',
    '训练数据、训练预算、网络规模、归一化和执行节奏同时不同，不能据此确定单一提升原因。',
    '官方训练不遵循本地预留测试划分；本轮没有读取预留测试轨迹。',
    '扩散结果只有一个固定批次及采样随机种子；改变批量大小或种子可能改变轨迹。',
    '失败类别描述可观察现象，不证明失败根因；文件路径不表示 Agent 已观看视频。',
    '现有两组没有相同条件下的完整计时，不能据此比较实时控制速度。',
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _load_case(root, relative_summary, seed, policy_id, comparison_id, max_steps):
    path = contained_path(root, relative_summary)
    summary = read_json(path)
    steps = summary['steps_executed']
    _require(summary['seed'] == seed and summary['policy'] == 'model', 'Scene seed/policy mismatch.')
    _require(isinstance(steps, int) and 1 <= steps <= max_steps, 'Invalid episode length.')
    _require(summary['requested_steps'] == summary['environment_max_steps'] == max_steps, 'Step limits differ.')
    for key in ('initial_coverage', 'final_coverage', 'max_coverage'):
        _require(math.isfinite(summary[key]) and 0 <= summary[key] <= 1, 'Invalid coverage.')
    _require(type(summary['success']) is bool and summary['success'] == (summary['final_coverage'] > .95), 'Success threshold differs.')
    _require(summary['success'] or steps == max_steps, 'Failed scene ended before the complete evaluation limit.')
    _require(not summary['initial_success'] and summary['initial_coverage'] <= .95, 'Initially successful scene cannot enter this comparison.')
    _require(math.isclose(summary['coverage_gain'], summary['final_coverage'] - summary['initial_coverage'], abs_tol=1e-12), 'Coverage gain differs.')
    row = {'policy': 'model', 'seed': seed, 'episode_summary': str(path.relative_to(root)),
           'video': str((path.parent / summary['video']).relative_to(root)) if summary.get('video') else None,
           'gif_preview': str((path.parent / summary['gif_preview']).relative_to(root)) if summary.get('gif_preview') else None}
    case, _, _ = analyze_episode(root, row)
    trajectory = contained_path(root, str((path.parent / 'trajectory.csv').relative_to(root)))
    with trajectory.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    previous = np.asarray(summary['initial_position'])
    for index, step in enumerate(rows):
        _require(int(step['step']) == index + 1, 'Nonconsecutive trajectory.')
        coverage = float(step['coverage'])
        _require(math.isfinite(coverage) and 0 <= coverage <= 1, 'Nonfinite or invalid trajectory coverage.')
        np.testing.assert_allclose([float(step['before_x']), float(step['before_y'])], previous, rtol=0, atol=1e-10)
        previous = np.array([float(step['after_x']), float(step['after_y'])])
        _require((step['success'] == 'True') == (coverage > .95), 'Trajectory success mismatch.')
        if index < len(rows) - 1:
            _require(step['success'] == step['terminated'] == step['truncated'] == 'False', 'Trajectory continues after termination.')
    _require(float(rows[-1]['coverage']) == summary['final_coverage'], 'Final coverage differs from trajectory.')
    _require((rows[-1]['success'] == 'True') == summary['success'], 'Final success flag differs.')
    _require(rows[-1]['terminated'] == 'True' if summary['success'] else rows[-1]['truncated'] == 'True', 'Final termination flag differs.')
    _require(math.isclose(max(summary['initial_coverage'], *(float(r['coverage']) for r in rows)), summary['max_coverage'], abs_tol=1e-12), 'Peak coverage differs.')
    np.testing.assert_allclose(previous, summary['final_position'], rtol=0, atol=1e-10)
    for key in ('source_summary', 'trajectory', 'video', 'gif_preview'):
        if case.get(key):
            _require(Path(case[key]).is_file(), 'Evidence file is missing.')
            case[key] = Path(case[key]).as_posix()
    case.update(case_id=f'{comparison_id}/{policy_id}/seed_{seed}', policy=policy_id,
                label_description=case['label_description'], steps=steps, checkpoint=summary['checkpoint'])
    return summary, case


def _aggregate(cases):
    return {'episodes': len(cases), 'successes': sum(c['success'] for c in cases),
            'success_rate': sum(c['success'] for c in cases) / len(cases),
            'mean_final_coverage': float(np.mean([c['evidence']['final_coverage'] for c in cases])),
            'mean_max_coverage': float(np.mean([c['evidence']['initial_coverage'] + c['evidence']['max_coverage_gain'] for c in cases])),
            'mean_coverage_gain': float(np.mean([c['evidence']['coverage_gain'] for c in cases])),
            'mean_steps': float(np.mean([c['steps'] for c in cases])),
            'failure_labels': dict(Counter(c['label_description'] for c in cases if not c['success']))}


def build_failure_breakdown(pairs):
    """Descriptive thresholds, not a causal diagnosis or a checkpoint selection rule."""
    failed = [pair for pair in pairs if not pair['diffusion']['success']]
    bands = []
    for name, label, low, high in (
        ('below_50', '最终覆盖率不足 50%', 0., .5),
        ('from_50_to_90', '最终覆盖率 50%～不足 90%', .5, .9),
        ('from_90_to_success', '最终覆盖率至少 90%，仍未成功', .9, 1.),
    ):
        members = [p for p in failed if low <= p['diffusion']['evidence']['final_coverage'] < high]
        bands.append({'id': name, 'label': label, 'count': len(members), 'seeds': [p['seed'] for p in members]})
    losses = []
    for pair in failed:
        evidence = pair['diffusion']['evidence']
        drop = evidence['max_coverage_gain'] + evidence['initial_coverage'] - evidence['final_coverage']
        if drop >= .05:
            losses.append({'seed': pair['seed'], 'case_id': pair['case_id'], 'peak_to_final_drop': drop})
    return {'failed_episodes': len(failed), 'final_coverage_bands': bands,
            'peak_to_final_drop_at_least_5pp': losses,
            'regressions_against_local': [{'seed': p['seed'], 'case_id': p['case_id'], 'delta_final_coverage': p['delta_final_coverage']}
                                          for p in pairs if p['delta_final_coverage'] < -1e-12],
            'note': 'Final-coverage bands are disjoint. Progress-loss and regression groups may overlap with those bands. No cause is established.'}


def build_comparison(comparison_id=DEFAULT_COMPARISON_ID):
    if comparison_id not in COMPARISONS:
        raise ValueError('Only a registered comparison can be queried.')
    spec = COMPARISONS[comparison_id]
    local_root, diffusion_root = Path(spec['local_root']).resolve(), Path(spec['diffusion_root']).resolve()
    protocol_path, experiment_path = local_root / 'protocol.json', local_root / 'experiment.json'
    batch_path = diffusion_root / 'batch_summary.json'
    protocol, experiment, batch = map(read_json, (protocol_path, experiment_path, batch_path))
    _require(experiment['status'] == batch['status'] == 'complete', 'Both evaluations must be complete.')
    _require(batch['policy_backend'] == 'pretrained_diffusion', 'Unexpected diffusion backend.')
    seeds = protocol['evaluation_seeds']
    _require(bool(seeds) and len(set(seeds)) == len(seeds) and seeds == batch['seeds'], 'Scene lists or order differ.')
    _require(protocol['max_steps'] == batch['max_steps'] == 300, 'Maximum steps differ from the registered protocol.')
    entries = [row for row in batch['episodes'] if row['policy'] == 'model']
    _require(len(entries) == len(seeds) and {r['seed'] for r in entries} == set(seeds), 'Duplicate, missing or extra model scenes.')
    pairs, all_cases = [], {'local': [], 'diffusion': []}
    digests = []
    for source in (protocol_path, experiment_path, batch_path):
        digests.append({'path': source.as_posix(), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    for seed in seeds:
        entry = next(row for row in entries if row['seed'] == seed)
        local, local_case = _load_case(local_root, f'evaluation/sequence_execute2/seed_{seed}/summary.json', seed, 'local', comparison_id, 300)
        diffusion, diffusion_case = _load_case(diffusion_root, entry['episode_summary'], seed, 'diffusion', comparison_id, 300)
        for key in ('initial_state', 'initial_image_sha256', 'environment_max_steps'):
            _require(local[key] == diffusion[key], f'Scene pairing failed: {key}.')
        _require(math.isclose(local['initial_coverage'], diffusion['initial_coverage'], abs_tol=1e-12), 'Initial coverage differs.')
        _require(local['history_steps'] == diffusion['history_steps'] == 2, 'Observation history differs.')
        _require(local['execution_steps'] == 2 and local['action_horizon'] == 8, 'Unexpected local execution protocol.')
        _require(diffusion['execution_steps'] == 8 and diffusion['action_horizon'] == 16, 'Unexpected diffusion execution protocol.')
        _require(local['action_delta_scale'] == diffusion['action_delta_scale'] == 1., 'Action scaling differs.')
        _require(local['checkpoint'] == experiment['groups']['sequence8']['checkpoint'], 'Local checkpoint differs.')
        _require(diffusion['checkpoint'] == batch['checkpoint'], 'Diffusion checkpoint differs.')
        _require(entry['success'] == diffusion['success'] and entry['steps'] == diffusion['steps_executed'] and entry['final_coverage'] == diffusion['final_coverage'], 'Batch entry disagrees with episode.')
        pairs.append({'case_id': f'{comparison_id}/seed_{seed}', 'seed': seed, 'local': local_case, 'diffusion': diffusion_case,
                      'delta_final_coverage': diffusion['final_coverage'] - local['final_coverage']})
        all_cases['local'].append(local_case); all_cases['diffusion'].append(diffusion_case)
    aggregates = {name: _aggregate(cases) for name, cases in all_cases.items()}
    local_saved = next(row for row in experiment['aggregate'] if row['cell'] == 'sequence_execute2')
    for name, saved in (('local', local_saved), ('diffusion', batch['aggregate']['model'])):
        for key in ('episodes', 'successes', 'success_rate', 'mean_final_coverage', 'mean_coverage_gain', 'mean_steps'):
            _require(math.isclose(saved[key], aggregates[name][key], rel_tol=0, abs_tol=1e-12), 'Saved aggregate disagrees with complete episodes.')
    paired = {'better': sum(p['delta_final_coverage'] > 1e-12 for p in pairs),
              'worse': sum(p['delta_final_coverage'] < -1e-12 for p in pairs),
              'tied': sum(abs(p['delta_final_coverage']) <= 1e-12 for p in pairs),
              'diffusion_only_success': sum(p['diffusion']['success'] and not p['local']['success'] for p in pairs),
              'local_only_success': sum(p['local']['success'] and not p['diffusion']['success'] for p in pairs),
              'both_success': sum(p['local']['success'] and p['diffusion']['success'] for p in pairs),
              'both_failed': sum(not p['local']['success'] and not p['diffusion']['success'] for p in pairs)}
    # Fixed descriptive selection, not a tuning rule: include success, regression and remaining failure.
    selections = []
    successful = [p for p in pairs if p['diffusion']['success']]
    for reason, pool, key in (
        ('新策略成功且最终覆盖率增量最大的场景', successful, lambda p: -p['delta_final_coverage']),
        ('新策略相对旧策略最终覆盖率下降最多的场景', pairs, lambda p: p['delta_final_coverage']),
        ('新策略失败中最终覆盖率最低的场景', [p for p in pairs if not p['diffusion']['success']], lambda p: p['diffusion']['evidence']['final_coverage']),
    ):
        if pool:
            chosen = min(pool, key=key)
            if chosen['seed'] not in [r['seed'] for r in selections]:
                selections.append({'case_id': chosen['case_id'], 'seed': chosen['seed'], 'reason': reason})
    return {'schema_version': 1, 'comparison_id': comparison_id, 'seeds': seeds, 'scene_count': len(seeds),
            'matched_conditions': {'same_initial_states_and_images': True, 'max_steps': 300, 'success_threshold': 'coverage > 0.95',
                                   'history_steps': 2, 'raw_rgb_shape': [96, 96, 3], 'action_delta_scale': 1.},
            'runs': {
                'local': {'label': LABELS['local'], 'metrics': aggregates['local'], 'checkpoint': experiment['groups']['sequence8']['checkpoint'],
                          'recorded_checkpoint_sha256': experiment['groups']['sequence8']['sha256'],
                          'network': 'CNN + MLP', 'training_origin': 'local: 100 train / 20 validation episodes; 16200 updates',
                          'observation_normalization': 'image /255; position and action /512', 'execution_steps': 2, 'action_horizon': 8},
                'diffusion': {'label': LABELS['diffusion'], 'metrics': aggregates['diffusion'], 'checkpoint': batch['checkpoint'],
                              'recorded_checkpoint_sha256': batch['checkpoint_sha256'], 'network': 'ResNet18 + conditional 1D U-Net',
                              'training_origin': 'external pretrained; data and budget not matched to local training',
                              'observation_normalization': 'official checkpoint statistics; raw position input',
                              'execution_steps': 8, 'action_horizon': 16, 'denoising_steps': batch['denoising_steps'],
                              'batch_size': batch['batch_size'], 'sampler_seed': batch['sampler_seed'], 'sampling_protocol': batch['sampling_protocol']},
            }, 'paired_summary': paired, 'recommended_cases': selections, 'pairs': pairs, 'limitations': LIMITATIONS,
            'remaining_failure_breakdown': build_failure_breakdown(pairs),
            'sources': digests, 'trajectory_steps_checked': sum(c['steps'] for cases in all_cases.values() for c in cases),
            'training_performed': False, 'new_rollouts_performed': False, 'downloads_performed': False}


def comparison_summary(data):
    result = {key: value for key, value in data.items() if key != 'pairs'}
    from .comparison_review import load_saved_review
    review = load_saved_review(data)
    if review is not None:
        result['trajectory_review'] = {'findings': review['findings'], 'source_review': review['source_review'],
                                       'report': review['report'], 'scope': review['scope']}
    return result


def paired_cases(data, seeds):
    if not seeds or len(seeds) > 3 or len(seeds) != len(set(seeds)) or any(type(seed) is not int or seed not in data['seeds'] for seed in seeds):
        raise ValueError('Query 1 to 3 unique scene seeds from this comparison.')
    from copy import deepcopy
    from .comparison_review import load_saved_review
    review = load_saved_review(data)
    cases = [deepcopy(next(p for p in data['pairs'] if p['seed'] == seed)) for seed in seeds]
    if review is not None:
        for pair in cases:
            reviewed = next(r for r in review['cases'] if r['seed'] == pair['seed'])
            pair['trajectory_review'] = {'local': reviewed['local']['metrics'], 'diffusion': reviewed['diffusion']['metrics'],
                                         'source_review': review['source_review']}
    return {'comparison_id': data['comparison_id'], 'cases': cases,
            'note': 'Read-only saved numerical evidence. No video was watched and no new experiment was run.'}


def render_comparison(data):
    local, diffusion = (data['runs'][name]['metrics'] for name in ('local', 'diffusion'))
    lines = ['# 两种 PushT 策略的已保存结果比较', '',
             f"比较编号：`{data['comparison_id']}`。以下事实由 Python 读取完整评测记录计算，尚未调用大模型。", '',
             '比较的是本地八步 CNN＋MLP 候选执行两步与官方预训练 Diffusion Policy，原两帧单步模型不在此表中。', '',
             '| 指标 | 本地八步候选：执行两步 | 官方预训练 Diffusion Policy |', '|---|---:|---:|',
             f"| 场景数量 | {local['episodes']} | {diffusion['episodes']} |",
             f"| 成功数 | {local['successes']}/{local['episodes']} | {diffusion['successes']}/{diffusion['episodes']} |",
             f"| 成功率 | {local['success_rate']:.1%} | {diffusion['success_rate']:.1%} |",
             f"| 平均最终覆盖率 | {local['mean_final_coverage']:.2%} | {diffusion['mean_final_coverage']:.2%} |",
             f"| 平均最大覆盖率 | {local['mean_max_coverage']:.2%} | {diffusion['mean_max_coverage']:.2%} |",
             f"| 平均覆盖率增量 | {local['mean_coverage_gain'] * 100:+.2f} 个百分点 | {diffusion['mean_coverage_gain'] * 100:+.2f} 个百分点 |", '',
             '95% 是单场成功阈值，平均覆盖率与成功率是不同指标。', '',
             f"按相同场景配对：新策略最终覆盖率 {data['paired_summary']['better']} 场提高、{data['paired_summary']['worse']} 场下降、{data['paired_summary']['tied']} 场相同。", '',
             '## 相同条件和同时变化的条件', '',
             f"固定场景：{data['seeds']}；初始几何状态及 RGB 图片一致，每场最多 300 步，严格超过 95% 才成功。", '',
             '| 条件 | 本地候选 | 官方预训练策略 |', '|---|---|---|']
    for title, key in [('网络', 'network'), ('训练来源', 'training_origin'), ('归一化', 'observation_normalization'), ('动作预测长度', 'action_horizon'), ('每次执行步数', 'execution_steps')]:
        lines.append(f"| {title} | {data['runs']['local'][key]} | {data['runs']['diffusion'][key]} |")
    lines.extend(['', '## 失败现象', ''])
    for name in ('local', 'diffusion'):
        counts = data['runs'][name]['metrics']['failure_labels']
        lines.append(f"- {LABELS[name]}：" + '；'.join(f'{label} {count} 场' for label, count in counts.items()) + '。')
    lines.extend(['', '## 代表案例', '', '案例由固定规则选取，包含成功、相对退步和剩余失败，不只展示成功案例。', ''])
    for recommended in data['recommended_cases']:
        pair = next(p for p in data['pairs'] if p['seed'] == recommended['seed'])
        lines.extend([f"### seed {pair['seed']}：{recommended['reason']}", '', f"引用编号：`{pair['case_id']}`。", ''])
        for name in ('local', 'diffusion'):
            case = pair[name]
            links = '、'.join(f'[{label}](<{case[key]}>)' for key, label in [('source_summary', '场景记录'), ('trajectory', '轨迹'), ('video', '视频'), ('gif_preview', 'GIF')] if case.get(key))
            lines.append(f"- {LABELS[name]}：最终覆盖率 {case['evidence']['final_coverage']:.2%}，成功={case['success']}，执行 {case['steps']} 步。{links}")
        lines.append('')
    lines.extend(['## 全部场景配对', '', '| seed | 本地最终覆盖率 | Diffusion 最终覆盖率 | 差值（百分点） | Diffusion 成功 |', '|---:|---:|---:|---:|---|'])
    for pair in data['pairs']:
        lines.append(f"| {pair['seed']} | {pair['local']['evidence']['final_coverage']:.2%} | {pair['diffusion']['evidence']['final_coverage']:.2%} | {pair['delta_final_coverage'] * 100:+.2f} | {'是' if pair['diffusion']['success'] else '否'} |")
    lines.extend(['', '## 结果边界', ''] + [f'- {note}' for note in data['limitations']])
    lines.extend(['', f"已检查 {data['trajectory_steps_checked']} 个控制步；本轮没有训练、重跑仿真、下载或上传视频。", '',
                  '联网解读时，Agent 查询这份总体比较与同场景案例，再给出带引用的解释和待验证建议。Python 事实表不由大模型重写。', ''])
    return '\n'.join(lines)
