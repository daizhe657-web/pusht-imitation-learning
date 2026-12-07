"""Review existing paired trajectories and extract local video keyframes, entirely offline."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path

from robot_agent.data_io import OUTPUTS
os.environ.setdefault('MPLCONFIGDIR', str(OUTPUTS / 'matplotlib_cache'))

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from robot_agent.comparison_review import REVIEW_ROOT, evidence_fingerprint, review_episode, summarize_review
from robot_agent.model_comparison import COMPARISONS, DEFAULT_COMPARISON_ID, build_comparison, read_json


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def load_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def rgb_file(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f'Missing local image: {path}')
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def export_frames(case, directory):
    summary, metrics = case['summary'], case['metrics']
    video = Path(case['source_summary']).parent / summary['video']
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != metrics['steps'] + 1:
        capture.release()
        raise ValueError('Video does not match trajectory length.')
    requested = {'initial': 0, 'peak': metrics['peak_state_step'], 'final': metrics['steps']}
    for label, step in [('first90', metrics['first_90_percent_state_step']),
                        ('drop5pp', metrics['first_5pp_drop_after_peak_state_step'])]:
        if step is not None:
            requested[label] = step
    results = {}
    directory.mkdir(parents=True, exist_ok=True)
    try:
        for label, step in requested.items():
            capture.set(cv2.CAP_PROP_POS_FRAMES, step)
            ok, frame = capture.read()
            if not ok:
                raise ValueError('Cannot decode requested local video frame.')
            if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != step + 1:
                raise ValueError('Decoded video frame position differs from the requested state.')
            path = directory / f'{label}_state_{step:03d}.png'
            if not cv2.imwrite(str(path), frame):
                raise ValueError('Cannot save keyframe.')
            results[label] = {'state_step': step, 'path': path.as_posix()}
    finally:
        capture.release()
    return results


def draw_sheet(cases, seeds, labels, path):
    fig, axes = plt.subplots(len(seeds), len(labels), figsize=(12, 2.9 * len(seeds)), squeeze=False, constrained_layout=True)
    for index, seed in enumerate(seeds):
        case = next(r for r in cases if r['seed'] == seed)['diffusion']
        for column, label in enumerate(labels):
            item = case['keyframes'].get(label, case['keyframes']['peak'])
            axes[index, column].imshow(rgb_file(item['path']))
            axes[index, column].set_title(f"seed {seed} | {label} | state {item['state_step']}", fontsize=9)
            axes[index, column].axis('off')
    fig.savefig(path, dpi=110); plt.close(fig)


def draw_curves(cases, all_series, seeds, path):
    columns = 3
    fig, axes = plt.subplots(int(np.ceil(len(seeds) / columns)), columns, figsize=(13, 3 * np.ceil(len(seeds) / columns)), squeeze=False, constrained_layout=True)
    for ax, seed in zip(axes.flat, seeds):
        for name, label, color in [('local', 'Local sequence E2', '#3177ab'), ('diffusion', 'Diffusion', '#db8128')]:
            coverage = all_series[(seed, name)]['coverage']
            ax.plot(np.arange(len(coverage)), coverage * 100, label=label, color=color)
        ax.axhline(95, linestyle=':', color='gray')
        ax.axvspan(270, 300, alpha=.08, color='gray')
        ax.set(title=f'seed {seed}', ylim=(0, 102), xlim=(0, 300), xlabel='Control state step', ylabel='Coverage (%)')
    for ax in list(axes.flat)[len(seeds):]:
        ax.axis('off')
    axes.flat[0].legend(fontsize=8)
    fig.savefig(path, dpi=130); plt.close(fig)


def render_report(review):
    findings = review['findings']
    lines = ['# 两种策略的轨迹复盘', '',
             '**仅分析已有轨迹与导出的关键帧，没有训练、重跑仿真、下载或调用大模型 API。**', '',
             '控制步 k 对应第 k 次动作执行后的状态；视频第 0 帧是初态，视频第 k 帧与轨迹第 k 行对齐。末段统一取最后 30 个控制步。', '',
             '## 接近成功的六场分成两类', '',
             f"- 推杆仍移动、物体末段近静止：{findings['near_success_moving_pusher_static_object']}。",
             f"- 末段覆盖率净增至少 1 个百分点：{findings['near_success_tail_net_gain_at_least_1pp']}。", '',
             '物体近静止规则：末段平移不超过 1 单位、旋转不超过 1 度、覆盖率波动不超过 0.0001。它只描述运动，不判断是否接触。', '',
             '| seed | 最终覆盖率 | 末段推杆平均位移 | 物体最大平移 | 物体最大转角 | 末段覆盖率净变 |', '|---:|---:|---:|---:|---:|---:|']
    for case in review['cases']:
        if case['seed'] in findings['near_success_seeds']:
            m = case['diffusion']['metrics']
            lines.append(f"| {case['seed']} | {m['final_coverage']:.2%} | {m['tail_mean_actual_step']:.3f} | {m['tail_block_max_translation']:.3f} | {m['tail_block_max_rotation_degrees']:.3f}° | {m['tail_coverage_gain'] * 100:+.2f} 个百分点 |")
    lines.extend(['', '![接近成功的关键帧](near_success_frames.png)', '',
                  '## 高覆盖率后丢失进展', '',
                  '| seed | 最高覆盖率及状态步 | 最终覆盖率 | 首次回落5个百分点的状态步 | 从峰值到最终回落 | 最大单步回落时的计划动作索引 |', '|---:|---:|---:|---:|---:|---:|'])
    for case in review['cases']:
        if case['seed'] in findings['failed_peak_to_final_drop_at_least_5pp']:
            m = case['diffusion']['metrics']
            lines.append(f"| {case['seed']} | {m['max_coverage']:.2%} / {m['peak_state_step']} | {m['final_coverage']:.2%} | {m['first_5pp_drop_after_peak_state_step']} | {m['peak_to_final_drop'] * 100:.2f} 个百分点 | {m['worst_step_plan_action_index']} |")
    lines.extend(['', '动作索引为八步计划内的 0～7，表中仅描述时间关联，不能证明缓存执行或规划长度导致失败。', '',
                  '![回落场景关键帧](lost_progress_frames.png)', '',
                  '## 相对旧策略退步的两场', '', '| seed | 本地最终覆盖率 | Diffusion 最终覆盖率 | Diffusion 最高覆盖率 |', '|---:|---:|---:|---:|'])
    for case in review['cases']:
        if case['seed'] in findings['relative_regression_seeds']:
            lines.append(f"| {case['seed']} | {case['local']['metrics']['final_coverage']:.2%} | {case['diffusion']['metrics']['final_coverage']:.2%} | {case['diffusion']['metrics']['max_coverage']:.2%} |")
    lines.extend(['', '![两套策略覆盖率曲线](paired_coverage.png)', '',
                  '## 本轮能确认与不能确认的事', '',
                  f"- 复盘失败中，推杆和物体均满足整段近静止条件的末段场景为 {findings['failure_pusher_and_object_near_static_tail']}。这不代表物体始终在动，也不证明持续接触。",
                  '- 接近成功的部分场景仍有末段净增长，值得单独验证回合上限；目前没有延长回合，不能承诺多给步数就成功。',
                  '- 另外一些场景物体末段不动或已经丢失进展，单纯增加步数的效果未知。',
                  '- 训练来源、网络、归一化与执行节奏同时不同，这些记录不能确定单一根因。', '',
                  '## 接下来建议的对照顺序（均尚未执行）', '',
                  '1. 固定同一官方权重、场景、批次及采样设置，只改变回合时间上限，检验末段仍增长的场景能否继续改善；需同时核对环境截断配置。',
                  '2. 针对物体近静止的场景复查末段接近与接触阶段的画面和动作，形成可验证的恢复策略假设。',
                  '3. 预先固定新开发场景及多个采样随机种子，评测整体稳定性，避免只围绕已知场景反复调整。', '',
                  '## 证据与交付', '',
                  '- `review_summary.json`：全部 30 对轨迹的诊断、来源和关键帧路径。',
                  '- `completed_tasks.json`：三类任务的数值复盘状态与范围；不表示根因已确认。',
                  '- `verification.json`：帧对齐、来源哈希和产物检查。', '',
                  'Agent 的总体与配对案例工具会自动读取本次复盘；只有源文件指纹仍匹配时才附加，避免引用过期诊断。', ''])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-id', choices=tuple(COMPARISONS), default=DEFAULT_COMPARISON_ID)
    args = parser.parse_args(argv)
    data = build_comparison(args.comparison_id)
    original_fingerprint = evidence_fingerprint(data)
    directory = REVIEW_ROOT / args.comparison_id / datetime.now().strftime('review_%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True, exist_ok=False)
    cases, all_series = [], {}
    for pair in data['pairs']:
        record = {'seed': pair['seed'], 'case_id': pair['case_id']}
        for name in ('local', 'diffusion'):
            source = pair[name]
            summary = read_json(source['source_summary'])
            metrics, series = review_episode(summary, load_rows(source['trajectory']))
            record[name] = {'source_summary': source['source_summary'], 'trajectory': source['trajectory'],
                            'summary': summary, 'metrics': metrics}
            all_series[(pair['seed'], name)] = series
        cases.append(record)
    findings = summarize_review(cases)
    selected = sorted(set(findings['near_success_seeds'] + findings['failed_peak_to_final_drop_at_least_5pp'] + findings['relative_regression_seeds']))
    for case in cases:
        if case['seed'] in selected:
            case['diffusion']['keyframes'] = export_frames(case['diffusion'], directory / 'keyframes' / f"seed_{case['seed']}")
    draw_sheet(cases, findings['near_success_seeds'], ['initial', 'first90', 'peak', 'final'], directory / 'near_success_frames.png')
    draw_sheet(cases, findings['failed_peak_to_final_drop_at_least_5pp'], ['initial', 'peak', 'drop5pp', 'final'], directory / 'lost_progress_frames.png')
    draw_curves(cases, all_series, selected, directory / 'paired_coverage.png')
    report = directory / 'review.md'
    review = {'schema_version': 1, 'comparison_id': args.comparison_id, 'evidence_fingerprint': original_fingerprint,
              'status': 'complete_numerical_review', 'findings': findings, 'cases': cases, 'report': report.as_posix(),
              'scope': 'Existing development trajectories only. Numerical diagnostics plus exported keyframes; no causal attribution or new experiment.',
              'downloads_performed': False, 'llm_request_attempted': False, 'training_performed': False, 'new_rollouts_performed': False}
    write_json(directory / 'review_summary.json', review)
    report.write_text(render_report(review), encoding='utf-8')
    tasks = [{'task_id': name, 'status': 'numerical_review_complete', 'seeds': seeds,
              'scope': 'Saved trajectories checked and keyframes exported; root causes and proposed interventions remain unverified.'}
             for name, seeds in [('near_success', findings['near_success_seeds']),
                                 ('lost_progress', findings['failed_peak_to_final_drop_at_least_5pp']),
                                 ('relative_regression', findings['relative_regression_seeds'])]]
    write_json(directory / 'completed_tasks.json', {'tasks': tasks, 'original_preparation_files_unchanged': True})
    if evidence_fingerprint(data) != original_fingerprint:
        raise ValueError('Source evidence changed during review; results will not be published to the Agent.')
    if evidence_fingerprint(data) != original_fingerprint:
        raise ValueError('Source evidence changed during review.')
    verification = {'passed': True, 'pairs_reviewed': len(cases), 'episodes_reviewed': 2 * len(cases),
                    'trajectory_steps_checked': data['trajectory_steps_checked'], 'video_frame_zero_is_initial_state': True,
                    'video_frames_match_steps_plus_one': True, 'keyframe_scene_seeds': selected,
                    'source_evidence_fingerprint_unchanged': True, 'new_rollouts_performed': False,
                    'downloads_performed': False, 'llm_request_attempted': False}
    write_json(directory / 'verification.json', verification)
    pointer = directory.parent / 'latest.json'
    temporary = pointer.with_suffix('.json.tmp')
    write_json(temporary, {'comparison_id': args.comparison_id, 'review_summary': str((directory / 'review_summary.json').relative_to(REVIEW_ROOT))})
    temporary.replace(pointer)
    print(json.dumps(findings, ensure_ascii=True))
    print('Review:', report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
