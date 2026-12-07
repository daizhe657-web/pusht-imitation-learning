"""Execute the real local comparison tools without an LLM and save a reviewable evidence bundle."""

import json
import os


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def prepare_comparison(data, destination):
    # A local tool invocation must not enable LangSmith/LangChain network tracing.
    os.environ['LANGSMITH_TRACING'] = 'false'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    from .comparison_agent import make_comparison_tools

    identifier = data['comparison_id']
    summary_tool, cases_tool = make_comparison_tools(data)
    requests = [('compare_policy_runs', summary_tool, {'comparison_id': identifier}),
                ('get_paired_cases', cases_tool, {'comparison_id': identifier, 'seeds': [c['seed'] for c in data['recommended_cases']]})]
    events, results = [], []
    for name, selected_tool, arguments in requests:
        events.append({'event': 'tool_request', 'name': name, 'args': arguments})
        result = selected_tool.invoke(arguments)
        if result.get('comparison_id') != identifier:
            raise ValueError('Prepared tool result belongs to a different comparison.')
        results.append(result)
        events.append({'event': 'tool_result', 'name': name, 'result': result})
    actual_ids = {p['case_id'] for p in results[1]['cases']}
    expected_ids = {p['case_id'] for p in data['recommended_cases']}
    if actual_ids != expected_ids:
        raise ValueError('Prepared cases do not cover the complete recommendation set.')
    tasks = _build_tasks(data)
    saved_review = results[0].get('trajectory_review')
    if saved_review is not None:
        for task in tasks:
            task.update(status='numerical_review_complete', source_review=saved_review['source_review'])
    bundle = {'schema_version': 1, 'comparison_id': identifier, 'mode': 'local_tool_preparation',
              'planner': 'deterministic Python workflow; no model selected these tool calls',
              'summary': results[0], 'paired_cases': results[1], 'review_tasks': tasks,
              'llm_request_attempted': False, 'downloads_performed': False,
              'training_performed': False, 'new_rollouts_performed': False}
    _write_json(destination / 'prepared_context.json', bundle)
    _write_json(destination / 'preparation_trace.json', {'execution_mode': 'local_tools_no_llm', 'events': events})
    _write_json(destination / 'review_tasks.json', {'comparison_id': identifier, 'tasks': tasks})
    (destination / 'prepared_report.md').write_text(_render_report(data, tasks), encoding='utf-8')
    validation = {'passed': True, 'local_tools_executed': [r[0] for r in requests],
                  'tool_results_match_selected_comparison': True, 'all_recommended_cases_included': True,
                  'task_ids': [task['task_id'] for task in tasks], 'llm_request_attempted': False,
                  'interpretation_status': 'local_statistics_and_pending_review_tasks_only'}
    _write_json(destination / 'preparation_checks.json', validation)
    return validation


def _build_tasks(data):
    breakdown = data['remaining_failure_breakdown']
    near = next(b for b in breakdown['final_coverage_bands'] if b['id'] == 'from_90_to_success')['seeds']
    definitions = [
        ('near_success', '核对接近成功场景的最后阶段', near,
         '核对最后阶段的目标坐标、实际位移及覆盖率变化，记录是否继续推进、停滞或丢失进展；先描述现象再提出原因假设。'),
        ('lost_progress', '核对达到较高覆盖率后丢失进展的场景', [r['seed'] for r in breakdown['peak_to_final_drop_at_least_5pp']],
         '定位覆盖率最高的控制步，检查其后动作和物体轨迹，记录回落发生的时间及幅度。'),
        ('relative_regression', '比较新策略反而更差的场景', [r['seed'] for r in breakdown['regressions_against_local']],
         '在相同初态下并列查看两种策略的目标与实际轨迹，标出结果分化的位置；训练来源和执行节奏均不同，不能直接确定架构贡献。'),
    ]
    tasks = []
    for task_id, title, seeds, operation in definitions:
        if not seeds:
            continue
        evidence = []
        for seed in seeds:
            pair = next(p for p in data['pairs'] if p['seed'] == seed)
            evidence.append({'case_id': pair['case_id'], 'seed': seed,
                             'local_summary': pair['local']['source_summary'], 'local_trajectory': pair['local']['trajectory'],
                             'diffusion_summary': pair['diffusion']['source_summary'], 'diffusion_trajectory': pair['diffusion']['trajectory']})
        tasks.append({'task_id': task_id, 'status': 'pending_review', 'title': title, 'seeds': seeds,
                      'suggested_operation': operation, 'evidence': evidence,
                      'requires_download': False, 'requires_training': False, 'requires_new_rollouts': False})
    return tasks


def _render_report(data, tasks):
    local, diffusion = (data['runs'][name]['metrics'] for name in ('local', 'diffusion'))
    breakdown = data['remaining_failure_breakdown']
    lines = ['# Agent 本地比较准备结果', '',
             '**本报告由真实本地工具和 Python 规则生成，未调用 GLM，也不是大模型回答。**', '',
             '已实际执行：`compare_policy_runs` → `get_paired_cases`。工具顺序由 Python 固定，模型尚未参与选择。', '',
             '## 已确认的比较事实', '',
             '| 指标 | 本地 CNN＋MLP 八步候选（执行两步） | 官方 Diffusion Policy |', '|---|---:|---:|',
             f"| 成功数 | {local['successes']}/{local['episodes']} | {diffusion['successes']}/{diffusion['episodes']} |",
             f"| 平均最终覆盖率 | {local['mean_final_coverage']:.2%} | {diffusion['mean_final_coverage']:.2%} |", '',
             f"相同场景配对中，Diffusion 最终覆盖率 {data['paired_summary']['better']} 场提高、{data['paired_summary']['worse']} 场降低。", '',
             '## 剩余失败需要分开查看', '',
             '| 最终覆盖率区间 | 失败场数 | seed |', '|---|---:|---|']
    for band in breakdown['final_coverage_bands']:
        lines.append(f"| {band['label']} | {band['count']} | {', '.join(map(str, band['seeds'])) or '无'} |")
    losses = breakdown['peak_to_final_drop_at_least_5pp']
    lines.extend(['', f"另有 {len(losses)} 场失败从最高覆盖率回落至少 5 个百分点。它们可能与上表分组重叠，不能直接累加。", '',
                  '| seed | 最高到最终的回落 |', '|---:|---:|'])
    for case in losses:
        lines.append(f"| {case['seed']} | {case['peak_to_final_drop'] * 100:.2f} 个百分点 |")
    lines.extend(['', '这些数值只描述结果，不证明接触、视觉或网络结构方面的原因。', '', '## 已整理的后续检查清单', ''])
    for task in tasks:
        state = '**状态：数值复盘已完成；详细视觉复盘与因果验证尚未完成。**' if task['status'] == 'numerical_review_complete' else '**状态：待复盘，尚未完成。**'
        lines.extend([f"### {task['title']}", '', state, '', task['suggested_operation'], ''])
        if task.get('source_review'):
            lines.extend([f"[已完成的数值复盘](<{task['source_review']}>)。", ''])
        for evidence in task['evidence']:
            lines.append(f"- seed {evidence['seed']}：[旧策略记录](<{evidence['local_summary']}>)、[旧轨迹](<{evidence['local_trajectory']}>)；[新策略记录](<{evidence['diffusion_summary']}>)、[新轨迹](<{evidence['diffusion_trajectory']}>)。")
        lines.append('')
    lines.extend(['## 本轮完成范围', '',
                  '- 两个真实 LangChain 本地工具调用、完整指标和配对案例查询已完成。',
                  '- 失败分组与检查清单已整理；已有数值复盘见任务状态，完整视频逐帧审阅与因果验证未开展。',
                  '- 大模型联网解读未运行；没有下载、训练、重跑仿真或观看视频。', '',
                  '后续运行 `python -m scripts.compare_models --llm --direct`，可让 GLM 查询这些新增统计并解释；Key 仅在本机输入。', ''])
    return '\n'.join(lines)
