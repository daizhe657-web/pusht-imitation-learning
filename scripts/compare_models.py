"""生成两种策略的本地事实表；显式加 --llm 才调用现有 GLM 接口解读。"""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path

from robot_agent.data_io import OUTPUTS
from robot_agent.model_comparison import COMPARISONS, DEFAULT_COMPARISON_ID, build_comparison, render_comparison


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def interpretation_status(validation):
    if not validation['passed']:
        return 'invalid_interpretation'
    return 'needs_content_revision' if validation.get('content_review_required') else 'complete'


def save_interpretation(destination, response, data, events):
    from robot_agent.comparison_agent import render_interpretation, validate_interpretation
    interpretation, validation = validate_interpretation(response, data, events)
    (destination / 'model_response.txt').write_text(response.rstrip('\n') + '\n', encoding='utf-8')
    write_json(destination / 'validation.json', validation)
    if interpretation is not None:
        write_json(destination / 'interpretation.json', interpretation.model_dump())
    (destination / 'analysis.md').write_text(render_interpretation(interpretation, validation), encoding='utf-8')
    print('Agent 解读：', destination / 'analysis.md')
    if not validation['passed']:
        print('检查结果：未通过；已保留完整事实和原始回答，不自动重试。')
        for error in validation['errors']:
            print('  -', error)
    elif validation.get('quality_warnings'):
        print('检查结果：结构与引用通过；模型内容待完善。')
        for warning in validation['quality_warnings']:
            print('  -', warning)
    else:
        print('检查结果：结构和案例引用通过；自然语言解释仍需核对。')
    return validation


def recheck_saved_run(source):
    source = Path(source).resolve()
    if not source.is_relative_to(OUTPUTS.resolve()) or not source.is_dir():
        raise ValueError('重新检查的目录必须是本项目 outputs 中已有的运行目录。')
    required = ['comparison.json', 'tool_trace.json', 'model_response.txt']
    for name in required:
        path = (source / name).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError(f'缺少当前运行的本地文件：{name}')
    preserved = [name for name in required + ['validation.json', 'analysis.md', 'run.json', 'facts.md'] if (source / name).is_file()]
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in preserved}
    data = json.loads((source / 'comparison.json').read_text(encoding='utf-8'))
    trace = json.loads((source / 'tool_trace.json').read_text(encoding='utf-8'))
    if trace['comparison_id'] != data['comparison_id']:
        raise ValueError('原始工具轨迹和比较快照编号不一致。')
    response = (source / 'model_response.txt').read_text(encoding='utf-8')
    destination = source / 'rechecks' / datetime.now().strftime('recheck_%Y%m%d_%H%M%S_%f')
    destination.mkdir(parents=True, exist_ok=False)
    if (source / 'facts.md').is_file():
        (destination / 'facts.md').write_bytes((source / 'facts.md').read_bytes())
    print('离线重新检查已有回答，不读取 Key，也不发送 API 请求。')
    validation = save_interpretation(destination, response, data, trace['events'])
    report = destination / 'analysis.md'
    header = ('离线重新检查：复用原有 GLM 回答和工具轨迹，未重新生成回答。'
              f"[原始回答](<{(source / 'model_response.txt').as_posix()}>)。\n\n")
    report.write_text(header + report.read_text(encoding='utf-8'), encoding='utf-8')
    unchanged = all(hashlib.sha256((source / name).read_bytes()).hexdigest() == digest for name, digest in hashes.items())
    if not unchanged:
        raise ValueError('原始运行文件发生变化，重新检查未完成。')
    write_json(destination / 'recheck.json', {'source_run': source.as_posix(), 'source_files_sha256': hashes,
               'source_files_unchanged': True, 'status': interpretation_status(validation),
               'structure_and_references_passed': validation['passed'],
               'content_review_required': validation.get('content_review_required', False),
                                           'new_llm_requests': 0, 'llm_request_attempted': False,
                                           'model_response_regenerated': False, 'downloads_performed': False})
    print('重新检查记录：', destination / 'recheck.json')
    return 0 if validation['passed'] else 1


def run_llm(data, destination, args):
    # Disable framework tracing for this run; only the explicitly selected GLM endpoint is used.
    os.environ['LANGSMITH_TRACING'] = 'false'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
    from langchain_core.messages import AIMessage, ToolMessage
    from langgraph.errors import GraphRecursionError
    from openai import APIConnectionError, APIStatusError, APITimeoutError
    from robot_agent.comparison_agent import create_comparison_agent
    from robot_agent.llm import create_chat_model, read_api_key
    from scripts.check_llm import print_rate_limit_details
    from scripts.run_agent import message_text

    events, response, model = [], '', None
    run = {'comparison_id': data['comparison_id'], 'mode': 'llm', 'model': args.model,
           'status': 'awaiting_key', 'max_model_calls': 3, 'automatic_retries': 0,
           'only_text_metrics_and_evidence_paths_sent': True, 'images_or_videos_uploaded': False,
           'downloads_performed': False, 'llm_request_attempted': False}
    write_json(destination / 'run.json', run)
    print('Agent 将先查总体、再查同场景案例，最后解释；最多三次 API 请求，不自动重试。')
    print('仅发送文本指标和证据路径，不上传图片、视频或模型权重。')
    try:
        api_key = read_api_key()
        model = create_chat_model(api_key, model_name=args.model, max_tokens=1800,
                                  timeout=args.timeout, direct=args.direct)
        agent = create_comparison_agent(model, data)
        question = (f"比较编号为 {data['comparison_id']}。请先查询完整总体数据，"
                    '再查询工具推荐的全部案例，最后输出规定格式的定性解释和待验证建议。')
        run.update(status='running', llm_request_attempted=True)
        for update in agent.stream({'messages': [{'role': 'user', 'content': question}]},
                                   stream_mode='updates', config={'recursion_limit': 16}):
            for value in update.values():
                if not isinstance(value, dict):
                    continue
                for message in value.get('messages', []):
                    if isinstance(message, AIMessage) and message.tool_calls:
                        for call in message.tool_calls:
                            print('[Agent] 查询工具：', call['name'], flush=True)
                            events.append({'event': 'tool_request', 'name': call['name'], 'args': call['args']})
                    elif isinstance(message, ToolMessage):
                        if message.status == 'error':
                            raise ValueError('本地查询工具返回错误。')
                        result = json.loads(message.content)
                        if result.get('comparison_id') != data['comparison_id']:
                            raise ValueError('工具返回了其他比较的数据。')
                        events.append({'event': 'tool_result', 'name': message.name, 'result': result})
                        print('[工具] 返回总体事实' if message.name == 'compare_policy_runs' else '[工具] 返回配对案例', flush=True)
                    elif isinstance(message, AIMessage):
                        response = message_text(message)
        validation = save_interpretation(destination, response, data, events)
        run['status'] = interpretation_status(validation)
        run['content_review_required'] = validation.get('content_review_required', False)
        return 0 if validation['passed'] else 1
    except (ValueError, EOFError) as error:
        run.update(status='failed', error_type=type(error).__name__)
        print('分析未完成：', str(error))
        return 1
    except APITimeoutError:
        run.update(status='failed', error_type='APITimeoutError')
        print('本次请求超时；事实表已保留，不自动重试。')
        return 1
    except APIConnectionError:
        run.update(status='failed', error_type='APIConnectionError')
        print('连接失败；请检查网络和代理。事实表已保留。')
        return 1
    except APIStatusError as error:
        run.update(status='failed', error_type='APIStatusError', http_status=error.status_code)
        print(f'模型请求失败（HTTP {error.status_code}）；事实表已保留。')
        if error.status_code == 429:
            print_rate_limit_details(error)
        return 1
    except (ModelCallLimitExceededError, GraphRecursionError):
        run.update(status='failed', error_type='call_limit')
        print('达到 Agent 调用上限，已停止；事实表和工具过程已保留。')
        return 1
    except Exception as error:
        run.update(status='failed', error_type=type(error).__name__)
        print(f'Agent 未完成（{type(error).__name__}）；事实表和工具过程已保留，不自动重试。')
        return 1
    finally:
        write_json(destination / 'tool_trace.json', {'comparison_id': data['comparison_id'], 'events': events})
        write_json(destination / 'run.json', run)
        if model is not None:
            model.root_client.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-id', choices=tuple(COMPARISONS), default=DEFAULT_COMPARISON_ID)
    parser.add_argument('--llm', action='store_true', help='显式调用已配置的 GLM API，否则完全离线')
    parser.add_argument('--model', choices=('glm-4-flash-250414', 'glm-4.7-flash'), default='glm-4-flash-250414')
    parser.add_argument('--direct', action='store_true')
    parser.add_argument('--timeout', type=float, default=120.)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--recheck', type=Path, help='离线重新检查已有运行目录，保留原文件，不调用 API')
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('timeout 必须是有限的正数。')
    if args.recheck is not None:
        if args.llm:
            parser.error('--recheck 为离线检查，不能与 --llm 同用。')
        try:
            return recheck_saved_run(args.recheck)
        except (ValueError, FileNotFoundError, KeyError) as error:
            print('离线重新检查未完成：', str(error))
            return 1
    data = build_comparison(args.comparison_id)
    destination = (args.output_dir or OUTPUTS / 'agent_comparisons' / datetime.now().strftime('comparison_%Y%m%d_%H%M%S_%f')).resolve()
    if not destination.is_relative_to(OUTPUTS.resolve()):
        parser.error('输出目录必须位于本项目 D 盘 outputs 内。')
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / 'comparison.json', data)
    (destination / 'facts.md').write_text(render_comparison(data), encoding='utf-8')
    write_json(destination / 'run.json', {'comparison_id': data['comparison_id'], 'mode': 'offline', 'status': 'facts_ready',
                                         'llm_request_attempted': False, 'downloads_performed': False})
    for name, run in data['runs'].items():
        metrics = run['metrics']
        print(f"{run['label']}：成功 {metrics['successes']}/{metrics['episodes']}，平均最终覆盖率 {metrics['mean_final_coverage']:.2%}")
    print('配对结果：', data['paired_summary'])
    print('推荐案例：', [case['seed'] for case in data['recommended_cases']])
    print('事实报告：', destination / 'facts.md')
    if not args.llm:
        from robot_agent.comparison_preparation import prepare_comparison
        checks = prepare_comparison(data, destination)
        write_json(destination / 'run.json', {'comparison_id': data['comparison_id'], 'mode': 'offline',
                                             'status': 'local_tools_prepared', 'local_tools_executed': checks['local_tools_executed'],
                                             'llm_request_attempted': False, 'downloads_performed': False})
        print('本地工具准备报告：', destination / 'prepared_report.md')
        print('已执行两个真实本地工具，没有调用 API。添加 --llm 可在本机输入 Key，运行 Agent 解读。')
        return 0
    return run_llm(data, destination, args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\n已取消，已有事实报告保留。')
        raise SystemExit(130)
