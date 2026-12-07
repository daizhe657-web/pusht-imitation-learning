"""让免费模型调用一个本地工具，并保存可以核对的失败分析。"""

import argparse
import json
import math
import time
from datetime import datetime

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from openai import APIConnectionError, APIStatusError, APITimeoutError

from robot_agent.agent import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_BATCH_ID,
    create_failure_agent,
    failure_index_path,
)
from robot_agent.data_io import OUTPUTS
from robot_agent.agent_report import build_failure_facts, render_report, validate_proposal
from robot_agent.llm import FREE_MODELS, create_chat_model, read_api_key
from scripts.check_llm import print_rate_limit_details, timeout_stage


def message_text(message) -> str:
    if isinstance(message.content, str):
        return message.content.strip()
    return "\n".join(
        block.get("text", "")
        for block in message.content
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FREE_MODELS, default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--batch-id", default=DEFAULT_BATCH_ID)
    parser.add_argument("--policy", choices=("model", "hold_position"), default="model")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout 必须是有限的正数。")
    try:
        failure_index_path(args.batch_id)
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc))
        return 2

    print(f"模型：{args.model} | 批次：{args.batch_id} | 策略：{args.policy}")
    print("通常需要两次 API 请求：选择工具，然后根据工具结果回答。")
    try:
        api_key = read_api_key()
    except ValueError as exc:
        print(str(exc))
        return 2

    question = (
        f"请调用工具，查询批次 {args.batch_id} 中 {args.policy} 策略的失败案例，"
        "然后按系统提供的格式只返回一个待验证实验方案 JSON。事实表由程序生成。"
    )
    trace = []
    final_text = ""
    tool_result_seen = False
    selected_result = None
    model = None
    started = time.perf_counter()
    try:
        model = create_chat_model(
            api_key, model_name=args.model, max_tokens=2048,
            timeout=args.timeout, direct=args.direct,
        )
        agent = create_failure_agent(model, args.batch_id)
        for update in agent.stream(
            {"messages": [{"role": "user", "content": question}]},
            stream_mode="updates", config={"recursion_limit": 8},
        ):
            for value in update.values():
                if not isinstance(value, dict):
                    continue
                for message in value.get("messages", []):
                    if isinstance(message, AIMessage) and message.tool_calls:
                        for call in message.tool_calls:
                            print("[模型] 请求调用工具：", call["name"], flush=True)
                            print("       参数：", json.dumps(call["args"], ensure_ascii=False), flush=True)
                            trace.append({"event": "tool_request", "name": call["name"], "args": call["args"]})
                    elif isinstance(message, ToolMessage):
                        if message.status == "error":
                            raise RuntimeError("tool_failed")
                        result = json.loads(message.content)
                        if result.get("batch_id") != args.batch_id or result.get("policy") != args.policy:
                            raise RuntimeError("unexpected_tool_result")
                        tool_result_seen = True
                        selected_result = result
                        print(f"[工具] 返回 {result['failure_count']} 条失败记录", flush=True)
                        print("       分类：", json.dumps(result["label_counts"], ensure_ascii=False), flush=True)
                        trace.append({"event": "tool_result", "result": result})
                    elif isinstance(message, AIMessage):
                        final_text = message_text(message)
    except APITimeoutError as exc:
        print(timeout_stage(exc), "；请稍后重试。")
        return 1
    except APIConnectionError:
        print("连接失败，请检查网络和本次请求的代理方式。")
        return 1
    except APIStatusError as exc:
        print(f"模型请求失败（HTTP {exc.status_code}）。")
        if exc.status_code == 429:
            print_rate_limit_details(exc)
        else:
            print("请检查账号和模型可用状态；未输出原始认证响应。")
        return 1
    except (ModelCallLimitExceededError, GraphRecursionError):
        print("已达到本次 Agent 的调用上限，已停止；尚未完成有效分析。")
        return 1
    except Exception as exc:
        print(f"Agent 未完成（{type(exc).__name__}），请检查工具参数及本地报告。")
        return 1
    finally:
        if model is not None:
            model.root_client.close()

    if not tool_result_seen or not final_text:
        print("未同时得到有效工具结果和最终回答，不能认定本次 Agent 分析完成。")
        return 1

    destination = OUTPUTS / "agent_analyses" / datetime.now().strftime("agent_%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True)
    facts = build_failure_facts(selected_result)
    proposal, validation = validate_proposal(final_text, selected_result)
    report = destination / "analysis.md"
    report_text = render_report(facts, proposal, validation)
    report.write_text(report_text, encoding="utf-8")
    (destination / "model_response.txt").write_text(final_text + "\n", encoding="utf-8")
    (destination / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    if proposal is not None:
        (destination / "proposal.json").write_text(proposal.model_dump_json(indent=2), encoding="utf-8")
    (destination / "tool_trace.json").write_text(
        json.dumps({"model": args.model, "batch_id": args.batch_id, "policy": args.policy, "events": trace}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n[事实表与实验方案]\n" + report_text)
    print("[检查]", "结构与引用检查通过；方案仍待人工核对和实验验证。" if validation["passed"] else "实验方案未通过检查，已保留事实表和原始回答；不会自动重试。")
    print(f"本次耗时：{time.perf_counter() - started:.1f} 秒")
    print("分析报告：", report)
    print("工具记录：", destination / "tool_trace.json")
    print("检查结果：", destination / "validation.json")
    return 0 if validation["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消。")
        raise SystemExit(130)
