"""运行一次免费 GLM 的连接检查，不读取实验数据或执行训练。"""

import argparse
import getpass
import math
import os
import time
import warnings

from openai import APIConnectionError, APIStatusError, APITimeoutError

from robot_agent.llm import API_KEY_ENV, FREE_MODELS, MODEL_NAME, create_chat_model


PLATFORM_ERROR_HINTS = {
    "1113": "平台将账户标记为欠费状态。请核对控制台记录及免费模型的可用状态，再确认处理方式。",
    "1302": "该账号触发请求频率或并发限制。请只保留一个测试进程，查看控制台限额后稍候重试。",
    "1305": "当前模型服务过载。请延后测试，避免连续重试。",
    "1308": "已经触及使用配额。请在控制台查看限制类型和恢复时间。",
    "1309": "平台报告编程套餐已到期。请检查是否使用了适合通用 API 的密钥。",
    "1310": "已经触及周期用量限制。请在控制台查看额度及恢复时间。",
    "1311": "当前套餐不具备所选模型权限。请核对密钥产品类型及模型可用范围。",
    "1313": "账户触发了平台使用策略限制。请在控制台查看说明，必要时联系官方支持。",
    "1314": "平台报告企业套餐失效。请核对密钥产品类型及账号状态。",
    "1315": "此密钥仅供企业编程产品使用。请在控制台核对通用 API 所需的密钥类型。",
}


def print_rate_limit_details(exc: APIStatusError) -> None:
    """只显示四位业务码、固定说明和合法等待秒数，不打印响应正文。"""
    body = exc.body
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    raw_code = body.get("code") if isinstance(body, dict) else None
    code = str(raw_code) if isinstance(raw_code, (str, int)) else ""
    if len(code) == 4 and code.isascii() and code.isdigit():
        print(f"平台错误码：{code}")
    else:
        code = ""
        print("平台没有返回可识别的四位业务错误码。")
    print(
        PLATFORM_ERROR_HINTS.get(
            code, "请在控制台查看本次调用的错误详情、账号状态与模型限额。"
        )
    )

    retry_after = exc.response.headers.get("retry-after")
    try:
        seconds = float(retry_after) if retry_after is not None else -1
    except (ValueError, TypeError):
        seconds = -1
    if math.isfinite(seconds) and 0 <= seconds <= 86400:
        print(f"服务建议至少等待 {max(1, math.ceil(seconds))} 秒后再试。")
    print("本次失败不会自动重试或切换模型。")


def positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("超时秒数必须是有限的正数。")
    return seconds


def timeout_stage(exc: BaseException) -> str:
    """只读取异常类型，不打印可能包含认证信息的异常正文。"""
    current = exc
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        name = type(current).__name__
        if name == "ConnectTimeout":
            return "建立网络连接超时"
        if name == "ReadTimeout":
            return "等待接口响应超时"
        if name == "WriteTimeout":
            return "发送请求超时"
        if name == "PoolTimeout":
            return "等待本地连接池超时"
        current = current.__cause__ or current.__context__
    return "请求超时"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=FREE_MODELS, default=MODEL_NAME, help="手动选择要测试的免费模型"
    )
    parser.add_argument(
        "--timeout", type=positive_seconds, default=120.0, help="请求超时秒数，默认 120"
    )
    parser.add_argument(
        "--direct", action="store_true", help="本次请求直连，不读取系统或环境代理"
    )
    args = parser.parse_args()

    print(f"模型：{args.model}（智谱 BigModel）")
    print(f"超时设置：{args.timeout:g} 秒 | 网络方式：{'直连' if args.direct else '沿用系统设置'}")
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        print("请在本机输入 Key，输入时不会显示字符，也不会保存到文件。")
        try:
            # 不允许 getpass 在不支持隐藏输入的终端中退回明文输入。
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                api_key = getpass.getpass("API Key：").strip()
        except (EOFError, getpass.GetPassWarning):
            print("无法隐藏输入，请在 Anaconda Prompt 或普通终端中运行。")
            return 2
    else:
        print(f"已从本机环境变量 {API_KEY_ENV} 读取密钥。")

    if not api_key:
        print("没有输入密钥，未发送请求。")
        return 2

    print("正在发送一条连接测试消息……", flush=True)
    started = time.perf_counter()
    try:
        model = create_chat_model(
            api_key,
            model_name=args.model,
            max_tokens=128,
            timeout=args.timeout,
            direct=args.direct,
        )
        reply = model.invoke("请只回复：API 连接成功。")
    except APITimeoutError as exc:
        print(f"{timeout_stage(exc)}（已用 {time.perf_counter() - started:.1f} 秒）。")
        print("超时本身不能判断密钥是否有效，也可能与服务排队或网络中断有关。")
        if not args.direct:
            print("可以加 --direct 比较直连结果；这不会修改系统代理。")
        print("本脚本不会自动重复请求。")
        return 1
    except APIConnectionError:
        print("连接失败：请检查网络是否能访问 open.bigmodel.cn。")
        return 1
    except APIStatusError as exc:
        hints = {
            400: "请求被拒绝，请检查控制台中的模型可用状态和账号状态。",
            401: "密钥认证失败，请检查复制是否完整，以及密钥是否有效。",
            402: f"请检查控制台的模型、额度和账号状态；当前模型配置为 {args.model}。",
            403: "访问被拒绝，请检查控制台中的账号认证和模型权限。",
            404: "未找到接口或模型，请检查平台的最新模型列表。",
            429: "服务暂时拒绝本次请求，请结合下面的平台业务错误码判断原因。",
        }
        hint = hints.get(exc.status_code, "服务返回错误，请稍后重试并查看平台状态。")
        # 不打印服务端原始响应或异常正文，避免将认证信息带入截图。
        print(f"调用失败（HTTP {exc.status_code}）：{hint}")
        if exc.status_code == 429:
            print_rate_limit_details(exc)
        return 1
    except Exception as exc:
        print(f"调用未完成（{type(exc).__name__}），请检查依赖和模型配置。")
        return 1

    content = reply.content
    if isinstance(content, str):
        text = content.strip()
    else:
        text = "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    if not text:
        print("服务已返回，但没有收到文本回复，暂不能认定文本调用检查通过。")
        return 1

    print("大模型回复：", text)
    print(f"本次耗时：{time.perf_counter() - started:.1f} 秒")
    print("API 文本调用检查通过；下一步再连接实验查询工具。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消。")
        raise SystemExit(130)
