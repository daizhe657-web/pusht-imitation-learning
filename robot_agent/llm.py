"""通过智谱的兼容接口创建 LangChain 聊天模型，不在代码中保存密钥。"""

import getpass
import os
import warnings

from langchain_openai import ChatOpenAI
from openai import DefaultHttpxClient


API_KEY_ENV = "ZAI_API_KEY"
MODEL_NAME = "glm-4.7-flash"
FREE_MODELS = (MODEL_NAME, "glm-4-flash-250414")
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"


def read_api_key() -> str:
    """优先读取本机环境变量，否则在终端隐藏输入；不写入文件。"""
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if api_key:
        print(f"已从本机环境变量 {API_KEY_ENV} 读取密钥。")
        return api_key
    print("请在本机输入 Key，输入时不会显示字符，也不会保存到文件。")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            api_key = getpass.getpass("API Key：").strip()
    except (EOFError, getpass.GetPassWarning):
        raise ValueError("无法隐藏输入，请在 Anaconda Prompt 或普通终端中运行。") from None
    if not api_key:
        raise ValueError("没有输入密钥，未发送请求。")
    return api_key


def create_chat_model(
    api_key: str,
    *,
    model_name: str = MODEL_NAME,
    max_tokens: int = 1024,
    timeout: float = 120.0,
    direct: bool = False,
) -> ChatOpenAI:
    """实际调用智谱 GLM；ChatOpenAI 在这里仅作为兼容协议适配器。"""
    if not api_key.strip():
        raise ValueError("API Key 不能为空。")
    if model_name not in FREE_MODELS:
        raise ValueError("当前连接检查只允许配置中列出的免费模型。")
    if max_tokens < 1:
        raise ValueError("max_tokens 必须大于零。")
    if timeout <= 0:
        raise ValueError("timeout 必须大于零。")

    extra_body = {"max_tokens": max_tokens}
    if model_name == "glm-4.7-flash":
        extra_body["thinking"] = {"type": "disabled"}

    return ChatOpenAI(
        model=model_name,
        api_key=api_key.strip(),
        base_url=BASE_URL,
        timeout=timeout,
        # direct 仅影响这个客户端，不修改 Windows 或其他程序的代理设置。
        http_client=DefaultHttpxClient(trust_env=not direct, timeout=timeout),
        # 关闭框架自动注入的 socket 选项，保留 HTTP 客户端的代理选择。
        http_socket_options=(),
        max_retries=0,
        use_responses_api=False,
        stream_usage=False,
        # 使用智谱的 max_tokens 字段；仅向支持思考的模型发送 thinking 参数。
        extra_body=extra_body,
    )
