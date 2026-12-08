"""Day 8 任务 3：搜索资料。

用 LangChain 的 create_agent 让模型自己决定是否调用搜索工具，
并逐轮打印 Thought / Action / Observation，便于观察 Agent Loop。
"""

import os
import sys
from pathlib import Path

from ddgs import DDGS
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

# .env 位于项目根目录
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
load_dotenv()

SYSTEM_PROMPT = (
    "你是一个会使用搜索工具的助手。"
    "遇到时效性信息或你不确定的内容时，先调用 web_search 再回答，"
    "并在最终答案中给出信息来源链接。"
)

DEFAULT_QUESTION = "Qwen4 的 chat_template 有版本号吗"


@tool
def web_search(query: str, top_k: int = 5) -> str:
    """搜索互联网资料，返回若干条结果的标题、链接和摘要。

    Args:
        query: 搜索关键词。
        top_k: 返回结果条数，默认 5。
    """
    try:
        results = DDGS(timeout=10).text(query, max_results=top_k)
    except Exception as exc:  # noqa: BLE001
        return f"搜索失败：{exc}"

    if not results:
        return "没有搜索到相关结果。"

    lines = []
    for index, item in enumerate(results, start=1):
        lines.append(
            f"{index}. {item.get('title', '')}\n"
            f"   链接：{item.get('href', '')}\n"
            f"   摘要：{item.get('body', '')}"
        )
    return "\n".join(lines)


def build_agent() -> object:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model_name = os.getenv("MODEL_NAME", "").strip()
    if not api_key or not model_name:
        raise SystemExit("[配置错误] 请在根目录 .env 中配置 OPENAI_API_KEY 与 MODEL_NAME")

    model = ChatOpenAI(
        model=model_name,
        base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
        api_key=SecretStr(api_key),
        temperature=0,
        timeout=60,
        max_retries=2,
    )
    return create_agent(model, [web_search], system_prompt=SYSTEM_PROMPT)


def print_step(message: object) -> None:
    """按 ReAct 的角色打印一条消息。"""
    if isinstance(message, AIMessage):
        if message.tool_calls:
            print("[Thought] 模型决定调用工具")
            for call in message.tool_calls:
                print(f"[Action] 工具名称：{call['name']}")
                print(f"[Action] 工具参数：{call['args']}")
        elif message.content:
            print(f"[最终答案] {message.content}\n")
    elif isinstance(message, ToolMessage):
        print(f"[Observation] 工具结果：\n{message.content}\n")


def main() -> int:
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION
    agent = build_agent()

    print(f"[用户输入] {question}\n")
    for update in agent.stream({"messages": [("user", question)]}, stream_mode="updates"):
        for state in update.values():
            for message in state.get("messages", []):
                print_step(message)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
