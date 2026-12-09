"""Day 8 任务 4：给 Agent 加上安全能力。

安全能力与实现位置：
1. 工具白名单：guard_tool_call 拒绝调用未注册的工具；
2. 参数校验：guard_tool_call 按 args_schema 校验，失败直接返回错误；
3. 失败反馈：工具抛异常时转成 status="error" 的工具结果，循环不中断；
4. 执行限制：MAX_STEPS 限制图步数，ToolCallLimitMiddleware 限制工具调用次数；
5. 人工确认：write_file / delete_file 执行前 interrupt，等待用户 approve / reject。

运行：
    uv run python week02/search_agent.py "你的问题"            # 单轮
    uv run python week02/search_agent.py --chat                # 多轮对话
    uv run python week02/search_agent.py --chat --thread user-b
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ToolCallLimitMiddleware,
    wrap_tool_call,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp, GraphRecursionError
from langgraph.types import Command
from pydantic import SecretStr, ValidationError
from tools import TOOLS

# .env 位于项目根目录
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
load_dotenv()

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。"
    "web_search 用于检索互联网资料，get_current_time 用于查询当前日期和时间，"
    "write_file 和 delete_file 用于在沙箱目录内写文件、删文件，属于会改动磁盘的敏感操作。"
    "被问到当前时间、日期、星期几时必须调用 get_current_time，不能凭记忆回答；"
    "遇到时效性信息或你不确定的内容时，先调用 web_search 再回答，"
    "并在最终答案中给出信息来源链接。"
    "工具返回错误或被用户拒绝时，如实告诉用户，不要编造结果。"
)

DEFAULT_QUESTION = "Qwen4 的 chat_template 有版本号吗"
DEFAULT_THREAD = "default"

# 工具白名单：只有 TOOLS 里注册过的名字才允许执行
REGISTERED_TOOL_NAMES = {tool.name for tool in TOOLS}
SENSITIVE_TOOL_NAMES = ("write_file", "delete_file")

MAX_STEPS = 12  # 单轮最多执行的图节点数，防止 Agent 死循环
MAX_TOOL_CALLS_PER_RUN = 6  # 单轮最多工具调用次数
MAX_TOOL_CALLS_PER_THREAD = 20  # 同一会话累计最多工具调用次数


@wrap_tool_call
def guard_tool_call(request, handler):
    """工具执行前的安全闸门：白名单 → 参数校验 → 执行并兜底异常。"""
    call = request.tool_call
    name = call["name"]

    if name not in REGISTERED_TOOL_NAMES:
        print(f"[安全] 拒绝未注册工具：{name}")
        return ToolMessage(
            content=f"拒绝执行：工具 {name} 未注册。可用工具：{sorted(REGISTERED_TOOL_NAMES)}。",
            tool_call_id=call["id"],
            name=name,
            status="error",
        )

    try:
        request.tool.args_schema.model_validate(call["args"])
    except ValidationError as exc:
        detail = "；".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        print(f"[安全] {name} 参数校验失败：{detail}")
        return ToolMessage(
            content=f"参数校验失败，未执行 {name}：{detail}",
            tool_call_id=call["id"],
            name=name,
            status="error",
        )

    try:
        return handler(request)
    except GraphBubbleUp:
        # interrupt 等控制流信号必须原样抛出，否则人工确认会被吞掉
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[安全] {name} 执行失败：{exc}")
        return ToolMessage(
            content=f"工具执行失败：{type(exc).__name__}: {exc}",
            tool_call_id=call["id"],
            name=name,
            status="error",
        )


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
        timeout=60,  # 单次模型调用超时秒数
        max_retries=2,  # 模型调用失败自动重试次数
    )
    return create_agent(
        model,
        TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            guard_tool_call,
            ToolCallLimitMiddleware(
                run_limit=MAX_TOOL_CALLS_PER_RUN,
                thread_limit=MAX_TOOL_CALLS_PER_THREAD,
            ),
            HumanInTheLoopMiddleware(
                interrupt_on={
                    name: {"allowed_decisions": ["approve", "reject"]}
                    for name in SENSITIVE_TOOL_NAMES
                },
                description_prefix="敏感操作需要人工确认",
            ),
        ],
        checkpointer=InMemorySaver(),
    )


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
        label = "工具错误" if message.status == "error" else "工具结果"
        print(f"[Observation] {label}：\n{message.content}\n")


def collect_updates(agent: object, payload: object, config: dict, seen: set[str]) -> tuple | None:
    """消费一次 stream 并打印过程；返回待人工确认的中断内容。"""
    pending = None
    for update in agent.stream(payload, config=config, stream_mode="updates"):
        if "__interrupt__" in update:
            pending = update["__interrupt__"]
            continue
        for state in update.values():
            if not state:  # 部分节点（如中断恢复）会返回 None
                continue
            for message in state.get("messages", []):
                message_id = getattr(message, "id", None)
                if message_id:
                    if message_id in seen:  # 恢复执行时同一消息会再次出现，避免重复打印
                        continue
                    seen.add(message_id)
                print_step(message)
    return pending


def safe_input(prompt: str) -> str:
    """读取用户输入；EOF 或 Ctrl+C 视为空输入。"""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def ask_for_decisions(interrupts: tuple) -> list[dict]:
    """逐条确认中断里的敏感工具调用，返回 decisions。"""
    request = interrupts[0].value
    decisions: list[dict] = []
    for action in request["action_requests"]:
        print("[人工确认] 敏感操作需要授权")
        print(f"  工具：{action['name']}")
        print(f"  参数：{json.dumps(action['args'], ensure_ascii=False)}")
        if safe_input("  允许执行吗？[y/N] ").lower() in ("y", "yes"):
            decisions.append({"type": "approve"})
        else:
            reason = safe_input("  拒绝原因（可留空）：")
            decisions.append({"type": "reject", "message": reason or "用户拒绝了该敏感操作。"})
    return decisions


def stream_turn(agent: object, thread_id: str, question: str) -> None:
    """跑一轮对话；历史由 checkpointer 按 thread_id 自动加载和追加。"""
    print(f"[用户输入] {question}\n")
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS}
    payload: object = {"messages": [("user", question)]}
    seen: set[str] = set()
    try:
        while True:
            pending = collect_updates(agent, payload, config, seen)
            if pending is None:
                return
            payload = Command(resume={"decisions": ask_for_decisions(pending)})
    except GraphRecursionError:
        print(f"[限制] 本轮超过最大执行步数 {MAX_STEPS}，已中止。\n")


def run_chat(agent: object, thread_id: str) -> None:
    print("输入问题开始对话；/thread <id> 切换会话，/exit 退出。")
    while True:
        try:
            line = input(f"[{thread_id}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line.startswith("/thread "):
            thread_id = line.split(None, 1)[1].strip() or thread_id
            print(f"[切换] 当前线程：{thread_id}")
            continue
        stream_turn(agent, thread_id, line)


def parse_args(argv: list[str]) -> tuple[str, str, bool]:
    """解析 --chat 与 --thread <id>，剩余参数拼成问题。"""
    chat = False
    thread_id = DEFAULT_THREAD
    rest = []
    index = 0
    while index < len(argv):
        if argv[index] == "--chat":
            chat = True
            index += 1
        elif argv[index] == "--thread" and index + 1 < len(argv):
            thread_id = argv[index + 1]
            index += 2
        else:
            rest.append(argv[index])
            index += 1
    question = " ".join(rest).strip() or DEFAULT_QUESTION
    return thread_id, question, chat


def main() -> int:
    thread_id, question, chat = parse_args(sys.argv[1:])
    agent = build_agent()

    print(f"[线程] {thread_id}")
    if chat:
        run_chat(agent, thread_id)
    else:
        stream_turn(agent, thread_id, question)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
