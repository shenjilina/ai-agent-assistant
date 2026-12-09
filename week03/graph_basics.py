"""LangGraph 核心概念最小示例：State / Node / Edge / START / END / 编译与执行。

五个示例对应递进的图结构：
    basic     最小图：START → 节点 → 节点 → END
    branch    条件边：按 state 走不同分支
    parallel  并行边：多个节点同时写同一个字段，靠 reducer 合并
    react     循环图：条件边形成回环，对应 week02 的 Agent 循环
    chat      对话流程：checkpoint.py 的持久化示例复用这张图

运行：
    uv run python week03/graph_basics.py            # 依次运行全部图示例
    uv run python week03/graph_basics.py basic      # 只运行某一个图示例
    uv run python week03/graph_basics.py memory     # 内存版 checkpoint 演示
    uv run python week03/graph_basics.py save       # 写入 SQLite
    uv run python week03/graph_basics.py load       # 新进程恢复
"""

import operator
import sys
from typing import Annotated, Literal, TypedDict

from checkpoint import (
    DEFAULT_DB_PATH,
    get_history,
    get_snapshot,
    memory_saver,
    reset_db,
    sqlite_saver,
    thread_config,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# 示例 1：最小图，理解 State / Node / Edge / START / END
# ---------------------------------------------------------------------------
class BasicState(TypedDict):
    """图的状态：所有节点共享、可读写的数据结构。"""

    text: str


def shout(state: BasicState) -> dict:
    """节点就是一个普通函数：入参是完整 state，返回值是"部分更新"。"""
    return {"text": state["text"].upper()}


def decorate(state: BasicState) -> dict:
    return {"text": state["text"] + "!!!"}


def build_basic():
    builder = StateGraph(BasicState)  # 声明这张图用哪种 State
    builder.add_node("shout", shout)  # 节点名 → 函数
    builder.add_node("decorate", decorate)
    builder.add_edge(START, "shout")  # 入口边：START 是虚拟起点
    builder.add_edge("shout", "decorate")  # 普通边：固定顺序
    builder.add_edge("decorate", END)  # 出口边：走到 END 结束
    return builder.compile()  # 编译：校验结构，产出可执行图


# ---------------------------------------------------------------------------
# 示例 2：条件边，理解"下一步走哪由函数决定"
# ---------------------------------------------------------------------------
class BranchState(TypedDict):
    question: str
    route: str
    answer: str


def classify(state: BranchState) -> dict:
    route = "weather" if "天气" in state["question"] else "chat"
    return {"route": route}


def weather_node(state: BranchState) -> dict:
    return {"answer": "（假数据）今天上海晴，25℃。"}


def chat_node(state: BranchState) -> dict:
    return {"answer": f"这是通用回答：{state['question']}"}


def pick_branch(state: BranchState) -> Literal["weather", "chat"]:
    """条件边函数：只读取 state，返回下一个节点的名字。"""
    return state["route"]


def build_branch():
    builder = StateGraph(BranchState)
    builder.add_node("classify", classify)
    builder.add_node("weather", weather_node)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "classify")
    # 条件边：第三个参数是"返回值 → 节点名"的映射表，保证路由合法
    builder.add_conditional_edges("classify", pick_branch, {"weather": "weather", "chat": "chat"})
    builder.add_edge("weather", END)
    builder.add_edge("chat", END)
    return builder.compile()


# ---------------------------------------------------------------------------
# 示例 3：并行边 + reducer，理解多个节点同时更新同一字段
# ---------------------------------------------------------------------------
class ParallelState(TypedDict):
    topic: str
    # Annotated[list, operator.add] 声明合并规则：新值追加而不是覆盖
    parts: Annotated[list[str], operator.add]
    summary: str


def make_outline(state: ParallelState) -> dict:
    return {"parts": [f"提纲：{state['topic']}"]}


def make_example(state: ParallelState) -> dict:
    return {"parts": ["例子：从 START 同时连出两条边"]}


def merge(state: ParallelState) -> dict:
    return {"summary": "\n".join(state["parts"])}


def build_parallel():
    builder = StateGraph(ParallelState)
    builder.add_node("outline", make_outline)
    builder.add_node("example", make_example)
    builder.add_node("merge", merge)
    # START 连出两条边 → 两个节点在同一"超步"里并行执行
    builder.add_edge(START, "outline")
    builder.add_edge(START, "example")
    builder.add_edge("outline", "merge")  # merge 会等两条入边都完成
    builder.add_edge("example", "merge")
    builder.add_edge("merge", END)
    return builder.compile()


# ---------------------------------------------------------------------------
# 示例 4：循环图，用假模型模拟 week02 的 ReAct 循环
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    # add_messages：按消息 id 追加 / 更新，而不是直接覆盖整个列表
    messages: Annotated[list[BaseMessage], add_messages]


def fake_model(state: AgentState) -> dict:
    """假装是 LLM：看到"时间"就发起 tool_call，看到工具结果就总结。"""
    last = state["messages"][-1]
    if isinstance(last, HumanMessage) and any(word in last.content for word in ("时间", "几点")):
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_current_time",
                            "args": {"timezone": "Asia/Shanghai"},
                            "id": "call_1",
                        }
                    ],
                )
            ]
        }
    if isinstance(last, ToolMessage):
        return {"messages": [AIMessage(content=f"当前时间：{last.content}")]}
    return {"messages": [AIMessage(content="我是通用助手。")]}


def call_tool(state: AgentState) -> dict:
    call = state["messages"][-1].tool_calls[0]
    return {
        "messages": [
            ToolMessage(
                content="2026-12-09 16:00 +08:00",
                tool_call_id=call["id"],
                name=call["name"],
            )
        ]
    }


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """循环的开关：模型还要调工具就回到 tools，否则结束。"""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def build_react():
    builder = StateGraph(AgentState)
    builder.add_node("model", fake_model)
    builder.add_node("tools", call_tool)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", should_continue, {"tools": "tools", "__end__": END})
    builder.add_edge("tools", "model")  # 回边：工具结果回到模型，形成循环
    return builder.compile()


# ---------------------------------------------------------------------------
# 示例 5：对话流程，供 checkpoint.py 复用
# ---------------------------------------------------------------------------
class ChatState(TypedDict):
    # add_messages 负责把新消息追加进历史，而不是覆盖
    messages: Annotated[list[BaseMessage], add_messages]
    turns: int


def reply(state: ChatState) -> dict:
    """假模型：回复上一句，并累计轮数。"""
    question = state["messages"][-1].content
    turns = state.get("turns", 0) + 1
    return {
        "messages": [AIMessage(content=f"收到：{question}（第 {turns} 轮）")],
        "turns": turns,
    }


def build_chat(checkpointer=None):
    """对话流程；传入 checkpointer 后配合 thread_id 才能在多轮之间续接 State。"""
    builder = StateGraph(ChatState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# 示例 5 的持久化演示：调用 checkpoint.py 封装的缓存函数
# ---------------------------------------------------------------------------
THREAD_ID = "user-a"


def show_messages(messages: list[BaseMessage]) -> None:
    for message in messages:
        role = "用户" if isinstance(message, HumanMessage) else "助手"
        print(f"  {role}: {message.content}")


def demo_memory() -> int:
    graph = build_chat(memory_saver())
    config_a = thread_config("user-a")
    config_b = thread_config("user-b")

    print("[1] 同一 thread 连续两轮：State 自动累积")
    graph.invoke({"messages": [HumanMessage(content="第一句")]}, config_a)
    graph.invoke({"messages": [HumanMessage(content="第二句")]}, config_a)
    show_messages(get_snapshot(graph, "user-a").values["messages"])
    print(f"  turns = {get_snapshot(graph, 'user-a').values['turns']}")

    print("\n[2] 不同 thread 互相隔离")
    graph.invoke({"messages": [HumanMessage(content="另一个会话")]}, config_b)
    print(f"  user-a 消息数：{len(get_snapshot(graph, 'user-a').values['messages'])}")
    print(f"  user-b 消息数：{len(get_snapshot(graph, 'user-b').values['messages'])}")

    print("\n[3] 当前快照 get_state")
    snapshot = get_snapshot(graph, "user-a")
    print(f"  下一步执行的节点 next：{snapshot.next}")
    print(f"  来源 source：{snapshot.metadata.get('source')}")
    print(f"  步数 step：{snapshot.metadata.get('step')}")
    print(f"  快照 ID：{snapshot.config['configurable'].get('checkpoint_id')}")

    print("\n[4] 历史快照 get_state_history（新 → 旧）")
    for item in get_history(graph, "user-a"):
        print(
            f"  step={item.metadata.get('step')} "
            f"source={item.metadata.get('source')} "
            f"messages={len(item.values.get('messages', []))} "
            f"next={item.next}"
        )

    print("\n[5] 从历史快照里读取某一轮的状态（时间旅行）")
    first_done = [
        item
        for item in get_history(graph, "user-a")
        if item.metadata.get("source") == "loop" and not item.next
    ][-1]
    print("  第一轮结束时：")
    show_messages(first_done.values["messages"])
    return 0


def save_demo() -> int:
    """把两轮对话写进 SQLite 文件。"""
    reset_db()
    config = thread_config(THREAD_ID)
    with sqlite_saver() as saver:
        graph = build_chat(saver)
        graph.invoke({"messages": [HumanMessage(content="记住：我叫小明")]}, config)
        graph.invoke({"messages": [HumanMessage(content="我住在上海")]}, config)
        print(f"已写入 {DEFAULT_DB_PATH}")
        show_messages(get_snapshot(graph, THREAD_ID).values["messages"])
    print("\n现在关掉这个进程，再运行：uv run python week03/graph_basics.py load")
    return 0


def load_demo() -> int:
    """新进程打开同一个数据库，恢复历史并继续对话。"""
    if not DEFAULT_DB_PATH.exists():
        print("还没有数据库，请先运行：uv run python week03/graph_basics.py save")
        return 1

    config = thread_config(THREAD_ID)
    with sqlite_saver() as saver:
        graph = build_chat(saver)
        print("从磁盘恢复到的历史：")
        show_messages(get_snapshot(graph, THREAD_ID).values["messages"])
        print(f"  turns = {get_snapshot(graph, THREAD_ID).values['turns']}")

        graph.invoke({"messages": [HumanMessage(content="这是新进程里的第三轮")]}, config)
        print("\n继续对话后：")
        show_messages(get_snapshot(graph, THREAD_ID).values["messages"])
    return 0


# ---------------------------------------------------------------------------
# 执行：invoke（拿最终状态） vs stream（看每一步）
# ---------------------------------------------------------------------------
def show(title: str, graph, payload: dict) -> None:
    print(f"\n===== {title} =====")
    print("--- 图结构 ---")
    print(graph.get_graph().draw_mermaid())
    print("--- stream(updates)：每个节点执行后返回的增量 ---")
    for step in graph.stream(payload, stream_mode="updates"):
        for node, update in step.items():
            print(f"[{node}] {update}")
    print("--- invoke：整张图跑完后的最终 State ---")
    print(graph.invoke(payload))


def main() -> int:
    examples = {
        "basic": ("示例 1：最小图", build_basic, {"text": "hello langgraph"}),
        "branch": (
            "示例 2：条件边",
            build_branch,
            {"question": "今天上海天气怎么样", "route": "", "answer": ""},
        ),
        "parallel": (
            "示例 3：并行边 + reducer",
            build_parallel,
            {"topic": "LangGraph", "parts": [], "summary": ""},
        ),
        "react": (
            "示例 4：循环图（简化 ReAct）",
            build_react,
            {"messages": [HumanMessage(content="现在几点了")]},
        ),
        "chat": (
            "示例 5：对话流程",
            build_chat,
            {"messages": [HumanMessage(content="你好")], "turns": 0},
        ),
    }

    commands = {"memory": demo_memory, "save": save_demo, "load": load_demo}
    args = sys.argv[1:]
    if args and args[0] in commands:
        return commands[args[0]]()

    selected = args or list(examples)
    for name in selected:
        if name not in examples:
            print(f"未知示例：{name}，可选：{', '.join(examples)}")
            return 1
        title, builder, payload = examples[name]
        show(title, builder(), payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
