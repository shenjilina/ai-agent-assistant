"""Checkpoint 缓存工具：saver 工厂、thread 配置、快照读取。

本文件只封装"状态存哪里、怎么取"，具体流程由 graph_basics.py 调用：
    memory_saver()   进程内缓存，进程退出即丢失
    sqlite_saver()   文件缓存，跨进程可恢复
    thread_config()  按会话划分缓存
    get_snapshot() / get_history()  读取快照
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "checkpoints.db"


def memory_saver() -> InMemorySaver:
    """内存缓存：只在当前进程内有效。"""
    return InMemorySaver()


@contextmanager
def sqlite_saver(db_path: Path = DEFAULT_DB_PATH) -> Iterator[SqliteSaver]:
    """SQLite 缓存：退出 with 时关闭连接，数据留在文件里。"""
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        yield saver


def reset_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """清空缓存文件，方便重复演示。"""
    db_path.unlink(missing_ok=True)


def thread_config(thread_id: str) -> dict:
    """configurable.thread_id 是 checkpoint 的分组键，也是会话 ID。"""
    return {"configurable": {"thread_id": thread_id}}


def get_snapshot(graph, thread_id: str):
    """读取某个会话的最新快照（StateSnapshot）。"""
    return graph.get_state(thread_config(thread_id))


def get_history(graph, thread_id: str) -> list:
    """读取某个会话的全部历史快照（新 → 旧）。"""
    return list(graph.get_state_history(thread_config(thread_id)))
