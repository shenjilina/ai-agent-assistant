"""web_search 工具：检索互联网资料。"""

from ddgs import DDGS
from langchain_core.tools import tool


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
