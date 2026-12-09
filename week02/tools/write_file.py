"""write_file 工具：在沙箱目录内写入文本文件（敏感操作）。"""

from langchain_core.tools import tool

from .sandbox import SANDBOX_DIR, resolve_sandbox_path

MAX_CONTENT_CHARS = 5000


@tool
def write_file(path: str, content: str) -> str:
    """在沙箱目录内写入文本文件（执行前需要人工确认）。

    Args:
        path: 相对沙箱目录的路径，例如 notes/demo.txt。
        content: 要写入的文本内容，最多 5000 个字符。
    """
    if len(content) > MAX_CONTENT_CHARS:
        raise ValueError(f"内容过长：{len(content)} 字符，最多 {MAX_CONTENT_CHARS} 字符")

    target = resolve_sandbox_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"已写入 {target.relative_to(SANDBOX_DIR)}（{len(content)} 字符）"
