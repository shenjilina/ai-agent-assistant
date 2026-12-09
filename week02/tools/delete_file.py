"""delete_file 工具：删除沙箱目录内的文件（敏感操作）。"""

from langchain_core.tools import tool

from .sandbox import SANDBOX_DIR, resolve_sandbox_path


@tool
def delete_file(path: str) -> str:
    """删除沙箱目录内的文件（执行前需要人工确认）。

    Args:
        path: 相对沙箱目录的文件路径，例如 notes/demo.txt。
    """
    target = resolve_sandbox_path(path)
    if not target.exists():
        raise FileNotFoundError(f"文件不存在：{path}")
    if target.is_dir():
        raise IsADirectoryError(f"拒绝删除目录：{path}，只允许删除文件")

    target.unlink()
    return f"已删除 {target.relative_to(SANDBOX_DIR)}"
