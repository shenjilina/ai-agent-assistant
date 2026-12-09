"""敏感文件工具共用的沙箱目录与路径校验。"""

from pathlib import Path

# 所有文件操作的根目录，任何 ../ 越界都会被拒绝
SANDBOX_DIR = (Path(__file__).resolve().parent.parent / "sandbox").resolve()


def resolve_sandbox_path(path: str) -> Path:
    """把相对路径解析到沙箱目录内，阻止越界访问。"""
    target = (SANDBOX_DIR / path).resolve()
    if not target.is_relative_to(SANDBOX_DIR):
        raise ValueError(f"路径越界：{path} 必须位于沙箱目录内")
    return target
