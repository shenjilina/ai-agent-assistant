"""配置加载与校验。"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# .env 位于 ai-tutor 的上一级（项目根目录）
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_FILE)
load_dotenv()


class ConfigError(RuntimeError):
    """环境变量缺失或取值非法。"""


@dataclass(frozen=True)
class Settings:
    model_name: str
    api_key: str
    base_url: str | None
    temperature: float
    max_history: int


def _get_float(name: str, default: str) -> float:
    raw = os.getenv(name, default).strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是数字，当前值：{raw!r}") from exc


def _get_int(name: str, default: str) -> int:
    raw = os.getenv(name, default).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是整数，当前值：{raw!r}") from exc


def load_settings() -> Settings:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model_name = os.getenv("MODEL_NAME", "").strip()
    if not api_key:
        raise ConfigError("缺少 OPENAI_API_KEY，请在根目录 .env 中配置")
    if not model_name:
        raise ConfigError("缺少 MODEL_NAME，请在根目录 .env 中配置")

    # 历史条数按「一问一答」成对保留，避免截断后丢失配对
    max_history = max(2, _get_int("MAX_HISTORY", "20") // 2 * 2)

    return Settings(
        model_name=model_name,
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
        temperature=_get_float("TEMPERATURE", "0"),
        max_history=max_history,
    )
