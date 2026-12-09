"""get_current_time 工具：查询指定时区的当前日期和时间。"""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool


@tool
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """查询指定时区的当前日期和时间。

    Args:
        timezone: IANA 时区名，例如 Asia/Shanghai、UTC、America/New_York，默认 Asia/Shanghai。
    """
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        return f"未知时区：{timezone}，请使用 IANA 时区名，例如 Asia/Shanghai。"

    now = datetime.now(tz)
    return f"{now:%Y-%m-%d %H:%M:%S} {tz.key} (UTC{now:%z})"
