"""结构化输出模型。"""

from typing import Literal

from pydantic import BaseModel, Field


class AnswerSummary(BaseModel):
    """对一段回答的结构化提炼。"""

    topic: str = Field(description="问题主题")
    key_points: list[str] = Field(description="核心要点，3 到 5 条，每条一句话")
    difficulty: Literal["入门", "进阶", "高级"] = Field(description="内容难度")
