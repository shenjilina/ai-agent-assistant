"""模型与会话封装：多轮对话、角色切换、流式输出、结构化提取。"""

import warnings
from collections.abc import Iterator
from typing import Any

from config import Settings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from prompts import DEFAULT_ROLE, EXTRACT_TEMPLATE, SYSTEM_TEMPLATE
from pydantic import BaseModel, SecretStr


class EmptyContentError(ValueError):
    """没有可供提取的内容。"""


def _text_of(content: Any) -> str:
    """兼容 str 与内容块列表两种 chunk.content 形态。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


class TutorSession:
    """一个可持续多轮对话的辅导会话。"""

    def __init__(self, settings: Settings) -> None:
        self._model = ChatOpenAI(
            model=settings.model_name,
            base_url=settings.base_url,
            api_key=SecretStr(settings.api_key),
            temperature=settings.temperature,
            streaming=True,
            timeout=60,
            max_retries=2,
        )
        self._max_history = settings.max_history
        self.role = DEFAULT_ROLE
        self.history: list[BaseMessage] = []
        self.last_answer = ""

    def switch_role(self, role: str) -> None:
        self.role = role

    def clear(self) -> None:
        self.history.clear()
        self.last_answer = ""

    def _messages(self, question: str) -> list[BaseMessage]:
        return [
            SystemMessage(content=SYSTEM_TEMPLATE.format(role=self.role)),
            *self.history,
            HumanMessage(content=question),
        ]

    def stream_reply(self, question: str) -> Iterator[str]:
        """逐 token 产出回答，结束后写入历史。"""
        pieces: list[str] = []
        for chunk in self._model.stream(self._messages(question)):
            text = _text_of(chunk.content)
            if text:
                pieces.append(text)
                yield text

        answer = "".join(pieces)
        if not answer:
            return

        self.history.extend([HumanMessage(content=question), AIMessage(content=answer)])
        self.last_answer = answer
        if len(self.history) > self._max_history:
            self.history = self.history[-self._max_history :]

    def extract(self, schema: type[BaseModel], text: str | None = None) -> BaseModel:
        """把文本（缺省为上一个回答）提取为结构化对象。"""
        source = (text or self.last_answer).strip()
        if not source:
            raise EmptyContentError("没有可提取的内容，请先提问，或使用 /extract <文本>")

        structured = self._model.with_structured_output(schema)
        # LangChain 1.x + Pydantic 2.12 在结构化输出序列化时会打出无害警告，这里局部屏蔽
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")
            return structured.invoke(
                [
                    SystemMessage(content="你是信息提取助手，只输出结构化结果。"),
                    HumanMessage(content=str(EXTRACT_TEMPLATE.format(content=source))),
                ]
            )
