from dataclasses import dataclass
from typing import Protocol

from health_qa.domain.literature import Passage


@dataclass(frozen=True)
class FAQEntry:
    question: str
    answer: str
    aliases: tuple[str, ...]
    keywords: tuple[str, ...]
    scope: str
    passage: Passage


class FAQSearch(Protocol):
    # 定义 FAQ 检索契约。接收问题与关键词，返回符合条件的 FAQ 条目。
    def search(self, query: str, keywords: list[str]) -> list[FAQEntry]: ...


class FAQUnavailable(RuntimeError):
    pass
