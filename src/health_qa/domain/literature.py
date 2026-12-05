from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Passage:
    id: str
    source: str
    page: int | None
    text: str
    url: str | None = None


@dataclass(frozen=True)
class PassageMatch:
    passage: Passage
    score: float | None
    fusion_score: float | None = None
    rerank_score: float | None = None


class LiteratureIndex(Protocol):
    # 约定按片段 ID 新增或更新索引，向量要与原文片段一一对应，无返回值。
    def upsert(self, passages: list[Passage], vectors: list[list[float]]) -> None: ...

    # 约定按查询向量查索引，返回不超过 limit 的匹配项，可排除指定来源。
    def search(
        self, vector: list[float], limit: int, *, excluded_sources: tuple[str, ...] = (),
    ) -> list[PassageMatch]: ...

    # 约定释放已打开的索引资源。
    def close(self) -> None: ...


class TextEmbedder(Protocol):
    # 约定把多条文本编码成同顺序的向量列表。
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class LiteratureSearch(Protocol):
    # 约定按自然语言问题返回匹配的文献片段。
    def search(self, question: str) -> list[PassageMatch]: ...


class LiteratureSearchUnavailable(RuntimeError):
    pass


class LiteratureSummarizer(Protocol):
    # 约定用提供的原文回答问题，返回总结文字，证据不足时返回 None。
    def summarize(self, question: str, sources: list[PassageMatch]) -> str | None: ...


class LiteratureSummaryUnavailable(RuntimeError):
    pass
