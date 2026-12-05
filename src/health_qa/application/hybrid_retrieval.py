import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isfinite
from time import perf_counter
from typing import Literal, Protocol

from health_qa.domain.document_catalog import CatalogUnavailable
from health_qa.domain.literature import LiteratureSearchUnavailable, Passage, PassageMatch


logger = logging.getLogger(__name__)
EvidenceFocus = Literal["overview", "detail", "mixed"]
ABSTRACT_HEADING = re.compile(r"【摘\s*要】|\[摘\s*要\]|摘\s*要[：:【]|\babstract\s*[:：]", re.I)


class CandidateSearch(Protocol):
    # 检索器契约，接收问题、数量上限和排除名单，返回已排序的文献匹配结果。
    def search(
        self, question: str, limit: int, *, excluded_sources: tuple[str, ...] = (),
    ) -> list[PassageMatch]: ...


class PassageReranker(Protocol):
    # 重排器契约，为每个输入片段返回一个分数，分数与输入顺序一一对应。
    def score(self, question: str, passages: list[Passage]) -> list[float]: ...


class RerankUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class HybridResult:
    matches: list[PassageMatch]
    dense: list[PassageMatch]
    lexical: list[PassageMatch]
    fused: list[PassageMatch]
    degraded: tuple[str, ...]
    elapsed: dict[str, float]


# 对两路排名按权重融合并去重，返回附有融合分数的文献列表。
def weighted_rrf(
    dense: list[PassageMatch], lexical: list[PassageMatch], weights: tuple[float, float], k: int = 60,
) -> list[PassageMatch]:
    scores: dict[str, float] = {}
    by_id: dict[str, PassageMatch] = {}
    for route, weight, is_dense in zip((dense, lexical), weights, (True, False), strict=True):
        seen = set()
        for rank, match in enumerate(route, start=1):
            passage_id = match.passage.id
            if passage_id in seen:
                continue
            seen.add(passage_id)
            scores[passage_id] = scores.get(passage_id, 0.0) + weight / (k + rank)
            by_id.setdefault(passage_id, match if is_dense else replace(match, score=None))
    order = sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))
    return [replace(by_id[item], fusion_score=scores[item]) for item in order]


# 用文本标题判断片段是否有摘要特征，返回布尔值。
def is_abstract(passage: Passage) -> bool:
    return bool(ABSTRACT_HEADING.search(passage.text))


# 为概览问题优先挑选摘要等合适证据，返回不超过上限的片段。
def _overview_matches(ranked: list[PassageMatch], limit: int) -> list[PassageMatch]:
    selected = ranked[:limit]
    if limit < 3 or len(ranked) <= limit:
        return selected
    lead_source = ranked[0].passage.source
    for rank, match in enumerate(ranked):
        if match.passage.source == lead_source and is_abstract(match.passage):
            if rank >= limit:
                selected[-1] = match
            break
    return selected


class HybridLiteratureSearch:
    # 注入向量和词法检索器、重排器及权重和候选规模。
    def __init__(
        self, dense: CandidateSearch, lexical: CandidateSearch, reranker: PassageReranker,
        *, weights: tuple[float, float] = (0.5, 0.5), per_route: int = 20, rerank_pool: int = 12,
        disabled_sources: Callable[[], tuple[str, ...]] | None = None,
    ):
        self.dense = dense
        self.lexical = lexical
        self.reranker = reranker
        self.weights = weights
        self.per_route = per_route
        self.rerank_pool = rerank_pool
        self.disabled_sources = disabled_sources

    # 执行向量及词法检索、加权融合和重排，返回最终证据、各阶段候选、降级标记和耗时。
    def retrieve(
        self, question: str, keywords: list[str] | None = None, *, limit: int = 3,
        evidence_focus: EvidenceFocus = "detail",
    ) -> HybridResult:
        if limit < 1 or limit > self.rerank_pool:
            raise ValueError("最终证据数量须在重排候选范围内。")
        expanded = " ".join([question, *(keyword for keyword in keywords or () if keyword not in question)])
        try:
            filters = {"excluded_sources": self.disabled_sources()} if self.disabled_sources is not None else {}
        except CatalogUnavailable as error:
            raise LiteratureSearchUnavailable("Document catalog unavailable") from error
        degraded = []
        elapsed = {}
        routes = []
        # 向量路线按语义找内容。BM25 路线用问题和补充关键词找词面命中。
        for name, retriever, query in (("dense", self.dense, question), ("lexical", self.lexical, expanded)):
            started = perf_counter()
            try:
                routes.append(retriever.search(query, self.per_route, **filters))
            except LiteratureSearchUnavailable:
                degraded.append(name)
                routes.append([])
            elapsed[name] = perf_counter() - started
        dense, lexical = routes
        if len(degraded) == 2:
            raise LiteratureSearchUnavailable("Both document retrievers are unavailable")

        # 两路分数的含义不同，先用各自排名做加权融合，再交给重排模型比较小批候选。
        started = perf_counter()
        fused = weighted_rrf(dense, lexical, self.weights)[:self.rerank_pool]
        elapsed["fusion"] = perf_counter() - started
        ranked = fused
        if fused:
            started = perf_counter()
            try:
                scores = self.reranker.score(expanded, [item.passage for item in fused])
                if len(scores) != len(fused) or not all(isfinite(score) for score in scores):
                    raise RerankUnavailable("Invalid scores")
                ranked = sorted(
                    (replace(item, rerank_score=score) for item, score in zip(fused, scores, strict=True)),
                    key=lambda item: item.rerank_score, reverse=True,
                )
            except RerankUnavailable:
                # 重排服务出错时，ranked 仍是上一步的融合结果。
                degraded.append("rerank")
            elapsed["rerank"] = perf_counter() - started

        if degraded:
            logger.warning("Literature retrieval degraded (%s)", ", ".join(degraded))
        matches = ranked[:limit]
        if not degraded and evidence_focus == "overview":
            matches = _overview_matches(ranked, limit)
        elif not degraded and evidence_focus == "detail" and limit == 3 and len(ranked) > limit and lexical:
            keyword_lead = lexical[0].passage
            if keyword_lead.source == ranked[0].passage.source:
                for item in ranked[limit:]:
                    if item.passage.id == keyword_lead.id:
                        matches[-1] = item
                        break
        return HybridResult(matches, dense, lexical, fused, tuple(degraded), elapsed)
