import logging
from collections.abc import Callable
from time import perf_counter

from health_qa.application.hybrid_retrieval import HybridLiteratureSearch
from health_qa.config import Settings
from health_qa.infrastructure.retrieval.lexical import SQLiteLiteratureSearch
from health_qa.infrastructure.retrieval.local_search import LocalLiteratureSearch
from health_qa.infrastructure.retrieval.reranker import LocalCrossEncoder


logger = logging.getLogger(__name__)


# 根据本地索引、模型路径和融合权重创建多路文献检索服务，返回可复用的对象。
def create_local_hybrid(
    settings: Settings, dense: LocalLiteratureSearch, *,
    disabled_sources: Callable[[], tuple[str, ...]] | None = None,
) -> HybridLiteratureSearch:
    return HybridLiteratureSearch(
        dense, SQLiteLiteratureSearch(settings.literature_lexical_path), LocalCrossEncoder(settings.literature_reranker_path),
        weights=(settings.literature_dense_weight, settings.literature_lexical_weight),
        per_route=settings.literature_candidates_per_route, rerank_pool=settings.literature_rerank_pool,
        disabled_sources=disabled_sources,
    )


# 用预热查询尝试提前加载本地检索资源，无返回值。
def prewarm_local_hybrid(hybrid: HybridLiteratureSearch) -> None:
    started = perf_counter()
    try:
        result = hybrid.retrieve("健康研究的文献与方法", limit=1)
    except Exception as error:
        logger.warning("Local literature prewarm failed (%s)", type(error).__name__)
        return
    if result.degraded or not result.matches:
        logger.warning("Local literature prewarm incomplete (%s)", ", ".join(result.degraded) or "no passages")
    else:
        logger.info("Local literature prewarm completed in %.2f seconds", perf_counter() - started)
