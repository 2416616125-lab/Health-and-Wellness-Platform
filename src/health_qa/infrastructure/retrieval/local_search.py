import logging
from collections.abc import Callable
from contextlib import closing, nullcontext
from itertools import chain
from pathlib import Path
from threading import Lock

from health_qa.application.literature import LiteratureRetrieval
from health_qa.domain.literature import LiteratureSearchUnavailable, PassageMatch
from health_qa.infrastructure.retrieval.lexical import SQLiteLiteratureSearch


logger = logging.getLogger(__name__)


class LocalLiteratureSearch:
    # 设置向量模型和 Milvus Lite 路径，准备惰性打开索引的状态。
    def __init__(
        self, model_path: Path, database_path: Path, *,
        disabled_sources: Callable[[], tuple[str, ...]] | None = None,
    ):
        self.model_path = model_path
        self.database_path = database_path
        self.disabled_sources = disabled_sources
        self._lock = Lock()
        self._retrieval = None
        self._last_search_status = "not_checked"

    # 根据本地文件和上次检索情况返回向量检索状态。
    @property
    def health_status(self) -> str:
        try:
            if not self.database_path.exists() or not self.model_path.is_dir():
                return "unavailable"
        except OSError:
            return "unavailable"
        return self._last_search_status

    # 打开本地向量检索后按问题查片段，返回分数与原文，故障转成检索不可用异常。
    def search(
        self, question: str, limit: int = 3, *, excluded_sources: tuple[str, ...] | None = None,
    ) -> list[PassageMatch]:
        with self._lock:
            try:
                if not self.database_path.exists():
                    raise FileNotFoundError("Vector index unavailable")
                if excluded_sources is None and self.disabled_sources is not None:
                    excluded_sources = self.disabled_sources()
                results = self._open().search(question, limit, excluded_sources=excluded_sources or ())
            except Exception as error:
                # Model and database libraries raise different errors at this boundary.
                self._last_search_status = "unavailable"
                logger.warning("Local literature search failed (%s)", type(error).__name__)
                raise LiteratureSearchUnavailable from error
            self._last_search_status = "ready"
            return results

    # 按需加载编码模型并打开 Milvus Lite，返回可复用的文献检索器。
    def _open(self) -> LiteratureRetrieval:
        if self._retrieval is None:
            from health_qa.infrastructure.retrieval.embeddings import BgeM3Embedder
            from health_qa.infrastructure.retrieval.milvus import MilvusLiteratureIndex

            embedder = BgeM3Embedder(self.model_path.resolve())
            self._retrieval = LiteratureRetrieval(embedder, MilvusLiteratureIndex(self.database_path.resolve()))
        return self._retrieval

    # 提取 PDF，给尚未入库的片段添加向量并重建 BM25，返回新增向量数和词法片段数。
    def maintain_index(self, lexical_path: Path, pdf: Path) -> dict[str, int]:
        from health_qa.infrastructure.retrieval.pdf import read_pdf

        passages = read_pdf(pdf)
        if not passages:
            raise ValueError("No extractable PDF text")
        lexical = SQLiteLiteratureSearch(lexical_path)
        with self._lock:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            retrieval = self._open()
            indexed = 0
            known = retrieval.index.existing_ids([passage.id for passage in passages])
            pending = [passage for passage in passages if passage.id not in known]
            if pending:
                lexical.mark_stale()
                indexed = retrieval.index_passages(pending)
            return {"indexed": indexed, "lexical": self._rebuild_lexical(lexical, retrieval.index)}

    # 从已有向量存储读取原文来重建词法索引，返回写入的 BM25 片段数。
    def rebuild_lexical(self, lexical_path: Path) -> dict[str, int]:
        from health_qa.infrastructure.retrieval.milvus import MilvusLiteratureIndex

        with self._lock:
            if not self.database_path.exists():
                raise FileNotFoundError("Vector index unavailable")
            index_context = (nullcontext(self._retrieval.index) if self._retrieval is not None
                             else closing(MilvusLiteratureIndex(self.database_path.resolve())))
            with index_context as index:
                return {"lexical": self._rebuild_lexical(SQLiteLiteratureSearch(lexical_path), index)}

    # 取出可用原文并交给词法索引重建，返回片段数。没有原文时抛异常。
    @staticmethod
    def _rebuild_lexical(lexical, index) -> int:
        with closing(index.iter_passages()) as available:
            first = next(available, None)
            if first is None:
                raise ValueError("No passages in the vector index")
            return lexical.rebuild(chain([first], available))

    # 释放已打开的向量索引并清空检索对象，无返回值。
    def close(self) -> None:
        with self._lock:
            if self._retrieval is not None:
                self._retrieval.index.close()
                self._retrieval = None
