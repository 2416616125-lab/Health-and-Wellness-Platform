import hashlib
import json
import re
import sqlite3
import unicodedata
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from health_qa.domain.document_catalog import CatalogUnavailable
from health_qa.domain.faq import FAQEntry, FAQUnavailable
from health_qa.domain.literature import Passage


SCHEMA = """CREATE TABLE IF NOT EXISTS faq (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'published', 'disabled', 'stale')),
    entry TEXT NOT NULL
)"""
VERSIONS = "CREATE TABLE IF NOT EXISTS faq_versions (source TEXT PRIMARY KEY, version TEXT NOT NULL)"


# 统一全半角与大小写并清除分隔字符，返回常见问答比对用的文本。
def _normalized(text: str) -> str:
    return "".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


# 将存储的 JSON 恢复成含原文片段的 FAQ 条目。
def _entry(data: str) -> FAQEntry:
    fields = json.loads(data)
    fields["passage"] = Passage(**fields["passage"])
    fields["aliases"] = tuple(fields["aliases"])
    fields["keywords"] = tuple(fields["keywords"])
    return FAQEntry(**fields)


# 根据条目状态和内容计算版本串，状态或文字发生变化时版本也变化。
def _revision(status: str, data: str) -> str:
    return hashlib.sha256((status + "\0" + data).encode()).hexdigest()


# 用来源、文件版本和规范化后的问题计算条目的稳定标识。
def _entry_id(source: str, version: str, question: str) -> str:
    identity = "\0".join((source, version, _normalized(question)))
    return hashlib.sha256(identity.encode()).hexdigest()


# 根据字符片段重叠估计相似度，返回介于零到一之间的分数。
def _similarity(query: str, question: str) -> float:
    if not query or not question:
        return 0.0
    if query == question:
        return 1.0
    left = {query[index:index + 2] for index in range(len(query) - 1)}
    right = {question[index:index + 2] for index in range(len(question) - 1)}
    return 2 * len(left & right) / (len(left) + len(right)) if left or right else 0.0


class SQLiteFAQ:
    # 设置 FAQ 的数据库路径和用于取得停用资料名单的回调。
    def __init__(self, path: Path, *, disabled_sources: Callable[[], tuple[str, ...]] | None = None):
        self.path = path.resolve()
        self.disabled_sources = disabled_sources

    # 从已发布条目中检索与问句和关键词匹配的内容，最多返回三条并排除停用资料。
    def search(self, query: str, keywords: list[str]) -> list[FAQEntry]:
        if not self.path.exists():
            return []
        normalized = _normalized(query)
        terms = {_normalized(word) for word in keywords if len(_normalized(word)) >= 2}
        matches = []
        try:
            disabled = set(self.disabled_sources()) if self.disabled_sources is not None else set()
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
                for source, stored in connection.execute("SELECT source, entry FROM faq WHERE status='published'"):
                    if source in disabled:
                        continue
                    entry = _entry(stored)
                    lexical = max(_similarity(normalized, _normalized(q)) for q in (entry.question, *entry.aliases))
                    tags = {_normalized(tag) for tag in entry.keywords if len(_normalized(tag)) >= 2}
                    overlap = {tag for tag in tags if tag in normalized or tag in terms}
                    if lexical >= 0.38 or len(overlap) >= 2:
                        matches.append((min(1, lexical + 0.1 * len(overlap)), entry))
        except (CatalogUnavailable, sqlite3.Error, ValueError) as error:
            raise FAQUnavailable from error
        matches.sort(key=lambda item: (-item[0], item[1].question))
        return [entry for _, entry in matches[:3]]

    # 将来自同一 PDF 版本的候选存为待审核条目，返回实际新增数量。
    def import_drafts(self, source: str, version: str, entries: list[FAQEntry]) -> int:
        if not entries:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.execute(SCHEMA)
            connection.execute(VERSIONS)
            connection.execute("BEGIN IMMEDIATE")
            active = connection.execute("SELECT version FROM faq_versions WHERE source=?", (source,)).fetchone()
            if active and active[0] != version and connection.execute(
                "SELECT 1 FROM faq WHERE source=? AND version=? LIMIT 1", (source, version),
            ).fetchone() is not None:
                raise ValueError("该文档版本已过期。")
            connection.execute(
                """INSERT INTO faq_versions VALUES (?, ?)
                   ON CONFLICT(source) DO UPDATE SET version=excluded.version""",
                (source, version),
            )
            connection.execute(
                "UPDATE faq SET status='stale' WHERE source=? AND version<>? AND status IN ('pending','published')",
                (source, version),
            )
            added = 0
            for entry in entries:
                added += connection.execute(
                    "INSERT OR IGNORE INTO faq VALUES (?, ?, ?, 'pending', ?)",
                    (_entry_id(source, version, entry.question), source, version,
                     json.dumps(asdict(entry), ensure_ascii=False)),
                ).rowcount
        return added

    # 核对条目身份、来源和版本后更新草稿，并改回待审核状态。返回是否成功。
    def revise(self, entry_id: str, source: str, version: str, entry: FAQEntry, *, revision: str | None = None) -> bool:
        if entry_id != _entry_id(source, version, entry.question) or not self.path.is_file():
            return False
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            if revision is not None and not self._matches_revision(connection, entry_id, revision):
                return False
            return connection.execute(
                "UPDATE faq SET entry=?, status='pending' WHERE id=? AND status IN ('pending','published')",
                (json.dumps(asdict(entry), ensure_ascii=False), entry_id),
            ).rowcount == 1

    # 返回数据库中各状态的 FAQ 详情，可附带编辑用版本号。
    def list_entries(self, *, include_revision: bool = False) -> list[dict]:
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
            return [
                {"id": entry_id, "source": source, "version": version, "status": status, **json.loads(entry),
                 **({"revision": _revision(status, entry)} if include_revision else {})}
                for entry_id, source, version, status, entry in connection.execute(
                    "SELECT id, source, version, status, entry FROM faq ORDER BY source, id"
                )
            ]

    # 按资料及条目状态统计数量，返回嵌套字典。
    def source_counts(self) -> dict[str, dict[str, int]]:
        if not self.path.is_file():
            return {}
        counts: dict[str, dict[str, int]] = {}
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
            for source, status, count in connection.execute("SELECT source, status, COUNT(*) FROM faq GROUP BY source, status"):
                counts.setdefault(source, {})[status] = count
        return counts

    # 读取指定条目的当前内容和状态，返回其版本是否等于给定值。
    def _matches_revision(self, connection, entry_id, revision):
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT status, entry FROM faq WHERE id=?", (entry_id,)).fetchone()
        return row is not None and _revision(*row) == revision

    # 在版本和状态允许时发布或停用指定条目，返回是否更新成功。
    def change_status(self, entry_id: str, status: str, *, revision: str | None = None) -> bool:
        if status not in {"published", "disabled"} or not self.path.is_file():
            return False
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            if revision is not None and not self._matches_revision(connection, entry_id, revision):
                return False
            return connection.execute(
                """UPDATE faq SET status=? WHERE id=?
                   AND (status='pending' OR (?='disabled' AND status='published'))""",
                (status, entry_id, status),
            ).rowcount == 1
