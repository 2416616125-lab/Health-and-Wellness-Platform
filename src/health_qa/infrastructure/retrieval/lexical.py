import re
import sqlite3
import unicodedata
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from health_qa.domain.literature import LiteratureSearchUnavailable, Passage, PassageMatch


SCHEMA = "CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED, source UNINDEXED, page UNINDEXED, text UNINDEXED, terms)"
WORDS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")


# 生成供 BM25 索引使用的词元，连续中文可切成相邻双字片段。
def _tokens(text: str):
    for word in WORDS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if word.isascii() or len(word) == 1:
            yield word
        else:
            for index in range(len(word) - 1):
                yield word[index:index + 2]


class SQLiteLiteratureSearch:
    # 设置 BM25 索引路径，并初始化上一次检索的状态。
    def __init__(self, path: Path):
        self.path = path.resolve()
        self._last_status = "not_checked"

    # 结合索引文件及过期标记判断能否使用，返回状态字符串。
    @property
    def health_status(self) -> str:
        return self._last_status if self.path.is_file() and not self.stale_marker.exists() else "unavailable"

    # 根据索引路径计算对应的 .stale 标记路径。
    @property
    def stale_marker(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".stale")

    # 写入过期标记，使旧 BM25 索引在重建前报告不可用。
    def mark_stale(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stale_marker.touch()

    # 从原文迭代器建立新的 BM25 索引，替换旧文件后返回写入片段数。
    def rebuild(self, passages: Iterable[Passage]) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".literature-fts-", dir=self.path.parent) as folder:
            temporary = Path(folder) / "index.sqlite3"
            with closing(sqlite3.connect(temporary)) as connection, connection:
                connection.execute(SCHEMA)
                cursor = connection.executemany(
                    "INSERT INTO passages (id, source, page, text, terms) VALUES (?, ?, ?, ?, ?)",
                    ((p.id, p.source, p.page, p.text, " ".join(_tokens(f"{p.source} {p.text}"))) for p in passages),
                )
                count = cursor.rowcount
            temporary.replace(self.path)
        self.stale_marker.unlink(missing_ok=True)
        return count

    # 查询索引中每份资料的片段数，返回文件名到计数的映射。
    def source_counts(self) -> dict[str, int]:
        try:
            if self.stale_marker.exists():
                raise LiteratureSearchUnavailable("Keyword index needs rebuilding")
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
                return dict(connection.execute("SELECT source, COUNT(*) FROM passages GROUP BY source"))
        except sqlite3.Error as error:
            raise LiteratureSearchUnavailable("Keyword index unavailable") from error

    # 将问题词元转成词法查询，返回匹配片段及排序分数，可排除停用来源。
    def search(
        self, question: str, limit: int, *, excluded_sources: tuple[str, ...] = (),
    ) -> list[PassageMatch]:
        tokens = list(dict.fromkeys(_tokens(question)))[:280]
        if not tokens:
            return []
        expression = " OR ".join(f'"{token}"' for token in tokens)
        filter_clause = ""
        if excluded_sources:
            placeholders = ", ".join("?" for _ in excluded_sources)
            filter_clause = f" AND source NOT IN ({placeholders})"
        try:
            if self.stale_marker.exists():
                raise LiteratureSearchUnavailable("Keyword index needs rebuilding")
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
                rows = connection.execute(
                    f"""SELECT id, source, page, text, bm25(passages) AS cost
                        FROM passages WHERE passages MATCH ?{filter_clause} ORDER BY cost, id LIMIT ?""",
                    (expression, *excluded_sources, limit),
                ).fetchall()
        except sqlite3.Error as error:
            self._last_status = "unavailable"
            raise LiteratureSearchUnavailable("Keyword index unavailable") from error
        self._last_status = "ready"
        return [PassageMatch(Passage(passage_id, source, page, text), -cost)
                for passage_id, source, page, text, cost in rows]
