import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from health_qa.domain.document_catalog import CatalogConflict, CatalogDocument, CatalogUnavailable
from health_qa.infrastructure.operations import audit


SCHEMA = """CREATE TABLE IF NOT EXISTS documents (
    filename TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    source TEXT NOT NULL,
    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
    revision INTEGER NOT NULL
)"""


class SQLiteDocumentCatalog:
    # 保存目录数据库路径和实际 PDF 存放路径。
    def __init__(self, database: Path, directory: Path):
        self.database = database.resolve()
        self.directory = directory.resolve()

    # 为资料显示信息和启停状态创建数据库表，数据库故障时抛目录不可用异常。
    def initialize(self) -> None:
        try:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.database, timeout=2)) as connection, connection:
                connection.execute(SCHEMA)
        except (OSError, sqlite3.Error) as error:
            raise CatalogUnavailable from error

    # 返回目录下普通 PDF 文件名的排序列表，目录不存在时返回空列表。
    def _filenames(self) -> list[str]:
        try:
            return sorted(file.name for file in self.directory.iterdir()
                          if file.suffix.lower() == ".pdf" and not file.is_symlink() and file.is_file())
        except FileNotFoundError:
            return []
        except OSError as error:
            raise CatalogUnavailable from error

    # 用实际 PDF 文件和已保存的元数据组成目录列表，缺元数据时生成默认显示项。
    def list_documents(self) -> list[CatalogDocument]:
        try:
            with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
                saved = {
                    filename: CatalogDocument(filename, title, category, source, bool(enabled), revision)
                    for filename, title, category, source, enabled, revision in
                    connection.execute("SELECT filename, title, category, source, enabled, revision FROM documents")
                }
        except sqlite3.Error as error:
            raise CatalogUnavailable from error
        return [saved.get(filename) or CatalogDocument(filename, Path(filename).stem) for filename in self._filenames()]

    # 返回停用资料的文件名元组，供文献和 FAQ 检索过滤。
    def disabled_sources(self) -> tuple[str, ...]:
        try:
            with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
                return tuple(filename for (filename,) in connection.execute(
                    "SELECT filename FROM documents WHERE enabled = 0 ORDER BY filename",
                ))
        except sqlite3.Error as error:
            raise CatalogUnavailable from error

    # 更新某个文件的名称、分类、来源和咨询使用状态，返回最新目录条目。
    def save(self, document: CatalogDocument, *, actor: str | None = None) -> CatalogDocument:
        return self._update(document.filename, document.revision, actor, title=document.title,
                            category=document.category, source=document.source, enabled=document.enabled)

    # 按当前版本修改文件的启用状态，返回最新条目。
    def set_enabled(self, filename: str, revision: int, enabled: bool, *, actor: str) -> CatalogDocument:
        return self._update(filename, revision, actor, enabled=enabled)

    # 验证文件存在及提交版本，保存字段和操作人后返回目录条目。修改冲突时抛异常。
    def _update(self, filename: str, revision: int, actor: str | None, **fields) -> CatalogDocument:
        if filename not in self._filenames():
            raise FileNotFoundError
        try:
            with closing(sqlite3.connect(self.database, timeout=2)) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT title, category, source, enabled, revision FROM documents WHERE filename = ?",
                    (filename,),
                ).fetchone()
                previous = (CatalogDocument(filename, *row[:3], bool(row[3]), row[4]) if row
                            else CatalogDocument(filename, Path(filename).stem))
                if revision != previous.revision:
                    raise CatalogConflict
                changes = {field: {"before": getattr(previous, field), "after": value}
                           for field, value in fields.items()
                           if getattr(previous, field) != value}
                if not changes:
                    return previous
                saved = replace(previous, revision=revision + 1, **fields)
                connection.execute(
                    """INSERT INTO documents (filename, title, category, source, enabled, revision)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT (filename) DO UPDATE SET
                       title = excluded.title, category = excluded.category, source = excluded.source,
                       enabled = excluded.enabled, revision = excluded.revision""",
                    (saved.filename, saved.title, saved.category, saved.source, saved.enabled, saved.revision),
                )
                if actor is not None:
                    audit(connection, actor, "document", saved.filename, changes)
        except sqlite3.Error as error:
            raise CatalogUnavailable from error
        return saved
