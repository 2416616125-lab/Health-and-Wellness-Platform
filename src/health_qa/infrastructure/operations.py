import json
import logging
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS operation_history (
    id INTEGER PRIMARY KEY, time TEXT NOT NULL, actor TEXT NOT NULL,
    action TEXT NOT NULL, target TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS business_settings (
    id INTEGER PRIMARY KEY CHECK(id = 1), revision INTEGER NOT NULL, settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS incidents (
    code TEXT PRIMARY KEY, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
    count INTEGER NOT NULL, status TEXT NOT NULL, owner TEXT NOT NULL, note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS maintenance_jobs (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, target TEXT NOT NULL, actor TEXT NOT NULL,
    started_at TEXT NOT NULL, finished_at TEXT, state TEXT NOT NULL, result TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_maintenance_job ON maintenance_jobs ((1)) WHERE state = 'running';
"""
DEFAULT_SETTINGS = {
    "notice": "",
    "health_examples": ["怎样养成规律的睡眠习惯？", "高血压有哪些症状？", "高血压患者的睡眠质量是怎样评估的？",
                        "最近总感觉身体不舒服，应该注意什么？"],
    "product_examples": ["高原安牌维生素C颗粒有哪些成分？", "食健备G202551000164有哪些成分？"],
}
INCIDENTS = {
    "qa_unavailable": "咨询请求返回服务不可用",
    "neo4j": "知识图谱不可用", "milvus_lite": "向量检索不可用",
    "bm25": "词法检索不可用", "reranker": "重排服务不可用",
    "deepseek": "模型服务不可用", "cache": "问答缓存异常",
    "redis": "Redis 短期记忆不可用",
    "maintenance_job": "维护任务执行失败",
}


class OperationsConflict(RuntimeError):
    pass


# 尝试记录异常计数。未配置存储或写入失败时不阻断原请求。
def note_occurrence(operations, code):
    if operations is not None:
        try:
            operations.occurrence(code)
        except sqlite3.Error:
            logging.getLogger(__name__).warning("Workbench event write failed")


# 返回精确到秒的 UTC 时间字符串。
def timestamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


# 在传入的事务连接中保存操作人、动作、目标和详细信息，不返回业务数据。
def audit(connection, actor, action, target, detail):
    connection.execute(
        "INSERT INTO operation_history (time, actor, action, target, detail) VALUES (?, ?, ?, ?, ?)",
        (timestamp(), actor, action, target, json.dumps(detail, ensure_ascii=False)),
    )


# 在当前事务记录某种异常的新发生时间并累计次数，无返回值。
def _record_occurrence(connection, code):
    now = timestamp()
    connection.execute(
        """INSERT INTO incidents VALUES (?, ?, ?, 1, 'open', '', '')
           ON CONFLICT(code) DO UPDATE SET last_seen=excluded.last_seen,count=count+1,
           owner=CASE WHEN status='resolved' THEN '' ELSE owner END,
           note=CASE WHEN status='resolved' THEN '' ELSE note END,
           status=CASE WHEN status='resolved' THEN 'open' ELSE status END""",
        (code, now, now),
    )


class SQLiteOperations:
    # 保存工作台运维记录的 SQLite 文件路径。
    def __init__(self, path: Path):
        self.path = path.resolve()

    # 提供可提交或回滚的 SQLite 连接，退出上下文时关闭连接。
    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=3)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    # 建立运维配置、操作日志、事件及任务所需的数据库结构。
    def initialize(self):
        with self.connection() as connection:
            connection.executescript(SCHEMA)
            connection.execute(
                "UPDATE maintenance_jobs SET state='interrupted', finished_at=? WHERE state='running'",
                (timestamp(),),
            )

    # 返回咨询配置和当前 revision。尚未保存配置时返回默认值。
    def settings(self):
        with self.connection() as connection:
            row = connection.execute("SELECT revision, settings FROM business_settings WHERE id=1").fetchone()
        return {"revision": row["revision"], **json.loads(row["settings"])} if row else {
            "revision": 0, **DEFAULT_SETTINGS,
        }

    # 核对当前版本并更新配置与操作记录，返回配置及其最新版本。
    def save_settings(self, revision, settings, actor):
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT revision, settings FROM business_settings WHERE id=1").fetchone()
            if revision != (row["revision"] if row else 0):
                raise OperationsConflict
            previous = json.loads(row["settings"]) if row else DEFAULT_SETTINGS
            if previous == settings:
                return {"revision": revision, **settings}
            connection.execute(
                "INSERT INTO business_settings VALUES (1, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                "revision=excluded.revision,settings=excluded.settings",
                (revision + 1, json.dumps(settings, ensure_ascii=False)),
            )
            audit(connection, actor, "business_settings", "咨询页", {
                name: {"before": previous[name], "after": value} for name, value in settings.items()
                if previous[name] != value
            })
        return {"revision": revision + 1, **settings}

    # 返回近期操作记录，并把每条记录的详细信息从 JSON 解码。
    def history(self):
        with self.connection() as connection:
            return [{**dict(row), "detail": json.loads(row["detail"])} for row in connection.execute(
                "SELECT * FROM operation_history ORDER BY id DESC LIMIT 100",
            )]

    # 验证异常代码并记录一次发生情况，无返回值。
    def occurrence(self, code):
        if code not in INCIDENTS:
            raise ValueError("Unknown incident code")
        with self.connection() as connection:
            _record_occurrence(connection, code)

    # 按用途读取异常记录，返回含可读标签的事件字典列表。
    def incidents(self, *, diagnostic=False):
        fields = "code, first_seen, last_seen, count, status" if diagnostic else "*"
        with self.connection() as connection:
            rows = list(connection.execute(f"SELECT {fields} FROM incidents ORDER BY last_seen DESC, code"))
        return [{**dict(row), "label": INCIDENTS[row["code"]]} for row in rows]

    # 更新指定异常的处置状态和备注，同时记录操作者。记录不存在时抛异常。
    def update_incident(self, code, status, note, actor):
        with self.connection() as connection:
            updated = connection.execute(
                "UPDATE incidents SET status=?,note=?,owner=? WHERE code=?", (status, note, actor, code)
            )
            if not updated.rowcount:
                raise KeyError(code)
            audit(connection, actor, "incident", INCIDENTS[code], {"status": status})

    # 无其他任务运行时登记新的维护任务，返回其数据库编号。
    def start_job(self, kind, target, actor):
        try:
            with self.connection() as connection:
                row = connection.execute(
                    """INSERT INTO maintenance_jobs (kind,target,actor,started_at,state)
                       VALUES (?,?,?,?,'running')""", (kind, target, actor, timestamp()),
                )
                return row.lastrowid
        except sqlite3.IntegrityError as error:
            raise OperationsConflict from error

    # 登记任务完成时间、最终状态及结果，无返回值。
    def finish_job(self, identifier, state, result):
        with self.connection() as connection:
            connection.execute(
                "UPDATE maintenance_jobs SET state=?, result=?, finished_at=? WHERE id=?",
                (state, json.dumps(result, ensure_ascii=False), timestamp(), identifier),
            )
            if state == "failed":
                _record_occurrence(connection, "maintenance_job")

    # 返回近期任务及解析后的结果；未完成的任务结果可能为 None。
    def jobs(self):
        with self.connection() as connection:
            return [{**dict(row), "result": json.loads(row["result"]) if row["result"] else None}
                    for row in connection.execute("SELECT * FROM maintenance_jobs ORDER BY id DESC LIMIT 30")]

    # 按资料名返回最新入库任务的编号、状态及完成时间。
    def latest_index_jobs(self):
        with self.connection() as connection:
            return {row["target"]: {"id": row["id"], "state": row["state"], "finished_at": row["finished_at"]}
                    for row in connection.execute(
                        """SELECT id, target, state, finished_at FROM maintenance_jobs
                           WHERE id IN (SELECT MAX(id) FROM maintenance_jobs WHERE kind = 'index' GROUP BY target)""",
                    )}
