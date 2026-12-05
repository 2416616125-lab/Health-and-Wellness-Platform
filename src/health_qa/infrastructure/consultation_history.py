import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from health_qa.application.answers import ConfirmationOption, ConfirmationPrompt, GraphEvidence, QuestionAnswer
from health_qa.application.consultation_history import AnswerFeedback, ConsultationNotFound, SavedConsultation, SavedTurn
from health_qa.domain.literature import Passage, PassageMatch


SCHEMA = """
CREATE TABLE IF NOT EXISTS consultations (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    title TEXT,
    updated_at TEXT NOT NULL,
    custom_title TEXT
);
CREATE INDEX IF NOT EXISTS consultations_by_owner ON consultations(owner, updated_at DESC);
CREATE TABLE IF NOT EXISTS consultation_turns (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES consultations(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS consultation_turns_by_session ON consultation_turns(session_id, id);
CREATE TABLE IF NOT EXISTS answer_feedback (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    turn_id INTEGER NOT NULL,
    reporter TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    comment TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(session_id, turn_id, reporter, comment)
);
"""


# 把 SQLite 中保存的 JSON 恢复为答复对象，连同引用和候选选项恢复其类型。
def _decode_answer(value: str) -> QuestionAnswer:
    data = json.loads(value)
    if data.get("sources") is not None:
        data["sources"] = [
            PassageMatch(**{**match, "passage": Passage(**match["passage"])}) for match in data["sources"]
        ]
    if data.get("graph_sources") is not None:
        data["graph_sources"] = [
            GraphEvidence(**{**record, "values": tuple(record["values"])}) for record in data["graph_sources"]
        ]
    if confirmation := data.get("confirmation"):
        data["confirmation"] = ConfirmationPrompt(
            confirmation["question"], tuple(ConfirmationOption(**item) for item in confirmation["options"]),
            confirmation.get("requested_field", "other"),
        )
    return QuestionAnswer(**data)


# 将查询行转成会话摘要，显示标题优先使用自定义值。
def _saved_consultation(key: str, title: str | None, updated: str, custom_title: str | None) -> SavedConsultation:
    return SavedConsultation(UUID(key), custom_title or title or "新咨询", updated, custom_title)


class SQLiteConsultationStore:
    # 接收并保存会话 SQLite 文件的路径。
    def __init__(self, path: Path):
        self.path = path.resolve()

    # 创建会话、问答及反馈所需的表，并为既有数据库补齐新字段。
    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if not any(column[1] == "custom_title" for column in db.execute("PRAGMA table_info(consultations)")):
                db.execute("ALTER TABLE consultations ADD COLUMN custom_title TEXT")
            if not any(column[1] == "created_at" for column in db.execute("PRAGMA table_info(consultation_turns)")):
                db.execute("ALTER TABLE consultation_turns ADD COLUMN created_at TEXT")
                # Older databases only recorded the time of the last reply in each conversation.
                db.execute("""UPDATE consultation_turns SET created_at =
                              (SELECT updated_at FROM consultations WHERE id = consultation_turns.session_id)
                              WHERE id IN (SELECT MAX(id) FROM consultation_turns GROUP BY session_id)""")

    # 打开 SQLite 并启用外键，返回供调用方使用和关闭的连接。
    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=3)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    # 只列出该账号的会话，返回按更新时间排列的摘要元组。
    def list(self, owner: str) -> tuple[SavedConsultation, ...]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, title, updated_at, custom_title FROM consultations WHERE owner = ? ORDER BY updated_at DESC, id",
                (owner,),
            ).fetchall()
        return tuple(_saved_consultation(*row) for row in rows)

    # 插入新的空会话并返回初始标题、ID 和更新时间。
    def create(self, owner: str) -> SavedConsultation:
        session_id = uuid4()
        updated = datetime.now(UTC).isoformat()
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO consultations(id, owner, updated_at) VALUES (?, ?, ?)", (str(session_id), owner, updated))
        return SavedConsultation(session_id, "新咨询", updated)

    # 验证会话所属账号后更新自定义标题，返回新的摘要。
    def rename(self, owner: str, session_id: UUID, custom_title: str | None) -> SavedConsultation:
        with closing(self._connect()) as db, db:
            row = db.execute(
                """UPDATE consultations SET custom_title = ? WHERE id = ? AND owner = ?
                   RETURNING id, title, updated_at, custom_title""",
                (custom_title, str(session_id), owner),
            ).fetchone()
            if row is None:
                raise ConsultationNotFound
        return _saved_consultation(*row)

    # 读取所属会话的问答，返回按时间顺序排列的记录；支持限制末尾条数及过滤失败结果。
    def turns(
        self, owner: str, session_id: UUID, *, limit: int | None = None, include_unavailable: bool = True,
    ) -> tuple[SavedTurn, ...]:
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            key = str(session_id)
            if db.execute("SELECT 1 FROM consultations WHERE id = ? AND owner = ?", (key, owner)).fetchone() is None:
                raise ConsultationNotFound
            statement = "SELECT id, question, answer, created_at FROM consultation_turns WHERE session_id = ?"
            if not include_unavailable:
                statement += " AND json_extract(answer, '$.status') <> 'service_unavailable'"
            rows = db.execute(statement + " ORDER BY id DESC LIMIT ?", (key, -1 if limit is None else limit)).fetchall()
        return tuple(SavedTurn(turn_id, question, _decode_answer(data), at) for turn_id, question, data, at in reversed(rows))

    # 在所属会话中保存一轮问答并更新会话标题或时间，返回带数据库编号的记录。
    def append(self, owner: str, session_id: UUID, question: str, answer: QuestionAnswer) -> SavedTurn:
        key = str(session_id)
        title = " ".join(question.split())
        if len(title) > 48:
            title = title[:48] + "…"
        data = json.dumps(asdict(answer), ensure_ascii=False)
        with closing(self._connect()) as db, db:
            created_at = datetime.now(UTC).isoformat()
            changed = db.execute(
                "UPDATE consultations SET title = coalesce(title, ?), updated_at = ? WHERE id = ? AND owner = ?",
                (title, created_at, key, owner),
            ).rowcount
            if changed != 1:
                raise ConsultationNotFound
            turn_id = db.execute(
                "INSERT INTO consultation_turns(session_id, question, answer, created_at) VALUES (?, ?, ?, ?)",
                (key, question, data, created_at),
            ).lastrowid
        return SavedTurn(turn_id, question, answer, created_at)

    # 确认答复属于当前账号及会话后保存问题反馈，无返回值。
    def report_answer(self, owner: str, session_id: UUID, turn_id: int, comment: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT t.question, json_extract(t.answer, '$.answer') FROM consultation_turns t
                   JOIN consultations s ON s.id = t.session_id
                   WHERE s.owner = ? AND s.id = ? AND t.id = ?""", (owner, str(session_id), turn_id),
            ).fetchone()
            if row is None:
                raise ConsultationNotFound
            db.execute(
                """INSERT INTO answer_feedback(session_id, turn_id, reporter, question, answer, comment, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(session_id, turn_id, reporter, comment) DO NOTHING""",
                (str(session_id), turn_id, owner, *row, comment, datetime.now(UTC).isoformat()),
            )

    # 按反馈编号向前分页，返回近期保存的反馈记录。
    def feedback(self, before: int | None = None) -> tuple[AnswerFeedback, ...]:
        query = "SELECT id, reporter, question, answer, comment, created_at FROM answer_feedback"
        if before is not None:
            query += " WHERE id < ?"
        with closing(self._connect()) as db:
            rows = db.execute(query + " ORDER BY id DESC LIMIT 30", (before,) if before is not None else ()).fetchall()
        return tuple(AnswerFeedback(*row) for row in rows)

    # 按账号及会话 ID 删除记录，关联数据由外键清理。目标不存在时抛异常。
    def delete(self, owner: str, session_id: UUID) -> None:
        with closing(self._connect()) as db, db:
            if db.execute("DELETE FROM consultations WHERE id = ? AND owner = ?", (str(session_id), owner)).rowcount != 1:
                raise ConsultationNotFound
