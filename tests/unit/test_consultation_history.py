import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from uuid import uuid4

from health_qa.application.answers import ConfirmationOption, ConfirmationPrompt, GraphEvidence, QuestionAnswer
from health_qa.application.consultation_history import ConsultationConflict, ConsultationHistory, ConsultationNotFound
from health_qa.application.consultation_memory import ConsultationMemory
from health_qa.domain.literature import Passage, PassageMatch
from health_qa.infrastructure.consultation_history import SQLiteConsultationStore
from tests.support.memory import MemoryStore


class ConsultationHistoryTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = SQLiteConsultationStore(folder / "consultations.sqlite3")
        self.store.initialize()

    def test_new_store_reopens_history_and_delete_cascades(self):
        session = self.store.create("owner")
        answer = QuestionAnswer(
            "clarification_required", "请选择", sources=[PassageMatch(Passage("a", "资料.pdf", 2, "内容"), 0.9)],
            graph_sources=[GraphEvidence("G1", "示例", "desc", ("记录",))],
            confirmation=ConfirmationPrompt("查询对象", (ConfirmationOption("样例药品", "drug"),)),
        )
        self.store.append("owner", session.id, "保存的问题", answer)
        reopened = SQLiteConsultationStore(self.store.path)
        reopened.initialize()
        self.assertEqual(reopened.list("owner")[0].title, "保存的问题")
        self.assertEqual(reopened.turns("owner", session.id)[0].answer, answer)
        with self.assertRaises(ConsultationNotFound):
            reopened.turns("another", session.id)
        reopened.delete("owner", session.id)
        with closing(sqlite3.connect(self.store.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM consultation_turns").fetchone()[0], 0)

    def test_review_status_and_producer_metadata_survive_reopen(self):
        session = self.store.create("owner")
        evidence = GraphEvidence("G1", "示例药", "drugs_of", ("候选简称",), 1, producer_status="candidate")
        answer = QuestionAnswer("insufficient_information", "审核暂不可用。", graph_sources=[evidence],
                                degraded=True, review_status="unavailable")
        self.store.append("owner", session.id, "查询厂商", answer)
        self.assertEqual(SQLiteConsultationStore(self.store.path).turns("owner", session.id)[0].answer, answer)

    def test_existing_database_migrates_and_retains_the_generated_title(self):
        old = SQLiteConsultationStore(self.store.path.with_name("old.sqlite3"))
        session_id = uuid4()
        timestamp = "2026-12-03T00:00:00+00:00"
        with closing(sqlite3.connect(old.path)) as db, db:
            db.execute("CREATE TABLE consultations (id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT, updated_at TEXT NOT NULL)")
            db.execute(
                "INSERT INTO consultations VALUES (?, ?, ?, ?)", (str(session_id), "owner", "首条问题", timestamp),
            )
            db.execute("CREATE TABLE consultation_turns (id INTEGER PRIMARY KEY, session_id TEXT, question TEXT, answer TEXT)")
            for name in ("较早的问题", "最后的问题"):
                db.execute("INSERT INTO consultation_turns(session_id, question, answer) VALUES (?, ?, ?)",
                           (str(session_id), name, '{"status":"ok","answer":"答复"}'))
        old.initialize()
        self.assertEqual([turn.created_at for turn in old.turns("owner", session_id)], [None, timestamp])
        self.assertEqual(old.list("owner")[0].title, "首条问题")
        renamed = old.rename("owner", session_id, "咨询备注")
        self.assertEqual((renamed.title, renamed.custom_title, renamed.updated_at), ("咨询备注", "咨询备注", timestamp))
        old.initialize()
        self.assertEqual(old.list("owner")[0], renamed)
        self.assertEqual(old.rename("owner", session_id, None).title, "首条问题")

    def test_first_message_preserves_an_early_custom_title(self):
        session = self.store.create("owner")
        self.store.rename("owner", session.id, "预约咨询")
        self.store.append("owner", session.id, "自动标题", QuestionAnswer("ok", "答复"))
        self.assertEqual(self.store.list("owner")[0].title, "预约咨询")
        self.assertEqual(self.store.rename("owner", session.id, None).title, "自动标题")
        self.assertEqual(self.store.turns("owner", session.id)[0].answer.answer, "答复")

    def test_deleted_session_is_not_recreated_when_inflight_answer_finishes(self):
        sessions = ConsultationHistory(self.store, ConsultationMemory(MemoryStore()))
        session = self.store.create("owner")
        other = self.store.create("owner")
        entered = Event()
        release = Event()

        def generate(_prepared, _context, _choice):
            entered.set()
            if not release.wait(3):
                raise TimeoutError
            return QuestionAnswer("ok", "迟到的答复"), None

        with ThreadPoolExecutor(max_workers=1) as pool:
            late = pool.submit(sessions.reply, "owner", session.id, "原咨询", generate, agent_enabled=True)
            try:
                self.assertTrue(entered.wait(3))
                with self.assertRaises(ConsultationConflict):
                    sessions.reply("owner", session.id, "并发提交", generate, agent_enabled=True)
                sessions.reply("owner", other.id, "另一个咨询", lambda *_: (QuestionAnswer("ok", "已答复"), None),
                               agent_enabled=True)
                self.store.delete("owner", session.id)
            finally:
                release.set()
            with self.assertRaises(ConsultationNotFound):
                late.result(timeout=3)
        self.assertEqual([item.id for item in self.store.list("owner")], [other.id])
        self.assertEqual(self.store.turns("owner", other.id)[0].question, "另一个咨询")
