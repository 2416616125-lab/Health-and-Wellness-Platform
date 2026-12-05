import unittest
from uuid import uuid4

from health_qa.application.answers import GraphEvidence, QuestionAnswer
from health_qa.application.consultation_memory import (
    IDLE_SECONDS,
    RECENT_TURNS,
    SUMMARY_LIMIT,
    TEXT_LIMIT,
    ConsultationMemory,
)
from health_qa.domain.literature import Passage, PassageMatch
from tests.support.memory import MemoryStore


ANSWER = QuestionAnswer("ok", "样例回答。")


class ConsultationMemoryTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.memory = ConsultationMemory(self.store)
        self.session_id = uuid4()

    def record(self, question, answer=ANSWER, canonical=None):
        prepared = self.memory.prepare(self.session_id, question)
        self.memory.record(prepared, answer, canonical)
        return prepared

    def test_resolves_follow_up_inside_one_session_and_honors_explicit_topic_switch(self):
        self.record("高血压有哪些症状？")
        self.assertEqual(
            self.memory.prepare(self.session_id, "那怎么预防？").effective_question, "高血压怎么预防？",
        )
        self.assertIsNotNone(self.memory.prepare(uuid4(), "那怎么预防？").clarification)
        explicit = self.record("那如何预防糖尿病？")
        self.assertEqual(explicit.effective_question, "如何预防糖尿病？")
        self.assertEqual(
            self.memory.prepare(self.session_id, "那怎么预防？").effective_question, "糖尿病怎么预防？",
        )

    def test_ambiguous_and_expired_topics_request_clarification(self):
        self.record("高血压和糖尿病有哪些症状？")
        self.assertIsNotNone(self.memory.prepare(self.session_id, "那怎么预防？").clarification)
        self.record("高血压", canonical="什么是高血压？")
        self.assertIsNone(self.memory.prepare(self.session_id, "那需要治疗多久？").clarification)
        self.store.now = IDLE_SECONDS
        self.assertIsNotNone(self.memory.prepare(self.session_id, "那需要治疗多久？").clarification)

    def test_compacted_topic_remains_usable_and_keeps_budget(self):
        source = PassageMatch(Passage("sample", "研究.pdf", 2, "研究原文"), 0.8)
        self.record("高血压有哪些症状？", QuestionAnswer("ok", "资料" * 580, [source]))
        for _ in range(RECENT_TURNS):
            self.record("谢谢", QuestionAnswer("ok", "回复" * 470))
        session = self.store.sessions[self.session_id][1]
        self.assertEqual(len(session.recent), RECENT_TURNS)
        self.assertLessEqual(session.summary.size(), SUMMARY_LIMIT)
        self.assertLessEqual(session.summary.size() + sum(turn.size() for turn in session.recent), TEXT_LIMIT)
        self.assertEqual(session.summary.sources, ("研究.pdf · PDF 第 2 页",))
        self.assertEqual(
            self.memory.prepare(self.session_id, "那有哪些并发症？").effective_question, "高血压有哪些并发症？",
        )

    def test_late_old_answer_does_not_override_newer_topic(self):
        older = self.memory.prepare(self.session_id, "高血压有哪些症状？")
        self.record("糖尿病有哪些症状？")
        self.memory.record(older, ANSWER)
        self.assertEqual(
            self.memory.prepare(self.session_id, "那怎么预防？").effective_question, "糖尿病怎么预防？",
        )

    def test_agent_snapshot_keeps_compacted_topic_sources_and_expires(self):
        first, _ = self.memory.begin(self.session_id, "两项有哪些表现？")
        self.memory.record_agent(first, QuestionAnswer(
            "ok", "资料" * 580, graph_sources=[
                GraphEvidence("G1", "高血压", "has_symptom", ("甲",)),
                GraphEvidence("G2", "糖尿病", "has_symptom", ("乙",)),
            ],
        ))
        for _ in range(RECENT_TURNS):
            next_turn, _ = self.memory.begin(self.session_id, "多谢")
            self.memory.record_agent(next_turn, QuestionAnswer("ok", "回复" * 470))
        _, current = self.memory.begin(self.session_id, "那么这个呢？")
        self.assertEqual(current.topic, ("ambiguous", "糖尿病、高血压"))
        self.assertIn("高血压 · has_symptom", current.sources)
        self.assertLessEqual(len(current.recent), RECENT_TURNS)
        self.assertLessEqual(self.store.sessions[self.session_id][1].summary.size() + sum(t.size() for t in current.recent), TEXT_LIMIT)
        self.store.now = IDLE_SECONDS
        _, expired = self.memory.begin(self.session_id, "那么这个呢？")
        self.assertFalse(expired.recent)
        self.assertIsNone(expired.topic)

    def test_text_budget_compacts_long_turns_before_round_limit(self):
        for turn in range(6):
            self.record(f"问题{turn}", QuestionAnswer("ok", "答" * 3000))
        session = self.store.sessions[self.session_id][1]
        self.assertEqual([turn.question for turn in session.recent], ["问题3", "问题4", "问题5"])
        self.assertLessEqual(session.summary.size() + sum(turn.size() for turn in session.recent), TEXT_LIMIT)
