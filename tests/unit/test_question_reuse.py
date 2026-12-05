import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch
from uuid import uuid4

from health_qa.application.answers import QuestionAnswer
from health_qa.application.question_reuse import QuestionReuse


QUESTION = "高血压有哪些症状？"
OK = QuestionAnswer("ok", "图谱回答")


class QuestionReuseTest(unittest.TestCase):
    def test_ttl_starts_when_answer_completes_and_sessions_are_isolated(self):
        cache = QuestionReuse()
        first, second = uuid4(), uuid4()
        clock = Mock(return_value=10.0)

        def execute():
            clock.return_value += 10
            return OK

        run = Mock(side_effect=execute)
        with patch("health_qa.application.question_reuse.monotonic", clock):
            self.assertEqual(cache.answer(first, QUESTION, run), OK)
            clock.return_value = 79.9
            self.assertEqual(cache.answer(first, QUESTION, run), OK)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(cache.answer(second, QUESTION, run), OK)
            self.assertEqual(cache.answer(first, QUESTION, run), OK)
            self.assertEqual(run.call_count, 3)

    def test_least_recently_used_entry_is_evicted(self):
        cache = QuestionReuse(capacity=2)
        session = uuid4()
        run = Mock(return_value=OK)
        cache.answer(session, QUESTION, run)
        cache.answer(session, "高血压怎么预防？", run)
        cache.answer(session, QUESTION, run)
        cache.answer(session, "高血压的病因是什么？", run)
        cache.answer(session, QUESTION, run)
        self.assertEqual(run.call_count, 3)
        cache.answer(session, "高血压怎么预防？", run)
        self.assertEqual(run.call_count, 4)

    def test_ineligible_questions_and_degraded_results_are_not_cached(self):
        cache = QuestionReuse()
        for session, question, answer in (
            (None, QUESTION, OK),
            (uuid4(), "我有头痛对应哪些疾病？", OK),
            (uuid4(), "最近总感觉身体不舒服，应该注意什么？", OK),
            (uuid4(), QUESTION, QuestionAnswer("insufficient_information", "信息不足")),
            (uuid4(), QUESTION, QuestionAnswer("service_unavailable", "服务不可用")),
            (uuid4(), QUESTION, QuestionAnswer("ok", "备用结果", [])),
        ):
            with self.subTest(question=question, answer=answer):
                run = Mock(return_value=answer)
                self.assertEqual(cache.answer(session, question, run), answer)
                self.assertEqual(cache.answer(session, question, run), answer)
                self.assertEqual(run.call_count, 2)

    def test_concurrent_waiter_shares_failure_and_next_request_can_retry(self):
        cache = QuestionReuse()
        session = uuid4()
        started, waiting, release = Event(), Event(), Event()

        class ObservedFuture(Future):
            def result(self, timeout=None):
                waiting.set()
                return super().result(timeout=timeout)

        def fail():
            started.set()
            self.assertTrue(release.wait(5))
            raise RuntimeError("test failure")

        run = Mock(side_effect=fail)
        with patch("health_qa.application.question_reuse.Future", ObservedFuture), ThreadPoolExecutor(2) as pool:
            owner = pool.submit(cache.answer, session, QUESTION, run)
            try:
                self.assertTrue(started.wait(5))
                waiter = pool.submit(cache.answer, session, QUESTION, run)
                self.assertTrue(waiting.wait(5))
            finally:
                release.set()
            for response in (owner, waiter):
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    response.result(timeout=5)
        run.assert_called_once()
        self.assertEqual(cache.answer(session, QUESTION, lambda: OK), OK)

    def test_concurrent_success_returns_one_shared_answer(self):
        cache = QuestionReuse()
        session = uuid4()
        started, waiting, release = Event(), Event(), Event()

        class ObservedFuture(Future):
            def result(self, timeout=None):
                waiting.set()
                return super().result(timeout=timeout)

        def execute():
            started.set()
            self.assertTrue(release.wait(5))
            return OK

        run = Mock(side_effect=execute)
        with patch("health_qa.application.question_reuse.Future", ObservedFuture), ThreadPoolExecutor(2) as pool:
            owner = pool.submit(cache.answer, session, QUESTION, run)
            try:
                self.assertTrue(started.wait(5))
                waiter = pool.submit(cache.answer, session, QUESTION, run)
                self.assertTrue(waiting.wait(5))
            finally:
                release.set()
            self.assertEqual(owner.result(timeout=5), OK)
            self.assertEqual(waiter.result(timeout=5), OK)
        run.assert_called_once()

    def test_cache_read_or_write_error_does_not_break_question(self):
        for method in ("_lookup", "_store"):
            cache = QuestionReuse()
            session = uuid4()
            run = Mock(return_value=OK)
            with self.subTest(method=method), patch.object(cache, method, side_effect=RuntimeError):
                self.assertEqual(cache.answer(session, QUESTION, run), OK)
                self.assertEqual(cache.health_status, "degraded")
                run.assert_called_once()
            self.assertEqual(cache.answer(session, QUESTION, run), OK)
            self.assertEqual(cache.health_status, "ready")
