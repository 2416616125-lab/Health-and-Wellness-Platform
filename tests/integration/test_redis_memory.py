import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch
from uuid import UUID, uuid4, uuid5

from fastapi.testclient import TestClient
from redis import Redis

from health_qa import main
from health_qa.application.agents.qa_workflow import build_qa_workflow
from health_qa.application.answers import GraphEvidence, QuestionAnswer
from health_qa.application.consultation_memory import IDLE_SECONDS, ConsultationMemory, Session
from health_qa.config import Settings
from health_qa.domain.health_graph import DiseaseSymptoms, DiseasePrevention
from health_qa.infrastructure.consultation_memory import RedisConsultationMemoryStore
from health_qa.interfaces.consult.visitor import VISITOR_COOKIE, visitor_owner


REDIS_URL = os.environ.get("TEST_REDIS_URL")


@unittest.skipUnless(REDIS_URL, "Set TEST_REDIS_URL to run against Redis")
class RedisMemoryTest(unittest.TestCase):
    def setUp(self):
        self.prefix = f"test-health-qa-{uuid4().hex}"
        self.client = Redis.from_url(REDIS_URL)
        self.addCleanup(self.client.close)
        self.addCleanup(self.clear_keys)
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def clear_keys(self):
        for key in self.client.scan_iter(match=f"{self.prefix}:consultation:v1:*"):
            self.client.delete(key)

    def key(self, session_id):
        return f"{self.prefix}:consultation:v1:{session_id}"

    def test_concurrent_records_keep_newer_context_and_expired_generations_stay_expired(self):
        store_a = RedisConsultationMemoryStore(REDIS_URL, self.prefix)
        store_b = RedisConsultationMemoryStore(REDIS_URL, self.prefix)
        self.addCleanup(store_a.close)
        self.addCleanup(store_b.close)
        first, second = ConsultationMemory(store_a), ConsultationMemory(store_b)
        session = uuid4()
        older = first.prepare(session, "甲病有哪些症状？")
        latest = second.prepare(session, "乙病有哪些症状？")
        second.record(latest, QuestionAnswer("ok", "乙病的症状。"))
        first.record(older, QuestionAnswer("ok", "甲病的症状。"))
        self.assertEqual(first.prepare(session, "那怎么预防？").effective_question, "乙病怎么预防？")
        self.assertGreaterEqual(self.client.ttl(self.key(session)), IDLE_SECONDS - 1)
        self.client.pexpireat(self.key(session), 1)
        self.assertIsNone(self.client.get(self.key(session)))
        fresh, context = second.begin(session, "接着说")
        self.assertFalse(context.recent)
        self.assertNotEqual(fresh.generation, latest.generation)
        first.record(latest, QuestionAnswer("ok", "迟到的乙病答复。"))
        self.assertFalse(second.begin(session, "再继续")[1].recent)
        second.discard(session)
        first.record(older, QuestionAnswer("ok", "迟到的甲病答复。"))
        self.assertFalse(self.client.exists(self.key(session)))

    def test_simultaneous_writes_retry_against_the_latest_snapshot(self):
        stores = [RedisConsultationMemoryStore(REDIS_URL, self.prefix) for _ in range(2)]
        for store in stores:
            self.addCleanup(store.close)
        barrier = Barrier(2, timeout=5)
        session_id = uuid4()

        def increment(store):
            first_attempt = True

            def change(current):
                nonlocal first_attempt
                if first_attempt:
                    first_attempt = False
                    barrier.wait()
                updated = current or Session()
                updated.next_sequence += 1
                return updated

            return store.update(session_id, change).next_sequence

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(increment, stores)), [1, 2])

    def test_visitor_endpoints_reconnect_to_redis_and_keep_saved_history_after_expiry(self):
        settings = Settings(
            _env_file=None, redis_url=REDIS_URL, redis_memory_prefix=self.prefix,
            qa_agent_enabled=False, neo4j_password="", deepseek_api_key="",
            internal_accounts_path=self.folder / "accounts.db", document_catalog_path=self.folder / "catalog.db",
            consultation_database_path=self.folder / "consultations.db", faq_database_path=self.folder / "faq.db",
            literature_documents_path=self.folder, literature_lexical_path=self.folder / "lexical.db",
        )
        self.enterContext(patch.object(main, "Settings", return_value=settings))
        graph = Mock()
        graph.find_symptoms.return_value = DiseaseSymptoms("示例病", ("示例症状",))
        graph.find_prevention.return_value = DiseasePrevention("示例病", "示例预防记录。")
        base = "/api/v1/consult/sessions"
        direct_id = uuid4()

        def direct(client, question):
            return client.post("/api/v1/qa", json={"session_id": str(direct_id), "question": question}).json()

        def saved(client, session, question):
            result = client.post(f"{base}/{session}/stream", json={"question": question})
            self.assertEqual(result.status_code, 200)
            return json.loads(result.text.splitlines()[-1])

        with TestClient(main.app) as first:
            self.assertEqual(first.get("/").status_code, 200)
            token = first.cookies[VISITOR_COOKIE]
            owner = visitor_owner(token)
            first.app.state.qa_workflow = build_qa_workflow(graph, Mock())
            self.assertEqual(direct(first, "示例病有哪些症状？")["status"], "ok")
            old_store = first.app.state.consultation_memory
            first.app.state.qa_agent_enabled = True
            session = first.post(base).json()["id"]
            evidence = GraphEvidence("G1", "示例病", "has_symptom", ("示例症状",))
            with patch("health_qa.interfaces.api.consultations.answer_with_context", return_value=QuestionAnswer(
                "ok", "示例答复。", graph_sources=[evidence],
            )):
                self.assertEqual(saved(first, session, "示例病有哪些症状？")["status"], "ok")

        direct_key = self.key(uuid5(direct_id, owner))
        saved_key = self.key(uuid5(uuid5(UUID(session), owner), "saved-consultation"))
        self.assertEqual(self.client.exists(direct_key, saved_key), 2)
        self.client.expire(saved_key, 60)
        with TestClient(main.app) as reopened:
            self.assertIsNot(reopened.app.state.consultation_memory, old_store)
            self.assertEqual(reopened.get("/").status_code, 200)
            reopened.app.state.qa_workflow = build_qa_workflow(graph, Mock())
            self.assertEqual(direct(reopened, "那怎么预防？")["status"], "insufficient_information")
            self.assertEqual(reopened.get(f"{base}/{session}").status_code, 404)
            reopened.cookies.clear()
            reopened.cookies.set(VISITOR_COOKIE, token)
            self.assertIn("示例预防记录", direct(reopened, "那怎么预防？")["answer"])
            reopened.app.state.qa_agent_enabled = True
            with patch("health_qa.interfaces.api.consultations.answer_with_context", return_value=QuestionAnswer(
                "insufficient_information", "示例回复。",
            )) as answer:
                saved(reopened, session, "那怎么预防？")
                self.assertEqual(answer.call_args.args[2].latest_topic(), ("graph", "示例病"))
                self.assertGreaterEqual(self.client.ttl(saved_key), IDLE_SECONDS - 1)
                self.client.pexpireat(saved_key, 1)
                saved(reopened, session, "那怎么预防？")
                self.assertFalse(answer.call_args.args[2].recent)
            self.assertEqual(len(reopened.get(f"{base}/{session}").json()), 3)
            self.assertEqual(reopened.delete(f"{base}/{session}").status_code, 204)
            self.assertFalse(self.client.exists(saved_key))

    def test_unavailable_redis_uses_empty_context_without_a_local_fallback(self):
        store = RedisConsultationMemoryStore(f"unix://{self.folder}/unavailable.sock", self.prefix)
        self.addCleanup(store.close)
        memory = ConsultationMemory(store)
        session = uuid4()
        prepared, context = memory.begin(session, "示例病有哪些症状？")
        self.assertFalse(context.recent)
        self.assertIsNone(prepared.generation)
        memory.record_agent(prepared, QuestionAnswer("ok", "测试答复。"))
        self.assertIsNotNone(memory.prepare(session, "那怎么预防？").clarification)
        self.assertEqual(memory.health_status, "unavailable")
