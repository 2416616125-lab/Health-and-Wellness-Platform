import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

from health_qa import main
from health_qa.application.hybrid_retrieval import HybridResult
from health_qa.config import Settings
from health_qa.domain.literature import Passage, PassageMatch


class LiteraturePrewarmTest(unittest.TestCase):
    def service(self, *, prewarm: bool, agent: bool = True):
        folder = Path(self.enterContext(TemporaryDirectory()))
        settings = Settings(
            _env_file=None, neo4j_password="", deepseek_api_key="test-model" if agent else "",
            qa_agent_enabled=agent, literature_prewarm_enabled=prewarm,
            document_catalog_path=folder / "catalog.sqlite3",
            consultation_database_path=folder / "consultations.sqlite3",
        )
        hybrid = Mock()
        resources = Mock()
        model = Mock(close=AsyncMock())
        self.enterContext(patch.object(main, "Settings", return_value=settings))
        self.enterContext(patch.object(main, "LocalLiteratureSearch", return_value=resources))
        self.enterContext(patch.object(main, "create_local_hybrid", return_value=hybrid))
        self.enterContext(patch.object(main, "DeepSeekConsultationModel", return_value=model))
        return hybrid, resources

    def test_disabled_prewarm_leaves_the_normal_startup_lazy(self):
        hybrid, _ = self.service(prewarm=False)
        with TestClient(main.app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
        hybrid.retrieve.assert_not_called()

    def test_legacy_startup_does_not_schedule_agent_prewarm(self):
        hybrid, _ = self.service(prewarm=True, agent=False)
        with TestClient(main.app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
        hybrid.retrieve.assert_not_called()

    def test_background_prewarm_uses_shared_retriever_and_finishes_before_close(self):
        hybrid, resources = self.service(prewarm=True)
        started = Event()
        release = Event()
        finished = Event()

        def retrieve(*_args, **_kwargs):
            started.set()
            if not release.wait(5):
                raise AssertionError("test failed to release the prewarm worker")
            finished.set()
            passages = [PassageMatch(Passage("sample", "文献.pdf", 1, "样本文献"), 0.8)]
            return HybridResult(passages, [], [], [], (), {})

        hybrid.retrieve.side_effect = retrieve
        resources.close.side_effect = lambda: self.assertTrue(finished.is_set())
        with TestClient(main.app) as client:
            try:
                self.assertTrue(started.wait(5))
                self.assertIs(main.app.state.hybrid, hybrid)
                self.assertFalse(finished.is_set())
                self.assertEqual(client.get("/health").status_code, 200)
            finally:
                release.set()
        hybrid.retrieve.assert_called_once_with("健康研究的文献与方法", limit=1)
        resources.close.assert_called_once()

    def test_prewarm_failure_does_not_fail_application_startup(self):
        hybrid, resources = self.service(prewarm=True)
        hybrid.retrieve.side_effect = RuntimeError("test failure")
        with self.assertLogs("health_qa.infrastructure.retrieval.local_hybrid", level="WARNING") as output:
            with TestClient(main.app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                response = client.get("/consult", follow_redirects=False)
                self.assertEqual(response.status_code, 200)
        self.assertIn("Local literature prewarm failed (RuntimeError)", output.output[0])
        hybrid.retrieve.assert_called_once()
        resources.close.assert_called_once()
