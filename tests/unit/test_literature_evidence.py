import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from health_qa.application.answers import QuestionAnswer
from health_qa.application.qa import summarize_literature
from health_qa.domain.literature import Passage, PassageMatch
from health_qa.infrastructure.llm.deepseek import DeepSeekLiteratureSummarizer


def model_response(payload):
    return SimpleNamespace(choices=[
        SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload)))
    ])


class LiteratureEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.summarizer = DeepSeekLiteratureSummarizer("local-test-key", "deepseek-flash")
        self.addCleanup(self.summarizer.close)
        self.sources = [
            PassageMatch(Passage("a", "研究.pdf", 1, "本研究采用横断面问卷调查。"), 0.8),
            PassageMatch(Passage("b", "研究.pdf", 2, "分析中共纳入100名受试者。"), 0.7),
        ]
        self.retrieved = QuestionAnswer("ok", "找到两个片段。", self.sources)

    def summarize(self, points, reviews):
        responses = [model_response({"points": points}), model_response({"reviews": reviews})]
        with patch.object(self.summarizer.client.chat.completions, "create", side_effect=responses):
            return summarize_literature("这项研究采用什么方法？", self.retrieved, self.summarizer)

    def test_keeps_supported_point_and_uses_only_reviewed_citation(self):
        result = self.summarize(
            [
                {"text": "研究采用横断面问卷调查。", "source_ids": [1, 2]},
                {"text": "研究采用了随机对照设计。", "source_ids": [1]},
            ],
            [
                {"point_id": 2, "evidence": []},
                {"point_id": 1, "evidence": [{"source_id": 1, "quote": "本研究采用横断面问卷调查"}]},
            ],
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.answer, "研究采用横断面问卷调查。[1]")
        self.assertEqual(result.sources, self.sources)

    def test_rejects_fabricated_quote_and_quote_from_uncited_source(self):
        for evidence in (
            {"source_id": 1, "quote": "本研究采用了随机对照试验"},
            {"source_id": 2, "quote": "分析中共纳入100名受试者"},
        ):
            with self.subTest(evidence=evidence):
                result = self.summarize(
                    [{"text": "研究采用了随机对照设计。", "source_ids": [1]}],
                    [{"point_id": 1, "evidence": [evidence]}],
                )
                self.assertEqual(result.status, "insufficient_information")
                self.assertNotIn("随机对照", result.answer)
                self.assertEqual(result.sources, self.sources)

    def test_incomplete_review_returns_sources_only(self):
        result = self.summarize(
            [{"text": "研究采用横断面问卷调查。", "source_ids": [1]}],
            [],
        )
        self.assertIn("摘要暂不可用", result.answer)
        self.assertEqual(result.sources, self.sources)
