import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from health_qa.application.hybrid_retrieval import HybridLiteratureSearch, RerankUnavailable, weighted_rrf
from health_qa.domain.literature import LiteratureSearchUnavailable, Passage, PassageMatch
from health_qa.infrastructure.retrieval.lexical import SQLiteLiteratureSearch


def match(identifier, score=0.7):
    return PassageMatch(Passage(identifier, "测试.pdf", 1, f"证据 {identifier}"), score)


class HybridRetrievalTest(unittest.TestCase):
    def test_weight_changes_order_and_duplicate_ids_contribute_once(self):
        dense = [match("a"), match("b"), match("b")]
        lexical = [match("c", 25.0), match("b", 20.0)]
        self.assertEqual([m.passage.id for m in weighted_rrf(dense, lexical, (0.5, 0.5))], ["b", "a", "c"])
        self.assertAlmostEqual(weighted_rrf(dense, lexical, (0.5, 0.5))[0].fusion_score, 1 / 62)
        self.assertEqual([m.passage.id for m in weighted_rrf(dense[:1], lexical[:1], (0.1, 0.9))], ["c", "a"])
        self.assertIsNone(weighted_rrf(dense[:1], lexical[:1], (0.1, 0.9))[0].score)

    def test_reranking_selects_final_evidence_from_fused_pool(self):
        dense = Mock()
        dense.search.return_value = [match("a"), match("b")]
        lexical = Mock()
        lexical.search.return_value = [match("a"), match("c")]
        reranker = Mock()
        reranker.score.return_value = [-2, 0, 5]
        result = HybridLiteratureSearch(dense, lexical, reranker).retrieve("临床样本", ["精确标识"], limit=2)
        lexical.search.assert_called_once_with("临床样本 精确标识", 20)
        reranker.score.assert_called_once_with("临床样本 精确标识", [item.passage for item in result.fused])
        self.assertEqual([m.passage.id for m in result.matches], ["c", "b"])
        self.assertEqual(result.matches[0].rerank_score, 5)
        self.assertFalse(result.degraded)

    def test_overview_can_keep_top_documents_abstract_without_changing_other_intents(self):
        dense, lexical, reranker = Mock(), Mock(), Mock()
        candidates = [match("a"), match("b"), match("c"), PassageMatch(
            Passage("other", "其他论文.pdf", 1, "摘要：无关研究。"), 0.7,
        ), PassageMatch(Passage("abstract", "测试.pdf", 1, "摘要：【目的】测试研究。"), 0.7)]
        dense.search.return_value = candidates
        lexical.search.return_value = candidates
        reranker.score.return_value = [5, 4, 3, 2, 1]
        hybrid = HybridLiteratureSearch(dense, lexical, reranker)
        for focus, expected in (
            ("overview", ["a", "b", "abstract"]),
            ("detail", ["a", "b", "c"]),
            ("mixed", ["a", "b", "c"]),
        ):
            with self.subTest(focus=focus):
                result = hybrid.retrieve("研究", evidence_focus=focus)
                self.assertEqual([item.passage.id for item in result.matches], expected)
        self.assertEqual(reranker.score.call_count, 3)

        reranker.score.side_effect = RerankUnavailable
        degraded = hybrid.retrieve("研究", evidence_focus="overview")
        self.assertEqual(degraded.matches, degraded.fused[:3])
        self.assertEqual(degraded.degraded, ("rerank",))

    def test_detail_can_keep_same_document_bm25_lead_from_rerank_pool(self):
        dense, lexical, reranker = Mock(), Mock(), Mock()
        first, second, third, keyword = (match(label) for label in ("a", "b", "c", "d"))
        scores = {"a": 5, "b": 4, "c": 3, "d": 2, "z": 1}
        reranker.score.side_effect = lambda _, passages: [scores[passage.id] for passage in passages]
        dense.search.return_value = [first, second, third, keyword]
        lexical.search.return_value = [keyword, first, second, third]
        hybrid = HybridLiteratureSearch(dense, lexical, reranker)

        preferred = hybrid.retrieve("研究", evidence_focus="detail")
        self.assertEqual([item.passage.id for item in preferred.matches], ["a", "b", "d"])
        self.assertEqual(preferred.matches[-1].rerank_score, 2)
        self.assertIsNotNone(preferred.matches[-1].fusion_score)
        for focus, limit, expected in (
            ("overview", 3, ["a", "b", "c"]),
            ("mixed", 3, ["a", "b", "c"]),
            ("detail", 2, ["a", "b"]),
        ):
            with self.subTest(focus=focus, limit=limit):
                result = hybrid.retrieve("研究", evidence_focus=focus, limit=limit)
                self.assertEqual([item.passage.id for item in result.matches], expected)

        different_document = PassageMatch(Passage("d", "另一篇.pdf", 1, "证据 d"), 0.7)
        dense.search.return_value = [first, second, third, different_document]
        lexical.search.return_value = [different_document, first, second, third]
        result = hybrid.retrieve("研究", evidence_focus="detail")
        self.assertEqual([item.passage.id for item in result.matches], ["a", "b", "c"])

        lexical.search.return_value = [match("z"), second, third, different_document]
        hybrid = HybridLiteratureSearch(dense, lexical, reranker, rerank_pool=4)
        result = hybrid.retrieve("研究", evidence_focus="detail")
        self.assertNotIn("z", [item.passage.id for item in result.fused])
        self.assertEqual([item.passage.id for item in result.matches], ["a", "b", "c"])

        reranker.score.side_effect = RerankUnavailable
        degraded = hybrid.retrieve("研究", evidence_focus="detail")
        self.assertEqual(degraded.matches, degraded.fused[:3])

    def test_degradation_and_empty_result(self):
        dense = Mock()
        dense.search.side_effect = LiteratureSearchUnavailable
        lexical = Mock()
        lexical.search.return_value = [match("lexical")]
        reranker = Mock()
        reranker.score.side_effect = RerankUnavailable
        hybrid = HybridLiteratureSearch(dense, lexical, reranker)
        result = hybrid.retrieve("主题")
        self.assertEqual(result.degraded, ("dense", "rerank"))
        self.assertEqual(result.matches, result.fused)
        self.assertIsNone(result.matches[0].rerank_score)
        lexical.search.side_effect = LiteratureSearchUnavailable
        with self.assertRaises(LiteratureSearchUnavailable):
            hybrid.retrieve("主题")
        lexical.search.side_effect = None
        lexical.search.return_value = []
        reranker.reset_mock()
        self.assertFalse(hybrid.retrieve("主题").matches)
        reranker.score.assert_not_called()

    def test_bm25_chinese_and_exact_identifier_and_stale_snapshot(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        index = SQLiteLiteratureSearch(Path(folder) / "lexical.sqlite3")
        paragraphs = [
            Passage("wanted", "测试资料.pdf", 2, "文号 H10940241 睡眠质量"),
            Passage("other", "测试资料.pdf", 1, "文号 H10940240 抽样方式"),
        ]
        self.assertEqual(index.rebuild(paragraphs), 2)
        self.assertEqual(index.search("Ｈ１０９４０２４１", 5)[0].passage, paragraphs[0])
        self.assertEqual(index.search("睡眠质量", 5)[0].passage, paragraphs[0])
        index.mark_stale()
        with self.assertRaises(LiteratureSearchUnavailable):
            index.search("睡眠质量", 5)
        index.rebuild(paragraphs)
        self.assertEqual(index.search("睡眠质量", 5)[0].passage, paragraphs[0])
