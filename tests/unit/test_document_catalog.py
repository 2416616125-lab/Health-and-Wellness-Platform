import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from health_qa.application.hybrid_retrieval import HybridLiteratureSearch
from health_qa.domain.document_catalog import CatalogDocument, CatalogUnavailable
from health_qa.domain.faq import FAQEntry, FAQUnavailable
from health_qa.domain.literature import LiteratureSearchUnavailable, Passage
from health_qa.infrastructure.document_catalog import SQLiteDocumentCatalog
from health_qa.infrastructure.retrieval.faq_store import SQLiteFAQ
from health_qa.infrastructure.retrieval.lexical import SQLiteLiteratureSearch


class DocumentCatalogSearchTest(unittest.TestCase):
    def test_disabling_a_pdf_filters_bm25_and_faq_before_ranking_cutoffs(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        catalog = SQLiteDocumentCatalog(folder / "catalog.sqlite3", folder)
        catalog.initialize()
        lexical = SQLiteLiteratureSearch(folder / "lexical.sqlite3")
        faq = SQLiteFAQ(folder / "faq.sqlite3", disabled_sources=catalog.disabled_sources)
        preferred = Passage("a", '停用 "样例".pdf', 1, "睡眠质量 睡眠质量")
        other = Passage("b", "替补.pdf", 2, "睡眠质量")
        for passage, question in ((preferred, "睡眠质量资料"), (other, "睡眠质量资料补充")):
            (folder / passage.source).touch()
            entry = FAQEntry(question, "资料摘要", (), ("睡眠质量",), "一般资料", passage)
            faq.import_drafts(passage.source, "v1", [entry])
        for item in faq.list_entries():
            faq.change_status(item["id"], "published")
        lexical.rebuild([preferred, other])
        self.assertEqual(lexical.search("睡眠质量", 1)[0].passage, preferred)
        self.assertEqual(faq.search("睡眠质量资料", [])[0].passage, preferred)

        document = catalog.save(CatalogDocument(preferred.source, "停用样例", enabled=False))
        self.assertEqual(lexical.search("睡眠质量", 1, excluded_sources=catalog.disabled_sources())[0].passage, other)
        self.assertEqual([entry.passage for entry in faq.search("睡眠质量资料", [])], [other])
        self.assertTrue(all(item["status"] == "published" for item in faq.list_entries()))

        catalog.save(replace(document, enabled=True))
        self.assertEqual(lexical.search("睡眠质量", 1, excluded_sources=catalog.disabled_sources())[0].passage, preferred)
        self.assertEqual(faq.search("睡眠质量资料", [])[0].passage, preferred)
        catalog.database.unlink()
        with self.assertRaises(FAQUnavailable):
            faq.search("睡眠质量资料", [])

    def test_hybrid_shares_one_snapshot_and_refuses_unfiltered_catalog_failure(self):
        dense = Mock()
        dense.search.return_value = []
        lexical = Mock()
        lexical.search.return_value = []
        snapshot = Mock(return_value=("已停用.pdf",))
        workflow = HybridLiteratureSearch(dense, lexical, Mock(), disabled_sources=snapshot)
        workflow.retrieve("问题", ["关键词"])
        snapshot.assert_called_once_with()
        dense.search.assert_called_once_with("问题", 20, excluded_sources=("已停用.pdf",))
        lexical.search.assert_called_once_with("问题 关键词", 20, excluded_sources=("已停用.pdf",))
        snapshot.side_effect = CatalogUnavailable
        with self.assertRaises(LiteratureSearchUnavailable):
            workflow.retrieve("问题")
        self.assertEqual(dense.search.call_count, 1)
        self.assertEqual(lexical.search.call_count, 1)
