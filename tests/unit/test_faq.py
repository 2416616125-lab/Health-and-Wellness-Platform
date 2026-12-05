import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from health_qa.application.faq_generation import FAQDraft, verified_entry
from health_qa.domain.literature import Passage
from health_qa.infrastructure.retrieval.faq_store import SQLiteFAQ


class FAQTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.store = SQLiteFAQ(Path(folder) / "faq.sqlite3")
        self.original = Passage("p1", "样本.pdf", 2, "原文记录：本次调查使用了问卷。")
        self.draft = FAQDraft(
            question="该睡眠研究使用什么方法？", answer="该研究使用问卷。",
            aliases=["研究用了怎样的调查办法？"], keywords=["睡眠研究", "调查"],
            scope="样本正文所述的研究", passage_id="p1", quote="本次调查使用了问卷。",
        )
        self.entry = verified_entry(self.draft, {"p1": self.original})

    def test_pending_published_and_disabled_with_paraphrase_and_duplicate(self):
        self.assertFalse(self.store.path.exists())
        self.assertEqual(self.store.search("睡眠研究", []), [])
        self.assertFalse(self.store.path.exists())
        self.assertEqual(self.store.import_drafts("样本.pdf", "v1", [self.entry, self.entry]), 1)
        self.assertEqual(self.store.import_drafts("样本.pdf", "v1", [self.entry]), 0)
        query = "研究用了怎样的调查办法？"
        self.assertEqual(self.store.search(query, []), [])
        (row,) = self.store.list_entries()
        self.assertTrue(self.store.change_status(row["id"], "published"))
        self.assertEqual(self.store.search(query, [])[0].passage.page, 2)
        self.assertTrue(self.store.change_status(row["id"], "disabled"))
        self.assertEqual(self.store.search(query, []), [])

    def test_new_source_version_invalidates_old_without_replay(self):
        self.store.import_drafts("样本.pdf", "v1", [self.entry])
        old = self.store.list_entries()[0]
        self.store.change_status(old["id"], "published")
        self.store.import_drafts("样本.pdf", "v2", [self.entry])
        self.assertEqual(self.store.search(self.entry.question, []), [])
        self.assertFalse(self.store.change_status(old["id"], "published"))
        with self.assertRaises(ValueError):
            self.store.import_drafts("样本.pdf", "v1", [self.entry])

    def test_new_entry_requires_an_exact_quote_from_the_chosen_passage(self):
        for change in ({"quote": "本次调查使用了访谈。"}, {"passage_id": "p2"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verified_entry(self.draft.model_copy(update=change), {"p1": self.original})

    def test_revising_published_entry_returns_it_to_review(self):
        self.store.import_drafts("样本.pdf", "v1", [self.entry])
        entry_id = self.store.list_entries()[0]["id"]
        self.store.change_status(entry_id, "published")
        updated = replace(self.entry, scope="只适用于该研究")
        self.assertTrue(self.store.revise(entry_id, "样本.pdf", "v1", updated))
        self.assertEqual(self.store.search(updated.question, []), [])
        self.store.change_status(entry_id, "published")
        self.assertEqual(self.store.search(updated.question, [])[0].scope, updated.scope)
