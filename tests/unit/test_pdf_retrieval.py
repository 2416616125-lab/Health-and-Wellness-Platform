import unittest
from pathlib import Path
from unittest.mock import patch

from health_qa.infrastructure.retrieval.pdf import PageRows, Word, clean_pages, read_pdf


def word(text: str, left: int, right: int, top: int) -> Word:
    return Word(text, left, right, top, top + 10, top + 8)


class PDFRetrievalTest(unittest.TestCase):
    def test_columns_follow_reading_order_and_end_at_reference_section(self):
        rows = [[word("跨栏标题", 60, 540, 105)]]
        for index in range(6):
            right = "参 考 文 献" if index == 3 else f"右栏{index}" if index < 3 else f"[{index - 3}] 书目"
            rows.append([word(f"左栏{index}", 55, 272, 140 + index * 14),
                         word(right, 323, 539, 140 + index * 14)])
        pages = [
            PageRows(600, 800, rows),
            PageRows(600, 800, [[word("[8] 书目续页", 55, 538, 160)]]),
        ]
        result = list(clean_pages(pages))
        self.assertEqual(result[0], (2, [
            ["跨栏标题"],
            [f"左栏{index}" for index in range(6)],
            [f"右栏{index}" for index in range(3)],
        ]))
        self.assertEqual(result[1][1], [])
        with patch("health_qa.infrastructure.retrieval.pdf.read_layout", return_value=pages):
            chunks = read_pdf(Path("test.pdf"))
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(chunk.page == 1 for chunk in chunks))
        self.assertNotIn("右栏", chunks[1].text)

    def test_single_column_removes_marginal_and_journal_text_and_keeps_appendix(self):
        pages = [
            PageRows(600, 800, [
                [word("页眉导航 1", 60, 220, 30)],
                [word("DOI: 10.1000/test", 60, 220, 64)],
                [word("正文章节提及参考文献，但应保存。", 55, 520, 180)],
                [word("References", 55, 200, 320)],
                [word("[1] Example reference.", 55, 300, 340)],
                [word("· 101 ·", 273, 310, 760)],
            ]),
            PageRows(600, 800, [
                [word("页眉导航 2", 60, 220, 30)],
                [word("[2] Second reference.", 55, 300, 180)],
                [word("附录 A", 55, 100, 350)],
                [word("附录正文", 55, 530, 380)],
                [word("· 102 ·", 273, 310, 760)],
            ]),
        ]
        self.assertEqual(list(clean_pages(pages)), [
            (1, [["正文章节提及参考文献，但应保存。"]]),
            (1, [["附录 A", "附录正文"]]),
        ])
