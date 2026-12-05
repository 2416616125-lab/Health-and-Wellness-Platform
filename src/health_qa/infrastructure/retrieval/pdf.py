import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median

import pdfplumber
from pdfminer.pdfexceptions import PDFException
from pdfplumber.utils import cluster_objects
from pdfplumber.utils.exceptions import PdfminerException
from pypdf import PdfWriter
from pypdf.errors import PdfReadError

from health_qa.domain.literature import Passage


HAN_SPACE = re.compile(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])")
PAGE_NUMBER = re.compile(r"[·•.\-–—\s]*(?:第\s*)?\d{1,5}(?:\s*/\s*\d+|\s*页)?[·•.\-–—\s]*")
JOURNAL = re.compile(r"杂志|学报|期刊|journal|j\s+chin", re.I)
ISSUE = re.compile(r"(?:19|20)\d\d\s*年|第\s*\d+\s*[卷期]|\bvol\.?\s*\d|\bno\.?\s*\d", re.I)
JOURNAL_CITATION = re.compile(
    r"^(?:[\[(]\s*)?(?:J\s+[A-Za-z]|[^。！？]{1,25}(?:学报|杂志)).*"
    r"(?:19|20)\d{2}.*\d{1,5}\s*[-–—~～]\s*\d{1,5}",
    re.I,
)
METADATA = re.compile(
    r"^[【\[]?\s*(?:DOI|ISSN|文章编号|收稿日期|修回日期|网络出版(?:时间|地址)|"
    r"基金项目|通信作者|通讯作者|作者简介|中图分类号|文献标识码)"
    r"(?:\s*[】\]:：]|\s+10\.)",
    re.I,
)
REFERENCES = re.compile(
    r"^(?:\d+(?:\.\d+)*[.、 ]*)?(?:[\[【(]\s*)?"
    r"(?:参\s*考\s*文\s*献|主要参考文献|references|bibliography)(?:\s*[\]】)])?"
    r"(?:\s*[:：]?\s*$|\s*[:：]?\s*(?:\[\s*1\s*\]|1[.、]\s)|\s*!\s*\"\d*#+)",
    re.I,
)
AFTER_REFERENCES = re.compile(
    r"^(?:(?:附录|补充材料)(?:[A-Z0-9]|[:：\s]|$)|(?:appendix|supplementary\s+material)\b|abstract\s*(?:[:：]|$))",
    re.I,
)


@dataclass(frozen=True)
class Word:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    baseline: float


@dataclass(frozen=True)
class PageRows:
    width: float
    height: float
    rows: list[list[Word]]


def _line(words: list[Word]) -> str:
    return HAN_SPACE.sub("", " ".join(word.text for word in words)).strip()


def _read_layout(source: Path | BytesIO) -> list[PageRows]:
    pages = []
    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            words = [
                Word(
                    word["text"], word["x0"], word["x1"], word["top"], word["bottom"],
                    -median(char["matrix"][5] for char in word["chars"])
                    if not page.rotation else word["bottom"],
                )
                for word in page.dedupe_chars(tolerance=0.8, extra_attrs=()).extract_words(
                    x_tolerance=2, y_tolerance=2, return_chars=True,
                )
                if word["upright"] and word["text"].strip()
            ]
            rows = [
                sorted(row, key=lambda word: word.x0)
                for row in cluster_objects(words, lambda word: word.baseline, tolerance=2.5)
            ]
            pages.append(PageRows(page.width, page.height, rows))
            page.close()
    return pages


def read_layout(path: Path) -> list[PageRows]:
    try:
        pages = _read_layout(path)
    except (PDFException, PdfminerException):
        # Some legacy journal PDFs require rebuilding their cross-reference table.
        try:
            with BytesIO() as repaired:
                PdfWriter(clone_from=path).write(repaired)
                repaired.seek(0)
                pages = _read_layout(repaired)
        except (PDFException, PdfminerException) as error:
            raise PdfReadError(str(error)) from error
    raw = " ".join(word.text for page in pages for row in page.rows for word in row)
    if raw.count("(cid:") >= 50 and not re.search(r"[\u3400-\u9fff]", raw):
        raise PdfReadError("PDF 文字层的字形映射损坏，无法可靠提取正文。")
    return pages


def _margin_key(row: list[Word], height: float) -> tuple[str, str] | None:
    top = min(word.top for word in row)
    bottom = max(word.bottom for word in row)
    zone = "top" if top < height * 0.13 else "bottom" if bottom > height * 0.87 else None
    if zone is None:
        return None
    line = unicodedata.normalize("NFKC", _line(row))
    return zone, re.sub(r"\d+", "#", re.sub(r"\s+", "", line)).casefold()


def _body_rows(page: PageRows, repeated: set[tuple[str, str]]) -> list[list[Word]]:
    rows = []
    for row in page.rows:
        text = unicodedata.normalize("NFKC", _line(row))
        key = _margin_key(row, page.height)
        if not text:
            continue
        if key and (key in repeated or PAGE_NUMBER.fullmatch(text) or (
            ISSUE.search(text) and (JOURNAL.search(text) or len(text) <= 45)
        ) or (
            JOURNAL.search(text) and len(text) <= 37
            and not re.search(r"[。！？；：，]", text)
        )):
            continue
        if METADATA.match(text) and not re.search(r"摘要|关键词|Abstract|Keywords", text, re.I):
            continue
        if JOURNAL_CITATION.match(text) and min(word.top for word in row) < page.height * 0.5:
            continue
        rows.append(row)
    return rows


def _columns(row: list[Word], gutter: float, gap: float) -> tuple[list[Word], list[Word]] | None:
    left = [word for word in row if word.x1 <= gutter]
    right = [word for word in row if word.x0 >= gutter]
    if len(left) + len(right) != len(row):
        return None
    if left and right and right[0].x0 - left[-1].x1 < gap:
        return None
    return left, right


def _find_gutter(rows: list[list[Word]], width: float) -> float | None:
    candidates = [width * index / 100 for index in range(42, 59)]
    gap = max(8, width * 0.016)
    scored = []
    for gutter in candidates:
        left_rows, right_rows, paired, crossing = [], [], 0, 0
        for row in rows:
            columns = _columns(row, gutter, gap)
            if columns is None:
                crossing += 1
                continue
            left, right = columns
            left_body = left and left[-1].x1 - left[0].x0 > width * 0.17
            right_body = right and right[-1].x1 - right[0].x0 > width * 0.17 and right[0].x0 - gutter < width * 0.085
            if left_body:
                left_rows.append(left[0].top)
            if right_body:
                right_rows.append(right[0].top)
            paired += bool(left_body and right_body and right[0].x0 - gutter < width * 0.05)
        if min(len(left_rows), len(right_rows)) < 4:
            continue
        overlap = min(max(left_rows), max(right_rows)) - max(min(left_rows), min(right_rows))
        strength = len(left_rows) + len(right_rows) - crossing
        if overlap >= 30 and (paired >= 3 or strength >= 12):
            scored.append((paired, strength, -abs(gutter - width / 2), gutter))
    return max(scored)[-1] if scored else None


def _reading_regions(rows: list[list[Word]], width: float, gutter: float | None) -> list[list[str]]:
    if gutter is None:
        return [[_line(row) for row in rows]]
    regions = []
    left_lines, right_lines, spanning_lines = [], [], []
    gap = max(8, width * 0.016)
    for row in rows:
        columns = _columns(row, gutter, gap)
        if columns is None:
            regions.extend(block for block in (left_lines, right_lines) if block)
            left_lines, right_lines = [], []
            spanning_lines.append(_line(row))
            continue
        if spanning_lines:
            regions.append(spanning_lines)
            spanning_lines = []
        left, right = columns
        if left:
            left_lines.append(_line(left))
        if right:
            right_lines.append(_line(right))
    regions.extend(block for block in (left_lines, right_lines, spanning_lines) if block)
    return regions


def clean_pages(pages: list[PageRows]):
    occurrences = Counter(
        key for page in pages for key in {_margin_key(row, page.height) for row in page.rows}
        if key is not None
    )
    repeated = {key for key, count in occurrences.items() if count >= 2}
    in_references = False
    for page in pages:
        rows = _body_rows(page, repeated)
        gutter = _find_gutter(rows, page.width)
        regions = []
        for region in _reading_regions(rows, page.width, gutter):
            kept = []
            for line in region:
                normalized = unicodedata.normalize("NFKC", line)
                if REFERENCES.match(normalized):
                    in_references = True
                    continue
                if in_references and AFTER_REFERENCES.match(normalized):
                    in_references = False
                if not in_references:
                    kept.append(line)
            if kept:
                regions.append(kept)
        yield (2 if gutter is not None else 1), regions


def read_pdf(path: Path) -> list[Passage]:
    passages = []
    for page_number, (_, regions) in enumerate(clean_pages(read_layout(path)), start=1):
        for region_number, lines in enumerate(regions, start=1):
            text = HAN_SPACE.sub("", " ".join(" ".join(lines).split()))
            start = 0
            while start < len(text):
                end = min(start + 420, len(text))
                if end < len(text):
                    boundary = max(text.rfind(mark, start + 280, end) for mark in "。！？；")
                    if boundary != -1:
                        end = boundary + 1
                chunk = text[start:end].strip()
                if any(character.isalpha() for character in chunk):
                    passage_id = sha256(
                        f"layout-v1\0{path.name}\0{page_number}\0{region_number}\0{start}\0{chunk}".encode()
                    ).hexdigest()
                    passages.append(Passage(passage_id, path.name, page_number, chunk))
                if end == len(text):
                    break
                start = end - 60
    return passages
