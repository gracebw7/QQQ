"""Find a retrieved passage in its source PDF and highlight it.

Chunks are stored as Markdown produced by pymupdf4llm, so their text does not
match the PDF's text layer character for character (Markdown markup, ligatures,
hyphenation, line wraps, words split by style changes). Matching runs in three
steps:

1. Both sides become lowercase alphanumeric tokens, aligned with ``difflib`` to
   find runs of at least ``MIN_BLOCK`` matching tokens near the best run.
2. Small gaps between runs (a word hyphenated across lines) are filled, since a
   chunk is one contiguous stretch of text.
3. The ends are extended word by word with a character-level comparison, which
   catches words the tokenizer split differently (``**Lo** w- **R** ank``).

The PDF words that are matched become the highlight rectangles.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

MIN_BLOCK = 3  # shortest run of consecutive matching tokens that anchors a match
MIN_COVERAGE = 0.5  # fraction of the passage that must be found to highlight it
GAP_SLACK = 3  # extra page tokens tolerated in a gap (hyphenation, stray symbols)
HIGHLIGHT_COLOR = (1.0, 0.85, 0.0)

_MD_LINK_TARGET = re.compile(r"\]\([^)]*\)")
_HTML = re.compile(r"<!--.*?-->|<[^>]+>", re.DOTALL)  # pymupdf4llm emits <br>, <sup>, comments
_TOKEN = re.compile(r"[a-z0-9]+")

Block = tuple[int, int, int]  # (page token index, chunk token index, size)


class PageOutOfRange(ValueError):
    """Requested page does not exist in the PDF."""


@dataclass
class ChunkLocation:
    """Where a passage was found. ``page_num`` is 1-based; ``rects`` maps page -> line boxes."""

    page_num: int | None
    rects: dict[int, list[pymupdf.Rect]] = field(default_factory=dict)
    coverage: float = 0.0

    @property
    def found(self) -> bool:
        return bool(self.rects)


@dataclass
class _Selection:
    word_ids: set[int] = field(default_factory=set)
    covered: set[int] = field(default_factory=set)  # chunk token indices found


@dataclass
class _PageMatch:
    page_num: int
    words: list[tuple]
    owner: list[int]  # page token index -> word index
    blocks: list[Block] = field(default_factory=list)
    selection: _Selection = field(default_factory=_Selection)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


def _chunk_tokens(text: str) -> list[str]:
    return _tokens(_HTML.sub(" ", _MD_LINK_TARGET.sub("]", text)))


def _word_chars(word: tuple) -> str:
    return "".join(_tokens(word[4]))


def _extend(words: list[tuple], start: int, step: int, target: str) -> tuple[list[int], int]:
    """Walk words from ``start`` while their characters continue ``target``.

    ``step`` is -1 to walk backwards (matching the end of ``target``) or +1 to
    walk forwards (matching its start). Returns the matched word indices and the
    number of target characters they consumed.
    """
    consumed = 0
    matched: list[int] = []
    pending: list[int] = []  # punctuation-only words, kept only if followed by a match
    index = start
    while 0 <= index < len(words) and consumed < len(target):
        chars = _word_chars(words[index])
        if not chars:
            pending.append(index)
        else:
            if step < 0:
                ok = target[: len(target) - consumed].endswith(chars)
            else:
                ok = target.startswith(chars, consumed)
            if not ok:
                break
            consumed += len(chars)
            matched += pending + [index]
            pending = []
        index += step
    return matched, consumed


def _covered_by_chars(tokens: list[str], offset: int, consumed: int, from_end: bool) -> set[int]:
    """Chunk token indices (``offset``-based) fully inside the consumed characters."""
    covered = set()
    total = sum(len(t) for t in tokens)
    position = 0
    for i, token in enumerate(tokens):
        start, end = position, position + len(token)
        position = end
        inside = start >= total - consumed if from_end else end <= consumed
        if inside:
            covered.add(offset + i)
    return covered


def _select(match: _PageMatch, blocks: list[Block], chunk: list[str]) -> _Selection:
    """Turn matching blocks into highlighted words: fill small gaps, then extend the ends."""
    selection = _Selection()
    if not blocks:
        return selection
    owner = match.owner

    def add_run(first: Block, last: Block) -> None:
        selection.word_ids.update(range(owner[first[0]], owner[last[0] + last[2] - 1] + 1))

    run_start = blocks[0]
    for block in blocks:
        selection.covered.update(range(block[1], block[1] + block[2]))
    for previous, block in zip(blocks, blocks[1:]):
        page_gap = block[0] - (previous[0] + previous[2])
        chunk_gap = block[1] - (previous[1] + previous[2])
        if page_gap <= chunk_gap + GAP_SLACK:
            selection.covered.update(range(previous[1] + previous[2], block[1]))
        else:  # unrelated text sits between the two runs; keep them separate
            add_run(run_start, previous)
            run_start = block
    add_run(run_start, blocks[-1])

    first, last = blocks[0], blocks[-1]
    head, tail = chunk[: first[1]], chunk[last[1] + last[2]:]
    if head:
        ids, consumed = _extend(match.words, owner[first[0]] - 1, -1, "".join(head))
        selection.word_ids.update(ids)
        selection.covered |= _covered_by_chars(head, 0, consumed, from_end=True)
    if tail:
        ids, consumed = _extend(match.words, owner[last[0] + last[2] - 1] + 1, 1, "".join(tail))
        selection.word_ids.update(ids)
        selection.covered |= _covered_by_chars(tail, last[1] + last[2], consumed, from_end=False)
    return selection


def _match_page(page: pymupdf.Page, page_num: int, chunk: list[str], min_block: int) -> _PageMatch:
    # Unsorted words follow the content stream, which keeps two-column papers in
    # reading order; sorting by position would interleave the columns.
    words = page.get_text("words")
    page_tokens: list[str] = []
    owner: list[int] = []
    for index, word in enumerate(words):
        for token in _tokens(word[4]):
            page_tokens.append(token)
            owner.append(index)

    match = _PageMatch(page_num, words, owner)
    if not page_tokens:
        return match

    matcher = difflib.SequenceMatcher(None, page_tokens, chunk, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size >= min_block]
    if not blocks:
        return match

    # Keep only blocks near the longest run so stray phrases elsewhere on the page
    # are not highlighted.
    anchor = max(blocks, key=lambda b: b.size)
    n = len(chunk)
    low = anchor.a - anchor.b - n // 2
    high = anchor.a + (n - anchor.b) + n // 2
    match.blocks = [(b.a, b.b, b.size) for b in blocks if b.a >= low and b.a + b.size <= high]
    match.selection = _select(match, match.blocks, chunk)
    return match


def _line_rects(words: list[tuple], word_ids: set[int]) -> list[pymupdf.Rect]:
    """One rectangle per text line, covering the selected words on it."""
    lines: dict[tuple[int, int], pymupdf.Rect] = {}
    for word_id in sorted(word_ids):
        x0, y0, x1, y1, _, block_no, line_no, _ = words[word_id]
        key = (block_no, line_no)
        rect = pymupdf.Rect(x0, y0, x1, y1)
        lines[key] = lines[key] | rect if key in lines else rect
    return list(lines.values())


class _PageScanner:
    """Matches one passage against pages of an open PDF, caching each page's result."""

    def __init__(self, document: pymupdf.Document, chunk: list[str], min_block: int):
        self.document = document
        self.chunk = chunk
        self.min_block = min_block
        self.matches: dict[int, _PageMatch] = {}

    def scan(self, page_nums) -> _PageMatch | None:
        """Match the given 1-based pages and return the best match so far."""
        for page_num in page_nums:
            if 1 <= page_num <= self.document.page_count and page_num not in self.matches:
                self.matches[page_num] = _match_page(
                    self.document[page_num - 1], page_num, self.chunk, self.min_block
                )
        scored = [m for m in self.matches.values() if m.selection.covered]
        return max(scored, key=lambda m: len(m.selection.covered), default=None)

    def coverage(self, match: _PageMatch | None) -> float:
        return len(match.selection.covered) / len(self.chunk) if match else 0.0


def _split_part(match: _PageMatch | None, covered: set[int], chunk: list[str], min_block: int) -> _Selection:
    """The part of a passage found on a neighbouring page that the primary page lacks."""
    if match is None:
        return _Selection()
    extra = [b for b in match.blocks if not set(range(b[1], b[1] + b[2])) & covered]
    selection = _select(match, extra, chunk)
    selection.covered -= covered
    return selection if len(selection.covered) >= min_block else _Selection()


def locate_text(pdf_path: Path, text: str, page_hints: list[int] | None = None) -> ChunkLocation:
    """Find ``text`` in the PDF, trying the hinted 1-based pages before the rest.

    Returns the best page and per-line rectangles. A passage that continues onto
    the next or previous page is highlighted on both. When less than
    ``MIN_COVERAGE`` of the passage is found, no rectangles are returned and
    ``page_num`` falls back to the first hint.
    """
    hints = [p for p in dict.fromkeys(page_hints or []) if p >= 1]
    chunk = _chunk_tokens(text)
    fallback = ChunkLocation(page_num=hints[0] if hints else None)
    if not chunk:
        return fallback
    min_block = min(MIN_BLOCK, len(chunk))

    with pymupdf.open(pdf_path) as document:
        scanner = _PageScanner(document, chunk, min_block)
        primary = scanner.scan(hints)
        # Very short passages (a stray "4") match almost anywhere, so only trust hinted pages.
        if scanner.coverage(primary) < MIN_COVERAGE and len(chunk) >= MIN_BLOCK:
            primary = scanner.scan(range(1, document.page_count + 1))
        if primary is None:
            return fallback

        covered = set(primary.selection.covered)
        rects = {primary.page_num: _line_rects(primary.words, primary.selection.word_ids)}
        # A passage split by a page break: add the part found on a neighbouring page.
        neighbours = (primary.page_num - 1, primary.page_num + 1)
        scanner.scan(neighbours)
        for neighbour in neighbours:
            match = scanner.matches.get(neighbour)
            part = _split_part(match, covered, chunk, min_block)
            if part.covered:
                rects[neighbour] = _line_rects(match.words, part.word_ids)
                covered |= part.covered

    coverage = len(covered) / len(chunk)
    if coverage < MIN_COVERAGE:
        return ChunkLocation(page_num=fallback.page_num, coverage=coverage)
    return ChunkLocation(page_num=primary.page_num, rects=rects, coverage=coverage)


def _annotate(document: pymupdf.Document, location: ChunkLocation | None) -> None:
    if location is None:
        return
    for page_num, rects in location.rects.items():
        if rects and 1 <= page_num <= document.page_count:
            # Keep the page referenced: an annotation is unbound once its page is freed.
            page = document[page_num - 1]
            annot = page.add_highlight_annot(rects)
            annot.set_colors(stroke=HIGHLIGHT_COLOR)
            annot.update()


def highlighted_pdf(pdf_path: Path, location: ChunkLocation | None) -> bytes:
    """Return the PDF bytes with the located passage highlighted."""
    with pymupdf.open(pdf_path) as document:
        _annotate(document, location)
        return document.tobytes()


def render_page_png(
    pdf_path: Path, page_num: int, location: ChunkLocation | None = None, zoom: float = 2.0
) -> bytes:
    """Render one 1-based page as PNG, with the located passage highlighted."""
    with pymupdf.open(pdf_path) as document:
        if not 1 <= page_num <= document.page_count:
            raise PageOutOfRange(f"Page {page_num} is outside 1..{document.page_count}")
        _annotate(document, location)
        pixmap = document[page_num - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        return pixmap.tobytes("png")
