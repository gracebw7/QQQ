"""Locating retrieved passages in PDFs and drawing highlights."""

import pymupdf
import pytest

from app.documents.highlight import (
    PageOutOfRange,
    highlighted_pdf,
    locate_text,
    render_page_png,
)

INTRO = "Introduction text that nobody cites in this example document."
CITED = (
    "We propose GaLore, a memory-efficient pre-training and fine-tuning strategy "
    "for large language models. Our approach reduces memory usage by up to 65.5% "
    "in optimizer states while maintaining both efficiency and performance."
)
AFTER = "Unrelated closing remarks follow the cited passage here."
BOX = pymupdf.Rect(72, 72, 320, 700)

# Same passage as pymupdf4llm Markdown: markup, a link, and different line breaks.
CITED_MARKDOWN = (
    "We propose **GaLore**, a memory-efficient pre-training and\n"
    "fine-tuning strategy for _large language models_. Our approach reduces memory usage "
    "by up to 65.5% in [optimizer states](#sec-3) while maintaining both efficiency and performance."
)


def make_pdf(path, pages):
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(BOX, text, fontsize=11)
    document.save(path)
    document.close()
    return path


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "paper.pdf", [INTRO, f"{INTRO} {CITED} {AFTER}", AFTER])


def word_rects(path, page_num, text):
    """Rects of the PDF words that make up ``text`` on a page."""
    with pymupdf.open(path) as document:
        return [r for r in document[page_num - 1].search_for(text)]


def test_markdown_passage_is_located_on_its_page(pdf):
    location = locate_text(pdf, CITED_MARKDOWN, page_hints=[2])
    assert location.page_num == 2
    assert location.found
    assert location.coverage == pytest.approx(1.0)
    assert list(location.rects) == [2]


def test_highlight_covers_the_passage_and_not_its_neighbours(pdf):
    location = locate_text(pdf, CITED_MARKDOWN, page_hints=[2])
    rects = location.rects[2]
    for needle in ("We propose", "GaLore", "efficiency and performance"):
        target = word_rects(pdf, 2, needle)[0]
        assert any(r.intersects(target) for r in rects), needle
    for needle in ("Introduction text", "closing remarks"):
        target = word_rects(pdf, 2, needle)[0]
        assert not any(r.contains(target) for r in rects), needle


def test_wrong_page_hint_falls_back_to_scanning_every_page(pdf):
    location = locate_text(pdf, CITED_MARKDOWN, page_hints=[3])
    assert location.page_num == 2
    assert location.found


def test_passage_split_across_pages_is_highlighted_on_both(tmp_path):
    first, second = CITED[:110], CITED[110:]
    path = make_pdf(tmp_path / "split.pdf", [f"{INTRO} {first}", f"{second} {AFTER}"])
    location = locate_text(path, CITED_MARKDOWN, page_hints=[1, 2])
    assert location.page_num in (1, 2)
    assert set(location.rects) == {1, 2}
    assert location.coverage > 0.9


def test_missing_passage_returns_hint_without_rects(pdf):
    location = locate_text(pdf, "Convolutional networks classify images of cats and dogs.", [3])
    assert location.page_num == 3
    assert not location.found
    assert location.rects == {}


@pytest.mark.parametrize("text", ["", "  **  ", "\n"])
def test_empty_passage_is_not_located(pdf, text):
    location = locate_text(pdf, text, [2])
    assert location.page_num == 2
    assert not location.found


def test_highlighted_pdf_adds_highlight_annotation(pdf):
    location = locate_text(pdf, CITED_MARKDOWN, [2])
    data = highlighted_pdf(pdf, location)
    with pymupdf.open(stream=data, filetype="pdf") as document:
        assert [a.type[1] for a in document[1].annots()] == ["Highlight"]
        assert list(document[0].annots()) == []


def test_highlighted_pdf_leaves_cached_file_unchanged(pdf):
    before = pdf.read_bytes()
    highlighted_pdf(pdf, locate_text(pdf, CITED_MARKDOWN, [2]))
    assert pdf.read_bytes() == before


def test_render_page_png_with_and_without_highlight(pdf):
    location = locate_text(pdf, CITED_MARKDOWN, [2])
    plain = render_page_png(pdf, 2)
    marked = render_page_png(pdf, 2, location)
    assert plain.startswith(b"\x89PNG\r\n\x1a\n")
    assert marked.startswith(b"\x89PNG\r\n\x1a\n")
    assert plain != marked


@pytest.mark.parametrize("page_num", [0, 4, -1])
def test_render_page_rejects_missing_pages(pdf, page_num):
    with pytest.raises(PageOutOfRange):
        render_page_png(pdf, page_num)


def test_hyphenated_and_style_split_words_are_highlighted(tmp_path):
    """Line-end hyphenation in the PDF and Markdown style splits do not leave gaps."""
    path = tmp_path / "hyphen.pdf"
    document = pymupdf.open()
    page = document.new_page()
    lines = [
        "Earlier text that is not cited at all.",
        "We propose Low-Rank Adaptation, which freezes the pre-",
        "trained model weights and injects trainable rank decomposition",
        "matrices into each layer. Unrelated closing words come here.",
    ]
    for row, line in enumerate(lines):
        page.insert_text((72, 100 + 16 * row), line, fontsize=11)
    document.save(path)
    document.close()

    markdown = (
        "We propose **Lo** w- **R** ank **A** daptation, which freezes the pretrained "
        "model weights and injects trainable rank decomposition matrices into each layer."
    )
    location = locate_text(path, markdown, [1])
    assert location.coverage == pytest.approx(1.0)
    rects = location.rects[1]
    with pymupdf.open(path) as document:
        words = {w[4]: pymupdf.Rect(w[:4]) for w in document[0].get_text("words")}
    for word in ("We", "Low-Rank", "Adaptation,", "pre-", "trained", "layer."):
        assert any(r.intersects(words[word]) for r in rects), word
    for word in ("Earlier", "Unrelated", "closing"):
        assert not any(r.contains(words[word]) for r in rects), word


def test_tiny_passage_only_searches_hinted_pages(pdf):
    """A one-word passage would match anywhere, so other pages are not scanned."""
    location = locate_text(pdf, "GaLore", page_hints=[1])
    assert location.page_num == 1
    assert not location.found
