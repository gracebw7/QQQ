"""run_question wiring: routing, search, indexing, retrieval, and answering.

The real router, planner and answer functions run against a recording fake LLM;
arXiv, downloads, the vector store and PDF conversion are replaced by fakes.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import psycopg
import pymupdf
import pytest

from app import pipeline
from app.documents import download
from app.llm import LLMError
from app.schemas import (
    ABSTENTION_MESSAGE,
    AnswerTarget,
    RouterDecision,
    RouterStatus,
    SearchPlan,
)

QUESTION = "How much memory does LoRA save during fine-tuning?"
PASSAGE = "LoRA reduces GPU memory requirements by three times during fine-tuning."


class RecordingLLM:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def generate(self, *, system, user, schema):
        self.calls.append({"user": user, "schema": schema})
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def routed(question=QUESTION):
    return RouterDecision(status=RouterStatus.DISTILLED, distilled_question=question)


def plan(*queries):
    return SearchPlan(queries=[
        {"search_term": q, "arxiv_query": f"all:{q}", "max_results": 2} for q in queries
    ])


def answer(*claims):
    return AnswerTarget(status="answered", claims=[{"text": t, "citations": c} for t, c in claims])


def paper(document_id, **overrides):
    return {
        "document_id": document_id,
        "arxiv_id": document_id,
        "title": f"Paper {document_id}",
        "authors": ["A. Author"],
        "abstract": "Abstract.",
        "published": "2021-06-17T00:00:00+00:00",
        "pdf_url": f"https://arxiv.org/pdf/{document_id}",
        **overrides,
    }


def row(chunk_id, external_id="arxiv:2106.09685v2", content=PASSAGE, page_nums=(1,), similarity=0.9):
    return {
        "chunk_id": chunk_id, "external_id": external_id, "title": "LoRA",
        "content": content, "page_nums": list(page_nums), "similarity": similarity,
    }


@pytest.fixture
def stages(monkeypatch, tmp_path):
    """Replace external stages with fakes that record their calls."""
    monkeypatch.setattr(download, "CACHE_DIR", tmp_path)
    fakes = SimpleNamespace(
        search=MagicMock(side_effect=lambda query, k: [paper("2106.09685v2")]),
        download=MagicMock(return_value={"status": "downloaded", "error": None}),
        ingest=MagicMock(return_value=True),
        retrieve=MagicMock(return_value=[row(1), row(2, similarity=0.5)]),
    )
    monkeypatch.setattr(pipeline, "search_papers", fakes.search)
    monkeypatch.setattr(pipeline, "download_paper", fakes.download)
    monkeypatch.setattr(pipeline, "ensure_ingested", fakes.ingest)
    monkeypatch.setattr(pipeline, "retrieve_chunks", fakes.retrieve)
    return fakes


def test_answered_question_runs_every_stage(stages):
    llm = RecordingLLM(routed(), plan("LoRA memory"), answer(("LoRA saves memory.", ["S1"])))
    result = pipeline.run_question("  so, how much memory does LoRA save?  ", llm)
    assert [call["schema"] for call in llm.calls] == [RouterDecision, SearchPlan, AnswerTarget]
    stages.search.assert_called_once_with("all:LoRA memory", 2)
    stages.ingest.assert_called_once()
    stages.retrieve.assert_called_once_with(QUESTION, pipeline.DEFAULT_TOP_K)
    assert QUESTION in llm.calls[2]["user"]
    assert result.status == "answered"
    assert result.distilled_question == QUESTION
    assert result.message is None
    assert [c.text for c in result.claims] == ["LoRA saves memory."]
    assert [s.source_id for s in result.sources] == ["S1", "S2"]
    assert [p.document_id for p in result.papers] == ["2106.09685v2"]


def test_reframe_stops_before_searching(stages):
    message = "Which of these questions should I answer first?"
    llm = RecordingLLM(RouterDecision(status=RouterStatus.NEEDS_REFRAME, reframe_message=message))
    result = pipeline.run_question("What is LoRA? And DPO? And RLHF?", llm)
    assert result.status == "needs_reframe"
    assert result.message == message
    assert result.sources == []
    assert len(llm.calls) == 1
    stages.search.assert_not_called()
    stages.retrieve.assert_not_called()


def test_empty_retrieval_abstains_without_answer_call(stages):
    stages.retrieve.return_value = []
    llm = RecordingLLM(routed(), plan("LoRA"))
    result = pipeline.run_question(QUESTION, llm)
    assert result.status == "abstained"
    assert result.message == ABSTENTION_MESSAGE
    assert len(llm.calls) == 2


def test_model_abstention_is_passed_through(stages):
    llm = RecordingLLM(routed(), plan("LoRA"), AnswerTarget(status="abstained"))
    result = pipeline.run_question(QUESTION, llm)
    assert result.status == "abstained"
    assert result.claims == []
    assert result.message == ABSTENTION_MESSAGE
    assert len(result.sources) == 2


def test_papers_are_deduplicated_across_queries(stages):
    results = {"all:a": [paper("1"), paper("2")], "all:b": [paper("2"), paper("3")]}
    stages.search.side_effect = lambda query, k: results[query]
    llm = RecordingLLM(routed(), plan("a", "b"), AnswerTarget(status="abstained"))
    result = pipeline.run_question(QUESTION, llm)
    assert [p.document_id for p in result.papers] == ["1", "2", "3"]
    assert stages.download.call_count == 3


def test_one_failed_search_does_not_stop_the_others(stages):
    def search(query, k):
        if query == "all:a":
            raise RuntimeError("arXiv hiccup")
        return [paper("3")]

    stages.search.side_effect = search
    llm = RecordingLLM(routed(), plan("a", "b"), AnswerTarget(status="abstained"))
    assert [p.document_id for p in pipeline.run_question(QUESTION, llm).papers] == ["3"]


def test_all_searches_failing_raises(stages):
    stages.search.side_effect = RuntimeError("arXiv down")
    llm = RecordingLLM(routed(), plan("a", "b"))
    with pytest.raises(pipeline.SearchUnavailable):
        pipeline.run_question(QUESTION, llm)


def test_failed_downloads_are_listed_but_not_indexed(stages):
    stages.search.side_effect = lambda query, k: [paper("1"), paper("2")]
    stages.download.side_effect = [
        {"status": "failed", "error": "Download timed out"},
        {"status": "cached", "error": None},
    ]
    llm = RecordingLLM(routed(), plan("a"), AnswerTarget(status="abstained"))
    result = pipeline.run_question(QUESTION, llm)
    assert [(p.document_id, p.download_status, p.download_error) for p in result.papers] == [
        ("1", "failed", "Download timed out"), ("2", "cached", None),
    ]
    assert [c.args[0]["document_id"] for c in stages.ingest.call_args_list] == ["2"]


def test_conversion_failure_does_not_stop_the_batch(stages):
    stages.search.side_effect = lambda query, k: [paper("1"), paper("2")]
    stages.ingest.side_effect = [ValueError("unreadable PDF"), True]
    llm = RecordingLLM(routed(), plan("a"), AnswerTarget(status="abstained"))
    result = pipeline.run_question(QUESTION, llm)
    assert len(result.papers) == 2
    assert stages.ingest.call_count == 2


def test_database_errors_propagate(stages):
    stages.ingest.side_effect = psycopg.OperationalError("connection refused")
    llm = RecordingLLM(routed(), plan("a"))
    with pytest.raises(psycopg.OperationalError):
        pipeline.run_question(QUESTION, llm)


def test_llm_errors_propagate(stages):
    llm = RecordingLLM(LLMError("model unavailable"))
    with pytest.raises(LLMError):
        pipeline.run_question(QUESTION, llm)


def test_missing_model_configuration_is_reported_as_llm_error(monkeypatch):
    monkeypatch.setattr(pipeline, "get_llm", MagicMock(side_effect=ValueError("no API key")))
    with pytest.raises(LLMError, match="no API key"):
        pipeline.run_question(QUESTION)


# --- Sources ------------------------------------------------------------------


def write_pdf(path, page_texts):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 400, 700), text, fontsize=11)
    document.save(path)
    document.close()


def test_sources_are_labelled_in_retrieval_order_and_located(stages, tmp_path):
    write_pdf(tmp_path / "2106.09685v2.pdf", ["Front matter only.", f"Intro. {PASSAGE} More."])
    sources = pipeline.build_sources([
        row(7, page_nums=[1, 2], similarity=0.9),
        row(3, content="Text that is not in the PDF at all, anywhere.", page_nums=[1], similarity=0.4),
    ])
    first, second = sources
    assert (first.source_id, first.chunk_id, first.similarity) == ("S1", 7, 0.9)
    assert (first.document_id, first.page_num, first.highlighted) == ("2106.09685v2", 2, True)
    assert (second.source_id, second.page_num, second.highlighted) == ("S2", 1, False)


def test_sources_without_cached_pdf_have_no_document(stages):
    [source] = pipeline.build_sources([row(1, page_nums=[3])])
    assert source.document_id is None
    assert source.page_num == 3
    assert not source.highlighted


def test_non_arxiv_sources_have_no_document(stages):
    [source] = pipeline.build_sources([row(1, external_id="local:notes", page_nums=[])])
    assert source.document_id is None
    assert source.page_num is None


@pytest.mark.parametrize("external_id, expected", [
    ("arxiv:2106.09685v2", "2106.09685v2"),
    ("arxiv:hep-th_9901001v1", "hep-th_9901001v1"),
    ("arxiv:../etc/passwd", None),
    ("local:2106.09685v2", None),
    ("arxiv:", None),
])
def test_pdf_document_id(external_id, expected):
    assert pipeline.pdf_document_id(external_id) == expected


def test_external_id_round_trip():
    assert pipeline.pdf_document_id(pipeline.external_id_for("2106.09685v2")) == "2106.09685v2"


# --- Ingestion ----------------------------------------------------------------


@pytest.fixture
def store(monkeypatch):
    conn = MagicMock()
    conn.__enter__.return_value = conn
    conn.__exit__.return_value = False
    fakes = SimpleNamespace(
        conn=conn,
        get_document=MagicMock(return_value=None),
        parse_and_save=MagicMock(return_value=1),
        convert=MagicMock(return_value=SimpleNamespace(markdown="# T\n\nText.\n", page_lines=["p"])),
    )
    monkeypatch.setattr(pipeline.vec_func, "connect_db", lambda: conn)
    monkeypatch.setattr(pipeline.vec_func, "get_document", fakes.get_document)
    monkeypatch.setattr(pipeline.vec_func, "parse_and_save", fakes.parse_and_save)
    monkeypatch.setattr(pipeline, "pdf_to_markdown", fakes.convert)
    return fakes


def test_ensure_ingested_converts_and_saves_new_papers(store):
    item = paper("2106.09685v2")
    assert pipeline.ensure_ingested(item) is True
    store.get_document.assert_called_once_with(store.conn, "arxiv:2106.09685v2")
    store.convert.assert_called_once_with(item)
    store.parse_and_save.assert_called_once_with(
        "# T\n\nText.\n", "arxiv:2106.09685v2",
        title=item["title"], source=item["pdf_url"], page_lines=["p"],
    )


def test_ensure_ingested_skips_stored_papers(store):
    store.get_document.return_value = object()
    assert pipeline.ensure_ingested(paper("2106.09685v2")) is False
    store.convert.assert_not_called()
    store.parse_and_save.assert_not_called()


def test_ensure_ingested_tolerates_concurrent_insert(store):
    store.parse_and_save.side_effect = psycopg.errors.UniqueViolation("duplicate key")
    assert pipeline.ensure_ingested(paper("2106.09685v2")) is False
