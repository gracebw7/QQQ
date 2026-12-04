"""run_ask glue: every external stage is replaced by a fake."""

from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from app import pipeline
from app.llm import LLMError
from app.schemas import (
    AskRequest,
    RouterDecision,
    RouterStatus,
    SearchPlan,
    SearchQuery,
)


class RecordingLLM:
    """Stands in for StructuredLLM: returns canned outputs in order."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def generate(self, *, system, user, schema):
        self.calls.append({"user": user, "schema": schema})
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


QUESTION = "How does LoRA reduce training memory?"


def distilled():
    return RouterDecision(status=RouterStatus.DISTILLED, distilled_question=QUESTION)


def plan(*queries):
    return SearchPlan(queries=[
        SearchQuery(search_term=f"term {i}", arxiv_query=q, max_results=3)
        for i, q in enumerate(queries or ["abs:lora"])
    ])


def make_paper(paper_data, arxiv_id):
    document_id = arxiv_id.replace("/", "_")
    return {**paper_data, "arxiv_id": arxiv_id, "document_id": document_id,
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}"}


@pytest.fixture
def fakes(monkeypatch, paper_data):
    connection = object()

    @contextmanager
    def connect():
        yield connection

    papers = [make_paper(paper_data, f"2401.0000{i}v1") for i in range(1, 4)]
    stubs = {
        "search_papers": Mock(return_value=papers),
        "download_paper": Mock(return_value={"status": "downloaded", "error": None}),
        "ingest_paper": Mock(side_effect=lambda p: (int(p["arxiv_id"][9]), True)),
        "embed_query": Mock(return_value=[0.1] * 384),
        "search_chunks": Mock(return_value=[]),
        "connect_db": connect,
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(pipeline, name, stub)
    stubs["papers"] = papers
    stubs["connection"] = connection
    return stubs


def test_reframe_returns_early_without_searching(fakes):
    llm = RecordingLLM(RouterDecision(
        status=RouterStatus.NEEDS_REFRAME, reframe_message="Which one first?"))
    response = pipeline.run_ask(AskRequest(query="LoRA? GaLore? DoRA?"), llm)
    assert response.status == "needs_reframe"
    assert response.reframe_message == "Which one first?"
    assert response.papers == [] and response.evidence == []
    assert len(llm.calls) == 1
    fakes["search_papers"].assert_not_called()


def test_empty_question_is_reframed_without_llm(fakes):
    llm = RecordingLLM()
    response = pipeline.run_ask(AskRequest(query="   "), llm)
    assert response.status == "needs_reframe"
    assert llm.calls == []


def test_distilled_question_drives_planner_and_searches(fakes):
    llm = RecordingLLM(distilled(), plan('abs:"low-rank adaptation"', "abs:memory"))
    response = pipeline.run_ask(AskRequest(query="lora memory??", max_papers=20), llm)
    assert llm.calls[1]["user"] == QUESTION
    assert response.distilled_question == QUESTION
    assert [q.arxiv_query for q in response.queries] == ['abs:"low-rank adaptation"', "abs:memory"]
    assert [c.args for c in fakes["search_papers"].call_args_list] == [
        ('abs:"low-rank adaptation"', 3), ("abs:memory", 3)
    ]


def test_results_are_deduplicated_across_queries_and_capped(fakes):
    papers = fakes["papers"]
    fakes["search_papers"].side_effect = [papers[:2], papers[1:]]
    llm = RecordingLLM(distilled(), plan("q1", "q2"))
    response = pipeline.run_ask(AskRequest(query="q", max_papers=3), llm)
    assert [p.arxiv_id for p in response.papers] == [p["arxiv_id"] for p in papers]

    fakes["search_papers"].reset_mock(side_effect=True)
    fakes["search_papers"].return_value = papers
    llm = RecordingLLM(distilled(), plan("q1", "q2"))
    response = pipeline.run_ask(AskRequest(query="q", max_papers=2), llm)
    assert len(response.papers) == 2
    assert fakes["search_papers"].call_count == 1  # cap reached, second query skipped


def test_one_failing_query_is_skipped_but_all_failing_raises(fakes):
    papers = fakes["papers"]
    fakes["search_papers"].side_effect = [RuntimeError("503"), papers]
    response = pipeline.run_ask(AskRequest(query="q"), RecordingLLM(distilled(), plan("q1", "q2")))
    assert len(response.papers) == 3

    fakes["search_papers"].side_effect = RuntimeError("503")
    with pytest.raises(pipeline.UpstreamError):
        pipeline.run_ask(AskRequest(query="q"), RecordingLLM(distilled(), plan("q1", "q2")))


def test_failed_download_is_skipped_and_failed_ingest_does_not_stop_batch(fakes):
    fakes["download_paper"].side_effect = [
        {"status": "failed", "error": "timeout"},
        {"status": "cached", "error": None},
        {"status": "downloaded", "error": None},
    ]
    fakes["ingest_paper"].side_effect = [ValueError("bad pdf"), (3, False)]
    response = pipeline.run_ask(AskRequest(query="q"), RecordingLLM(distilled(), plan()))
    assert [(p.download_status, p.ingest_status) for p in response.papers] == [
        ("failed", "skipped"), ("cached", "failed"), ("downloaded", "cached")
    ]
    assert response.papers[1].ingest_error == "bad pdf"
    assert fakes["ingest_paper"].call_count == 2
    assert fakes["search_chunks"].call_args.kwargs["document_ids"] == [3]


def test_evidence_is_limited_to_this_search_and_labelled(fakes):
    fakes["search_chunks"].return_value = [
        dict(chunk_id=7, document_id=2, start_line=5, end_line=6, content="Best.",
             external_id="arxiv:2401.00002v1", title="Paper 2", source=None,
             page_nums=[2, 3], similarity=0.9),
        dict(chunk_id=8, document_id=1, start_line=9, end_line=9, content="Next.",
             external_id="arxiv:2401.00001v1", title="Paper 1", source=None,
             page_nums=[], similarity=0.5),
    ]
    response = pipeline.run_ask(AskRequest(query="q", top_k=4), RecordingLLM(distilled(), plan()))
    fakes["embed_query"].assert_called_once_with(QUESTION)
    args, kwargs = fakes["search_chunks"].call_args
    assert args == (fakes["connection"], [0.1] * 384)
    assert kwargs == {"limit": 4, "document_ids": [1, 2, 3]}
    assert [(e.source_id, e.document_id, e.page_nums) for e in response.evidence] == [
        ("S1", "2401.00002v1", [2, 3]), ("S2", "2401.00001v1", [])
    ]


def test_no_stored_papers_skips_retrieval(fakes):
    fakes["download_paper"].return_value = {"status": "failed", "error": "x"}
    response = pipeline.run_ask(AskRequest(query="q"), RecordingLLM(distilled(), plan()))
    assert response.status == "ok" and response.evidence == []
    fakes["embed_query"].assert_not_called()
    fakes["search_chunks"].assert_not_called()


def test_llm_failure_propagates(fakes):
    with pytest.raises(LLMError):
        pipeline.run_ask(AskRequest(query="q"), RecordingLLM(LLMError("down")))
    fakes["search_papers"].assert_not_called()
