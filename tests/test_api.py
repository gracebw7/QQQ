"""HTTP contracts with search and download services replaced by fakes."""

from unittest.mock import Mock

import psycopg
import pymupdf
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api_setup(monkeypatch, tmp_path, paper_data, response_data):
    from app import api

    search = Mock(return_value=[paper_data])
    download = Mock(return_value={"status": "downloaded", "error": None})
    monkeypatch.setattr(api, "search_papers", search)
    monkeypatch.setattr(api, "download_paper", download)
    monkeypatch.setattr(api, "CACHE_DIR", tmp_path)
    with TestClient(api.app) as client:
        yield client, search, download


def test_health_does_not_call_external_services(api_setup):
    """Health checks stay fast and independent of arXiv."""
    client, search, download = api_setup
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    search.assert_not_called()
    download.assert_not_called()


def test_search_returns_metadata_and_download_status(api_setup, response_data, tmp_path):
    """Search combines normalized metadata with a completed download."""
    client, search, download = api_setup
    response = client.post("/api/search", json={"query": "low-rank adaptation", "max_results": 3})
    assert response.status_code == 200
    assert response.json() == response_data
    assert str(tmp_path) not in response.text
    search.assert_called_once_with("low-rank adaptation", 3)
    download.assert_called_once()
    assert download.call_args.args[0] == search.return_value[0]


@pytest.mark.parametrize("payload", [{}, {"query": " "}, {"query": "LoRA", "max_results": 0}, {"query": "LoRA", "max_results": 21}])
def test_search_rejects_invalid_input_before_calling_services(api_setup, payload):
    """Invalid input must not trigger search or downloads."""
    client, search, download = api_setup
    assert client.post("/api/search", json=payload).status_code == 422
    search.assert_not_called()
    download.assert_not_called()


def test_search_returns_empty_results_without_downloading(api_setup):
    """No matches is a successful empty response."""
    client, search, download = api_setup
    search.return_value = []
    response = client.post("/api/search", json={"query": "unknown topic"})
    assert response.status_code == 200
    assert response.json()["papers"] == []
    download.assert_not_called()


@pytest.mark.parametrize("all_failed", [False, True])
def test_search_attempts_every_download_and_preserves_failures(api_setup, response_data, all_failed):
    """A failed PDF does not remove its metadata or stop the batch."""

    client, search, download = api_setup
    first = search.return_value[0]
    second_id = "2106.09685v1"
    second = {
        **first,
        "arxiv_id": second_id,
        "document_id": second_id,
        "pdf_url": f"https://arxiv.org/pdf/{second_id}",
    }
    search.return_value = [first, second]
    outcomes = [
        {"status": "failed", "error": "Download timed out"},
        {"status": "failed", "error": "Download timed out"}
        if all_failed else {"status": "downloaded", "error": None},
    ]
    download.side_effect = outcomes
    results = [
        {
            **paper,
            "published": paper["published"].replace("+00:00", "Z"),
            "download_status": outcome["status"],
            "download_error": outcome["error"],
        }
        for paper, outcome in zip([first, second], outcomes)
    ]
    response = client.post("/api/search", json={"query": "LoRA"})
    assert response.status_code == 200
    assert response.json()["papers"] == results
    assert [call.args[0] for call in download.call_args_list] == [first, second]


def test_search_translates_upstream_failure_to_502(api_setup):
    """An arXiv outage must not look like an empty search."""
    import arxiv

    client, search, download = api_setup
    search.side_effect = arxiv.HTTPError("https://export.arxiv.org/api/query", 1, 503)
    response = client.post("/api/search", json={"query": "LoRA"})
    assert response.status_code == 502
    assert response.json()["detail"]
    download.assert_not_called()


def test_pdf_endpoint_serves_cached_bytes(api_setup, tmp_path, pdf_bytes, document_id):
    """The viewer receives the cached PDF, not a filesystem path."""
    client, search, download = api_setup
    (tmp_path / f"{document_id}.pdf").write_bytes(pdf_bytes)
    response = client.get(f"/api/documents/{document_id}/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content == pdf_bytes
    search.assert_not_called()
    download.assert_not_called()


@pytest.fixture
def ask_setup(monkeypatch, ask_response_data):
    from app import api
    from app.schemas import AskResponse

    llm = object()
    run = Mock(return_value=AskResponse.model_validate(ask_response_data))
    monkeypatch.setattr(api, "run_ask", run)
    api.app.dependency_overrides[api.get_llm_dep] = lambda: llm
    with TestClient(api.app) as client:
        yield client, run, llm
    api.app.dependency_overrides.clear()


def test_ask_passes_request_and_llm_to_pipeline(ask_setup, ask_response_data):
    """The endpoint is thin: it forwards the validated request to the pipeline."""
    client, run, llm = ask_setup
    response = client.post("/api/ask", json={"query": "lora memory?", "max_papers": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["evidence"][0]["page_nums"] == [3]
    assert body["papers"][0]["ingest_status"] == "ingested"
    request, passed_llm = run.call_args.args
    assert (request.query, request.max_papers, request.top_k) == ("lora memory?", 2, 6)
    assert passed_llm is llm


def test_ask_returns_reframe_as_success(ask_setup):
    from app.schemas import AskResponse

    client, run, _ = ask_setup
    run.return_value = AskResponse(status="needs_reframe", query="hi", reframe_message="Ask one question.")
    response = client.post("/api/ask", json={"query": "hi"})
    assert response.status_code == 200
    assert response.json()["reframe_message"] == "Ask one question."


@pytest.mark.parametrize("payload", [{}, {"query": "LoRA", "max_papers": 0}, {"query": "LoRA", "max_papers": 21},
                                     {"query": "LoRA", "top_k": 0}])
def test_ask_rejects_invalid_controls(ask_setup, payload):
    client, run, _ = ask_setup
    assert client.post("/api/ask", json=payload).status_code == 422
    run.assert_not_called()


def _errors():
    import psycopg
    from app.llm import LLMError
    from app.pipeline import UpstreamError

    return [(LLMError("down"), 502), (UpstreamError("arxiv"), 502), (psycopg.OperationalError("no db"), 503)]


@pytest.mark.parametrize("error, status", _errors())
def test_ask_maps_stage_failures_to_http_errors(ask_setup, error, status):
    client, run, _ = ask_setup
    run.side_effect = error
    response = client.post("/api/ask", json={"query": "LoRA"})
    assert response.status_code == status
    assert response.json()["detail"]


@pytest.mark.parametrize("identifier", ["a" * 64, "invalid", "..%5Coutside", "%2e%2e%2foutside"])
def test_pdf_endpoint_rejects_missing_or_unsafe_paths(api_setup, identifier, tmp_path, pdf_bytes):
    """Missing IDs and traversal attempts cannot expose other files."""
    client, _, _ = api_setup
    (tmp_path.parent / "outside.pdf").write_bytes(pdf_bytes)
    assert client.get(f"/api/documents/{identifier}/pdf").status_code == 404


# --- Citation highlighting ----------------------------------------------------

PASSAGE = "LoRA reduces the number of trainable parameters by 10,000 times."


@pytest.fixture
def cited_pdf(tmp_path, document_id):
    """A cached two-page PDF whose second page contains PASSAGE."""
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Title page.")
    document.new_page().insert_textbox(pymupdf.Rect(72, 72, 400, 400), f"Intro. {PASSAGE} Outro.")
    document.save(tmp_path / f"{document_id}.pdf")
    document.close()
    return tmp_path / f"{document_id}.pdf"


@pytest.fixture
def chunk_lookup(monkeypatch, document_id):
    from app import api

    fake = Mock(return_value={
        "chunk_id": 5, "external_id": f"arxiv:{document_id}", "content": PASSAGE, "page_nums": [2],
    })
    monkeypatch.setattr(api, "load_chunk", fake)
    return fake


def highlight_count(pdf_bytes):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        return sum(1 for page in document for annot in page.annots() if annot.type[1] == "Highlight")


def test_pdf_with_chunk_highlights_cited_passage(api_setup, cited_pdf, chunk_lookup, document_id):
    client, _, _ = api_setup
    response = client.get(f"/api/documents/{document_id}/pdf", params={"chunk_id": 5})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert "inline" in response.headers["content-disposition"]
    assert highlight_count(response.content) == 1
    assert highlight_count(cited_pdf.read_bytes()) == 0
    chunk_lookup.assert_called_once_with(5)


def test_pdf_without_chunk_is_unchanged(api_setup, cited_pdf, chunk_lookup, document_id):
    client, _, _ = api_setup
    response = client.get(f"/api/documents/{document_id}/pdf")
    assert response.content == cited_pdf.read_bytes()
    chunk_lookup.assert_not_called()


@pytest.mark.parametrize("chunk", [None, {"external_id": "arxiv:2301.00001v1", "content": PASSAGE, "page_nums": [1]}])
def test_pdf_rejects_unknown_or_foreign_chunk(api_setup, cited_pdf, chunk_lookup, document_id, chunk):
    """A chunk must belong to the requested document."""
    client, _, _ = api_setup
    chunk_lookup.return_value = chunk
    assert client.get(f"/api/documents/{document_id}/pdf", params={"chunk_id": 5}).status_code == 404


def test_pdf_rejects_invalid_chunk_id(api_setup, cited_pdf, chunk_lookup, document_id):
    client, _, _ = api_setup
    assert client.get(f"/api/documents/{document_id}/pdf", params={"chunk_id": 0}).status_code == 422
    chunk_lookup.assert_not_called()


def test_chunk_lookup_database_failure_returns_503(api_setup, cited_pdf, chunk_lookup, document_id):
    client, _, _ = api_setup
    chunk_lookup.side_effect = psycopg.OperationalError("connection refused")
    response = client.get(f"/api/documents/{document_id}/pages/2", params={"chunk_id": 5})
    assert response.status_code == 503


def test_page_image_renders_with_and_without_highlight(api_setup, cited_pdf, chunk_lookup, document_id):
    client, _, _ = api_setup
    plain = client.get(f"/api/documents/{document_id}/pages/2")
    marked = client.get(f"/api/documents/{document_id}/pages/2", params={"chunk_id": 5})
    for response in (plain, marked):
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content.startswith(b"\x89PNG")
    assert plain.content != marked.content


@pytest.mark.parametrize("path", ["2106.09685v2/pages/3", "2106.09685v2/pages/0", "missing/pages/1", "..%2Foutside/pages/1"])
def test_page_image_rejects_missing_documents_and_pages(api_setup, cited_pdf, path):
    client, _, _ = api_setup
    assert client.get(f"/api/documents/{path}").status_code == 404
