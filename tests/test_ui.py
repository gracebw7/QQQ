"""User-facing search behavior in Streamlit's simulated app."""

import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    path = Path(__file__).resolve().parents[1] / "main.py"
    return AppTest.from_file(str(path), default_timeout=10)


def submit(ui, query="low-rank adaptation"):
    ui.text_input[0].set_value(query)
    ui.button[0].click().run()
    assert not ui.exception


def visible_text(ui):
    elements = ("markdown", "text", "caption", "title", "header", "subheader", "error", "warning", "info")
    return "\n".join(str(element.value) for kind in elements for element in ui.get(kind))


def link_urls(ui):
    return {element.proto.url for element in ui.get("link_button")}


def test_ui_renders_search_controls_without_requesting_data(ui, mock_http):
    """Opening the app must not start a search."""
    requests = mock_http(lambda request: pytest.fail("Search ran before submission"))
    ui.run()
    assert not ui.exception
    assert ui.text_input[0].label == "Ask a research question"
    assert ui.number_input[0].value == 5
    assert ui.number_input[0].min == 1
    assert ui.number_input[0].max == 20
    assert ui.button[0].label == "Ask"
    assert requests == []


def test_ui_submits_selected_limit_and_displays_results(ui, mock_http, ask_response_data):
    """The UI sends the selected controls and displays returned paper details."""
    requests = mock_http(lambda request: httpx.Response(200, json=ask_response_data))
    ui.run()
    ui.number_input[0].set_value(2)
    submit(ui)
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:8000/api/ask"
    assert json.loads(request.content) == {"query": "low-rank adaptation", "max_papers": 2}
    assert request.extensions["timeout"]["read"] > 0
    paper = ask_response_data["papers"][0]
    text = visible_text(ui)
    assert paper["title"] in text
    assert all(author in text for author in paper["authors"])
    assert paper["abstract"] in text
    assert len(ui.expander) >= 1
    assert f"http://127.0.0.1:8000/api/documents/{paper['document_id']}/pdf" in link_urls(ui)


def test_ui_rerender_keeps_results_without_repeating_search(ui, mock_http, ask_response_data):
    """Session state prevents duplicate searches after ordinary rerenders."""
    requests = mock_http(lambda request: httpx.Response(200, json=ask_response_data))
    ui.run()
    submit(ui)
    ui.run()
    assert not ui.exception
    assert len(requests) == 1
    assert ask_response_data["papers"][0]["title"] in visible_text(ui)


def test_ui_blank_input_shows_validation_without_request(ui, mock_http):
    """Give immediate feedback before contacting the backend."""
    requests = mock_http(lambda request: pytest.fail("Blank input reached the backend"))
    ui.run()
    submit(ui, "   ")
    assert len(ui.error) + len(ui.warning) > 0
    assert requests == []


def test_ui_empty_results_shows_no_results_message(ui, mock_http, ask_response_data):
    """A successful empty search needs an explicit message."""
    ask_response_data.update(papers=[], evidence=[])
    mock_http(lambda request: httpx.Response(200, json=ask_response_data))
    ui.run()
    submit(ui, "LoRA")
    assert "no papers found" in visible_text(ui).lower()


def test_ui_failed_download_keeps_metadata_and_source_link(ui, mock_http, ask_response_data):
    """Users can still access the source when local downloading fails."""
    paper = ask_response_data["papers"][0]
    paper.update(download_status="failed", download_error="Download timed out", ingest_status="skipped")
    ask_response_data["evidence"] = []
    mock_http(lambda request: httpx.Response(200, json=ask_response_data))
    ui.run()
    submit(ui)
    assert paper["title"] in visible_text(ui)
    assert "PDF could not be downloaded" in visible_text(ui)
    assert paper["pdf_url"] in link_urls(ui)
    assert not any("/api/documents/" in url for url in link_urls(ui))


@pytest.mark.parametrize("failure", ["connection", "timeout", "upstream"])
def test_ui_shows_backend_failure_without_crashing(ui, mock_http, failure):
    """Connection errors, timeouts, and failed searches are visible errors."""
    def respond(request):
        if failure == "connection":
            raise httpx.ConnectError("Backend unavailable", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("Backend timed out", request=request)
        return httpx.Response(502, json={"detail": "arXiv is unavailable"})

    mock_http(respond)
    ui.run()
    submit(ui)
    assert len(ui.error) > 0


def test_ui_uses_configured_backend_url(ui, monkeypatch, mock_http, ask_response_data):
    """API_BASE_URL controls both search requests and cached PDF links."""
    monkeypatch.setenv("API_BASE_URL", "http://localhost:9000")
    requests = mock_http(lambda request: httpx.Response(200, json=ask_response_data))
    ui.run()
    submit(ui)
    assert str(requests[0].url) == "http://localhost:9000/api/ask"
    assert f"http://localhost:9000/api/documents/{ask_response_data['papers'][0]['document_id']}/pdf" in link_urls(ui)


def test_ui_shows_distilled_question_and_evidence_with_page_link(ui, mock_http, ask_response_data):
    """Evidence cards show the chunk and open the cached PDF at its page."""
    mock_http(lambda request: httpx.Response(200, json=ask_response_data))
    ui.run()
    submit(ui)
    text = visible_text(ui)
    evidence = ask_response_data["evidence"][0]
    assert ask_response_data["distilled_question"] in text
    assert evidence["content"] in text and "[S1]" in text
    assert f"http://127.0.0.1:8000/api/documents/{evidence['document_id']}/pdf#page=3" in link_urls(ui)


def test_ui_shows_reframe_message_instead_of_results(ui, mock_http):
    """A question the router cannot use is sent back to the user."""
    mock_http(lambda request: httpx.Response(200, json={
        "status": "needs_reframe", "query": "hi", "reframe_message": "Which question first?",
        "distilled_question": None, "queries": [], "papers": [], "evidence": [],
    }))
    ui.run()
    submit(ui, "hi")
    assert "Which question first?" in visible_text(ui)
    assert not link_urls(ui)


def test_ui_shows_ingest_failure_on_paper(ui, mock_http, ask_response_data):
    """A paper that downloaded but could not be processed says so."""
    ask_response_data["papers"][0].update(ingest_status="failed", ingest_error="No text found")
    mock_http(lambda request: httpx.Response(200, json=ask_response_data))
    ui.run()
    submit(ui)
    assert "No text found" in visible_text(ui)
