"""User-facing ask, answer, and citation-viewer behavior in Streamlit's simulated app."""

import copy
import json
from pathlib import Path

import httpx
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

QUESTION = "How many parameters does LoRA train?"
PAGE_PNG = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False).tobytes("png")
ABSTAIN = "Unable to find an answer in desired database documents."
DOC = "2106.09685v2"


def evidence_item(source_id, chunk_id, page_num=4, highlighted=True):
    return {
        "source_id": source_id,
        "chunk_id": chunk_id,
        "document_id": DOC,
        "arxiv_id": DOC,
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "content": f"Evidence passage {source_id} about trainable parameters.",
        "start_line": 10,
        "end_line": 11,
        "page_nums": [page_num],
        "similarity": 0.8,
        "page_num": page_num,
        "highlighted": highlighted,
    }


@pytest.fixture
def answered(ask_response_data):
    """An /api/ask response with a cited answer over three evidence passages."""
    return {
        **ask_response_data,
        "query": QUESTION,
        "evidence": [evidence_item("S1", 11, page_num=2), evidence_item("S2", 12), evidence_item("S3", 13)],
        "answer": {
            "decision": "answer",
            "claims": [
                {"text": "LoRA reduces trainable parameters by 10,000 times.", "citations": ["S2"]},
                {"text": "LoRA adds no inference latency.", "citations": ["S2", "S1"]},
            ],
        },
    }


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    path = Path(__file__).resolve().parents[1] / "main.py"
    return AppTest.from_file(str(path), default_timeout=10)


@pytest.fixture
def backend(mock_http):
    """Serve /api/ask from ``backend.ask`` and page images / PDFs for the viewer."""

    class Backend:
        ask = None

        def handle(self, request):
            if request.url.path == "/api/ask":
                return self.ask if isinstance(self.ask, httpx.Response) else httpx.Response(200, json=self.ask)
            if "/pages/" in request.url.path:
                return httpx.Response(200, content=PAGE_PNG, headers={"content-type": "image/png"})
            return httpx.Response(200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"})

    fake = Backend()
    fake.requests = mock_http(fake.handle)
    return fake


def ask(ui, question=QUESTION):
    ui.text_area[0].set_value(question)
    ui.button(key="ask").click().run()
    assert not ui.exception


def visible_text(ui):
    elements = ("markdown", "text", "caption", "title", "header", "subheader", "error", "warning", "info")
    return "\n".join(str(element.value) for kind in elements for element in ui.get(kind))


def link_urls(ui):
    return {element.proto.url for element in ui.get("link_button")}


def urls(requests):
    return [str(request.url) for request in requests]


def viewer_url(chunk_id, page, base="http://127.0.0.1:8000"):
    return f"{base}/api/documents/{DOC}/pages/{page}?chunk_id={chunk_id}"


# --- Asking -------------------------------------------------------------------------


def test_ui_renders_ask_form_without_requesting_data(ui, mock_http):
    """Opening the app must not start a question."""
    requests = mock_http(lambda request: pytest.fail("Request sent before submission"))
    ui.run()
    assert not ui.exception
    assert ui.text_area[0].label == "Ask a research question"
    assert ui.number_input[0].value == 5
    assert ui.number_input[0].min == 1
    assert ui.number_input[0].max == 20
    assert ui.button(key="ask").label == "Ask"
    assert requests == []


def test_ui_submits_question_with_selected_paper_limit(ui, backend, answered):
    backend.ask = answered
    ui.run()
    ui.number_input[0].set_value(2)
    ask(ui)
    request = backend.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:8000/api/ask"
    assert json.loads(request.content) == {"query": QUESTION, "max_papers": 2}
    assert request.extensions["timeout"]["read"] > 0


def test_ui_blank_input_shows_validation_without_request(ui, mock_http):
    """Give immediate feedback before contacting the backend."""
    requests = mock_http(lambda request: pytest.fail("Blank input reached the backend"))
    ui.run()
    ask(ui, "   ")
    assert len(ui.warning) > 0
    assert requests == []


@pytest.mark.parametrize("failure", ["connection", "timeout", "upstream"])
def test_ui_shows_backend_failure_without_crashing(ui, mock_http, failure):
    """Connection errors, timeouts, and failed questions are visible errors."""
    def respond(request):
        if failure == "connection":
            raise httpx.ConnectError("Backend unavailable", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("Backend timed out", request=request)
        return httpx.Response(503, json={"detail": "The vector store is unavailable."})

    mock_http(respond)
    ui.run()
    ask(ui)
    assert len(ui.error) > 0
    if failure == "upstream":
        assert "The vector store is unavailable." in ui.error[0].value


def test_ui_reframe_request_is_shown_instead_of_results(ui, backend):
    """A question the router cannot use is sent back to the user."""
    backend.ask = {
        "status": "needs_reframe", "query": "a? b?", "reframe_message": "Which question first?",
        "distilled_question": None, "queries": [], "papers": [], "evidence": [], "answer": None,
    }
    ui.run()
    ask(ui, "a? b?")
    assert "Which question first?" in [i.value for i in ui.info]
    assert "Document viewer" not in visible_text(ui)
    assert not link_urls(ui)


# --- Answer and sources ---------------------------------------------------------


def test_ui_shows_cited_answer_with_citation_buttons(ui, backend, answered):
    backend.ask = answered
    ui.run()
    ask(ui)
    text = visible_text(ui)
    for claim in answered["answer"]["claims"]:
        assert claim["text"] in text
    assert answered["distilled_question"] in text
    assert ui.button(key="cite-1-S2").label == "[S2]"
    assert ui.button(key="cite-2-S1").label == "[S1]"
    assert "Evidence passage S2" in text
    assert "Evidence passage S1" in text


def test_ui_abstention_shows_statement_and_evidence(ui, backend, answered):
    """An abstention shows the exact statement; the evidence stays inspectable."""
    backend.ask = {**answered, "answer": {"decision": "abstain", "claims": []}}
    ui.run()
    ask(ui)
    assert ABSTAIN in [w.value for w in ui.warning]
    assert "Answer" not in [s.value for s in ui.subheader]
    assert not [b for b in ui.button if b.key and b.key.startswith("cite-")]
    assert "Evidence passage S3" in visible_text(ui)


def test_ui_without_answer_model_shows_evidence(ui, backend, answered):
    """With no answer model configured the evidence is still shown, starting with S1."""
    backend.ask = {**answered, "answer": None}
    ui.run()
    ask(ui)
    assert "No answer model is configured" in visible_text(ui)
    assert urls(backend.requests)[-1] == viewer_url(11, 2)


def test_ui_hides_html_left_over_from_pdf_conversion(ui, backend, answered):
    """Tags such as <sup> in claims and passages are not shown literally."""
    data = copy.deepcopy(answered)
    data["answer"]["claims"][0]["text"] = "Memory drops by a factor of<sup>n</sup> r<br>overall."
    data["evidence"][1]["content"] = "Passage with <!-- picture text --> markup<br>inside."
    backend.ask = data
    ui.run()
    ask(ui)
    text = visible_text(ui)
    assert "Memory drops by a factor of n r overall." in text
    assert "Passage with markup inside." in text
    assert "<sup>" not in text
    assert "<br>" not in text


def test_ui_lists_search_queries_used(ui, backend, answered):
    backend.ask = answered
    ui.run()
    ask(ui)
    planned = answered["queries"][0]
    assert planned["arxiv_query"] in visible_text(ui)


# --- Citation viewer -------------------------------------------------------------


def test_ui_viewer_opens_first_cited_source_highlighted(ui, backend, answered):
    """The viewer starts on the first citation, showing its highlighted page."""
    backend.ask = answered
    ui.run()
    ask(ui)
    assert urls(backend.requests)[1:] == [viewer_url(12, 4)]
    assert len(ui.get("image")) == 1
    assert "cited passage highlighted" in visible_text(ui)
    assert f"http://127.0.0.1:8000/api/documents/{DOC}/pdf?chunk_id=12#page=4" in link_urls(ui)


def test_ui_clicking_citation_switches_viewer(ui, backend, answered):
    """Selecting another citation loads that passage's page."""
    backend.ask = answered
    ui.run()
    ask(ui)
    ui.button(key="cite-2-S1").click().run()
    assert not ui.exception
    assert urls(backend.requests)[-1] == viewer_url(11, 2)
    assert f"http://127.0.0.1:8000/api/documents/{DOC}/pdf?chunk_id=11#page=2" in link_urls(ui)


def test_ui_uncited_passages_can_be_viewed(ui, backend, answered):
    """Retrieved passages that were not cited are still inspectable."""
    backend.ask = answered
    ui.run()
    ask(ui)
    ui.button(key="view-S3").click().run()
    assert urls(backend.requests)[-1] == viewer_url(13, 4)


def test_ui_rerender_keeps_answer_without_repeating_requests(ui, backend, answered):
    """Session state prevents repeated questions and page fetches on rerenders."""
    backend.ask = answered
    ui.run()
    ask(ui)
    count = len(backend.requests)
    ui.run()
    assert not ui.exception
    assert len(backend.requests) == count
    assert answered["answer"]["claims"][0]["text"] in visible_text(ui)


def test_ui_unlocated_passage_is_called_out(ui, backend, answered):
    """When the exact passage could not be found, the UI says so and quotes it."""
    data = copy.deepcopy(answered)
    data["evidence"][1]["highlighted"] = False
    backend.ask = data
    ui.run()
    ask(ui)
    assert any("pinpoint" in w.value for w in ui.warning)
    assert len(ui.get("image")) == 1


def test_ui_passage_without_page_links_full_pdf(ui, backend, answered):
    data = copy.deepcopy(answered)
    data["evidence"][1].update(page_num=None, page_nums=[])
    backend.ask = data
    ui.run()
    ask(ui)
    assert "Could not find which page" in visible_text(ui)
    assert f"http://127.0.0.1:8000/api/documents/{DOC}/pdf?chunk_id=12" in link_urls(ui)
    assert urls(backend.requests) == ["http://127.0.0.1:8000/api/ask"]


# --- Papers ------------------------------------------------------------------------


def test_ui_lists_papers_with_pdf_links(ui, backend, answered):
    backend.ask = answered
    ui.run()
    ask(ui)
    paper = answered["papers"][0]
    text = visible_text(ui)
    assert paper["title"] in text
    assert all(author in text for author in paper["authors"])
    assert paper["abstract"] in text
    assert f"http://127.0.0.1:8000/api/documents/{paper['document_id']}/pdf" in link_urls(ui)


def test_ui_failed_download_keeps_metadata_and_source_link(ui, backend, ask_response_data):
    """Users can still access the source when local downloading fails."""
    paper = ask_response_data["papers"][0]
    paper.update(download_status="failed", download_error="Download timed out", ingest_status="skipped")
    backend.ask = {**ask_response_data, "evidence": []}
    ui.run()
    ask(ui)
    assert paper["title"] in visible_text(ui)
    assert "PDF could not be downloaded" in visible_text(ui)
    assert paper["pdf_url"] in link_urls(ui)
    assert not any("/api/documents/" in url for url in link_urls(ui))


def test_ui_shows_ingest_failure_on_paper(ui, backend, ask_response_data):
    """A paper that downloaded but could not be processed says so."""
    ask_response_data["papers"][0].update(ingest_status="failed", ingest_error="No text found")
    backend.ask = ask_response_data
    ui.run()
    ask(ui)
    assert "No text found" in visible_text(ui)


def test_ui_empty_results_shows_no_results_message(ui, backend, ask_response_data):
    backend.ask = {**ask_response_data, "papers": [], "evidence": []}
    ui.run()
    ask(ui)
    assert "no papers found" in visible_text(ui).lower()


def test_ui_uses_configured_backend_url(ui, monkeypatch, backend, answered):
    """API_BASE_URL controls the question request and viewer resources."""
    monkeypatch.setenv("API_BASE_URL", "http://localhost:9000")
    backend.ask = answered
    ui.run()
    ask(ui)
    assert urls(backend.requests) == [
        "http://localhost:9000/api/ask",
        viewer_url(12, 4, base="http://localhost:9000"),
    ]
    assert f"http://localhost:9000/api/documents/{DOC}/pdf?chunk_id=12#page=4" in link_urls(ui)
