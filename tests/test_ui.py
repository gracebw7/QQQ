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


def source(source_id, chunk_id, page_num=4, document_id="2106.09685v2", highlighted=True):
    return {
        "source_id": source_id,
        "chunk_id": chunk_id,
        "document_id": document_id,
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "text": f"Evidence passage {source_id} about trainable parameters.",
        "similarity": 0.8,
        "page_num": page_num,
        "highlighted": highlighted,
    }


@pytest.fixture
def answered(response_data):
    return {
        "status": "answered",
        "question": QUESTION,
        "distilled_question": "How many trainable parameters does LoRA use?",
        "message": None,
        "claims": [
            {"text": "LoRA reduces trainable parameters by 10,000 times.", "citations": ["S2"]},
            {"text": "LoRA adds no inference latency.", "citations": ["S2", "S1"]},
        ],
        "sources": [source("S1", 11, page_num=2), source("S2", 12), source("S3", 13)],
        "papers": response_data["papers"],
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


def test_ui_renders_ask_form_without_requesting_data(ui, mock_http):
    """Opening the app must not start a question."""
    requests = mock_http(lambda request: pytest.fail("Request sent before submission"))
    ui.run()
    assert not ui.exception
    assert ui.text_area[0].label == "Ask a research question"
    assert ui.button(key="ask").label == "Ask"
    assert requests == []


def test_ui_submits_question_and_shows_cited_answer(ui, backend, answered):
    """The question goes to /api/ask; claims render with a button per citation."""
    backend.ask = answered
    ui.run()
    ask(ui)
    request = backend.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:8000/api/ask"
    assert json.loads(request.content) == {"question": QUESTION}
    assert request.extensions["timeout"]["read"] > 0
    text = visible_text(ui)
    for claim in answered["claims"]:
        assert claim["text"] in text
    assert answered["distilled_question"] in text
    assert ui.button(key="cite-1-S2").label == "[S2]"
    assert ui.button(key="cite-2-S1").label == "[S1]"
    assert "Evidence passage S2" in text
    assert "Evidence passage S1" in text


def test_ui_viewer_opens_first_cited_source_highlighted(ui, backend, answered):
    """The viewer starts on the first citation, showing its highlighted page."""
    backend.ask = answered
    ui.run()
    ask(ui)
    page_url = "http://127.0.0.1:8000/api/documents/2106.09685v2/pages/4?chunk_id=12"
    assert urls(backend.requests)[1:] == [page_url]
    assert len(ui.get("image")) == 1
    assert "cited passage highlighted" in visible_text(ui)
    assert "http://127.0.0.1:8000/api/documents/2106.09685v2/pdf?chunk_id=12#page=4" in link_urls(ui)


def test_ui_clicking_citation_switches_viewer(ui, backend, answered):
    """Selecting another citation loads that passage's page."""
    backend.ask = answered
    ui.run()
    ask(ui)
    ui.button(key="cite-2-S1").click().run()
    assert not ui.exception
    assert urls(backend.requests)[-1] == "http://127.0.0.1:8000/api/documents/2106.09685v2/pages/2?chunk_id=11"
    assert "http://127.0.0.1:8000/api/documents/2106.09685v2/pdf?chunk_id=11#page=2" in link_urls(ui)


def test_ui_uncited_passages_can_be_viewed(ui, backend, answered):
    """Retrieved passages that were not cited are still inspectable."""
    backend.ask = answered
    ui.run()
    ask(ui)
    assert len(ui.expander) >= 1
    ui.button(key="view-S3").click().run()
    assert urls(backend.requests)[-1].endswith("/pages/4?chunk_id=13")


def test_ui_rerender_keeps_answer_without_repeating_requests(ui, backend, answered):
    """Session state prevents repeated questions and page fetches on rerenders."""
    backend.ask = answered
    ui.run()
    ask(ui)
    count = len(backend.requests)
    ui.run()
    assert not ui.exception
    assert len(backend.requests) == count
    assert answered["claims"][0]["text"] in visible_text(ui)


def test_ui_abstention_shows_statement_and_evidence(ui, backend, answered):
    """An abstention shows the exact statement and no claims."""
    backend.ask = {**answered, "status": "abstained", "claims": [], "message": ABSTAIN}
    ui.run()
    ask(ui)
    assert ABSTAIN in [w.value for w in ui.warning]
    assert "Answer" not in [s.value for s in ui.subheader]
    assert not [b for b in ui.button if b.key and b.key.startswith("cite-")]
    assert "Select a citation" in visible_text(ui)
    assert urls(backend.requests) == ["http://127.0.0.1:8000/api/ask"]


def test_ui_reframe_request_is_shown(ui, backend):
    """Compound or vague questions get the router's reframe message."""
    message = "Which of these questions should I answer first?"
    backend.ask = {
        "status": "needs_reframe", "question": "a? b?", "distilled_question": None,
        "message": message, "claims": [], "sources": [], "papers": [],
    }
    ui.run()
    ask(ui, "a? b?")
    assert message in [i.value for i in ui.info]
    assert "Document viewer" not in visible_text(ui)


def test_ui_blank_input_shows_validation_without_request(ui, mock_http):
    """Give immediate feedback before contacting the backend."""
    requests = mock_http(lambda request: pytest.fail("Blank input reached the backend"))
    ui.run()
    ask(ui, "   ")
    assert len(ui.warning) > 0
    assert requests == []


def test_ui_source_without_pdf_shows_text_instead(ui, backend, answered):
    """A citation whose PDF is not cached shows the passage, not a broken viewer."""
    data = copy.deepcopy(answered)
    data["sources"][1]["document_id"] = None
    backend.ask = data
    ui.run()
    ask(ui)
    assert "not available" in visible_text(ui)
    assert urls(backend.requests) == ["http://127.0.0.1:8000/api/ask"]


def test_ui_unlocated_passage_is_called_out(ui, backend, answered):
    """When the exact passage could not be found, the UI says so and quotes it."""
    data = copy.deepcopy(answered)
    data["sources"][1]["highlighted"] = False
    backend.ask = data
    ui.run()
    ask(ui)
    assert any("pinpoint" in w.value for w in ui.warning)
    assert len(ui.get("image")) == 1


def test_ui_papers_list_keeps_links(ui, backend, answered):
    """Searched papers show their PDF link, or the arXiv link if download failed."""
    data = copy.deepcopy(answered)
    paper = data["papers"][0]
    backend.ask = data
    ui.run()
    ask(ui)
    assert paper["title"] in visible_text(ui)
    assert f"http://127.0.0.1:8000/api/documents/{paper['document_id']}/pdf" in link_urls(ui)

    paper.update(download_status="failed", download_error="Download timed out")
    ask(ui)
    assert "PDF could not be downloaded" in visible_text(ui)
    assert paper["pdf_url"] in link_urls(ui)


@pytest.mark.parametrize("failure", ["connection", "timeout", "upstream"])
def test_ui_shows_backend_failure_without_crashing(ui, mock_http, failure):
    """Connection errors, timeouts, and failed questions are visible errors."""
    def respond(request):
        if failure == "connection":
            raise httpx.ConnectError("Backend unavailable", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("Backend timed out", request=request)
        return httpx.Response(503, json={"detail": "The vector database is unavailable."})

    mock_http(respond)
    ui.run()
    ask(ui)
    assert len(ui.error) > 0
    if failure == "upstream":
        assert "The vector database is unavailable." in ui.error[0].value


def test_ui_uses_configured_backend_url(ui, monkeypatch, backend, answered):
    """API_BASE_URL controls the question request and viewer resources."""
    monkeypatch.setenv("API_BASE_URL", "http://localhost:9000")
    backend.ask = answered
    ui.run()
    ask(ui)
    assert urls(backend.requests) == [
        "http://localhost:9000/api/ask",
        "http://localhost:9000/api/documents/2106.09685v2/pages/4?chunk_id=12",
    ]
    assert "http://localhost:9000/api/documents/2106.09685v2/pdf?chunk_id=12#page=4" in link_urls(ui)


def test_ui_hides_html_left_over_from_pdf_conversion(ui, backend, answered):
    """Tags such as <sup> in claims and passages are not shown literally."""
    data = copy.deepcopy(answered)
    data["claims"][0]["text"] = "Memory drops by a factor of<sup>n</sup> r<br>overall."
    data["sources"][1]["text"] = "Passage with <!-- picture text --> markup<br>inside."
    backend.ask = data
    ui.run()
    ask(ui)
    text = visible_text(ui)
    assert "Memory drops by a factor of n r overall." in text
    assert "Passage with markup inside." in text
    assert "<sup>" not in text
    assert "<br>" not in text
