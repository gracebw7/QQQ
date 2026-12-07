import os
import re

import httpx
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
ASK_TIMEOUT = 700.0  # searching, downloading and indexing papers can take minutes
VIEWER_TIMEOUT = 60.0

st.set_page_config(
    page_title="QQQ Research",
    layout="wide",
)

st.session_state.setdefault("ask_response", None)
st.session_state.setdefault("selected_source", None)
st.session_state.setdefault("viewer_cache", {})


# --- Helpers -----------------------------------------------------------------


def select_source(source_id: str) -> None:
    st.session_state.selected_source = source_id


def error_detail(error: httpx.HTTPError) -> str:
    """Prefer the backend's `detail` message over the raw HTTP error."""
    if isinstance(error, httpx.HTTPStatusError):
        try:
            detail = error.response.json().get("detail")
        except ValueError:
            detail = None
        if isinstance(detail, str):
            return detail
    return str(error)


def fetch_bytes(url: str) -> bytes | None:
    """GET a viewer resource once per session; later reruns reuse the bytes."""
    cache = st.session_state.viewer_cache
    if url not in cache:
        try:
            response = httpx.get(url, timeout=VIEWER_TIMEOUT)
            response.raise_for_status()
        except httpx.HTTPError as error:
            st.error(f"Could not load the document: {error_detail(error)}")
            return None
        cache[url] = response.content
    return cache[url]


def cited_ids(claims: list[dict]) -> list[str]:
    return list(dict.fromkeys(c for claim in claims for c in claim["citations"]))


def document_url(source: dict) -> str:
    return f"{API_BASE_URL}/api/documents/{source['document_id']}"


_HTML = re.compile(r"<!--.*?-->|<[^>]+>", re.DOTALL)


def clean(text: str) -> str:
    """Drop HTML left over from PDF conversion (<sup>, <br>, comments) before display."""
    return re.sub(r"[ \t]{2,}", " ", _HTML.sub(" ", text)).strip()


def quote(text: str) -> str:
    return "\n".join(f"> {line}" for line in clean(text).splitlines())


# --- Answer pane ---------------------------------------------------------------


def render_source_card(source: dict) -> None:
    source_id = source["source_id"]
    with st.container(border=True):
        st.markdown(f"**[{source_id}] {source['title'] or 'Untitled document'}**")
        details = [f"Page {source['page_num']}"] if source["page_num"] else []
        details.append(f"Similarity {source['similarity']:.2f}")
        st.caption(" · ".join(details))
        st.markdown(quote(source["text"]))
        st.button(
            "View in PDF",
            key=f"view-{source_id}",
            on_click=select_source,
            args=(source_id,),
            disabled=not source["document_id"],
            type="primary" if source_id == st.session_state.selected_source else "secondary",
        )


def render_papers(papers: list[dict]) -> None:
    with st.expander(f"Papers searched ({len(papers)})"):
        if not papers:
            st.info("No papers found. Try a different question.")
        for paper in papers:
            st.markdown(f"**{paper['title']}**")
            st.caption(", ".join(paper["authors"]))
            if paper["download_status"] in ("downloaded", "cached"):
                st.link_button(
                    "View PDF",
                    f"{API_BASE_URL}/api/documents/{paper['document_id']}/pdf",
                )
            else:
                st.warning("PDF could not be downloaded.")
                st.link_button("View on arXiv", paper["pdf_url"])


def render_claim(index: int, claim: dict, sources: dict[str, dict]) -> None:
    """One claim followed by a button per citation that opens it in the viewer."""
    st.markdown(f"{index}. {clean(claim['text'])}")
    with st.container(horizontal=True, gap="small"):
        for source_id in claim["citations"]:
            selected = source_id == st.session_state.selected_source
            st.button(
                f"[{source_id}]",
                key=f"cite-{index}-{source_id}",
                help=sources.get(source_id, {}).get("title"),
                on_click=select_source,
                args=(source_id,),
                type="primary" if selected else "secondary",
            )


def render_sources(all_sources: list[dict], cited: list[str]) -> None:
    """Cited passages first, then the rest of the retrieved evidence."""
    by_id = {source["source_id"]: source for source in all_sources}
    if cited:
        st.subheader("Sources")
        for source_id in cited:
            if source_id in by_id:
                render_source_card(by_id[source_id])

    others = [s for s in all_sources if s["source_id"] not in cited]
    if others:
        label = "Other retrieved passages" if cited else "Retrieved passages"
        with st.expander(f"{label} ({len(others)})"):
            for source in others:
                render_source_card(source)


def render_answer(data: dict, sources: dict[str, dict]) -> None:
    distilled = data.get("distilled_question")
    if distilled and distilled != data["question"]:
        st.caption(f"Answering: {distilled}")

    if data["status"] == "abstained":
        st.warning(data["message"])
    else:
        st.subheader("Answer")
        for index, claim in enumerate(data["claims"], start=1):
            render_claim(index, claim, sources)

    render_sources(data["sources"], cited_ids(data["claims"]))
    render_papers(data["papers"])


# --- Viewer pane ---------------------------------------------------------------


def render_viewer(source: dict | None) -> None:
    st.subheader("Document viewer")

    if source is None:
        st.info("Select a citation to see the passage highlighted in its PDF.")
        return

    st.markdown(f"**[{source['source_id']}] {source['title'] or 'Untitled document'}**")

    if not source["document_id"]:
        st.warning("The PDF for this source is not available.")
        st.markdown(quote(source["text"]))
        return

    pdf_url = f"{document_url(source)}/pdf?chunk_id={source['chunk_id']}"
    page = source["page_num"]

    if page is None:
        st.warning("Could not find which page this passage is on.")
        st.markdown(quote(source["text"]))
        st.link_button("Open full PDF", pdf_url)
        return

    if source["highlighted"]:
        st.caption(f"Page {page} · cited passage highlighted")
    else:
        st.caption(f"Page {page}")
        st.warning("Could not pinpoint the exact passage on this page. The cited text is:")
        st.markdown(quote(source["text"]))

    image = fetch_bytes(f"{document_url(source)}/pages/{page}?chunk_id={source['chunk_id']}")
    if image is not None:
        st.image(image, width="stretch")

    st.link_button(f"Open full PDF at page {page}", f"{pdf_url}#page={page}")

    if st.toggle("Show full document", key=f"full-{source['chunk_id']}"):
        document = fetch_bytes(pdf_url)
        if document is not None:
            st.pdf(document, height=900)


# --- Page ----------------------------------------------------------------------

st.title("Research Assistant")
st.caption(
    "Ask one research question. Answers use only arXiv papers, "
    "and every claim cites the passage it came from."
)

with st.form("ask_form"):
    question = st.text_area(
        "Ask a research question",
        placeholder="e.g. How much does GaLore reduce optimizer state memory?",
        height=80,
    )
    submitted = st.form_submit_button("Ask", type="primary", key="ask")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        st.session_state.ask_response = None
        st.session_state.selected_source = None

        with st.spinner("Searching arXiv, reading papers, and writing a cited answer..."):
            try:
                response = httpx.post(
                    f"{API_BASE_URL}/api/ask",
                    json={"question": question},
                    timeout=ASK_TIMEOUT,
                )
                response.raise_for_status()
                data = response.json()
                st.session_state.ask_response = data
                first_cited = cited_ids(data["claims"])
                st.session_state.selected_source = first_cited[0] if first_cited else None

            except httpx.HTTPError as error:
                st.error(f"Question failed: {error_detail(error)}")

data = st.session_state.ask_response

if data is not None:
    if data["status"] == "needs_reframe":
        st.info(data["message"])
    else:
        sources = {source["source_id"]: source for source in data["sources"]}
        answer_pane, viewer_pane = st.columns([5, 6], gap="large")
        with answer_pane:
            render_answer(data, sources)
        with viewer_pane:
            render_viewer(sources.get(st.session_state.selected_source))
