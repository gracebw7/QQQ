import os
import re

import httpx
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
ASK_TIMEOUT = 700.0  # searching, downloading and indexing papers can take minutes
VIEWER_TIMEOUT = 60.0
ABSTENTION_MESSAGE = "Unable to find an answer in desired database documents."

INGEST_LABELS = {
    "ingested": "Processed and added to the evidence store.",
    "cached": "Already in the evidence store.",
    "failed": "Could not be processed",
    "skipped": "Not processed (no PDF).",
}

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


def cited_ids(answer: dict | None) -> list[str]:
    claims = answer["claims"] if answer else []
    return list(dict.fromkeys(c for claim in claims for c in claim["citations"]))


def document_url(document_id: str) -> str:
    return f"{API_BASE_URL}/api/documents/{document_id}"


_HTML = re.compile(r"<!--.*?-->|<[^>]+>", re.DOTALL)


def clean(text: str) -> str:
    """Drop HTML left over from PDF conversion (<sup>, <br>, comments) before display."""
    return re.sub(r"[ \t]{2,}", " ", _HTML.sub(" ", text)).strip()


def quote(text: str) -> str:
    return "\n".join(f"> {line}" for line in clean(text).splitlines())


def source_title(item: dict) -> str:
    return item["title"] or item["arxiv_id"]


# --- Answer pane ---------------------------------------------------------------


def render_claim(index: int, claim: dict, evidence: dict[str, dict]) -> None:
    """One claim followed by a button per citation that opens it in the viewer."""
    st.markdown(f"{index}. {clean(claim['text'])}")
    with st.container(horizontal=True, gap="small"):
        for source_id in claim["citations"]:
            selected = source_id == st.session_state.selected_source
            item = evidence.get(source_id)
            st.button(
                f"[{source_id}]",
                key=f"cite-{index}-{source_id}",
                help=source_title(item) if item else None,
                on_click=select_source,
                args=(source_id,),
                type="primary" if selected else "secondary",
            )


def render_answer(answer: dict | None, evidence: dict[str, dict]) -> None:
    if answer is None:
        st.info("No answer model is configured; showing the retrieved evidence.")
    elif answer["decision"] == "abstain":
        st.warning(ABSTENTION_MESSAGE)
    else:
        st.subheader("Answer")
        for index, claim in enumerate(answer["claims"], start=1):
            render_claim(index, claim, evidence)


def render_source_card(item: dict) -> None:
    source_id = item["source_id"]
    with st.container(border=True):
        st.markdown(f"**[{source_id}] {source_title(item)}**")
        page = item["page_num"] or (item["page_nums"][0] if item["page_nums"] else None)
        details = [f"Page {page}"] if page else []
        details.append(f"Similarity {item['similarity']:.2f}")
        st.caption(" · ".join(details))
        st.markdown(quote(item["content"]))
        st.button(
            "View in PDF",
            key=f"view-{source_id}",
            on_click=select_source,
            args=(source_id,),
            type="primary" if source_id == st.session_state.selected_source else "secondary",
        )


def render_sources(evidence: list[dict], cited: list[str]) -> None:
    """Cited passages first, then the rest of the retrieved evidence."""
    if not evidence:
        st.info("No evidence retrieved from the processed papers.")
        return
    by_id = {item["source_id"]: item for item in evidence}
    if cited:
        st.subheader("Sources")
        for source_id in cited:
            if source_id in by_id:
                render_source_card(by_id[source_id])

    others = [item for item in evidence if item["source_id"] not in cited]
    if others:
        label = "Other retrieved passages" if cited else "Retrieved passages"
        with st.expander(f"{label} ({len(others)})", expanded=not cited):
            for item in others:
                render_source_card(item)


def render_papers(papers: list[dict]) -> None:
    st.subheader(f"Papers ({len(papers)})")

    if not papers:
        st.info("No papers found. Try a different question.")

    for paper in papers:
        with st.container(border=True):
            st.markdown(f"**{paper['title']}**")
            st.caption(", ".join(paper["authors"]))

            with st.expander("Read abstract"):
                st.write(paper["abstract"])

            if paper["download_status"] in ("downloaded", "cached"):
                st.link_button("View PDF", f"{document_url(paper['document_id'])}/pdf")

                label = INGEST_LABELS[paper["ingest_status"]]
                if paper["ingest_status"] == "failed":
                    st.warning(f"{label}: {paper['ingest_error']}")
                else:
                    st.caption(label)
            else:
                st.warning("PDF could not be downloaded.")
                st.link_button("View on arXiv", paper["pdf_url"])


def render_results(data: dict, evidence: dict[str, dict]) -> None:
    distilled = data.get("distilled_question")
    if distilled:
        st.markdown(f"**Question:** {distilled}")

    answer = data.get("answer")
    render_answer(answer, evidence)
    render_sources(data["evidence"], cited_ids(answer))

    with st.expander("Search queries used"):
        for planned in data["queries"]:
            st.markdown(f"- {planned['search_term']}: `{planned['arxiv_query']}`")

    render_papers(data["papers"])


# --- Viewer pane ---------------------------------------------------------------


def render_viewer(item: dict | None) -> None:
    st.subheader("Document viewer")

    if item is None:
        st.info("Select a citation to see the passage highlighted in its PDF.")
        return

    st.markdown(f"**[{item['source_id']}] {source_title(item)}**")

    base = document_url(item["document_id"])
    pdf_url = f"{base}/pdf?chunk_id={item['chunk_id']}"
    page = item["page_num"] or (item["page_nums"][0] if item["page_nums"] else None)

    if page is None:
        st.warning("Could not find which page this passage is on.")
        st.markdown(quote(item["content"]))
        st.link_button("Open full PDF", pdf_url)
        return

    if item["highlighted"]:
        st.caption(f"Page {page} · cited passage highlighted")
    else:
        st.caption(f"Page {page}")
        st.warning("Could not pinpoint the exact passage on this page. The cited text is:")
        st.markdown(quote(item["content"]))

    image = fetch_bytes(f"{base}/pages/{page}?chunk_id={item['chunk_id']}")
    if image is not None:
        st.image(image, width="stretch")

    st.link_button(f"Open full PDF at page {page}", f"{pdf_url}#page={page}")

    if st.toggle("Show full document", key=f"full-{item['chunk_id']}"):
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
        placeholder="e.g. How does LoRA reduce training memory compared to full fine-tuning?",
        height=80,
    )

    col1, col2 = st.columns([1, 3], vertical_alignment="bottom")

    with col1:
        max_papers = st.number_input(
            "Max papers",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )

    with col2:
        submitted = st.form_submit_button("Ask", type="primary", key="ask")

if submitted:
    if not question.strip():
        st.warning("Please enter a research question.")
    else:
        st.session_state.ask_response = None
        st.session_state.selected_source = None

        with st.spinner("Distilling your question, fetching and reading papers..."):
            try:
                response = httpx.post(
                    f"{API_BASE_URL}/api/ask",
                    json={"query": question, "max_papers": max_papers},
                    timeout=ASK_TIMEOUT,
                )
                response.raise_for_status()
                data = response.json()
                st.session_state.ask_response = data
                first = cited_ids(data.get("answer")) or [e["source_id"] for e in data["evidence"]]
                st.session_state.selected_source = first[0] if first else None

            except httpx.HTTPError as error:
                st.error(f"Request failed: {error_detail(error)}")

data = st.session_state.ask_response

if data is not None:
    if data["status"] == "needs_reframe":
        st.info(data["reframe_message"])
    else:
        evidence = {item["source_id"]: item for item in data["evidence"]}
        answer_pane, viewer_pane = st.columns([5, 6], gap="large")
        with answer_pane:
            render_results(data, evidence)
        with viewer_pane:
            render_viewer(evidence.get(st.session_state.selected_source))
