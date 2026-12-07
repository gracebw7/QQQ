import os

import httpx
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

INGEST_LABELS = {
    "ingested": "Processed and added to the evidence store.",
    "cached": "Already in the evidence store.",
    "failed": "Could not be processed",
    "skipped": "Not processed (no PDF).",
}

st.set_page_config(
    page_title="QQQ Research",
    layout="centered",
)

# Page header
st.title("Research Assistant")
st.caption("Ask a research question; we find arXiv papers and pull out the evidence.")

st.divider()

# Search form
with st.form("search_form"):
    query = st.text_input(
        "Ask a research question",
        placeholder="e.g. How does LoRA reduce training memory compared to full fine-tuning?",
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
        submitted = st.form_submit_button(
            "Ask",
            use_container_width=True,
            type="primary",
        )

# Store previous results
if "ask_response" not in st.session_state:
    st.session_state.ask_response = None

# Ask
if submitted:
    if not query.strip():
        st.warning("Please enter a research question.")
    else:
        st.session_state.ask_response = None

        with st.spinner("Distilling your question, fetching and reading papers..."):
            try:
                response = httpx.post(
                    f"{API_BASE_URL}/api/ask",
                    json={
                        "query": query,
                        "max_papers": max_papers,
                    },
                    timeout=700.0,
                )

                response.raise_for_status()
                st.session_state.ask_response = response.json()

            except httpx.HTTPStatusError as error:
                try:
                    detail = error.response.json().get("detail", str(error))
                except ValueError:
                    detail = str(error)
                st.error(f"Request failed: {detail}")
            except httpx.HTTPError as error:
                st.error(f"Request failed: {error}")


def pdf_link(document_id: str, page: int | None = None) -> str:
    url = f"{API_BASE_URL}/api/documents/{document_id}/pdf"
    return f"{url}#page={page}" if page else url


def render_evidence(evidence: list[dict]) -> None:
    st.subheader(f"Evidence ({len(evidence)})")

    if not evidence:
        st.info("No evidence retrieved from the processed papers.")

    for item in evidence:
        pages = item["page_nums"]
        first_page = pages[0] if pages else None
        page_text = f"p. {', '.join(map(str, pages))}" if pages else "page unknown"

        with st.container(border=True):
            st.markdown(f"**[{item['source_id']}]** {item['content']}")
            st.caption(
                f"{item['title'] or item['arxiv_id']} · {page_text} · "
                f"similarity {item['similarity']:.2f}"
            )
            st.link_button(
                f"Open PDF at {page_text}" if first_page else "Open PDF",
                pdf_link(item["document_id"], first_page),
            )


def render_papers(papers: list[dict]) -> None:
    st.subheader(f"Papers ({len(papers)})")

    if not papers:
        st.info("No papers found. Try a different question.")

    for paper in papers:
        with st.container(border=True):
            st.markdown(f"#### {paper['title']}")

            st.caption(", ".join(paper["authors"]))

            with st.expander("Read abstract"):
                st.write(paper["abstract"])

            if paper["download_status"] in ("downloaded", "cached"):
                st.link_button("View PDF", pdf_link(paper["document_id"]))

                label = INGEST_LABELS[paper["ingest_status"]]
                if paper["ingest_status"] == "failed":
                    st.warning(f"{label}: {paper['ingest_error']}")
                else:
                    st.caption(label)

            else:
                st.warning("PDF could not be downloaded.")
                st.link_button(
                    "View on arXiv",
                    paper["pdf_url"],
                )


# Results
data = st.session_state.ask_response

if data is not None:
    if data["status"] == "needs_reframe":
        st.info(data["reframe_message"])
    else:
        st.markdown(f"**Question:** {data['distilled_question']}")

        answer = data.get("answer")
        if answer:
            if answer["decision"] == "abstain":
                st.info("The answer model found insufficient evidence to answer.")
            else:
                st.subheader("Answer")
                for claim in answer["claims"]:
                    sources = " ".join(f"[{source}]" for source in claim["citations"])
                    st.text(f"{claim['text']} {sources}")

        with st.expander("Search queries used"):
            for planned in data["queries"]:
                st.markdown(f"- {planned['search_term']}: `{planned['arxiv_query']}`")

        if data["papers"]:
            render_evidence(data["evidence"])

        render_papers(data["papers"])
