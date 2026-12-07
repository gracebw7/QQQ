"""End-to-end question answering over arXiv.

question -> single-question router -> search planner -> arXiv search -> PDF download
-> Markdown conversion -> vector store ingest -> top-k retrieval -> answer model.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path

import psycopg

from app.answer import answer_question
from app.distill import distill_question, plan_searches
from app.documents import download
from app.documents.convert import pdf_to_markdown
from app.documents.download import download_paper
from app.documents.highlight import locate_text
from app.llm import LLMError, StructuredLLM, get_llm
from app.schemas import (
    AskResponse,
    CitationSource,
    PaperResult,
    RouterStatus,
    SearchPlan,
)
from app.search.arxiv_client import search_papers
from app.vector_store import vec_func

logger = logging.getLogger(__name__)

ARXIV_PREFIX = "arxiv:"
DEFAULT_TOP_K = 6
_DOCUMENT_ID = re.compile(r"[A-Za-z0-9._-]+")


class SearchUnavailable(RuntimeError):
    """Every planned arXiv search failed."""


# --- Document IDs -------------------------------------------------------------


def external_id_for(document_id: str) -> str:
    """Vector store ID for a cached PDF ID, e.g. ``2106.09685v2`` -> ``arxiv:2106.09685v2``."""
    return f"{ARXIV_PREFIX}{document_id}"


def pdf_document_id(external_id: str) -> str | None:
    """Cached PDF ID for a vector store ID, or None if it is not an arXiv document."""
    if not external_id.startswith(ARXIV_PREFIX):
        return None
    document_id = external_id.removeprefix(ARXIV_PREFIX)
    return document_id if _DOCUMENT_ID.fullmatch(document_id) else None


def pdf_path(document_id: str) -> Path:
    return download.CACHE_DIR / f"{document_id}.pdf"


# --- Stages -------------------------------------------------------------------


def gather_papers(plan: SearchPlan) -> list[dict]:
    """Run every planned arXiv query and merge results, dropping duplicates."""
    papers: list[dict] = []
    seen: set[str] = set()
    failures = 0
    for query in plan.queries:
        try:
            results = search_papers(query.arxiv_query, query.max_results)
        except Exception:
            failures += 1
            logger.warning("arXiv search failed for %r", query.arxiv_query, exc_info=True)
            continue
        for paper in results:
            if paper["document_id"] not in seen:
                seen.add(paper["document_id"])
                papers.append(paper)
    if plan.queries and failures == len(plan.queries):
        raise SearchUnavailable("Unable to search arXiv right now.")
    return papers


def ensure_ingested(paper: dict) -> bool:
    """Store a downloaded paper in the vector store unless it is already there.

    Returns True when the paper was newly indexed.
    """
    external_id = external_id_for(paper["document_id"])
    with vec_func.connect_db() as conn:
        if vec_func.get_document(conn, external_id) is not None:
            return False
    converted = pdf_to_markdown(paper)
    try:
        vec_func.parse_and_save(
            converted.markdown,
            external_id,
            title=paper.get("title"),
            source=paper.get("pdf_url"),
            page_lines=converted.page_lines,
        )
    except psycopg.errors.UniqueViolation:
        return False  # indexed by a concurrent request
    return True


def fetch_and_index(papers: Iterable[dict]) -> list[PaperResult]:
    """Download each paper and index it. A paper that fails to convert is skipped."""
    results = []
    for paper in papers:
        outcome = download_paper(paper)
        status = outcome["status"]
        results.append(PaperResult(**paper, download_status=status, download_error=outcome["error"]))
        if status not in ("downloaded", "cached"):
            continue
        try:
            ensure_ingested(paper)
        except psycopg.Error:
            raise
        except Exception:
            logger.exception("Could not index %s", paper["document_id"])
    return results


def retrieve_chunks(question: str, limit: int = DEFAULT_TOP_K) -> list[dict]:
    """Top-k chunks across every stored document, closest first."""
    embedding = vec_func.embed_chunk([question])[0].tolist()
    with vec_func.connect_db() as conn:
        return vec_func.search_chunks(conn, embedding, limit=limit)


def load_chunk(chunk_id: int) -> dict | None:
    with vec_func.connect_db() as conn:
        return vec_func.get_chunk(conn, chunk_id)


def _locate(
    document_id: str | None, text: str, page_nums: list[int]
) -> tuple[str | None, int | None, bool]:
    """Return the PDF ID (None if not cached), the page holding ``text``, and whether it was found."""
    hint = page_nums[0] if page_nums else None
    if document_id is None or not pdf_path(document_id).is_file():
        return None, hint, False
    try:
        location = locate_text(pdf_path(document_id), text, page_nums)
    except Exception:
        logger.warning("Could not locate chunk text in %s", document_id, exc_info=True)
        return document_id, hint, False
    return document_id, location.page_num or hint, location.found


def build_sources(rows: list[dict]) -> list[CitationSource]:
    """Label retrieved chunks S1..Sk in retrieval order (S1 = closest)."""
    sources = []
    for index, row in enumerate(rows, start=1):
        page_nums = list(row.get("page_nums") or [])
        document_id, page_num, found = _locate(
            pdf_document_id(row["external_id"]), row["content"], page_nums
        )
        sources.append(CitationSource(
            source_id=f"S{index}",
            chunk_id=row["chunk_id"],
            document_id=document_id,
            title=row.get("title"),
            text=row["content"],
            similarity=float(row["similarity"]),
            page_num=page_num,
            highlighted=found,
        ))
    return sources


def _default_llm() -> StructuredLLM:
    try:
        return get_llm()
    except Exception as exc:
        raise LLMError(f"Could not set up the language model: {exc}") from exc


def run_question(
    question: str, llm: StructuredLLM | None = None, *, top_k: int = DEFAULT_TOP_K
) -> AskResponse:
    """Answer one research question with citations into the retrieved papers.

    Raises ``LLMError`` when the model fails, ``SearchUnavailable`` when every
    arXiv search fails, and ``psycopg.Error`` when the vector store fails.
    """
    llm = llm or _default_llm()

    decision = distill_question(question, llm)
    if decision.status is RouterStatus.NEEDS_REFRAME:
        return AskResponse(
            status="needs_reframe", question=question, message=decision.reframe_message
        )
    distilled = decision.distilled_question

    plan = plan_searches(distilled, llm)
    papers = fetch_and_index(gather_papers(plan))
    sources = build_sources(retrieve_chunks(distilled, top_k))
    answer = answer_question(distilled, sources, llm)

    return AskResponse(
        status=answer.status,
        question=question,
        distilled_question=distilled,
        message=answer.abstention_message,
        claims=answer.claims,
        sources=sources,
        papers=papers,
    )
