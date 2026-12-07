"""End-to-end glue: question -> distill -> arXiv -> download -> ingest -> top-k evidence.

Every stage is an existing component; this module only passes data between
them. External calls are module-level names so tests can replace them.
"""

from __future__ import annotations

import logging

from app.answer import answer_from_evidence
from app.distill import distill_question, plan_searches
from app.documents.download import download_paper
from app.documents.ingest import ingest_paper
from app.llm import StructuredLLM
from app.schemas import (
    AskRequest,
    AskResponse,
    Evidence,
    IngestedPaper,
    RouterStatus,
    SearchQuery,
)
from app.search.arxiv_client import search_papers
from app.vector_store.vec_func import connect_db, embed_query, search_chunks

logger = logging.getLogger(__name__)


class UpstreamError(RuntimeError):
    """An external service needed for the request (arXiv) could not be reached."""


def collect_papers(queries: list[SearchQuery], max_papers: int) -> list[dict]:
    """Run each planned query and keep up to ``max_papers`` unique papers, in plan order."""
    papers: list[dict] = []
    seen: set[str] = set()
    failures = 0
    for query in queries:
        if len(papers) >= max_papers:
            break
        try:
            results = search_papers(query.arxiv_query, query.max_results)
        except Exception:
            failures += 1
            logger.warning("arXiv query failed: %s", query.arxiv_query, exc_info=True)
            continue
        for paper in results:
            if paper["arxiv_id"] in seen:
                continue
            seen.add(paper["arxiv_id"])
            papers.append(paper)
            if len(papers) >= max_papers:
                break
    if queries and failures == len(queries):
        raise UpstreamError("Every arXiv query failed")
    return papers


def process_paper(paper: dict) -> tuple[IngestedPaper, int | None]:
    """Download and ingest one paper. Failures are recorded, never raised."""
    download = download_paper(paper)
    status = download["status"]
    vector_id = None
    ingest_status, ingest_error = "skipped", None

    if status in ("downloaded", "cached"):
        try:
            vector_id, created = ingest_paper(paper)
            ingest_status = "ingested" if created else "cached"
        except Exception as error:
            logger.warning("Ingesting %s failed", paper["arxiv_id"], exc_info=True)
            ingest_status, ingest_error = "failed", str(error)

    result = IngestedPaper(
        **paper,
        download_status=status,
        download_error=download["error"],
        ingest_status=ingest_status,
        ingest_error=ingest_error,
    )
    return result, vector_id


def retrieve_evidence(question: str, papers: dict[int, dict], top_k: int) -> list[Evidence]:
    """Top-k chunks for ``question`` from the given vector-store documents only."""
    if not papers:
        return []
    vector = embed_query(question)
    with connect_db() as conn:
        rows = search_chunks(conn, vector, limit=top_k, document_ids=list(papers))
    evidence = []
    for rank, row in enumerate(rows, start=1):
        paper = papers[row["document_id"]]
        evidence.append(Evidence(
            source_id=f"S{rank}",
            document_id=paper["document_id"],
            arxiv_id=paper["arxiv_id"],
            title=row["title"],
            content=row["content"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            page_nums=list(row["page_nums"] or []),
            similarity=float(row["similarity"]),
        ))
    return evidence


def run_ask(request: AskRequest, llm: StructuredLLM) -> AskResponse:
    decision = distill_question(request.query, llm)
    if decision.status is RouterStatus.NEEDS_REFRAME:
        return AskResponse(
            status="needs_reframe",
            query=request.query,
            reframe_message=decision.reframe_message,
        )

    question = decision.distilled_question
    plan = plan_searches(question, llm)
    papers = collect_papers(plan.queries, request.max_papers)

    results: list[IngestedPaper] = []
    stored: dict[int, dict] = {}  # vector-store document id -> paper
    for paper in papers:
        result, vector_id = process_paper(paper)
        results.append(result)
        if vector_id is not None:
            stored[vector_id] = paper

    evidence = retrieve_evidence(question, stored, request.top_k)
    return AskResponse(
        status="ok",
        query=request.query,
        distilled_question=question,
        queries=plan.queries,
        papers=results,
        evidence=evidence,
        answer=answer_from_evidence(question, evidence),
    )
