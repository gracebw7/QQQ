import logging
import re
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response

from app.schemas import (
    AskRequest,
    AskResponse,
    SearchRequest,
    SearchResponse,
    PaperResult,
)
from app.search.arxiv_client import search_papers
from app.documents.download import (
    download_paper,
    CACHE_DIR,
    valid_pdf,
)
from app.documents.highlight import (
    ChunkLocation,
    PageOutOfRange,
    highlighted_pdf,
    locate_text,
    render_page_png,
)
from app.llm import LLMError
from app.pipeline import (
    SearchUnavailable,
    load_chunk,
    pdf_document_id,
    run_question,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="QQQ Research API")

DATABASE_UNAVAILABLE = "The vector database is unavailable. Is PostgreSQL running?"

# Optional chunk to highlight; IDs come from AskResponse.sources[].chunk_id.
ChunkId = Annotated[int | None, Query(ge=1)]

NOT_FOUND = {404: {"description": "Unknown document, citation, or page"}}
DB_DOWN = {503: {"description": "Vector database unavailable"}}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/search", response_model=SearchResponse)
def search(request: SearchRequest):

    try:
        papers = search_papers(request.query, request.max_results)
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Unable to search arXiv right now."
        )

    results = []

    for paper in papers:
        download = download_paper(paper)

        status = download["status"]

        local_url = None

        if status in ("downloaded", "cached"):
            local_url = (
                f"/api/documents/{paper['document_id']}/pdf"
            )

        results.append(PaperResult(
            **paper,
            download_status=status,
            local_pdf_url=local_url,
            download_error=download["error"],
        ))

    return SearchResponse(
        query=request.query,
        papers=results,
    )


@app.post(
    "/api/ask",
    response_model=AskResponse,
    responses={
        502: {"description": "Language model or arXiv unavailable"},
        **DB_DOWN,
    },
)
def ask(request: AskRequest):
    """Answer one research question with claims that cite retrieved passages."""
    try:
        return run_question(request.question)
    except LLMError as error:
        logger.exception("Language model call failed")
        raise HTTPException(
            status_code=502,
            detail="The language model is unavailable. Check QQQ_LLM_MODEL and its API key.",
        ) from error
    except SearchUnavailable as error:
        raise HTTPException(status_code=502, detail="Unable to search arXiv right now.") from error
    except psycopg.Error as error:
        logger.exception("Vector store failed")
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE) from error


def _cached_pdf(document_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", document_id):
        raise HTTPException(status_code=404)

    pdf_path = CACHE_DIR / f"{document_id}.pdf"

    if not valid_pdf(pdf_path):
        raise HTTPException(status_code=404)

    return pdf_path


def _chunk_location(document_id: str, chunk_id: int, pdf_path: Path) -> ChunkLocation:
    """Locate a stored chunk inside its own document's PDF."""
    try:
        chunk = load_chunk(chunk_id)
    except psycopg.Error as error:
        logger.exception("Chunk lookup failed")
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE) from error

    if chunk is None or pdf_document_id(chunk["external_id"]) != document_id:
        raise HTTPException(status_code=404, detail="Citation not found for this document.")

    return locate_text(pdf_path, chunk["content"], list(chunk.get("page_nums") or []))


@app.get("/api/documents/{document_id}/pdf", responses={**NOT_FOUND, **DB_DOWN})
def get_pdf(document_id: str, chunk_id: ChunkId = None):
    """Serve a cached PDF; with ``chunk_id``, the cited passage is highlighted."""
    pdf_path = _cached_pdf(document_id)

    if chunk_id is None:
        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename=pdf_path.name,
            content_disposition_type="inline",
        )

    location = _chunk_location(document_id, chunk_id, pdf_path)
    return Response(
        highlighted_pdf(pdf_path, location),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{pdf_path.name}"'},
    )


@app.get(
    "/api/documents/{document_id}/pages/{page_num}",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}, **NOT_FOUND, **DB_DOWN},
)
def get_page_image(document_id: str, page_num: int, chunk_id: ChunkId = None):
    """Render one 1-based PDF page as PNG; with ``chunk_id``, the cited passage is highlighted."""
    pdf_path = _cached_pdf(document_id)
    location = _chunk_location(document_id, chunk_id, pdf_path) if chunk_id else None

    try:
        image = render_page_png(pdf_path, page_num, location)
    except PageOutOfRange as error:
        raise HTTPException(status_code=404, detail="Page not found.") from error

    return Response(image, media_type="image/png")
