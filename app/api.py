
import re
from functools import lru_cache

import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.answer import AnswerModelError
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
from app.llm import LLMError, StructuredLLM, get_llm
from app.pipeline import UpstreamError, run_ask

load_dotenv()

app = FastAPI(title="QQQ Research API")


@lru_cache(maxsize=1)
def get_llm_dep() -> StructuredLLM:
    """Build the distillation LLM once per process."""
    return get_llm()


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


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest, llm: StructuredLLM = Depends(get_llm_dep)):
    """Retrieve evidence and generate a cited answer when a checkpoint is configured."""
    try:
        return run_ask(request, llm)
    except AnswerModelError as exc:
        raise HTTPException(status_code=502, detail="The answer model is unavailable right now.") from exc
    except LLMError as exc:
        print(f"LLMError: {exc}")
        raise HTTPException(
            status_code=502,
            detail=str(exc)
        ) from exc
    except UpstreamError:
        raise HTTPException(
            status_code=502,
            detail="Unable to search arXiv right now."
        )
    except psycopg.OperationalError:
        raise HTTPException(
            status_code=503,
            detail="The vector store is unavailable. Is Postgres running?",
        )


@app.get("/api/documents/{document_id}/pdf")
def get_pdf(document_id: str):

    if not re.fullmatch(r"[A-Za-z0-9._-]+", document_id):
        raise HTTPException(status_code=404)

    pdf_path = CACHE_DIR / f"{document_id}.pdf"

    if not valid_pdf(pdf_path):
        raise HTTPException(status_code=404)

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=pdf_path.name,
        content_disposition_type="inline",
    )
