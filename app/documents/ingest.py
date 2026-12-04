"""Glue: a downloaded arXiv paper -> Markdown with page mappings -> vector store."""

from psycopg import errors

from app.documents.convert import pdf_to_markdown
from app.vector_store.vec_func import connect_db, get_document_id, parse_and_save


def external_id_for(paper: dict) -> str:
    """Namespaced, versioned ID used in the vector store and the dataset."""
    return f"arxiv:{paper['arxiv_id']}"


def ingest_paper(paper: dict) -> tuple[int, bool]:
    """Store a paper whose PDF is already cached by ``download_paper``.

    Returns ``(document_id, created)``. A paper already in the vector store is
    not converted again, so ``created`` is False.
    """
    external_id = external_id_for(paper)
    with connect_db() as conn:
        existing = get_document_id(conn, external_id)
    if existing is not None:
        return existing, False

    markdown = pdf_to_markdown(paper)
    try:
        document_id = parse_and_save(
            markdown.markdown,
            external_id,
            title=paper.get("title"),
            source=paper.get("pdf_url"),
            page_lines=markdown.page_lines,
        )
    except errors.UniqueViolation:
        # Another request stored the same paper between our check and insert.
        with connect_db() as conn:
            existing = get_document_id(conn, external_id)
        if existing is None:
            raise
        return existing, False
    return document_id, True
