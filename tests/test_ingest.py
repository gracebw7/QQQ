"""ingest_paper glue between PDF conversion and the vector store."""

from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from psycopg import errors

from app.documents import ingest
from app.documents.convert import MarkdownDocument
from app.vector_schemas import PageLineRange


@pytest.fixture
def stubs(monkeypatch, paper_data):
    @contextmanager
    def connect():
        yield object()

    pages = [PageLineRange(page_num=1, start_line=1, end_line=4)]
    fakes = {
        "connect_db": connect,
        "get_document_id": Mock(return_value=None),
        "pdf_to_markdown": Mock(return_value=MarkdownDocument(
            document_id=paper_data["document_id"], markdown="# T\n\nText.\n", page_lines=pages)),
        "parse_and_save": Mock(return_value=17),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(ingest, name, fake)
    return fakes


def test_new_paper_is_converted_and_saved_with_page_lines(stubs, paper_data):
    assert ingest.ingest_paper(paper_data) == (17, True)
    stubs["get_document_id"].assert_called_once()
    assert stubs["get_document_id"].call_args.args[1] == "arxiv:2106.09685v2"
    stubs["pdf_to_markdown"].assert_called_once_with(paper_data)
    args, kwargs = stubs["parse_and_save"].call_args
    assert args == ("# T\n\nText.\n", "arxiv:2106.09685v2")
    assert kwargs["title"] == paper_data["title"]
    assert kwargs["source"] == paper_data["pdf_url"]
    assert kwargs["page_lines"] == stubs["pdf_to_markdown"].return_value.page_lines


def test_already_ingested_paper_is_not_converted_again(stubs, paper_data):
    stubs["get_document_id"].return_value = 5
    assert ingest.ingest_paper(paper_data) == (5, False)
    stubs["pdf_to_markdown"].assert_not_called()
    stubs["parse_and_save"].assert_not_called()


def test_concurrent_insert_falls_back_to_existing_row(stubs, paper_data):
    stubs["get_document_id"].side_effect = [None, 9]
    stubs["parse_and_save"].side_effect = errors.UniqueViolation("duplicate")
    assert ingest.ingest_paper(paper_data) == (9, False)


def test_conversion_errors_propagate(stubs, paper_data):
    stubs["pdf_to_markdown"].side_effect = ValueError("No valid cached PDF")
    with pytest.raises(ValueError, match="No valid cached PDF"):
        ingest.ingest_paper(paper_data)
    stubs["parse_and_save"].assert_not_called()
