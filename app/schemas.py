from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SearchRequest(BaseModel):
    query: str
    max_results: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def query_must_not_be_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be empty")
        return value


class PaperResult(BaseModel):
    # Internal ID for stored pdf in data/raw/{id}.pdf
    document_id: str
    # Provided arXiv ID (can be used to find abstract liek:  https://arxiv.org/abs/{id})
    arxiv_id: str

    # Paper metadata
    title: str
    authors: list[str]
    abstract: str
    published: datetime

    # Source link to download from
    pdf_url: str

    # Download information
    download_status: Literal["downloaded", "cached", "failed"]
    download_error: str | None = None


class SearchResponse(BaseModel):
    query: str
    papers: list[PaperResult]


class RouterStatus(str, Enum):
    DISTILLED = "distilled"
    NEEDS_REFRAME = "needs_reframe"


class RouterDecision(BaseModel):
    """Output of the single-question router ("distill question or ask user to reframe")."""

    status: RouterStatus
    distilled_question: str | None = Field(
        None,
        description="One self-contained question. Required when status == distilled.",
    )
    reframe_message: str | None = Field(
        None,
        description="Message shown to the user. Required when status == needs_reframe.",
    )
    reason: str = Field("", description="Short internal rationale (logged, not shown).")

    @field_validator("distilled_question", "reframe_message")
    @classmethod
    def _strip(cls, v: str | None) -> str | None:
        v = v.strip() if v else v
        return v or None

    def model_post_init(self, _ctx) -> None:
        if self.status is RouterStatus.DISTILLED and not self.distilled_question:
            raise ValueError("distilled_question required when status == distilled")
        if self.status is RouterStatus.NEEDS_REFRAME and not self.reframe_message:
            raise ValueError("reframe_message required when status == needs_reframe")


class SearchQuery(BaseModel):
    """One arXiv search pass produced by the search planner."""

    search_term: str = Field(description="Short keyword phrase a human would type.")
    arxiv_query: str = Field(description="Valid arXiv `search_query` string.")
    max_results: int = Field(3, ge=1, le=20, description="Papers to fetch for this pass.")

    @field_validator("search_term", "arxiv_query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v


class SearchPlan(BaseModel):
    """Search planner output: the distilled question and 1+ arXiv queries."""

    distilled_question: str = Field(
        "", description="Filled in by the application; the model may leave it empty."
    )
    queries: list[SearchQuery] = Field(min_length=1)


class AskRequest(BaseModel):
    """A user question for the full distill -> search -> ingest -> retrieve pipeline.

    Empty and over-long questions are not rejected here: the router answers them
    with a reframe message so the user sees why.
    """

    query: str
    max_papers: int = Field(default=5, ge=1, le=20)
    top_k: int = Field(default=6, ge=1, le=20)


class IngestedPaper(PaperResult):
    # ingested: newly added to the vector store; cached: already stored;
    # failed: conversion or storage failed; skipped: no PDF to process.
    ingest_status: Literal["ingested", "cached", "failed", "skipped"]
    ingest_error: str | None = None


class Evidence(BaseModel):
    """One retrieved chunk, labelled S1..Sk from most to least similar."""

    source_id: str
    # Vector-store chunk ID; the viewer endpoints use it to highlight this passage.
    chunk_id: int
    document_id: str
    arxiv_id: str
    title: str | None
    content: str
    start_line: int
    end_line: int
    page_nums: list[int]
    similarity: float
    # 1-based PDF page where the passage was found (falls back to page_nums[0]).
    page_num: int | None = None
    # True when the passage was found in the PDF's text, so the viewer can highlight it.
    highlighted: bool = False


class AnswerClaim(BaseModel):
    text: str
    citations: list[str]


class GroundedAnswer(BaseModel):
    decision: Literal["answer", "abstain"]
    claims: list[AnswerClaim] = Field(default_factory=list)


# --- Fallback answer model (used when no trained checkpoint is configured) -----

ABSTENTION_MESSAGE = "Unable to find an answer in desired database documents."


class Claim(BaseModel):
    """One statement in an answer, backed by one or more evidence sources."""

    text: str = Field(description="One short statement supported only by the cited evidence.")
    citations: list[str] = Field(
        min_length=1,
        description='Evidence source IDs that support the statement, e.g. ["S1", "S3"].',
    )

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("claim text must not be blank")
        return v

    @field_validator("citations")
    @classmethod
    def _strip_citations(cls, v: list[str]) -> list[str]:
        return [c.strip() for c in v if c.strip()]


class AnswerTarget(BaseModel):
    """General-LLM answer output. Mirrors the ``target`` field of the training dataset."""

    # The schema shown to the model lists every field as required, so constrained
    # decoders (e.g. Ollama) cannot answer without writing `claims`; Python code can
    # still rely on the defaults.
    model_config = ConfigDict(
        json_schema_mode_override="serialization",
        json_schema_serialization_defaults_required=True,
    )

    status: Literal["answered", "abstained"]
    claims: list[Claim] = Field(
        default_factory=list, description="The answer as short claims. Empty when abstaining."
    )
    abstention_message: str | None = Field(
        None, description=f'Exactly "{ABSTENTION_MESSAGE}" when abstaining, otherwise null.'
    )

    @model_validator(mode="after")
    def _check_status(self) -> "AnswerTarget":
        if self.status == "answered":
            if not self.claims:
                raise ValueError("an answered response needs at least one claim")
            self.abstention_message = None
        else:
            self.claims = []
            self.abstention_message = ABSTENTION_MESSAGE
        return self


class AskResponse(BaseModel):
    status: Literal["ok", "needs_reframe"]
    query: str
    distilled_question: str | None = None
    reframe_message: str | None = None
    queries: list[SearchQuery] = []
    papers: list[IngestedPaper] = []
    evidence: list[Evidence] = []
    answer: GroundedAnswer | None = None
