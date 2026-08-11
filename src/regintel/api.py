"""Read-only HTTP service.

The response envelope keeps ``evidence`` and ``thesis`` as separate top-level fields. A client
that wants to render them as one block has to do that deliberately; it cannot happen by
accident from the shape of the payload. ``AnalysisResult``'s validators mean a thesis built on
a failed premise cannot be serialised at all -- the type refuses before the transport does.

Read-only by design for Phase 1: there is no write surface, so there is no auth surface.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from regintel.db import count_chunks, count_documents, get_document, verification_stats
from regintel.models import AnalysisResult, DocType, DocumentStatus, TemporalStatus
from regintel.pipeline import analyze
from regintel.retrieval import retrieve

app = FastAPI(
    title="regintel",
    version="0.1.0",
    description=(
        "Regulatory intelligence with span-level grounding. Evidence is verified and cited; "
        "inference is speculative and never cited. Impersonal research only -- this API takes "
        "no user profile and returns no personalized investment advice."
    ),
)


class SearchHit(BaseModel):
    chunk_id: UUID
    document_id: UUID
    citation: str
    title: str
    status: DocumentStatus
    effective_date: date | None
    section_path: str
    char_start: int
    char_end: int
    text: str
    score: float
    matched_by: str = Field(description="Which retrieval arms found this chunk.")
    source_url: str


class DocumentSummary(BaseModel):
    id: UUID
    source_id: str
    citation: str
    title: str
    agencies: list[str]
    doc_type: DocType
    status: DocumentStatus
    temporal_status: TemporalStatus
    published_at: date
    effective_date: date | None
    comment_close: date | None
    supersedes: list[str]
    superseded_by: list[str]
    source_url: str
    char_length: int


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    gate: dict


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        documents=count_documents(),
        chunks=count_chunks(),
        gate=verification_stats(),
    )


@app.get("/search", response_model=list[SearchHit], tags=["retrieval"])
def search(
    q: Annotated[str, Query(min_length=2, description="Query text.")],
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
    as_of: Annotated[date | None, Query(description="Temporal reference date.")] = None,
    historical: Annotated[bool, Query(description="Include superseded documents.")] = False,
    include_proposed: Annotated[bool, Query()] = False,
    effective_only: Annotated[bool, Query(description="Only rules in force today.")] = False,
) -> list[SearchHit]:
    """Hybrid lexical + dense retrieval. Returns chunks with exact source offsets."""
    hits = retrieve(
        q,
        as_of=as_of,
        limit=limit,
        historical=historical,
        include_proposed=include_proposed,
        effective_only=effective_only,
    )
    return [
        SearchHit(
            chunk_id=h.chunk.id,
            document_id=h.document_id,
            citation=h.citation,
            title=h.title,
            status=h.status,
            effective_date=h.effective_date,
            section_path=h.chunk.section_path,
            char_start=h.chunk.char_start,
            char_end=h.chunk.char_end,
            text=h.chunk.text,
            score=h.score,
            matched_by=h.arms,
            source_url=h.source_url,
        )
        for h in hits
    ]


@app.get("/documents/{document_id}", response_model=DocumentSummary, tags=["corpus"])
def get_document_summary(document_id: UUID) -> DocumentSummary:
    document = get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")

    today = date.today()
    if document.superseded_by or document.status == DocumentStatus.SUPERSEDED:
        temporal = TemporalStatus.SUPERSEDED
    elif document.status == DocumentStatus.PROPOSED:
        temporal = TemporalStatus.PROPOSED
    elif document.effective_date is not None and document.effective_date > today:
        temporal = TemporalStatus.PENDING_EFFECTIVE
    else:
        temporal = TemporalStatus.IN_FORCE

    return DocumentSummary(
        id=document.id,
        source_id=document.source_id,
        citation=document.citation,
        title=document.title,
        agencies=document.agencies,
        doc_type=document.doc_type,
        status=document.status,
        temporal_status=temporal,
        published_at=document.published_at,
        effective_date=document.effective_date,
        comment_close=document.comment_close,
        supersedes=document.supersedes,
        superseded_by=document.superseded_by,
        source_url=document.source_url,
        char_length=len(document.text),
    )


@app.get("/documents/{document_id}/span", tags=["corpus"])
def get_span(
    document_id: UUID,
    start: Annotated[int, Query(ge=0)],
    end: Annotated[int, Query(ge=1)],
) -> dict[str, object]:
    """Return the exact source text at an offset range.

    This is the endpoint that makes a citation independently checkable: a client can take any
    claim's offsets, fetch the span itself, and compare. Grounding that cannot be audited by
    the reader is grounding you are being asked to take on trust.
    """
    document = get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    if end <= start:
        raise HTTPException(status_code=422, detail="end must be greater than start")
    if end > len(document.text):
        raise HTTPException(
            status_code=422, detail=f"end exceeds document length ({len(document.text)})"
        )
    return {
        "document_id": document_id,
        "citation": document.citation,
        "char_start": start,
        "char_end": end,
        "text": document.text[start:end],
    }


@app.get("/analyze", response_model=AnalysisResult, tags=["analysis"])
def analyze_endpoint(
    q: Annotated[str, Query(min_length=2)],
    limit: Annotated[int, Query(ge=1, le=50)] = 12,
    as_of: Annotated[date | None, Query()] = None,
    include_proposed: Annotated[bool, Query()] = False,
    effective_only: Annotated[bool, Query()] = False,
    with_thesis: Annotated[bool, Query(description="Include the speculative layer.")] = True,
) -> AnalysisResult:
    """Full pipeline: retrieve, extract, verify, and (optionally) reason.

    Returns verified evidence and, separately, clearly-labelled speculation. When too few
    claims survive the gate, returns an abstention rather than a weakly-grounded answer.
    """
    result, _report, _hits = analyze(
        q,
        as_of=as_of,
        limit=limit,
        include_proposed=include_proposed,
        effective_only=effective_only,
        with_thesis=with_thesis,
    )
    return result
