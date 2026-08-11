"""Evidence extraction.

Produces ``EvidenceClaim``s with verbatim quotes and exact source offsets.

The central rule: **extraction never certifies itself.** Whatever a model returns as a
"quote", this module discards its claimed position and re-locates the string inside the
document text it supposedly came from. A quote that cannot be found gets the chunk's own
span, which guarantees the verification gate's byte comparison fails and the claim is
dropped. There is no path by which a generated string becomes a trusted citation without
first being found in the source.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any
from uuid import UUID

from regintel.db import get_document
from regintel.llm import (
    LLMClient,
    build_llm,
    content_terms,
    idf_weights,
    score_against_query,
    sentence_spans,
)
from regintel.models import DocumentStatus, EvidenceClaim, TemporalStatus
from regintel.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

MAX_CLAIMS = 8
MIN_QUOTE_CHARS = 40
MAX_QUOTE_CHARS = 700

_EXTRACTION_SYSTEM = """You extract factual claims from US regulatory documents.

Rules, in order of importance:
1. Every quote MUST be copied character-for-character from the excerpt you were given. Do
   not fix typos, normalise whitespace, expand abbreviations, or join separated lines.
2. A claim must state only what its quote establishes. Add no numbers, dates, scope, or
   conclusions that are not in the quote.
3. Make NO investment, market, or company inference. You are producing evidence, not
   analysis. Another component does the reasoning.
4. If the excerpts do not answer the question, return an empty list. Returning nothing is
   correct and expected; inventing a weakly-related claim is a failure.
"""

_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "excerpt_id": {"type": "integer"},
                    "quote": {"type": "string"},
                    "claim": {"type": "string"},
                },
                "required": ["excerpt_id", "quote", "claim"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def _temporal_status(status: DocumentStatus, effective: date | None, as_of: date) -> TemporalStatus:
    if status == DocumentStatus.PROPOSED:
        return TemporalStatus.PROPOSED
    if status in (DocumentStatus.SUPERSEDED, DocumentStatus.WITHDRAWN, DocumentStatus.STAYED):
        return TemporalStatus.SUPERSEDED
    if effective is not None and effective > as_of:
        return TemporalStatus.PENDING_EFFECTIVE
    return TemporalStatus.IN_FORCE


def _locate(document_text: str, quote: str, hint: RetrievedChunk) -> tuple[int, int]:
    """Find ``quote`` in the document, preferring the chunk it was supposedly drawn from.

    Returns the chunk's own span when the quote cannot be found -- deliberately, so the gate
    fails the byte comparison and drops the claim. Silently "fixing" an unlocatable quote is
    how a fabricated citation becomes a verified one.
    """
    window_start, window_end = hint.chunk.char_start, hint.chunk.char_end
    position = document_text.find(quote, window_start, window_end)
    if position == -1:
        # Model may have quoted across a chunk edge; widen before giving up.
        position = document_text.find(quote)
    if position == -1:
        return window_start, window_end
    return position, position + len(quote)


def _build_claim(
    *,
    claim_text: str,
    quote: str,
    char_start: int,
    char_end: int,
    hit: RetrievedChunk,
    as_of: date,
) -> EvidenceClaim:
    return EvidenceClaim(
        claim=claim_text.strip(),
        quote=quote,
        document_id=hit.document_id,
        chunk_id=hit.chunk.id,
        char_start=char_start,
        char_end=char_end,
        citation=hit.citation,
        source_url=hit.source_url,
        as_of=as_of,
        temporal_status=_temporal_status(hit.status, hit.effective_date, as_of),
        effective_date=hit.effective_date,
    )


def _extract_generative(
    query: str, hits: list[RetrievedChunk], as_of: date, llm: LLMClient
) -> list[EvidenceClaim]:
    excerpts = "\n\n".join(
        f"[excerpt {i}] (source: {h.citation} \u2014 {h.title})\n{h.chunk.text}"
        for i, h in enumerate(hits)
    )
    result = llm.complete_json(
        system=_EXTRACTION_SYSTEM,
        user=f"QUESTION:\n{query}\n\nEXCERPTS:\n{excerpts}",
        schema=_EXTRACTION_SCHEMA,
    )

    claims: list[EvidenceClaim] = []
    for item in result.get("claims", [])[:MAX_CLAIMS]:
        index = item.get("excerpt_id")
        if not isinstance(index, int) or not 0 <= index < len(hits):
            logger.warning("model referenced unknown excerpt %r; dropping claim", index)
            continue
        hit = hits[index]
        quote = item.get("quote", "")
        claim_text = item.get("claim", "")
        if not quote or not claim_text:
            continue

        document = get_document(hit.document_id)
        if document is None:
            continue
        start, end = _locate(document.text, quote, hit)
        claims.append(
            _build_claim(
                claim_text=claim_text, quote=quote, char_start=start, char_end=end,
                hit=hit, as_of=as_of,
            )
        )
    return claims


def _extract_deterministic(
    query: str, hits: list[RetrievedChunk], as_of: date
) -> list[EvidenceClaim]:
    """Select the highest-scoring verbatim sentences as evidence.

    Claim and quote are identical here, which is the honest representation: with no
    generative model there is no paraphrase, and pretending otherwise would fake a capability
    the offline path does not have.
    """
    query_terms = content_terms(query)
    if not query_terms:
        return []

    weights = idf_weights([h.chunk.text for h in hits])
    scored: list[tuple[float, RetrievedChunk, int, int]] = []

    for hit in hits:
        for start, end in sentence_spans(hit.chunk.text, offset=hit.chunk.char_start):
            length = end - start
            if not MIN_QUOTE_CHARS <= length <= MAX_QUOTE_CHARS:
                continue
            local = hit.chunk.text[start - hit.chunk.char_start : end - hit.chunk.char_start]
            score = score_against_query(local, query_terms, weights)
            if score > 0:
                scored.append((score, hit, start, end))

    scored.sort(key=lambda s: s[0], reverse=True)

    claims: list[EvidenceClaim] = []
    seen_documents: dict[UUID, int] = {}
    for _score, hit, start, end in scored:
        if len(claims) >= MAX_CLAIMS:
            break
        # Cap per-document claims so a single verbose rule cannot monopolise the evidence
        # set and manufacture the appearance of corroboration.
        if seen_documents.get(hit.document_id, 0) >= 3:
            continue
        document = get_document(hit.document_id)
        if document is None:
            continue
        quote = document.text[start:end]
        if not quote.strip():
            continue
        seen_documents[hit.document_id] = seen_documents.get(hit.document_id, 0) + 1
        claims.append(
            _build_claim(
                claim_text=" ".join(quote.split()),
                quote=quote,
                char_start=start,
                char_end=end,
                hit=hit,
                as_of=as_of,
            )
        )
    return claims


def extract_claims(
    query: str,
    hits: list[RetrievedChunk],
    *,
    as_of: date | None = None,
    llm: LLMClient | None = None,
) -> list[EvidenceClaim]:
    """Extract candidate evidence. Nothing here is verified -- that is the gate's job."""
    as_of = as_of or date.today()
    if not hits:
        return []
    llm = llm or build_llm()

    if llm.is_generative:
        try:
            return _extract_generative(query, hits, as_of, llm)
        except Exception:
            logger.exception("generative extraction failed; falling back to deterministic")

    return _extract_deterministic(query, hits, as_of)
