"""Shared fixtures.

Tests are split by dependency: everything that can run without Postgres does, and the
database-backed tests skip cleanly when no server is reachable. The gate's core logic
(span matching, entailment, abstention) is deliberately in the no-database group so it
remains testable anywhere.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest

from regintel.models import (
    Chunk,
    DocType,
    Document,
    DocumentStatus,
    EvidenceClaim,
    Source,
)

SAMPLE_TEXT = """DEPARTMENT OF HEALTH AND HUMAN SERVICES

Centers for Medicare & Medicaid Services

42 CFR Parts 418 and 484

I. Executive Summary

A. Purpose

This final rule updates the hospice wage index, payment rates, and aggregate cap amount
for fiscal year 2027. The hospice payment update percentage for FY 2027 is 2.8 percent.

B. Payment Rates

We are finalizing a routine home care rate of $224.62 per day for days one through sixty.
Continuous home care is paid at an hourly rate of $73.94.

II. Provisions of the Final Rule

The aggregate cap amount for the FY 2027 cap year is $34,465.34. This amount reflects the
statutory update described in section 1814(i)(2)(B) of the Act.
"""


@pytest.fixture
def sample_text() -> str:
    return SAMPLE_TEXT


@pytest.fixture
def sample_document() -> Document:
    return Document(
        source=Source.FEDERAL_REGISTER,
        source_id="2026-15686",
        citation="91 FR 49118",
        title="Medicare Program; FY 2027 Hospice Wage Index and Payment Rate Update",
        agencies=["Health and Human Services Department"],
        doc_type=DocType.RULE,
        status=DocumentStatus.FINAL,
        published_at=date(2026, 8, 3),
        effective_date=date(2026, 10, 1),
        content_hash="deadbeef",
        source_url="https://example.invalid/doc",
        retrieved_at=datetime.now(UTC),
        text=SAMPLE_TEXT,
    )


def make_claim(
    document: Document,
    quote: str,
    *,
    claim_text: str | None = None,
    as_of: date = date(2026, 8, 11),
) -> EvidenceClaim:
    """Build a claim whose offsets genuinely locate ``quote`` in ``document``."""
    start = document.text.index(quote)
    return EvidenceClaim(
        claim=claim_text or quote,
        quote=quote,
        document_id=document.id,
        chunk_id=uuid4(),
        char_start=start,
        char_end=start + len(quote),
        citation=document.citation,
        source_url=document.source_url,
        as_of=as_of,
        effective_date=document.effective_date,
    )


@pytest.fixture
def sample_chunk(sample_document: Document) -> Chunk:
    return Chunk(
        document_id=sample_document.id,
        ordinal=0,
        section_path="I. Executive Summary > A. Purpose",
        char_start=0,
        char_end=40,
        text=SAMPLE_TEXT[:40],
    )
