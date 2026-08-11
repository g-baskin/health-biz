"""Core domain model.

Two invariants are load-bearing and enforced here rather than in prompts:

1. A ``Chunk`` always satisfies ``source_text[char_start:char_end] == text``. That equality
   is what makes the verification gate's span check possible at all.
2. An ``InvestmentThesis`` cannot carry a citation. It references ``EvidenceClaim``s as
   premises, and the API layer refuses to serve one whose premises failed verification.
   Speculation therefore cannot inherit the credibility of a source.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

_CITATION_PATTERN = re.compile(r"\b\d+\s+FR\s+\d+\b|\b\d+\s+CFR\s+[\d.]+\b", re.IGNORECASE)
"""Legal citation shapes we refuse to allow inside speculative prose."""


class DocumentStatus(StrEnum):
    """Lifecycle state of a regulatory document.

    ``IN_FORCE_STATUSES`` is the default retrieval filter. Everything else is reachable
    only through an explicit historical query, because presenting superseded text as
    current is the dominant failure mode for this corpus.
    """

    PROPOSED = "proposed"
    FINAL = "final"
    EFFECTIVE = "effective"
    AMENDED = "amended"
    SUPERSEDED = "superseded"
    STAYED = "stayed"
    WITHDRAWN = "withdrawn"


IN_FORCE_STATUSES: frozenset[DocumentStatus] = frozenset(
    {DocumentStatus.FINAL, DocumentStatus.EFFECTIVE, DocumentStatus.AMENDED}
)
"""Statuses eligible for "what is the rule today?" questions.

``AMENDED`` is included deliberately: an amended rule is still operative law, just modified.
``PROPOSED`` is excluded because a proposal is not law — conflating the two is the second
most common grounding error after staleness.
"""


class TemporalStatus(StrEnum):
    """How a cited source relates to the query date.

    This is annotation, not filtering, and the distinction is the point. A finalized rule
    with a future effective date is the single highest-signal document type in this corpus:
    legally settled, economically forward-looking, and precisely what an analyst is looking
    for. Hiding it would gut the product. Presenting it as *current law* would be the
    staleness failure in mirror image.

    So every claim carries its temporal state and every renderer is obliged to show it.
    """

    IN_FORCE = "in_force"
    """Effective on or before the query date, not superseded. Current law."""

    PENDING_EFFECTIVE = "pending_effective"
    """Finalized but not yet effective. Citable, but never as present-tense law."""

    PROPOSED = "proposed"
    """Not law. Citable only as a proposal."""

    SUPERSEDED = "superseded"
    """No longer operative. Never served as verified evidence."""


class DocType(StrEnum):
    RULE = "rule"
    PROPOSED_RULE = "proposed_rule"
    NOTICE = "notice"
    PRESIDENTIAL_DOCUMENT = "presidential_document"
    OTHER = "other"


class Source(StrEnum):
    FEDERAL_REGISTER = "federal_register"
    ECFR = "ecfr"
    CMS_COVERAGE = "cms_coverage"
    GOVINFO = "govinfo"


class Confidence(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VerificationFailure(StrEnum):
    """Why a claim did not survive the gate. Logged per claim so fabrication rate is
    measured rather than assumed."""

    SPAN_MISMATCH = "span_mismatch"
    """Quote does not match the source at its declared offsets — fabricated or corrupted."""

    UNKNOWN_CHUNK = "unknown_chunk"
    """Claim references a chunk id that does not exist — wholly invented citation."""

    SUPERSEDED = "superseded"
    """Source is real and quoted correctly but no longer in force as of the query date."""

    NOT_YET_EFFECTIVE = "not_yet_effective"
    """Source is final but its effective date is in the future."""

    UNSUPPORTED = "unsupported"
    """Quote is genuine but does not entail the claim — the attribution error."""


class Document(BaseModel):
    """A regulatory document as published, plus the temporal state that decides whether it
    may be cited as current."""

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    source: Source
    source_id: str
    """Publisher's stable identifier (e.g. Federal Register document number)."""

    citation: str
    """Human-facing legal citation, e.g. "89 FR 8758"."""

    title: str
    agencies: list[str] = Field(default_factory=list)
    doc_type: DocType
    status: DocumentStatus

    published_at: date
    effective_date: date | None = None
    comment_close: date | None = None

    supersedes: list[str] = Field(default_factory=list)
    superseded_by: list[str] = Field(default_factory=list)
    """Source ids, not UUIDs: a successor may be referenced before it is ingested."""

    content_hash: str
    """SHA-256 of the normalized body text. Drives idempotent re-indexing."""

    source_url: str
    raw_path: str | None = None
    """Location of the immutable raw API response, so we can re-parse without re-fetching."""

    retrieved_at: datetime
    text: str = ""
    """Normalized full text. The substring authority for every span check."""

    @property
    def is_in_force_status(self) -> bool:
        return self.status in IN_FORCE_STATUSES and not self.superseded_by

    def in_force_on(self, as_of: date) -> bool:
        """Whether this document may be cited as current law on ``as_of``."""
        return self.is_in_force_status and (
            self.effective_date is None or self.effective_date <= as_of
        )


class Chunk(BaseModel):
    """A retrievable slice of a document, carrying the exact offsets that let any quote be
    byte-compared against the source."""

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    ordinal: int
    section_path: str = ""
    """Human-readable heading trail, e.g. "II. Provisions > B. Payment Rates"."""

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def _offsets_consistent(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError(
                f"char_end ({self.char_end}) must exceed char_start ({self.char_start})"
            )
        span = self.char_end - self.char_start
        if span != len(self.text):
            raise ValueError(
                f"offset span ({span}) != len(text) ({len(self.text)}); "
                "chunk offsets must index the source exactly"
            )
        return self

    def verify_against(self, source_text: str) -> bool:
        """The chunking invariant, checkable at any later time."""
        return source_text[self.char_start : self.char_end] == self.text


class EvidenceClaim(BaseModel):
    """A verifiable, citable statement of fact backed by a verbatim span.

    ``verified`` is set exclusively by the verification gate. The extraction layer is not
    permitted to assert it, which is why the field defaults to ``False`` and the gate
    returns new instances rather than mutating.
    """

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    claim: str
    """What the source says, in plain language."""

    quote: str
    """Verbatim span from the source. Must match ``char_start:char_end``."""

    document_id: UUID
    chunk_id: UUID
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    citation: str
    source_url: str
    as_of: date
    """The date this claim's temporal validity was assessed against."""

    temporal_status: TemporalStatus = TemporalStatus.IN_FORCE
    effective_date: date | None = None
    """Carried alongside the claim so a renderer can always state *when* it applies."""

    verified: bool = False
    failure: VerificationFailure | None = None
    failure_detail: str | None = None
    successor_citations: list[str] = Field(default_factory=list)
    """Populated on SUPERSEDED so an analyst sees what replaced the rule."""

    @model_validator(mode="after")
    def _verified_implies_no_failure(self) -> Self:
        if self.verified and self.failure is not None:
            raise ValueError("a verified claim cannot carry a failure reason")
        if self.verified and self.temporal_status is TemporalStatus.SUPERSEDED:
            raise ValueError("a superseded claim can never be served as verified evidence")
        return self

    @property
    def temporal_label(self) -> str:
        """Renderer-facing phrasing. Never let a pending rule read as present-tense law."""
        match self.temporal_status:
            case TemporalStatus.IN_FORCE:
                if self.effective_date:
                    return f"in force since {self.effective_date}"
                return "in force"
            case TemporalStatus.PENDING_EFFECTIVE:
                return f"FINALIZED — NOT YET EFFECTIVE (effective {self.effective_date})"
            case TemporalStatus.PROPOSED:
                return "PROPOSED — NOT LAW"
            case TemporalStatus.SUPERSEDED:
                return "SUPERSEDED — no longer operative"


class InvestmentThesis(BaseModel):
    """Model speculation. Never cited, always labeled, assumptions forced explicit.

    ``supported_by`` holds premises — the evidence the reasoning starts from. It is not a
    citation for the thesis itself, and the serving layer renders the two differently.
    """

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    claim: str
    reasoning: str
    assumptions: Annotated[list[str], Field(min_length=1)]
    """Required. A thesis with no stated assumptions is a thesis hiding its assumptions."""

    disconfirming_evidence: Annotated[list[str], Field(min_length=1)]
    """Required. Counters the one-sidedness that retrieval naturally produces."""

    supported_by: list[EvidenceClaim] = Field(default_factory=list)
    confidence: Confidence = Confidence.LOW
    affected_categories: list[str] = Field(default_factory=list)
    """Business *categories* (e.g. "ambulatory surgery centers"), not tickers. Phase 1 does
    not do entity resolution, and guessing issuers from category is exactly the kind of
    unsupported leap this schema exists to prevent."""

    is_speculative: bool = True

    @model_validator(mode="after")
    def _no_citations_in_speculation(self) -> Self:
        """Structurally prevent the laundering failure.

        If a thesis embeds a legal citation in its own prose, a reader cannot tell where
        evidence ends and speculation begins. Citations belong to ``supported_by``.
        """
        for field_name in ("claim", "reasoning"):
            value: str = getattr(self, field_name)
            if match := _CITATION_PATTERN.search(value):
                raise ValueError(
                    f"thesis.{field_name} contains legal citation {match.group(0)!r}; "
                    "citations belong to supported_by evidence, not to speculative prose"
                )
        if not self.is_speculative:
            raise ValueError("an InvestmentThesis is speculative by definition")
        return self

    @property
    def all_premises_verified(self) -> bool:
        return bool(self.supported_by) and all(c.verified for c in self.supported_by)


class Abstention(BaseModel):
    """Returned instead of a thesis when grounding is insufficient.

    Abstention is a feature. A system that always answers is a system that sometimes
    invents.
    """

    model_config = ConfigDict(frozen=True)

    reason: str
    verified_claim_count: int
    required_claim_count: int
    rejected: list[EvidenceClaim] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """The serving envelope. Evidence and inference are separate fields precisely so a
    client cannot render them as one undifferentiated block."""

    model_config = ConfigDict(frozen=True)

    query: str
    as_of: date
    evidence: list[EvidenceClaim] = Field(default_factory=list)
    """Verified only. Cited."""

    thesis: InvestmentThesis | None = None
    """Speculative. Uncited. May be ``None`` while evidence is still present."""

    abstained: Abstention | None = None
    rejected_claims: list[EvidenceClaim] = Field(default_factory=list)
    """Gate failures, retained for transparency and fabrication-rate measurement."""

    @model_validator(mode="after")
    def _thesis_requires_verified_premises(self) -> Self:
        """The type-level guarantee: an unverified premise cannot reach a client."""
        if self.thesis is not None:
            if not self.thesis.all_premises_verified:
                raise ValueError(
                    "refusing to serve a thesis whose premises failed verification"
                )
            if self.abstained is not None:
                raise ValueError("cannot both abstain and serve a thesis")
        if any(c.verified is False for c in self.evidence):
            raise ValueError("AnalysisResult.evidence must contain verified claims only")
        return self
