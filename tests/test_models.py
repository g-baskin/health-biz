"""Schema-contract tests.

The evidence/inference separation is only real if the types enforce it. These tests assert
that the dangerous states are literally unconstructable, rather than merely discouraged.
"""

from __future__ import annotations

from datetime import date
from uuid import uuid4

import pytest

from regintel.models import (
    IN_FORCE_STATUSES,
    AnalysisResult,
    Chunk,
    Confidence,
    Document,
    DocumentStatus,
    EvidenceClaim,
    InvestmentThesis,
    TemporalStatus,
    VerificationFailure,
)
from tests.conftest import make_claim


def _thesis(**overrides) -> InvestmentThesis:
    payload = {
        "claim": "Reimbursement pressure is easing for hospice operators.",
        "reasoning": "A finalized payment update raises per-diem revenue.",
        "assumptions": ["Volumes hold steady."],
        "disconfirming_evidence": ["The change may already be priced in."],
    }
    payload.update(overrides)
    return InvestmentThesis(**payload)


# --- the inference layer cannot borrow authority -----------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Buy the sector per 89 FR 8758.",
        "As required by 42 CFR 422.119, margins expand.",
        "See 91 fr 49118 for details.",
    ],
)
def test_thesis_rejects_legal_citations_in_prose(text: str) -> None:
    with pytest.raises(ValueError, match="citations belong to supported_by"):
        _thesis(claim=text)

    with pytest.raises(ValueError, match="citations belong to supported_by"):
        _thesis(reasoning=text)


def test_thesis_requires_assumptions() -> None:
    with pytest.raises(ValueError):
        _thesis(assumptions=[])


def test_thesis_requires_disconfirming_evidence() -> None:
    """Retrieval returns confirming passages by construction; the counter-case is forced."""
    with pytest.raises(ValueError):
        _thesis(disconfirming_evidence=[])


def test_thesis_cannot_declare_itself_non_speculative() -> None:
    with pytest.raises(ValueError, match="speculative by definition"):
        _thesis(is_speculative=False)


def test_thesis_without_premises_is_not_considered_verified() -> None:
    assert _thesis().all_premises_verified is False


# --- the serving envelope refuses laundered output ---------------------------------------


def test_result_refuses_thesis_with_unverified_premises(sample_document: Document) -> None:
    unverified = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    with pytest.raises(ValueError, match="premises failed verification"):
        AnalysisResult(
            query="q",
            as_of=date(2026, 8, 11),
            thesis=_thesis(supported_by=[unverified]),
        )


def test_result_accepts_thesis_with_verified_premises(sample_document: Document) -> None:
    verified = make_claim(
        sample_document, "Continuous home care is paid at an hourly rate of $73.94."
    ).model_copy(update={"verified": True})
    result = AnalysisResult(
        query="q",
        as_of=date(2026, 8, 11),
        evidence=[verified],
        thesis=_thesis(supported_by=[verified]),
    )
    assert result.thesis is not None


def test_result_evidence_must_be_verified(sample_document: Document) -> None:
    unverified = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    with pytest.raises(ValueError, match="verified claims only"):
        AnalysisResult(query="q", as_of=date(2026, 8, 11), evidence=[unverified])


def test_result_cannot_both_abstain_and_answer(sample_document: Document) -> None:
    from regintel.models import Abstention

    verified = make_claim(
        sample_document, "Continuous home care is paid at an hourly rate of $73.94."
    ).model_copy(update={"verified": True})
    with pytest.raises(ValueError, match="cannot both abstain"):
        AnalysisResult(
            query="q",
            as_of=date(2026, 8, 11),
            evidence=[verified],
            thesis=_thesis(supported_by=[verified]),
            abstained=Abstention(reason="r", verified_claim_count=0, required_claim_count=2),
        )


# --- claim invariants --------------------------------------------------------------------


def test_verified_claim_cannot_carry_a_failure(sample_document: Document) -> None:
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    with pytest.raises(ValueError, match="cannot carry a failure"):
        claim.model_copy(
            update={"verified": True, "failure": VerificationFailure.SPAN_MISMATCH}
        ).model_validate(
            claim.model_copy(
                update={"verified": True, "failure": VerificationFailure.SPAN_MISMATCH}
            ).model_dump()
        )


def test_superseded_claim_can_never_be_verified(sample_document: Document) -> None:
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    payload = claim.model_dump()
    payload.update({"verified": True, "temporal_status": TemporalStatus.SUPERSEDED})
    with pytest.raises(ValueError, match="superseded claim can never be served"):
        EvidenceClaim.model_validate(payload)


def test_temporal_labels_never_read_as_present_tense_law(sample_document: Document) -> None:
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    pending = claim.model_copy(update={"temporal_status": TemporalStatus.PENDING_EFFECTIVE})
    proposed = claim.model_copy(update={"temporal_status": TemporalStatus.PROPOSED})
    assert "NOT YET EFFECTIVE" in pending.temporal_label
    assert "NOT LAW" in proposed.temporal_label


# --- document temporal logic -------------------------------------------------------------


def test_in_force_statuses_exclude_proposals_and_supersessions() -> None:
    assert DocumentStatus.PROPOSED not in IN_FORCE_STATUSES
    assert DocumentStatus.SUPERSEDED not in IN_FORCE_STATUSES
    assert DocumentStatus.WITHDRAWN not in IN_FORCE_STATUSES
    assert DocumentStatus.AMENDED in IN_FORCE_STATUSES, "an amended rule is still operative law"


def test_document_in_force_respects_effective_date(sample_document: Document) -> None:
    assert sample_document.in_force_on(date(2026, 10, 2)) is True
    assert sample_document.in_force_on(date(2026, 9, 30)) is False


def test_superseded_document_is_never_in_force(sample_document: Document) -> None:
    superseded = sample_document.model_copy(update={"superseded_by": ["2027-00001"]})
    assert superseded.in_force_on(date(2030, 1, 1)) is False


def test_chunk_offset_validation() -> None:
    with pytest.raises(ValueError, match="must exceed char_start"):
        Chunk(document_id=uuid4(), ordinal=0, char_start=10, char_end=10, text="")


def test_confidence_ordering_is_explicit() -> None:
    assert {c.value for c in Confidence} == {"low", "medium", "high"}
