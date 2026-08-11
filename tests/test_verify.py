"""Verification gate tests.

These are the tests that matter most. Each targets one documented failure mode with a
deliberately malicious input, because a gate that has only ever seen honest claims has not
been tested at all.

Database access is stubbed via monkeypatch so the gate's logic is exercised in isolation --
a gate that only works against a populated Postgres is a gate that cannot be tested in CI.
"""

from __future__ import annotations

from datetime import date
from uuid import uuid4

import pytest

from regintel.llm import ExtractiveClient
from regintel.models import (
    Document,
    DocumentStatus,
    EvidenceClaim,
    TemporalStatus,
    VerificationFailure,
)
from regintel.verify import (
    content_is_preserved,
    normalize_for_comparison,
    span_similarity,
    verify_claims,
)
from tests.conftest import make_claim

AS_OF = date(2026, 8, 11)


@pytest.fixture
def gate_env(monkeypatch: pytest.MonkeyPatch, sample_document: Document):
    """Wire the gate to an in-memory document store."""
    store: dict[object, Document] = {sample_document.id: sample_document}
    successors: dict[str, list[Document]] = {}

    monkeypatch.setattr("regintel.verify.get_document", lambda did: store.get(did))
    monkeypatch.setattr("regintel.verify.find_successors", lambda sid: successors.get(sid, []))
    monkeypatch.setattr(
        "regintel.verify.get_document_by_citation",
        lambda sid: next((d for d in store.values() if d.source_id == sid), None),
    )
    monkeypatch.setattr("regintel.verify.log_verification", lambda *a, **k: None)
    return store, successors


def _run(claims: list[EvidenceClaim], *, min_verified: int = 1):
    return verify_claims(
        "test query",
        claims,
        as_of=AS_OF,
        llm=ExtractiveClient(),
        min_verified=min_verified,
        persist=False,
    )


# --- span matching ----------------------------------------------------------------------


def test_honest_quote_passes(gate_env, sample_document: Document) -> None:
    claim = make_claim(sample_document, "The hospice payment update percentage for FY 2027 is 2.8 percent.")
    report = _run([claim])
    assert len(report.verified) == 1
    assert report.verified[0].verified is True
    assert report.verified[0].failure is None


def test_fabricated_quote_is_rejected(gate_env, sample_document: Document) -> None:
    """A quote that never appears in the source must not survive."""
    honest = make_claim(sample_document, "The hospice payment update percentage for FY 2027 is 2.8 percent.")
    fabricated = honest.model_copy(
        update={"quote": "CMS finalized a 47.3 percent payment increase for all hospice providers."}
    )
    report = _run([fabricated])
    assert not report.verified
    assert report.rejected[0].failure is VerificationFailure.SPAN_MISMATCH


def test_shifted_offsets_are_rejected(gate_env, sample_document: Document) -> None:
    """Right text, wrong location -- the mis-attribution case."""
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    shifted = claim.model_copy(
        update={"char_start": claim.char_start + 60, "char_end": claim.char_end + 60}
    )
    report = _run([shifted])
    assert not report.verified
    assert report.rejected[0].failure is VerificationFailure.SPAN_MISMATCH


def test_altered_number_in_quote_is_rejected(gate_env, sample_document: Document) -> None:
    """The tolerance band must never absorb a changed figure.

    This is the most dangerous near-miss: a quote that is 98% identical to the source but
    states a different payment rate would pass a naive similarity threshold while being
    materially false.
    """
    claim = make_claim(sample_document, "The hospice payment update percentage for FY 2027 is 2.8 percent.")
    tampered = claim.model_copy(
        update={"quote": "The hospice payment update percentage for FY 2027 is 9.8 percent."}
    )
    report = _run([tampered])
    assert not report.verified
    assert report.rejected[0].failure is VerificationFailure.SPAN_MISMATCH


def test_whitespace_and_dash_noise_is_tolerated(gate_env, sample_document: Document) -> None:
    """Hard-wrapped regulatory text must not cause false rejections."""
    claim = make_claim(sample_document, "This final rule updates the hospice wage index, payment rates, and aggregate cap amount\nfor fiscal year 2027.")
    rewrapped = claim.model_copy(
        update={
            "quote": "This final rule updates the hospice wage index, payment rates, and "
            "aggregate cap amount   for fiscal year 2027."
        }
    )
    report = _run([rewrapped])
    assert len(report.verified) == 1


def test_unknown_document_is_rejected(gate_env, sample_document: Document) -> None:
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    orphan = claim.model_copy(update={"document_id": uuid4()})
    report = _run([orphan])
    assert report.rejected[0].failure is VerificationFailure.UNKNOWN_CHUNK


# --- temporal validity ------------------------------------------------------------------


def test_superseded_document_is_rejected_and_successor_surfaced(
    gate_env, sample_document: Document
) -> None:
    """The dominant failure mode: real quote, real source, no longer the law."""
    store, _ = gate_env
    successor = sample_document.model_copy(
        update={
            "id": uuid4(),
            "source_id": "2027-00001",
            "citation": "92 FR 10000",
            "supersedes": [sample_document.source_id],
        }
    )
    store[successor.id] = successor
    store[sample_document.id] = sample_document.model_copy(
        update={"status": DocumentStatus.SUPERSEDED, "superseded_by": [successor.source_id]}
    )

    claim = make_claim(sample_document, "The hospice payment update percentage for FY 2027 is 2.8 percent.")
    report = _run([claim])

    assert not report.verified
    rejected = report.rejected[0]
    assert rejected.failure is VerificationFailure.SUPERSEDED
    assert rejected.temporal_status is TemporalStatus.SUPERSEDED
    # Surfacing the successor is the point: silence would leave the analyst believing
    # nothing changed.
    assert "92 FR 10000" in rejected.successor_citations


def test_withdrawn_document_is_rejected(gate_env, sample_document: Document) -> None:
    store, _ = gate_env
    store[sample_document.id] = sample_document.model_copy(
        update={"status": DocumentStatus.WITHDRAWN}
    )
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    assert _run([claim]).rejected[0].failure is VerificationFailure.SUPERSEDED


def test_pending_rule_passes_but_is_labelled_not_yet_effective(
    gate_env, sample_document: Document
) -> None:
    """Finalized-but-future rules are the core signal: retrieved, but never as current law."""
    claim = make_claim(sample_document, "The aggregate cap amount for the FY 2027 cap year is $34,465.34.")
    report = _run([claim])

    verified = report.verified[0]
    assert verified.temporal_status is TemporalStatus.PENDING_EFFECTIVE
    assert "NOT YET EFFECTIVE" in verified.temporal_label
    assert "2026-10-01" in verified.temporal_label


def test_in_force_rule_is_labelled_in_force(gate_env, sample_document: Document) -> None:
    store, _ = gate_env
    store[sample_document.id] = sample_document.model_copy(
        update={"status": DocumentStatus.EFFECTIVE, "effective_date": date(2025, 1, 1)}
    )
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    verified = _run([claim]).verified[0]
    assert verified.temporal_status is TemporalStatus.IN_FORCE
    assert "in force" in verified.temporal_label


def test_proposed_rule_is_labelled_not_law(gate_env, sample_document: Document) -> None:
    store, _ = gate_env
    store[sample_document.id] = sample_document.model_copy(
        update={"status": DocumentStatus.PROPOSED, "effective_date": None}
    )
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    verified = _run([claim]).verified[0]
    assert verified.temporal_status is TemporalStatus.PROPOSED
    assert "NOT LAW" in verified.temporal_label


def test_as_of_date_governs_temporal_status(gate_env, sample_document: Document) -> None:
    """The same claim is pending before the effective date and in force after it."""
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")

    before = verify_claims(
        "q", [claim], as_of=date(2026, 9, 30), llm=ExtractiveClient(), min_verified=1, persist=False
    )
    after = verify_claims(
        "q", [claim], as_of=date(2026, 10, 2), llm=ExtractiveClient(), min_verified=1, persist=False
    )
    assert before.verified[0].temporal_status is TemporalStatus.PENDING_EFFECTIVE
    assert after.verified[0].temporal_status is TemporalStatus.IN_FORCE


# --- support checking -------------------------------------------------------------------


def test_unsupported_claim_is_rejected(gate_env, sample_document: Document) -> None:
    """Real source, correct quote, claim it does not establish."""
    claim = make_claim(
        sample_document,
        "Continuous home care is paid at an hourly rate of $73.94.",
        claim_text="CMS will reduce hospice payments by twelve percent in 2028 and delist providers.",
    )
    report = _run([claim])
    assert not report.verified
    assert report.rejected[0].failure is VerificationFailure.UNSUPPORTED


# --- abstention -------------------------------------------------------------------------


def test_abstains_below_threshold(gate_env, sample_document: Document) -> None:
    claim = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    report = _run([claim], min_verified=3)
    assert report.abstention is not None
    assert report.abstention.verified_claim_count == 1
    assert report.abstention.required_claim_count == 3


def test_no_abstention_when_threshold_met(gate_env, sample_document: Document) -> None:
    claims = [
        make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94."),
        make_claim(sample_document, "The aggregate cap amount for the FY 2027 cap year is $34,465.34."),
    ]
    assert _run(claims, min_verified=2).abstention is None


def test_empty_input_abstains(gate_env) -> None:
    report = _run([], min_verified=1)
    assert report.abstention is not None
    assert report.total == 0


def test_gate_reports_failure_breakdown(gate_env, sample_document: Document) -> None:
    honest = make_claim(sample_document, "Continuous home care is paid at an hourly rate of $73.94.")
    fabricated = honest.model_copy(update={"quote": "totally invented text not in the source"})
    report = _run([honest, fabricated], min_verified=1)
    assert report.pass_rate == pytest.approx(0.5)
    assert report.failure_counts() == {"span_mismatch": 1}


# --- similarity primitives --------------------------------------------------------------


def test_normalization_preserves_meaning_bearing_characters() -> None:
    normalized = normalize_for_comparison("The rate is 2.8 percent\nfor FY 2027.")
    assert "2.8" in normalized
    assert "2027" in normalized
    # Case is meaning-bearing enough to keep; only whitespace collapses.
    assert "The" in normalized


def test_normalization_collapses_wrapping_and_smart_punctuation() -> None:
    assert normalize_for_comparison("a  b\n\tc") == "a b c"
    assert normalize_for_comparison("\u201cquoted\u201d") == '"quoted"'
    assert normalize_for_comparison("a\u2014b") == "a--b"


def test_span_similarity_bounds() -> None:
    assert span_similarity("identical text", "identical text") == 1.0
    assert span_similarity("", "") == 1.0
    assert span_similarity("abc", "") == 0.0
    assert 0.0 < span_similarity("the rate is 2.8 percent", "the rate is 9.8 percent") < 1.0


def test_similarity_alone_would_absorb_a_digit_swap() -> None:
    """Documents *why* the gate cannot rely on a similarity threshold.

    This assertion is the bug that motivated ``content_is_preserved``: a changed payment rate
    scores above 0.95. If this ever starts failing, the threshold logic can be simplified --
    until then, similarity must never be the only check.
    """
    assert span_similarity("the rate is 2.8 percent", "the rate is 9.8 percent") > 0.95


@pytest.mark.parametrize(
    ("expected", "actual", "preserved"),
    [
        ("the rate is 2.8 percent", "the rate is 9.8 percent", False),
        ("cap amount is $34,465.34", "cap amount is $34,465.34", True),
        ("cap amount is $34,465.34", "cap amount is $34,465.35", False),
        ("effective October 1, 2026", "effective October 1, 2027", False),
        ("the provider shall not bill", "the provider shall bill", False),
        ("the provider shall bill", "the provider shall not bill", False),
        ("rate is 2.8 percent", "rate  is\n2.8   percent", True),
        ("paid at 73.94 per hour", "paid at 73.94 per hour", True),
        ("1,000 beneficiaries", "1000 beneficiaries", True),
    ],
)
def test_content_preservation_guards_numbers_and_negations(
    expected: str, actual: str, preserved: bool
) -> None:
    assert content_is_preserved(expected, actual)[0] is preserved


def test_altered_date_is_rejected(gate_env, sample_document: Document) -> None:
    claim = make_claim(sample_document, "The aggregate cap amount for the FY 2027 cap year is $34,465.34.")
    tampered = claim.model_copy(
        update={"quote": "The aggregate cap amount for the FY 2028 cap year is $34,465.34."}
    )
    assert not _run([tampered]).verified


def test_dropped_negation_is_rejected(gate_env, sample_document: Document) -> None:
    """Dropping a 'not' inverts a regulatory obligation while barely moving similarity."""
    document = sample_document.model_copy(
        update={"text": sample_document.text + "\n\nA hospice shall not bill for these services."}
    )
    store, _ = gate_env
    store[document.id] = document
    claim = make_claim(document, "A hospice shall not bill for these services.")
    tampered = claim.model_copy(update={"quote": "A hospice shall  bill for these services."})
    assert not _run([tampered]).verified
