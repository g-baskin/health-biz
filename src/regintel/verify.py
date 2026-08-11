"""The verification gate.

Sits between generation and serving. Nothing reaches a client without passing through here,
and this module is the only place in the codebase permitted to set ``EvidenceClaim.verified``.

Four checks, in order, each targeting a distinct documented failure:

1. **Span match** -- catches fabricated and mis-attributed quotes by byte-comparing the quote
   against the document text at its declared offsets.
2. **Temporal validity** -- catches stale grounding, the dominant failure in a corpus that is
   mostly superseded text. A superseded source is rejected *and its successor is surfaced*,
   because an analyst who asked about a rule needs to learn it changed, not to receive
   silence.
3. **Support check** -- catches the attribution error: a real, correctly quoted source
   attached to a claim it does not actually establish. Span matching cannot see this.
4. **Abstention** -- if too few claims survive, refuse to answer.

Every outcome, pass or fail, is logged with its reason. That is what turns fabrication rate
into a measurement instead of an assumption.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher

from regintel.config import get_settings
from regintel.db import find_successors, get_document, log_verification
from regintel.llm import LLMClient, build_llm
from regintel.models import (
    Abstention,
    Document,
    EvidenceClaim,
    TemporalStatus,
    VerificationFailure,
)

logger = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")


def normalize_for_comparison(text: str) -> str:
    """Collapse whitespace and normalise the punctuation that PDF-to-text mangles.

    This is the tolerance band, and it is narrow on purpose. Regulatory text arrives with
    hard line wraps and inconsistent dashes and quotes, so demanding byte equality would
    reject honest quotes. But the tolerance must not extend to anything that could change
    meaning: no case folding, no stripping of digits or negations, no stemming. A quote that
    differs by a number is a different quote.
    """
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "--").replace("\u2013", "-")
    return _WHITESPACE.sub(" ", text).strip()


def span_similarity(expected: str, actual: str) -> float:
    a, b = normalize_for_comparison(expected), normalize_for_comparison(actual)
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


_NUMERIC = re.compile(r"\d+(?:[.,]\d+)*")
_NEGATIONS = frozenset({"not", "no", "nor", "never", "cannot", "except", "unless", "without"})


def _numeric_tokens(text: str) -> list[str]:
    """Every number in the text, in order, with thousands separators removed."""
    return [m.group(0).replace(",", "") for m in _NUMERIC.finditer(text)]


def _negation_tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w in _NEGATIONS]


def content_is_preserved(expected: str, actual: str) -> tuple[bool, str]:
    """Whether two strings carry identical meaning-bearing content.

    Similarity ratios are unsafe for regulatory text on their own, and the failure is not
    subtle: "the rate is 2.8 percent" versus "the rate is 9.8 percent" scores 0.96, sailing
    past a 0.95 threshold while stating a materially different payment rate. The longer the
    quote, the more a changed digit is diluted -- so a fuzzy threshold is *most* permissive
    exactly where the stakes are highest.

    So the tolerance band is restricted to formatting. Numbers and negations must match
    exactly; similarity is only ever allowed to forgive whitespace, wrapping, and punctuation
    noise around content that is otherwise identical.
    """
    expected_numbers, actual_numbers = _numeric_tokens(expected), _numeric_tokens(actual)
    if expected_numbers != actual_numbers:
        return False, f"numeric content differs: {expected_numbers} vs {actual_numbers}"

    expected_negations, actual_negations = _negation_tokens(expected), _negation_tokens(actual)
    if expected_negations != actual_negations:
        return False, (
            f"negation content differs: {expected_negations} vs {actual_negations}"
        )
    return True, ""


@dataclass
class GateReport:
    """Outcome of one gate run."""

    verified: list[EvidenceClaim] = field(default_factory=list)
    rejected: list[EvidenceClaim] = field(default_factory=list)
    abstention: Abstention | None = None

    @property
    def total(self) -> int:
        return len(self.verified) + len(self.rejected)

    @property
    def pass_rate(self) -> float:
        return len(self.verified) / self.total if self.total else 0.0

    def failure_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for claim in self.rejected:
            key = claim.failure.value if claim.failure else "unknown"
            counts[key] = counts.get(key, 0) + 1
        return counts


def _reject(
    claim: EvidenceClaim,
    failure: VerificationFailure,
    detail: str,
    *,
    successors: list[str] | None = None,
    temporal_status: TemporalStatus | None = None,
) -> EvidenceClaim:
    update = {
        "verified": False,
        "failure": failure,
        "failure_detail": detail,
        "successor_citations": successors or [],
    }
    if temporal_status is not None:
        update["temporal_status"] = temporal_status
    return claim.model_copy(update=update)


def check_span(claim: EvidenceClaim, document: Document, threshold: float) -> EvidenceClaim | None:
    """Return a rejection, or ``None`` when the span is good."""
    actual = document.text[claim.char_start : claim.char_end]
    similarity = span_similarity(claim.quote, actual)

    if similarity >= threshold:
        # Similarity alone is not sufficient. A near-miss that changes a rate, a date, or a
        # negation is the single most dangerous output this system could produce, because it
        # is materially false while looking perfectly cited.
        preserved, reason = content_is_preserved(claim.quote, actual)
        if preserved:
            return None
        return _reject(
            claim,
            VerificationFailure.SPAN_MISMATCH,
            f"quote near-matches {document.citation} at "
            f"[{claim.char_start}:{claim.char_end}] (similarity {similarity:.2f}) but {reason}",
        )

    return _reject(
        claim,
        VerificationFailure.SPAN_MISMATCH,
        f"quote does not match {document.citation} at [{claim.char_start}:{claim.char_end}] "
        f"(similarity {similarity:.2f} < {threshold:.2f})",
    )


def check_temporal(claim: EvidenceClaim, document: Document, as_of: date) -> EvidenceClaim:
    """Annotate temporal state, rejecting only sources that are no longer operative.

    ``PENDING_EFFECTIVE`` and ``PROPOSED`` pass. They are accurate, citable statements about
    real documents, and suppressing them would hide the most forward-looking signal in the
    corpus. What makes them safe is that the label travels with the claim and every renderer
    is obliged to display it -- so the claim can never be read as present-tense law.
    """
    if document.superseded_by:
        successors = [
            successor.citation
            for source_id in document.superseded_by
            if (successor := get_document_by_citation(source_id)) is not None
        ]
        return _reject(
            claim,
            VerificationFailure.SUPERSEDED,
            f"{document.citation} was superseded by {successors or document.superseded_by}",
            successors=successors or document.superseded_by,
            temporal_status=TemporalStatus.SUPERSEDED,
        )

    if document.status.value in ("superseded", "withdrawn", "stayed"):
        successors = [d.citation for d in find_successors(document.source_id)]
        return _reject(
            claim,
            VerificationFailure.SUPERSEDED,
            f"{document.citation} status is {document.status.value} as of {as_of}",
            successors=successors,
            temporal_status=TemporalStatus.SUPERSEDED,
        )

    if document.status.value == "proposed":
        return claim.model_copy(update={"temporal_status": TemporalStatus.PROPOSED})

    if document.effective_date is not None and document.effective_date > as_of:
        return claim.model_copy(
            update={
                "temporal_status": TemporalStatus.PENDING_EFFECTIVE,
                "effective_date": document.effective_date,
            }
        )

    return claim.model_copy(
        update={
            "temporal_status": TemporalStatus.IN_FORCE,
            "effective_date": document.effective_date,
        }
    )


def get_document_by_citation(source_id: str) -> Document | None:
    from regintel.db import get_document_by_source_id
    from regintel.models import Source

    return get_document_by_source_id(Source.FEDERAL_REGISTER, source_id)


def check_support(claim: EvidenceClaim, llm: LLMClient) -> EvidenceClaim | None:
    """Return a rejection when the quote does not entail the claim."""
    supported, reason = llm.entails(claim.quote, claim.claim)
    if supported:
        return None
    return _reject(claim, VerificationFailure.UNSUPPORTED, f"support check failed: {reason}")


def verify_claims(
    query: str,
    claims: list[EvidenceClaim],
    *,
    as_of: date | None = None,
    llm: LLMClient | None = None,
    min_verified: int | None = None,
    persist: bool = True,
) -> GateReport:
    """Run the gate over candidate claims."""
    settings = get_settings()
    as_of = as_of or date.today()
    llm = llm or build_llm()
    min_verified = settings.min_verified_claims if min_verified is None else min_verified

    report = GateReport()

    for candidate in claims:
        document = get_document(candidate.document_id)
        if document is None:
            report.rejected.append(
                _reject(
                    candidate,
                    VerificationFailure.UNKNOWN_CHUNK,
                    f"document {candidate.document_id} not found",
                )
            )
            continue

        rejection = check_span(candidate, document, settings.span_match_threshold)
        if rejection is not None:
            report.rejected.append(rejection)
            continue

        annotated = check_temporal(candidate, document, as_of)
        if annotated.failure is not None:
            report.rejected.append(annotated)
            continue

        if (rejection := check_support(annotated, llm)) is not None:
            report.rejected.append(rejection)
            continue

        report.verified.append(annotated.model_copy(update={"verified": True}))

    if len(report.verified) < min_verified:
        report.abstention = Abstention(
            reason=(
                f"insufficient grounding: {len(report.verified)} verified claim(s), "
                f"{min_verified} required. Refusing to speculate on thin evidence."
            ),
            verified_claim_count=len(report.verified),
            required_claim_count=min_verified,
            rejected=report.rejected,
        )

    if persist:
        try:
            log_verification(query, as_of, [*report.verified, *report.rejected])
        except Exception:
            logger.exception("failed to persist verification log")

    logger.info(
        "gate: %d/%d verified (%.0f%%), failures=%s",
        len(report.verified),
        report.total,
        report.pass_rate * 100,
        report.failure_counts(),
    )
    return report
