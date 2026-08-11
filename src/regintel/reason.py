"""Investment thesis generation -- the speculative layer.

Everything this module produces is model speculation, and the schema is built so it cannot
pretend otherwise:

- It consumes **only verified claims**. Unverified evidence never reaches the reasoner, so a
  thesis can never be built on a quote that failed the gate.
- ``InvestmentThesis`` rejects legal citations in its own prose. Speculation cannot borrow a
  citation's authority, because the type will not hold one.
- ``assumptions`` and ``disconfirming_evidence`` are required fields. A thesis with no stated
  assumptions is a thesis hiding them, and retrieval that only ever returns supporting
  passages produces confident one-sided conclusions by default.

The gap being managed: retrieval can ground "CMS finalized a 2.8% payment update." It can
never ground "therefore buy $XYZ." That second step is unfalsifiable by any amount of
retrieval quality, so it is quarantined rather than improved.
"""

from __future__ import annotations

import logging
from typing import Any

from regintel.llm import LLMClient, build_llm, content_terms
from regintel.models import Confidence, EvidenceClaim, InvestmentThesis, TemporalStatus

logger = logging.getLogger(__name__)

_THESIS_SYSTEM = """You are a regulatory analyst writing impersonal research for other
analysts. You are given verified quotations from US healthcare regulatory documents.

Your task: describe what economic pressure these regulatory facts create, and for which
CATEGORIES of business.

Hard constraints:
1. Never name a public company, ticker, or security. You reason about categories
   ("ambulatory surgery centers", "dialysis providers"), never issuers.
2. Never give buy/sell/hold guidance or price expectations. You are describing mechanisms,
   not making recommendations.
3. Do NOT restate legal citations (like "89 FR 8758" or "42 CFR 422.119") in your prose.
   The evidence layer carries citations; your text must not.
4. State your assumptions explicitly. Every causal step from "this rule changed" to "margins
   move" rests on assumptions about volume, payer mix, substitution, and timing. Name them.
5. Supply genuine disconfirming evidence -- reasons this reading could be wrong. Not
   token hedging.
6. If the evidence does not support any economic reading, say so and keep confidence low.
"""

_THESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claim": {"type": "string"},
        "reasoning": {"type": "string"},
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "disconfirming_evidence": {"type": "array", "items": {"type": "string"}},
        "affected_categories": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": [
        "claim",
        "reasoning",
        "assumptions",
        "disconfirming_evidence",
        "affected_categories",
        "confidence",
    ],
    "additionalProperties": False,
}

_STANDING_ASSUMPTIONS = (
    "Regulatory text translates into realised economics only if provider behaviour, volumes, "
    "and payer mix stay roughly as they are today.",
    "Affected businesses are assumed not to have already repriced, hedged, or restructured in "
    "anticipation of this rule.",
    "Second-order effects (substitution to other care settings, offsetting rule changes) are "
    "not modelled.",
)

_STANDING_DISCONFIRMERS = (
    "Retrieval returns passages matching the query, so evidence supporting a contrary reading "
    "may simply not have been retrieved.",
    "Regulatory impact is frequently priced in before the effective date, so a real rule change "
    "need not imply any future revaluation.",
    "Comment-period changes, litigation, or a subsequent rule can alter or stay this outcome "
    "before it takes effect.",
)


def _cap_confidence(claims: list[EvidenceClaim], proposed: Confidence) -> Confidence:
    """Lower confidence when the evidence base is thin, narrow, or not yet operative.

    Confidence is a property of the evidence, not a rhetorical flourish for the model to
    choose. A single-source thesis built on a rule that has not taken effect is a low
    confidence thesis regardless of how assured the prose sounds.
    """
    if len(claims) < 2 or len({c.document_id for c in claims}) < 2:
        return Confidence.LOW
    if any(c.temporal_status is not TemporalStatus.IN_FORCE for c in claims):
        return Confidence.MEDIUM if proposed is Confidence.HIGH else proposed
    return proposed


def _deterministic_thesis(query: str, claims: list[EvidenceClaim]) -> InvestmentThesis:
    """Baseline used when no generative model is configured.

    It deliberately makes no causal leap. It reports the regulatory posture the evidence
    establishes and states plainly that the economic inference has not been made -- which is
    the truthful output for a system with no reasoning model attached. Emitting a confident
    thesis here would be inventing the very speculation this architecture exists to contain.
    """
    pending = [c for c in claims if c.temporal_status is TemporalStatus.PENDING_EFFECTIVE]
    citations = sorted({c.citation for c in claims})

    posture = (
        f"The retrieved evidence documents settled regulatory action across "
        f"{len(citations)} source document(s)"
    )
    if pending:
        posture += (
            f", of which {len(pending)} are finalized but not yet in effect "
            f"(earliest effective {min(c.effective_date for c in pending if c.effective_date)})"
        )
    posture += ". No economic inference has been drawn."

    return InvestmentThesis(
        claim=posture,
        reasoning=(
            "No generative reasoning model is configured, so no causal chain from regulatory "
            "change to business economics has been constructed. The evidence below is verified "
            "and citable on its own terms; any investment reading of it remains to be made by "
            "a human analyst. Configure REGINTEL_LLM_PROVIDER=openai for generated analysis."
        ),
        assumptions=[
            "None. No inferential step was taken, so no assumptions were relied upon.",
            *_STANDING_ASSUMPTIONS,
        ],
        disconfirming_evidence=list(_STANDING_DISCONFIRMERS),
        supported_by=claims,
        confidence=Confidence.LOW,
        affected_categories=sorted(_infer_categories(query, claims)),
    )


_CATEGORY_HINTS = {
    "hospice": "hospice providers",
    "hospital": "acute care hospitals",
    "inpatient": "acute care hospitals",
    "outpatient": "hospital outpatient departments",
    "ambulatory": "ambulatory surgery centers",
    "surgical": "ambulatory surgery centers",
    "dialysis": "dialysis providers",
    "renal": "dialysis providers",
    "psychiatric": "inpatient psychiatric facilities",
    "rehabilitation": "inpatient rehabilitation facilities",
    "nursing": "skilled nursing facilities",
    "device": "medical device manufacturers",
    "radiology": "medical device manufacturers",
    "diagnostic": "diagnostics manufacturers",
    "drug": "pharmaceutical manufacturers",
    "additive": "food and ingredient manufacturers",
    "telehealth": "telehealth providers",
    "advantage": "Medicare Advantage plans",
}


def _infer_categories(query: str, claims: list[EvidenceClaim]) -> set[str]:
    """Map surface vocabulary to business categories.

    Categories only -- never issuers. Naming a company would require entity resolution this
    system does not do, and guessing which public issuer sits behind a category is precisely
    the unsupported leap the architecture is designed to prevent.
    """
    corpus = content_terms(query) | {t for c in claims for t in content_terms(c.claim)}
    return {label for hint, label in _CATEGORY_HINTS.items() if hint in corpus}


def generate_thesis(
    query: str,
    verified_claims: list[EvidenceClaim],
    *,
    llm: LLMClient | None = None,
) -> InvestmentThesis | None:
    """Build a thesis from verified evidence, or ``None`` if there is none.

    Raises if handed an unverified claim: that would be a programming error upstream of the
    gate, and it must fail loudly rather than quietly produce a laundered output.
    """
    if not verified_claims:
        return None
    if any(not c.verified for c in verified_claims):
        raise ValueError(
            "generate_thesis received unverified claims; the gate must run first"
        )

    llm = llm or build_llm()
    if not llm.is_generative:
        return _deterministic_thesis(query, verified_claims)

    evidence_block = "\n\n".join(
        f"[{i}] ({c.temporal_label})\n{c.quote}" for i, c in enumerate(verified_claims)
    )
    try:
        result = llm.complete_json(
            system=_THESIS_SYSTEM,
            user=f"QUESTION:\n{query}\n\nVERIFIED EVIDENCE:\n{evidence_block}",
            schema=_THESIS_SCHEMA,
        )
    except Exception:
        logger.exception("thesis generation failed; falling back to non-inferential summary")
        return _deterministic_thesis(query, verified_claims)

    assumptions = [a for a in result.get("assumptions", []) if a.strip()]
    disconfirming = [d for d in result.get("disconfirming_evidence", []) if d.strip()]

    try:
        confidence = Confidence(result.get("confidence", "low"))
    except ValueError:
        confidence = Confidence.LOW

    try:
        return InvestmentThesis(
            claim=result["claim"],
            reasoning=result["reasoning"],
            # Standing items are appended, not substituted: a model that under-reports its
            # own assumptions must not thereby produce a cleaner-looking thesis.
            assumptions=[*assumptions, *_STANDING_ASSUMPTIONS],
            disconfirming_evidence=[*disconfirming, *_STANDING_DISCONFIRMERS],
            supported_by=verified_claims,
            confidence=_cap_confidence(verified_claims, confidence),
            affected_categories=result.get("affected_categories", []),
        )
    except ValueError:
        # Most likely the no-citations-in-prose rule. The model broke the contract, so its
        # output is discarded rather than patched -- silently stripping citations would hide
        # a model that is trying to launder speculation.
        logger.exception("generated thesis violated the schema contract; discarding")
        return _deterministic_thesis(query, verified_claims)
