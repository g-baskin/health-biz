"""End-to-end query orchestration shared by the CLI, the API, and the eval harness.

Keeping this in one place matters: if the CLI and the API each wired retrieve -> extract ->
verify -> reason themselves, they could drift, and the drift would most likely appear in the
gate -- the one component that must behave identically everywhere.
"""

from __future__ import annotations

import logging
from datetime import date

from regintel.extract import extract_claims
from regintel.llm import LLMClient, build_llm
from regintel.models import AnalysisResult
from regintel.reason import generate_thesis
from regintel.retrieval import RetrievedChunk, retrieve
from regintel.verify import GateReport, verify_claims

logger = logging.getLogger(__name__)


def analyze(
    query: str,
    *,
    as_of: date | None = None,
    limit: int = 12,
    historical: bool = False,
    include_proposed: bool = False,
    effective_only: bool = False,
    min_verified: int | None = None,
    with_thesis: bool = True,
    llm: LLMClient | None = None,
) -> tuple[AnalysisResult, GateReport, list[RetrievedChunk]]:
    """Run the full pipeline and return the serving envelope plus diagnostics."""
    as_of = as_of or date.today()
    llm = llm or build_llm()

    hits = retrieve(
        query,
        as_of=as_of,
        limit=limit,
        historical=historical,
        include_proposed=include_proposed,
        effective_only=effective_only,
    )
    candidates = extract_claims(query, hits, as_of=as_of, llm=llm)
    report = verify_claims(query, candidates, as_of=as_of, llm=llm, min_verified=min_verified)

    if report.abstention is not None:
        return (
            AnalysisResult(
                query=query,
                as_of=as_of,
                evidence=report.verified,
                thesis=None,
                abstained=report.abstention,
                rejected_claims=report.rejected,
            ),
            report,
            hits,
        )

    thesis = generate_thesis(query, report.verified, llm=llm) if with_thesis else None
    return (
        AnalysisResult(
            query=query,
            as_of=as_of,
            evidence=report.verified,
            thesis=thesis,
            rejected_claims=report.rejected,
        ),
        report,
        hits,
    )
