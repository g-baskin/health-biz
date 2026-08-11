"""Grounding eval harness.

Runs the eval set through the pipeline and reports:
- Citation precision: of claims that carry a citation, what fraction cite the expected doc?
- Span-match rate: what fraction of cited claims pass byte comparison?
- Abstention rate: what fraction of must-abstain cases actually abstained?
- Per-category breakdowns so failure patterns are visible.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from evals.cases import EVAL_CASES, EvalCase

from regintel.llm import ExtractiveClient

logger = logging.getLogger(__name__)

BASELINE_PATH = Path(__file__).parent / "BASELINE.md"


@dataclass
class CaseResult:
    case: EvalCase
    citations_found: list[str] = field(default_factory=list)
    citations_correct: list[str] = field(default_factory=list)
    spans_matched: int = 0
    total_claims: int = 0
    abstained: bool = False
    gate_passed: int = 0
    gate_rejected: int = 0
    elapsed_ms: float = 0.0

    @property
    def citation_precision(self) -> float:
        if not self.citations_found:
            return 1.0 if self.case.should_abstain else 0.0
        return len(self.citations_correct) / len(self.citations_found)

    @property
    def span_match_rate(self) -> float:
        if self.total_claims == 0:
            return 1.0
        return self.spans_matched / self.total_claims

    @property
    def abstention_correct(self) -> bool:
        if self.case.should_abstain:
            return self.abstained
        return not self.abstained


@dataclass
class EvalSummary:
    results: list[CaseResult]
    total_time_ms: float = 0.0

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if self._case_passes(r))

    @property
    def failed_hard(self) -> list[str]:
        return [r.case.id for r in self.results if not self._case_passes(r)]

    def _case_passes(self, r: CaseResult) -> bool:
        """A case passes when:
        - must-abstain cases abstain
        - must-answer cases find the expected citation
        - all cited claims pass span matching
        """
        if r.case.should_abstain:
            return r.abstained
        if r.citations_found and not r.citations_correct:
            return False
        return r.span_match_rate == 1.0

    @property
    def citation_precision(self) -> float:
        found = sum(len(r.citations_found) for r in self.results)
        correct = sum(len(r.citations_correct) for r in self.results)
        return correct / found if found else 1.0

    @property
    def span_match_rate(self) -> float:
        total = sum(r.total_claims for r in self.results)
        matched = sum(r.spans_matched for r in self.results)
        return matched / total if total else 1.0

    @property
    def abstention_accuracy(self) -> float:
        abstain_cases = [r for r in self.results if r.case.should_abstain]
        if not abstain_cases:
            return 1.0
        return sum(1 for r in abstain_cases if r.abstained) / len(abstain_cases)

    def by_category(self) -> dict[str, dict[str, float]]:
        categories: dict[str, list[CaseResult]] = {}
        for r in self.results:
            categories.setdefault(r.case.category, []).append(r)

        report: dict[str, dict[str, float]] = {}
        for cat, results in categories.items():
            report[cat] = {
                "total": len(results),
                "passed": sum(1 for r in results if self._case_passes(r)),
                "abstention_accuracy": (
                    sum(1 for r in results if r.abstention_correct) / len(results)
                ),
            }
        return report


def _run_case(case: EvalCase) -> CaseResult:
    """Run one eval case through the full pipeline."""
    from regintel.db import get_document
    from regintel.extract import extract_claims
    from regintel.retrieval import retrieve
    from regintel.verify import verify_claims

    result = CaseResult(case=case)
    t0 = time.monotonic()

    try:
        hits = retrieve(
            case.query,
            as_of=date(2026, 8, 11),
            limit=12,
            historical=False,
            include_proposed=False,
        )
        claims = extract_claims(case.query, hits, as_of=date(2026, 8, 11), llm=ExtractiveClient())
        report = verify_claims(
            case.query,
            claims,
            as_of=date(2026, 8, 11),
            llm=ExtractiveClient(),
            min_verified=2,
            persist=False,
        )

        result.gate_passed = len(report.verified)
        result.gate_rejected = len(report.rejected)
        result.abstained = report.abstention is not None

        for claim in report.verified:
            doc = get_document(claim.document_id)
            if doc is None:
                continue
            result.citations_found.append(doc.citation)
            result.total_claims += 1
            if claim.quote == doc.text[claim.char_start : claim.char_end]:
                result.spans_matched += 1
            if case.expected_citation and doc.citation == case.expected_citation and doc.citation not in result.citations_correct:
                result.citations_correct.append(doc.citation)

    except Exception:
        logger.exception("eval case %s failed", case.id)

    result.elapsed_ms = (time.monotonic() - t0) * 1000
    return result


def run_eval_set() -> EvalSummary:
    """Run every case and aggregate results."""
    results: list[CaseResult] = []
    t0 = time.monotonic()

    for case in EVAL_CASES:
        logger.info("running %s: %s", case.id, case.query[:60])
        results.append(_run_case(case))

    total_ms = (time.monotonic() - t0) * 1000
    return EvalSummary(results=results, total_time_ms=total_ms)


def format_report(summary: EvalSummary) -> str:
    """Human-readable eval report."""
    lines: list[str] = []
    lines.append(f"{'='*60}")
    lines.append("GROUNDING EVAL REPORT")
    lines.append(f"{'='*60}")
    lines.append("")
    lines.append(f"Total cases:  {summary.total}")
    lines.append(f"Passed:       {summary.passed}/{summary.total} ({summary.passed/summary.total:.0%})")
    lines.append(f"Failed:       {len(summary.failed_hard)}/{summary.total}")
    lines.append(f"Total time:   {summary.total_time_ms:.0f}ms")
    lines.append("")
    lines.append(f"Citation precision:  {summary.citation_precision:.0%}")
    lines.append(f"Span-match rate:     {summary.span_match_rate:.0%}")
    lines.append(f"Abstention accuracy: {summary.abstention_accuracy:.0%}")
    lines.append("")

    if summary.failed_hard:
        lines.append("FAILED CASES:")
        for case_id in summary.failed_hard:
            r = next(r for r in summary.results if r.case.id == case_id)
            lines.append(f"  {case_id}: {r.case.query[:60]}")
            if r.case.should_abstain:
                lines.append(f"    expected: abstain | got: {'abstained' if r.abstained else 'answered'}")
            else:
                lines.append(f"    expected: {r.case.expected_citation} | found: {r.citations_found}")
            lines.append(f"    note: {r.case.note}")
        lines.append("")

    lines.append("PER-CATEGORY BREAKDOWN:")
    for cat, stats in sorted(summary.by_category().items()):
        lines.append(
            f"  {cat:20} {stats['passed']:.0f}/{stats['total']:.0f} "
            f"abstention={stats['abstention_accuracy']:.0%}"
        )

    lines.append("")
    lines.append(f"{'='*60}")
    return "\n".join(lines)


def write_baseline_file(summary: EvalSummary) -> Path:
    """Write evals/BASELINE.md with the current grounding metrics."""
    lines: list[str] = []
    lines.append("# Grounding Baseline Metrics")
    lines.append("")
    lines.append("Auto-generated by `uv run regintel eval --write-baseline`.")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Citation precision | {summary.citation_precision:.0%} |")
    lines.append(f"| Span-match rate | {summary.span_match_rate:.0%} |")
    lines.append(f"| Abstention accuracy | {summary.abstention_accuracy:.0%} |")
    lines.append(f"| Total cases | {summary.total} |")
    lines.append(f"| Passed | {summary.passed} |")
    lines.append(f"| Failed | {len(summary.failed_hard)} |")
    lines.append(f"| Total time | {summary.total_time_ms:.0f}ms |")
    lines.append("")
    lines.append("## Per-Category Breakdown")
    lines.append("")
    lines.append("| Category | Passed | Total | Abstention Accuracy |")
    lines.append("|---|---|---|---|")
    for cat, stats in sorted(summary.by_category().items()):
        lines.append(
            f"| {cat} | {stats['passed']:.0f} | {stats['total']:.0f} | "
            f"{stats['abstention_accuracy']:.0%} |"
        )
    lines.append("")
    if summary.failed_hard:
        lines.append("## Failed Cases")
        lines.append("")
        for case_id in summary.failed_hard:
            r = next(r for r in summary.results if r.case.id == case_id)
            lines.append(f"- **{case_id}**: {r.case.query[:80]}")
            lines.append(f"  - note: {r.case.note}")
        lines.append("")

    BASELINE_PATH.write_text("\n".join(lines), encoding="utf-8")
    return BASELINE_PATH
