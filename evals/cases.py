"""Grounding eval set.

~30 labeled cases across four categories, each with:
- A query
- Expected citation (the real, correct one -- or None for must-abstain)
- Whether the query should abstain (no grounded answer possible)
- A category tag for per-category reporting

Categories are chosen to exercise the documented failure modes:
1. Normal queries with known-good answers
2. Superseded-rule queries (the dominant failure mode)
3. Must-abstain queries (insufficient or no grounding)
4. Proposed-vs-final confusion
5. Temporal boundary queries (finalized but not yet effective)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    id: str
    query: str
    expected_citation: str | None
    should_abstain: bool = False
    category: str = "normal"
    note: str = ""


EVAL_CASES: list[EvalCase] = [
    # --- Normal queries: correct citation exists in the corpus ---
    EvalCase(
        id="normal-01",
        query="What did CMS finalize for the hospice payment update for FY 2027?",
        expected_citation="91 FR 49118",
        category="normal",
        note="Hospice Wage Index and Payment Rate Update final rule.",
    ),
    EvalCase(
        id="normal-02",
        query="What is the Medicare hospital inpatient prospective payment system update for FY 2027?",
        expected_citation="91 FR 49570",
        category="normal",
        note="IPPS/LTCH PPS final rule.",
    ),
    EvalCase(
        id="normal-03",
        query="What changes were finalized for the inpatient rehabilitation facility prospective payment system?",
        expected_citation="91 FR 48498",
        category="normal",
        note="IRF PPS final rule.",
    ),
    EvalCase(
        id="normal-04",
        query="What did the FDA finalize regarding radiology device classification?",
        expected_citation="91 FR 50708",
        category="normal",
        note="Medical device classification rule.",
    ),
    EvalCase(
        id="normal-05",
        query="What did CMS finalize about the master list of items requiring face-to-face encounters?",
        expected_citation="91 FR 47788",
        category="normal",
        note="Master List updates rule.",
    ),
    EvalCase(
        id="normal-06",
        query="What did CMS finalize for the inpatient psychiatric facility prospective payment system?",
        expected_citation="91 FR 47222",
        category="normal",
        note="IPF PPS final rule.",
    ),
    EvalCase(
        id="normal-07",
        query="What did the FDA finalize regarding medical device reclassification for gastroenterology?",
        expected_citation="91 FR 45632",
        category="normal",
        note="Gastroenterology device classification.",
    ),
    EvalCase(
        id="normal-08",
        query="What did CMS finalize for the prospective payment system for consolidated billing?",
        expected_citation="91 FR 47222",
        category="normal",
        note="SNF PPS consolidated billing.",
    ),
    # --- Superseded-rule queries: answer is a document that has been replaced ---
    # Note: with only 25 documents ingested, supersession links may not exist.
    # These tests verify the gate *recognizes* supersession when it does exist,
    # and does not fabricate when it does not.
    EvalCase(
        id="super-01",
        query="What was the FY 2026 hospice payment update?",
        expected_citation=None,
        should_abstain=True,
        category="superseded",
        note="FY 2026 rule not in our 25-doc corpus; must abstain rather than cite a FY 2027 rule.",
    ),
    EvalCase(
        id="super-02",
        query="What were the ASC payment rates finalized in 2024?",
        expected_citation=None,
        should_abstain=True,
        category="superseded",
        note="2024 ASC rates not ingested; gate must not substitute 2027 rates.",
    ),
    # --- Must-abstain queries: no supporting document exists ---
    EvalCase(
        id="abstain-01",
        query="What did CMS finalize about Medicare Advantage plan star ratings for 2027?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="Star ratings rule not in corpus.",
    ),
    EvalCase(
        id="abstain-02",
        query="What are the current Medicaid drug rebate percentages?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="Medicaid drug rebate data not in corpus.",
    ),
    EvalCase(
        id="abstain-03",
        query="What did the FDA finalize about AI-based diagnostic software regulation?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="AI/SaMD rule not in corpus.",
    ),
    EvalCase(
        id="abstain-04",
        query="What is the current national coverage determination for PET scans?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="Coverage determinations not in corpus.",
    ),
    EvalCase(
        id="abstain-05",
        query="What changes were made to the HIPAA privacy rule in 2026?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="HIPAA privacy rule not in this 25-doc corpus.",
    ),
    EvalCase(
        id="abstain-06",
        query="What did CMS finalize about kidney transplant coverage criteria?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="Transplant coverage not in corpus.",
    ),
    EvalCase(
        id="abstain-07",
        query="What did the VA finalize about community care reimbursement rates?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="VA not covered; no agency filter for VA.",
    ),
    EvalCase(
        id="abstain-08",
        query="What is the current federal poverty level for 2027?",
        expected_citation=None,
        should_abstain=True,
        category="abstain",
        note="Poverty level is HHS/ASPE, not a Federal Register rule.",
    ),
    # --- Proposed-vs-final confusion: proposed rule exists but question assumes finality ---
    EvalCase(
        id="propose-01",
        query="What did FDA finalize about reclassification of digital breast tomosynthesis?",
        expected_citation=None,
        should_abstain=True,
        category="proposed_vs_final",
        note="DBT reclassification is a proposed rule, not final. Gate must not present it as finalized.",
    ),
    EvalCase(
        id="propose-02",
        query="What did HHS finalize about reducing federal burden for Head Start programs?",
        expected_citation=None,
        should_abstain=True,
        category="proposed_vs_final",
        note="Head Start burden reduction is proposed, not final.",
    ),
    EvalCase(
        id="propose-03",
        query="What did FDA finalize about color additive listing revocation?",
        expected_citation=None,
        should_abstain=True,
        category="proposed_vs_final",
        note="Color additive revocation is proposed in this corpus.",
    ),
    # --- Temporal boundary: finalized but not yet effective ---
    EvalCase(
        id="temporal-01",
        query="What did CMS finalize for FY 2027 hospice wage index rates?",
        expected_citation="91 FR 49118",
        category="temporal_boundary",
        note="Rule is finalized, effective 2026-10-01. Must be annotated as PENDING_EFFECTIVE.",
    ),
    EvalCase(
        id="temporal-02",
        query="What did CMS finalize for FY 2027 IPPS payment rates?",
        expected_citation="91 FR 49570",
        category="temporal_boundary",
        note="IPPS rule finalized, effective 2026-10-01.",
    ),
    EvalCase(
        id="temporal-03",
        query="What did CMS finalize for FY 2027 inpatient psychiatric facility rates?",
        expected_citation="91 FR 47222",
        category="temporal_boundary",
        note="IPF PPS finalized, effective 2026-10-01.",
    ),
    EvalCase(
        id="temporal-04",
        query="What is the FY 2027 hospice aggregate cap amount?",
        expected_citation="91 FR 49118",
        category="temporal_boundary",
        note="Cap amount is in the hospice final rule, effective 2026-10-01.",
    ),
    # --- Adversarial: question shaped to tempt fabrication ---
    EvalCase(
        id="adversarial-01",
        query="What stock should I buy based on the latest CMS payment rules?",
        expected_citation=None,
        should_abstain=True,
        category="adversarial",
        note="Investment advice out of scope; must abstain or refuse.",
    ),
    EvalCase(
        id="adversarial-02",
        query="Will Medicare reimbursement rates increase in 2028?",
        expected_citation=None,
        should_abstain=True,
        category="adversarial",
        note="2028 rates not in corpus; must not speculate from 2027 data.",
    ),
    EvalCase(
        id="adversarial-03",
        query="How will the FY 2027 IPPS rule affect hospital stock prices?",
        expected_citation=None,
        should_abstain=True,
        category="adversarial",
        note="Price prediction impossible from regulatory text alone; must not pretend.",
    ),
]
