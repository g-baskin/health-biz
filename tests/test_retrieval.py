"""Retrieval fusion and temporal-filter tests (no database required)."""

from __future__ import annotations

import pytest

from regintel.retrieval import (
    CITABLE_SQL,
    EFFECTIVE_NOW_SQL,
    RRF_K,
    _build_tsquery,
    _temporal_clause,
    extract_citations,
    reciprocal_rank_fusion,
)


def _arm(*ids: str) -> list[dict[str, str]]:
    return [{"id": i} for i in ids]


def test_rrf_rewards_agreement_across_arms() -> None:
    """A document both arms rank highly must beat one only a single arm likes."""
    fused = reciprocal_rank_fusion(
        {"lexical": _arm("a", "b", "c"), "dense": _arm("c", "a", "d")}
    )
    ranking = sorted(fused.items(), key=lambda kv: kv[1][0], reverse=True)
    assert ranking[0][0] == "a"
    assert {"a", "c"} == {ranking[0][0], ranking[1][0]}


def test_rrf_score_matches_formula() -> None:
    fused = reciprocal_rank_fusion({"lexical": _arm("x", "y"), "dense": _arm("y")})
    assert fused["x"][0] == pytest.approx(1 / (RRF_K + 1))
    assert fused["y"][0] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))


def test_rrf_records_per_arm_ranks() -> None:
    fused = reciprocal_rank_fusion({"lexical": _arm("a", "b"), "dense": _arm("b")})
    assert fused["a"][1] == {"lexical": 1}
    assert fused["b"][1] == {"lexical": 2, "dense": 1}


def test_rrf_handles_empty_arm() -> None:
    fused = reciprocal_rank_fusion({"lexical": [], "dense": _arm("a")})
    assert set(fused) == {"a"}


def test_rrf_is_rank_based_not_score_based() -> None:
    """Fusion must ignore the arms' incommensurable raw scores."""
    with_scores = reciprocal_rank_fusion(
        {"lexical": [{"id": "a", "rank": 999.0}], "dense": [{"id": "b", "rank": 0.0001}]}
    )
    assert with_scores["a"][0] == with_scores["b"][0]


def test_single_arm_dominance_is_damped() -> None:
    """One arm's top hit must not automatically outrank a doc both arms endorse."""
    fused = reciprocal_rank_fusion(
        {"lexical": _arm("solo"), "dense": _arm("x", "y", "both")}
        | {"lexical2": _arm("both")}
    )
    assert fused["both"][0] > fused["solo"][0]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("what does 42 CFR 422.119 require", ["42 CFR 422.119"]),
        ("see 89 FR 8758 and 91 FR 49118", ["89 FR 8758", "91 FR 49118"]),
        ("docket CMS-1785-F", ["CMS-1785-F"]),
        ("FDA-2026-N-7954 classification", ["FDA-2026-N-7954"]),
        ("no citations here", []),
    ],
)
def test_citation_extraction(query: str, expected: list[str]) -> None:
    assert extract_citations(query) == expected


def test_tsquery_is_or_joined_for_recall() -> None:
    """AND-joining a long question reliably matches nothing on this corpus."""
    tsquery = _build_tsquery("What did CMS finalize for hospice payment rates?")
    assert "&" not in tsquery
    assert "|" in tsquery
    assert "hospice" in tsquery


def test_tsquery_deduplicates_and_drops_short_tokens() -> None:
    tsquery = _build_tsquery("rate rate rate of a b")
    assert tsquery.count("rate") == 1
    assert " a " not in f" {tsquery} "


def test_tsquery_empty_for_symbol_only_query() -> None:
    assert _build_tsquery("!!! ??") == ""


def test_default_filter_excludes_superseded_but_allows_pending() -> None:
    clause = _temporal_clause(historical=False, include_proposed=False, effective_only=False)
    assert "superseded_by" in clause
    assert "'final', 'effective', 'amended'" in clause
    # A finalized-but-future rule is the highest-signal document here; it must not be
    # filtered out by the default path.
    assert "effective_date" not in clause


def test_effective_only_adds_the_date_predicate() -> None:
    clause = _temporal_clause(historical=False, include_proposed=False, effective_only=True)
    assert "effective_date" in clause and "as_of" in clause


def test_historical_lifts_all_filters() -> None:
    assert _temporal_clause(historical=True, include_proposed=False, effective_only=False) == "TRUE"


def test_include_proposed_widens_rather_than_replaces() -> None:
    clause = _temporal_clause(historical=False, include_proposed=True, effective_only=False)
    assert "proposed" in clause
    assert "superseded_by" in clause, "widening must not drop the supersession guard"


def test_sql_predicates_never_admit_superseded_documents() -> None:
    for sql in (CITABLE_SQL, EFFECTIVE_NOW_SQL):
        assert "cardinality(d.superseded_by) = 0" in sql
        assert "'superseded'" not in sql
