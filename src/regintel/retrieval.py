"""Hybrid retrieval: Postgres full-text + dense vectors, fused with Reciprocal Rank Fusion.

Why both arms are mandatory on this corpus: regulatory text is saturated with exact
identifiers -- ``CMS-1785-F``, ``42 CFR 422.119``, ``89 FR 8758`` -- and embeddings are
notoriously poor at them, mapping visually similar identifiers to near-identical vectors.
Lexical search nails them. Conversely, lexical search misses paraphrase. Neither arm is
sufficient; RRF combines their rankings without needing their scores to be commensurable.

Why the temporal predicate is applied *inside* each arm rather than to the fused result:
post-filtering takes top-k first and then discards the stale ones, so a query whose correct
answer is a single in-force rule surrounded by fifty superseded near-duplicates returns
almost nothing. Pre-filtering asks each arm for its best *eligible* results. This is the
concrete reason the vectors live in the same store as the status columns.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from typing import Any
from uuid import UUID

from regintel.db import connection
from regintel.embeddings import build_embedder, tokenize
from regintel.models import Chunk, DocumentStatus

logger = logging.getLogger(__name__)

RRF_K = 60
"""Rank-offset constant from the original RRF paper. Damps the influence of top ranks just
enough that one arm's confident-but-wrong first hit cannot dominate the fusion."""

ARM_LIMIT = 60
"""Depth requested from each arm before fusion."""

_CITATION_TOKEN = re.compile(
    r"\b(?:\d+\s+(?:FR|CFR)\s+[\d.]+|CMS-\d+-[A-Z]+|FDA-\d{4}-[A-Z]-\d+|\d{4}-\d{4,6})\b",
    re.IGNORECASE,
)

CITABLE_SQL = """
    d.status IN ('final', 'effective', 'amended')
    AND cardinality(d.superseded_by) = 0
"""
"""The default eligibility predicate: settled law, not replaced.

Deliberately does *not* require ``effective_date <= as_of``. A rule finalized today and
effective in October is settled law with a known start date, and it is the most
investment-relevant document this corpus contains -- excluding it would hide exactly what
the system exists to surface. It is retrieved, then annotated ``PENDING_EFFECTIVE`` so it can
never be read as present-tense law. Use ``effective_only=True`` for strict "what is the rule
today" questions.
"""

EFFECTIVE_NOW_SQL = f"""
    {CITABLE_SQL}
    AND (d.effective_date IS NULL OR d.effective_date <= %(as_of)s)
"""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    document_id: UUID
    source_id: str
    citation: str
    title: str
    status: DocumentStatus
    effective_date: date | None
    source_url: str
    score: float
    lexical_rank: int | None
    dense_rank: int | None

    @property
    def arms(self) -> str:
        """Which retrieval arms found this chunk -- useful when diagnosing recall gaps."""
        found = []
        if self.lexical_rank is not None:
            found.append("lexical")
        if self.dense_rank is not None:
            found.append("dense")
        return "+".join(found)


def extract_citations(query: str) -> list[str]:
    """Pull citation-shaped tokens out of a query.

    These get an explicit lexical boost because they are the highest-precision signal
    available: if a user names ``42 CFR 422.119``, a chunk containing that exact string is
    almost certainly the right chunk, and no semantic similarity score should outrank it.
    """
    return [m.group(0) for m in _CITATION_TOKEN.finditer(query)]


def _build_tsquery(query: str) -> str:
    """Build an OR-joined tsquery.

    ``websearch_to_tsquery`` ANDs terms by default, which on long natural-language questions
    ("What did CMS finalize for ambulatory surgical center payment rates?") reliably matches
    nothing. OR-joining trades precision for recall, which is the right trade when a
    downstream fusion step and a verification gate both stand between retrieval and output.
    """
    tokens = [t for t in tokenize(query) if len(t) > 2]
    if not tokens:
        return ""
    return " | ".join(dict.fromkeys(tokens))


def _temporal_clause(historical: bool, include_proposed: bool, effective_only: bool) -> str:
    if historical:
        return "TRUE"
    base = EFFECTIVE_NOW_SQL if effective_only else CITABLE_SQL
    if include_proposed:
        return f"(({base}) OR d.status = 'proposed')"
    return f"({base})"


def _lexical_search(
    query: str,
    as_of: date,
    limit: int,
    historical: bool,
    include_proposed: bool,
    effective_only: bool,
) -> list[dict[str, Any]]:
    tsquery = _build_tsquery(query)
    if not tsquery:
        return []

    citations = extract_citations(query)
    # ILIKE on the exact citation string is the precision backstop for the recall-oriented
    # OR-query above.
    citation_boost = "OR " + " OR ".join(["c.text ILIKE %(cite_" + str(i) + ")s" for i in
                                          range(len(citations))]) if citations else ""
    params: dict[str, Any] = {"tsquery": tsquery, "as_of": as_of, "limit": limit}
    for i, cite in enumerate(citations):
        params[f"cite_{i}"] = f"%{cite}%"

    sql = f"""
        SELECT c.id, c.document_id, c.ordinal, c.section_path, c.char_start, c.char_end,
               c.text, d.source_id, d.citation, d.title, d.status, d.effective_date,
               d.source_url,
               ts_rank_cd(c.tsv, to_tsquery('english', %(tsquery)s)) AS rank
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE {_temporal_clause(historical, include_proposed, effective_only)}
          AND (c.tsv @@ to_tsquery('english', %(tsquery)s) {citation_boost})  -- noqa
        ORDER BY rank DESC, c.ordinal ASC
        LIMIT %(limit)s
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def _dense_search(
    query: str,
    as_of: date,
    limit: int,
    historical: bool,
    include_proposed: bool,
    effective_only: bool,
) -> list[dict[str, Any]]:
    embedder = build_embedder()
    vector = embedder.embed([query])[0]

    sql = f"""
        SELECT c.id, c.document_id, c.ordinal, c.section_path, c.char_start, c.char_end,
               c.text, d.source_id, d.citation, d.title, d.status, d.effective_date,
               d.source_url,
               1 - (c.embedding <=> %(vector)s::vector) AS rank
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE {_temporal_clause(historical, include_proposed, effective_only)}
          AND c.embedding IS NOT NULL
        ORDER BY c.embedding <=> %(vector)s::vector
        LIMIT %(limit)s
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(sql, {"vector": str(vector), "as_of": as_of, "limit": limit})
        return cur.fetchall()


def reciprocal_rank_fusion(
    arms: dict[str, list[dict[str, Any]]], k: int = RRF_K
) -> dict[Any, tuple[float, dict[str, int]]]:
    """Fuse ranked lists: ``score(d) = sum over arms of 1 / (k + rank_in_arm(d))``.

    Rank-based rather than score-based on purpose -- a cosine similarity and a ``ts_rank_cd``
    value have no shared scale, and normalizing them against each other would invent a
    calibration that does not exist.
    """
    scores: dict[Any, float] = {}
    ranks: dict[Any, dict[str, int]] = {}

    for arm_name, results in arms.items():
        for position, row in enumerate(results, start=1):
            key = row["id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position)
            ranks.setdefault(key, {})[arm_name] = position

    return {key: (score, ranks[key]) for key, score in scores.items()}


def retrieve(
    query: str,
    *,
    as_of: date | None = None,
    limit: int = 12,
    historical: bool = False,
    include_proposed: bool = False,
    effective_only: bool = False,
) -> list[RetrievedChunk]:
    """Retrieve chunks for ``query``.

    Defaults to settled, non-superseded law -- including rules finalized but not yet in
    effect, which are annotated downstream rather than hidden. ``effective_only`` narrows to
    what is operative today; ``historical`` lifts the filter entirely.
    """
    as_of = as_of or date.today()

    lexical = _lexical_search(
        query, as_of, ARM_LIMIT, historical, include_proposed, effective_only
    )
    dense = _dense_search(query, as_of, ARM_LIMIT, historical, include_proposed, effective_only)

    fused = reciprocal_rank_fusion({"lexical": lexical, "dense": dense})
    by_id = {row["id"]: row for row in [*dense, *lexical]}

    ordered = sorted(fused.items(), key=lambda item: item[1][0], reverse=True)[:limit]

    results: list[RetrievedChunk] = []
    for chunk_id, (score, ranks) in ordered:
        row = by_id[chunk_id]
        results.append(
            RetrievedChunk(
                chunk=Chunk(
                    id=row["id"],
                    document_id=row["document_id"],
                    ordinal=row["ordinal"],
                    section_path=row["section_path"],
                    char_start=row["char_start"],
                    char_end=row["char_end"],
                    text=row["text"],
                ),
                document_id=row["document_id"],
                source_id=row["source_id"],
                citation=row["citation"],
                title=row["title"],
                status=DocumentStatus(row["status"]),
                effective_date=row["effective_date"],
                source_url=row["source_url"],
                score=score,
                lexical_rank=ranks.get("lexical"),
                dense_rank=ranks.get("dense"),
            )
        )
    return results
