"""Postgres access: pooling, migrations, and document/chunk persistence."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from regintel.config import get_settings
from regintel.models import Chunk, DocType, Document, DocumentStatus, EvidenceClaim, Source

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"

_pool: ConnectionPool | None = None


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            settings.database_url,
            min_size=1,
            max_size=8,
            open=True,
            configure=_configure,
            kwargs={"row_factory": dict_row},
        )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with get_pool().connection() as conn:
        yield conn


def apply_migrations() -> list[str]:
    """Apply every ``migrations/*.sql`` in filename order.

    Migrations are written idempotently (``IF NOT EXISTS``) rather than tracked in a
    versions table -- appropriate while the schema is additive and pre-production, and it
    keeps ``init-db`` safe to re-run.
    """
    applied: list[str] = []
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"no migrations found in {MIGRATIONS_DIR}")

    # pgvector's type must be registered *after* CREATE EXTENSION, so the migration runs on
    # a plain connection and the pool (which registers the type) is opened afterwards.
    settings = get_settings()
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        for path in files:
            conn.execute(path.read_text(encoding="utf-8"))  # type: ignore[arg-type]
            applied.append(path.name)
            logger.info("applied migration %s", path.name)
    return applied


# --- documents --------------------------------------------------------------------------


def upsert_document(doc: Document) -> bool:
    """Insert or update a document. Returns True when the stored content actually changed.

    Content-hash comparison is what makes re-ingestion cheap: an unchanged document short
    circuits before any re-chunking or re-embedding happens.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT content_hash FROM documents WHERE source = %s AND source_id = %s",
            (doc.source.value, doc.source_id),
        )
        existing = cur.fetchone()
        if existing is not None and existing["content_hash"] == doc.content_hash:
            return False

        # Content changed: delete stale chunks BEFORE the upsert. ON CONFLICT
        # DO UPDATE does not fire ON DELETE CASCADE, so without this explicit
        # delete the old chunks survive and documents_needing_index() would
        # never see this document as needing re-indexing.
        if existing is not None:
            cur.execute(
                "DELETE FROM chunks WHERE document_id = "
                "(SELECT id FROM documents WHERE source = %s AND source_id = %s)",
                (doc.source.value, doc.source_id),
            )

        cur.execute(
            """
            INSERT INTO documents (
                id, source, source_id, citation, title, agencies, doc_type, status,
                published_at, effective_date, comment_close, supersedes, superseded_by,
                content_hash, source_url, raw_path, retrieved_at, text
            ) VALUES (
                %(id)s, %(source)s, %(source_id)s, %(citation)s, %(title)s, %(agencies)s,
                %(doc_type)s, %(status)s, %(published_at)s, %(effective_date)s,
                %(comment_close)s, %(supersedes)s, %(superseded_by)s, %(content_hash)s,
                %(source_url)s, %(raw_path)s, %(retrieved_at)s, %(text)s
            )
            ON CONFLICT (source, source_id) DO UPDATE SET
                citation = EXCLUDED.citation,
                title = EXCLUDED.title,
                agencies = EXCLUDED.agencies,
                doc_type = EXCLUDED.doc_type,
                status = EXCLUDED.status,
                published_at = EXCLUDED.published_at,
                effective_date = EXCLUDED.effective_date,
                comment_close = EXCLUDED.comment_close,
                supersedes = EXCLUDED.supersedes,
                superseded_by = EXCLUDED.superseded_by,
                content_hash = EXCLUDED.content_hash,
                source_url = EXCLUDED.source_url,
                raw_path = EXCLUDED.raw_path,
                retrieved_at = EXCLUDED.retrieved_at,
                text = EXCLUDED.text
            """,
            {
                "id": doc.id,
                "source": doc.source.value,
                "source_id": doc.source_id,
                "citation": doc.citation,
                "title": doc.title,
                "agencies": doc.agencies,
                "doc_type": doc.doc_type.value,
                "status": doc.status.value,
                "published_at": doc.published_at,
                "effective_date": doc.effective_date,
                "comment_close": doc.comment_close,
                "supersedes": doc.supersedes,
                "superseded_by": doc.superseded_by,
                "content_hash": doc.content_hash,
                "source_url": doc.source_url,
                "raw_path": doc.raw_path,
                "retrieved_at": doc.retrieved_at,
                "text": doc.text,
            },
        )
        conn.commit()
        return True


def _row_to_document(row: dict[str, Any]) -> Document:
    return Document(
        id=row["id"],
        source=Source(row["source"]),
        source_id=row["source_id"],
        citation=row["citation"],
        title=row["title"],
        agencies=list(row["agencies"]),
        doc_type=DocType(row["doc_type"]),
        status=DocumentStatus(row["status"]),
        published_at=row["published_at"],
        effective_date=row["effective_date"],
        comment_close=row["comment_close"],
        supersedes=list(row["supersedes"]),
        superseded_by=list(row["superseded_by"]),
        content_hash=row["content_hash"],
        source_url=row["source_url"],
        raw_path=row["raw_path"],
        retrieved_at=row["retrieved_at"],
        text=row["text"],
    )


def get_document(document_id: UUID) -> Document | None:
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE id = %s", (document_id,))
        row = cur.fetchone()
    return _row_to_document(row) if row else None


def get_document_by_source_id(source: Source, source_id: str) -> Document | None:
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM documents WHERE source = %s AND source_id = %s",
            (source.value, source_id),
        )
        row = cur.fetchone()
    return _row_to_document(row) if row else None


def find_successors(source_id: str) -> list[Document]:
    """Documents that declare they supersede ``source_id``.

    Used by the gate: when a cited rule is stale, the analyst is shown what replaced it
    rather than having the claim silently disappear.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE %s = ANY(supersedes)", (source_id,))
        rows = cur.fetchall()
    return [_row_to_document(r) for r in rows]


def documents_needing_index() -> list[Document]:
    """Documents with no chunks -- meaning they were just ingested or their content changed.

    Chunks are deleted explicitly in upsert_document when content changes, because
    ON CONFLICT DO UPDATE does not fire ON DELETE CASCADE. "has no chunks" is a
    sufficient and cheap signal.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.* FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            WHERE c.id IS NULL AND length(d.text) > 0
            """
        )
        rows = cur.fetchall()
    return [_row_to_document(r) for r in rows]


def count_documents() -> int:
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM documents")
        row = cur.fetchone()
    return int(row["n"]) if row else 0


def count_chunks() -> int:
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM chunks")
        row = cur.fetchone()
    return int(row["n"]) if row else 0


# --- chunks -----------------------------------------------------------------------------


def replace_chunks(document_id: UUID, chunks: Sequence[Chunk], embeddings: Sequence[Any]) -> int:
    """Atomically swap a document's chunks. Re-indexing is therefore idempotent."""
    if len(chunks) != len(embeddings):
        raise ValueError(f"chunk/embedding length mismatch: {len(chunks)} vs {len(embeddings)}")

    with connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
        cur.executemany(
            """
            INSERT INTO chunks (
                id, document_id, ordinal, section_path, char_start, char_end, text, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    c.id,
                    c.document_id,
                    c.ordinal,
                    c.section_path,
                    c.char_start,
                    c.char_end,
                    c.text,
                    e,
                )
                for c, e in zip(chunks, embeddings, strict=True)
            ],
        )
        conn.commit()
    return len(chunks)


def get_chunk(chunk_id: UUID) -> Chunk | None:
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, document_id, ordinal, section_path, char_start, char_end, text "
            "FROM chunks WHERE id = %s",
            (chunk_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return Chunk(**row)


# --- verification log -------------------------------------------------------------------


def log_verification(query: str, as_of: date, claims: Sequence[EvidenceClaim]) -> None:
    """Persist every gate outcome, pass and fail alike."""
    if not claims:
        return
    with connection() as conn, conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO verification_log (
                id, query, as_of, claim, quote, document_id, chunk_id, citation,
                verified, failure, failure_detail
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    c.id,
                    query,
                    as_of,
                    c.claim,
                    c.quote,
                    c.document_id,
                    c.chunk_id,
                    c.citation,
                    c.verified,
                    c.failure.value if c.failure else None,
                    c.failure_detail,
                )
                for c in claims
            ],
        )
        conn.commit()


def verification_stats() -> dict[str, Any]:
    """Aggregate gate outcomes -- the fabrication-rate measurement."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                count(*) AS total,
                count(*) FILTER (WHERE verified) AS verified,
                failure,
                count(*) AS n
            FROM verification_log
            GROUP BY GROUPING SETS ((), (failure))
            """
        )
        rows = cur.fetchall()

    totals = next((r for r in rows if r["failure"] is None and r["total"] == r["n"]), None)
    by_failure = {r["failure"]: int(r["n"]) for r in rows if r["failure"] is not None}
    total = int(totals["total"]) if totals else 0
    verified = int(totals["verified"]) if totals else 0
    return {
        "total_claims": total,
        "verified_claims": verified,
        "verification_rate": (verified / total) if total else 0.0,
        "failures_by_reason": by_failure,
    }
