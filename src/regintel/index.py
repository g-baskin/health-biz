"""Chunking + embedding + upsert.

Idempotent by construction: a document is re-indexed only when its content hash changed
(which cascades its chunks away) or when it has no chunks at all. Re-running ``index`` over
an unchanged corpus is a no-op, so it is safe to wire into a scheduler later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from regintel.chunking import chunk_document, verify_chunks
from regintel.db import documents_needing_index, replace_chunks
from regintel.embeddings import Embedder, build_embedder
from regintel.models import Document

logger = logging.getLogger(__name__)

EMBED_BATCH = 128


@dataclass(frozen=True)
class IndexReport:
    documents_indexed: int
    chunks_written: int
    documents_skipped: int
    invariant_violations: list[str]

    @property
    def ok(self) -> bool:
        return not self.invariant_violations


def index_document(doc: Document, embedder: Embedder) -> tuple[int, list[str]]:
    """Chunk, embed, and store one document. Returns (chunks written, violations)."""
    chunks = chunk_document(doc.id, doc.text)
    if not chunks:
        return 0, []

    violations = verify_chunks(doc.text, chunks)
    if violations:
        # Refuse to index rather than store chunks whose offsets lie. A chunk that does not
        # index its source cannot support a verifiable quote, and storing it would let the
        # gate pass claims it has no way to actually check.
        return 0, [f"{doc.source_id}: {v}" for v in violations]

    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start : start + EMBED_BATCH]
        vectors.extend(embedder.embed([c.text for c in batch]))

    written = replace_chunks(doc.id, chunks, vectors)
    logger.info("indexed %s -> %d chunks", doc.source_id, written)
    return written, []


def index_pending(limit: int | None = None) -> IndexReport:
    """Index every document that currently has no chunks."""
    embedder = build_embedder()
    pending = documents_needing_index()
    if limit is not None:
        pending = pending[:limit]

    indexed = 0
    skipped = 0
    total_chunks = 0
    violations: list[str] = []

    for doc in pending:
        written, problems = index_document(doc, embedder)
        if problems:
            violations.extend(problems)
            skipped += 1
            logger.error("skipped %s: offset invariant violated", doc.source_id)
            continue
        if written == 0:
            skipped += 1
            continue
        indexed += 1
        total_chunks += written

    return IndexReport(
        documents_indexed=indexed,
        chunks_written=total_chunks,
        documents_skipped=skipped,
        invariant_violations=violations,
    )
