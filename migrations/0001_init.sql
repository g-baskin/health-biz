-- Schema v1: documents + chunks, with the temporal metadata sitting beside the vectors.
--
-- The reason this is one relational store rather than a vector DB plus a metadata sidecar:
-- "is this rule still in force?" is a relational predicate, and it has to be applied
-- *during* ranking. Post-filtering a vector store's top-k silently destroys recall exactly
-- when the correct answer is a rule that many superseded near-duplicates outrank.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id              uuid PRIMARY KEY,
    source          text NOT NULL,
    source_id       text NOT NULL,
    citation        text NOT NULL,
    title           text NOT NULL,
    agencies        text[] NOT NULL DEFAULT '{}',
    doc_type        text NOT NULL,
    status          text NOT NULL,

    published_at    date NOT NULL,
    effective_date  date,
    comment_close   date,

    supersedes      text[] NOT NULL DEFAULT '{}',
    superseded_by   text[] NOT NULL DEFAULT '{}',

    content_hash    text NOT NULL,
    source_url      text NOT NULL,
    raw_path        text,
    retrieved_at    timestamptz NOT NULL,
    text            text NOT NULL,

    CONSTRAINT documents_source_id_unique UNIQUE (source, source_id),
    CONSTRAINT documents_status_valid CHECK (status IN (
        'proposed', 'final', 'effective', 'amended', 'superseded', 'stayed', 'withdrawn'
    ))
);

-- The default retrieval filter is (status in-force AND not superseded AND effective by
-- now). A partial index over exactly that predicate keeps the hot path cheap, since the
-- overwhelming majority of a mature regulatory corpus is *not* in force.
CREATE INDEX IF NOT EXISTS documents_in_force_idx
    ON documents (effective_date)
    WHERE status IN ('final', 'effective', 'amended')
      AND cardinality(superseded_by) = 0;

CREATE INDEX IF NOT EXISTS documents_status_idx ON documents (status);
CREATE INDEX IF NOT EXISTS documents_published_idx ON documents (published_at DESC);
CREATE INDEX IF NOT EXISTS documents_content_hash_idx ON documents (content_hash);
-- Successor lookup: given a superseded doc, find what replaced it (GIN over the array).
CREATE INDEX IF NOT EXISTS documents_supersedes_idx ON documents USING gin (supersedes);

CREATE TABLE IF NOT EXISTS chunks (
    id            uuid PRIMARY KEY,
    document_id   uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ordinal       integer NOT NULL,
    section_path  text NOT NULL DEFAULT '',
    char_start    integer NOT NULL,
    char_end      integer NOT NULL,
    text          text NOT NULL,
    embedding     vector(1536),

    -- Generated, so the lexical index can never drift out of sync with the text it indexes.
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,

    CONSTRAINT chunks_doc_ordinal_unique UNIQUE (document_id, ordinal),
    CONSTRAINT chunks_span_positive CHECK (char_end > char_start),
    -- Enforces the chunking invariant at the storage layer, not just in Python.
    CONSTRAINT chunks_span_matches_text CHECK (char_end - char_start = length(text))
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);

-- HNSW over cosine distance. Built after ingest in practice; IF NOT EXISTS keeps
-- re-running migrations cheap.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Per-claim gate outcomes. This table is the reason fabrication rate is a measurement
-- rather than an assumption -- every rejected claim is retained with its reason.
CREATE TABLE IF NOT EXISTS verification_log (
    id             uuid PRIMARY KEY,
    query          text NOT NULL,
    as_of          date NOT NULL,
    claim          text NOT NULL,
    quote          text NOT NULL,
    document_id    uuid,
    chunk_id       uuid,
    citation       text NOT NULL DEFAULT '',
    verified       boolean NOT NULL,
    failure        text,
    failure_detail text,
    created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS verification_log_created_idx ON verification_log (created_at DESC);
CREATE INDEX IF NOT EXISTS verification_log_failure_idx ON verification_log (failure);
