# regintel — Regulatory Intelligence → Investment Signal

Ingests US healthcare regulatory documents, retrieves over them, and surfaces
investment-relevant analysis where **every factual claim is traceable to an exact source
span** — and where speculation is structurally prevented from borrowing a citation's
credibility.

> **Not investment advice.** This system produces impersonal, general-circulation research
> for a human analyst. It takes no portfolio, risk tolerance, or personal situation as
> input and emits no personalized recommendations. See "Scope boundary" below.

## The problem this architecture solves

A citation makes an output *feel* verified while doing nothing to verify it. Three failure
modes drive every design decision here:

1. **Fabricated / mis-attributed citations.** Retrieval reduces but does not eliminate
   fabrication. Attribution errors — a real source attached to a claim it does not support
   — are more common than wholly invented sources.
2. **Stale grounding.** The model retrieves a real rule, quotes it accurately, and presents
   it as current when it has been amended, superseded, delayed, or stayed. A regulatory
   corpus is *mostly* superseded text, so this is the default failure, not the edge case.
3. **The inference gap.** Retrieval can ground *"CMS finalized a 2.8% payment update."* It
   can never ground *"therefore buy $XYZ."* Rendered side by side, the citation launders
   the speculation.

**Response:** evidence and inference are separate layers with separate trust levels,
separate storage, and separate rendering. Only evidence is ever cited. Inference is always
labeled unverified with its assumptions forced explicit. This is enforced by schema and a
verification gate — not by prompt instructions.

## Architecture

```
Sources ──> Ingest ──> Normalize ──> Chunk ──> Index ──> Retrieve ──> Extract ──> Verify ──> Infer ──> Serve
(FR API)   (raw,      (doc model,   (section  (pgvector (hybrid     (evidence  (GATE)    (thesis, (API +
           immutable)  temporal      aware)   + tsvector) BM25+dense) claims)             labeled) CLI)
                       status)
```

| Module | Responsibility |
|---|---|
| `ingest/federal_register.py` | Paginated FR API fetch (HHS/CMS/FDA), immutable raw storage, content hashing |
| `chunking.py` | Section-aware chunking preserving exact `char_start`/`char_end` |
| `index.py` | Batch embedding with retry, idempotent upsert keyed on content hash |
| `retrieval.py` | Postgres FTS + dense vectors fused by Reciprocal Rank Fusion, temporal filter |
| `extract.py` | Model emits `EvidenceClaim`s with verbatim quotes + chunk refs |
| `verify.py` | **The gate**: span match, temporal validity, support check, abstention |
| `reason.py` | `InvestmentThesis` from *verified claims only*; cannot carry citations |

### Why one Postgres, not a vector DB

The temporal filtering that defeats failure mode #2 is a *relational* problem
(`effective_date <= now`, `superseded_by IS NULL`, `status IN ('final','effective')`).
Keeping vectors beside that metadata lets retrieval filter and rank in one query. A
standalone vector store forces post-filtering and loses recall exactly where correctness
matters most.

### Why hybrid retrieval is non-negotiable here

Regulatory text is dense with exact identifiers — `CMS-0057-F`, `42 CFR 422.119`,
`89 FR 8758` — where lexical matching decisively beats embeddings. Pure semantic search on
citation strings is a known weak spot. Both arms run, then fuse via RRF.

### The verification gate

Runs between generation and serving:

1. **Span match** — each quote must match its source `char_start:char_end` (exact, or
   ≥0.95 normalized similarity). Fail → claim dropped.
2. **Temporal validity** — cited document must be in force as of the query date. Fail →
   flagged `SUPERSEDED` and the successor is surfaced, never silently dropped.
3. **Support check** — a second pass judges whether the quote *entails* the claim. Catches
   the "real source, unsupported claim" case span-matching misses.
4. **Abstention** — below `REGINTEL_MIN_VERIFIED_CLAIMS`, return insufficient grounding.
   A system that always answers is a system that sometimes invents.

Every claim's pass/fail reason is logged so fabrication rate is *measured*, not assumed.

## Quickstart

```bash
cp .env.example .env
docker compose up -d                 # Postgres 16 + pgvector on host port 5433
uv sync                              # Python 3.12 venv + deps
uv run regintel init-db              # apply migrations/
uv run regintel ingest --limit 200   # Federal Register, HHS/CMS/FDA
uv run regintel index                # chunk + embed + upsert
uv run regintel query "What did CMS finalize for ASC payment rates?"
uv run regintel eval                 # grounding regression suite
```

### Providers

Both the embedder and the LLM are pluggable, and both default to **deterministic offline
implementations** so the pipeline — including the gate — is runnable and provable with no
API key:

- `REGINTEL_EMBEDDING_PROVIDER=hashing` — hashed bag-of-words projection. Real vectors,
  deterministic, but lexical rather than semantic; the BM25 arm carries recall.
- `REGINTEL_LLM_PROVIDER=extractive` — selects verbatim spans from retrieved chunks
  instead of generating them. Produces genuinely grounded claims by construction, which
  makes it the right baseline for testing the gate.

Set `REGINTEL_EMBEDDING_PROVIDER=openai` / `REGINTEL_LLM_PROVIDER=openai` plus
`REGINTEL_OPENAI_API_KEY` for semantic retrieval and generative analysis.

## Scope boundary (deliberate, not a disclaimer)

Under the Advisers Act publisher's exclusion the line is *personalization*: impersonal,
disinterested analysis of general circulation sits outside the adviser definition, while
interactive platforms that tailor recommendations to an individual's situation generally do
not qualify. This system is built on the impersonal side of that line. Adding a user model,
suitability logic, or personalized output is a compliance decision (likely RIA registration
plus counsel) — not a feature toggle.

## Phase 1 scope

**In:** Federal Register only, full temporal model, hybrid retrieval, evidence/inference
split, verification gate, CLI + read-only API.

**Deferred:** eCFR / CMS Coverage / govinfo adapters, ticker and entity resolution,
backtesting signals against price data, scheduled re-crawl and diffing, web UI, auth.

Building all four sources before proving the gate works would be the wrong order — the gate
is the risky part, and everything else depends on it.

## Development

```bash
uv run pytest          # unit + gate tests
uv run ruff check .
uv run pyright
```

## Baseline grounding metrics

See [`evals/BASELINE.md`](evals/BASELINE.md) — regenerate with `uv run regintel eval`.
