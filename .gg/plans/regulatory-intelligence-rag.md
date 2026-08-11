# Regulatory Intelligence → Investment Signal (RAG)

Greenfield build in `/Users/greg/Projects/health-biz`. Ingest government regulatory
documents, retrieve over them, and surface investment-relevant opportunities where every
factual claim is traceable to a specific source span.

---

## The central design problem

The naive version of this system is dangerous, and it's worth being precise about why.

A citation makes an output *feel* verified while doing nothing to verify it. Two documented
failure modes drive the whole architecture:

1. **Fabricated / mis-attributed citations.** Retrieval reduces but does not eliminate
   fabrication — 2026 evaluations still measure 3–13% invalid citation rates in
   RAG-enabled systems, and attribution errors (real source, unsupported claim) are more
   common than wholly invented ones.
2. **Stale grounding — the dominant risk in a regulatory corpus.** The model retrieves a
   real rule, quotes it accurately, and presents it as current when it has been amended,
   superseded, delayed, or judicially stayed. The citation exists; the grounding does not.
   A regulatory corpus is *mostly* superseded text, so this is the default failure, not the
   edge case.

There is also a third failure that is specific to this product and that no amount of
retrieval quality fixes:

3. **The inference gap.** Retrieval can ground *"CMS finalized a 2.8% payment update for
   ASCs"*. It can never ground *"therefore buy $XYZ"*. That second step is model
   speculation. If it is rendered next to a citation, the citation's credibility launders
   the speculation. This is the mechanism by which a well-built RAG system produces
   confident, sourced, wrong investment theses.

**Architectural response:** evidence and inference are separate layers with separate
trust levels, separate storage, and separate rendering. Only the evidence layer is ever
cited. The inference layer is always labeled as unverified model reasoning with its
assumptions made explicit. This is enforced by schema and a verification gate, not by
prompt instructions.

---

## Two defaults I've chosen (override in one line if wrong)

**1. Corpus = US healthcare regulatory.** The directory is `health-biz`, and healthcare is
the strongest regulation→valuation domain (reimbursement rates move medtech and provider
economics directly). Starting set:

| Source | Access | Why |
|---|---|---|
| Federal Register API | REST JSON, full text since 1994, HTML/PDF/text URLs | Proposed + final rules, comment deadlines, effective dates |
| eCFR API | REST | Current in-force text of 42 CFR (CMS) / 21 CFR (FDA), with version history |
| CMS Coverage API (`api.coverage.cms.gov`) | REST | National + Local Coverage Determinations — direct reimbursement signal |
| govinfo API | REST + bulk ZIP | Authoritative fallback / bulk backfill |

All four are public, documented, JSON, no scraping. That is why this corpus is the right
place to start — the ingestion layer can be *correct* rather than best-effort.

**2. Output = impersonal analyst research, not personalized advice.** The system surfaces
*"this regulatory change creates margin pressure/tailwind for this category of business,
here is the evidence"* for a human analyst. It does not take a user's portfolio, risk
tolerance, or situation as input and does not emit personalized buy/sell instructions.

This is a genuine architectural fork, not a disclaimer. Under the Advisers Act publisher's
exclusion the line is precisely personalization: impersonal, disinterested analysis of
general circulation sits outside the adviser definition, while *interactive platforms that
tailor recommendations to an individual's situation generally do not qualify* — and a
software model that advises based on personal information a user supplies is squarely the
fact pattern the SEC treats as advisory. Building the impersonal version keeps the option
open; retrofitting personalization later is a compliance decision (likely RIA
registration + counsel), not a feature toggle. If you intend the personalized product,
say so now — the user model, audit logging, and suitability layer change substantially.

Neither default is load-bearing for the pipeline design; the corpus adapters and the
recommendation framing are the only pieces that change.

---

## Architecture

```
Sources ──> Ingest ──> Normalize ──> Chunk ──> Index ──> Retrieve ──> Extract ──> Verify ──> Infer ──> Serve
(4 APIs)   (raw,      (doc model,   (section  (pgvector (hybrid     (evidence  (GATE)    (thesis, (API +
           immutable)  temporal      aware)   + tsvector) BM25+dense) claims)             labeled) review)
                       status)
```

### Stack

- **Python 3.12** + `uv` — best document-parsing and ML ecosystem.
- **Postgres 16 + pgvector** as the single store. Deliberate: the temporal/status filtering
  that solves failure mode #2 is a *relational* problem (`effective_date <= now`,
  `superseded_by IS NULL`, `status = 'final'`). Keeping vectors beside that metadata lets
  retrieval filter and rank in one query. A standalone vector DB would force
  post-filtering and lose recall exactly where correctness matters most.
- **Hybrid retrieval: Postgres FTS (BM25-ish) + dense vectors, fused via Reciprocal Rank
  Fusion.** Non-negotiable for this corpus: regulatory text is dense with exact identifiers
  (`CMS-0057-F`, `42 CFR 422.119`, `89 FR 8758`) where lexical matching decisively beats
  embeddings. Pure semantic search on citation strings is a known weak spot.
- **FastAPI** for the service layer, **Pydantic v2** for the boundary schemas that carry
  the evidence/inference separation.

### The document model (where temporal safety lives)

```python
Document:   id, source, citation, title, agency, doc_type,
            published_at, effective_date, comment_close,
            status: proposed|final|effective|amended|superseded|stayed|withdrawn,
            supersedes[], superseded_by[], content_hash, retrieved_at, source_url

Chunk:      id, document_id, section_path, char_start, char_end,   # ← exact span offsets
            text, embedding, tsv
```

`char_start`/`char_end` are the mechanism for the verification gate: every quote can be
byte-compared against the stored source text. Chunks inherit document temporal state, so
retrieval defaults to `WHERE status IN ('final','effective') AND superseded_by IS NULL`,
with superseded text reachable only via explicit historical queries.

### The evidence / inference split

```python
EvidenceClaim:      # verifiable, cited, machine-checkable
    quote: str            # verbatim span from source
    document_id, chunk_id, char_start, char_end
    citation: str         # "89 FR 8758" / "42 CFR 422.119"
    as_of: date
    verified: bool        # set by the gate, never by the model

InvestmentThesis:   # speculative, labeled, NEVER cited
    claim: str
    reasoning: str
    assumptions: list[str]      # forced explicit
    supported_by: list[EvidenceClaim]   # premises only
    confidence: low|medium|high
    disconfirming_evidence: list[str]   # forced — counters one-sided retrieval
```

The API cannot return an `InvestmentThesis` whose `supported_by` claims failed
verification. That is a type-level guarantee, not a prompt.

### The verification gate

Runs between generation and serving:

1. **Span match** — each `quote` must match its source `char_start:char_end` (exact, or
   ≥0.95 normalized similarity for whitespace/entity noise). Fail → drop the claim.
2. **Temporal validity** — cited document must be in force as of the query date. Fail →
   flag `SUPERSEDED` and surface the successor rather than silently dropping (analysts need
   to know the rule changed).
3. **Support check** — a second model pass judges whether the quote actually entails the
   claim. Catches the "real source, unsupported claim" case that span-matching misses.
4. **Abstention** — if fewer than N verified claims survive, return "insufficient
   grounding" instead of a weakly-supported thesis. Abstention is a feature; a system that
   always answers is a system that sometimes invents.

Gate results are logged per-claim so we can measure fabrication rate rather than assume it.

---

## Scope

**Phase 1 (this plan): a correct walking skeleton, end to end.** One source
(Federal Register, HHS/CMS/FDA filter), full temporal model, hybrid retrieval,
evidence/inference split, verification gate, CLI + read-only API. Small corpus,
provably-grounded output.

**Deferred:** eCFR/Coverage/govinfo adapters, ticker/entity resolution, backtesting
regulatory signals against price data, scheduled re-crawl and diffing, web UI, auth.

Building all sources before proving the grounding gate works would be the wrong order —
the gate is the risky part and the part everything else depends on.

---

## Verification

- `pytest` unit tests on chunking offsets (fuzz: every chunk's `text` must equal
  `source[char_start:char_end]`), RRF fusion ranking, and temporal filtering.
- **Grounding eval set**: ~30 hand-labeled Q→expected-citation pairs. Tracks
  citation precision, span-match rate, and abstention rate. This is the regression suite
  that matters — it's the only thing that will catch grounding decay.
- **Adversarial cases** in the eval set specifically: superseded rules, proposed-vs-final
  confusion, and questions with no supporting document (must abstain).
- Manual smoke: ingest ~200 real FR documents, run 5 queries, hand-verify every citation.

---

## Risks

| Risk | Mitigation |
|---|---|
| Model launders speculation through citations | Type-level evidence/inference split; theses render visually distinct and uncited |
| Superseded rule cited as current | Temporal status in schema; default retrieval filter; gate flags + surfaces successor |
| One-sided retrieval → confirmation bias | `disconfirming_evidence` is a required field |
| Corpus too small to be useful | Phase 1 is explicitly a correctness skeleton; breadth comes after the gate is measured |
| API rate limits / schema drift | Raw responses stored immutably; re-parse without re-fetching |

---

## Steps

1. Scaffold the project: `uv` init, `pyproject.toml` (Python 3.12), `ruff` + `pyright`
   config, `.gitignore`, `.env.example`, `README.md`, and `docker-compose.yml` running
   Postgres 16 with the `pgvector` extension.
2. Define the core Pydantic v2 domain models in `src/regintel/models.py`: `Document`,
   `Chunk`, `EvidenceClaim`, `InvestmentThesis`, and the status/temporal enums.
3. Write the initial SQL migration in `migrations/`: `documents` and `chunks` tables,
   pgvector column, `tsvector` generated column, plus indexes (HNSW on embedding, GIN on
   tsv, btree on status/effective_date).
4. Build the Federal Register ingestion adapter in `src/regintel/ingest/federal_register.py`:
   paginated fetch filtered to HHS/CMS/FDA, immutable raw-response storage, content
   hashing for change detection, and mapping into `Document` including effective dates and
   proposed/final status.
5. Implement section-aware chunking in `src/regintel/chunking.py` that preserves exact
   `char_start`/`char_end` offsets and `section_path`, with the invariant that
   `source[start:end] == chunk.text`.
6. Implement embedding + indexing in `src/regintel/index.py`: batch embedding with retry,
   upsert into pgvector, and idempotent re-indexing keyed on content hash.
7. Implement hybrid retrieval in `src/regintel/retrieval.py`: parallel BM25 (Postgres FTS)
   and dense vector queries, Reciprocal Rank Fusion, and the default temporal filter
   (in-force only) with an opt-in historical mode.
8. Implement evidence extraction in `src/regintel/extract.py`: prompt the model to emit
   `EvidenceClaim`s with verbatim quotes and chunk references, using structured output.
9. Implement the verification gate in `src/regintel/verify.py`: span matching, temporal
   validity check with successor lookup, model-based support checking, and the abstention
   threshold — with per-claim logging of pass/fail reasons.
10. Implement thesis generation in `src/regintel/reason.py`: consumes only verified
    `EvidenceClaim`s, produces `InvestmentThesis` with required `assumptions` and
    `disconfirming_evidence`, and cannot attach citations to speculative conclusions.
11. Build the CLI in `src/regintel/cli.py`: `ingest`, `index`, `query`, and `eval`
    subcommands, with query output rendering evidence and inference as visually distinct
    sections.
12. Build the read-only FastAPI service in `src/regintel/api.py` exposing `/search`,
    `/documents/{id}`, and `/analyze`, returning the typed evidence/inference envelope.
13. Write the pytest suite: chunk-offset fuzz tests, RRF ranking tests, temporal filter
    tests, and verification-gate tests including deliberately fabricated and superseded
    citations.
14. Build the grounding eval harness in `evals/`: ~30 labeled query→citation pairs
    including superseded-rule and must-abstain adversarial cases, reporting citation
    precision, span-match rate, and abstention rate.
15. Run an end-to-end smoke: ingest ~200 real Federal Register documents, execute the eval
    set, hand-verify citations, and record baseline grounding metrics in the README.
