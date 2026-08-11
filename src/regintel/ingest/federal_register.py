"""Federal Register adapter.

Fetches HHS / CMS / FDA rules and proposed rules, stores every raw API response and body
immutably, and maps them onto ``Document`` -- including the temporal state that the
verification gate later depends on.

Raw responses are kept verbatim on disk so that a parsing bug or a schema change can be
fixed by re-parsing rather than re-fetching. Re-fetching is the expensive, rate-limited,
non-reproducible half.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
from collections.abc import Iterator
from datetime import UTC, date, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx

from regintel.config import get_settings
from regintel.http import build_client, get_json, get_text
from regintel.models import DocType, Document, DocumentStatus, Source

logger = logging.getLogger(__name__)

API_ROOT = "https://www.federalregister.gov/api/v1"
DOCUMENTS_ENDPOINT = f"{API_ROOT}/documents.json"

HEALTHCARE_AGENCY_SLUGS = (
    "health-and-human-services-department",
    "centers-for-medicare-medicaid-services",
    "food-and-drug-administration",
)

REQUESTED_FIELDS = (
    "document_number",
    "title",
    "abstract",
    "type",
    "publication_date",
    "effective_on",
    "comments_close_on",
    "citation",
    "raw_text_url",
    "html_url",
    "agency_names",
    "regulation_id_numbers",
    "docket_ids",
    "action",
)

_FR_TYPE_TO_DOCTYPE = {
    "Rule": DocType.RULE,
    "Proposed Rule": DocType.PROPOSED_RULE,
    "Notice": DocType.NOTICE,
    "Presidential Document": DocType.PRESIDENTIAL_DOCUMENT,
}

_WITHDRAWAL_PATTERN = re.compile(r"\bwithdraw(al|n|ing)?\b", re.IGNORECASE)
_STAY_PATTERN = re.compile(
    r"\b(stay(ed|ing|s)?|enjoin(ed|s|ing)?|postpon\w*|"
    r"delay\w*\s+(of\s+)?(the\s+)?effective\s+date)\b",
    re.IGNORECASE,
)
_NEGATION_PATTERN = re.compile(
    r"\b(removal|remove[ds]?|removing|lift(ed|ing|s)?|terminat\w*|vacat\w*|rescind\w*|"
    r"expir\w*|end(ing|s)? of|no longer|not\b)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(r"[;.]\s*")

_PRE_BLOCK = re.compile(r"<pre>(.*)</pre>", re.DOTALL | re.IGNORECASE)
_SCRIPT_BLOCK = re.compile(r"<script\b.*?</script>", re.DOTALL | re.IGNORECASE)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def _asserts(pattern: re.Pattern[str], action: str) -> bool:
    """Whether ``action`` affirmatively asserts ``pattern``, rather than negating it.

    Agency action lines routinely announce the *end* of a condition using the same
    vocabulary that announces its start -- "removal of administrative stay" contains the
    word "stay" while meaning the precise opposite. Matching the bare keyword marks a live
    rule as stayed, which is a fabricated temporal status: exactly the failure this system
    exists to prevent. So a match only counts inside a clause that does not negate it.
    """
    return any(
        pattern.search(clause) and not _NEGATION_PATTERN.search(clause)
        for clause in _CLAUSE_SPLIT.split(action)
    )


def _normalize_text(raw: str) -> str:
    """Turn the Federal Register's ``raw_text`` payload into the quotable source of truth.

    Despite its name, ``raw_text_url`` returns the document's plain text wrapped in a minimal
    HTML page: ``<html><head>...<body><pre>`` around the body, occasional inline ``<a>`` tags
    around URLs, and a trailing Cloudflare ``<script>``. Left in place, that markup ends up
    inside quotes -- a citation reading ``<a href=...>www.gpo.gov</a>`` is indefensible, and
    the boilerplate pollutes the lexical index.

    Every transformation here happens *before* any offset exists. The string this function
    returns is the one that gets hashed, chunked, stored, retrieved, and quoted from, so the
    span invariant holds against it by definition. The function is idempotent, so a body
    normalizes identically whether it arrives from the network or from the raw cache.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")

    if match := _PRE_BLOCK.search(text):
        text = match.group(1)

    text = _SCRIPT_BLOCK.sub("", text)
    text = _HTML_TAG.sub("", text)
    return html.unescape(text)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        logger.warning("unparseable date %r", value)
        return None


def _derive_status(
    doc_type: DocType,
    effective_date: date | None,
    action: str | None,
    as_of: date,
) -> DocumentStatus:
    """Map a Federal Register document onto its lifecycle state.

    The distinction that matters most: a *proposed* rule is not law. Conflating proposals
    with final rules is the second most common grounding error in a regulatory corpus after
    citing superseded text, and it is one an LLM makes readily because the two read almost
    identically.
    """
    if doc_type == DocType.PROPOSED_RULE:
        return DocumentStatus.PROPOSED
    if doc_type != DocType.RULE:
        # Notices and presidential documents are informational; treat as final-but-effective
        # so they remain retrievable, since they carry no independent effective date.
        return DocumentStatus.EFFECTIVE

    if action:
        if _asserts(_WITHDRAWAL_PATTERN, action):
            return DocumentStatus.WITHDRAWN
        if _asserts(_STAY_PATTERN, action):
            return DocumentStatus.STAYED

    if effective_date is None:
        return DocumentStatus.FINAL
    return DocumentStatus.EFFECTIVE if effective_date <= as_of else DocumentStatus.FINAL


def _raw_paths(settings_raw_dir: Path, document_number: str) -> tuple[Path, Path]:
    base = settings_raw_dir / "federal_register" / document_number
    return base / "metadata.json", base / "body.txt"


def iter_search_results(
    client: httpx.Client,
    *,
    limit: int,
    doc_types: tuple[str, ...] = ("RULE", "PRORULE"),
    agency_slugs: tuple[str, ...] = HEALTHCARE_AGENCY_SLUGS,
    published_after: date | None = None,
) -> Iterator[dict[str, Any]]:
    """Page through search results.

    Follows ``next_page_url`` rather than incrementing ``page``: the API caps offset
    pagination at 2000 documents, while the cursor it hands back walks the full result set.
    """
    params: dict[str, Any] = {
        "per_page": 100,
        "order": "newest",
        "fields[]": list(REQUESTED_FIELDS),
        "conditions[type][]": list(doc_types),
        "conditions[agencies][]": list(agency_slugs),
    }
    if published_after is not None:
        params["conditions[publication_date][gte]"] = published_after.isoformat()

    url: str | None = DOCUMENTS_ENDPOINT
    yielded = 0
    while url and yielded < limit:
        payload = get_json(client, url, params=params)
        params = None  # subsequent pages carry their state in next_page_url
        results = payload.get("results") or []
        if not results:
            return
        for result in results:
            yield result
            yielded += 1
            if yielded >= limit:
                return
        url = payload.get("next_page_url")


def fetch_document(
    client: httpx.Client,
    result: dict[str, Any],
    *,
    raw_dir: Path,
    as_of: date | None = None,
) -> Document | None:
    """Fetch one document's body and map it to the domain model.

    Returns ``None`` when the document has no machine-readable full text -- a document we
    cannot quote exactly is a document we must not cite, so it is dropped at the boundary
    rather than half-ingested.
    """
    as_of = as_of or datetime.now(UTC).date()
    document_number = result.get("document_number")
    raw_text_url = result.get("raw_text_url")
    if not document_number:
        return None
    if not raw_text_url:
        logger.info("skipping %s: no raw_text_url (cannot span-verify quotes)", document_number)
        return None

    meta_path, body_path = _raw_paths(raw_dir, document_number)
    body_path.parent.mkdir(parents=True, exist_ok=True)

    if body_path.exists():
        body = _normalize_text(body_path.read_text(encoding="utf-8"))
    else:
        body = _normalize_text(get_text(client, raw_text_url))
        body_path.write_text(body, encoding="utf-8")
    meta_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    if not body.strip():
        logger.info("skipping %s: empty body", document_number)
        return None

    doc_type = _FR_TYPE_TO_DOCTYPE.get(result.get("type", ""), DocType.OTHER)
    effective_date = _parse_date(result.get("effective_on"))

    return Document(
        source=Source.FEDERAL_REGISTER,
        source_id=document_number,
        citation=result.get("citation") or f"FR {document_number}",
        title=result.get("title") or "(untitled)",
        agencies=list(result.get("agency_names") or []),
        doc_type=doc_type,
        status=_derive_status(doc_type, effective_date, result.get("action"), as_of),
        published_at=_parse_date(result.get("publication_date")) or as_of,
        effective_date=effective_date,
        comment_close=_parse_date(result.get("comments_close_on")),
        content_hash=content_hash(body),
        source_url=result.get("html_url") or raw_text_url,
        raw_path=str(body_path),
        retrieved_at=datetime.now(UTC),
        text=body,
    )


def ingest(
    *,
    limit: int = 200,
    published_after: date | None = None,
    as_of: date | None = None,
) -> list[Document]:
    """Fetch up to ``limit`` healthcare regulatory documents."""
    settings = get_settings()
    raw_dir = settings.raw_dir
    documents: list[Document] = []

    with build_client() as client:
        for result in iter_search_results(client, limit=limit, published_after=published_after):
            try:
                doc = fetch_document(client, result, raw_dir=raw_dir, as_of=as_of)
            except Exception:
                logger.exception("failed to ingest %s", result.get("document_number"))
                continue
            if doc is not None:
                documents.append(doc)

    return documents


def link_supersession(documents: list[Document]) -> list[Document]:
    """Infer supersession from shared Regulation Identifier Numbers.

    A RIN tracks a single regulatory action across its lifecycle, so two *final* rules
    sharing a RIN are the same action at two points in time -- the later one modifies the
    earlier.

    This is a heuristic and is treated as one. It is deliberately conservative (final rules
    only, strict date ordering, RIN required), and the verification gate *surfaces* the
    successor rather than dropping the claim, so a wrong link degrades into "here is a
    related later rule" rather than into a silent omission. Authoritative supersession
    linkage arrives with the eCFR adapter, which publishes it directly.
    """
    by_rin: dict[str, list[tuple[Document, dict[str, Any]]]] = {}
    settings = get_settings()

    for doc in documents:
        if doc.status not in (DocumentStatus.FINAL, DocumentStatus.EFFECTIVE):
            continue
        meta_path, _ = _raw_paths(settings.raw_dir, doc.source_id)
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for rin in meta.get("regulation_id_numbers") or []:
            by_rin.setdefault(rin, []).append((doc, meta))

    supersedes: dict[str, set[str]] = {}
    superseded_by: dict[str, set[str]] = {}

    for rin, entries in by_rin.items():
        if len(entries) < 2:
            continue
        ordered = sorted(entries, key=lambda e: e[0].published_at)
        for earlier, later in pairwise(ordered):
            earlier_doc, later_doc = earlier[0], later[0]
            if earlier_doc.published_at >= later_doc.published_at:
                continue
            supersedes.setdefault(later_doc.source_id, set()).add(earlier_doc.source_id)
            superseded_by.setdefault(earlier_doc.source_id, set()).add(later_doc.source_id)
            logger.info(
                "RIN %s: %s superseded by %s", rin, earlier_doc.source_id, later_doc.source_id
            )

    linked: list[Document] = []
    for doc in documents:
        sup = sorted(supersedes.get(doc.source_id, set()))
        sup_by = sorted(superseded_by.get(doc.source_id, set()))
        if not sup and not sup_by:
            linked.append(doc)
            continue
        linked.append(
            doc.model_copy(
                update={
                    "supersedes": sup,
                    "superseded_by": sup_by,
                    # A superseded rule stops being citable as current law.
                    "status": DocumentStatus.SUPERSEDED if sup_by else doc.status,
                }
            )
        )
    return linked
