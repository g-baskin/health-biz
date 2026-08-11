"""Federal Register adapter tests (offline -- no network)."""

from __future__ import annotations

from datetime import date

import pytest

from regintel.ingest.federal_register import (
    _derive_status,
    _normalize_text,
    content_hash,
)
from regintel.models import DocType, DocumentStatus

AS_OF = date(2026, 8, 11)


@pytest.mark.parametrize(
    ("action", "doc_type", "effective", "expected"),
    [
        # The regression that motivated clause-scoped negation: this action *lifts* a stay.
        ("Notification; removal of administrative stay.", DocType.RULE, date(2027, 1, 15),
         DocumentStatus.FINAL),
        ("Notification; termination of stay.", DocType.RULE, date(2020, 1, 1),
         DocumentStatus.EFFECTIVE),
        ("Final rule; stay of effective date.", DocType.RULE, date(2027, 1, 15),
         DocumentStatus.STAYED),
        ("Final rule; delay of effective date.", DocType.RULE, date(2099, 1, 1),
         DocumentStatus.STAYED),
        ("Final rule; postponement of effective date.", DocType.RULE, date(2099, 1, 1),
         DocumentStatus.STAYED),
        ("Final rule; withdrawal.", DocType.RULE, None, DocumentStatus.WITHDRAWN),
        ("Final rule.", DocType.RULE, date(2020, 1, 1), DocumentStatus.EFFECTIVE),
        ("Final rule.", DocType.RULE, date(2099, 1, 1), DocumentStatus.FINAL),
        ("Final rule; correction.", DocType.RULE, date(2020, 1, 1), DocumentStatus.EFFECTIVE),
    ],
)
def test_status_derivation(
    action: str, doc_type: DocType, effective: date | None, expected: DocumentStatus
) -> None:
    assert _derive_status(doc_type, effective, action, AS_OF) is expected


def test_proposed_rule_is_never_treated_as_law() -> None:
    """Conflating a proposal with a final rule is a top-tier grounding error."""
    for action in ("Proposed rule.", "Proposed rule; withdrawal.", "Proposed rule; reopening."):
        assert _derive_status(DocType.PROPOSED_RULE, None, action, AS_OF) is DocumentStatus.PROPOSED


def test_missing_action_falls_back_to_dates() -> None:
    assert _derive_status(DocType.RULE, date(2020, 1, 1), None, AS_OF) is DocumentStatus.EFFECTIVE
    assert _derive_status(DocType.RULE, None, None, AS_OF) is DocumentStatus.FINAL


# --- normalization -----------------------------------------------------------------------


def test_normalization_unwraps_the_pre_block() -> None:
    raw = (
        "<html>\n<head>\n<title>Federal Register</title>\n</head>\n"
        "<body><pre>\nDEPARTMENT OF HEALTH\n\nThe rate is 2.8 percent.\n</pre></body>\n</html>"
    )
    normalized = _normalize_text(raw)
    assert "<html>" not in normalized
    assert "<pre>" not in normalized
    assert "Federal Register</title>" not in normalized
    assert "The rate is 2.8 percent." in normalized


def test_normalization_strips_inline_tags_and_scripts() -> None:
    raw = (
        '<body><pre>See [<a href="http://www.gpo.gov">www.gpo.gov</a>] for details.'
        '</pre><script data-cfasync="false" src="/x.js"></script></body>'
    )
    normalized = _normalize_text(raw)
    assert normalized.strip() == "See [www.gpo.gov] for details."


def test_normalization_removes_nul_bytes() -> None:
    """Postgres text columns reject 0x00, and real FR bodies contain them."""
    assert "\x00" not in _normalize_text("rate\x00 is 2.8")


def test_normalization_unescapes_entities() -> None:
    assert "Medicare & Medicaid" in _normalize_text("<pre>Medicare &amp; Medicaid</pre>")


def test_normalization_is_idempotent() -> None:
    """Bodies arrive from network *or* cache; both paths must yield identical text.

    If they diverged, cached documents would hash differently from freshly fetched ones and
    every stored offset would be suspect.
    """
    raw = '<body><pre>a\r\nb <a href="x">y</a>\x00 &amp; z</pre></body>'
    once = _normalize_text(raw)
    assert _normalize_text(once) == once


def test_normalization_preserves_numbers_exactly() -> None:
    text = _normalize_text("<pre>rate of $224.62 per day; cap $34,465.34</pre>")
    assert "$224.62" in text
    assert "$34,465.34" in text


def test_content_hash_is_stable_and_sensitive() -> None:
    assert content_hash("abc") == content_hash("abc")
    assert content_hash("2.8 percent") != content_hash("9.8 percent")
