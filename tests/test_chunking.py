"""Chunking tests.

The offset invariant gets fuzzed rather than spot-checked, because it is the foundation the
verification gate stands on: if ``source[start:end] != text`` for even one chunk, the gate's
byte comparison silently starts validating the wrong thing.
"""

from __future__ import annotations

import random
import string
from uuid import uuid4

import pytest

from regintel.chunking import MAX_CHARS, chunk_document, verify_chunks


def _random_document(rng: random.Random) -> str:
    """Generate documents with the shapes real Federal Register text actually has."""
    parts: list[str] = []
    for _ in range(rng.randint(1, 40)):
        kind = rng.choice(["heading", "paragraph", "table", "short", "huge"])
        if kind == "heading":
            parts.append(
                rng.choice(["I.", "II.", "A.", "B.", "1.", "\u00a7 422.119"])
                + " "
                + "".join(rng.choices(string.ascii_letters + " ", k=rng.randint(5, 40))).strip()
            )
        elif kind == "paragraph":
            words = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 12)))
                     for _ in range(rng.randint(20, 300))]
            parts.append(" ".join(words) + ".")
        elif kind == "table":
            parts.append("\n".join("  ".join(str(rng.randint(0, 9999)) for _ in range(8))
                                   for _ in range(rng.randint(2, 20))))
        elif kind == "short":
            parts.append(rng.choice(["Yes.", "N/A", "\u2014", "  ", "[[Page 49127]]"]))
        else:
            parts.append("x" * rng.randint(MAX_CHARS, MAX_CHARS * 3))
    return "\n\n".join(parts)


@pytest.mark.parametrize("seed", range(60))
def test_chunk_offsets_index_source_exactly(seed: int) -> None:
    rng = random.Random(seed)
    source = _random_document(rng)
    document_id = uuid4()

    chunks = chunk_document(document_id, source)

    assert not verify_chunks(source, chunks)
    for chunk in chunks:
        assert source[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.char_end - chunk.char_start == len(chunk.text)


@pytest.mark.parametrize("seed", range(30))
def test_chunks_do_not_overlap_and_advance(seed: int) -> None:
    """Overlapping chunks would double-count evidence and fake corroboration."""
    rng = random.Random(seed)
    source = _random_document(rng)
    chunks = chunk_document(uuid4(), source)

    previous_end = -1
    for chunk in chunks:
        assert chunk.char_start >= previous_end, "chunks must not overlap"
        previous_end = chunk.char_end


@pytest.mark.parametrize("seed", range(30))
def test_ordinals_are_dense_and_ordered(seed: int) -> None:
    chunks = chunk_document(uuid4(), _random_document(random.Random(seed)))
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("seed", range(30))
def test_no_chunk_exceeds_max_chars(seed: int) -> None:
    chunks = chunk_document(uuid4(), _random_document(random.Random(seed)))
    for chunk in chunks:
        assert len(chunk.text) <= MAX_CHARS


def test_section_path_tracks_heading_hierarchy(sample_text: str) -> None:
    chunks = chunk_document(uuid4(), sample_text)
    paths = {c.section_path for c in chunks}
    assert any("I. Executive Summary" in p for p in paths)
    assert any("B. Payment Rates" in p for p in paths)
    # A subsection heading must nest under its parent rather than replace it.
    nested = [p for p in paths if "B. Payment Rates" in p]
    assert all(p.startswith("I. Executive Summary") for p in nested)


def test_empty_and_whitespace_sources_produce_no_chunks() -> None:
    assert chunk_document(uuid4(), "") == []
    assert chunk_document(uuid4(), "   \n\n  \t ") == []


def test_unicode_offsets_are_character_based() -> None:
    """Offsets index Python string positions, not bytes -- multibyte text must not shift."""
    source = "\u00a7 418.306 Payment rates.\n\n" + "caf\u00e9 na\u00efve r\u00e9sum\u00e9 " * 100
    chunks = chunk_document(uuid4(), source)
    assert chunks
    for chunk in chunks:
        assert source[chunk.char_start : chunk.char_end] == chunk.text


def test_chunk_model_rejects_lying_offsets() -> None:
    from regintel.models import Chunk

    with pytest.raises(ValueError, match="must index the source exactly"):
        Chunk(
            document_id=uuid4(),
            ordinal=0,
            char_start=0,
            char_end=100,
            text="short",
        )
