"""Section-aware chunking that preserves exact source offsets.

The invariant ``source[chunk.char_start:chunk.char_end] == chunk.text`` is what makes the
verification gate's span check meaningful. It is guaranteed *by construction* here: a chunk
is defined by a pair of offsets and its text is sliced from the source, never assembled from
pieces. No stripping, no whitespace collapsing, no re-joining -- any of which would produce
text that no longer indexes the document it claims to quote.

Consequence worth stating plainly: chunk text retains its original leading and trailing
whitespace. That is intentional. Cosmetic tidiness here would cost the ability to prove a
quote is real.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import UUID

from regintel.models import Chunk

TARGET_CHARS = 1800
MAX_CHARS = 2600
MIN_CHARS = 120

_BLANK_LINE = re.compile(r"\n[ \t]*\n")

_HEADING_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    # Federal Register preamble structure: "I. Background", "II. Provisions of the Rule"
    (re.compile(r"^\s*([IVXL]{1,6})\.\s+(\S.{0,120})$"), 0),
    # "A. Payment Rates"
    (re.compile(r"^\s*([A-Z])\.\s+(\S.{0,120})$"), 1),
    # "1. Wage Index"
    (re.compile(r"^\s*(\d{1,2})\.\s+(\S.{0,120})$"), 2),
    # Regulatory text sections: "§ 422.119   Access to and exchange of health data."
    (re.compile(r"^\s*(§+\s*[\d.]+[a-z]?)\s+(\S.{0,120})$"), 0),
    # All-caps standalone headings: "SUPPLEMENTARY INFORMATION:"
    (re.compile(r"^\s*([A-Z][A-Z &/,'-]{6,80}):?\s*$"), 0),
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(§\"'])")


@dataclass(frozen=True)
class _Block:
    """A paragraph-ish unit of source text, located by absolute offsets."""

    start: int
    end: int
    is_heading: bool
    heading_level: int
    heading_text: str


def _classify_heading(text: str) -> tuple[bool, int, str]:
    stripped = text.strip()
    if not stripped or len(stripped) > 140 or "\n" in stripped:
        return False, 0, ""
    for pattern, level in _HEADING_PATTERNS:
        if pattern.match(stripped):
            return True, level, stripped
    return False, 0, ""


def _split_blocks(source: str) -> list[_Block]:
    """Split on blank lines, keeping absolute offsets for every block."""
    blocks: list[_Block] = []
    cursor = 0
    for separator in _BLANK_LINE.finditer(source):
        if separator.start() > cursor:
            blocks.append(_make_block(source, cursor, separator.start()))
        cursor = separator.end()
    if cursor < len(source):
        blocks.append(_make_block(source, cursor, len(source)))
    return [b for b in blocks if b.end > b.start]


def _make_block(source: str, start: int, end: int) -> _Block:
    # Trim surrounding whitespace by *moving the offsets*, so the block still indexes the
    # source exactly.
    while start < end and source[start].isspace():
        start += 1
    while end > start and source[end - 1].isspace():
        end -= 1
    is_heading, level, heading_text = _classify_heading(source[start:end])
    return _Block(start=start, end=end, is_heading=is_heading, heading_level=level,
                  heading_text=heading_text)


def _section_path(stack: list[tuple[int, str]]) -> str:
    return " > ".join(text for _, text in stack)


def _split_oversized(source: str, start: int, end: int) -> list[tuple[int, int]]:
    """Break a block larger than ``MAX_CHARS`` at sentence boundaries, then hard-wrap.

    Returns offset pairs, never strings -- the caller slices the source.
    """
    if end - start <= MAX_CHARS:
        return [(start, end)]

    spans: list[tuple[int, int]] = []
    text = source[start:end]
    boundaries = [0, *(m.start() for m in _SENTENCE_END.finditer(text)), len(text)]

    window_start = 0
    for i in range(1, len(boundaries)):
        if boundaries[i] - window_start >= TARGET_CHARS or i == len(boundaries) - 1:
            spans.append((start + window_start, start + boundaries[i]))
            window_start = boundaries[i]

    # A single sentence can still exceed MAX_CHARS (tables, long enumerations); hard-wrap it.
    wrapped: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        if span_end - span_start <= MAX_CHARS:
            wrapped.append((span_start, span_end))
            continue
        cursor = span_start
        while cursor < span_end:
            stop = min(cursor + MAX_CHARS, span_end)
            if stop < span_end:
                # Prefer a whitespace break so we do not sever a citation mid-token.
                pivot = source.rfind(" ", cursor + MIN_CHARS, stop)
                if pivot > cursor:
                    stop = pivot
            wrapped.append((cursor, stop))
            cursor = stop
    return [(s, e) for s, e in wrapped if e > s]


def chunk_document(document_id: UUID, source: str) -> list[Chunk]:
    """Chunk ``source`` into retrievable units carrying exact offsets and a section path."""
    blocks = _split_blocks(source)
    if not blocks:
        return []

    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []
    ordinal = 0

    pending_start: int | None = None
    pending_end: int = 0
    pending_path: str = ""

    def flush() -> None:
        nonlocal ordinal, pending_start, pending_end
        if pending_start is None or pending_end <= pending_start:
            pending_start = None
            return
        for span_start, span_end in _split_oversized(source, pending_start, pending_end):
            chunks.append(
                Chunk(
                    document_id=document_id,
                    ordinal=ordinal,
                    section_path=pending_path,
                    char_start=span_start,
                    char_end=span_end,
                    text=source[span_start:span_end],
                )
            )
            ordinal += 1
        pending_start = None

    for block in blocks:
        if block.is_heading:
            flush()
            while heading_stack and heading_stack[-1][0] >= block.heading_level:
                heading_stack.pop()
            heading_stack.append((block.heading_level, block.heading_text))
            pending_path = _section_path(heading_stack)
            continue

        if pending_start is None:
            pending_start = block.start
            pending_path = _section_path(heading_stack)
            pending_end = block.end
        elif block.end - pending_start > MAX_CHARS:
            flush()
            pending_start = block.start
            pending_path = _section_path(heading_stack)
            pending_end = block.end
        else:
            pending_end = block.end

        if pending_end - pending_start >= TARGET_CHARS:
            flush()

    flush()
    return _merge_undersized(source, chunks)


def _merge_undersized(source: str, chunks: list[Chunk]) -> list[Chunk]:
    """Absorb sub-``MIN_CHARS`` fragments into the preceding chunk.

    Section boundaries and stray one-line blocks produce fragments too small to retrieve
    meaningfully -- a two-character chunk is pure index noise and can win a lexical match on
    a single token. Merging *extends the previous chunk's end offset* and re-slices, so the
    result still indexes the source exactly; nothing is concatenated and no text is dropped.
    A fragment that cannot be merged (no predecessor, different section, would breach
    ``MAX_CHARS``) is kept rather than discarded, because dropping source text silently is
    worse than indexing a small chunk.
    """
    merged: list[Chunk] = []
    for chunk in chunks:
        if len(chunk.text.strip()) >= MIN_CHARS or not merged:
            merged.append(chunk)
            continue

        previous = merged[-1]
        can_merge = (
            previous.section_path == chunk.section_path
            and chunk.char_end > previous.char_end
            and chunk.char_end - previous.char_start <= MAX_CHARS
        )
        if not can_merge:
            merged.append(chunk)
            continue

        merged[-1] = previous.model_copy(
            update={
                "char_end": chunk.char_end,
                "text": source[previous.char_start : chunk.char_end],
            }
        )

    return [c.model_copy(update={"ordinal": i}) for i, c in enumerate(merged)]


def verify_chunks(source: str, chunks: list[Chunk]) -> list[str]:
    """Re-check the offset invariant. Returns human-readable violations (empty == clean)."""
    problems: list[str] = []
    for chunk in chunks:
        if not chunk.verify_against(source):
            problems.append(
                f"chunk {chunk.ordinal} [{chunk.char_start}:{chunk.char_end}] "
                f"does not match source"
            )
    return problems
