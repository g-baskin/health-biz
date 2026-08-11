"""LLM boundary.

Two implementations behind one protocol, for the same reason the embedder has two: the
verification gate is the riskiest component in this system, so it has to be testable without
a network call or a funded key.

``ExtractiveClient`` is not a mock. It performs the real task -- selecting relevant verbatim
spans and judging entailment -- using deterministic lexical methods instead of generation.
That makes it a genuine baseline: it is incapable of fabricating a quote, so any span-match
failure under it indicates a bug in *our* offset handling rather than model hallucination.
That separation is exactly what you want when testing a gate.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from typing import Any, Protocol, runtime_checkable

from regintel.config import get_settings
from regintel.embeddings import tokenize
from regintel.http import build_client, request_with_retry

logger = logging.getLogger(__name__)

STOPWORDS = frozenset([
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "what", "which", "when",
    "how", "does", "do", "this", "these", "those", "such", "shall", "may",
    "must", "not", "any", "all", "under", "over", "per", "we", "our",
    "you", "your", "they", "their", "he", "she",
])


@runtime_checkable
class LLMClient(Protocol):
    @property
    def is_generative(self) -> bool: ...

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]: ...

    def entails(self, quote: str, claim: str) -> tuple[bool, str]: ...


def content_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


class ExtractiveClient:
    """Deterministic, offline. Selects spans and judges entailment lexically."""

    @property
    def is_generative(self) -> bool:
        return False

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError(
            "ExtractiveClient does not generate text. Callers must provide a deterministic "
            "path, or set REGINTEL_LLM_PROVIDER=openai."
        )

    def entails(self, quote: str, claim: str) -> tuple[bool, str]:
        """Approximate entailment as claim-term coverage by the quote.

        Deliberately conservative and deliberately crude. Its job in the offline path is to
        catch the gross case -- a claim asserting things the quote never mentions -- not to
        do natural language inference. The generative client handles the subtle cases; this
        one must never *pretend* to.
        """
        claim_terms = content_terms(claim)
        if not claim_terms:
            return False, "claim contains no content terms"
        quote_terms = content_terms(quote)
        covered = claim_terms & quote_terms
        coverage = len(covered) / len(claim_terms)
        missing = sorted(claim_terms - quote_terms)[:6]
        if coverage >= 0.75:
            return True, f"lexical coverage {coverage:.0%}"
        return False, f"lexical coverage {coverage:.0%}; quote omits {missing}"


class OpenAIClient:
    """OpenAI-compatible chat completions with strict JSON schema output."""

    def __init__(self, model: str, api_key: str, base_url: str) -> None:
        if not api_key:
            raise ValueError("REGINTEL_LLM_PROVIDER=openai requires REGINTEL_OPENAI_API_KEY")
        self._model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    @property
    def is_generative(self) -> bool:
        return True

    def _chat(self, system: str, user: str, response_format: dict[str, Any]) -> str:
        with build_client() as client:
            client.headers["Authorization"] = f"Bearer {self._api_key}"
            response = request_with_retry(
                client,
                "POST",
                f"{self._base_url}/chat/completions",
                json={
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "response_format": response_format,
                    "temperature": 0,
                },
            )
        payload = response.json()
        return payload["choices"][0]["message"]["content"]

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        raw = self._chat(
            system,
            user,
            {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": schema},
            },
        )
        return json.loads(raw)

    def entails(self, quote: str, claim: str) -> tuple[bool, str]:
        schema = {
            "type": "object",
            "properties": {
                "entails": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["entails", "reason"],
            "additionalProperties": False,
        }
        result = self.complete_json(
            system=(
                "You check whether a quotation from a regulatory document supports a claim. "
                "Answer entails=true ONLY if the quote alone establishes the claim. "
                "If the claim adds any number, date, scope, or conclusion not present in the "
                "quote, answer false. Do not use outside knowledge."
            ),
            user=f"QUOTE:\n{quote}\n\nCLAIM:\n{claim}",
            schema=schema,
        )
        return bool(result.get("entails")), str(result.get("reason", ""))


def build_llm() -> LLMClient:
    settings = get_settings()
    provider = settings.llm_provider.lower()
    if provider == "openai":
        return OpenAIClient(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
    if provider == "extractive":
        return ExtractiveClient()
    raise ValueError(f"unknown LLM provider {settings.llm_provider!r}")


# --- shared lexical scoring (used by the extractive path) --------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\u00a7\"'])")


def sentence_spans(text: str, offset: int = 0) -> list[tuple[int, int]]:
    """Sentence boundaries as absolute offset pairs, so callers can slice the source."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT.finditer(text):
        spans.append((offset + cursor, offset + match.start()))
        cursor = match.end()
    if cursor < len(text):
        spans.append((offset + cursor, offset + len(text)))
    return [(s, e) for s, e in spans if e > s]


def idf_weights(documents: list[str]) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for doc in documents:
        counts.update(content_terms(doc))
    total = max(len(documents), 1)
    return {term: math.log(1 + total / (1 + n)) for term, n in counts.items()}


def score_against_query(text: str, query_terms: set[str], weights: dict[str, float]) -> float:
    terms = content_terms(text)
    if not terms:
        return 0.0
    overlap = terms & query_terms
    return sum(weights.get(t, 1.0) for t in overlap)
