"""Embedding providers.

Two implementations behind one protocol. The default is deliberately the offline one: if a
pipeline can only run with a funded API key, its verification gate cannot be regression
tested in CI, and an untested gate is the component you least want untested.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable

from regintel.config import get_settings
from regintel.http import build_client, request_with_retry

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens, keeping dotted forms like ``422.119`` intact.

    Preserving the dots matters: ``422.119`` and ``422`` are different regulatory sections,
    and splitting them makes citation-shaped queries collide with unrelated text.
    """
    return [m.group(0).lower() for m in _TOKEN.finditer(text)]


@runtime_checkable
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic hashed bag-of-words projection -- the offline default.

    Honest about what it is: this captures lexical overlap, not meaning. Paraphrase recall
    is poor. It exists so the full pipeline runs, is reproducible, and is testable with no
    key and no network, while the BM25 arm of hybrid retrieval carries most of the real
    recall on this corpus anyway (regulatory queries are citation- and term-heavy).

    Uses the signed hashing trick with sublinear term-frequency weighting, then L2
    normalizes so cosine distance behaves.
    """

    def __init__(self, dim: int) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self._dim
        counts = Counter(tokenize(text))
        if not counts:
            # A zero vector has undefined cosine distance; a fixed unit vector keeps the
            # index well-defined for empty or symbol-only chunks.
            vector[0] = 1.0
            return vector

        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            position = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[position] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]


class OpenAIEmbedder:
    """OpenAI-compatible embeddings endpoint (works against any compatible base URL)."""

    MAX_BATCH = 96

    def __init__(self, model: str, dim: int, api_key: str, base_url: str) -> None:
        if not api_key:
            raise ValueError(
                "REGINTEL_EMBEDDING_PROVIDER=openai requires REGINTEL_OPENAI_API_KEY"
            )
        self._model = model
        self._dim = dim
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with build_client() as client:
            client.headers["Authorization"] = f"Bearer {self._api_key}"
            for start in range(0, len(texts), self.MAX_BATCH):
                batch = texts[start : start + self.MAX_BATCH]
                response = request_with_retry(
                    client,
                    "POST",
                    f"{self._base_url}/embeddings",
                    json={"model": self._model, "input": batch, "dimensions": self._dim},
                )
                payload = response.json()
                ordered = sorted(payload["data"], key=lambda d: d["index"])
                vectors.extend(item["embedding"] for item in ordered)
        return vectors


def build_embedder() -> Embedder:
    settings = get_settings()
    provider = settings.embedding_provider.lower()
    if provider == "openai":
        return OpenAIEmbedder(
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
    if provider == "hashing":
        return HashingEmbedder(dim=settings.embedding_dim)
    raise ValueError(f"unknown embedding provider {settings.embedding_provider!r}")
