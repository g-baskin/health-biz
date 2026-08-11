"""Shared HTTP client with retry semantics the upstream APIs actually ask for.

The Federal Register's own guidance for automated clients is explicit: use the API rather
than crawling, and respect 429 responses and ``Retry-After`` headers. Honouring the header
(rather than blind exponential backoff) is the difference between a well-behaved client and
one that gets blocked.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any

import httpx

from regintel.config import get_settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

USER_AGENT = "regintel/0.1 (regulatory research; +https://github.com/regintel)"


class UpstreamError(RuntimeError):
    """A source API failed in a way retrying will not fix."""


def _sleep_for(response: httpx.Response | None, attempt: int) -> float:
    """Prefer the server's own instruction; fall back to jittered exponential backoff."""
    if response is not None:
        header = response.headers.get("retry-after")
        if header:
            try:
                return min(float(header), 120.0)
            except ValueError:
                pass
    return min(2.0**attempt, 60.0) + random.uniform(0, 0.5)


def build_client() -> httpx.Client:
    settings = get_settings()
    return httpx.Client(
        timeout=settings.http_timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
    )


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
) -> httpx.Response:
    settings = get_settings()
    last_exc: Exception | None = None

    for attempt in range(settings.max_retries):
        response: httpx.Response | None = None
        try:
            response = client.request(method, url, params=params, json=json)
            if response.status_code in RETRYABLE_STATUS:
                delay = _sleep_for(response, attempt)
                logger.warning(
                    "%s %s -> %s; retrying in %.1fs (attempt %d/%d)",
                    method,
                    url,
                    response.status_code,
                    delay,
                    attempt + 1,
                    settings.max_retries,
                )
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            # Non-retryable 4xx: a bad request will stay bad.
            raise UpstreamError(f"{method} {url} failed: {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            last_exc = exc
            delay = _sleep_for(None, attempt)
            logger.warning("%s %s raised %s; retrying in %.1fs", method, url, exc, delay)
            time.sleep(delay)

    raise UpstreamError(
        f"{method} {url} failed after {settings.max_retries} attempts"
    ) from last_exc


def get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> Any:
    return request_with_retry(client, "GET", url, params=params).json()


def get_text(client: httpx.Client, url: str) -> str:
    return request_with_retry(client, "GET", url).text
