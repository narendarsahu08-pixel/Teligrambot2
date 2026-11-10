"""Tavily web-search client.

Tavily's free "Researcher" plan gives 1,000 credits per month without a card; a basic search
costs 1 credit. This client is blocking (``requests``): call it with ``asyncio.to_thread``.

Rules enforced here:
* Only real results returned by Tavily are ever passed on; nothing is invented or filled in.
* Only http(s) URLs are kept.
* Errors become ``SearchError`` with a message that is safe to show to users. The API key is never
  logged or included in any message.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
TOPICS = ("general", "news", "finance")
TIME_RANGES = ("day", "week", "month", "year")

MSG_NOT_CONFIGURED = "Web search isn't configured."
MSG_UNAVAILABLE = "The web search service is not responding right now."
MSG_BUSY = "The web search service is busy right now."
MSG_QUOTA = "The free web-search quota for this bot has been used up for now."

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class SearchError(Exception):
    """A failed search. ``user_message`` is safe to show; ``kind`` is for logic and tests."""

    def __init__(self, kind: str, user_message: str):
        super().__init__(user_message)
        self.kind = kind
        self.user_message = user_message


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    published: Optional[str] = None
    score: float = 0.0


def clean_text(value: object, limit: int) -> str:
    text = _CONTROL_CHARS.sub(" ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _normalize_url(url: str) -> str:
    return url.split("#", 1)[0].rstrip("/").lower()


def parse_results(data: object, max_results: int) -> List[SearchResult]:
    """Turn a Tavily response body into SearchResult objects (drops malformed/duplicate rows)."""
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise SearchError("unavailable", MSG_UNAVAILABLE)
    results: List[SearchResult] = []
    seen = set()
    for item in data["results"]:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            continue
        key = _normalize_url(url)
        if key in seen:
            continue
        title = clean_text(item.get("title"), 200)
        snippet = clean_text(item.get("content"), 1200)
        if not title and not snippet:
            continue
        seen.add(key)
        published = item.get("published_date")
        try:
            score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        results.append(
            SearchResult(
                title=title or parsed.netloc,
                url=url,
                snippet=snippet,
                published=clean_text(published, 60) if published else None,
                score=score,
            )
        )
        if len(results) >= max_results:
            break
    return results


def _detail(response: "requests.Response") -> str:
    try:
        body = response.json()
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, dict):
            return clean_text(detail.get("error"), 300)
    except ValueError:
        pass
    return ""


def search(
    api_key: Optional[str],
    query: str,
    *,
    topic: str = "general",
    time_range: Optional[str] = None,
    max_results: int = 5,
    timeout: float = 20.0,
    attempts: int = 2,
    sleep=time.sleep,
) -> List[SearchResult]:
    """Run one basic Tavily search (1 credit). Raises SearchError on failure."""
    if not api_key:
        raise SearchError("auth", MSG_NOT_CONFIGURED)
    payload = {
        "query": clean_text(query, 400),
        "search_depth": "basic",
        "topic": topic if topic in TOPICS else "general",
        "max_results": max(1, min(int(max_results), 10)),
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
        "include_published_date": True,
    }
    if time_range in TIME_RANGES:
        payload["time_range"] = time_range

    for attempt in range(attempts):
        last_attempt = attempt == attempts - 1
        try:
            response = requests.post(
                TAVILY_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            logger.warning("Tavily request failed (%s), attempt %d/%d", type(exc).__name__, attempt + 1, attempts)
            if last_attempt:
                raise SearchError("unavailable", MSG_UNAVAILABLE) from None
            sleep(1.0 * (2 ** attempt))
            continue

        status = response.status_code
        if status == 200:
            try:
                data = response.json()
            except ValueError:
                logger.error("Tavily returned a non-JSON body")
                raise SearchError("unavailable", MSG_UNAVAILABLE) from None
            return parse_results(data, payload["max_results"])
        if status >= 500:
            logger.warning("Tavily server error HTTP %d, attempt %d/%d", status, attempt + 1, attempts)
            if last_attempt:
                raise SearchError("unavailable", MSG_UNAVAILABLE)
            sleep(1.0 * (2 ** attempt))
            continue
        if status == 401:
            logger.error("Tavily rejected the API key (HTTP 401). Check TAVILY_API_KEY.")
            raise SearchError("auth", MSG_UNAVAILABLE)
        if status in (432, 433):
            logger.error("Tavily plan limit reached (HTTP %d): %s", status, _detail(response))
            raise SearchError("quota", MSG_QUOTA)
        if status == 429:
            logger.warning("Tavily rate limit hit (HTTP 429)")
            raise SearchError("rate", MSG_BUSY)
        logger.error("Tavily error HTTP %d: %s", status, _detail(response))
        raise SearchError("bad_request", MSG_UNAVAILABLE)
    raise SearchError("unavailable", MSG_UNAVAILABLE)  # pragma: no cover
