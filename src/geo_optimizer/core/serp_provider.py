"""
SerpBase Google SERP provider — optional, opt-in source for `geo citations`
(#527).

`geo citations` observes what AI answer engines actually say by asking them
questions as an LLM. Google AI Overviews can't be observed that way — it's a
SERP feature, not a model you can prompt — so this queries the real SERP via
serpbase.dev (https://serpbase.dev/docs) instead: organic results plus an
`ai_overview` block whenever Google renders one for the query.

Bring-your-own-key, pay-as-you-go (100 free searches, then $0.30/1k) — opt-in
only via `--provider serpbase` / SERPBASE_API_KEY, never part of the default
auto-detection chain in `citations.resolve_provider()`. Kept in its own
module so the default LLM citation path never imports it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

SERPBASE_API_URL = "https://api.serpbase.dev/google/search"
_SERPBASE_TIMEOUT = 30

# serpbase's free tier is 100 searches total; a small fixed delay between
# consecutive calls keeps a multi-query citation run from bursting through
# it. Not a full backoff/retry strategy — just enough spacing for the
# request volumes `geo citations` actually makes (a handful of queries per
# run), per the rate-limiting guard requested in #527.
_SERPBASE_RATE_LIMIT_DELAY = 1.0

# serpbase's docs (as of this writing) confirm ai_overview *can* appear
# ("...ai_overview... when those modules appear in the SERP") but do not
# publish its internal field schema. Live testing against ~20 queries found
# it near-never populated, so this parses defensively across the plausible
# key names rather than asserting one shape — the organic-results check
# still runs unaffected if none match (#527, see the issue's own findings).
_AI_OVERVIEW_TEXT_KEYS = ("text", "content", "summary", "answer")
_AI_OVERVIEW_SOURCES_KEYS = ("sources", "references", "citations", "links", "source_links")
_SOURCE_URL_KEYS = ("url", "link", "href")


@dataclass
class SerpResult:
    """One organic result from a serpbase.dev Google search."""

    title: str = ""
    url: str = ""
    snippet: str = ""


@dataclass
class SerpResponse:
    """Response from a serpbase.dev Google search: organic results, plus an
    optional AI Overview when Google renders one for the query."""

    organic: list[SerpResult] = field(default_factory=list)
    ai_overview_present: bool = False
    ai_overview_text: str = ""
    ai_overview_sources: list[str] = field(default_factory=list)  # URLs cited inside the AI Overview
    error: str | None = None


def _extract_ai_overview(block: dict) -> tuple[str, list[str]]:
    """Best-effort parse of the undocumented ai_overview shape.

    Returns (text, source_urls) — either can be empty if none of the
    plausible keys are present. Never raises on an unexpected shape.
    """
    text = ""
    for key in _AI_OVERVIEW_TEXT_KEYS:
        value = block.get(key)
        if isinstance(value, str) and value:
            text = value
            break

    sources: list[str] = []
    for key in _AI_OVERVIEW_SOURCES_KEYS:
        items = block.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str):
                    sources.append(item)
                elif isinstance(item, dict):
                    for url_key in _SOURCE_URL_KEYS:
                        if item.get(url_key):
                            sources.append(item[url_key])
                            break
            break

    return text, sources


_last_call_at = 0.0


def _rate_limit() -> None:
    global _last_call_at
    elapsed = time.monotonic() - _last_call_at
    if elapsed < _SERPBASE_RATE_LIMIT_DELAY:
        time.sleep(_SERPBASE_RATE_LIMIT_DELAY - elapsed)
    _last_call_at = time.monotonic()


def query_serpbase(query: str, *, api_key: str, hl: str = "en", gl: str = "us") -> SerpResponse:
    """Run a Google search via serpbase.dev.

    Args:
        query: Search query text.
        api_key: serpbase.dev API key (SERPBASE_API_KEY).
        hl: Language code (default "en").
        gl: Country code (default "us").

    Returns:
        SerpResponse with organic results and, when present, the AI Overview.
    """
    import requests

    _rate_limit()
    try:
        resp = requests.post(
            SERPBASE_API_URL,
            headers={"X-API-Key": api_key, "Content-Type": "application/json"},
            json={"q": query, "hl": hl, "gl": gl},
            timeout=_SERPBASE_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("serpbase query failed: %s: %s", type(exc).__name__, exc)
        return SerpResponse(error=f"{type(exc).__name__}: {exc}")

    # Documented organic shape: rank, title, link (primary URL), url
    # (canonical), snippet, display_url — link is preferred over url since
    # it's the field the docs mark required.
    organic = [
        SerpResult(
            title=r.get("title", ""),
            url=r.get("link") or r.get("url", ""),
            snippet=r.get("snippet", ""),
        )
        for r in (data.get("organic") or [])
        if isinstance(r, dict)
    ]

    ai_overview = data.get("ai_overview")
    if isinstance(ai_overview, dict):
        text, sources = _extract_ai_overview(ai_overview)
        return SerpResponse(
            organic=organic, ai_overview_present=True, ai_overview_text=text, ai_overview_sources=sources
        )

    return SerpResponse(organic=organic)


ASKCRAWL_API_URL = "https://api.askcrawl.com/v1"
_ASKCRAWL_TIMEOUT = 60
# Google can load an AI Overview after the rest of the page, so the service runs each search as a job.
_ASKCRAWL_MAX_WAIT = 300
# The full tier ($0.0047 a search) returns organic results next to the Overview. This cap refuses anything dearer.
_ASKCRAWL_MAX_PRICE = "0.005"


def query_askcrawl(query: str, *, api_key: str, hl: str = "en", gl: str = "us") -> SerpResponse:
    """Run a Google search via askcrawl.com and read its AI Overview and organic results.

    Args:
        query: Search query text.
        api_key: AskCrawl API key (ASKCRAWL_API_KEY).
        hl: Accepted for parity with query_serpbase; the service uses the country's main language.
        gl: Country code (default "us").

    Returns:
        SerpResponse. ``ai_overview_present`` is False when Google showed no Overview, which the
        service reports as its own status (``no_answer``), separate from a failed capture.
    """
    import requests

    headers = {"Authorization": f"Bearer {api_key}"}
    body = {
        "prompts": [query],
        "engines": ["google.ai_overview"],
        "samples": 1,
        "country": gl.upper(),
        "tier": "full",
        "wait": 50,
    }
    try:
        resp = requests.post(
            f"{ASKCRAWL_API_URL}/answers",
            headers={**headers, "X-Max-Price": _ASKCRAWL_MAX_PRICE},
            json=body,
            timeout=_ASKCRAWL_TIMEOUT,
        )
        resp.raise_for_status()
        job = resp.json()["data"]["item"]
        deadline = time.monotonic() + _ASKCRAWL_MAX_WAIT
        while job.get("counts", {}).get("pending"):
            if time.monotonic() > deadline:
                return SerpResponse(error=f"TimeoutError: job {job['id']} is still running")
            time.sleep(job.get("retry_after_seconds") or 5)
            resp = requests.get(f"{ASKCRAWL_API_URL}/jobs/{job['id']}", headers=headers, timeout=_ASKCRAWL_TIMEOUT)
            resp.raise_for_status()
            job = resp.json()["data"]["item"]
        resp = requests.get(
            f"{ASKCRAWL_API_URL}/answers", headers=headers, params={"job_id": job["id"]}, timeout=_ASKCRAWL_TIMEOUT
        )
        resp.raise_for_status()
        answer = resp.json()["data"]["items"][0]
    except Exception as exc:
        logger.warning("askcrawl query failed: %s: %s", type(exc).__name__, exc)
        return SerpResponse(error=f"{type(exc).__name__}: {exc}")

    if answer["status"] not in ("answered", "no_answer"):
        return SerpResponse(error=f"askcrawl: {answer['status']} ({answer.get('failure_reason')})")

    organic = [
        SerpResult(title=r.get("title") or "", url=r.get("url") or "", snippet=r.get("snippet") or "")
        for r in (answer.get("search_page") or {}).get("results") or []
    ]
    # ``cited`` is False for a page the search only found; None means Google did not show which.
    sources = [c["url"] for c in answer.get("citations") or [] if c.get("url") and c.get("cited") is not False]
    return SerpResponse(
        organic=organic,
        ai_overview_present=answer["status"] == "answered",
        ai_overview_text=answer.get("text") or "",
        ai_overview_sources=sources,
    )
