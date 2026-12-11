from __future__ import annotations

import time
from urllib.parse import urlsplit

from langchain_core.tools import Tool

from app.core.config import settings

try:
    from ddgs import DDGS as SEARCH_CLIENT
except ImportError:  # pragma: no cover - fallback for older installs
    from duckduckgo_search import DDGS as SEARCH_CLIENT


# Tried in order until one returns usable links. "auto" lets the library choose
# and usually lands on Brave, which hides page addresses behind redirect paths
# ("/go/v1/..."); those became dead links in every report's Sources. Engines
# that give the real address go first, "auto" is the backup for its snippets.
SEARCH_BACKENDS = ("yahoo,startpage,mojeek,duckduckgo", "auto")
# Engines often answer "no results" once and normally a moment later.
EMPTY_RETRY_DELAY = 2.0


def _is_web_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in {"http", "https"} and "." in parts.netloc


def _normalize(items: list[dict]) -> list[dict[str, str]]:
    results = []
    for item in items:
        url = str(item.get("href") or "").strip()
        results.append(
            {
                "title": str(item.get("title") or ""),
                "snippet": str(item.get("body") or ""),
                # Better no link than one that leads nowhere.
                "url": url if _is_web_url(url) else "",
            }
        )
    return results


def duckduckgo_search(query: str) -> list[dict[str, str]]:
    """Search the web and return title, snippet and url for each result."""
    if not query.strip():
        return []

    results = _search_once(query)
    if not results or results[0]["title"] == "Search error":
        time.sleep(EMPTY_RETRY_DELAY)
        results = _search_once(query)
    return results


def _search_once(query: str) -> list[dict[str, str]]:
    without_links: list[dict[str, str]] = []
    last_error: Exception | None = None
    answered = False
    for backend in SEARCH_BACKENDS:
        try:
            time.sleep(0.5)
            with SEARCH_CLIENT() as ddgs:
                results = _normalize(
                    list(
                        ddgs.text(
                            query,
                            max_results=settings.max_search_results,
                            safesearch="moderate",
                            backend=backend,
                        )
                    )
                )
            answered = True
        except Exception as exc:
            last_error = exc
            continue
        linked = [result for result in results if result["url"]]
        if linked:
            return linked
        without_links = without_links or results

    if without_links or answered:
        return without_links
    return [{"title": "Search error", "snippet": str(last_error), "url": ""}]


search_tool = Tool(
    name="web_search",
    description="Search the web for current information on a topic. Input: search query string.",
    func=duckduckgo_search,
)
