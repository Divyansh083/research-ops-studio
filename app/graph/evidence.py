"""Helpers shared by the summariser and synthesiser for preparing evidence."""
from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit, urlunsplit

# Generated code may print up to the sandbox's 1 MB output limit; prompts get a
# bounded slice (Groq's free tier allows 8k tokens a minute).
MAX_CODE_OUTPUT_CHARS = 3000
MAX_CODE_SOURCE_CHARS = 2500


def _normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def unique_search_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repeated web results.

    Parallel web-search subtasks often return the same page; each copy used
    to be fed to the LLM and cited again.
    """
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for result in results:
        key = _normalize_url(str(result.get("url") or "")) or str(result.get("title") or "")
        if key in seen:
            continue
        seen.add(key)
        unique.append(result)
    return unique


def unique_rag_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repeated document chunks (same source and text).

    Several RAG subtasks retrieve the same top chunks, and re-ingesting a
    folder used to store every chunk again.
    """
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for result in results:
        key = (
            str(result.get("source") or ""),
            " ".join(str(result.get("content") or "").split()),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(result)
    return unique


def clip(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [{len(text) - limit} more characters truncated]"


def fit_sections(sections: dict[str, str], max_chars: int | None) -> dict[str, str]:
    """Clip the longest sections until all of them together fit in *max_chars*.

    Short sections stay whole; the long ones share what is left equally. Used to
    keep prompts under the LLM's per-request token limit.
    """
    if max_chars is None or sum(len(v) for v in sections.values()) <= max_chars:
        return dict(sections)
    remaining = max(max_chars, 0)
    caps: dict[str, int] = {}
    pending = sorted(sections, key=lambda k: len(sections[k]))
    while pending:
        share = remaining // len(pending)
        key = pending[0]
        if len(sections[key]) <= share:
            caps[key] = len(sections[key])
            remaining -= caps[key]
            pending.pop(0)
            continue
        for key in pending:
            caps[key] = share
        break
    # Leave room for the truncation note clip() appends.
    return {k: clip(v, max(caps[k] - 60, 0)) if len(v) > caps[k] else v for k, v in sections.items()}
