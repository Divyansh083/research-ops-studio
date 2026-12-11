"""Keyword matching for the routing heuristics."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable


@lru_cache(maxsize=512)
def _marker_pattern(marker: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(marker) + r"(?:s|es)?(?![a-z0-9])")


def has_marker(text: str, markers: Iterable[str]) -> bool:
    """True when *text* (lower-case) contains a marker as a whole word or phrase.

    A plural "s"/"es" is allowed. Plain substring checks fired on "generated"
    (generate), "brunch" (run), "stable" (table) and "upgrade" (grade).
    """
    return any(_marker_pattern(marker).search(text) for marker in markers)


_LATEX_SYMBOLS = {
    "times": "×", "cdot": "·", "div": "÷", "approx": "≈", "leq": "≤", "le": "≤", "geq": "≥",
    "ge": "≥", "neq": "≠", "pm": "±", "sum": "Σ", "rightarrow": "→", "to": "→", "infty": "∞",
    "ldots": "...", "dots": "...", "quad": " ", "left": "", "right": "",
}


def plain_math(markdown: str) -> str:
    r"""Turn LaTeX the report viewer would show raw (``10{,}000 \times 1.07``) into text.

    Code blocks and inline code are left alone.
    """
    parts = re.split(r"(```.*?(?:```|\Z)|`[^`\n]*`)", markdown, flags=re.DOTALL)
    for index in range(0, len(parts), 2):
        text = parts[index]
        if "\\" not in text and "{,}" not in text:
            continue
        text = text.replace("{,}", ",")
        text = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1) / (\2)", text)
        text = re.sub(
            r"\\(" + "|".join(sorted(_LATEX_SYMBOLS, key=len, reverse=True)) + r")(?![A-Za-z])",
            lambda match: _LATEX_SYMBOLS[match.group(1)],
            text,
        )
        text = re.sub(r"\\[()\[\],;!]|(?<!\\)\$\$", "", text)
        parts[index] = text
    return "".join(parts)
