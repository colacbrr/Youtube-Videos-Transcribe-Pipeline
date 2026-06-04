"""Text normalization helpers shared across the pipeline."""

from __future__ import annotations

import re
from typing import Callable, Optional

try:
    from unidecode import unidecode
except ImportError:  # pragma: no cover - optional dependency
    unidecode = None

DEFAULT_WHITESPACE_RE = re.compile(r"\s+")


def _strip_accents(text: str) -> str:
    if unidecode is None:
        return text
    try:
        return unidecode(text)
    except Exception:
        return text


def normalize_text(
    text: str,
    *,
    lower: bool = True,
    strip_accents: bool = False,
    collapse_whitespace: bool = True,
    custom_clean: Optional[Callable[[str], str]] = None,
) -> str:
    """Return a lightly normalized representation of the transcript text."""
    if text is None:
        text = ""
    text = text.strip()
    if lower:
        text = text.lower()
    if strip_accents:
        text = _strip_accents(text)
    if collapse_whitespace:
        text = DEFAULT_WHITESPACE_RE.sub(" ", text)
    if custom_clean:
        text = custom_clean(text)
    return text
