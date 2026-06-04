"""Core utilities for the YouTube transcript pipeline."""

from . import paths  # re-export for convenience
from .normalization import normalize_text

__all__ = ["paths", "normalize_text"]
