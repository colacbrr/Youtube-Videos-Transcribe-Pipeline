"""YouTube-specific helpers."""

from __future__ import annotations

import re
from typing import Optional

YOUTUBE_ID_PATTERNS = [
    r"youtu\.be/([A-Za-z0-9_-]{8,})",
    r"[?&]v=([A-Za-z0-9_-]{8,})",
    r"/shorts/([A-Za-z0-9_-]{8,})",
]


def extract_video_id(url: str) -> Optional[str]:
    for pattern in YOUTUBE_ID_PATTERNS:
        match = re.search(pattern, url or "")
        if match:
            return match.group(1)
    return None
