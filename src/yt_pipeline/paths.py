"""Common filesystem locations used across the pipeline."""

from __future__ import annotations

from pathlib import Path

# Resolve repository root relative to this file. parents[2] == project root (../.. from src/yt_pipeline)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data"
INPUT_DIR = DATA_ROOT / "input"
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"

RAW_INPUT_LINKS = INPUT_DIR / "input_links.csv"
RAW_TRANSCRIPTS = RAW_DIR / "transcripts_raw.csv"
NORMALIZED_TRANSCRIPTS = RAW_DIR / "transcripts_normalized.csv"
COMBINED_TRANSCRIPTS = RAW_DIR / "transcripts_combined.csv"

LABELS_FILE = PROCESSED_DIR / "labeled_transcripts.csv"
LABELED_DATASET = PROCESSED_DIR / "labeled_transcripts.csv"
UNLABELED_EXPORT = PROCESSED_DIR / "unlabeled_transcripts.csv"

LOG_DIR = PROJECT_ROOT / "logs"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"


def ensure_directories() -> None:
    """Create standard directories if they do not exist."""
    for path in (
        DATA_ROOT,
        INPUT_DIR,
        RAW_DIR,
        PROCESSED_DIR,
        LOG_DIR,
        ARTIFACT_DIR,
        REPORT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
