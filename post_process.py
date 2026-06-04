#!/usr/bin/env python3
"""Normalize raw transcript exports into the standard dataset schema."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from src.yt_pipeline import paths
from src.yt_pipeline.logging_utils import setup_logger
from src.yt_pipeline.normalization import normalize_text
from src.yt_pipeline.youtube import extract_video_id


DEFAULT_COLUMNS = [
    "video_id",
    "url",
    "video_title",
    "language",
    "is_generated",
    "text_full",
    "text_full_norm",
    "n_segments",
    "total_dur_sec",
]


def normalize_dataframe(df: pd.DataFrame, *, lower: bool = True) -> pd.DataFrame:
    df = df.copy()
    df["video_id"] = df.apply(
        lambda row: row["video_id"] if isinstance(row["video_id"], str) and row["video_id"].strip()
        else extract_video_id(row.get("url", "")) or "",
        axis=1,
    )
    df["text_full"] = df["text_full"].fillna("").astype(str)
    df["text_full_norm"] = df["text_full"].map(lambda s: normalize_text(s, lower=lower, strip_accents=False))
    for col in ["video_title", "language", "is_generated", "n_segments", "total_dur_sec"]:
        if col not in df.columns:
            df[col] = None
    ordered = df[DEFAULT_COLUMNS]
    return ordered


def load_raw_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except Exception:
        df = pd.read_csv(path, encoding_errors="ignore")
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"video_id", "url", "text_full"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    return df


def run(input_csv: Path, output_csv: Path, *, lower: bool = True) -> None:
    logger = setup_logger("post_process")
    paths.ensure_directories()
    logger.info("Normalizing %s -> %s", input_csv, output_csv)
    df = load_raw_csv(input_csv)
    normalized = normalize_dataframe(df, lower=lower)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_csv, index=False)
    logger.info("Wrote %s rows=%d cols=%d", output_csv, normalized.shape[0], normalized.shape[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize raw transcripts into canonical schema.")
    parser.add_argument("--input", type=Path, default=paths.RAW_TRANSCRIPTS, help="Raw transcripts CSV from scraper.")
    parser.add_argument("--output", type=Path, default=paths.NORMALIZED_TRANSCRIPTS, help="Destination CSV path.")
    parser.add_argument("--no-lower", action="store_true", help="Disable lower-casing when normalizing text.")
    return parser.parse_args()


def main():
    args = parse_args()
    run(args.input, args.output, lower=not args.no_lower)


if __name__ == "__main__":
    main()
