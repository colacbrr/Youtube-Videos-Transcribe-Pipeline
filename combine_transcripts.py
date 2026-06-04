#!/usr/bin/env python3
"""Combine multiple transcript CSVs into a deduplicated master file and refresh labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from src.yt_pipeline import paths
from src.yt_pipeline.logging_utils import setup_logger
from src.yt_pipeline.normalization import normalize_text
from src.yt_pipeline.youtube import extract_video_id


logger = setup_logger("combine_transcripts")


def normalize_schema(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"video_id", "url", "text_full"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_name} missing required columns: {missing}")

    df["video_id"] = df.apply(
        lambda row: (
            str(row["video_id"]).strip()
            if isinstance(row["video_id"], str) and str(row["video_id"]).strip()
            else extract_video_id(row.get("url", "")) or ""
        ),
        axis=1,
    )
    df["text_full"] = df["text_full"].fillna("").astype(str)
    if "text_full_norm" in df.columns:
        df["text_full_norm"] = df["text_full_norm"].fillna("").astype(str)
    else:
        df["text_full_norm"] = df["text_full"].map(lambda s: normalize_text(s, lower=True, strip_accents=False))

    for col in ["video_title", "language", "is_generated", "n_segments", "total_dur_sec"]:
        if col not in df.columns:
            df[col] = None

    df["source_file"] = source_name
    expected_cols = [
        "video_id",
        "url",
        "video_title",
        "language",
        "is_generated",
        "text_full",
        "text_full_norm",
        "n_segments",
        "total_dur_sec",
        "source_file",
    ]

    return df[expected_cols]


def read_transcripts(paths_iter: Iterable[Path]) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for csv_path in paths_iter:
        try:
            df = pd.read_csv(csv_path, encoding="utf-8")
        except Exception:
            df = pd.read_csv(csv_path, encoding_errors="ignore")
        frames.append(normalize_schema(df, csv_path.name))
    return frames


def combine(input_dir: Path, pattern: str, combined_out: Path) -> None:
    combined_out.parent.mkdir(parents=True, exist_ok=True)
    csv_paths = sorted(input_dir.glob(pattern))
    if not csv_paths:
        logger.error("No files matching %s in %s", pattern, input_dir)
        sys.exit(1)

    logger.info("Combining %d transcript files.", len(csv_paths))
    frames = read_transcripts(csv_paths)
    combined = pd.concat(frames, ignore_index=True)

    combined["text_len"] = combined["text_full"].str.len()
    combined.sort_values(["video_id", "text_len"], ascending=[True, False], inplace=True)
    final_df = combined.drop_duplicates(subset="video_id", keep="first").drop(columns=["text_len"])

    final_df.to_csv(combined_out, index=False)
    logger.info("Wrote %s rows=%d cols=%d", combined_out, final_df.shape[0], final_df.shape[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine transcripts into a deduplicated master file.")
    parser.add_argument("--input-dir", type=Path, default=paths.RAW_DIR, help="Directory containing transcript CSV files.")
    parser.add_argument("--pattern", default="transcripts_normalized*.csv", help="Glob pattern for input transcripts.")
    parser.add_argument("--output", type=Path, default=paths.COMBINED_TRANSCRIPTS, help="Combined transcripts CSV path.")
    return parser.parse_args()


def main():
    args = parse_args()
    paths.ensure_directories()
    combine(args.input_dir, args.pattern, args.output)


if __name__ == "__main__":
    main()
