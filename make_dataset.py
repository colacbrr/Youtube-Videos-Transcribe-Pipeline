#!/usr/bin/env python3
"""Assemble labeled and unlabeled transcript datasets in one command."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.yt_pipeline import paths
from src.yt_pipeline.datasets import (
    build_labeled_dataset,
    load_labels,
    load_transcripts,
    persist_datasets,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build labeled/unlabeled transcript datasets.")
    parser.add_argument("--transcripts", type=Path, default=paths.COMBINED_TRANSCRIPTS, help="Normalized transcripts CSV.")
    parser.add_argument("--labels", type=Path, default=paths.LABELS_FILE, help="Labels CSV containing video_id,label.")
    parser.add_argument("--labeled-out", type=Path, default=paths.LABELED_DATASET, help="Output path for labeled dataset.")
    parser.add_argument("--unlabeled-out", type=Path, default=paths.UNLABELED_EXPORT, help="Output path for unlabeled export.")
    return parser.parse_args()


def main():
    paths.ensure_directories()
    args = parse_args()
    if not args.transcripts.exists():
        print(f"[WARN] transcripts file not found: {args.transcripts}")
        return
    transcripts = load_transcripts(args.transcripts)
    labels = load_labels(args.labels)
    labeled_df, unlabeled_df, summary = build_labeled_dataset(transcripts, labels)
    persist_datasets(
        labeled_df,
        unlabeled_df,
        summary,
        labeled_path=args.labeled_out,
        unlabeled_path=args.unlabeled_out,
    )


if __name__ == "__main__":
    main()
