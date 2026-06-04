"""Dataset assembly helpers for labeled/unlabeled transcript corpora."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from . import paths
from .logging_utils import setup_logger


logger = setup_logger("dataset_builder")


REQUIRED_TRANSCRIPT_COLUMNS = {
    "video_id",
    "url",
    "text_full",
    "text_full_norm",
}


@dataclass
class DatasetSummary:
    total: int
    labeled: int
    unlabeled: int


def load_transcripts(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Transcript file not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED_TRANSCRIPT_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Transcript CSV missing required columns: {missing}")
    df["video_id"] = df["video_id"].astype(str)
    return df


def load_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        logger.warning("Labels file %s missing. Proceeding with empty labels.", path)
        return pd.DataFrame(columns=["video_id", "label"])
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "video_id" not in df.columns:
        raise ValueError("labels file must contain a 'video_id' column.")
    if "label" not in df.columns:
        df["label"] = ""
    df["video_id"] = df["video_id"].astype(str)
    df["label"] = df["label"].fillna("").astype(str)
    return df[["video_id", "label"]]


def build_labeled_dataset(transcripts: pd.DataFrame, labels: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, DatasetSummary]:
    merged = transcripts.merge(labels, on="video_id", how="left", suffixes=("", "_label"))
    merged["label"] = merged["label"].fillna("").astype(str)

    labeled_df = merged[merged["label"].str.len() > 0].copy()
    unlabeled_df = merged[merged["label"].str.len() == 0].copy()

    summary = DatasetSummary(
        total=len(merged.index),
        labeled=len(labeled_df.index),
        unlabeled=len(unlabeled_df.index),
    )
    return labeled_df, unlabeled_df, summary


def label_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Return lightweight label hygiene checks for a processed dataset."""
    if df.empty:
        return {
            "total_rows": 0,
            "blank_labels": 0,
            "duplicate_video_ids": 0,
            "one_sample_labels": {},
            "case_or_space_variants": {},
            "trainable": False,
            "issues": ["dataset is empty"],
        }

    work = df.copy()
    work.columns = [c.strip().lower() for c in work.columns]
    issues = []

    if "label" not in work.columns:
        return {
            "total_rows": len(work.index),
            "blank_labels": len(work.index),
            "duplicate_video_ids": 0,
            "one_sample_labels": {},
            "case_or_space_variants": {},
            "trainable": False,
            "issues": ["missing label column"],
        }

    labels = work["label"].fillna("").astype(str)
    stripped_labels = labels.str.strip()
    blank_labels = int((stripped_labels == "").sum())
    if blank_labels:
        issues.append(f"{blank_labels} blank labels")

    duplicate_video_ids = 0
    if "video_id" in work.columns:
        duplicate_video_ids = int(work["video_id"].fillna("").astype(str).duplicated().sum())
        if duplicate_video_ids:
            issues.append(f"{duplicate_video_ids} duplicate video_id rows")

    nonblank = stripped_labels[stripped_labels != ""]
    label_counts = nonblank.value_counts()
    one_sample_labels = label_counts[label_counts == 1].to_dict()
    if one_sample_labels:
        issues.append("labels with fewer than two samples")

    variants: Dict[str, list[str]] = {}
    for label in sorted(set(nonblank)):
        canonical = " ".join(label.lower().split())
        variants.setdefault(canonical, []).append(label)
    case_or_space_variants = {
        canonical: values
        for canonical, values in variants.items()
        if len(set(values)) > 1
    }
    if case_or_space_variants:
        issues.append("labels differ only by case or spacing")

    trainable = nonblank.nunique() >= 2 and not one_sample_labels
    if not trainable and "missing label column" not in issues:
        issues.append("not enough labeled examples for stratified training")

    return {
        "total_rows": len(work.index),
        "blank_labels": blank_labels,
        "duplicate_video_ids": duplicate_video_ids,
        "label_counts": label_counts.to_dict(),
        "one_sample_labels": one_sample_labels,
        "case_or_space_variants": case_or_space_variants,
        "trainable": trainable,
        "issues": issues,
    }


def dataset_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize processed transcript rows for quick local inspection."""
    if df.empty:
        return {
            "total_rows": 0,
            "labeled_rows": 0,
            "unlabeled_rows": 0,
            "label_counts": {},
            "text_length_chars": {},
        }

    work = df.copy()
    work.columns = [c.strip().lower() for c in work.columns]
    labels = work["label"].fillna("").astype(str).str.strip() if "label" in work.columns else pd.Series([""] * len(work.index))
    text_col = "text_full_norm" if "text_full_norm" in work.columns else "text_full"
    texts = work[text_col].fillna("").astype(str) if text_col in work.columns else pd.Series([""] * len(work.index))
    lengths = texts.str.len()

    return {
        "total_rows": len(work.index),
        "labeled_rows": int((labels != "").sum()),
        "unlabeled_rows": int((labels == "").sum()),
        "label_counts": labels[labels != ""].value_counts().to_dict(),
        "text_length_chars": {
            "min": int(lengths.min()) if len(lengths.index) else 0,
            "median": float(lengths.median()) if len(lengths.index) else 0,
            "max": int(lengths.max()) if len(lengths.index) else 0,
        },
    }


def persist_datasets(
    labeled_df: pd.DataFrame,
    unlabeled_df: pd.DataFrame,
    summary: DatasetSummary,
    *,
    labeled_path: Path = paths.LABELED_DATASET,
    unlabeled_path: Path = paths.UNLABELED_EXPORT,
) -> DatasetSummary:
    paths.ensure_directories()
    labeled_path.parent.mkdir(parents=True, exist_ok=True)
    unlabeled_path.parent.mkdir(parents=True, exist_ok=True)

    labeled_df.to_csv(labeled_path, index=False)
    unlabeled_df.to_csv(unlabeled_path, index=False)

    logger.info(
        "Persisted datasets: labeled=%d unlabeled=%d (total=%d)",
        summary.labeled,
        summary.unlabeled,
        summary.total,
    )
    logger.info("Labeled dataset -> %s", labeled_path)
    logger.info("To-label export -> %s", unlabeled_path)
    summary_payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "total_records": summary.total,
        "labeled_records": summary.labeled,
        "unlabeled_records": summary.unlabeled,
        "labeled_path": str(labeled_path),
        "unlabeled_path": str(unlabeled_path),
    }
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    summary_file = paths.REPORT_DIR / f"dataset_summary_{timestamp}.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary_payload, indent=2))
    logger.info("Dataset summary -> %s", summary_file)
    return summary
