#!/usr/bin/env python3
"""Train a TF-IDF + Logistic Regression baseline classifier."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.yt_pipeline import paths
from src.yt_pipeline.logging_utils import setup_logger


logger = setup_logger("train_baseline")


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Labeled dataset not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"text_full_norm", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Labeled dataset missing required columns: {missing}")
    df["text_full_norm"] = df["text_full_norm"].astype(str)
    df["label"] = df["label"].astype(str)
    unique_labels = df["label"].nunique()
    if unique_labels < 2:
        raise ValueError("Need at least two distinct labels to train the classifier.")
    min_count = df["label"].value_counts().min()
    if min_count < 2:
        raise ValueError(
            "Each label requires at least two samples for stratified splitting. "
            "Add data or reduce --test-size before training."
        )
    return df


def train_model(
    texts: np.ndarray,
    labels: np.ndarray,
    *,
    test_size: float,
    random_state: int,
    max_features: int,
    ngram_max: int,
) -> Tuple[Pipeline, Dict[str, float], Dict[str, Dict[str, float]], np.ndarray]:
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, ngram_max))),
            ("clf", LogisticRegression(max_iter=500, n_jobs=None)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
    }
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=np.unique(labels))
    return pipeline, metrics, report, cm


def persist_artifacts(
    pipeline: Pipeline,
    metrics: Dict[str, float],
    report: Dict[str, Dict[str, float]],
    confusion: np.ndarray,
    *,
    run_id: str,
) -> None:
    paths.ensure_directories()
    artifact_dir = paths.ARTIFACT_DIR / f"baseline_{run_id}"
    report_file = paths.REPORT_DIR / f"baseline_metrics_{run_id}.json"
    cm_file = paths.REPORT_DIR / f"baseline_confusion_{run_id}.csv"

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_dir / "baseline_pipeline.joblib")

    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "metrics": metrics,
        "classification_report": report,
        "labels": pipeline.classes_.tolist(),
        "artifact_dir": str(artifact_dir),
    }
    report_file.write_text(json.dumps(payload, indent=2))
    np.savetxt(
        cm_file,
        confusion,
        delimiter=",",
        fmt="%d",
        header=",".join(map(str, pipeline.classes_)),
        comments="",
    )

    logger.info("Saved artifacts -> %s", artifact_dir)
    logger.info("Saved metrics -> %s", report_file)
    logger.info("Saved confusion matrix -> %s", cm_file)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline classifier.")
    parser.add_argument("--data", type=Path, default=paths.LABELED_DATASET, help="Path to labeled dataset CSV.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Holdout test size fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for train/test split.")
    parser.add_argument("--max-features", type=int, default=60000, help="Max vocabulary size for TF-IDF.")
    parser.add_argument("--ngram-max", type=int, default=2, help="Max n-gram size for TF-IDF.")
    return parser.parse_args()


def run(args: argparse.Namespace) -> Dict[str, float]:
    paths.ensure_directories()
    df = load_dataset(args.data)
    texts = df["text_full_norm"].values
    labels = df["label"].values

    pipeline, metrics, report, cm = train_model(
        texts,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
        max_features=args.max_features,
        ngram_max=args.ngram_max,
    )
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    persist_artifacts(pipeline, metrics, report, cm, run_id=run_id)

    logger.info("Accuracy: %.4f | Macro F1: %.4f", metrics["accuracy"], metrics["macro_f1"])
    logger.info("Classes: %s", ", ".join(pipeline.classes_))
    return metrics


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
