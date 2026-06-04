#!/usr/bin/env python3
"""Train a Bidirectional LSTM text classifier."""

from __future__ import annotations

import argparse
import json
import pickle
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from src.yt_pipeline import paths
from src.yt_pipeline.logging_utils import setup_logger


logger = setup_logger("train_lstm")


def set_random_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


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
    if df["label"].nunique() < 2:
        raise ValueError("Need at least two distinct labels to train the classifier.")
    min_count = df["label"].value_counts().min()
    if min_count < 2:
        raise ValueError(
            "Each label requires at least two samples for stratified splitting. "
            "Add data or adjust --validation-size before training."
        )
    return df


def prepare_sequences(
    texts: np.ndarray,
    *,
    max_words: int,
    max_len: int | None,
    length_percentile: float,
) -> Tuple[Tokenizer, np.ndarray, int]:
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    if not sequences:
        raise ValueError("No sequences generated from texts.")

    lengths = [len(seq) for seq in sequences]
    if max_len is None:
        max_len = max(int(np.percentile(lengths, length_percentile)), 20)
    X = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
    return tokenizer, X, max_len


def build_model(
    *,
    vocab_size: int,
    embed_dim: int,
    lstm_units: int,
    dense_units: int,
    dropout: float,
    dense_dropout: float,
    num_classes: int,
    input_length: int,
) -> Sequential:
    model = Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=embed_dim, input_length=input_length),
            Bidirectional(LSTM(lstm_units, return_sequences=False)),
            Dropout(dropout),
            Dense(dense_units, activation="relu"),
            Dropout(dense_dropout),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def evaluate_model(model: Sequential, X_val: np.ndarray, y_val: np.ndarray, label_encoder: LabelEncoder):
    preds = model.predict(X_val, verbose=0).argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_val, preds)),
        "macro_f1": float(f1_score(y_val, preds, average="macro")),
    }
    report = classification_report(y_val, preds, target_names=label_encoder.classes_, output_dict=True)
    cm = confusion_matrix(y_val, preds)
    return metrics, report, cm


def persist_artifacts(
    *,
    run_id: str,
    model: Sequential,
    tokenizer: Tokenizer,
    label_encoder: LabelEncoder,
    metrics: Dict[str, float],
    report: Dict[str, Dict[str, float]],
    confusion: np.ndarray,
    history: Dict[str, list],
) -> None:
    paths.ensure_directories()
    artifact_dir = paths.ARTIFACT_DIR / f"lstm_{run_id}"
    report_file = paths.REPORT_DIR / f"lstm_metrics_{run_id}.json"
    cm_file = paths.REPORT_DIR / f"lstm_confusion_{run_id}.csv"
    history_file = paths.REPORT_DIR / f"lstm_history_{run_id}.json"

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model.save(artifact_dir / "model.keras")
    with open(artifact_dir / "tokenizer.json", "w", encoding="utf-8") as fh:
        fh.write(tokenizer.to_json())
    with open(artifact_dir / "label_encoder.pkl", "wb") as fh:
        pickle.dump(label_encoder, fh)

    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "metrics": metrics,
        "classification_report": report,
        "labels": label_encoder.classes_.tolist(),
        "history": history,
        "artifact_dir": str(artifact_dir),
    }
    report_file.write_text(json.dumps(payload, indent=2))
    np.savetxt(
        cm_file,
        confusion,
        delimiter=",",
        fmt="%d",
        header=",".join(label_encoder.classes_),
        comments="",
    )
    history_file.write_text(json.dumps(history, indent=2))

    logger.info("Saved artifacts -> %s", artifact_dir)
    logger.info("Saved metrics -> %s", report_file)
    logger.info("Saved confusion matrix -> %s", cm_file)
    logger.info("Saved history -> %s", history_file)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Bidirectional LSTM classifier.")
    parser.add_argument("--data", type=Path, default=paths.LABELED_DATASET, help="Path to labeled dataset CSV.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-words", type=int, default=60000, help="Tokenizer vocabulary cap.")
    parser.add_argument("--max-len", type=int, default=None, help="Pad/truncate length (auto if omitted).")
    parser.add_argument("--length-percentile", type=float, default=95.0, help="Percentile for auto max length.")
    parser.add_argument("--embed-dim", type=int, default=128, help="Embedding dimension.")
    parser.add_argument("--lstm-units", type=int, default=128, help="Number of LSTM units.")
    parser.add_argument("--dense-units", type=int, default=128, help="Hidden dense layer units.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate after LSTM.")
    parser.add_argument("--dense-dropout", type=float, default=0.2, help="Dropout rate after dense layer.")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience.")
    parser.add_argument("--validation-size", type=float, default=0.25, help="Validation split size.")
    return parser.parse_args()


def run(args: argparse.Namespace) -> Dict[str, float]:
    paths.ensure_directories()
    set_random_seeds(args.random_state)
    df = load_dataset(args.data)

    texts = df["text_full_norm"].values
    labels = df["label"].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    tokenizer, X, max_len = prepare_sequences(
        texts,
        max_words=args.max_words,
        max_len=args.max_len,
        length_percentile=args.length_percentile,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=args.validation_size,
        stratify=y,
        random_state=args.random_state,
    )

    vocab_size = min(args.max_words, len(tokenizer.word_index) + 1)
    model = build_model(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        lstm_units=args.lstm_units,
        dense_units=args.dense_units,
        dropout=args.dropout,
        dense_dropout=args.dense_dropout,
        num_classes=len(label_encoder.classes_),
        input_length=max_len,
    )

    callbacks = [EarlyStopping(patience=args.patience, restore_best_weights=True, monitor="val_accuracy")]
    history_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    history = {k: [float(x) for x in v] for k, v in history_obj.history.items()}

    metrics, report, cm = evaluate_model(model, X_val, y_val, label_encoder)
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    persist_artifacts(
        run_id=run_id,
        model=model,
        tokenizer=tokenizer,
        label_encoder=label_encoder,
        metrics=metrics,
        report=report,
        confusion=cm,
        history=history,
    )

    logger.info("Validation Accuracy: %.4f | Macro F1: %.4f", metrics["accuracy"], metrics["macro_f1"])
    logger.info("Classes: %s", ", ".join(label_encoder.classes_))
    return metrics


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
