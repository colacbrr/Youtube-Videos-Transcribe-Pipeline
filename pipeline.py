#!/usr/bin/env python3
"""Unified CLI to orchestrate the Stage 1 YouTube transcript pipeline."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any, Dict

from src.yt_pipeline import paths
from src.yt_pipeline.datasets import (
    build_labeled_dataset,
    dataset_stats,
    label_quality_report,
    load_labels,
    load_transcripts,
    persist_datasets,
)
from src.yt_pipeline.logging_utils import setup_logger

import combine_transcripts
import post_process
from ytb_scraper import ScrapeConfig, SITE_URL, TranscriptScraper
from ytb_caption_scraper import CaptionScrapeConfig, CaptionScraper


logger = setup_logger("pipeline_cli")


def cmd_scrape(ns: argparse.Namespace) -> None:
    config = ScrapeConfig(
        site_url=ns.site_url,
        input_csv=ns.input,
        output_csv=ns.output,
        headless=ns.headless,
        max_retries=ns.max_retries,
        wait_timeout=ns.wait_timeout,
        delay_min=ns.delay_min,
        delay_max=ns.delay_max,
        limit=ns.limit,
        resume=ns.resume,
    )
    asyncio.run(TranscriptScraper(config).run())


def cmd_scrape_captions(ns: argparse.Namespace) -> None:
    config = CaptionScrapeConfig(
        input_csv=ns.input,
        output_csv=ns.output,
        cache_dir=ns.cache_dir,
        langs=ns.langs,
        sub_format=ns.sub_format,
        delay_min=ns.delay_min,
        delay_max=ns.delay_max,
        limit=ns.limit,
        resume=ns.resume,
        force=ns.force,
        min_words=ns.min_words,
    )
    CaptionScraper(config).run()


def cmd_normalize(ns: argparse.Namespace) -> None:
    post_process.run(ns.input, ns.output, lower=not ns.no_lower)


def cmd_combine(ns: argparse.Namespace) -> None:
    combine_transcripts.combine(ns.input_dir, ns.pattern, ns.output)


def cmd_dataset(ns: argparse.Namespace) -> None:
    paths.ensure_directories()
    if not ns.transcripts.exists():
        logger.warning("Skipping dataset build; transcripts file missing: %s", ns.transcripts)
        return
    transcripts = load_transcripts(ns.transcripts)
    labels = load_labels(ns.labels)
    labeled_df, unlabeled_df, summary = build_labeled_dataset(transcripts, labels)
    persist_datasets(
        labeled_df,
        unlabeled_df,
        summary,
        labeled_path=ns.labeled_out,
        unlabeled_path=ns.unlabeled_out,
    )


def cmd_train_baseline(ns: argparse.Namespace) -> None:
    import train_baseline

    train_baseline.run(ns)


def cmd_train_lstm(ns: argparse.Namespace) -> None:
    import train_lstm

    train_lstm.run(ns)


def _read_csv_if_exists(path: Path):
    import pandas as pd

    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _print_json(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, default=str))


def cmd_stats(ns: argparse.Namespace) -> None:
    df = _read_csv_if_exists(ns.data)
    _print_json(dataset_stats(df))


def cmd_check_labels(ns: argparse.Namespace) -> None:
    df = _read_csv_if_exists(ns.data)
    report = label_quality_report(df)
    _print_json(report)
    if ns.strict and report["issues"]:
        raise SystemExit(1)


def _check_csv_header(path: Path, required: set[str]) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "ok": False, "issue": "missing file"}
    try:
        import pandas as pd

        columns = {c.strip().lower() for c in pd.read_csv(path, nrows=0).columns}
    except Exception as exc:  # pylint: disable=broad-except
        return {"path": str(path), "ok": False, "issue": f"cannot read header: {exc}"}
    missing = sorted(required - columns)
    return {"path": str(path), "ok": not missing, "missing_columns": missing}


def cmd_doctor(ns: argparse.Namespace) -> None:
    paths.ensure_directories()
    checks: Dict[str, Any] = {
        "directories": {
            "data": paths.DATA_ROOT.exists(),
            "input": paths.INPUT_DIR.exists(),
            "processed": paths.PROCESSED_DIR.exists(),
            "logs": paths.LOG_DIR.exists(),
            "artifacts": paths.ARTIFACT_DIR.exists(),
            "reports": paths.REPORT_DIR.exists(),
        },
        "imports": {
            name: importlib.util.find_spec(name) is not None
            for name in ("pandas", "numpy", "sklearn", "tensorflow", "playwright", "unidecode")
        },
        "executables": {
            "yt-dlp": shutil.which("yt-dlp") is not None,
        },
        "csv_headers": {
            "input_links": _check_csv_header(paths.RAW_INPUT_LINKS, {"url"}),
            "labeled_transcripts": _check_csv_header(paths.LABELED_DATASET, {"video_id", "label", "text_full_norm"}),
        },
    }

    if paths.LABELED_DATASET.exists():
        try:
            labeled_df = _read_csv_if_exists(paths.LABELED_DATASET)
            checks["dataset_stats"] = dataset_stats(labeled_df)
            checks["label_quality"] = label_quality_report(labeled_df)
        except Exception as exc:  # pylint: disable=broad-except
            checks["label_quality"] = {"trainable": False, "issues": [str(exc)]}

    issues = []
    if not all(checks["directories"].values()):
        issues.append("one or more standard directories are missing")
    missing_imports = [name for name, ok in checks["imports"].items() if not ok]
    if missing_imports:
        issues.append(f"missing Python imports: {', '.join(missing_imports)}")
    missing_executables = [name for name, ok in checks["executables"].items() if not ok]
    if missing_executables:
        issues.append(f"missing executables: {', '.join(missing_executables)}")
    for name, result in checks["csv_headers"].items():
        if not result["ok"]:
            issues.append(f"{name}: {result.get('issue') or 'missing columns ' + ', '.join(result.get('missing_columns', []))}")
    label_quality = checks.get("label_quality")
    if label_quality and label_quality.get("issues"):
        issues.extend(f"labels: {issue}" for issue in label_quality["issues"])

    checks["ok"] = not issues
    checks["issues"] = issues
    _print_json(checks)
    if ns.strict and issues:
        raise SystemExit(1)


def cmd_stage(ns: argparse.Namespace) -> None:
    """Run the core Stage 1 pipeline: normalize -> combine -> dataset."""
    logger.info("Running Stage 1 pipeline sequence.")
    paths.ensure_directories()
    cmd_normalize(ns)
    cmd_combine(ns)
    cmd_dataset(ns)
    logger.info("Stage pipeline complete.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1 pipeline helper.")
    sub = parser.add_subparsers(dest="command", required=True)

    # scrape
    scrape = sub.add_parser("scrape", help="Fetch transcripts from URLs.")
    scrape.add_argument("--input", type=Path, default=paths.RAW_INPUT_LINKS)
    scrape.add_argument("--output", type=Path, default=paths.RAW_TRANSCRIPTS)
    scrape.add_argument("--site-url", default=SITE_URL)
    scrape.add_argument("--headless", action="store_true")
    scrape.add_argument("--max-retries", type=int, default=3)
    scrape.add_argument("--wait-timeout", type=int, default=30_000)
    scrape.add_argument("--delay-min", type=float, default=1.5)
    scrape.add_argument("--delay-max", type=float, default=3.5)
    scrape.add_argument("--limit", type=int)
    scrape.add_argument("--resume", action="store_true")
    scrape.set_defaults(func=cmd_scrape)

    # scrape captions
    caption = sub.add_parser("scrape-captions", help="Fetch caption tracks directly with yt-dlp.")
    caption.add_argument("--input", type=Path, default=paths.RAW_INPUT_LINKS)
    caption.add_argument("--output", type=Path, default=paths.RAW_TRANSCRIPTS)
    caption.add_argument("--cache-dir", type=Path, default=paths.RAW_DIR / "caption_cache")
    caption.add_argument("--langs", default="en.*", help="yt-dlp subtitle language selector.")
    caption.add_argument("--sub-format", default="vtt/srt/best")
    caption.add_argument("--delay-min", type=float, default=5.0)
    caption.add_argument("--delay-max", type=float, default=12.0)
    caption.add_argument("--limit", type=int)
    caption.add_argument("--resume", action="store_true")
    caption.add_argument("--force", action="store_true", help="Refresh subtitle files even when cached.")
    caption.add_argument("--min-words", type=int, default=10)
    caption.set_defaults(func=cmd_scrape_captions)

    # normalize
    norm = sub.add_parser("normalize", help="Normalize raw transcripts.")
    norm.add_argument("--input", type=Path, default=paths.RAW_TRANSCRIPTS)
    norm.add_argument("--output", type=Path, default=paths.NORMALIZED_TRANSCRIPTS)
    norm.add_argument("--no-lower", action="store_true")
    norm.set_defaults(func=cmd_normalize)

    # combine
    comb = sub.add_parser("combine", help="Combine transcript batches and refresh labels scaffold.")
    comb.add_argument("--input-dir", type=Path, default=paths.RAW_DIR)
    comb.add_argument("--pattern", default="transcripts_normalized*.csv")
    comb.add_argument("--output", type=Path, default=paths.COMBINED_TRANSCRIPTS)
    comb.set_defaults(func=cmd_combine)

    # dataset
    dataset = sub.add_parser("dataset", help="Build labeled and unlabeled datasets.")
    dataset.add_argument("--transcripts", type=Path, default=paths.COMBINED_TRANSCRIPTS)
    dataset.add_argument("--labels", type=Path, default=paths.LABELS_FILE)
    dataset.add_argument("--labeled-out", type=Path, default=paths.LABELED_DATASET)
    dataset.add_argument("--unlabeled-out", type=Path, default=paths.UNLABELED_EXPORT)
    dataset.set_defaults(func=cmd_dataset)

    # train baseline
    baseline = sub.add_parser("train-baseline", help="Train TF-IDF Logistic Regression baseline.")
    baseline.add_argument("--data", type=Path, default=paths.LABELED_DATASET)
    baseline.add_argument("--test-size", type=float, default=0.25)
    baseline.add_argument("--random-state", type=int, default=42)
    baseline.add_argument("--max-features", type=int, default=60000)
    baseline.add_argument("--ngram-max", type=int, default=2)
    baseline.set_defaults(func=cmd_train_baseline)

    # train LSTM
    lstm = sub.add_parser("train-lstm", help="Train Bidirectional LSTM classifier.")
    lstm.add_argument("--data", type=Path, default=paths.LABELED_DATASET)
    lstm.add_argument("--random-state", type=int, default=42)
    lstm.add_argument("--max-words", type=int, default=60000)
    lstm.add_argument("--max-len", type=int, default=None)
    lstm.add_argument("--length-percentile", type=float, default=95.0)
    lstm.add_argument("--embed-dim", type=int, default=128)
    lstm.add_argument("--lstm-units", type=int, default=128)
    lstm.add_argument("--dense-units", type=int, default=128)
    lstm.add_argument("--dropout", type=float, default=0.3)
    lstm.add_argument("--dense-dropout", type=float, default=0.2)
    lstm.add_argument("--epochs", type=int, default=10)
    lstm.add_argument("--batch-size", type=int, default=32)
    lstm.add_argument("--patience", type=int, default=3)
    lstm.add_argument("--validation-size", type=float, default=0.25)
    lstm.set_defaults(func=cmd_train_lstm)

    # stats
    stats = sub.add_parser("stats", help="Print dataset size, label, and transcript-length stats.")
    stats.add_argument("--data", type=Path, default=paths.LABELED_DATASET)
    stats.set_defaults(func=cmd_stats)

    # check labels
    labels = sub.add_parser("check-labels", help="Check label quality issues before training.")
    labels.add_argument("--data", type=Path, default=paths.LABELED_DATASET)
    labels.add_argument("--strict", action="store_true", help="Exit non-zero when issues are found.")
    labels.set_defaults(func=cmd_check_labels)

    # doctor
    doctor = sub.add_parser("doctor", help="Check local environment, CSV headers, and trainability.")
    doctor.add_argument("--strict", action="store_true", help="Exit non-zero when issues are found.")
    doctor.set_defaults(func=cmd_doctor)

    # stage pipeline
    stage = sub.add_parser("stage", help="Run normalize -> combine -> dataset sequentially.")
    stage.add_argument("--input", type=Path, default=paths.RAW_TRANSCRIPTS, help="Raw transcripts for normalization.")
    stage.add_argument("--output", type=Path, default=paths.NORMALIZED_TRANSCRIPTS)
    stage.add_argument("--no-lower", action="store_true")
    stage.add_argument("--input-dir", type=Path, default=paths.RAW_DIR)
    stage.add_argument("--pattern", default="transcripts_normalized*.csv")
    stage.add_argument("--transcripts", type=Path, default=paths.COMBINED_TRANSCRIPTS)
    stage.add_argument("--labels", type=Path, default=paths.LABELS_FILE)
    stage.add_argument("--labeled-out", type=Path, default=paths.LABELED_DATASET)
    stage.add_argument("--unlabeled-out", type=Path, default=paths.UNLABELED_EXPORT)
    stage.set_defaults(func=cmd_stage)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
