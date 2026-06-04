#!/usr/bin/env python3
"""Fetch YouTube caption tracks directly with yt-dlp."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Dict, List, Optional

from src.yt_pipeline import paths
from src.yt_pipeline.logging_utils import setup_logger
from src.yt_pipeline.youtube import extract_video_id
from ytb_scraper import OUTPUT_HEADERS, ScrapeRecord


CAPTION_EXTENSIONS = (".vtt", ".srt")


@dataclass
class CaptionScrapeConfig:
    input_csv: Path
    output_csv: Path
    cache_dir: Path
    langs: str
    sub_format: str
    delay_min: float
    delay_max: float
    limit: Optional[int]
    resume: bool
    force: bool
    min_words: int


def parse_caption_file(path: Path) -> str:
    if path.suffix.lower() == ".srt":
        return parse_srt(path)
    return parse_vtt(path)


def parse_vtt(path: Path) -> str:
    lines = []
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw_line = raw_line.strip()
        if "-->" in raw_line:
            continue
        line = _clean_caption_line(raw_line)
        if not line:
            continue
        if line == "WEBVTT":
            continue
        if line.startswith(("NOTE", "Kind:", "Language:", "STYLE", "REGION")):
            continue
        lines.append(line)
    return _dedupe_adjacent_text(lines)


def parse_srt(path: Path) -> str:
    lines = []
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw_line = raw_line.strip()
        if "-->" in raw_line:
            continue
        line = _clean_caption_line(raw_line)
        if not line:
            continue
        if line.isdigit():
            continue
        lines.append(line)
    return _dedupe_adjacent_text(lines)


def _clean_caption_line(line: str) -> str:
    line = line.strip()
    line = unescape(line)
    line = line.replace("&nbsp;", " ")
    # Strip simple WebVTT/SRT cue markup while preserving text content.
    cleaned = []
    in_tag = False
    for char in line:
        if char == "<":
            in_tag = True
            continue
        if char == ">":
            in_tag = False
            continue
        if not in_tag:
            cleaned.append(char)
    return " ".join("".join(cleaned).split())


def _dedupe_adjacent_text(lines: List[str]) -> str:
    output = []
    previous = None
    for line in lines:
        if line != previous:
            output.append(line)
        previous = line
    return " ".join(output)


class CaptionScraper:
    def __init__(self, config: CaptionScrapeConfig):
        self.config = config
        paths.ensure_directories()
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        log_file = paths.LOG_DIR / f"caption_scraper_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log"
        self.logger = setup_logger("ytb_caption_scraper", log_file=log_file)
        self.completed: Dict[str, ScrapeRecord] = {}
        self.failures: List[ScrapeRecord] = []
        self.skipped: List[str] = []
        self.success_urls: List[str] = []

    def run(self) -> None:
        urls = self.load_urls()
        if not urls:
            return
        if shutil.which("yt-dlp") is None:
            raise RuntimeError("yt-dlp is not installed. Run: python3 -m pip install -r requirements.txt")

        self.load_completed()
        self._write_header_if_needed()

        for idx, url in enumerate(urls, 1):
            if url in self.completed:
                self.skipped.append(url)
                continue

            self.logger.info("Processing %d/%d: %s", idx, len(urls), url)
            record = self.process_single(url)
            self._persist_record(record)

            if record.status == "ok":
                self.logger.info("Success (%s) length=%d chars", record.video_id, len(record.text_full))
                self.success_urls.append(record.url)
            else:
                self.logger.warning("Failure (%s): %s", record.video_id or "unknown", record.reason)
                self.failures.append(record)

            time.sleep(random.uniform(self.config.delay_min, self.config.delay_max))

        self._write_failure_report()
        self._log_summary(len(urls))
        self._prune_input_links()

    def load_urls(self) -> List[str]:
        if not self.config.input_csv.exists():
            raise FileNotFoundError(f"Missing input CSV {self.config.input_csv}")

        with self.config.input_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if "url" not in (reader.fieldnames or []):
                raise ValueError("Input CSV must contain a 'url' column.")
            urls = [(row.get("url") or "").strip() for row in reader]

        urls = [url for url in urls if url]
        if self.config.limit:
            urls = urls[: self.config.limit]
        if not urls:
            self.logger.info("No URLs found in %s; nothing to scrape.", self.config.input_csv)
        return urls

    def load_completed(self) -> None:
        if not self.config.resume or not self.config.output_csv.exists():
            return
        with self.config.output_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if (row.get("status") or "").lower() != "ok":
                    continue
                rec = ScrapeRecord(
                    video_id=row.get("video_id") or "",
                    url=row.get("url") or "",
                    text_full=row.get("text_full") or "",
                    status="ok",
                    reason=row.get("reason") or "",
                )
                self.completed[rec.url] = rec
        self.logger.info("Resume mode: skipping %d already successful URLs.", len(self.completed))

    def process_single(self, url: str) -> ScrapeRecord:
        video_id = extract_video_id(url) or ""
        if not video_id:
            return ScrapeRecord(video_id="", url=url, text_full="", status="fail", reason="invalid_youtube_url")

        caption_path = self._find_cached_caption(video_id)
        if caption_path is None or self.config.force:
            result = self._run_yt_dlp(url)
            if result.returncode != 0:
                reason = _classify_yt_dlp_error(result.stderr or result.stdout)
                return ScrapeRecord(video_id=video_id, url=url, text_full="", status="fail", reason=reason)
            caption_path = self._find_cached_caption(video_id)

        if caption_path is None:
            return ScrapeRecord(video_id=video_id, url=url, text_full="", status="fail", reason="no_subtitle_file")

        text = parse_caption_file(caption_path)
        if len(text.split()) < self.config.min_words:
            return ScrapeRecord(video_id=video_id, url=url, text_full="", status="fail", reason="caption_too_short")

        return ScrapeRecord(video_id=video_id, url=url, text_full=text, status="ok", reason=f"yt_dlp:{caption_path.name}")

    def _run_yt_dlp(self, url: str) -> subprocess.CompletedProcess:
        output_template = str(self.config.cache_dir / "%(id)s.%(ext)s")
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            self.config.langs,
            "--sub-format",
            self.config.sub_format,
            "--no-playlist",
            "-o",
            output_template,
            url,
        ]
        self.logger.info("Running yt-dlp for captions only.")
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    def _find_cached_caption(self, video_id: str) -> Optional[Path]:
        matches = []
        for path in self.config.cache_dir.glob(f"{video_id}.*"):
            if path.suffix.lower() in CAPTION_EXTENSIONS:
                matches.append(path)
        if not matches:
            return None
        matches.sort(key=lambda path: (path.suffix.lower() != ".vtt", len(path.name)))
        return matches[0]

    def _write_header_if_needed(self) -> None:
        if not self.config.output_csv.exists():
            self.config.output_csv.parent.mkdir(parents=True, exist_ok=True)
            with self.config.output_csv.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh).writerow(OUTPUT_HEADERS)

    def _persist_record(self, record: ScrapeRecord) -> None:
        with self.config.output_csv.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([record.video_id, record.url, record.text_full or "", record.status, record.reason or ""])

    def _write_failure_report(self) -> None:
        if not self.failures:
            return
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        failure_path = paths.LOG_DIR / f"failed_caption_scrapes_{timestamp}.csv"
        with failure_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=OUTPUT_HEADERS)
            writer.writeheader()
            for rec in self.failures:
                writer.writerow(asdict(rec))
        self.logger.warning("Failure report saved to %s", failure_path)

    def _log_summary(self, total_urls: int) -> None:
        success = total_urls - len(self.failures) - len(self.skipped)
        self.logger.info("Summary: success=%d skipped=%d failures=%d", success, len(self.skipped), len(self.failures))

    def _prune_input_links(self) -> None:
        if not self.success_urls:
            return
        try:
            with self.config.input_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = reader.fieldnames or ["url"]
                processed = set(self.success_urls)
                rows = [row for row in reader if (row.get("url") or "").strip() not in processed]
        except FileNotFoundError:
            return

        with self.config.input_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        self.logger.info("Pruned %d processed URLs from %s", len(self.success_urls), self.config.input_csv)


def _classify_yt_dlp_error(output: str) -> str:
    text = (output or "").lower()
    if "too many requests" in text or "http error 429" in text:
        return "rate_limited"
    if "no subtitles" in text or "subtitles are not available" in text:
        return "no_subtitles"
    if "private video" in text:
        return "private_video"
    if "video unavailable" in text or "not available" in text:
        return "video_unavailable"
    return "yt_dlp_failed"


def parse_args() -> CaptionScrapeConfig:
    parser = argparse.ArgumentParser(description="Fetch YouTube captions directly with yt-dlp.")
    parser.add_argument("--input", type=Path, default=paths.RAW_INPUT_LINKS)
    parser.add_argument("--output", type=Path, default=paths.RAW_TRANSCRIPTS)
    parser.add_argument("--cache-dir", type=Path, default=paths.RAW_DIR / "caption_cache")
    parser.add_argument("--langs", default="en.*", help="yt-dlp subtitle language selector.")
    parser.add_argument("--sub-format", default="vtt/srt/best")
    parser.add_argument("--delay-min", type=float, default=5.0)
    parser.add_argument("--delay-max", type=float, default=12.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true", help="Refresh subtitle files even when cached.")
    parser.add_argument("--min-words", type=int, default=10)
    args = parser.parse_args()

    return CaptionScrapeConfig(
        input_csv=args.input,
        output_csv=args.output,
        cache_dir=args.cache_dir,
        langs=args.langs,
        sub_format=args.sub_format,
        delay_min=args.delay_min,
        delay_max=max(args.delay_max, args.delay_min + 0.2),
        limit=args.limit,
        resume=args.resume,
        force=args.force,
        min_words=args.min_words,
    )


def main() -> None:
    CaptionScraper(parse_args()).run()


if __name__ == "__main__":
    main()
