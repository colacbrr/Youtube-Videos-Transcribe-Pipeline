from __future__ import annotations

import argparse
import asyncio
import csv
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

try:
    from playwright.async_api import TimeoutError as PWTimeout
    from playwright.async_api import async_playwright
except ImportError:  # pragma: no cover - surfaced when scrape is requested
    PWTimeout = TimeoutError
    async_playwright = None

from src.yt_pipeline.logging_utils import setup_logger
from src.yt_pipeline import paths
from src.yt_pipeline.youtube import extract_video_id

SITE_URL = "https://youtubetotranscript.com/"
OUTPUT_HEADERS = ["video_id", "url", "text_full", "status", "reason"]


async def polite_pause(a: float, b: float):
    await asyncio.sleep(random.uniform(a, b))


async def first_present(page, selectors: Iterable[str], timeout: int = 4000):
    for sel in selectors:
        try:
            await page.wait_for_selector(sel, timeout=timeout, state="visible")
            return sel
        except PWTimeout:
            continue
    return None


async def get_transcript_text(page) -> Optional[str]:
    """
    Try several common result containers and fall back to the largest text block.
    """
    candidates = [
        "textarea#result",
        "textarea",
        "pre#result",
        "pre",
        "div#result",
        "div#transcript",
        "div.result",
        "div[class*='transcript']",
        "section#result",
        "article#result",
        "main #result",
    ]
    sel = await first_present(page, candidates, timeout=6000)
    if sel:
        return (await page.inner_text(sel)).strip()

    handles = await page.query_selector_all("pre, textarea, div, section, article")
    best_text, best_len = None, 0
    for handle in handles:
        try:
            text = (await handle.inner_text()).strip()
        except Exception:
            continue
        if len(text) > best_len:
            best_len = len(text)
            best_text = text
    return best_text


# ---------- config & results ----------
@dataclass
class ScrapeConfig:
    site_url: str
    input_csv: Path
    output_csv: Path
    headless: bool
    max_retries: int
    wait_timeout: int
    delay_min: float
    delay_max: float
    limit: Optional[int]
    resume: bool


@dataclass
class ScrapeRecord:
    video_id: str
    url: str
    text_full: str
    status: str
    reason: str


class TranscriptScraper:
    def __init__(self, config: ScrapeConfig):
        self.config = config
        paths.ensure_directories()
        log_file = paths.LOG_DIR / f"scraper_{datetime.utcnow().strftime('%Y%m%d')}.log"
        self.logger = setup_logger("ytb_scraper", log_file=log_file)
        self.failures: List[ScrapeRecord] = []
        self.skipped: List[str] = []
        self.completed: Dict[str, ScrapeRecord] = {}
        self.success_urls: List[str] = []

    def load_urls(self) -> List[str]:
        if not self.config.input_csv.exists():
            self.logger.error("Missing input CSV %s", self.config.input_csv)
            sys.exit(1)

        with self.config.input_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if "url" not in (reader.fieldnames or []):
                self.logger.error("Input CSV must contain a 'url' column.")
                sys.exit(1)
            urls = [(row.get("url") or "").strip() for row in reader]
        urls = [u for u in urls if u]
        if self.config.limit:
            urls = urls[: self.config.limit]
        if not urls:
            self.logger.info("No URLs found in %s; nothing to scrape.", self.config.input_csv)

        return urls

    def load_completed(self):
        if not self.config.resume or not self.config.output_csv.exists():
            return
        with self.config.output_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                status = (row.get("status") or "").lower()
                if status == "ok":
                    rec = ScrapeRecord(
                        video_id=row.get("video_id") or "",
                        url=row.get("url") or "",
                        text_full=row.get("text_full") or "",
                        status=status,
                        reason=row.get("reason") or "",
                    )
                    self.completed[rec.url] = rec
        self.logger.info("Resume mode: skipping %d already successful URLs.", len(self.completed))

    def _write_header_if_needed(self):
        if not self.config.output_csv.exists():
            with self.config.output_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(OUTPUT_HEADERS)

    def _persist_record(self, record: ScrapeRecord):
        with self.config.output_csv.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    record.video_id,
                    record.url,
                    record.text_full or "",
                    record.status,
                    record.reason or "",
                ]
            )

    async def run(self):
        urls = self.load_urls()
        if not urls:
            return
        if async_playwright is None:
            raise RuntimeError("playwright is not installed. Run: python -m pip install -r requirements.txt")
        self.load_completed()
        self._write_header_if_needed()

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=self.config.headless)
            context = await browser.new_context()

            for idx, url in enumerate(urls, 1):
                if url in self.completed:
                    self.skipped.append(url)
                    continue

                self.logger.info("Processing %d/%d: %s", idx, len(urls), url)
                record = await self._process_single(context, url)
                self._persist_record(record)

                if record.status == "ok":
                    self.logger.info("Success (%s) length=%d chars", record.video_id, len(record.text_full))
                    self.success_urls.append(record.url)
                else:
                    self.logger.warning("Failure (%s): %s", record.video_id or "unknown", record.reason)
                    self.failures.append(record)

                await polite_pause(self.config.delay_min, self.config.delay_max)

            await context.close()
            await browser.close()

        self._write_failure_report()
        self._log_summary(len(urls))
        self._prune_input_links()

    async def _process_single(self, context, url: str) -> ScrapeRecord:
        attempt = 1
        last_reason = ""
        while attempt <= self.config.max_retries:
            try:
                result = await self._fetch_once(context, url)
                if result.status == "ok":
                    return result
                last_reason = result.reason
            except Exception as exc:  # pylint: disable=broad-except
                last_reason = f"exception:{exc}"
                self.logger.exception("Unhandled exception on attempt %d for %s", attempt, url)

            backoff = min(self.config.delay_max * attempt, 10.0)
            self.logger.info("Retrying in %.1fs (attempt %d/%d)", backoff, attempt + 1, self.config.max_retries)
            await asyncio.sleep(backoff)
            attempt += 1

        vid = extract_video_id(url) or ""
        return ScrapeRecord(video_id=vid, url=url, text_full="", status="fail", reason=last_reason or "max_retries_exceeded")

    async def _fetch_once(self, context, url: str) -> ScrapeRecord:
        vid = extract_video_id(url) or ""
        record = ScrapeRecord(video_id=vid, url=url, text_full="", status="pending", reason="")

        page = await context.new_page()
        await page.set_extra_http_headers(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                )
            }
        )

        try:
            await page.goto(self.config.site_url, wait_until="domcontentloaded", timeout=self.config.wait_timeout)
            await polite_pause(self.config.delay_min, self.config.delay_max)

            input_selectors = [
                "input[type='url']",
                "input[placeholder*='YouTube']",
                "input[name*='url']",
                "input[type='text']",
                "#url",
                "#video_url",
            ]
            inp_sel = await first_present(page, input_selectors, timeout=8000)
            if not inp_sel:
                record.status = "fail"
                record.reason = "input_not_found"
                return record

            await page.fill(inp_sel, url)
            await polite_pause(0.2, 0.6)

            submit_selectors = [
                "button[type='submit']",
                "button#submit",
                "button:has-text('Get Transcript')",
                "button:has-text('Generate')",
                "button:has-text('Transcript')",
                "input[type='submit']",
            ]
            btn_sel = await first_present(page, submit_selectors, timeout=5000)
            if btn_sel:
                await page.click(btn_sel)
            else:
                await page.press(inp_sel, "Enter")

            deadline = time.time() + 45
            while time.time() < deadline:
                await polite_pause(0.6, 1.4)
                body_txt = (await page.inner_text("body")).lower()
                if any(keyword in body_txt for keyword in ["captcha", "verify you are human", "blocked", "too many requests"]):
                    record.status = "blocked"
                    record.reason = "captcha_or_blocked"
                    return record

                txt = await get_transcript_text(page)
                if txt and len(txt.split()) > 10:
                    record.text_full = txt
                    record.status = "ok"
                    record.reason = ""
                    return record

            record.status = "fail"
            record.reason = "no_result_timeout"
            return record

        except PWTimeout as exc:
            record.status = "fail"
            record.reason = f"timeout:{exc}"
            return record

        finally:
            await page.close()

    def _write_failure_report(self):
        if not self.failures:
            return
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        failure_path = paths.LOG_DIR / f"failed_scrapes_{timestamp}.csv"
        with failure_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=OUTPUT_HEADERS)
            writer.writeheader()
            for rec in self.failures:
                writer.writerow(asdict(rec))
        self.logger.warning("Failure report saved to %s", failure_path)

    def _log_summary(self, total_urls: int):
        success = total_urls - len(self.failures) - len(self.skipped)
        self.logger.info("Summary: success=%d skipped=%d failures=%d", success, len(self.skipped), len(self.failures))

    def _prune_input_links(self):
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


# ---------- CLI ----------
def parse_args() -> ScrapeConfig:
    parser = argparse.ArgumentParser(description="Fetch YouTube transcripts via a third-party site.")
    parser.add_argument("--input", type=Path, default=paths.RAW_INPUT_LINKS, help="CSV with a 'url' column (default: input_links.csv)")
    parser.add_argument("--output", type=Path, default=paths.RAW_TRANSCRIPTS, help="Destination CSV (default: transcripts_raw.csv)")
    parser.add_argument("--site-url", default=SITE_URL, help="Transcript service base URL.")
    parser.add_argument("--headless", action="store_true", help="Run browser in headless mode.")
    parser.add_argument("--no-headless", dest="headless", action="store_false", help="Disable headless mode.")
    parser.set_defaults(headless=False)
    parser.add_argument("--max-retries", type=int, default=3, help="Retries per URL before giving up.")
    parser.add_argument("--wait-timeout", type=int, default=30_000, help="Page load timeout in milliseconds.")
    parser.add_argument("--delay-min", type=float, default=1.5, help="Minimum polite delay between actions.")
    parser.add_argument("--delay-max", type=float, default=3.5, help="Maximum polite delay between actions.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of URLs processed.")
    parser.add_argument("--resume", action="store_true", help="Skip URLs already scraped successfully.")
    args = parser.parse_args()

    return ScrapeConfig(
        site_url=args.site_url,
        input_csv=args.input,
        output_csv=args.output,
        headless=args.headless,
        max_retries=args.max_retries,
        wait_timeout=args.wait_timeout,
        delay_min=args.delay_min,
        delay_max=max(args.delay_max, args.delay_min + 0.2),
        limit=args.limit,
        resume=args.resume,
    )


async def async_main():
    config = parse_args()
    scraper = TranscriptScraper(config)
    await scraper.run()


def main():
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]")


if __name__ == "__main__":
    main()
