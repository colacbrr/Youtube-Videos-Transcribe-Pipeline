from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.yt_pipeline.datasets import build_labeled_dataset, dataset_stats, label_quality_report
from src.yt_pipeline.normalization import normalize_text
from src.yt_pipeline.youtube import extract_video_id
from ytb_caption_scraper import CaptionScrapeConfig, CaptionScraper, parse_srt, parse_vtt


class SmokeTests(unittest.TestCase):
    def test_extract_video_id_common_url_shapes(self):
        self.assertEqual(extract_video_id("https://youtu.be/abcDEF12345"), "abcDEF12345")
        self.assertEqual(extract_video_id("https://www.youtube.com/watch?v=abcDEF12345"), "abcDEF12345")
        self.assertEqual(extract_video_id("https://www.youtube.com/shorts/abcDEF12345"), "abcDEF12345")
        self.assertIsNone(extract_video_id("https://example.com/video"))

    def test_normalize_text_collapses_whitespace_and_lowercases(self):
        self.assertEqual(normalize_text("  Hello\n\nWORLD\t "), "hello world")

    def test_build_labeled_dataset_splits_blank_labels(self):
        transcripts = pd.DataFrame(
            [
                {"video_id": "a", "url": "u1", "text_full": "One", "text_full_norm": "one"},
                {"video_id": "b", "url": "u2", "text_full": "Two", "text_full_norm": "two"},
            ]
        )
        labels = pd.DataFrame([{"video_id": "a", "label": "class_a"}])

        labeled, unlabeled, summary = build_labeled_dataset(transcripts, labels)

        self.assertEqual(summary.total, 2)
        self.assertEqual(summary.labeled, 1)
        self.assertEqual(summary.unlabeled, 1)
        self.assertEqual(labeled.iloc[0]["video_id"], "a")
        self.assertEqual(unlabeled.iloc[0]["video_id"], "b")

    def test_label_quality_report_flags_training_blockers(self):
        df = pd.DataFrame(
            [
                {"video_id": "a", "label": "News", "text_full_norm": "one"},
                {"video_id": "a", "label": "news ", "text_full_norm": "two"},
                {"video_id": "c", "label": "", "text_full_norm": "three"},
            ]
        )

        report = label_quality_report(df)

        self.assertEqual(report["blank_labels"], 1)
        self.assertEqual(report["duplicate_video_ids"], 1)
        self.assertFalse(report["trainable"])
        self.assertIn("news", report["case_or_space_variants"])

    def test_dataset_stats_counts_labels_and_text_lengths(self):
        df = pd.DataFrame(
            [
                {"label": "a", "text_full_norm": "short"},
                {"label": "", "text_full_norm": "a longer transcript"},
            ]
        )

        stats = dataset_stats(df)

        self.assertEqual(stats["total_rows"], 2)
        self.assertEqual(stats["labeled_rows"], 1)
        self.assertEqual(stats["unlabeled_rows"], 1)
        self.assertEqual(stats["label_counts"], {"a": 1})

    def test_parse_vtt_to_plain_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            caption_file = Path(tmpdir) / "video.en.vtt"
            caption_file.write_text(
                "\n".join(
                    [
                        "WEBVTT",
                        "",
                        "00:00:00.000 --> 00:00:02.000",
                        "<c>Hello</c> world",
                        "",
                        "00:00:02.000 --> 00:00:04.000",
                        "Hello world",
                        "",
                        "00:00:04.000 --> 00:00:06.000",
                        "Next caption &amp; more text",
                    ]
                ),
                encoding="utf-8",
            )

            self.assertEqual(parse_vtt(caption_file), "Hello world Next caption & more text")

    def test_parse_srt_to_plain_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            caption_file = Path(tmpdir) / "video.en.srt"
            caption_file.write_text(
                "\n".join(
                    [
                        "1",
                        "00:00:00,000 --> 00:00:02,000",
                        "First caption",
                        "",
                        "2",
                        "00:00:02,000 --> 00:00:04,000",
                        "<i>Second</i> caption",
                    ]
                ),
                encoding="utf-8",
            )

            self.assertEqual(parse_srt(caption_file), "First caption Second caption")

    def test_caption_scraper_uses_cached_subtitle(self):
        video_id = "abcDEF12345"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            input_csv = tmp_path / "input_links.csv"
            output_csv = tmp_path / "transcripts_raw.csv"
            cache_dir = tmp_path / "caption_cache"
            cache_dir.mkdir()
            input_csv.write_text(f"url\nhttps://www.youtube.com/watch?v={video_id}\n", encoding="utf-8")
            (cache_dir / f"{video_id}.en.vtt").write_text(
                "\n".join(
                    [
                        "WEBVTT",
                        "",
                        "00:00:00.000 --> 00:00:02.000",
                        "one two three four five six seven eight nine ten eleven",
                    ]
                ),
                encoding="utf-8",
            )

            scraper = CaptionScraper(
                CaptionScrapeConfig(
                    input_csv=input_csv,
                    output_csv=output_csv,
                    cache_dir=cache_dir,
                    langs="en.*",
                    sub_format="vtt/srt/best",
                    delay_min=0.0,
                    delay_max=0.2,
                    limit=None,
                    resume=False,
                    force=False,
                    min_words=10,
                )
            )

            record = scraper.process_single(f"https://www.youtube.com/watch?v={video_id}")

            self.assertEqual(record.status, "ok")
            self.assertEqual(record.video_id, video_id)
            self.assertIn("one two three", record.text_full)

    @unittest.skipIf(importlib.util.find_spec("playwright") is None, "playwright is not installed")
    def test_scraper_empty_queue_is_noop(self):
        from ytb_scraper import ScrapeConfig, TranscriptScraper

        with tempfile.TemporaryDirectory() as tmpdir:
            input_csv = Path(tmpdir) / "input_links.csv"
            output_csv = Path(tmpdir) / "transcripts_raw.csv"
            with input_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["url"])

            scraper = TranscriptScraper(
                ScrapeConfig(
                    site_url="https://example.com",
                    input_csv=input_csv,
                    output_csv=output_csv,
                    headless=True,
                    max_retries=1,
                    wait_timeout=1000,
                    delay_min=0.0,
                    delay_max=0.2,
                    limit=None,
                    resume=False,
                )
            )

            self.assertEqual(scraper.load_urls(), [])


if __name__ == "__main__":
    unittest.main()
