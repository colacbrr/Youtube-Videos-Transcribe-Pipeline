# Manual Stage 1 Workflow

This project no longer runs the Stage 1 pipeline through GitHub Actions. Run the workflow locally when you want to refresh transcripts or models.

## 1. Check The Environment

```bash
python3 pipeline.py doctor
```

Use strict mode when you want the command to fail on warnings:

```bash
python3 pipeline.py doctor --strict
```

## 2. Queue Videos

Add YouTube URLs to `data/input/input_links.csv` under the `url` header.

## 3. Scrape Transcripts

Prefer the direct caption backend first:

```bash
python3 pipeline.py scrape-captions --resume
```

It uses `yt-dlp` to fetch available caption tracks without downloading video or audio. Subtitle files are cached under `data/raw/caption_cache/`.

Use the Playwright transcript-service scraper only as a fallback:

```bash
python3 pipeline.py scrape --headless --resume
```

Successful URLs are removed from `data/input/input_links.csv`. Failed URLs stay queued and a failure report is written under `logs/`.

## 4. Rebuild Processed Datasets

```bash
python3 pipeline.py stage
```

This runs normalization, transcript combination, and labeled/unlabeled dataset export.

## 5. Review Labels

```bash
python3 pipeline.py stats
python3 pipeline.py check-labels
```

Edit `data/processed/labeled_transcripts.csv` to add or fix labels. Keep label casing and spacing consistent.

## 6. Train Models

```bash
python3 pipeline.py train-baseline
python3 pipeline.py train-lstm
```

Reports are written to `reports/`. Model artifacts are written to `artifacts/`.

## 7. Back Up Important Outputs

Back up these paths after labeling or training:

```text
data/processed/
artifacts/
reports/
```

The `Makefile` provides shortcuts for the same commands, for example `make doctor`, `make stage`, `make baseline`, and `make test`.
