# YouTube Videos Transcribe Pipeline

Portfolio case study: https://cristiancolacel.com/projects/youtube-transcript-pipeline

## Overview
- Automate transcript extraction for a curated list of YouTube URLs.
- Normalise, deduplicate, and split transcripts into labelled vs. to-label corpora.
- Train and benchmark TF-IDF + Logistic Regression and Bidirectional LSTM classifiers.
- Keep scraped transcripts, model artifacts, reports, and logs local so the public repository contains code and schema only.

## Public Repo Data Policy
- This repository intentionally ships empty CSV scaffolds, not scraped transcript datasets.
- Runtime outputs in `data/raw/`, `logs/`, `reports/`, `artifacts/`, and `backup/` are ignored by git.
- Make sure you have the right to process and store transcripts for your use case.
- Prefer `scrape-captions` first; it fetches available caption tracks with `yt-dlp` without downloading video or audio.

## How To Use
1. **Queue videos**  
   Add new URLs to `data/input/input_links.csv` (one per line under the `url` header).

2. **Scrape transcripts**  
   ```bash
   python3 pipeline.py scrape-captions --resume
   ```  
   - Successful downloads are removed from `input_links.csv`.  
   - Failed URLs remain for later retries; check the CSV generated in `logs/`.
   - Use `python3 pipeline.py scrape --headless --resume` only as a fallback for the Playwright transcript-service scraper.

3. **Build datasets**  
   ```bash
   python3 pipeline.py stage
   ```  
   This normalises the latest scrape, combines transcripts, and refreshes:
   - `data/processed/labeled_transcripts.csv`
   - `data/processed/unlabeled_transcripts.csv`

4. **Label content**  
   Open `data/processed/labeled_transcripts.csv`, fill or edit the `label` column, and save the file.  
   Any rows without a label automatically appear in `data/processed/unlabeled_transcripts.csv`.

5. **Train models**  
   ```bash
   python3 pipeline.py train-baseline
   python3 pipeline.py train-lstm
   ```  
   Metric reports land in `reports/`; model artifacts (tokeniser, weights, pipeline) land in `artifacts/`.

6. **Review & iterate**  
   Use the confusion matrices and JSON summaries in `reports/` to plan the next labelling sprint or model tweak.  
   Stage 2 can now focus on class design, semi-supervised strategies, and richer architectures.

## Environment Setup
1. **Python**: 3.10+ recommended.
2. **Install dependencies**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Install Playwright browser** (first run only):
   ```bash
   python3 -m playwright install --with-deps chromium
   ```
4. (Optional) Install GPU-enabled TensorFlow if you plan to train on CUDA.

## Key Commands
```bash
# Check local setup and dataset readiness
python3 pipeline.py doctor
python3 pipeline.py stats
python3 pipeline.py check-labels

# Preferred direct-caption backend using yt-dlp
python3 pipeline.py scrape-captions --resume

# Fallback Playwright transcript-service scraper
python3 pipeline.py scrape --headless --resume

# Normalise + combine + rebuild datasets
python3 pipeline.py stage

# Individual steps (useful for debugging)
python3 pipeline.py normalize
python3 pipeline.py combine
python3 pipeline.py dataset

# Train models
python3 pipeline.py train-baseline
python3 pipeline.py train-lstm
```

## Data Layout
```
data/
  input/
    input_links.csv           # URLs waiting for transcripts (emptied as they are processed)
  raw/                        # transient normalised/combined CSVs (ignored by git)
  processed/
    labeled_transcripts.csv   # canonical labelled corpus (edit labels here)
    unlabeled_transcripts.csv # transcripts awaiting labels
logs/                         # scraper logs + failed URL CSVs
artifacts/                    # saved models, tokenisers, encoders
reports/                      # JSON metric summaries, confusion matrices, training history
```

## File & Folder Highlights
- `pipeline.py` — orchestrates scraping, processing, dataset assembly, and training.
- `ytb_scraper.py` — Playwright automation with retries, polite pacing, and automatic queue pruning.
- `ytb_caption_scraper.py` — optional direct caption-track backend using `yt-dlp` with local subtitle caching.
- `post_process.py` — converts raw scrape output into the unified schema.
- `combine_transcripts.py` — deduplicates normalised transcripts and writes `data/raw/transcripts_combined.csv`.
- `make_dataset.py` — merges combined transcripts with existing labels to refresh processed datasets.
- `train_baseline.py` / `train_lstm.py` — scripted training runs with reproducible configs and metric exports.
- `Makefile` — local shortcuts such as `make doctor`, `make stage`, `make baseline`, and `make test`.
- `docs/manual_workflow.md` — manual refresh runbook now that the GitHub Actions workflow has been removed.
- `src/yt_pipeline/` — shared utilities (paths, logging, normalisation, dataset helpers, YouTube parsing).

## Security & Data Handling
- Only CSV scaffolds in `data/input/` and `data/processed/` are tracked.
- Treat transcripts as sensitive text. Keep real transcript datasets out of public commits.
- Respect YouTube, caption provider, and third-party transcript service terms. The scraper runs single-threaded with delays and local caching.
- Schedule off-site backups for `data/processed/`, `artifacts/`, and `reports/` so training history survives machine failures.

## Troubleshooting
- **Caption misses**: not every public video exposes downloadable captions. Try another language selector with `--langs`, or fall back to manual import.
- **Captcha / rate limits**: prefer `scrape-captions`; if using the Playwright fallback, rerun without `--headless` or slow the delays (`--delay-min`, `--delay-max`).
- **Empty datasets**: make sure `python3 pipeline.py stage` ran after scraping. It creates the processed CSVs.
- **Stratification errors**: every label needs at least two samples; lower `--test-size` / `--validation-size` or label more data.
- **TensorFlow install issues**: you can skip `train_lstm.py` until the environment is ready; the TF-IDF baseline remains available.
# Youtube-Videos-Transcribe-Pipeline
