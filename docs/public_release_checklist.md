# Public Release Checklist

Before pushing this repository publicly:

- Confirm `data/raw/`, `logs/`, `reports/`, `artifacts/`, and `backup/` are absent or ignored.
- Confirm `data/processed/*.csv` contain only headers unless you intend to publish the dataset.
- Run `python3 pipeline.py doctor`.
- Run `make test`.
- Choose and add a license if other people should be allowed to reuse the code.
- Review notebooks for outputs or dataset paths that should not be public.
- Push to the intended remote:

```bash
git remote add origin git@github.com:colacbrr/Youtube-Videos-Transcribe-Pipeline.git
git branch -M main
git push -u origin main
```
