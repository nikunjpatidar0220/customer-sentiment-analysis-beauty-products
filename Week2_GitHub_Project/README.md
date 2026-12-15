# Week 2: Sephora Beauty Reviews Data Audit

This project supports the Week 2 report for **Customer Sentiment Analysis for Beauty Products**. It audits the supplied Sephora product and skincare review archive and produces descriptive quality summaries and charts using Python, pandas, NumPy, and Pillow.

## Audited dataset

The supplied Kaggle archive contained one product table and five review CSVs: 8,494 product rows and 1,094,411 review rows in total. The results in `results/` are aggregate outputs from that audit. The raw archive is intentionally not included in this repository because review records contain reviewer IDs and self-reported profile fields.

Dataset source: [Sephora Products and Skincare Reviews (Kaggle)](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews). Obtain the archive from the source and place it at `data/archive.zip` (or pass a different path with `--zip`). Check the source page for its current access and attribution terms.

## Run

```bash
python -m pip install -r requirements.txt
python scripts/audit_dataset.py
python scripts/eda_dataset.py
```

To use a different archive location:

```bash
python scripts/audit_dataset.py --zip "path/to/archive.zip"
python scripts/eda_dataset.py --zip "path/to/archive.zip"
```

The audit script writes `results/dataset_audit.json`. The EDA script writes `results/eda_summary.json` and three charts under `results/charts/`.

## Interpretation limits

Rating-derived groups (4–5, 3, and 1–2 stars) are descriptive proxies only; they are not a text sentiment model. The review text has not been classified by NLP in this Week 2 audit. Amazon All_Beauty is discussed in the report from published source-level counts only; its files were not downloaded or empirically compared here.

## Contents

- `scripts/`: reproducible audit and initial EDA scripts
- `results/`: aggregate JSON summaries and charts
- `requirements.txt`: Python package requirements
- `data/`: place the downloaded archive here locally; do not commit it
