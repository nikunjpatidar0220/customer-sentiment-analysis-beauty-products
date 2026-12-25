# Week 4 Exploratory Data Analysis and Feature Engineering

This project explores cleaned Sephora skincare reviews and creates example features for the Customer Sentiment Analysis for Beauty Products internship project.

## Results

The Week 3 text view contained 1,092,967 rows. The Week 4 analysis excluded 517 repeated-key candidates, leaving 1,092,450 reviews. High-price flags were retained. The results folder contains aggregate summaries and validation logs. Figures show subcategory, year, price and wording comparisons.

## Files

* scripts/export_clean_sephora.py creates the Week 3 cleaned text view.
* scripts/week4_eda.py creates descriptive summaries and example features.
* scripts/week4_validate.py checks the saved feature view.
* scripts/week4_transform.py fits scaling and category encoding on the pre-2020 training period.
* scripts/week4_validate_transform.py checks the transformed output.
* results contains measured summaries, validation results and the fitted transformation manifest.
* figures contains the figures used in the report.

## Reproduce locally

Use Python 3.11 or newer. Download the source ZIP from the dataset page below and place it at data/archive.zip. The ZIP must contain product_info.csv and the reviews CSV files. Source data is not included here.

Run from this project folder:

    python -m pip install -r requirements.txt
    python scripts/export_clean_sephora.py --zip data/archive.zip --output data/clean.csv.gz --log results/clean_log.json
    python scripts/week4_eda.py --clean data/clean.csv.gz --archive data/archive.zip --out results/run
    python scripts/week4_validate.py --features results/run/features.csv.gz --summary results/run/eda_summary.json --output results/run/validation.json
    python scripts/week4_transform.py --input results/run/features.csv.gz --out results/run/transformed
    python scripts/week4_validate_transform.py --features results/run/features.csv.gz --transformed results/run/transformed/model_features.csv.gz --manifest results/run/transformed/transform_manifest.json --output results/run/transform_validation.json

Processing the full archive needs time and free disk space. The generated feature view includes a rating target for joining labels. The transformed model feature file contains predictor columns listed in its manifest plus source keys and split metadata. Exclude metadata from model inputs. No predictive model was trained.

## Interpretation

Rating groups are proxies for sentiment. Reviews are self-selected and may be correlated within products. The catalog can reflect a later snapshot. The full-file price bands and outlier fence are descriptive. Fit any learned thresholds on training data only for predictive work. Review flagged records before changing source data.

## Source

Sephora Products and Skincare Reviews: https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews

Review source terms before sharing data. Raw and cleaned review text are excluded from this package. Avoid publishing private data or credentials.
