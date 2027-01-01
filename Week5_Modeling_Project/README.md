# Week 5 Predictive Modeling and Algorithm Selection

This project compares a prior baseline, logistic regression, a decision tree and logistic regression with text features for the Customer Sentiment Analysis for Beauty Products internship.

## Experiment

The positive class is a 1 or 2 star rating. The model uses review text and metadata after submission. Ratings are a proxy for sentiment. A deterministic hash selected approximately 20% of the Week 4 analysis view. Training covers dates before 2020, validation covers 2020–2021 and testing covers 2022 onward.

The text model was selected using validation average precision. Its threshold maximized validation F2. The held out sample contained 48,703 reviews. Test average precision was 0.794, precision 55.63% and recall 90.25%. See results/model_results.json for all comparisons and results/diagnostics.json for the training gap and subgroup checks.

## Files

* scripts/export_clean_sephora.py builds the Week 3 text view.
* scripts/week4_eda.py builds the Week 4 feature view.
* scripts/week5_model.py trains and evaluates the candidate models.
* scripts/week5_diagnostics.py examines the frozen selected model.
* scripts/week5_figures.py creates the figures.
* results contains aggregate results and input fingerprints.

## Reproduce

Use Python 3.12 and install the pinned dependencies with the command below. The source archive is available from the Sephora dataset page. Place the original ZIP at data/archive.zip. The source and generated review text are excluded from this repository.

    python -m pip install -r requirements.txt
    python scripts/export_clean_sephora.py --zip data/archive.zip --output data/clean.csv.gz --log results/run/clean_log.json
    python scripts/week4_eda.py --clean data/clean.csv.gz --archive data/archive.zip --out results/run/week4
    python scripts/week5_model.py --features results/run/week4/features.csv.gz --clean data/clean.csv.gz --out results/run/model --save-model
    python scripts/week5_diagnostics.py --features results/run/week4/features.csv.gz --clean data/clean.csv.gz --model results/run/model/selected_model.joblib --results results/run/model/model_results.json --out results/run/model/diagnostics.json
    python scripts/week5_figures.py --results results/run/model/model_results.json --out results/run/figures

The full source processing requires free disk space. The fitted model is saved locally when --save-model is used. Keep generated data and model files out of public repositories. Results can vary across platforms and library versions.

## Source and limits

Sephora Products and Skincare Reviews https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews

The model is a research example for ranking reviews when ratings are hidden. It is not a forecast of sales or an independent measurement of sentiment. Products and near duplicate text can cross time partitions. Text may explicitly mention star ratings. Validate on new time periods and human labels before a pilot.
