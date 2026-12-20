# Week 3 beauty review cleaning and comparison

This project contains the scripts and aggregate results for the Week 3 report. It uses Python 3.11 or newer, pandas and NumPy. The original source files and cleaned review text are not included.

## Sources

* Sephora archive, downloaded from https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews . Keep the ZIP intact.
* Amazon 2018 All Beauty 5-core, https://nijianmo.github.io/amazon/ . Download the All Beauty 5-core JSON.gz file from the official data page.
* Ulta creator-cleaned CSV, https://github.com/zara-sarkar/Luxxify-Makeup-Recommender . Use cleaned_makeup_reviews.csv from that repository. The creator also links its Kaggle source.

Check source terms before downloading or sharing. The hashes in results/feedback_metrics.json identify the files used in this report. File names may differ when you download them.

## Run locally

Install dependencies with `python -m pip install -r requirements.txt`. Put the source files in a local data folder or substitute their paths in the commands below.

```text
python scripts/export_clean_sephora.py --zip data/archive.zip --output results/clean.csv.gz --log results/clean_log.json
python scripts/feedback_analysis.py --sephora data/archive.zip --amazon data/amazon5.json.gz --ulta data/cleaned_makeup_reviews.csv --output results/comparison.json
```

Run commands from the project folder. Processing the full archive takes time and requires free disk space. The export retains source references and flags. It excludes blank text and invalid ratings. The default $117.50 price fence is the descriptive threshold from the audited source. Set --price-fence explicitly if using another threshold. The duplicate flag uses normalized key hashes and requires review.

## Results and limits

The comparison reports valid rating distributions, normalized text availability, text lengths and shared-year counts. It uses Pearson chi-square, Cramér's V and total variation for descriptive comparisons. The sources have different collection methods and product mixes. Ratings are a sentiment proxy. Product-level dependence limits inference.

The exported text can contain personal information. Review it before sharing. Do not publish raw files, cleaned review text or credentials in a public repository without checking permissions and privacy.
