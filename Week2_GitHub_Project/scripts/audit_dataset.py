import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Audit the Sephora products and skincare reviews ZIP.")
parser.add_argument("--zip", type=Path, default=ROOT / "data" / "archive.zip", help="Path to the downloaded archive.zip")
parser.add_argument("--output", type=Path, default=ROOT / "results" / "dataset_audit.json", help="Where to save the audit JSON")
args = parser.parse_args()
ZIP = args.zip
OUT = args.output
OUT.parent.mkdir(parents=True, exist_ok=True)
CHUNK = 100_000

def jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if pd.isna(value):
        return None
    return value

with zipfile.ZipFile(ZIP) as zf:
    infos = zf.infolist()
    review_names = [x.filename for x in infos if x.filename.startswith("reviews_") and x.filename.endswith(".csv")]
    product_name = next(x.filename for x in infos if x.filename == "product_info.csv")
    result = {
        "archive": {"path": str(ZIP), "bytes": ZIP.stat().st_size},
        "archive_members": [{"name": x.filename, "bytes": x.file_size} for x in infos],
        "review_files": [],
        "review_total_rows": 0,
        "review_missing": Counter(),
        "review_rating_counts": Counter(),
        "review_exact_row_hashes": set(),
        "review_products": set(),
        "review_dates_min": None,
        "review_dates_max": None,
        "review_text_chars": {"count": 0, "sum": 0, "min": None, "max": None},
        "review_type_samples": {},
    }
    all_review_cols = None
    for name in review_names:
        info = zf.getinfo(name)
        local_rows = 0
        local_ratings = Counter()
        local_missing = Counter()
        local_types = {}
        with zf.open(name) as stream:
            for chunk in pd.read_csv(stream, chunksize=CHUNK, low_memory=False):
                rows = len(chunk)
                local_rows += rows
                result["review_total_rows"] += rows
                cols = list(chunk.columns)
                if all_review_cols is None:
                    all_review_cols = cols
                elif cols != all_review_cols:
                    raise ValueError(f"Column mismatch in {name}")
                if not local_types:
                    local_types = {c: str(t) for c, t in chunk.dtypes.items()}
                miss = chunk.isna().sum()
                for c, n in miss.items():
                    local_missing[c] += int(n)
                    result["review_missing"][c] += int(n)
                if "rating" in chunk:
                    counts = chunk["rating"].value_counts(dropna=False)
                    for k, v in counts.items():
                        local_ratings[str(k)] += int(v)
                        result["review_rating_counts"][str(k)] += int(v)
                if "product_id" in chunk:
                    result["review_products"].update(chunk["product_id"].dropna().astype(str).unique())
                if "submission_time" in chunk:
                    dates = pd.to_datetime(chunk["submission_time"], errors="coerce")
                    lo, hi = dates.min(), dates.max()
                    if pd.notna(lo) and (result["review_dates_min"] is None or lo.isoformat() < result["review_dates_min"]):
                        result["review_dates_min"] = lo.isoformat()
                    if pd.notna(hi) and (result["review_dates_max"] is None or hi.isoformat() > result["review_dates_max"]):
                        result["review_dates_max"] = hi.isoformat()
                if "review_text" in chunk:
                    lengths = chunk["review_text"].dropna().astype(str).str.len()
                    st = result["review_text_chars"]
                    if len(lengths):
                        st["count"] += len(lengths)
                        st["sum"] += int(lengths.sum())
                        mn, mx = int(lengths.min()), int(lengths.max())
                        st["min"] = mn if st["min"] is None else min(st["min"], mn)
                        st["max"] = mx if st["max"] is None else max(st["max"], mx)
                hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype="uint64")
                result["review_exact_row_hashes"].update(map(int, hashes))
        result["review_files"].append({
            "name": name, "bytes": info.file_size, "rows": local_rows,
            "columns": all_review_cols, "dtype_sample": local_types,
            "missing": dict(local_missing), "rating_counts": dict(local_ratings),
        })
    result["review_columns"] = all_review_cols
    result["review_duplicate_rows_by_full_row_hash"] = result["review_total_rows"] - len(result["review_exact_row_hashes"])
    result["review_unique_product_ids"] = len(result["review_products"])
    result.pop("review_products")
    result.pop("review_exact_row_hashes")

    with zf.open(product_name) as stream:
        products = pd.read_csv(stream, low_memory=False)
    product_summary = {
        "name": product_name,
        "bytes": zf.getinfo(product_name).file_size,
        "rows": len(products),
        "columns": list(products.columns),
        "dtypes": {c: str(t) for c, t in products.dtypes.items()},
        "missing": {c: int(v) for c, v in products.isna().sum().items()},
        "exact_duplicate_rows": int(products.duplicated().sum()),
        "unique_product_id": int(products["product_id"].nunique(dropna=True)) if "product_id" in products else None,
        "unique_brand_name": int(products["brand_name"].nunique(dropna=True)) if "brand_name" in products else None,
        "primary_category_counts": {str(k): int(v) for k, v in products["primary_category"].value_counts(dropna=False).items()} if "primary_category" in products else {},
        "secondary_category_counts_top20": {str(k): int(v) for k, v in products["secondary_category"].value_counts(dropna=False).head(20).items()} if "secondary_category" in products else {},
    }
    result["product_summary"] = product_summary
    result["review_rating_counts"] = dict(result["review_rating_counts"])
    result["review_missing"] = dict(result["review_missing"])
    result["review_duplicate_rows_by_full_row_hash"] = int(result["review_duplicate_rows_by_full_row_hash"])
    result["review_unique_product_ids"] = int(result["review_unique_product_ids"])
    result["review_dates"] = {"min": result["review_dates_min"], "max": result["review_dates_max"]}
    st = result["review_text_chars"]
    result["review_text_chars"]["mean"] = st["sum"] / st["count"] if st["count"] else None
    result.pop("review_dates_min")
    result.pop("review_dates_max")

OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k not in {"review_files"}}, indent=2, ensure_ascii=False))
print("\nPER FILE:")
for f in result["review_files"]:
    print(f"{f['name']}: {f['rows']:,} rows; missing review_text={f['missing'].get('review_text',0):,}; ratings={f['rating_counts']}")
