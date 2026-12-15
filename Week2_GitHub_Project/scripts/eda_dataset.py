import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Create initial descriptive summaries and charts.")
parser.add_argument("--zip", type=Path, default=ROOT / "data" / "archive.zip", help="Path to the downloaded archive.zip")
parser.add_argument("--output-dir", type=Path, default=ROOT / "results", help="Folder for JSON summaries and charts")
args = parser.parse_args()
ZIP = args.zip
WORK = args.output_dir
PLOTS = WORK / "charts"
PLOTS.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP) as zf:
    product = pd.read_csv(zf.open("product_info.csv"), low_memory=False)
    product["product_id"] = product["product_id"].astype(str)
    review_files = [n for n in zf.namelist() if n.startswith("reviews_") and n.endswith(".csv")]
    category_map = product.drop_duplicates("product_id").set_index("product_id")
    rating_counts = Counter()
    primary_counts = Counter()
    secondary_counts = Counter()
    review_product_counts = Counter()
    review_product_category_missing = 0
    length_values = []
    review_rows = 0
    missing = Counter()
    min_date = None
    max_date = None
    invalid_rating = 0
    for name in review_files:
        with zf.open(name) as stream:
            for df in pd.read_csv(stream, chunksize=100_000, low_memory=False):
                review_rows += len(df)
                missing.update({c:int(v) for c,v in df.isna().sum().items()})
                rating_counts.update({str(k):int(v) for k,v in df["rating"].value_counts(dropna=False).items()})
                invalid_rating += int((~df["rating"].isin([1,2,3,4,5])).sum())
                ids = df["product_id"].astype(str)
                review_product_counts.update(ids.value_counts().to_dict())
                lengths = df["review_text"].dropna().astype(str).str.len().to_numpy()
                if len(lengths): length_values.append(lengths)
                d = pd.to_datetime(df["submission_time"], errors="coerce")
                lo, hi = d.min(), d.max()
                if pd.notna(lo) and (min_date is None or lo < min_date): min_date = lo
                if pd.notna(hi) and (max_date is None or hi > max_date): max_date = hi
                joined = pd.DataFrame({"product_id":ids}).join(category_map[["primary_category","secondary_category"]], on="product_id")
                primary_counts.update(joined["primary_category"].fillna("[Unmatched]").astype(str).value_counts().to_dict())
                secondary_counts.update(joined["secondary_category"].fillna("[Unmatched]").astype(str).value_counts().to_dict())
                review_product_category_missing += int(joined["primary_category"].isna().sum())
    lengths = np.concatenate(length_values)
    rating_series = pd.Series(rating_counts, dtype="int64")
    rating_series.index = rating_series.index.astype(int)
    rating_series = rating_series.sort_index()
    total = int(rating_series.sum())
    mean_rating = float(sum(int(k)*int(v) for k,v in rating_series.items()) / total)
    sentiment = {
        "positive_rating_4_5": int(rating_series.loc[[4,5]].sum()),
        "positive_pct": float(rating_series.loc[[4,5]].sum()/total*100),
        "neutral_rating_3": int(rating_series.loc[3]),
        "neutral_pct": float(rating_series.loc[3]/total*100),
        "negative_rating_1_2": int(rating_series.loc[[1,2]].sum()),
        "negative_pct": float(rating_series.loc[[1,2]].sum()/total*100),
    }
    summary = {
        "review_rows": review_rows,
        "rating_distribution": {str(int(k)):int(v) for k,v in rating_series.items()},
        "mean_rating": mean_rating,
        "sentiment_proxy_from_rating": sentiment,
        "valid_rating_1_to_5": total-invalid_rating,
        "invalid_rating_count": invalid_rating,
        "review_date_min": min_date.strftime("%Y-%m-%d"),
        "review_date_max": max_date.strftime("%Y-%m-%d"),
        "review_text_character_length": {
            "n_nonmissing": int(len(lengths)), "mean": float(lengths.mean()),
            "median": float(np.median(lengths)), "p25": float(np.percentile(lengths,25)),
            "p75": float(np.percentile(lengths,75)), "max": int(lengths.max()),
        },
        "review_fields_missing": {c:{"count":int(n),"pct":float(n/review_rows*100)} for c,n in missing.items()},
        "product_join": {
            "review_unique_product_ids": int(len(review_product_counts)),
            "matching_unique_product_ids": int(len(set(review_product_counts).intersection(set(product["product_id"])))),
            "review_rows_unmatched_to_product_table": int(review_product_category_missing),
            "review_primary_categories": {k:int(v) for k,v in primary_counts.most_common()},
            "review_secondary_categories_top20": {k:int(v) for k,v in secondary_counts.most_common(20)},
        },
        "top_products_by_review_count": [
            {"product_id":str(pid),"product_name":str(category_map.loc[pid,"product_name"]) if pid in category_map.index else None,"reviews":int(count)}
            for pid,count in review_product_counts.most_common(10)
        ],
    }
    (WORK/"eda_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")

font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 19)
title_font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 26)
def fresh(title):
    im=Image.new("RGB",(1200,700),"white")
    d=ImageDraw.Draw(im)
    d.text((600,28),title,fill="#263746",font=title_font,anchor="mt")
    return im,d
def bar_chart(labels, values, filename, title, xlabel):
    im,d=fresh(title)
    left,right,top,bottom=105,1150,100,590
    d.line((left,top,left,bottom),fill="#52606D",width=2)
    d.line((left,bottom,right,bottom),fill="#52606D",width=2)
    maximum=max(values) if values else 1
    for tick in range(5):
        val=maximum*tick/4
        y=bottom-int((bottom-top)*tick/4)
        d.line((left,y,right,y),fill="#E3E8EC",width=1)
        d.text((left-12,y),f"{val:,.0f}",fill="#52606D",font=font,anchor="rm")
    slot=(right-left)/max(1,len(labels))
    barw=min(115,slot*.62)
    for i,(label,val) in enumerate(zip(labels,values)):
        x=left+slot*(i+.5)
        h=(bottom-top)*(val/maximum)
        d.rounded_rectangle((x-barw/2,bottom-h,x+barw/2,bottom),radius=7,fill="#567D9A")
        d.text((x,bottom+16),str(label),fill="#263746",font=font,anchor="mt")
        d.text((x,bottom-h-9),f"{val:,}",fill="#263746",font=font,anchor="ms")
    d.text(((left+right)//2,650),xlabel,fill="#263746",font=font,anchor="mt")
    im.save(PLOTS/filename)

bar_chart([str(int(x)) for x in rating_series.index], [int(x) for x in rating_series.values],
          "rating_distribution.png", "Customer Ratings in the Sephora Review Dataset", "Star rating (1-5)")

# Histogram is limited to the first 2,000 characters so the central distribution is legible.
hist, edges = np.histogram(lengths, bins=np.linspace(0,2000,21))
im,d=fresh("Review Text Length (Characters)")
left,right,top,bottom=105,1150,100,590
d.line((left,top,left,bottom),fill="#52606D",width=2)
d.line((left,bottom,right,bottom),fill="#52606D",width=2)
mx=max(hist) if len(hist) else 1
for tick in range(5):
    y=bottom-int((bottom-top)*tick/4)
    d.line((left,y,right,y),fill="#E3E8EC",width=1)
    d.text((left-12,y),f"{mx*tick/4:,.0f}",fill="#52606D",font=font,anchor="rm")
slot=(right-left)/len(hist)
for i,val in enumerate(hist):
    x0=left+i*slot+2
    h=(bottom-top)*(val/mx)
    d.rectangle((x0,bottom-h,left+(i+1)*slot-2,bottom),fill="#6D9B86")
for x in range(0,2001,250):
    px=left+(right-left)*x/2000
    d.text((px,bottom+12),str(x),fill="#263746",font=font,anchor="mt")
d.text(((left+right)//2,650),"Characters per review (reviews longer than 2,000 characters omitted from plot)",fill="#263746",font=font,anchor="mt")
im.save(PLOTS/"review_length.png")

cats = pd.Series(dict(secondary_counts)).sort_values(ascending=False).head(8).sort_values()
im,d=fresh("Review Records by Top Skincare Subcategory")
left,right,top,bottom=300,1150,105,600
maximum=int(cats.max()) if len(cats) else 1
for tick in range(5):
    x=left+int((right-left)*tick/4)
    d.line((x,top,x,bottom),fill="#E3E8EC",width=1)
    d.text((x,bottom+18),f"{maximum*tick/4:,.0f}",fill="#52606D",font=font,anchor="mt")
rowh=(bottom-top)/max(1,len(cats))
for i,(label,val) in enumerate(cats.items()):
    y=top+rowh*(i+.5)
    d.text((left-12,y),str(label),fill="#263746",font=font,anchor="rm")
    width=(right-left)*int(val)/maximum
    d.rounded_rectangle((left,y-12,left+width,y+12),radius=6,fill="#A886B5")
    d.text((left+width+8,y),f"{int(val):,}",fill="#263746",font=font,anchor="lm")
d.text(((left+right)//2,650),"Number of review records",fill="#263746",font=font,anchor="mt")
im.save(PLOTS/"review_categories.png")
print(json.dumps(summary,indent=2,ensure_ascii=False))
