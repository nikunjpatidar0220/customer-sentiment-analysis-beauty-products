import json, gzip, zipfile, hashlib, html, re, unicodedata, argparse
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description='Compare beauty review files descriptively.')
parser.add_argument('--sephora', type=Path, required=True)
parser.add_argument('--amazon', type=Path, required=True)
parser.add_argument('--ulta', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
SEPHORA, AMAZON, ULTA = args.sephora, args.amazon, args.ulta

def clean_text(s):
    s = s.astype('string').map(lambda x: unicodedata.normalize('NFKC', html.unescape(x)) if pd.notna(x) else x)
    return s.str.replace(r'(?i)<br\s*/?>', ' ', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip().replace('', pd.NA)

class Profile:
    def __init__(self):
        self.n=0; self.ratings=Counter(); self.missing=0; self.invalid=0; self.bad_dates=0
        self.products=set(); self.lengths=[]; self.years=Counter(); self.year_ratings={}
        self.text_ratings=Counter(); self.window_text_ratings=Counter()
    def add(self, rating, text, date, product):
        rating=pd.to_numeric(rating,errors='coerce'); text=clean_text(text)
        date=pd.to_datetime(date,errors='coerce',utc=True,format='mixed')
        valid=rating.isin([1,2,3,4,5]); self.n+=len(rating)
        self.invalid+=int((~valid).sum()); self.missing+=int(text.isna().sum()); self.bad_dates+=int(date.isna().sum())
        self.ratings.update({str(int(k)):int(v) for k,v in rating[valid].value_counts().items()})
        eligible=valid & text.notna()
        self.text_ratings.update({str(int(k)):int(v) for k,v in rating[eligible].value_counts().items()})
        window=eligible & date.dt.year.between(2015,2017)
        self.window_text_ratings.update({str(int(k)):int(v) for k,v in rating[window].value_counts().items()})
        self.products.update(product.dropna().astype(str).unique())
        self.lengths.append(text.dropna().str.len().to_numpy(dtype=np.int64))
        years=date.dt.year
        self.years.update({str(int(k)):int(v) for k,v in years.dropna().value_counts().items()})
        tab=pd.crosstab(years,rating.where(valid))
        for y,row in tab.iterrows():
            c=self.year_ratings.setdefault(str(int(y)),Counter())
            c.update({str(int(k)):int(v) for k,v in row.items() if v})
    def finish(self):
        a=np.concatenate(self.lengths)
        return dict(rows=self.n,unique_products=len(self.products),missing_text=self.missing,
                    invalid_ratings=self.invalid,invalid_dates=self.bad_dates,ratings=dict(self.ratings),
                    text_ratings=dict(self.text_ratings),window_2015_2017_text_ratings=dict(self.window_text_ratings),
                    text_length=dict(n=len(a),mean=float(a.mean()),q1=float(np.quantile(a,.25)),
                                     median=float(np.median(a)),q3=float(np.quantile(a,.75))),
                    year_min=min(map(int,self.years)),year_max=max(map(int,self.years)),
                    year_counts=dict(self.years),year_ratings={k:dict(v) for k,v in self.year_ratings.items()})

profiles={k:Profile() for k in ['Sephora','Amazon 5-core','Ulta']}
with zipfile.ZipFile(SEPHORA) as z:
    for name in sorted(n for n in z.namelist() if n.startswith('reviews_') and n.endswith('.csv')):
        with z.open(name) as f:
            for d in pd.read_csv(f,usecols=['rating','review_text','submission_time','product_id'],chunksize=100000,low_memory=False):
                profiles['Sephora'].add(d.rating,d.review_text,d.submission_time,d.product_id)
with gzip.open(AMAZON,'rt',encoding='utf-8') as f:
    for d in pd.read_json(f,lines=True,chunksize=50000):
        profiles['Amazon 5-core'].add(d.overall,d.reviewText,d.reviewTime,d.asin)
for d in pd.read_csv(ULTA,usecols=['unique_review_id','product_link_id','rating','comments','created_date'],
                     dtype={'comments':'string'},chunksize=50000,low_memory=False):
    profiles['Ulta'].add(d.rating,d.comments,d.created_date,d.product_link_id)
results={k:v.finish() for k,v in profiles.items()}
for v in results.values():
    c=np.array([v['ratings'].get(str(i),0) for i in range(1,6)])
    v['rating_mean']=float(c@np.arange(1,6)/c.sum())
    v['proxy_shares']={'low':float(c[:2].sum()/c.sum()),'middle':float(c[2]/c.sum()),'high':float(c[3:].sum()/c.sum())}
comparisons=[]
for a,b in [('Sephora','Amazon 5-core'),('Sephora','Ulta'),('Amazon 5-core','Ulta')]:
    t=np.array([[results[k]['ratings'].get(str(i),0) for i in range(1,6)] for k in [a,b]],dtype=float)
    expected=t.sum(axis=1)[:,None]*t.sum(axis=0)[None,:]/t.sum()
    chi=float(((t-expected)**2/expected).sum())
    comparisons.append(dict(a=a,b=b,chi_square=chi,df=4,cramers_v=float(np.sqrt(chi/t.sum())),
                            total_variation=float(abs(t[0]/t[0].sum()-t[1]/t[1].sum()).sum()/2)))
out={'profiles':results,'comparisons':comparisons,'sha256':{p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in [SEPHORA,AMAZON,ULTA]}}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(out,indent=2),encoding='utf-8')
for k,v in results.items(): print(k, {x:v[x] for x in ['rows','unique_products','missing_text','invalid_ratings','invalid_dates','year_min','year_max','rating_mean','proxy_shares','text_length']},flush=True)
print(comparisons,flush=True)
