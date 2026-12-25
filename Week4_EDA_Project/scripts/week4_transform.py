"""Fit example transformations on the training period, then apply to all periods."""
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    values=[]; categories=set()
    for d in pd.read_csv(a.input,chunksize=100000):
        t=d[d.split.eq('train')]
        values.append(t.log1p_price.dropna().to_numpy())
        categories.update(t.secondary_category.dropna().astype(str).unique())
    v=np.concatenate(values)
    if not len(v): raise ValueError('No training prices')
    mean=float(v.mean()); std=float(v.std(ddof=0)) or 1.0; median=float(np.median(v))
    cats=sorted(categories); mapping={c:f'category_{i:02d}' for i,c in enumerate(cats)}
    predictors=['scaled_log_price','price_missing','price_negation_interaction','word_count',
                'has_negation','exclamation_count','month_sin','month_cos','category_unseen']+list(mapping.values())
    first=True; rows=0; unseen=0; bad=0
    for d in pd.read_csv(a.input,chunksize=100000):
        logp=d.log1p_price.fillna(median); cat=d.secondary_category.astype('string')
        f=d[['source_file','source_record','split']].copy()
        f['scaled_log_price']=(logp-mean)/std
        f['price_missing']=d.log1p_price.isna().astype(int)
        f['price_negation_interaction']=logp*d.has_negation
        for col in ['word_count','has_negation','exclamation_count','month_sin','month_cos']: f[col]=d[col]
        f['category_unseen']=(~cat.isin(cats)).astype(int)
        for c,col in mapping.items(): f[col]=cat.eq(c).fillna(False).astype(int)
        unseen+=int(f.category_unseen.sum())
        bad+=int((~np.isfinite(f[predictors].to_numpy(dtype=float))).sum())
        f.to_csv(a.out/'model_features.csv.gz',mode='w' if first else 'a',
                 compression={'method':'gzip','compresslevel':3},header=first,index=False)
        first=False; rows+=len(f)
    manifest={'fit_period':'before 2020 only','train_price_median_log':median,
              'train_log_mean':mean,'train_log_std_ddof0':std,'category_mapping':mapping,
              'predictors':predictors,'metadata_only':['source_file','source_record','split'],
              'excluded_target':'rating_target in features.csv.gz','rows':rows,
              'unseen_category_rows':unseen,'nonfinite_predictor_values':bad}
    (a.out/'transform_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if bad: raise SystemExit('Nonfinite predictors found')
    print(json.dumps({k:manifest[k] for k in ['rows','unseen_category_rows','nonfinite_predictor_values','train_log_mean','train_log_std_ddof0']},indent=2))

if __name__=='__main__': main()
