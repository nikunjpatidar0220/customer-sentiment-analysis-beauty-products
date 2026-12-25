"""Validate the saved feature file independently of the feature-generation pass."""
import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--features',type=Path,required=True)
    ap.add_argument('--summary',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    expected=json.loads(a.summary.read_text(encoding='utf-8'))
    counts=Counter(); last={}; split_counts=Counter()
    for d in pd.read_csv(a.features,chunksize=100000,low_memory=False):
        counts['rows']+=len(d)
        for name,g in d.groupby('source_file',sort=False):
            v=g.source_record.to_numpy()
            counts['key_order_errors']+=int(np.any(np.diff(v)<=0) or (name in last and v[0]<=last[name]))
            last[name]=int(v[-1])
        date=pd.to_datetime(d.review_date,errors='coerce')
        price=pd.to_numeric(d.price_usd,errors='coerce')
        expected_split=np.select([date<'2020-01-01',date<'2022-01-01'],['train','validation'],default='test')
        expected_band=pd.cut(price,[-np.inf,25,62,np.inf],labels=['up_to_25','25_to_62','over_62']).astype('string')
        counts['invalid_target']+=int((~d.rating_target.isin([1,2,3,4,5])).sum())
        counts['invalid_date']+=int(date.isna().sum())
        counts['split_errors']+=int((d.split.to_numpy()!=expected_split).sum())
        counts['band_errors']+=int((d.price_band.astype('string').fillna('missing')!=expected_band.fillna('missing')).sum())
        counts['log_errors']+=int((~np.isclose(d.log1p_price,np.log1p(price),equal_nan=True,atol=1e-10)).sum())
        counts['cycle_errors']+=int((~np.isclose(d.month_sin**2+d.month_cos**2,1,atol=1e-10)).sum())
        counts['invalid_counts']+=int(((d.word_count<0)|(d.text_chars<0)|(d.word_count>d.text_chars)|(d.exclamation_count<0)).sum())
        counts['invalid_binary']+=int((~d.has_negation.isin([0,1])|~d.price_iqr_flag.isin([0,1])|(d.duplicate_candidate!=0)).sum())
        counts['missing_category']+=int((d.primary_category.isna()|d.secondary_category.isna()).sum())
        counts['flag_errors']+=int((d.price_iqr_flag.astype(bool)!=price.gt(117.5)).sum())
        split_counts.update(d.split.value_counts().to_dict())
    checks={k:v==0 for k,v in counts.items() if k!='rows'}
    checks['row_count_matches']=counts['rows']==expected['checks']['analysis_rows']
    checks['split_counts_match']=dict(split_counts)==expected['split_counts']
    result={'counts':dict(counts),'split_counts':dict(split_counts),'checks_pass':checks}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if not all(checks.values()): raise SystemExit('Feature validation failed')

if __name__=='__main__': main()
