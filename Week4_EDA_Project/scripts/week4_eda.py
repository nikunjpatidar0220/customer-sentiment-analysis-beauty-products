"""Week 4 descriptive EDA and feature examples. Python 3.11+, pandas, NumPy."""
import argparse, json, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--clean',type=Path,required=True)
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.archive) as z, z.open('product_info.csv') as f:
        cat=pd.read_csv(f,usecols=['product_id','primary_category','secondary_category','brand_name'])
    if cat.product_id.isna().any() or cat.product_id.duplicated().any():
        raise ValueError('Catalog product IDs must be unique and nonmissing')
    cat=cat.set_index('product_id')
    checks=Counter(); groups={k:defaultdict(lambda: [0,0,0,0,0]) for k in ['category','year','price_band','negation']}
    groups.update({k:defaultdict(lambda:[0,0,0,0,0]) for k in ['subcategory','price_flag']})
    products=defaultdict(lambda:[0,0,0])
    last={}; prices=[]; ratings=[]; first=True; splits=Counter()
    out=a.out/'features.csv.gz'
    for d in pd.read_csv(a.clean,chunksize=100000,low_memory=False):
        n=len(d); checks['input_rows']+=n
        for file,g in d.groupby('source_file',sort=False):
            v=g.source_record.to_numpy()
            if np.any(np.diff(v)<=0) or (file in last and v[0]<=last[file]):
                checks['source_order_violations']+=1
            last[file]=int(v[-1])
        date=pd.to_datetime(d.review_date,errors='coerce')
        price=pd.to_numeric(d.price_usd,errors='coerce')
        rating=pd.to_numeric(d.rating,errors='coerce')
        txt=d.review_text_clean.astype('string')
        dup=d.duplicate_candidate.astype(str).str.lower().eq('true')
        flag=d.price_iqr_flag.astype(str).str.lower().eq('true')
        checks['bad_rating']+=int((~rating.isin([1,2,3,4,5])).sum())
        checks['bad_date']+=int(date.isna().sum())
        checks['blank_text']+=int((txt.isna()|txt.str.strip().eq('').fillna(True)).sum())
        checks['invalid_price']+=int((price.notna() & ((price<0)|~np.isfinite(price))).sum())
        checks['missing_price']+=int(price.isna().sum())
        checks['unmatched_catalog']+=int((~d.product_id.isin(cat.index)).sum())
        checks['duplicate_candidates']+=int(dup.sum())
        checks['price_flags']+=int(flag.sum())
        checks['price_flag_mismatch']+=int((flag != price.gt(117.5).fillna(False)).sum())
        # Descriptive view excludes repeated-key candidates, retains flagged prices.
        keep=~dup
        checks['analysis_rows']+=int(keep.sum())
        month=date.dt.month
        word_count=txt.str.findall(r"\b[\w]+(?:['’][\w]+)?\b").str.len().astype('Int64')
        neg=txt.str.contains(r"(?i)\b(?:no|not|never|neither|cannot|can['’]t|didn['’]t|doesn['’]t|won['’]t|isn['’]t)\b",regex=True,na=False)
        f=pd.DataFrame({'source_file':d.source_file,'source_record':d.source_record,
            'product_id':d.product_id,'review_date':d.review_date,
            'primary_category':d.product_id.map(cat.primary_category).fillna('Unknown'),
            'secondary_category':d.product_id.map(cat.secondary_category).fillna('Unknown'),
            'price_usd':price,'log1p_price':np.log1p(price.where(price>=0)),
            'price_band':pd.cut(price,[-np.inf,25,62,np.inf],labels=['up_to_25','25_to_62','over_62']).astype('string'),
            'text_chars':txt.str.len(),'word_count':word_count,'has_negation':neg.astype(int),
            'exclamation_count':txt.str.count('!'),'month_sin':np.sin(2*np.pi*(month-1)/12),
            'month_cos':np.cos(2*np.pi*(month-1)/12),'price_iqr_flag':flag.astype(int),
            'split':np.select([date<'2020-01-01',date<'2022-01-01'],['train','validation'],default='test'),
            'rating_target':rating,'duplicate_candidate':dup.astype(int)})
        checks['bad_log_price']+=int((price.notna() & (~np.isfinite(f.log1p_price)|f.log1p_price.isna())).sum())
        checks['bad_trig']+=int((~np.isclose(f.month_sin**2+f.month_cos**2,1,atol=1e-10)).sum())
        checks['bad_word_count']+=int((word_count<0).fillna(False).sum())
        f=f.loc[keep].copy()
        splits.update(f.split.value_counts().to_dict())
        f.to_csv(out,mode='w' if first else 'a',compression={'method':'gzip','compresslevel':3},
                 index=False,header=first); first=False
        q=f[['product_id','primary_category','secondary_category','price_band','has_negation','price_iqr_flag','rating_target']].copy()
        q['year']=date.loc[keep].dt.year
        q['low']=(q.rating_target<=2).astype(int); q['high']=(q.rating_target>=4).astype(int)
        for key,g in q.groupby('product_id',observed=True):
            v=products[str(key)]; v[0]+=len(g); v[1]+=int(g.rating_target.sum()); v[2]+=int(g.low.sum())
        for label,col in [('category','primary_category'),('subcategory','secondary_category'),('year','year'),('price_band','price_band'),('negation','has_negation'),('price_flag','price_iqr_flag')]:
            for key,g in q.groupby(col,dropna=False,observed=True):
                v=groups[label][str(key)]
                for j,x in enumerate([len(g),g.rating_target.sum(),g.low.sum(),g.high.sum(),(g.rating_target==3).sum()]): v[j]+=int(x)
        prices.append(f.price_usd.to_numpy()); ratings.append(f.rating_target.to_numpy())
    p=np.concatenate(prices); r=np.concatenate(ratings); ok=np.isfinite(p)&np.isfinite(r)
    rho=float(pd.Series(p[ok]).rank().corr(pd.Series(r[ok]).rank()))
    result={}
    for label,values in groups.items():
        rows=[]
        for key,(n,s,low,high,mid) in sorted(values.items()):
            rows.append({'group':key,'n':n,'mean_rating':s/n,'low_share':low/n,'high_share':high/n,'middle_share':mid/n})
        result[label]=rows
    fatal=['source_order_violations','bad_rating','bad_date','blank_text','invalid_price','price_flag_mismatch','bad_log_price','bad_trig','bad_word_count']
    status={k:checks[k]==0 for k in fatal}
    status['row_reconciliation']=checks['input_rows']==checks['analysis_rows']+checks['duplicate_candidates']
    summary={'checks':dict(checks),'validation_pass':status,'split_counts':dict(splits),
             'spearman_price_rating':rho,'spearman_n':int(ok.sum()),'groups':result}
    (a.out/'eda_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for label,rows in result.items():
        pd.DataFrame(rows).to_csv(a.out/(label+'_summary.csv'),index=False)
    prod=pd.DataFrame([{'product_id':k,'n':v[0],'mean_rating':v[1]/v[0],'low_share':v[2]/v[0]} for k,v in products.items()])
    prod.to_csv(a.out/'product_summary.csv',index=False)
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2),flush=True)
    if not all(status.values()): raise SystemExit('Validation failed. Inspect eda_summary.json')

if __name__=='__main__': main()
