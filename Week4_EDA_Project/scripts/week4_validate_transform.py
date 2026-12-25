import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--transformed',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    m=json.loads(a.manifest.read_text(encoding='utf-8')); cats=list(m['category_mapping'].values())
    n=0; nt=0; s=0.; ss=0.; errors=0; unseen=0
    left=pd.read_csv(a.features,chunksize=100000)
    right=pd.read_csv(a.transformed,chunksize=100000)
    for x,y in zip(left,right,strict=True):
        if len(x)!=len(y): raise ValueError('Row alignment failed')
        n+=len(y)
        errors+=int((x.source_file!=y.source_file).sum()+(x.source_record!=y.source_record).sum()+(x.split!=y.split).sum())
        errors+=int((~np.isfinite(y[m['predictors']].to_numpy(dtype=float))).sum())
        errors+=int((~np.isclose(y[cats].sum(axis=1)+y.category_unseen,1)).sum())
        errors+=int((~np.isclose(y.price_negation_interaction,x.log1p_price.fillna(m['train_price_median_log'])*x.has_negation,atol=1e-9)).sum())
        t=y.loc[y.split.eq('train'),'scaled_log_price'].to_numpy()
        nt+=len(t); s+=float(t.sum()); ss+=float((t*t).sum()); unseen+=int(y.category_unseen.sum())
    mean=s/nt; variance=ss/nt-mean**2
    checks={'alignment_and_values':errors==0,'row_count':n==m['rows'],
            'train_mean_near_zero':abs(mean)<1e-8,'train_variance_near_one':abs(variance-1)<1e-8,
            'no_target_in_predictors':'rating_target' not in m['predictors']}
    result={'rows':n,'train_rows':nt,'train_scaled_mean':mean,'train_scaled_variance':variance,
            'unseen_category_rows':unseen,'error_count':errors,'checks_pass':checks}
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
    if not all(checks.values()): raise SystemExit('Transform validation failed')

if __name__=='__main__': main()
