"""Post selection diagnostics for the frozen Week 5 model."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from week5_model import load_sample, metrics

def main():
    p=argparse.ArgumentParser()
    for name in ['features','clean','model','results','out']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.results.read_text(encoding='utf-8'))
    family=report['selected_family']; threshold=report['results'][family]['validation']['threshold']
    model=joblib.load(a.model); data=load_sample(a.features,a.clean)
    split={k:data.loc[data.split.eq(k)] for k in ['train','validation','test']}
    out={'selected_family':family,'threshold':threshold,'train':{},'test_by_category':{},'product_overlap':{}}
    tr=split['train']; prob=model.predict_proba(tr)[:,1]
    out['train']=metrics(tr.target.to_numpy(),prob,threshold)
    ids={k:set(d.product_id) for k,d in split.items()}
    out['product_overlap']={'train_products':len(ids['train']),'validation_products':len(ids['validation']),
        'test_products':len(ids['test']),'test_products_seen_in_train':len(ids['test'] & ids['train']),
        'test_rows_seen_in_train':int(split['test'].product_id.isin(ids['train']).sum())}
    te=split['test'].copy(); te['prob']=model.predict_proba(te)[:,1]
    for cat,g in te.groupby('secondary_category',observed=True):
        if len(g)>=500 and g.target.nunique()==2:
            out['test_by_category'][str(cat)]=metrics(g.target.to_numpy(),g.prob.to_numpy(),threshold)
    for name,mask in [('seen',te.product_id.isin(ids['train'])),('unseen',~te.product_id.isin(ids['train']))]:
        g=te.loc[mask]
        if len(g) and g.target.nunique()==2:
            out['test_products_'+name]=metrics(g.target.to_numpy(),g.prob.to_numpy(),threshold)
    # Exploratory sensitivity check after the model and threshold are frozen.
    pattern=r'(?i)\b(?:one|two|three|four|five|[1-5])\s*[- ]?\s*stars?\b|\b[1-5]\s*/\s*5\b'
    explicit=te.review_text_clean.str.contains(pattern,regex=True,na=False)
    out['explicit_rating_sensitivity']={}
    for name,mask in [('matched',explicit),('unmatched',~explicit)]:
        g=te.loc[mask]
        if len(g) and g.target.nunique()==2:
            out['explicit_rating_sensitivity'][name]=metrics(g.target.to_numpy(),g.prob.to_numpy(),threshold)
    if hasattr(model['model'],'coef_'):
        names=model['preprocess'].get_feature_names_out()
        coefs=model['model'].coef_[0]
        ix=np.argsort(coefs)
        out['coefficient_examples']={'positive':[(str(names[i]),float(coefs[i])) for i in ix[-10:][::-1]],
                                     'negative':[(str(names[i]),float(coefs[i])) for i in ix[:10]]}
    a.out.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('Training AP',out['train']['average_precision'],'product overlap',out['product_overlap'],flush=True)

if __name__=='__main__': main()
