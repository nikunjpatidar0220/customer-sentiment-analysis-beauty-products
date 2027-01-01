"""Train and compare models for retrospective low rating triage."""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, precision_recall_curve,
    precision_score, recall_score, f1_score, fbeta_score, accuracy_score,
    balanced_accuracy_score, brier_score_loss, confusion_matrix)

SEED=42
KEY=['source_file','source_record']
NUM=['log1p_price','word_count','has_negation','exclamation_count',
     'month_sin','month_cos','price_negation']
CAT=['secondary_category']

def sampled(d):
    h=pd.util.hash_pandas_object(d[KEY],index=False,hash_key='week5seed0000000')
    return h.mod(5).eq(0)

def load_sample(features,clean):
    cols=KEY+['product_id','review_date','split','rating_target','log1p_price',
              'word_count','has_negation','exclamation_count','month_sin','month_cos','secondary_category']
    parts=[]
    for d in pd.read_csv(features,usecols=cols,chunksize=100000,low_memory=False):
        parts.append(d.loc[sampled(d)].copy())
    f=pd.concat(parts,ignore_index=True); del parts
    parts=[]
    for d in pd.read_csv(clean,usecols=KEY+['review_text_clean','duplicate_candidate'],
                         chunksize=100000,low_memory=False):
        keep=sampled(d) & ~d.duplicate_candidate.astype(str).str.lower().eq('true')
        parts.append(d.loc[keep,KEY+['review_text_clean']].copy())
    t=pd.concat(parts,ignore_index=True)
    f=f.merge(t,on=KEY,how='left',validate='one_to_one')
    if f.review_text_clean.isna().any() or not f.rating_target.isin([1,2,3,4,5]).all():
        raise ValueError('Missing text or invalid target in sampled rows')
    f['price_negation']=f.log1p_price*f.has_negation
    f['secondary_category']=f.secondary_category.fillna('Unknown')
    f['target']=(f.rating_target<=2).astype(int)
    for split,start,end in [('train',None,'2020-01-01'),('validation','2020-01-01','2022-01-01'),('test','2022-01-01',None)]:
        dates=pd.to_datetime(f.loc[f.split.eq(split),'review_date'])
        if (start and (dates<pd.Timestamp(start)).any()) or (end and (dates>=pd.Timestamp(end)).any()):
            raise ValueError('Date split mismatch')
    return f

def preprocessing(text=False):
    num=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    transforms=[('numeric',num,NUM),('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)]
    if text:
        transforms.append(('text',TfidfVectorizer(max_features=15000,min_df=5,max_df=.98,
                           ngram_range=(1,2),strip_accents='unicode',dtype=np.float64),'review_text_clean'))
    return ColumnTransformer(transforms,sparse_threshold=1.0 if text else 0)

def threshold_f2(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    f=5*precision[:-1]*recall[:-1]/np.maximum(4*precision[:-1]+recall[:-1],1e-15)
    return float(thresholds[int(np.argmax(f))])

def metrics(y,p,t):
    pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),positive=int(np.sum(y)),threshold=float(t),
        accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),
        f2=float(fbeta_score(y,pred,beta=2,zero_division=0)),
        average_precision=float(average_precision_score(y,p)),
        brier=float(brier_score_loss(y,p)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--features',type=Path,required=True)
    ap.add_argument('--clean',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--save-model',action='store_true')
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    start=time.time(); data=load_sample(a.features,a.clean)
    splits={s:data.loc[data.split.eq(s)].copy() for s in ['train','validation','test']}
    y={s:d.target.to_numpy() for s,d in splits.items()}
    if any(len(np.unique(v))!=2 for v in y.values()): raise ValueError('Both classes required in each split')
    counts={s:dict(n=len(d),positive=int(d.target.sum())) for s,d in splits.items()}
    print('Sample counts',counts,flush=True)
    baseline=DummyClassifier(strategy='prior').fit(np.zeros((len(y['train']),1)),y['train'])
    bp=float(baseline.class_prior_[1])
    results={'baseline':{s:metrics(y[s],np.full(len(y[s]),bp),.5) for s in ['validation','test']}}
    candidates=[]; selected={}
    for family,with_text,grid in [('logistic_tabular',False,[.1,1,10]),
                                  ('decision_tree',False,[4,8,12]),
                                  ('logistic_text',True,[.1,1,4])]:
        pre=preprocessing(with_text)
        xtr=pre.fit_transform(splits['train'])
        xva=pre.transform(splits['validation'])
        best=None
        for value in grid:
            if family=='decision_tree':
                model=DecisionTreeClassifier(max_depth=value,min_samples_leaf=100,random_state=SEED)
            else:
                model=LogisticRegression(C=value,solver='liblinear',max_iter=300,random_state=SEED)
            model.fit(xtr,y['train'])
            prob=model.predict_proba(xva)[:,1]
            ap_score=float(average_precision_score(y['validation'],prob))
            candidates.append(dict(family=family,parameter=value,validation_ap=ap_score))
            print(family,value,'validation AP',round(ap_score,5),flush=True)
            if best is None or ap_score>best[0]: best=(ap_score,value,model,prob)
        score,value,model,prob=best
        threshold=threshold_f2(y['validation'],prob)
        results[family]={'parameter':value,'validation':metrics(y['validation'],prob,threshold)}
        selected[family]=(Pipeline([('preprocess',pre),('model',model)]),threshold)
        del xtr,xva
    winner=max(selected,key=lambda s:results[s]['validation']['average_precision'])
    # Freeze family settings and thresholds before accessing test predictions.
    for family,(pipeline,threshold) in selected.items():
        p=pipeline.predict_proba(splits['test'])[:,1]
        results[family]['test']=metrics(y['test'],p,threshold)
        if family==winner:
            yearly={}
            years=pd.to_datetime(splits['test'].review_date).dt.year.to_numpy()
            for year in sorted(np.unique(years)):
                mask=years==year
                yearly[str(year)]=metrics(y['test'][mask],p[mask],threshold)
            if a.save_model:
                import joblib
                joblib.dump(pipeline,a.out/'selected_model.joblib',compress=3)
    report=dict(seed=SEED,sampling='Pandas hash of source_file and source_record modulo 5 equals 0',
        target='1 if rating <= 2, else 0',counts=counts,candidates=candidates,
        selected_family=winner,selection='Highest validation average precision; threshold maximizes validation F2',
        results=results,selected_test_by_year=yearly,
        versions={'python':platform.python_version(),'sklearn':sklearn.__version__,
                  'pandas':pd.__version__,'numpy':np.__version__},
        elapsed_seconds=round(time.time()-start,2))
    (a.out/'model_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Selected',winner,'elapsed',report['elapsed_seconds'],flush=True)

if __name__=='__main__': main()
