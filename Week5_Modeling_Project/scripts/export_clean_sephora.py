import argparse, gzip, zipfile, unicodedata, html, json
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(description='Export a local analysis view of the Sephora reviews.')
    p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--log',type=Path,required=True)
    p.add_argument('--price-fence',type=float,default=117.5,help='Descriptive full-data IQR fence from the audit')
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    counts={'source_rows':0,'exported':0,'missing_text':0,'invalid_rating_after_text':0,
            'invalid_date_exported':0,'price_flags_exported':0,'duplicate_candidates_exported':0}
    seen=set(); first=True
    with zipfile.ZipFile(a.zip) as z, gzip.open(a.output,'wt',encoding='utf-8',newline='') as out:
        for name in sorted(n for n in z.namelist() if n.startswith('reviews_') and n.endswith('.csv')):
            offset=0
            with z.open(name) as f:
                for d in pd.read_csv(f,chunksize=100000,low_memory=False):
                    n=len(d); counts['source_rows']+=n
                    text=d['review_text'].astype('string').map(lambda x:unicodedata.normalize('NFKC',html.unescape(x)) if pd.notna(x) else x)
                    text=text.str.replace(r'(?i)<br\s*/?>',' ',regex=True).str.replace(r'\s+',' ',regex=True).str.strip().replace('',pd.NA)
                    rating=pd.to_numeric(d['rating'],errors='coerce'); valid=rating.isin([1,2,3,4,5])
                    date=pd.to_datetime(d['submission_time'],errors='coerce',utc=True,format='mixed')
                    price=pd.to_numeric(d['price_usd'],errors='coerce'); price=price.where(price>=0)
                    # A matching normalized review key is a review candidate, not an automatic deletion.
                    key=pd.DataFrame({'author':d['author_id'].astype('string'),'product':d['product_id'].astype('string'),
                                      'date':date.astype('string'),'rating':rating,'text':text})
                    hashes=pd.util.hash_pandas_object(key,index=False).to_numpy()
                    dup=[]
                    for h in hashes:
                        h=int(h); dup.append(h in seen); seen.add(h)
                    keep=text.notna() & valid
                    counts['missing_text']+=int(text.isna().sum())
                    counts['invalid_rating_after_text']+=int((text.notna() & ~valid).sum())
                    frame=pd.DataFrame({'source_file':name,'source_record':range(offset+1,offset+n+1),
                        'product_id':d['product_id'].astype('string'),'review_date':date.dt.strftime('%Y-%m-%d'),
                        'rating':rating,'review_text_clean':text,'price_usd':price,
                        'price_iqr_flag':price.gt(a.price_fence).fillna(False),'duplicate_candidate':dup})
                    frame=frame.loc[keep].copy(); frame['rating']=frame['rating'].astype('int64')
                    counts['exported']+=len(frame); counts['invalid_date_exported']+=int(frame.review_date.isna().sum())
                    counts['price_flags_exported']+=int(frame.price_iqr_flag.sum())
                    counts['duplicate_candidates_exported']+=int(frame.duplicate_candidate.sum())
                    frame.to_csv(out,index=False,header=first); first=False; offset+=n
    counts['price_fence_usd']=a.price_fence
    counts['duplicate_rule']='Repeated normalized author, product, date, rating and text hash, flagged only. Hash collisions are possible.'
    counts['fields_excluded']=['author_id','skin_tone','skin_type','eye_color','hair_color']
    a.log.parent.mkdir(parents=True,exist_ok=True); a.log.write_text(json.dumps(counts,indent=2),encoding='utf-8')
    print(json.dumps(counts,indent=2))

if __name__=='__main__': main()
