import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    r=json.loads(a.results.read_text(encoding='utf-8')); res=r['results']
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','axes.facecolor':'white'})
    keys=['baseline','logistic_tabular','decision_tree','logistic_text']
    labels=['Prior baseline','Logistic, tabular','Decision tree','Logistic, text + tabular']
    fig,ax=plt.subplots(figsize=(8.5,4.1))
    y=np.arange(len(keys)); h=.33
    for offset,split,color in [(-h/2,'validation','#8AA9AD'),(h/2,'test','#28776C')]:
        vals=[res[k][split]['average_precision'] for k in keys]
        bars=ax.barh(y+offset,vals,height=h,label=split.title(),color=color)
        ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9)
    ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlim(0,1)
    ax.set_xlabel('Average precision'); ax.set_title('Ranking low ratings by model',loc='left',fontweight='bold')
    ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
    fig.tight_layout(); fig.savefig(a.out/'model_ap.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    selected=r['selected_family']; t=res[selected]['test']
    mat=np.array([[t['tn'],t['fp']],[t['fn'],t['tp']]])
    fig,ax=plt.subplots(figsize=(6,4.1)); ax.imshow(mat,cmap='Blues',vmin=0,vmax=mat.max())
    for (i,j),v in np.ndenumerate(mat):
        ax.text(j,i,f'{v:,}',ha='center',va='center',fontsize=15,
                color='white' if v>mat.max()*.55 else '#173042',fontweight='bold')
    ax.set_xticks([0,1],['Predicted other','Predicted low'])
    ax.set_yticks([0,1],['Actual other','Actual low'])
    ax.set_title('Selected model on held out reviews',fontweight='bold')
    fig.tight_layout(); fig.savefig(a.out/'confusion.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.5))
    for ax,family,label in zip(axs,['logistic_text','decision_tree'],['Text logistic regression','Decision tree']):
        rows=[x for x in r['candidates'] if x['family']==family]
        ax.plot([x['parameter'] for x in rows],[x['validation_ap'] for x in rows],marker='o',color='#28776C')
        ax.set_title(label,fontweight='bold'); ax.set_xlabel('C' if family=='logistic_text' else 'Maximum depth')
        if family=='logistic_text': ax.set_xscale('log')
        ax.grid(alpha=.25); ax.set_ylabel('Validation average precision')
    fig.tight_layout(); fig.savefig(a.out/'tuning.png',dpi=180,bbox_inches='tight'); plt.close(fig)

if __name__=='__main__': main()
