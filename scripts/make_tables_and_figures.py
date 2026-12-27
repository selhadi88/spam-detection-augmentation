"""
Rebuild Tables 4-6 (printed) and Figures 3-6 of the ORIGINAL submission (saved to figures/original_submission/)
from the raw run files in results/. The revised paper uses revision/analysis/ instead.

    python scripts/make_tables_and_figures.py
"""
import os, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'results') + '/'
O = os.path.join(ROOT, 'figures', 'original_submission') + '/'
C={'Baseline':'#2b6cb0','GAN-Aug':'#d97706','SMOTE-Aug':'#059669','BackTrans':'#7c3aed'}
plt.rcParams.update({'font.size':11})
def ci(x):  # 95% CI half-width, t-distribution
    x=np.asarray(x,float); return stats.sem(x)*stats.t.ppf(0.975,len(x)-1)
def wil(a,b):
    return stats.wilcoxon(a,b,correction=True,zero_method='zsplit').pvalue
def p3(p):  # 3 decimals, half-up (0.3125 -> 0.313), as in the paper
    return f'{np.floor(p*1000+0.5)/1000:.3f}'

# ---------- Session 1 (Tables 4-5, Fig. 3) ----------
cols=['dataset','model','condition','seed','accuracy','spam_f1']
rg=pd.read_csv(D+'real_gan_runs.csv')
A=pd.concat([pd.read_csv(D+'session1_lstm_results.csv')[cols], pd.read_csv(D+'session1_bert_results.csv')[cols],
             pd.read_csv(D+'session1_backtranslation_results.csv')[cols], rg[rg.session=='S1'][cols]])
P={}
print('TABLE 4 / 5  (mean +/- 95% CI, Wilcoxon p on seed-level accuracy)')
for ds in ['LingSPAM','Enron','SMS_Spam']:
    for m in ['LSTM','BERT']:
        g=A[(A.dataset==ds)&(A.model==m)]; b=g[g.condition=='Baseline'].sort_values('seed')
        for c in ['Baseline','GAN-Aug','SMOTE-Aug','BackTrans']:
            x=g[g.condition==c].sort_values('seed')
            if x.empty: continue
            p=wil(x.accuracy.values,b.accuracy.values) if c!='Baseline' else np.nan
            if c in ('GAN-Aug','SMOTE-Aug'): P[(ds,m,c)]=p3(p)
            print(f'{ds:9} {m} {c:9} {x.accuracy.mean():.4f}+/-{ci(x.accuracy):.4f}  F1 {x.spam_f1.mean():.4f}+/-{ci(x.spam_f1):.4f}  p={p3(p) if p==p else "---"}')
fig,axs=plt.subplots(2,3,figsize=(16,10.5))
names={'LingSPAM':'Ling-Spam','Enron':'Enron','SMS_Spam':'SMS Spam'}
for i,m in enumerate(['LSTM','BERT']):
  for j,ds in enumerate(['LingSPAM','Enron','SMS_Spam']):
    ax=axs[i,j]; conds=['Baseline','GAN-Aug','SMOTE-Aug']+(['BackTrans'] if ds=='LingSPAM' else [])
    mu=[];ci=[];labs=[]
    for c in conds:
        x=A[(A.dataset==ds)&(A.model==m)&(A.condition==c)].accuracy.values
        mu.append(x.mean()); ci.append(stats.sem(x)*stats.t.ppf(0.975,len(x)-1))
        lab={'Baseline':'Baseline','GAN-Aug':'GAN-Aug','SMOTE-Aug':'SMOTE-Aug','BackTrans':'Back-Trans'}[c]
        if (ds,m,c) in P: lab+=f'\np={P[(ds,m,c)]}, n.s.'
        labs.append(lab)
    mu=np.array(mu);ci=np.array(ci); xs=np.arange(len(conds))
    ax.bar(xs,mu,0.6,color=[C[c] for c in conds],alpha=0.85,zorder=2)
    up=np.minimum(mu+ci,1.0)-mu   # accuracy cannot exceed 1: upper whisker truncated at 1.0
    ax.errorbar(xs,mu,yerr=[ci,up],fmt='none',ecolor='black',capsize=6,lw=2,zorder=3)
    lo=(mu-ci).min(); hi=(mu+up).max(); pad=(hi-lo)*0.18
    top=hi+pad*0.5
    if top>1.0: top=1.0+(hi-lo)*0.04   # keep the axis at the accuracy ceiling
    ax.set_ylim(lo-pad, top)
    for x,mv in zip(xs,mu):
        ax.text(x,mv,f'{mv:.4f}',ha='center',va='center',fontsize=10,fontweight='bold',zorder=5,
                bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#555555',lw=0.8))
    ax.set_xticks(xs); ax.set_xticklabels(labs,fontsize=9.5)
    ax.set_title(f'{names[ds]} — {m}',fontweight='bold')
    ax.set_ylabel('Accuracy (mean ± 95% CI)',fontsize=10); ax.grid(axis='y',ls='--',alpha=0.4,zorder=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.4f'))
    tk=[t for t in ax.get_yticks() if t<=1.0+1e-9 and t>=ax.get_ylim()[0]]; ax.set_yticks(tk)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C[c],label=l) for c,l in zip(C,['Baseline','GAN-Aug','SMOTE-Aug','Back-Translation'])],loc='lower center',ncol=4,frameon=True,fontsize=11)
fig.suptitle('Session 1: Mean Accuracy ± 95% CI across Multiple Seeds\n(Wilcoxon signed-rank test — all comparisons non-significant)',fontweight='bold',fontsize=14)
fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(O+'figure3.png',dpi=150); plt.close()
# ---------- Session 2 (Table 6, Figs. 4-6) ----------
s2=pd.read_csv(D+'session2_baseline_smote.csv').rename(columns={'ham_spam_ratio':'ratio'})
g2=rg[rg.session=='S2'][['ratio','model','condition','seed','accuracy','spam_f1']]
s2=pd.concat([s2[['ratio','model','condition','seed','accuracy','spam_f1']],g2])
rows=[]
for r in [1,2,3,5,10,20]:
    row={'ratio':r}
    for m in ['LSTM','BERT']:
        g=s2[(s2.ratio==r)&(s2.model==m)]; b=g[g.condition=='Baseline']
        row[m+'_base_acc']=b.accuracy.mean()
        for c in ['GAN-Aug','SMOTE-Aug']:
            x=g[g.condition==c]
            row[f'{m}_{c[:4]}_dF1']=x.spam_f1.mean()-b.spam_f1.mean()
            row[f'{m}_{c[:4]}_dAcc']=x.accuracy.mean()-b.accuracy.mean()
    rows.append(row)
T=pd.DataFrame(rows)
print('\nTABLE 6'); print(T.round(4).to_string(index=False))
R=['1:1\n(50.0%)','2:1\n(33.3%)','3:1\n(25.0%)','5:1\n(16.7%)','10:1\n(9.1%)','20:1\n(4.8%)']
xs=np.arange(6)
def lineplot(metric,fname,title,ylab,lim,fmt,annot):
    fig,axs=plt.subplots(1,2,figsize=(16,7.2))
    for ax,m in zip(axs,['LSTM','BERT']):
        g=T[f'{m}_GAN-_{metric}'].values; s=T[f'{m}_SMOT_{metric}'].values
        ax.axhspan(0,lim,color='green',alpha=0.06,zorder=0); ax.axhspan(-lim,0,color='red',alpha=0.06,zorder=0)
        ax.axhline(0,color='#444',lw=1.5,label='Baseline (no change)',zorder=1)
        ax.plot(xs,g,'-o',color=C['GAN-Aug'],lw=2.5,ms=9,label='GAN-Aug',zorder=3)
        ax.plot(xs,s,'--s',color=C['SMOTE-Aug'],lw=2.5,ms=9,label='SMOTE-Aug',zorder=3)
        ax.set_xticks(xs); ax.set_xticklabels(R,fontsize=10); ax.set_xlim(-0.5,5.5); ax.set_ylim(-lim,lim)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter(fmt))
        ax.set_xlabel('Ham:Spam Ratio (spam share)'); ax.set_ylabel(ylab); ax.grid(ls='--',alpha=0.4)
        ax.set_title(f'{m}: GAN & SMOTE Effect vs Imbalance Severity',fontweight='bold')
        ax.text(0.02,0.97,'Augmentation beneficial',transform=ax.transAxes,color='darkgreen',fontstyle='italic',fontweight='bold',va='top',fontsize=10)
        ax.text(0.02,0.03,'Augmentation harmful',transform=ax.transAxes,color='darkred',fontstyle='italic',fontweight='bold',va='bottom',fontsize=10)
        if annot and m=='LSTM':
            ax.annotate(f'+{g[5]*100:.2f}% GAN F1\n(4/5 seeds, n.s.)',xy=(5,g[5]),xytext=(3.55,lim*0.62),color=C['GAN-Aug'],fontweight='bold',fontsize=10,ha='center',
                        arrowprops=dict(arrowstyle='->',color=C['GAN-Aug'],lw=1.5))
        if annot and m=='BERT':
            ax.annotate(f'{g[5]*100:.2f}% GAN F1',xy=(5,g[5]),xytext=(3.4,-lim*0.6),color=C['GAN-Aug'],fontweight='bold',fontsize=10,ha='center',
                        arrowprops=dict(arrowstyle='->',color=C['GAN-Aug'],lw=1.5))
    h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=11,frameon=True)
    fig.suptitle(title,fontweight='bold',fontsize=14); fig.tight_layout(rect=[0,0.07,1,0.95]); fig.savefig(O+fname,dpi=150); plt.close()
lineplot('dF1','figure4.png','Core Finding: Augmentation Effect vs Class Imbalance Severity\nGAN shows its largest LSTM F1 gain at 20:1 (+0.66%, not significant); SMOTE shows no consistent benefit',
         'Δ Spam F1 vs Baseline',0.02,'%+.3f',True)
lineplot('dAcc','figure5.png','Imbalance Study: Accuracy Change from Augmentation Across 6 Ratios\nEffects inconsistent in direction — no clear crossover point','Δ Accuracy vs Baseline',0.004,'%+.4f',False)
fig,axs=plt.subplots(1,2,figsize=(16,5.6))
for ax,m in zip(axs,['LSTM','BERT']):
    M=np.vstack([T[f'{m}_GAN-_dAcc'].values,T[f'{m}_SMOT_dAcc'].values])
    im=ax.imshow(M,cmap='RdYlGn',vmin=-0.004,vmax=0.004,aspect='auto')
    for r in range(2):
        for c in range(6): ax.text(c,r,f'{M[r,c]:+.4f}',ha='center',va='center',fontsize=10.5,fontweight='bold')
    ax.set_xticks(range(6)); ax.set_xticklabels(R,fontsize=10); ax.set_yticks([0,1]); ax.set_yticklabels(['GAN-Aug','SMOTE-Aug'])
    ax.set_xlabel('Ham:Spam Ratio'); ax.set_title(f'{m}: Δ Accuracy by Ratio and Method',fontweight='bold')
    cb=fig.colorbar(im,ax=ax,fraction=0.04,pad=0.03); cb.set_label('Δ Accuracy',fontsize=10); cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%+.3f'))
fig.suptitle('Augmentation Effect Heatmap: No Consistent Pattern Across Ratios\n(Green = augmentation helps, Red = augmentation hurts)',fontweight='bold',fontsize=14)
fig.tight_layout(rect=[0,0,1,0.93]); fig.savefig(O+'figure6.png',dpi=150); plt.close()
print('done')
