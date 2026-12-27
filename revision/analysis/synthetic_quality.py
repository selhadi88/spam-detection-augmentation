# Diagnostics of the synthetic samples of seed 42 (Table 6 of the paper).
import re, random, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # revision/
D = str(ROOT / 'results') + '/'
DATA_DIR = ROOT.parents[0] / 'data'   # LingSPAM.pkl, SMS_Spam.pkl (cached copies used by the runs) and enron_spam_data.csv
raw=pd.read_csv(DATA_DIR / 'enron_spam_data.csv')
raw['text']=(raw['Subject'].fillna('')+' '+raw['Message'].fillna('')).str.strip(); raw['target']=raw['Spam/Ham'].map({'spam':1,'ham':0})
en=raw[['text','target']].dropna(); en=en[en.text.str.len()>0].reset_index(drop=True)
DATA={'LingSPAM':pd.read_pickle(DATA_DIR / 'LingSPAM.pkl'),'Enron':en,'SMS_Spam':pd.read_pickle(DATA_DIR / 'SMS_Spam.pkl')}
norm=lambda s: re.sub(r'\s+',' ',str(s).lower()).strip(); tok=lambda s: re.findall(r'[a-z0-9]+',str(s).lower())
def set_seed(s): random.seed(s); np.random.seed(s)
def smote_nb(tr,n=1000,seed=42):   # SMOTE generator as used in the runs
    set_seed(seed); vec=TfidfVectorizer(max_features=1000); X=vec.fit_transform(tr.text).toarray(); y=tr.target.values; ns=int((y==1).sum())
    Xr,_=SMOTE(sampling_strategy={1:ns+n},random_state=seed,k_neighbors=min(5,ns-1)).fit_resample(X,y); w=vec.get_feature_names_out(); out=[]
    for fv in Xr[len(X):]:
        s=[w[i] for i in np.argsort(fv)[-15:]]
        if random.random()>0.5: s=['URGENT:']+s
        if random.random()>0.7: s+=['click','here','now']
        out.append(' '.join(s))
    return pd.DataFrame({'text':out,'target':1})
def quality(syn,tr):
    real=tr[tr.target==1].text; v=TfidfVectorizer().fit(tr.text)
    sim=1-NearestNeighbors(n_neighbors=1,metric='cosine').fit(v.transform(real)).kneighbors(v.transform(syn.text))[0][:,0]
    toks=[t for s in syn.text for t in tok(s)]
    return dict(n=len(syn),unique_pct=100*syn.text.map(norm).nunique()/len(syn),mean_tokens=np.mean([len(tok(s)) for s in syn.text]),
        distinct1=len(set(toks))/len(toks),nn_cos_mean=sim.mean(),near_copy_pct=100*(sim>=0.9).mean(),
        trigger_pct=100*syn.text.str.contains('URGENT:|click here now',regex=True).mean())
rows=[]
for k,d in DATA.items():
    tr,te=train_test_split(d,test_size=0.2,stratify=d.target,random_state=42)
    rows.append(dict(dataset=k,method='SMOTE',**quality(smote_nb(tr),tr)))
    rows.append(dict(dataset=k,method='GAN',**quality(pd.read_csv(D+f'synthetic_samples/gan_{k}_seed42.csv',keep_default_na=False),tr)))
    if k=='LingSPAM': rows.append(dict(dataset=k,method='Back-translation',**quality(pd.read_csv(D+'synthetic_samples/backtranslation_LingSPAM_seed42.csv'),tr)))
    real=tr[tr.target==1]; v=TfidfVectorizer().fit(tr.text); Xr=v.transform(real.text)
    s2=1-NearestNeighbors(n_neighbors=2,metric='cosine').fit(Xr).kneighbors(Xr)[0][:,1]; toks=[t for s in real.text for t in tok(s)]
    rows.append(dict(dataset=k,method='Real training spam',n=len(real),unique_pct=100*real.text.map(norm).nunique()/len(real),mean_tokens=np.mean([len(tok(s)) for s in real.text]),
        distinct1=len(set(toks))/len(toks),nn_cos_mean=s2.mean(),near_copy_pct=100*(s2>=0.9).mean(),trigger_pct=100*real.text.str.contains('URGENT:|click here now',regex=True).mean()))
Q=pd.DataFrame(rows); Q.to_csv(D+'synthetic_quality.csv',index=False); print(Q.round(3).to_string(index=False))
