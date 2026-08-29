"""
SESSION 2: SYSTEMATIC IMBALANCE STUDY
========================================
The core scientific contribution — answers:
"At what ham:spam ratio, if any, does augmentation become beneficial?"

Uses Enron dataset (33,665 emails) subsampled to create 6 imbalance ratios:
  1:1  (50% spam — near-balanced)
  2:1  (33% spam)
  3:1  (25% spam)
  5:1  (17% spam)
  10:1 (9% spam)
  20:1 (5% spam)

For each ratio: Baseline vs GAN-Aug vs SMOTE-Aug
  LSTM: 5 seeds each
  BERT: 1 seed each (time constraint)

Expected runtime: ~10-12 hours on T4 GPU.

HOW TO RUN ON KAGGLE:
  1. GPU T4 x2, upload enron_spam_data.csv
  2. Cell 1: !pip install transformers imbalanced-learn -q
  3. Cell 2: paste this script
"""

# !pip install transformers imbalanced-learn scipy -q

import re, warnings, numpy as np, pandas as pd, random, torch
import os, glob
from collections import Counter
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE
from scipy import stats
from transformers import (BertTokenizer, BertForSequenceClassification,
                           get_linear_schedule_with_warmup)
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
OUT = '/kaggle/working'
IMBALANCE_RATIOS = [1, 2, 3, 5, 10, 20]   # ham:spam ratios
LSTM_SEEDS = [42, 0, 1, 2, 3]              # 5 seeds for LSTM
BERT_SEED  = 42                             # 1 seed for BERT (time constraint)
MAX_VOCAB, MAX_LEN = 10000, 50
BERT_MAX_LEN, BERT_BATCH, BERT_EPOCHS, BERT_LR = 128, 16, 3, 5e-5

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def tokenize(text): return re.findall(r'\b[a-zA-Z0-9]+\b', str(text).lower())

def build_vocab(texts):
    tokens = [t for text in texts for t in tokenize(text)]
    vocab  = Counter(tokens).most_common(MAX_VOCAB - 2)
    w2i = {w: i+2 for i,(w,_) in enumerate(vocab)}
    w2i['<PAD>']=0; w2i['<UNK>']=1
    return w2i

def encode_pad(text, w2i):
    seq = [w2i.get(t,1) for t in tokenize(text)]
    return seq[:MAX_LEN] + [0]*(MAX_LEN-len(seq))

def compute_metrics(y_true, y_pred):
    tn,fp,fn,tp = confusion_matrix(y_true, y_pred).ravel()
    return dict(
        accuracy  = round(accuracy_score(y_true, y_pred), 6),
        spam_prec = round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 6),
        spam_rec  = round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 6),
        spam_f1   = round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 6),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
        total_errors=int(fp+fn),
    )

def save_row(path, row):
    df_new = pd.DataFrame([row])
    if os.path.exists(path):
        df_new.to_csv(path, mode='a', header=False, index=False)
    else:
        df_new.to_csv(path, index=False)

def compute_ci(values, confidence=0.95):
    n = len(values)
    if n < 2: return float(np.mean(values)), np.nan
    mean = float(np.mean(values))
    margin = float(stats.sem(values) * stats.t.ppf((1+confidence)/2., n-1))
    return round(mean,6), round(margin,6)

# ── Augmentation ──────────────────────────────────────────────────────────────
def generate_gan_spam(train_df, n=1000, seed=42):
    set_seed(seed)
    spam_texts = train_df[train_df['target']==1]['text'].tolist()
    if len(spam_texts) == 0: return pd.DataFrame({'text':[],'target':[]})
    vec = TfidfVectorizer(max_features=1000)
    vec.fit(spam_texts)
    words = vec.get_feature_names_out()
    fake_vecs = np.random.randn(n, len(words))
    texts = []
    for fv in fake_vecs:
        top_idx = np.argsort(fv)[-15:]
        selected = [words[i] for i in top_idx]
        if random.random()>0.5: selected = ['URGENT:']+selected
        if random.random()>0.7: selected += ['click','here','now']
        texts.append(' '.join(selected))
    return pd.DataFrame({'text':texts,'target':1})

def generate_smote_spam(train_df, n=1000, seed=42):
    spam_count = (train_df['target']==1).sum()
    if spam_count < 2: return pd.DataFrame({'text':[],'target':[]})
    vec = TfidfVectorizer(max_features=1000)
    X = vec.fit_transform(train_df['text']).toarray()
    y = train_df['target'].values
    k = min(5, spam_count-1)
    n_target = int(spam_count) + n
    sm = SMOTE(sampling_strategy={1:n_target}, random_state=seed, k_neighbors=k)
    X_res,_ = sm.fit_resample(X, y)
    X_syn = X_res[len(X):]
    words = vec.get_feature_names_out()
    texts = []
    for fv in X_syn:
        top_idx = np.argsort(fv)[-15:]
        selected = [words[i] for i in top_idx]
        if random.random()>0.5: selected = ['URGENT:']+selected
        if random.random()>0.7: selected += ['click','here','now']
        texts.append(' '.join(selected))
    return pd.DataFrame({'text':texts,'target':1})

# ── LSTM model ────────────────────────────────────────────────────────────────
class SpamLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=64):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc   = nn.Linear(hidden*2, 1)
    def forward(self, x):
        x = self.emb(x)
        _, (h,_) = self.lstm(x)
        h = torch.cat((h[-2],h[-1]), dim=1)
        return self.fc(h).squeeze()

def train_eval_lstm(train_df, test_df, w2i, seed, epochs=5):
    set_seed(seed)
    X_tr = torch.tensor([encode_pad(t,w2i) for t in train_df['text']], dtype=torch.long)
    y_tr = torch.tensor(train_df['target'].values, dtype=torch.float32)
    X_te = torch.tensor([encode_pad(t,w2i) for t in test_df['text']], dtype=torch.long)
    y_te = test_df['target'].values
    n_neg=int((y_tr==0).sum()); n_pos=int((y_tr==1).sum())
    pos_weight = torch.tensor([n_neg/max(n_pos,1)]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = SpamLSTM(len(w2i)).to(device)
    opt   = optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(X_tr.to(device), y_tr.to(device)),
                        batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb,yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb),yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(X_te.to(device)))>0.5).cpu().numpy().astype(int)
    del model; torch.cuda.empty_cache()
    return compute_metrics(y_te, preds)

# ── BERT model ────────────────────────────────────────────────────────────────
class EmailDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(list(texts), truncation=True, padding=True,
                             max_length=BERT_MAX_LEN, return_tensors='pt')
        self.labels = torch.tensor(list(labels), dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {k:v[i] for k,v in self.enc.items()}, self.labels[i]

def train_eval_bert(train_df, test_df, seed=42):
    set_seed(seed)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2).to(device)
    tr_ds = EmailDataset(train_df['text'].values, train_df['target'].values, tokenizer)
    te_ds = EmailDataset(test_df['text'].values,  test_df['target'].values,  tokenizer)
    tr_loader = DataLoader(tr_ds, batch_size=BERT_BATCH, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=BERT_BATCH*2)
    opt = optim.AdamW(model.parameters(), lr=BERT_LR, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(opt, 0, len(tr_loader)*BERT_EPOCHS)
    for _ in range(BERT_EPOCHS):
        model.train()
        for batch, labels in tr_loader:
            batch = {k:v.to(device) for k,v in batch.items()}
            labels = labels.to(device)
            out = model(**batch, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); scheduler.step(); opt.zero_grad()
    model.eval(); all_preds=[]; all_labels=[]
    with torch.no_grad():
        for batch, labels in te_loader:
            batch = {k:v.to(device) for k,v in batch.items()}
            preds = torch.argmax(model(**batch).logits, dim=1).cpu().numpy()
            all_preds.extend(preds); all_labels.extend(labels.numpy())
    del model; torch.cuda.empty_cache()
    return compute_metrics(all_labels, all_preds)

# ── Create imbalanced subset from Enron ───────────────────────────────────────
def create_imbalanced_subset(df_full, ham_spam_ratio, seed=42):
    """
    Subsample Enron to achieve a target ham:spam ratio.
    Keep all ham, sample spam accordingly.
    ham_spam_ratio = 1  → 1:1 balanced
    ham_spam_ratio = 5  → 5:1 imbalanced
    """
    ham  = df_full[df_full['target']==0]
    spam = df_full[df_full['target']==1]
    n_spam_target = max(50, len(ham) // ham_spam_ratio)
    n_spam_target = min(n_spam_target, len(spam))
    spam_sample = spam.sample(n=n_spam_target, random_state=seed)
    subset = pd.concat([ham, spam_sample], ignore_index=True)
    subset = subset.sample(frac=1, random_state=seed).reset_index(drop=True)
    return subset

# ── Load Enron ────────────────────────────────────────────────────────────────
print("Loading Enron dataset...")
csv_paths = glob.glob('/kaggle/input/**/*.csv', recursive=True)
enron_path = next((p for p in csv_paths if 'enron' in p.lower()), None)
if enron_path is None:
    raise FileNotFoundError("Upload enron_spam_data.csv as Kaggle input")
raw = pd.read_csv(enron_path)
raw['text'] = (raw['Subject'].fillna('')+' '+raw['Message'].fillna('')).str.strip()
raw['target'] = raw['Spam/Ham'].map({'spam':1,'ham':0})
enron_full = raw[['text','target']].dropna()
enron_full = enron_full[enron_full['text'].str.len()>0].reset_index(drop=True)
print(f"Enron full: {len(enron_full)} | Spam={(enron_full['target']==1).sum()} | Ham={(enron_full['target']==0).sum()}")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP: IMBALANCE STUDY
# ══════════════════════════════════════════════════════════════════════════════
IMBALANCE_CSV = f'{OUT}/session2_imbalance_results.csv'
IMBALANCE_SUMMARY = f'{OUT}/session2_imbalance_summary.csv'

print("\n" + "="*70)
print("SYSTEMATIC IMBALANCE STUDY")
print("6 ratios × 3 conditions × 5 seeds LSTM + 1 seed BERT")
print("="*70)

for ratio in IMBALANCE_RATIOS:
    spam_pct = round(100/(ratio+1), 1)
    print(f"\n{'='*60}")
    print(f"HAM:SPAM RATIO = {ratio}:1 ({spam_pct}% spam)")
    print(f"{'='*60}")

    subset = create_imbalanced_subset(enron_full, ratio, seed=42)
    n_spam = (subset['target']==1).sum()
    n_ham  = (subset['target']==0).sum()
    print(f"  Subset: {len(subset)} emails | Spam={n_spam} | Ham={n_ham} | Actual ratio={n_ham/n_spam:.2f}x")

    # Fixed stratified split for this ratio
    train_df, test_df = train_test_split(
        subset, test_size=0.2, stratify=subset['target'], random_state=42)
    print(f"  Train: {len(train_df)} | Test: {len(test_df)} | Test spam={(test_df['target']==1).sum()} | Test ham={(test_df['target']==0).sum()}")

    w2i = build_vocab(train_df['text'].tolist())

    # ── LSTM: 5 seeds ─────────────────────────────────────────────────────────
    print(f"\n  LSTM (5 seeds):")
    for seed in LSTM_SEEDS:
        set_seed(seed)
        gan_syn   = generate_gan_spam(train_df,   n=1000, seed=seed)
        smote_syn = generate_smote_spam(train_df, n=1000, seed=seed)
        gan_train   = pd.concat([train_df, gan_syn],   ignore_index=True)
        smote_train = pd.concat([train_df, smote_syn], ignore_index=True)

        for cond, tr_data in [('Baseline',train_df),('GAN-Aug',gan_train),('SMOTE-Aug',smote_train)]:
            m = train_eval_lstm(tr_data, test_df, w2i, seed)
            row = {
                'ham_spam_ratio': ratio, 'spam_pct': spam_pct,
                'model': 'LSTM', 'condition': cond, 'seed': seed,
                'n_train_spam': (train_df['target']==1).sum(),
                'n_train_ham':  (train_df['target']==0).sum(),
                'n_test_spam':  (test_df['target']==1).sum(),
                'n_test_ham':   (test_df['target']==0).sum(),
                **m
            }
            save_row(IMBALANCE_CSV, row)

        # Print seed summary
        base_m  = train_eval_lstm(train_df,    test_df, w2i, seed)
        gan_m   = train_eval_lstm(gan_train,   test_df, w2i, seed)
        smote_m = train_eval_lstm(smote_train, test_df, w2i, seed)
        print(f"    Seed {seed}: Base={base_m['accuracy']:.4f} GAN={gan_m['accuracy']:.4f}({gan_m['accuracy']-base_m['accuracy']:+.4f}) SMOTE={smote_m['accuracy']:.4f}({smote_m['accuracy']-base_m['accuracy']:+.4f})")

    # ── BERT: 1 seed ──────────────────────────────────────────────────────────
    print(f"\n  BERT (seed=42):")
    set_seed(BERT_SEED)
    gan_syn   = generate_gan_spam(train_df,   n=1000, seed=BERT_SEED)
    smote_syn = generate_smote_spam(train_df, n=1000, seed=BERT_SEED)
    gan_train   = pd.concat([train_df, gan_syn],   ignore_index=True)
    smote_train = pd.concat([train_df, smote_syn], ignore_index=True)

    for cond, tr_data in [('Baseline',train_df),('GAN-Aug',gan_train),('SMOTE-Aug',smote_train)]:
        print(f"    Training BERT {cond}...")
        m = train_eval_bert(tr_data, test_df, BERT_SEED)
        row = {
            'ham_spam_ratio': ratio, 'spam_pct': spam_pct,
            'model': 'BERT', 'condition': cond, 'seed': BERT_SEED,
            'n_train_spam': (train_df['target']==1).sum(),
            'n_train_ham':  (train_df['target']==0).sum(),
            'n_test_spam':  (test_df['target']==1).sum(),
            'n_test_ham':   (test_df['target']==0).sum(),
            **m
        }
        save_row(IMBALANCE_CSV, row)
        print(f"    → Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f} FN={m['FN']} FP={m['FP']}")

# ── Compute summary across ratios ─────────────────────────────────────────────
print("\n" + "="*70)
print("IMBALANCE STUDY SUMMARY")
print("="*70)
all_results = pd.read_csv(IMBALANCE_CSV)
summary_rows = []

for ratio in IMBALANCE_RATIOS:
    ratio_data = all_results[all_results['ham_spam_ratio']==ratio]
    spam_pct = round(100/(ratio+1),1)

    for model_type in ['LSTM','BERT']:
        model_data = ratio_data[ratio_data['model']==model_type]
        if model_data.empty: continue

        base_accs = model_data[model_data['condition']=='Baseline']['accuracy'].values
        base_f1s  = model_data[model_data['condition']=='Baseline']['spam_f1'].values

        for cond in ['Baseline','GAN-Aug','SMOTE-Aug']:
            cond_data = model_data[model_data['condition']==cond]
            if cond_data.empty: continue
            accs = cond_data['accuracy'].values
            f1s  = cond_data['spam_f1'].values
            mean_acc, ci_acc = compute_ci(accs)
            mean_f1,  ci_f1  = compute_ci(f1s)

            delta_acc = round(mean_acc - float(np.mean(base_accs)),6) if cond!='Baseline' else 0.0
            delta_f1  = round(mean_f1  - float(np.mean(base_f1s)), 6) if cond!='Baseline' else 0.0

            summary_rows.append({
                'ham_spam_ratio': ratio, 'spam_pct': spam_pct,
                'model': model_type, 'condition': cond,
                'n_seeds': len(accs),
                'mean_accuracy': mean_acc, 'ci_accuracy': ci_acc,
                'mean_spam_f1':  mean_f1,  'ci_spam_f1':  ci_f1,
                'delta_accuracy': delta_acc, 'delta_spam_f1': delta_f1,
            })
            marker = "▲ AUG HELPS" if delta_acc>0.003 else ("▼ AUG HURTS" if delta_acc<-0.003 else "≈ NO EFFECT")
            if cond != 'Baseline':
                print(f"  Ratio {ratio:2d}:1 | {model_type} | {cond:<12}: "
                      f"Acc={mean_acc:.4f}±{ci_acc:.4f} (Δ={delta_acc:+.4f}) {marker}")

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(IMBALANCE_SUMMARY, index=False)

# ── Find crossover point ──────────────────────────────────────────────────────
print("\n" + "="*70)
print("KEY FINDING: AUGMENTATION EFFECTIVENESS BY IMBALANCE RATIO")
print("="*70)
for model_type in ['LSTM','BERT']:
    print(f"\n  {model_type}:")
    for cond in ['GAN-Aug','SMOTE-Aug']:
        print(f"    {cond}:")
        for ratio in IMBALANCE_RATIOS:
            d = summary_df[(summary_df['model']==model_type) &
                           (summary_df['condition']==cond) &
                           (summary_df['ham_spam_ratio']==ratio)]
            if d.empty: continue
            delta = d['delta_accuracy'].values[0]
            spam_pct = d['spam_pct'].values[0]
            direction = "POSITIVE ↑" if delta>0 else "NEGATIVE ↓"
            print(f"      Ratio {ratio:2d}:1 ({spam_pct:4.1f}% spam): Δ={delta:+.4f}  {direction}")

print("\n" + "="*70)
print("MASTER SUMMARY — SESSION 2")
print("Copy this entire block and send to Claude")
print("="*70)
print(summary_df.to_string(index=False))
print(f"\nRaw results: {IMBALANCE_CSV}")
print(f"Summary:     {IMBALANCE_SUMMARY}")
print(f"\nSESSION 2 COMPLETE.")
