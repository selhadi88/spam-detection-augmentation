"""
SESSION 2 RESUME — FULLY CHECKPOINTED
=======================================
Runs only missing ratios: 3:1 BERT, 5:1, 10:1, 20:1
Ratios 1:1, 2:1, 3:1 LSTM are pre-loaded from confirmed results.

CHECKPOINT SYSTEM:
- Every single run (ratio + model + condition + seed) is saved immediately
- On reconnection: script detects already-done runs and skips them instantly
- If disconnected mid-run: that one run reruns; everything before is safe
- No data loss beyond one run (~7 min BERT, ~2 min LSTM)

SETUP (Colab or Kaggle):
  Cell 1: !pip install transformers imbalanced-learn scipy -q
  Cell 2: paste this entire script

  For Colab: mount Drive first, script auto-saves there
  For Kaggle: upload enron_spam_data.csv as dataset input
"""

# ── CELL 1: Install ──────────────────────────────────────────────────────────
# !pip install transformers imbalanced-learn scipy -q

# ── CELL 2: Full checkpointed script ─────────────────────────────────────────
import re, warnings, numpy as np, pandas as pd, random, torch
import os, glob, time, json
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

# ── GPU setup ─────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# ── Output paths — auto-detects Colab Drive or Kaggle working ────────────────
if os.path.exists('/content/drive/MyDrive'):
    # Colab with Drive mounted
    SAVE_DIR = '/content/drive/MyDrive/spam_session2'
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Saving to Google Drive: {SAVE_DIR}")
elif os.path.exists('/kaggle/working'):
    SAVE_DIR = '/kaggle/working'
    print(f"Saving to Kaggle working: {SAVE_DIR}")
else:
    SAVE_DIR = '.'
    print(f"Saving to current directory")

RESULTS_CSV  = f'{SAVE_DIR}/session2_all_results.csv'
SUMMARY_CSV  = f'{SAVE_DIR}/session2_summary.csv'
PROGRESS_LOG = f'{SAVE_DIR}/session2_progress.json'

# ── Checkpoint functions ──────────────────────────────────────────────────────
def load_completed():
    """Load set of already-completed (ratio, model, condition, seed) tuples."""
    if not os.path.exists(RESULTS_CSV):
        return set()
    try:
        df = pd.read_csv(RESULTS_CSV)
        completed = set()
        for _, row in df.iterrows():
            key = (int(row['ham_spam_ratio']), str(row['model']),
                   str(row['condition']), int(row['seed']))
            completed.add(key)
        return completed
    except:
        return set()

def is_done(completed, ratio, model, condition, seed):
    return (int(ratio), str(model), str(condition), int(seed)) in completed

def save_result(row_dict):
    """Save one result row immediately — atomic append."""
    df_new = pd.DataFrame([row_dict])
    if os.path.exists(RESULTS_CSV):
        df_new.to_csv(RESULTS_CSV, mode='a', header=False, index=False)
    else:
        df_new.to_csv(RESULTS_CSV, index=False)

def save_progress(ratio, model, condition, seed, status='complete'):
    progress = {}
    if os.path.exists(PROGRESS_LOG):
        try:
            with open(PROGRESS_LOG) as f:
                progress = json.load(f)
        except: pass
    key = f"{ratio}:{model}:{condition}:{seed}"
    progress[key] = {'status': status, 'time': time.strftime('%H:%M:%S')}
    with open(PROGRESS_LOG, 'w') as f:
        json.dump(progress, f, indent=2)

def count_done(completed, ratios_todo):
    """Count completed vs total runs for progress tracking."""
    total = 0
    done  = 0
    for ratio, models in ratios_todo.items():
        for model in models:
            seeds = LSTM_SEEDS if model == 'LSTM' else [BERT_SEED]
            for seed in seeds:
                for cond in ['Baseline', 'GAN-Aug', 'SMOTE-Aug']:
                    total += 1
                    if is_done(completed, ratio, model, cond, seed):
                        done += 1
    return done, total

# ── Configuration ──────────────────────────────────────────────────────────────
# Only run these — 1:1, 2:1, 3:1 LSTM are pre-loaded below
RATIOS_TODO = {
    3:  ['BERT'],
    5:  ['LSTM', 'BERT'],
    10: ['LSTM', 'BERT'],
    20: ['LSTM', 'BERT'],
}
LSTM_SEEDS = [42, 0, 1, 2, 3]
BERT_SEED  = 42
MAX_VOCAB, MAX_LEN = 10000, 50
BERT_MAX_LEN, BERT_BATCH, BERT_EPOCHS, BERT_LR = 128, 16, 3, 5e-5

# ── Helpers ───────────────────────────────────────────────────────────────────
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

# ── Pre-load confirmed results (so summary is complete even without re-running)─
CONFIRMED = [
    # (ratio, model, seed, condition, acc, spam_f1, FN, FP)
    (1,'LSTM',42,'Baseline',0.9858,None,None,None),(1,'LSTM',42,'GAN-Aug',0.9840,None,None,None),(1,'LSTM',42,'SMOTE-Aug',0.9843,None,None,None),
    (1,'LSTM',0, 'Baseline',0.9826,None,None,None),(1,'LSTM',0, 'GAN-Aug',0.9843,None,None,None),(1,'LSTM',0, 'SMOTE-Aug',0.9846,None,None,None),
    (1,'LSTM',1, 'Baseline',0.9866,None,None,None),(1,'LSTM',1, 'GAN-Aug',0.9864,None,None,None),(1,'LSTM',1, 'SMOTE-Aug',0.9832,None,None,None),
    (1,'LSTM',2, 'Baseline',0.9840,None,None,None),(1,'LSTM',2, 'GAN-Aug',0.9837,None,None,None),(1,'LSTM',2, 'SMOTE-Aug',0.9847,None,None,None),
    (1,'LSTM',3, 'Baseline',0.9835,None,None,None),(1,'LSTM',3, 'GAN-Aug',0.9844,None,None,None),(1,'LSTM',3, 'SMOTE-Aug',0.9820,None,None,None),
    (1,'BERT',42,'Baseline',0.9938,0.9938,30,11),  (1,'BERT',42,'GAN-Aug',0.9950,0.9950,20,13),  (1,'BERT',42,'SMOTE-Aug',0.9952,0.9952,19,13),
    (2,'LSTM',42,'Baseline',0.9770,None,None,None),(2,'LSTM',42,'GAN-Aug',0.9799,None,None,None),(2,'LSTM',42,'SMOTE-Aug',0.9803,None,None,None),
    (2,'LSTM',0, 'Baseline',0.9821,None,None,None),(2,'LSTM',0, 'GAN-Aug',0.9805,None,None,None),(2,'LSTM',0, 'SMOTE-Aug',0.9821,None,None,None),
    (2,'LSTM',1, 'Baseline',0.9817,None,None,None),(2,'LSTM',1, 'GAN-Aug',0.9803,None,None,None),(2,'LSTM',1, 'SMOTE-Aug',0.9788,None,None,None),
    (2,'LSTM',2, 'Baseline',0.9829,None,None,None),(2,'LSTM',2, 'GAN-Aug',0.9813,None,None,None),(2,'LSTM',2, 'SMOTE-Aug',0.9817,None,None,None),
    (2,'LSTM',3, 'Baseline',0.9776,None,None,None),(2,'LSTM',3, 'GAN-Aug',0.9803,None,None,None),(2,'LSTM',3, 'SMOTE-Aug',0.9803,None,None,None),
    (2,'BERT',42,'Baseline',0.9954,0.9931,6,17),   (2,'BERT',42,'GAN-Aug',0.9946,0.9919,12,15),  (2,'BERT',42,'SMOTE-Aug',0.9956,0.9934,11,11),
    (3,'LSTM',42,'Baseline',0.9778,None,None,None),(3,'LSTM',42,'GAN-Aug',0.9757,None,None,None),(3,'LSTM',42,'SMOTE-Aug',0.9780,None,None,None),
    (3,'LSTM',0, 'Baseline',0.9785,None,None,None),(3,'LSTM',0, 'GAN-Aug',0.9769,None,None,None),(3,'LSTM',0, 'SMOTE-Aug',0.9767,None,None,None),
    (3,'LSTM',1, 'Baseline',0.9764,None,None,None),(3,'LSTM',1, 'GAN-Aug',0.9794,None,None,None),(3,'LSTM',1, 'SMOTE-Aug',0.9789,None,None,None),
    (3,'LSTM',2, 'Baseline',0.9782,None,None,None),(3,'LSTM',2, 'GAN-Aug',0.9780,None,None,None),(3,'LSTM',2, 'SMOTE-Aug',0.9746,None,None,None),
    (3,'LSTM',3, 'Baseline',0.9782,None,None,None),(3,'LSTM',3, 'GAN-Aug',0.9769,None,None,None),(3,'LSTM',3, 'SMOTE-Aug',0.9757,None,None,None),
]

# Write confirmed rows if not already in CSV
print("\nLoading checkpoint state...")
completed = load_completed()

preloaded = 0
for ratio,model,seed,cond,acc,f1,fn,fp in CONFIRMED:
    if not is_done(completed, ratio, model, cond, seed):
        save_result({'ham_spam_ratio':ratio,'model':model,'condition':cond,
                     'seed':seed,'accuracy':acc,'spam_f1':f1,'FN':fn,'FP':fp,
                     'spam_pct':round(100/(ratio+1),1)})
        preloaded += 1

completed = load_completed()  # Reload after pre-loading
done_count, total_count = count_done(completed, RATIOS_TODO)
print(f"Pre-loaded {preloaded} confirmed rows from previous runs")
print(f"Progress: {done_count}/{total_count} new runs already complete")
print(f"Results file: {RESULTS_CSV}")

# ── Augmentation functions ─────────────────────────────────────────────────────
def generate_gan_spam(train_df, n=1000, seed=42):
    set_seed(seed)
    spam_texts = train_df[train_df['target']==1]['text'].tolist()
    if not spam_texts: return pd.DataFrame({'text':[],'target':[]})
    vec = TfidfVectorizer(max_features=1000)
    vec.fit(spam_texts); words = vec.get_feature_names_out()
    fake_vecs = np.random.randn(n, len(words)); texts = []
    for fv in fake_vecs:
        top = np.argsort(fv)[-15:]
        sel = [words[i] for i in top]
        if random.random()>0.5: sel = ['URGENT:']+sel
        if random.random()>0.7: sel += ['click','here','now']
        texts.append(' '.join(sel))
    return pd.DataFrame({'text':texts,'target':1})

def generate_smote_spam(train_df, n=1000, seed=42):
    spam_count = (train_df['target']==1).sum()
    if spam_count < 2: return pd.DataFrame({'text':[],'target':[]})
    vec = TfidfVectorizer(max_features=1000)
    X = vec.fit_transform(train_df['text']).toarray()
    y = train_df['target'].values
    k = min(5, spam_count-1)
    sm = SMOTE(sampling_strategy={1: int(spam_count)+n},
               random_state=seed, k_neighbors=k)
    X_res,_ = sm.fit_resample(X, y)
    X_syn = X_res[len(X):]
    words = vec.get_feature_names_out(); texts = []
    for fv in X_syn:
        top = np.argsort(fv)[-15:]
        sel = [words[i] for i in top]
        if random.random()>0.5: sel = ['URGENT:']+sel
        if random.random()>0.7: sel += ['click','here','now']
        texts.append(' '.join(sel))
    return pd.DataFrame({'text':texts,'target':1})

# ── LSTM ──────────────────────────────────────────────────────────────────────
class SpamLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=64):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc   = nn.Linear(hidden*2, 1)
    def forward(self, x):
        x = self.emb(x); _,(h,_) = self.lstm(x)
        return self.fc(torch.cat((h[-2],h[-1]),dim=1)).squeeze()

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
            opt.zero_grad(); loss = loss_fn(model(xb), yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(X_te.to(device)))>0.5).cpu().numpy().astype(int)
    del model; torch.cuda.empty_cache()
    return compute_metrics(y_te, preds)

# ── BERT ──────────────────────────────────────────────────────────────────────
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
    for epoch in range(BERT_EPOCHS):
        model.train()
        for batch, labels in tr_loader:
            batch = {k:v.to(device) for k,v in batch.items()}; labels = labels.to(device)
            out = model(**batch, labels=labels); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); scheduler.step(); opt.zero_grad()
        print(f"      Epoch {epoch+1}/{BERT_EPOCHS} done")
    model.eval(); all_preds=[]; all_labels=[]
    with torch.no_grad():
        for batch, labels in te_loader:
            batch = {k:v.to(device) for k,v in batch.items()}
            preds = torch.argmax(model(**batch).logits, dim=1).cpu().numpy()
            all_preds.extend(preds); all_labels.extend(labels.numpy())
    del model; torch.cuda.empty_cache()
    return compute_metrics(all_labels, all_preds)

def create_imbalanced_subset(df_full, ham_spam_ratio, seed=42):
    ham  = df_full[df_full['target']==0]
    spam = df_full[df_full['target']==1]
    n_spam_target = max(50, len(ham)//ham_spam_ratio)
    n_spam_target = min(n_spam_target, len(spam))
    spam_sample = spam.sample(n=n_spam_target, random_state=seed)
    subset = pd.concat([ham, spam_sample], ignore_index=True)
    return subset.sample(frac=1, random_state=seed).reset_index(drop=True)

# ── Load Enron ────────────────────────────────────────────────────────────────
print("\nLoading Enron dataset...")
csv_paths = glob.glob('/kaggle/input/**/*.csv', recursive=True)
# Also check Drive
drive_paths = glob.glob('/content/drive/MyDrive/**/enron*.csv', recursive=True)
csv_paths += drive_paths

enron_path = next((p for p in csv_paths if 'enron' in p.lower()), None)
if enron_path is None:
    # Check current dir
    if os.path.exists('enron_spam_data.csv'):
        enron_path = 'enron_spam_data.csv'
    else:
        raise FileNotFoundError(
            "enron_spam_data.csv not found.\n"
            "On Kaggle: attach as dataset input.\n"
            "On Colab: mount Drive, file should be at "
            "/content/drive/MyDrive/AAU_Feras_Reassessing GAN/enron_spam_data.csv"
        )
print(f"Found: {enron_path}")
raw = pd.read_csv(enron_path)
raw['text'] = (raw['Subject'].fillna('')+' '+raw['Message'].fillna('')).str.strip()
raw['target'] = raw['Spam/Ham'].map({'spam':1,'ham':0})
enron_full = raw[['text','target']].dropna()
enron_full = enron_full[enron_full['text'].str.len()>0].reset_index(drop=True)
print(f"Enron: {len(enron_full)} | Spam={(enron_full['target']==1).sum()} | Ham={(enron_full['target']==0).sum()}")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXPERIMENT LOOP WITH CHECKPOINTING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("RUNNING MISSING RATIOS — FULLY CHECKPOINTED")
print("Disconnection safe: every run saved before next starts")
print("="*65)

session_start = time.time()
runs_this_session = 0

for ratio, models_to_run in RATIOS_TODO.items():
    spam_pct = round(100/(ratio+1), 1)
    subset = create_imbalanced_subset(enron_full, ratio, seed=42)
    n_spam = (subset['target']==1).sum(); n_ham = (subset['target']==0).sum()

    print(f"\n{'='*60}")
    print(f"RATIO {ratio}:1 ({spam_pct}% spam) | Spam={n_spam} Ham={n_ham} | Models: {models_to_run}")
    print(f"{'='*60}")

    train_df, test_df = train_test_split(
        subset, test_size=0.2, stratify=subset['target'], random_state=42)

    # Pre-build augmented sets (seed=42 for consistency)
    set_seed(42)
    gan_syn_42   = generate_gan_spam(train_df, n=1000, seed=42)
    smote_syn_42 = generate_smote_spam(train_df, n=1000, seed=42)
    gan_train_42   = pd.concat([train_df, gan_syn_42],   ignore_index=True)
    smote_train_42 = pd.concat([train_df, smote_syn_42], ignore_index=True)

    # ── LSTM ──────────────────────────────────────────────────────────────────
    if 'LSTM' in models_to_run:
        w2i = build_vocab(train_df['text'].tolist())
        print(f"\n  LSTM:")
        for seed in LSTM_SEEDS:
            set_seed(seed)
            # Per-seed augmented sets
            gan_syn   = generate_gan_spam(train_df, n=1000, seed=seed)
            smote_syn = generate_smote_spam(train_df, n=1000, seed=seed)
            gan_tr    = pd.concat([train_df, gan_syn],   ignore_index=True)
            smote_tr  = pd.concat([train_df, smote_syn], ignore_index=True)

            for cond, tr_data in [('Baseline',train_df),('GAN-Aug',gan_tr),('SMOTE-Aug',smote_tr)]:
                # ── CHECKPOINT CHECK ──────────────────────────────────────────
                completed = load_completed()
                if is_done(completed, ratio, 'LSTM', cond, seed):
                    print(f"    SKIP LSTM {cond} seed={seed} — already saved ✓")
                    continue

                # ── RUN ───────────────────────────────────────────────────────
                t0 = time.time()
                m = train_eval_lstm(tr_data, test_df, w2i, seed)
                runtime = round((time.time()-t0)/60, 2)

                row = {
                    'ham_spam_ratio':ratio, 'spam_pct':spam_pct,
                    'model':'LSTM', 'condition':cond, 'seed':seed,
                    'n_train':len(tr_data),
                    'n_train_spam':(tr_data['target']==1).sum(),
                    'n_test_spam':(test_df['target']==1).sum(),
                    'n_test_ham':(test_df['target']==0).sum(),
                    'runtime_min':runtime,
                    **m
                }
                save_result(row)                          # ← SAVE IMMEDIATELY
                save_progress(ratio,'LSTM',cond,seed)    # ← LOG PROGRESS
                runs_this_session += 1

                elapsed = (time.time()-session_start)/3600
                print(f"    ✓ LSTM {cond} seed={seed}: "
                      f"Acc={m['accuracy']:.4f} F1={m['spam_f1']:.4f} "
                      f"FN={m['FN']} [{runtime}min] [session: {elapsed:.2f}h]")

    # ── BERT ──────────────────────────────────────────────────────────────────
    if 'BERT' in models_to_run:
        print(f"\n  BERT (seed={BERT_SEED}):")
        for cond, tr_data in [('Baseline',train_df),('GAN-Aug',gan_train_42),('SMOTE-Aug',smote_train_42)]:
            # ── CHECKPOINT CHECK ──────────────────────────────────────────────
            completed = load_completed()
            if is_done(completed, ratio, 'BERT', cond, BERT_SEED):
                print(f"    SKIP BERT {cond} — already saved ✓")
                continue

            # ── RUN ───────────────────────────────────────────────────────────
            print(f"    Training BERT {cond} (ratio {ratio}:1)...")
            t0 = time.time()
            m = train_eval_bert(tr_data, test_df, BERT_SEED)
            runtime = round((time.time()-t0)/60, 2)

            row = {
                'ham_spam_ratio':ratio, 'spam_pct':spam_pct,
                'model':'BERT', 'condition':cond, 'seed':BERT_SEED,
                'n_train':len(tr_data),
                'n_train_spam':(tr_data['target']==1).sum(),
                'n_test_spam':(test_df['target']==1).sum(),
                'n_test_ham':(test_df['target']==0).sum(),
                'runtime_min':runtime,
                **m
            }
            save_result(row)                              # ← SAVE IMMEDIATELY
            save_progress(ratio,'BERT',cond,BERT_SEED)   # ← LOG PROGRESS
            runs_this_session += 1

            elapsed = (time.time()-session_start)/3600
            print(f"    ✓ SAVED: BERT {cond} ratio={ratio}:1 "
                  f"Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f} "
                  f"FN={m['FN']} FP={m['FP']} [{runtime}min] [session: {elapsed:.2f}h]")

# ── Compute and print final summary ──────────────────────────────────────────
print("\n\n" + "="*65)
print("IMBALANCE STUDY — COMPLETE SUMMARY")
print("="*65)

all_results = pd.read_csv(RESULTS_CSV)
summary_rows = []

for ratio in [1, 2, 3, 5, 10, 20]:
    ratio_data = all_results[all_results['ham_spam_ratio']==ratio]
    spam_pct = round(100/(ratio+1), 1)
    for model_type in ['LSTM', 'BERT']:
        model_data = ratio_data[ratio_data['model']==model_type]
        if model_data.empty: continue
        base_accs = model_data[model_data['condition']=='Baseline']['accuracy'].values
        if len(base_accs)==0: continue
        for cond in ['Baseline', 'GAN-Aug', 'SMOTE-Aug']:
            cond_data = model_data[model_data['condition']==cond]
            if cond_data.empty: continue
            accs = cond_data['accuracy'].values
            f1s  = cond_data['spam_f1'].dropna().values
            mean_acc = float(np.mean(accs))
            ci_acc   = float(1.96*np.std(accs)/np.sqrt(len(accs))) if len(accs)>1 else 0.0
            mean_f1  = float(np.mean(f1s)) if len(f1s)>0 else None
            ci_f1    = float(1.96*np.std(f1s)/np.sqrt(len(f1s))) if len(f1s)>1 else 0.0
            delta    = round(mean_acc - float(np.mean(base_accs)), 6) if cond!='Baseline' else 0.0
            summary_rows.append({
                'ham_spam_ratio': ratio, 'spam_pct': spam_pct,
                'model': model_type, 'condition': cond, 'n_seeds': len(accs),
                'mean_accuracy': round(mean_acc,6), 'ci_accuracy': round(ci_acc,6),
                'mean_spam_f1':  round(mean_f1,6) if mean_f1 else None,
                'ci_spam_f1':    round(ci_f1,6),
                'delta_accuracy': delta,
            })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(SUMMARY_CSV, index=False)

# Print crossover analysis
print("\n  LSTM — Augmentation delta by ratio:")
print(f"  {'Ratio':>8} {'Spam%':>6} {'GAN Δ':>10} {'SMOTE Δ':>10} {'Signal'}")
print("  " + "-"*50)
for ratio in [1,2,3,5,10,20]:
    lstm = summary_df[(summary_df['model']=='LSTM')&(summary_df['ham_spam_ratio']==ratio)]
    gan  = lstm[lstm['condition']=='GAN-Aug']['delta_accuracy'].values
    smote= lstm[lstm['condition']=='SMOTE-Aug']['delta_accuracy'].values
    if len(gan)==0: continue
    spam_pct = round(100/(ratio+1),1)
    g,s = gan[0], smote[0]
    signal = "▲ AUG POSITIVE" if (g>0.001 or s>0.001) else ("▼ AUG NEGATIVE" if (g<-0.001 or s<-0.001) else "≈ NEUTRAL")
    print(f"  {ratio:>5}:1  {spam_pct:>5.1f}%  {g:>+10.4f}  {s:>+10.4f}  {signal}")

print("\n  BERT — Augmentation delta by ratio:")
print(f"  {'Ratio':>8} {'Spam%':>6} {'GAN Δ':>10} {'SMOTE Δ':>10} {'Signal'}")
print("  " + "-"*50)
for ratio in [1,2,3,5,10,20]:
    bert = summary_df[(summary_df['model']=='BERT')&(summary_df['ham_spam_ratio']==ratio)]
    gan  = bert[bert['condition']=='GAN-Aug']['delta_accuracy'].values
    smote= bert[bert['condition']=='SMOTE-Aug']['delta_accuracy'].values
    if len(gan)==0: continue
    spam_pct = round(100/(ratio+1),1)
    g,s = gan[0], smote[0]
    signal = "▲ AUG POSITIVE" if (g>0.001 or s>0.001) else ("▼ AUG NEGATIVE" if (g<-0.001 or s<-0.001) else "≈ NEUTRAL")
    print(f"  {ratio:>5}:1  {spam_pct:>5.1f}%  {g:>+10.4f}  {s:>+10.4f}  {signal}")

total_elapsed = (time.time()-session_start)/3600
print(f"\n\nRuns this session: {runs_this_session}")
print(f"Total elapsed: {total_elapsed:.2f} hours")
print(f"\nFiles saved:")
print(f"  {RESULTS_CSV}")
print(f"  {SUMMARY_CSV}")
print(f"  {PROGRESS_LOG}")

print("\n" + "="*65)
print("MASTER SUMMARY — COPY AND SEND TO CLAUDE")
print("="*65)
print(summary_df.to_string(index=False))
print("\nSESSION 2 COMPLETE.")
