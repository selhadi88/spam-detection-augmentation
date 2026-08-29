"""
DS2 ENRON — BERT ONLY (Baseline + GAN-Aug + SMOTE-Aug)
=====================================================
Run on Kaggle (recommended) or Colab T4 GPU.
Expected runtime: 45-60 minutes.

Results are saved to /kaggle/working/ds2_bert_results.txt (Kaggle)
or Google Drive (Colab) after EACH model — so if session dies,
already-finished models are saved.

HOW TO RUN ON KAGGLE (recommended — sessions last 12 hours):
  1. Go to kaggle.com/code → New Notebook
  2. Settings → Accelerator → GPU T4 x2
  3. Upload enron_spam_data.csv to the notebook's data section
  4. Paste this script and run all cells
  5. Copy the MASTER SUMMARY at the end and send to Claude
"""

# ── CELL 1: Install ──────────────────────────────────────────────────────────
# Run this cell first:
# !pip install transformers imbalanced-learn -q

# ── CELL 2: Full script ──────────────────────────────────────────────────────
import re, warnings, numpy as np, pandas as pd, random, torch, os, io
import urllib.request, zipfile
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE
from scipy import stats
from transformers import (BertTokenizer, BertForSequenceClassification,
                           get_linear_schedule_with_warmup)
warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Output path — works on both Kaggle and Colab ─────────────────────────────
if os.path.exists('/kaggle/working'):
    OUT_DIR = '/kaggle/working'
elif os.path.exists('/content/drive/MyDrive'):
    OUT_DIR = '/content/drive/MyDrive'
else:
    OUT_DIR = '.'
RESULTS_FILE = os.path.join(OUT_DIR, 'ds2_bert_results.txt')
print(f"Results will be saved to: {RESULTS_FILE}")

def save_result(text):
    """Append result to file immediately after each model finishes."""
    with open(RESULTS_FILE, 'a') as f:
        f.write(text + '\n')
    print(f"[SAVED] {RESULTS_FILE}")

# ── Helpers ──────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return dict(
        accuracy  = round(accuracy_score(y_true, y_pred), 4),
        ham_prec  = round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        ham_rec   = round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        spam_prec = round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        spam_rec  = round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        spam_f1   = round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
        total_errors=int(fp+fn),
    )

def mcnemar_test(pred_a, pred_b, true_labels):
    a_ok = (np.array(pred_a) == np.array(true_labels)).astype(int)
    b_ok = (np.array(pred_b) == np.array(true_labels)).astype(int)
    a_only   = int(((a_ok==1)&(b_ok==0)).sum())
    b_only   = int(((a_ok==0)&(b_ok==1)).sum())
    both_ok  = int(((a_ok==1)&(b_ok==1)).sum())
    both_bad = int(((a_ok==0)&(b_ok==0)).sum())
    denom = a_only + b_only
    if denom == 0:
        stat, pval = 0.0, 1.0
    else:
        stat = (abs(a_only - b_only) - 1)**2 / denom
        pval = 1 - stats.chi2.cdf(stat, 1)
    return dict(both_ok=both_ok, a_only=a_only, b_only=b_only, both_bad=both_bad,
                stat=round(float(stat),4), pval=round(float(pval),4))

# ── Augmentation generators ──────────────────────────────────────────────────
def generate_gan_spam(train_df, n_samples=1000):
    spam_texts = train_df[train_df['target']==1]['text'].tolist()
    vec = TfidfVectorizer(max_features=1000)
    vec.fit(spam_texts)
    words = vec.get_feature_names_out()
    np.random.seed(SEED)
    fake_vecs = np.random.randn(n_samples, len(words))
    texts = []
    for fv in fake_vecs:
        top_idx = np.argsort(fv)[-15:]
        selected = [words[i] for i in top_idx if i < len(words)]
        if random.random() > 0.5: selected = ['URGENT:'] + selected
        if random.random() > 0.7: selected += ['click', 'here', 'now']
        texts.append(' '.join(selected))
    return pd.DataFrame({'text': texts, 'target': 1})

def generate_smote_spam(train_df, n_samples=1000):
    vec = TfidfVectorizer(max_features=1000)
    X = vec.fit_transform(train_df['text']).toarray()
    y = train_df['target'].values
    n_spam_target = int((y==1).sum()) + n_samples
    sm = SMOTE(sampling_strategy={1: n_spam_target}, random_state=SEED, k_neighbors=5)
    X_res, _ = sm.fit_resample(X, y)
    X_syn = X_res[len(X):]
    words = vec.get_feature_names_out()
    texts = []
    for fv in X_syn:
        top_idx = np.argsort(fv)[-15:]
        selected = [words[i] for i in top_idx if i < len(words)]
        if random.random() > 0.5: selected = ['URGENT:'] + selected
        if random.random() > 0.7: selected += ['click', 'here', 'now']
        texts.append(' '.join(selected))
    return pd.DataFrame({'text': texts, 'target': 1})

# ── BERT training ────────────────────────────────────────────────────────────
BERT_MAX_LEN = 128
BERT_BATCH   = 16
BERT_EPOCHS  = 3
BERT_LR      = 5e-5

class EmailDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(list(texts), truncation=True, padding=True,
                             max_length=BERT_MAX_LEN, return_tensors='pt')
        self.labels = torch.tensor(list(labels), dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {k: v[i] for k,v in self.enc.items()}, self.labels[i]

def train_eval_bert(train_df, test_df, label):
    print(f"\n{'='*50}")
    print(f"BERT {label}  |  n_train={len(train_df)}")
    print(f"{'='*50}")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2).to(device)

    tr_ds = EmailDataset(train_df['text'].values, train_df['target'].values, tokenizer)
    te_ds = EmailDataset(test_df['text'].values,  test_df['target'].values,  tokenizer)
    tr_loader = DataLoader(tr_ds, batch_size=BERT_BATCH, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=BERT_BATCH*2)

    opt = optim.AdamW(model.parameters(), lr=BERT_LR, weight_decay=0.01)
    total_steps = len(tr_loader) * BERT_EPOCHS
    scheduler = get_linear_schedule_with_warmup(opt, 0, total_steps)

    for epoch in range(BERT_EPOCHS):
        model.train(); total_loss = 0
        for batch, labels in tr_loader:
            batch  = {k: v.to(device) for k,v in batch.items()}
            labels = labels.to(device)
            out = model(**batch, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); scheduler.step(); opt.zero_grad()
            total_loss += out.loss.item()
        avg = total_loss / len(tr_loader)
        print(f"  Epoch {epoch+1}/{BERT_EPOCHS}  avg loss: {avg:.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch, labels in te_loader:
            batch = {k: v.to(device) for k,v in batch.items()}
            preds = torch.argmax(model(**batch).logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    m = compute_metrics(all_labels, all_preds)
    m['preds'] = all_preds; m['true'] = all_labels
    print(f"  → Acc={m['accuracy']:.4f} | SpamF1={m['spam_f1']:.4f} | "
          f"FN={m['FN']} | FP={m['FP']} | Errors={m['total_errors']}")

    # Save immediately to file
    result_line = (
        f"BERT {label}: Acc={m['accuracy']:.4f} HamP={m['ham_prec']:.4f} "
        f"HamR={m['ham_rec']:.4f} SpamP={m['spam_prec']:.4f} "
        f"SpamR={m['spam_rec']:.4f} SpamF1={m['spam_f1']:.4f} "
        f"TN={m['TN']} FP={m['FP']} FN={m['FN']} TP={m['TP']}"
    )
    save_result(result_line)

    del model; torch.cuda.empty_cache()
    return m

# ── Load Enron dataset ────────────────────────────────────────────────────────
print("\nLoading Enron dataset...")

# Try multiple sources — Kaggle input first, then Drive, then download
enron_raw = None

# Option 1: Kaggle input directory
for path in ['/kaggle/input/enron-spam/enron_spam_data.csv',
             '/kaggle/input/enron-spam-dataset/enron_spam_data.csv',
             '/kaggle/input/enron_spam_data.csv']:
    if os.path.exists(path):
        enron_raw = pd.read_csv(path)
        print(f"Loaded from Kaggle input: {path}")
        break

# Option 2: Colab Drive (your file was here before)
if enron_raw is None:
    drive_paths = [
        '/content/drive/MyDrive/AAU_Feras_Reassessing GAN/enron_spam_data.csv',
        '/content/drive/MyDrive/enron_spam_data.csv',
    ]
    for path in drive_paths:
        if os.path.exists(path):
            enron_raw = pd.read_csv(path)
            print(f"Loaded from Drive: {path}")
            break

# Option 3: Current directory
if enron_raw is None:
    for fname in ['enron_spam_data.csv', 'enron_data.csv']:
        if os.path.exists(fname):
            enron_raw = pd.read_csv(fname)
            print(f"Loaded from current dir: {fname}")
            break

if enron_raw is None:
    raise FileNotFoundError(
        "enron_spam_data.csv not found. "
        "On Kaggle: add it as a dataset. "
        "On Colab: mount Drive and update the path above."
    )

# ── Preprocess ───────────────────────────────────────────────────────────────
print(f"Raw shape: {enron_raw.shape}")
print(f"Columns: {enron_raw.columns.tolist()}")

# Handle different column name formats
if 'Spam/Ham' in enron_raw.columns:
    enron_raw['target'] = enron_raw['Spam/Ham'].map({'spam':1,'ham':0})
elif 'label' in enron_raw.columns:
    enron_raw['target'] = enron_raw['label']
elif 'target' in enron_raw.columns:
    enron_raw['target'] = enron_raw['target'].map({'spam':1,'ham':0}).fillna(enron_raw['target'])

if 'Subject' in enron_raw.columns and 'Message' in enron_raw.columns:
    enron_raw['text'] = (enron_raw['Subject'].fillna('') + ' ' +
                          enron_raw['Message'].fillna('')).str.strip()
elif 'text' not in enron_raw.columns:
    # Try to identify text column
    text_col = [c for c in enron_raw.columns if c.lower() in ['text','body','email','content']]
    enron_raw['text'] = enron_raw[text_col[0]].fillna('')

en = enron_raw[['text','target']].dropna()
en['target'] = en['target'].astype(int)
en = en[en['text'].str.strip().str.len() > 0].reset_index(drop=True)
print(f"Processed: {len(en)} | Spam={(en['target']==1).sum()} | Ham={(en['target']==0).sum()}")

# ── Split ─────────────────────────────────────────────────────────────────────
en_train, en_test = train_test_split(
    en, test_size=0.2, stratify=en['target'], random_state=SEED)
print(f"Train: {len(en_train)} | Test (held out): {len(en_test)}")
print(f"Test spam: {(en_test['target']==1).sum()} | Test ham: {(en_test['target']==0).sum()}")

# ── Build augmented training sets ─────────────────────────────────────────────
print("\nGenerating GAN synthetic spam (1,000)...")
en_gan_syn   = generate_gan_spam(en_train, n_samples=1000)
en_gan_train = pd.concat([en_train, en_gan_syn], ignore_index=True)
print(f"GAN train: {len(en_gan_train)} | Spam={(en_gan_train['target']==1).sum()}")

print("\nGenerating SMOTE synthetic spam (1,000)...")
en_smote_syn   = generate_smote_spam(en_train, n_samples=1000)
en_smote_train = pd.concat([en_train, en_smote_syn], ignore_index=True)
print(f"SMOTE train: {len(en_smote_train)} | Spam={(en_smote_train['target']==1).sum()}")

# ── Run all 3 BERT conditions ────────────────────────────────────────────────
save_result("\n=== DS2 ENRON BERT RESULTS ===")
save_result(f"Test set: {len(en_test)} samples | Spam={(en_test['target']==1).sum()} | Ham={(en_test['target']==0).sum()}")

bert_base  = train_eval_bert(en_train,       en_test, "Baseline")
bert_gan   = train_eval_bert(en_gan_train,   en_test, "GAN-Aug")
bert_smote = train_eval_bert(en_smote_train, en_test, "SMOTE-Aug")

# ── McNemar tests ─────────────────────────────────────────────────────────────
mn_gan   = mcnemar_test(bert_base['preds'], bert_gan['preds'],   bert_base['true'])
mn_smote = mcnemar_test(bert_base['preds'], bert_smote['preds'], bert_base['true'])

# ── Print and save full summary ───────────────────────────────────────────────
print("\n\n" + "="*65)
print("MASTER SUMMARY — COPY THIS ENTIRE BLOCK AND SEND TO CLAUDE")
print("="*65)

summary = f"""
DS2 ENRON BERT — FULL RESULTS
Test set: {len(en_test)} samples | Spam={(en_test['target']==1).sum()} | Ham={(en_test['target']==0).sum()}

BERT Baseline:   Acc={bert_base['accuracy']:.4f}  HamP={bert_base['ham_prec']:.4f}  HamR={bert_base['ham_rec']:.4f}  SpamP={bert_base['spam_prec']:.4f}  SpamR={bert_base['spam_rec']:.4f}  SpamF1={bert_base['spam_f1']:.4f}  TN={bert_base['TN']}  FP={bert_base['FP']}  FN={bert_base['FN']}  TP={bert_base['TP']}  Errors={bert_base['total_errors']}
BERT GAN-Aug:    Acc={bert_gan['accuracy']:.4f}  HamP={bert_gan['ham_prec']:.4f}  HamR={bert_gan['ham_rec']:.4f}  SpamP={bert_gan['spam_prec']:.4f}  SpamR={bert_gan['spam_rec']:.4f}  SpamF1={bert_gan['spam_f1']:.4f}  TN={bert_gan['TN']}  FP={bert_gan['FP']}  FN={bert_gan['FN']}  TP={bert_gan['TP']}  Errors={bert_gan['total_errors']}
BERT SMOTE-Aug:  Acc={bert_smote['accuracy']:.4f}  HamP={bert_smote['ham_prec']:.4f}  HamR={bert_smote['ham_rec']:.4f}  SpamP={bert_smote['spam_prec']:.4f}  SpamR={bert_smote['spam_rec']:.4f}  SpamF1={bert_smote['spam_f1']:.4f}  TN={bert_smote['TN']}  FP={bert_smote['FP']}  FN={bert_smote['FN']}  TP={bert_smote['TP']}  Errors={bert_smote['total_errors']}

McNemar BERT Baseline vs GAN:   chi2={mn_gan['stat']:.4f}  p={mn_gan['pval']:.4f}  BothOK={mn_gan['both_ok']}  BaseOnly={mn_gan['a_only']}  AugOnly={mn_gan['b_only']}  BothBad={mn_gan['both_bad']}
McNemar BERT Baseline vs SMOTE: chi2={mn_smote['stat']:.4f}  p={mn_smote['pval']:.4f}  BothOK={mn_smote['both_ok']}  BaseOnly={mn_smote['a_only']}  AugOnly={mn_smote['b_only']}  BothBad={mn_smote['both_bad']}
"""

print(summary)
save_result(summary)
print(f"\nAll results saved to: {RESULTS_FILE}")
print("DONE. Copy the summary above and send to Claude.")
