"""
SPAM DETECTION EXPERIMENT — COLAB NOTEBOOK
=========================================================
Run this on Google Colab (GPU runtime recommended).
Runtime → Change runtime type → T4 GPU

This notebook runs:
  DS1 = Ling-Spam (Androutsopoulos et al., 2000) — 2,893 emails, 5.01x imbalance
        BERT Baseline | BERT + GAN | BERT + SMOTE
  DS2 = Enron spam dataset (Wiechmann, 2023) — 33,665 emails, 0.97x near-balanced
        LSTM + SMOTE | BERT + SMOTE
        (LSTM Baseline, LSTM+GAN, BERT Baseline, BERT+GAN already computed)

Expected runtime: ~60-90 minutes on T4 GPU
"""

# ── CELL 1: Install dependencies ──────────────────────────────────────────────
# !pip install transformers imbalanced-learn scikit-learn torch -q

# ── CELL 2: Imports ───────────────────────────────────────────────────────────
import re, warnings, numpy as np, pandas as pd, random, torch, os, io
import urllib.request, zipfile
from collections import Counter
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE
from scipy import stats
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import get_linear_schedule_with_warmup
warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── CELL 3: Helper functions ──────────────────────────────────────────────────
def tokenize_simple(text):
    return re.findall(r'\b[a-zA-Z0-9]+\b', str(text).lower())

def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return dict(
        accuracy   = round(accuracy_score(y_true, y_pred), 4),
        ham_prec   = round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        ham_rec    = round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        spam_prec  = round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        spam_rec   = round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        spam_f1    = round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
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
    if (a_only + b_only) == 0:
        stat, pval = 0.0, 1.0
    else:
        stat = (abs(a_only - b_only) - 1)**2 / (a_only + b_only)
        pval = 1 - stats.chi2.cdf(stat, 1)
    return dict(both_ok=both_ok, a_only=a_only, b_only=b_only,
                both_bad=both_bad, stat=round(float(stat),4),
                pval=round(float(pval),4))

def print_results_table(m_base, m_gan, m_smote, dataset_name, model_name):
    print(f"\n{'='*70}")
    print(f"RESULTS — {dataset_name} | {model_name}")
    print(f"{'='*70}")
    print(f"{'Metric':<18} {'Baseline':>10} {'GAN-Aug':>10} {'SMOTE-Aug':>10}  Δ GAN   Δ SMOTE")
    print("-"*70)
    for key, label in [('accuracy','Accuracy'),('ham_prec','Ham Precision'),
                        ('ham_rec','Ham Recall'),('spam_prec','Spam Precision'),
                        ('spam_rec','Spam Recall'),('spam_f1','Spam F1')]:
        b=m_base[key]; g=m_gan[key]; s=m_smote[key]
        print(f"  {label:<16} {b:>10.4f} {g:>10.4f} {s:>10.4f}"
              f"  {g-b:+.4f}  {s-b:+.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {'':16} TN    FP    FN    TP    Errors")
    for lab, m in [('Baseline',m_base),('GAN-Aug',m_gan),('SMOTE-Aug',m_smote)]:
        print(f"  {lab:<16} {m['TN']:5} {m['FP']:5} {m['FN']:5} "
              f"{m['TP']:5} {m['total_errors']:6}")

# ── CELL 4: Augmentation generators ──────────────────────────────────────────
def generate_gan_spam(train_df, n_samples=1000):
    """TF-IDF argmax GAN-style generation — matches partner's original code."""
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
    """SMOTE on TF-IDF features, decoded back to text tokens."""
    vec = TfidfVectorizer(max_features=1000)
    X = vec.fit_transform(train_df['text']).toarray()
    y = train_df['target'].values
    n_spam_target = int((y==1).sum()) + n_samples
    sm = SMOTE(sampling_strategy={1: n_spam_target}, random_state=SEED, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X, y)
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

# ── CELL 5: LSTM model and training ──────────────────────────────────────────
MAX_VOCAB, MAX_LEN = 10000, 50

def build_vocab_and_encode(train_texts):
    tokens = [t for text in train_texts for t in tokenize_simple(text)]
    vocab  = Counter(tokens).most_common(MAX_VOCAB - 2)
    w2i = {w: i+2 for i,(w,_) in enumerate(vocab)}
    w2i['<PAD>'] = 0; w2i['<UNK>'] = 1
    return w2i

def encode_pad(text, w2i):
    seq = [w2i.get(t, 1) for t in tokenize_simple(text)]
    return seq[:MAX_LEN] + [0]*(MAX_LEN - len(seq))

class SpamLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=64):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.fc   = nn.Linear(hidden*2, 1)
    def forward(self, x):
        x = self.emb(x)
        _, (h, _) = self.lstm(x)
        h = torch.cat((h[-2], h[-1]), dim=1)
        return self.fc(h).squeeze()

def train_eval_lstm(train_df, test_df, w2i, label, epochs=5):
    print(f"\n  [{label}] n_train={len(train_df)}")
    X_tr = torch.tensor([encode_pad(t, w2i) for t in train_df['text']], dtype=torch.long)
    y_tr = torch.tensor(train_df['target'].values, dtype=torch.float32)
    X_te = torch.tensor([encode_pad(t, w2i) for t in test_df['text']], dtype=torch.long)
    y_te = test_df['target'].values

    n_neg = int((y_tr==0).sum()); n_pos = int((y_tr==1).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = SpamLSTM(len(w2i)).to(device)
    opt   = optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(X_tr.to(device), y_tr.to(device)),
                        batch_size=64, shuffle=True)
    model.train()
    for epoch in range(epochs):
        total = 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        print(f"    Epoch {epoch+1}/{epochs} avg loss: {total/len(loader):.4f}")
    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(X_te.to(device))) > 0.5).cpu().numpy().astype(int)
    m = compute_metrics(y_te, preds)
    m['preds'] = preds; m['true'] = y_te
    print(f"  → Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f} "
          f"FN={m['FN']} FP={m['FP']} Errors={m['total_errors']}")
    return m

# ── CELL 6: BERT model and training ──────────────────────────────────────────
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
    print(f"\n  [BERT {label}] n_train={len(train_df)}")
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
        model.train(); total = 0
        for batch, labels in tr_loader:
            batch = {k: v.to(device) for k,v in batch.items()}
            labels = labels.to(device)
            out = model(**batch, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); scheduler.step(); opt.zero_grad()
            total += out.loss.item()
        print(f"    Epoch {epoch+1}/{BERT_EPOCHS} avg loss: {total/len(tr_loader):.4f}")

    model.eval(); all_preds = []; all_labels = []
    with torch.no_grad():
        for batch, labels in te_loader:
            batch = {k: v.to(device) for k,v in batch.items()}
            logits = model(**batch).logits
            preds  = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds); all_labels.extend(labels.numpy())

    m = compute_metrics(all_labels, all_preds)
    m['preds'] = all_preds; m['true'] = all_labels
    print(f"  → Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f} "
          f"FN={m['FN']} FP={m['FP']} Errors={m['total_errors']}")
    del model; torch.cuda.empty_cache()
    return m

# ══════════════════════════════════════════════════════════════════════════════
# ── CELL 7: DATASET 1 — LING-SPAM ────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("DATASET 1: LING-SPAM (Androutsopoulos et al., 2000)")
print("Source: email-spam-detection-main/lingspam.csv (GomathiRagavi GitHub)")
print("="*70)

# Download Ling-Spam
url = "https://codeload.github.com/GomathiRagavi/email-spam-detection/zip/refs/heads/main"
resp = urllib.request.urlopen(url)
data = resp.read()
with zipfile.ZipFile(io.BytesIO(data)) as z:
    with z.open('email-spam-detection-main/lingspam.csv/lingspam.csv') as f:
        ls_raw = pd.read_csv(f)

ls_raw['text'] = (ls_raw['subject'].fillna('') + ' ' +
                   ls_raw['message'].fillna('')).str.strip()
ls = ls_raw[['text','label']].rename(columns={'label':'target'})
ls = ls[ls['text'].str.len() > 0].reset_index(drop=True)
print(f"Ling-Spam: {len(ls)} | Spam={(ls['target']==1).sum()} | "
      f"Ham={(ls['target']==0).sum()} | Ratio={(ls['target']==0).sum()/(ls['target']==1).sum():.2f}x")

ls_train, ls_test = train_test_split(ls, test_size=0.2,
                                      stratify=ls['target'], random_state=SEED)
print(f"Train: {len(ls_train)} | Test: {len(ls_test)}")

# Vocabulary for LSTM
ls_w2i = build_vocab_and_encode(ls_train['text'].tolist())

# Augmented sets
ls_gan_syn   = generate_gan_spam(ls_train, n_samples=1000)
ls_smote_syn = generate_smote_spam(ls_train, n_samples=1000)
ls_gan_train   = pd.concat([ls_train, ls_gan_syn],   ignore_index=True)
ls_smote_train = pd.concat([ls_train, ls_smote_syn], ignore_index=True)
print(f"GAN train: {len(ls_gan_train)} | SMOTE train: {len(ls_smote_train)}")

# ── DS1 LSTM ──────────────────────────────────────────────────────────────────
print("\n--- DS1 LSTM ---")
ls_lstm_base  = train_eval_lstm(ls_train,       ls_test, ls_w2i, "Baseline")
ls_lstm_gan   = train_eval_lstm(ls_gan_train,   ls_test, ls_w2i, "GAN-Aug")
ls_lstm_smote = train_eval_lstm(ls_smote_train, ls_test, ls_w2i, "SMOTE-Aug")

ls_mn_lstm_gan   = mcnemar_test(ls_lstm_base['preds'], ls_lstm_gan['preds'],   ls_lstm_base['true'])
ls_mn_lstm_smote = mcnemar_test(ls_lstm_base['preds'], ls_lstm_smote['preds'], ls_lstm_base['true'])

print_results_table(ls_lstm_base, ls_lstm_gan, ls_lstm_smote, "LING-SPAM", "LSTM")
print(f"\n  McNemar Baseline vs GAN:   χ²={ls_mn_lstm_gan['stat']:.4f}  "
      f"p={ls_mn_lstm_gan['pval']:.4f}  "
      f"{'SIGNIFICANT' if ls_mn_lstm_gan['pval']<0.05 else 'Not significant'}")
print(f"  McNemar Baseline vs SMOTE: χ²={ls_mn_lstm_smote['stat']:.4f}  "
      f"p={ls_mn_lstm_smote['pval']:.4f}  "
      f"{'SIGNIFICANT' if ls_mn_lstm_smote['pval']<0.05 else 'Not significant'}")

# ── DS1 BERT ──────────────────────────────────────────────────────────────────
print("\n--- DS1 BERT ---")
ls_bert_base  = train_eval_bert(ls_train,       ls_test, "Baseline")
ls_bert_gan   = train_eval_bert(ls_gan_train,   ls_test, "GAN-Aug")
ls_bert_smote = train_eval_bert(ls_smote_train, ls_test, "SMOTE-Aug")

ls_mn_bert_gan   = mcnemar_test(ls_bert_base['preds'], ls_bert_gan['preds'],   ls_bert_base['true'])
ls_mn_bert_smote = mcnemar_test(ls_bert_base['preds'], ls_bert_smote['preds'], ls_bert_base['true'])

print_results_table(ls_bert_base, ls_bert_gan, ls_bert_smote, "LING-SPAM", "BERT")
print(f"\n  McNemar Baseline vs GAN:   χ²={ls_mn_bert_gan['stat']:.4f}  "
      f"p={ls_mn_bert_gan['pval']:.4f}  "
      f"{'SIGNIFICANT' if ls_mn_bert_gan['pval']<0.05 else 'Not significant'}")
print(f"  McNemar Baseline vs SMOTE: χ²={ls_mn_bert_smote['stat']:.4f}  "
      f"p={ls_mn_bert_smote['pval']:.4f}  "
      f"{'SIGNIFICANT' if ls_mn_bert_smote['pval']<0.05 else 'Not significant'}")

# ══════════════════════════════════════════════════════════════════════════════
# ── CELL 8: DATASET 2 — ENRON ────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "="*70)
print("DATASET 2: ENRON SPAM (Wiechmann, 2023)")
print("Source: https://github.com/MWiechmann/enron_spam_data")
print("="*70)

# Download Enron dataset
# If this fails, upload enron_spam_data.csv manually to Colab and comment the download
print("Downloading Enron dataset (this may take a moment)...")
try:
    url_en = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/main/enron_spam_data.csv"
    enron_raw = pd.read_csv(url_en)
    print(f"Downloaded: {enron_raw.shape}")
except Exception as e:
    print(f"Auto-download failed ({e}). ")
    print("Please upload enron_spam_data.csv to Colab and run:")
    print("  enron_raw = pd.read_csv('enron_spam_data.csv')")
    raise

# Preprocess
enron_raw['Subject'] = enron_raw['Subject'].fillna('')
enron_raw['Message'] = enron_raw['Message'].fillna('')
enron_raw['text']    = (enron_raw['Subject'] + ' ' + enron_raw['Message']).str.strip()
enron_raw['target']  = enron_raw['Spam/Ham'].map({'spam':1,'ham':0})
en = enron_raw[['text','target']].dropna()
en = en[en['text'].str.len() > 0].reset_index(drop=True)
print(f"Enron: {len(en)} | Spam={(en['target']==1).sum()} | "
      f"Ham={(en['target']==0).sum()} | Ratio={(en['target']==0).sum()/(en['target']==1).sum():.2f}x")

en_train, en_test = train_test_split(en, test_size=0.2,
                                      stratify=en['target'], random_state=SEED)
print(f"Train: {len(en_train)} | Test: {len(en_test)}")

# Vocabulary for LSTM
en_w2i = build_vocab_and_encode(en_train['text'].tolist())

# Augmented sets — SMOTE only (GAN and Baseline already computed in result.txt)
en_smote_syn   = generate_smote_spam(en_train, n_samples=1000)
en_smote_train = pd.concat([en_train, en_smote_syn], ignore_index=True)
# Also build GAN for completeness
en_gan_syn   = generate_gan_spam(en_train, n_samples=1000)
en_gan_train = pd.concat([en_train, en_gan_syn], ignore_index=True)
print(f"SMOTE train: {len(en_smote_train)} | GAN train: {len(en_gan_train)}")

# ── DS2 LSTM (all 3 conditions for completeness) ─────────────────────────────
print("\n--- DS2 LSTM ---")
en_lstm_base  = train_eval_lstm(en_train,       en_test, en_w2i, "Baseline")
en_lstm_gan   = train_eval_lstm(en_gan_train,   en_test, en_w2i, "GAN-Aug")
en_lstm_smote = train_eval_lstm(en_smote_train, en_test, en_w2i, "SMOTE-Aug")

en_mn_lstm_gan   = mcnemar_test(en_lstm_base['preds'], en_lstm_gan['preds'],   en_lstm_base['true'])
en_mn_lstm_smote = mcnemar_test(en_lstm_base['preds'], en_lstm_smote['preds'], en_lstm_base['true'])

print_results_table(en_lstm_base, en_lstm_gan, en_lstm_smote, "ENRON DS2", "LSTM")
print(f"\n  McNemar Baseline vs GAN:   χ²={en_mn_lstm_gan['stat']:.4f}  "
      f"p={en_mn_lstm_gan['pval']:.4f}  "
      f"{'SIGNIFICANT' if en_mn_lstm_gan['pval']<0.05 else 'Not significant'}")
print(f"  McNemar Baseline vs SMOTE: χ²={en_mn_lstm_smote['stat']:.4f}  "
      f"p={en_mn_lstm_smote['pval']:.4f}  "
      f"{'SIGNIFICANT' if en_mn_lstm_smote['pval']<0.05 else 'Not significant'}")

# ── DS2 BERT ──────────────────────────────────────────────────────────────────
print("\n--- DS2 BERT ---")
en_bert_base  = train_eval_bert(en_train,       en_test, "Baseline")
en_bert_gan   = train_eval_bert(en_gan_train,   en_test, "GAN-Aug")
en_bert_smote = train_eval_bert(en_smote_train, en_test, "SMOTE-Aug")

en_mn_bert_gan   = mcnemar_test(en_bert_base['preds'], en_bert_gan['preds'],   en_bert_base['true'])
en_mn_bert_smote = mcnemar_test(en_bert_base['preds'], en_bert_smote['preds'], en_bert_base['true'])

print_results_table(en_bert_base, en_bert_gan, en_bert_smote, "ENRON DS2", "BERT")
print(f"\n  McNemar Baseline vs GAN:   χ²={en_mn_bert_gan['stat']:.4f}  "
      f"p={en_mn_bert_gan['pval']:.4f}  "
      f"{'SIGNIFICANT' if en_mn_bert_gan['pval']<0.05 else 'Not significant'}")
print(f"  McNemar Baseline vs SMOTE: χ²={en_mn_bert_smote['stat']:.4f}  "
      f"p={en_mn_bert_smote['pval']:.4f}  "
      f"{'SIGNIFICANT' if en_mn_bert_smote['pval']<0.05 else 'Not significant'}")

# ══════════════════════════════════════════════════════════════════════════════
# ── CELL 9: MASTER SUMMARY ────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "="*70)
print("MASTER SUMMARY — ALL RESULTS")
print("Copy everything below this line and send to Claude")
print("="*70)

print("\n--- DS1: LING-SPAM (5.01x imbalance, 2,893 emails) ---")
print(f"LSTM Baseline:   Acc={ls_lstm_base['accuracy']:.4f} HamP={ls_lstm_base['ham_prec']:.4f} "
      f"HamR={ls_lstm_base['ham_rec']:.4f} SpamP={ls_lstm_base['spam_prec']:.4f} "
      f"SpamR={ls_lstm_base['spam_rec']:.4f} SpamF1={ls_lstm_base['spam_f1']:.4f} "
      f"TN={ls_lstm_base['TN']} FP={ls_lstm_base['FP']} FN={ls_lstm_base['FN']} TP={ls_lstm_base['TP']}")
print(f"LSTM GAN-Aug:    Acc={ls_lstm_gan['accuracy']:.4f} HamP={ls_lstm_gan['ham_prec']:.4f} "
      f"HamR={ls_lstm_gan['ham_rec']:.4f} SpamP={ls_lstm_gan['spam_prec']:.4f} "
      f"SpamR={ls_lstm_gan['spam_rec']:.4f} SpamF1={ls_lstm_gan['spam_f1']:.4f} "
      f"TN={ls_lstm_gan['TN']} FP={ls_lstm_gan['FP']} FN={ls_lstm_gan['FN']} TP={ls_lstm_gan['TP']}")
print(f"LSTM SMOTE-Aug:  Acc={ls_lstm_smote['accuracy']:.4f} HamP={ls_lstm_smote['ham_prec']:.4f} "
      f"HamR={ls_lstm_smote['ham_rec']:.4f} SpamP={ls_lstm_smote['spam_prec']:.4f} "
      f"SpamR={ls_lstm_smote['spam_rec']:.4f} SpamF1={ls_lstm_smote['spam_f1']:.4f} "
      f"TN={ls_lstm_smote['TN']} FP={ls_lstm_smote['FP']} FN={ls_lstm_smote['FN']} TP={ls_lstm_smote['TP']}")
print(f"McNemar LSTM Baseline vs GAN:   χ²={ls_mn_lstm_gan['stat']:.4f} p={ls_mn_lstm_gan['pval']:.4f} "
      f"(BothOK={ls_mn_lstm_gan['both_ok']} BaseOnly={ls_mn_lstm_gan['a_only']} "
      f"AugOnly={ls_mn_lstm_gan['b_only']} BothBad={ls_mn_lstm_gan['both_bad']})")
print(f"McNemar LSTM Baseline vs SMOTE: χ²={ls_mn_lstm_smote['stat']:.4f} p={ls_mn_lstm_smote['pval']:.4f} "
      f"(BothOK={ls_mn_lstm_smote['both_ok']} BaseOnly={ls_mn_lstm_smote['a_only']} "
      f"AugOnly={ls_mn_lstm_smote['b_only']} BothBad={ls_mn_lstm_smote['both_bad']})")

print(f"\nBERT Baseline:   Acc={ls_bert_base['accuracy']:.4f} HamP={ls_bert_base['ham_prec']:.4f} "
      f"HamR={ls_bert_base['ham_rec']:.4f} SpamP={ls_bert_base['spam_prec']:.4f} "
      f"SpamR={ls_bert_base['spam_rec']:.4f} SpamF1={ls_bert_base['spam_f1']:.4f} "
      f"TN={ls_bert_base['TN']} FP={ls_bert_base['FP']} FN={ls_bert_base['FN']} TP={ls_bert_base['TP']}")
print(f"BERT GAN-Aug:    Acc={ls_bert_gan['accuracy']:.4f} HamP={ls_bert_gan['ham_prec']:.4f} "
      f"HamR={ls_bert_gan['ham_rec']:.4f} SpamP={ls_bert_gan['spam_prec']:.4f} "
      f"SpamR={ls_bert_gan['spam_rec']:.4f} SpamF1={ls_bert_gan['spam_f1']:.4f} "
      f"TN={ls_bert_gan['TN']} FP={ls_bert_gan['FP']} FN={ls_bert_gan['FN']} TP={ls_bert_gan['TP']}")
print(f"BERT SMOTE-Aug:  Acc={ls_bert_smote['accuracy']:.4f} HamP={ls_bert_smote['ham_prec']:.4f} "
      f"HamR={ls_bert_smote['ham_rec']:.4f} SpamP={ls_bert_smote['spam_prec']:.4f} "
      f"SpamR={ls_bert_smote['spam_rec']:.4f} SpamF1={ls_bert_smote['spam_f1']:.4f} "
      f"TN={ls_bert_smote['TN']} FP={ls_bert_smote['FP']} FN={ls_bert_smote['FN']} TP={ls_bert_smote['TP']}")
print(f"McNemar BERT Baseline vs GAN:   χ²={ls_mn_bert_gan['stat']:.4f} p={ls_mn_bert_gan['pval']:.4f}")
print(f"McNemar BERT Baseline vs SMOTE: χ²={ls_mn_bert_smote['stat']:.4f} p={ls_mn_bert_smote['pval']:.4f}")

print("\n--- DS2: ENRON (0.97x near-balanced, 33,665 emails) ---")
print(f"LSTM Baseline:   Acc={en_lstm_base['accuracy']:.4f} HamP={en_lstm_base['ham_prec']:.4f} "
      f"HamR={en_lstm_base['ham_rec']:.4f} SpamP={en_lstm_base['spam_prec']:.4f} "
      f"SpamR={en_lstm_base['spam_rec']:.4f} SpamF1={en_lstm_base['spam_f1']:.4f} "
      f"TN={en_lstm_base['TN']} FP={en_lstm_base['FP']} FN={en_lstm_base['FN']} TP={en_lstm_base['TP']}")
print(f"LSTM GAN-Aug:    Acc={en_lstm_gan['accuracy']:.4f} HamP={en_lstm_gan['ham_prec']:.4f} "
      f"HamR={en_lstm_gan['ham_rec']:.4f} SpamP={en_lstm_gan['spam_prec']:.4f} "
      f"SpamR={en_lstm_gan['spam_rec']:.4f} SpamF1={en_lstm_gan['spam_f1']:.4f} "
      f"TN={en_lstm_gan['TN']} FP={en_lstm_gan['FP']} FN={en_lstm_gan['FN']} TP={en_lstm_gan['TP']}")
print(f"LSTM SMOTE-Aug:  Acc={en_lstm_smote['accuracy']:.4f} HamP={en_lstm_smote['ham_prec']:.4f} "
      f"HamR={en_lstm_smote['ham_rec']:.4f} SpamP={en_lstm_smote['spam_prec']:.4f} "
      f"SpamR={en_lstm_smote['spam_rec']:.4f} SpamF1={en_lstm_smote['spam_f1']:.4f} "
      f"TN={en_lstm_smote['TN']} FP={en_lstm_smote['FP']} FN={en_lstm_smote['FN']} TP={en_lstm_smote['TP']}")
print(f"McNemar LSTM Baseline vs GAN:   χ²={en_mn_lstm_gan['stat']:.4f} p={en_mn_lstm_gan['pval']:.4f} "
      f"(BothOK={en_mn_lstm_gan['both_ok']} BaseOnly={en_mn_lstm_gan['a_only']} "
      f"AugOnly={en_mn_lstm_gan['b_only']} BothBad={en_mn_lstm_gan['both_bad']})")
print(f"McNemar LSTM Baseline vs SMOTE: χ²={en_mn_lstm_smote['stat']:.4f} p={en_mn_lstm_smote['pval']:.4f} "
      f"(BothOK={en_mn_lstm_smote['both_ok']} BaseOnly={en_mn_lstm_smote['a_only']} "
      f"AugOnly={en_mn_lstm_smote['b_only']} BothBad={en_mn_lstm_smote['both_bad']})")

print(f"\nBERT Baseline:   Acc={en_bert_base['accuracy']:.4f} HamP={en_bert_base['ham_prec']:.4f} "
      f"HamR={en_bert_base['ham_rec']:.4f} SpamP={en_bert_base['spam_prec']:.4f} "
      f"SpamR={en_bert_base['spam_rec']:.4f} SpamF1={en_bert_base['spam_f1']:.4f} "
      f"TN={en_bert_base['TN']} FP={en_bert_base['FP']} FN={en_bert_base['FN']} TP={en_bert_base['TP']}")
print(f"BERT GAN-Aug:    Acc={en_bert_gan['accuracy']:.4f} HamP={en_bert_gan['ham_prec']:.4f} "
      f"HamR={en_bert_gan['ham_rec']:.4f} SpamP={en_bert_gan['spam_prec']:.4f} "
      f"SpamR={en_bert_gan['spam_rec']:.4f} SpamF1={en_bert_gan['spam_f1']:.4f} "
      f"TN={en_bert_gan['TN']} FP={en_bert_gan['FP']} FN={en_bert_gan['FN']} TP={en_bert_gan['TP']}")
print(f"BERT SMOTE-Aug:  Acc={en_bert_smote['accuracy']:.4f} HamP={en_bert_smote['ham_prec']:.4f} "
      f"HamR={en_bert_smote['ham_rec']:.4f} SpamP={en_bert_smote['spam_prec']:.4f} "
      f"SpamR={en_bert_smote['spam_rec']:.4f} SpamF1={en_bert_smote['spam_f1']:.4f} "
      f"TN={en_bert_smote['TN']} FP={en_bert_smote['FP']} FN={en_bert_smote['FN']} TP={en_bert_smote['TP']}")
print(f"McNemar BERT Baseline vs GAN:   χ²={en_mn_bert_gan['stat']:.4f} p={en_mn_bert_gan['pval']:.4f}")
print(f"McNemar BERT Baseline vs SMOTE: χ²={en_mn_bert_smote['stat']:.4f} p={en_mn_bert_smote['pval']:.4f}")

print("\n" + "="*70)
print("EXPERIMENT COMPLETE — Copy all output above and send to Claude")
print("="*70)
