"""
SESSION 1: REPEATED EXPERIMENTS + CONFIDENCE INTERVALS + SMS SPAM (DS3)
=========================================================================
Run on Kaggle T4 GPU. Expected runtime: ~12-14 hours.

Covers:
  - DS1 (Ling-Spam):  5 seeds LSTM, 3 seeds BERT  → ~3.5 hours
  - DS2 (Enron):      5 seeds LSTM, 3 seeds BERT  → ~7.5 hours
  - DS3 (SMS Spam):   5 seeds LSTM, 3 seeds BERT  → ~2.5 hours

Results saved after EVERY individual run to /kaggle/working/
so disconnection loses at most one run.

Produces:
  session1_lstm_results.csv   — all LSTM runs (seed × dataset × condition)
  session1_bert_results.csv   — all BERT runs
  session1_summary.csv        — mean ± CI per condition

HOW TO RUN ON KAGGLE:
  1. Runtime → Accelerator → GPU T4 x2
  2. Upload: enron_spam_data.csv
  3. Cell 1: !pip install transformers imbalanced-learn nlpaug -q
  4. Cell 2: paste this entire script
"""

# ── CELL 1: Install ──────────────────────────────────────────────────────────
# !pip install transformers imbalanced-learn nlpaug scipy -q

# ── CELL 2: Script ───────────────────────────────────────────────────────────
import re, warnings, numpy as np, pandas as pd, random, torch
import io, zipfile, urllib.request, os, glob, json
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
SEEDS = [42, 0, 1, 2, 3]           # 5 seeds for LSTM
BERT_SEEDS = [42, 0, 1]            # 3 seeds for BERT (slower)
MAX_VOCAB, MAX_LEN = 10000, 50
BERT_MAX_LEN, BERT_BATCH, BERT_EPOCHS, BERT_LR = 128, 16, 3, 5e-5

# ── Helpers ──────────────────────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def tokenize(text): return re.findall(r'\b[a-zA-Z0-9]+\b', str(text).lower())

def build_vocab(texts):
    tokens = [t for text in texts for t in tokenize(text)]
    vocab  = Counter(tokens).most_common(MAX_VOCAB - 2)
    w2i = {w: i+2 for i,(w,_) in enumerate(vocab)}
    w2i['<PAD>'] = 0; w2i['<UNK>'] = 1
    return w2i

def encode_pad(text, w2i):
    seq = [w2i.get(t,1) for t in tokenize(text)]
    return seq[:MAX_LEN] + [0]*(MAX_LEN-len(seq))

def compute_metrics(y_true, y_pred):
    tn,fp,fn,tp = confusion_matrix(y_true, y_pred).ravel()
    return dict(
        accuracy  = round(accuracy_score(y_true, y_pred), 6),
        ham_prec  = round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 6),
        ham_rec   = round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 6),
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

# ── Augmentation ─────────────────────────────────────────────────────────────
def generate_gan_spam(train_df, n=1000, seed=42):
    set_seed(seed)
    spam_texts = train_df[train_df['target']==1]['text'].tolist()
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
    vec = TfidfVectorizer(max_features=1000)
    X = vec.fit_transform(train_df['text']).toarray()
    y = train_df['target'].values
    n_target = int((y==1).sum()) + n
    sm = SMOTE(sampling_strategy={1:n_target}, random_state=seed, k_neighbors=min(5,int((y==1).sum())-1))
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

# ── Back-translation augmentation ─────────────────────────────────────────────
def generate_backtranslation_spam(train_df, n=1000, seed=42, lang='fr'):
    """Uses MarianMT for en→lang→en back-translation."""
    try:
        from transformers import MarianMTModel, MarianTokenizer
        spam_texts = train_df[train_df['target']==1]['text'].tolist()
        random.seed(seed)
        # Sample spam texts to back-translate
        sample_texts = random.choices(spam_texts, k=n)
        # Truncate to 128 tokens for translation
        sample_texts = [' '.join(t.split()[:64]) for t in sample_texts]

        print(f"    Loading translation model (en→{lang})...")
        tok_fwd = MarianTokenizer.from_pretrained(f'Helsinki-NLP/opus-mt-en-{lang}')
        mdl_fwd = MarianMTModel.from_pretrained(f'Helsinki-NLP/opus-mt-en-{lang}').to(device)
        print(f"    Loading back-translation model ({lang}→en)...")
        tok_bwd = MarianTokenizer.from_pretrained(f'Helsinki-NLP/opus-mt-{lang}-en')
        mdl_bwd = MarianMTModel.from_pretrained(f'Helsinki-NLP/opus-mt-{lang}-en').to(device)

        def translate_batch(texts, tokenizer, model, batch_size=32):
            out = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                enc = tokenizer(batch, return_tensors='pt', padding=True,
                                truncation=True, max_length=128).to(device)
                with torch.no_grad():
                    translated = model.generate(**enc, max_length=128)
                out.extend(tokenizer.batch_decode(translated, skip_special_tokens=True))
            return out

        print(f"    Translating en→{lang}...")
        intermediate = translate_batch(sample_texts, tok_fwd, mdl_fwd)
        print(f"    Back-translating {lang}→en...")
        back_translated = translate_batch(intermediate, tok_bwd, mdl_bwd)

        del mdl_fwd, mdl_bwd; torch.cuda.empty_cache()
        return pd.DataFrame({'text': back_translated, 'target': 1})
    except Exception as e:
        print(f"    Back-translation failed ({e}) — skipping")
        return None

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
    for epoch in range(epochs):
        for xb,yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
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

def train_eval_bert(train_df, test_df, seed):
    set_seed(seed)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=2).to(device)
    tr_ds = EmailDataset(train_df['text'].values, train_df['target'].values, tokenizer)
    te_ds = EmailDataset(test_df['text'].values,  test_df['target'].values,  tokenizer)
    tr_loader = DataLoader(tr_ds, batch_size=BERT_BATCH, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=BERT_BATCH*2)
    opt = optim.AdamW(model.parameters(), lr=BERT_LR, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        opt, 0, len(tr_loader)*BERT_EPOCHS)
    for epoch in range(BERT_EPOCHS):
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
    m = compute_metrics(all_labels, all_preds)
    del model; torch.cuda.empty_cache()
    return m

# ── Dataset loaders ───────────────────────────────────────────────────────────
def load_lingspam():
    url = "https://codeload.github.com/GomathiRagavi/email-spam-detection/zip/refs/heads/main"
    resp = urllib.request.urlopen(url)
    with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
        with z.open('email-spam-detection-main/lingspam.csv/lingspam.csv') as f:
            raw = pd.read_csv(f)
    raw['text'] = (raw['subject'].fillna('')+' '+raw['message'].fillna('')).str.strip()
    df = raw[['text','label']].rename(columns={'label':'target'})
    df = df[df['text'].str.len()>0].reset_index(drop=True)
    print(f"Ling-Spam: {len(df)} | Spam={(df['target']==1).sum()} | Ham={(df['target']==0).sum()}")
    return df

def load_enron():
    csv_paths = glob.glob('/kaggle/input/**/*.csv', recursive=True)
    enron_path = next((p for p in csv_paths if 'enron' in p.lower()), None)
    if enron_path is None:
        raise FileNotFoundError("Upload enron_spam_data.csv as Kaggle input dataset")
    raw = pd.read_csv(enron_path)
    raw['text'] = (raw['Subject'].fillna('')+' '+raw['Message'].fillna('')).str.strip()
    raw['target'] = raw['Spam/Ham'].map({'spam':1,'ham':0})
    df = raw[['text','target']].dropna()
    df = df[df['text'].str.len()>0].reset_index(drop=True)
    print(f"Enron: {len(df)} | Spam={(df['target']==1).sum()} | Ham={(df['target']==0).sum()}")
    return df

def load_sms_spam():
    url = "https://codeload.github.com/justmarkham/pycon-2016-tutorial/zip/refs/heads/master"
    resp = urllib.request.urlopen(url)
    with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
        files = z.namelist()
        tsv_file = next((f for f in files if f.endswith('sms.tsv')), None)
        if tsv_file:
            with z.open(tsv_file) as f:
                df = pd.read_csv(f, sep='\t', header=None, names=['label','text'])
        else:
            raise FileNotFoundError("SMS TSV not found")
    df['target'] = df['label'].map({'spam':1,'ham':0})
    df = df[['text','target']].dropna()
    df = df[df['text'].str.len()>0].reset_index(drop=True)
    print(f"SMS Spam: {len(df)} | Spam={(df['target']==1).sum()} | Ham={(df['target']==0).sum()}")
    return df

# ── Confidence interval helper ────────────────────────────────────────────────
def compute_ci(values, confidence=0.95):
    n = len(values)
    if n < 2: return np.mean(values), np.nan
    mean = np.mean(values)
    se   = stats.sem(values)
    margin = se * stats.t.ppf((1+confidence)/2., n-1)
    return round(mean,6), round(margin,6)

# ── Wilcoxon signed-rank test across seeds ────────────────────────────────────
def wilcoxon_test(vals_base, vals_aug):
    if len(vals_base) < 3:
        return np.nan, np.nan
    try:
        stat, p = stats.wilcoxon(vals_base, vals_aug, correction=True, zero_method='zsplit')
        return round(float(stat),4), round(float(p),4)
    except:
        return np.nan, np.nan

# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN EXPERIMENT LOOP ──────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
LSTM_CSV = f'{OUT}/session1_lstm_results.csv'
BERT_CSV = f'{OUT}/session1_bert_results.csv'

print("\n" + "="*70)
print("LOADING DATASETS")
print("="*70)
datasets = {}
try:
    datasets['LingSPAM'] = load_lingspam()
except Exception as e:
    print(f"Ling-Spam load error: {e}")
try:
    datasets['Enron'] = load_enron()
except Exception as e:
    print(f"Enron load error: {e}")
try:
    datasets['SMS_Spam'] = load_sms_spam()
except Exception as e:
    print(f"SMS Spam load error: {e}")

print(f"\nLoaded {len(datasets)} datasets: {list(datasets.keys())}")

# ── Run all LSTM experiments ──────────────────────────────────────────────────
print("\n" + "="*70)
print("LSTM EXPERIMENTS (5 seeds × 3 conditions × 3 datasets)")
print("="*70)

for ds_name, df in datasets.items():
    print(f"\n--- {ds_name} ---")
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df['target'], random_state=42)
    w2i = build_vocab(train_df['text'].tolist())

    for seed in SEEDS:
        print(f"\n  Seed {seed}:")
        set_seed(seed)

        # Augmented sets (seed-specific)
        gan_syn   = generate_gan_spam(train_df, n=1000, seed=seed)
        smote_syn = generate_smote_spam(train_df, n=1000, seed=seed)
        gan_train   = pd.concat([train_df, gan_syn],   ignore_index=True)
        smote_train = pd.concat([train_df, smote_syn], ignore_index=True)

        for cond, tr_data in [('Baseline',train_df),('GAN-Aug',gan_train),('SMOTE-Aug',smote_train)]:
            m = train_eval_lstm(tr_data, test_df, w2i, seed)
            row = {'dataset':ds_name,'model':'LSTM','condition':cond,'seed':seed,
                   **m, 'train_size':len(tr_data),
                   'test_spam':(test_df['target']==1).sum(),
                   'test_ham':(test_df['target']==0).sum()}
            save_row(LSTM_CSV, row)
            print(f"    {cond:<12}: Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f} FN={m['FN']} FP={m['FP']}")

# ── Run all BERT experiments ──────────────────────────────────────────────────
print("\n" + "="*70)
print("BERT EXPERIMENTS (3 seeds × 3 conditions × 3 datasets)")
print("="*70)

for ds_name, df in datasets.items():
    print(f"\n--- {ds_name} ---")
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df['target'], random_state=42)

    for seed in BERT_SEEDS:
        print(f"\n  Seed {seed}:")
        set_seed(seed)
        gan_syn   = generate_gan_spam(train_df, n=1000, seed=seed)
        smote_syn = generate_smote_spam(train_df, n=1000, seed=seed)
        gan_train   = pd.concat([train_df, gan_syn],   ignore_index=True)
        smote_train = pd.concat([train_df, smote_syn], ignore_index=True)

        for cond, tr_data in [('Baseline',train_df),('GAN-Aug',gan_train),('SMOTE-Aug',smote_train)]:
            print(f"    Training BERT {cond}...")
            m = train_eval_bert(tr_data, test_df, seed)
            row = {'dataset':ds_name,'model':'BERT','condition':cond,'seed':seed,
                   **m, 'train_size':len(tr_data),
                   'test_spam':(test_df['target']==1).sum(),
                   'test_ham':(test_df['target']==0).sum()}
            save_row(BERT_CSV, row)
            print(f"    → Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f} FN={m['FN']} FP={m['FP']}")

# ── Also try back-translation on DS1 (optional) ───────────────────────────────
print("\n" + "="*70)
print("BACK-TRANSLATION AUGMENTATION (DS1 Ling-Spam, seed=42)")
print("="*70)
BT_CSV = f'{OUT}/session1_backtranslation_results.csv'
if 'LingSPAM' in datasets:
    df = datasets['LingSPAM']
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['target'], random_state=42)
    w2i = build_vocab(train_df['text'].tolist())

    bt_syn = generate_backtranslation_spam(train_df, n=1000, seed=42, lang='fr')
    if bt_syn is not None:
        bt_train = pd.concat([train_df, bt_syn], ignore_index=True)
        print("  Training LSTM with back-translation...")
        for seed in SEEDS:
            m = train_eval_lstm(bt_train, test_df, w2i, seed)
            row = {'dataset':'LingSPAM','model':'LSTM','condition':'BackTrans','seed':seed,**m}
            save_row(BT_CSV, row)
            print(f"    Seed {seed}: Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f}")
        print("  Training BERT with back-translation...")
        for seed in BERT_SEEDS:
            m = train_eval_bert(bt_train, test_df, seed)
            row = {'dataset':'LingSPAM','model':'BERT','condition':'BackTrans','seed':seed,**m}
            save_row(BT_CSV, row)
            print(f"    Seed {seed}: Acc={m['accuracy']:.4f} SpamF1={m['spam_f1']:.4f}")

# ── Compute summary statistics ────────────────────────────────────────────────
print("\n" + "="*70)
print("COMPUTING CONFIDENCE INTERVALS AND WILCOXON TESTS")
print("="*70)
SUMMARY_CSV = f'{OUT}/session1_summary.csv'
summary_rows = []

for model_type, csv_path in [('LSTM', LSTM_CSV), ('BERT', BERT_CSV)]:
    if not os.path.exists(csv_path):
        continue
    results = pd.read_csv(csv_path)

    for ds_name in results['dataset'].unique():
        ds_results = results[results['dataset']==ds_name]
        conditions = ds_results['condition'].unique()

        base_accs = ds_results[ds_results['condition']=='Baseline']['accuracy'].values
        base_f1s  = ds_results[ds_results['condition']=='Baseline']['spam_f1'].values

        for cond in conditions:
            cond_data = ds_results[ds_results['condition']==cond]
            accs  = cond_data['accuracy'].values
            f1s   = cond_data['spam_f1'].values
            fns   = cond_data['FN'].values
            fps   = cond_data['FP'].values

            mean_acc,  ci_acc  = compute_ci(accs)
            mean_f1,   ci_f1   = compute_ci(f1s)
            mean_fn,   ci_fn   = compute_ci(fns)
            mean_fp,   ci_fp   = compute_ci(fps)

            wilcox_stat, wilcox_p = (np.nan, np.nan)
            if cond != 'Baseline' and len(base_accs) >= 3 and len(accs) >= 3:
                wilcox_stat, wilcox_p = wilcoxon_test(base_accs[:len(accs)], accs)

            row = {
                'dataset': ds_name, 'model': model_type, 'condition': cond,
                'n_seeds': len(accs),
                'mean_accuracy': mean_acc, 'ci_accuracy': ci_acc,
                'mean_spam_f1':  mean_f1,  'ci_spam_f1':  ci_f1,
                'mean_FN': mean_fn, 'ci_FN': ci_fn,
                'mean_FP': mean_fp, 'ci_FP': ci_fp,
                'delta_accuracy': round(mean_acc - np.mean(base_accs), 6) if cond != 'Baseline' else 0.0,
                'delta_spam_f1':  round(mean_f1  - np.mean(base_f1s),  6) if cond != 'Baseline' else 0.0,
                'wilcoxon_stat': wilcox_stat, 'wilcoxon_p': wilcox_p,
                'significant': (wilcox_p < 0.05) if not np.isnan(wilcox_p) else False
            }
            summary_rows.append(row)
            print(f"  {ds_name} | {model_type} | {cond}: "
                  f"Acc={mean_acc:.4f}±{ci_acc:.4f} F1={mean_f1:.4f}±{ci_f1:.4f} "
                  f"Wilcoxon_p={wilcox_p}")

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(SUMMARY_CSV, index=False)

# ── Print master summary ──────────────────────────────────────────────────────
print("\n\n" + "="*70)
print("MASTER SUMMARY — SESSION 1")
print("Copy this entire block and send to Claude")
print("="*70)
print(summary_df.to_string(index=False))
print(f"\n\nAll raw results saved to:")
print(f"  {LSTM_CSV}")
print(f"  {BERT_CSV}")
print(f"  {SUMMARY_CSV}")
print(f"\nSESSION 1 COMPLETE.")
