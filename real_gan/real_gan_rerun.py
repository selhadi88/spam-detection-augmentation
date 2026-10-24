# ===== CELL 1: install + mount Drive =====
!pip install -q imbalanced-learn transformers
from google.colab import drive
drive.mount('/content/drive')

# ===== CELL 2: configuration + all functions (run again after every reconnect) =====
import os, re, io, glob, time, random, zipfile, urllib.request, warnings, csv
from collections import Counter
import numpy as np, pandas as pd, torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import stats
warnings.filterwarnings('ignore')

SMOKE_TEST = False                     # internal test switch -- keep False
PROJECT_DIR = '/content/drive/MyDrive/AAU_Feras_Reassessing GAN'
if SMOKE_TEST: PROJECT_DIR = os.environ['SMOKE_DIR']
OUT_DIR   = f'{PROJECT_DIR}/real_gan_results'
SYNTH_DIR = f'{OUT_DIR}/synthetic_samples'
os.makedirs(SYNTH_DIR, exist_ok=True)
RESULTS_CSV = f'{OUT_DIR}/real_gan_runs.csv'        # one row per finished run (checkpoint)
GANLOG_CSV  = f'{OUT_DIR}/gan_training_losses.csv'   # real G/D losses per epoch
SPLIT_CSV   = f'{OUT_DIR}/split_bias_runs.csv'       # Section 5.1 experiment

# ---- same settings as the paper ----
S1_LSTM_SEEDS = [42, 0, 1, 2, 3]
S1_BERT_SEEDS = [42, 0, 1]
S2_RATIOS     = [1, 2, 3, 5, 10, 20]
S2_LSTM_SEEDS = [42, 0, 1, 2, 3]
S2_BERT_SEED  = 42
N_SYNTH = 1000
MAX_VOCAB, MAX_LEN = 10000, 50
BERT_NAME, BERT_MAX_LEN, BERT_BATCH, BERT_EPOCHS, BERT_LR = 'bert-base-uncased', 128, 16, 3, 5e-5

# ---- GAN settings (these are what the paper's Methods text describes) ----
TFIDF_DIM, NOISE_DIM, GAN_EPOCHS, GAN_BATCH, GAN_LR = 1000, 100, 100, 64, 2e-4
TOP_K_WORDS = 15
ADD_TRIGGER_TOKENS = True              # same decoding as the SMOTE results in the paper

# ---- Section 5.1 split-bias experiment (Ling-Spam, LSTM) ----
SPLIT_PAIRS = 10

if SMOKE_TEST:
    S1_LSTM_SEEDS, S1_BERT_SEEDS, S2_RATIOS, S2_LSTM_SEEDS = [42, 0, 1], [42, 0], [1, 20], [42, 0, 1]
    N_SYNTH, GAN_EPOCHS, BERT_EPOCHS, SPLIT_PAIRS = 60, 3, 1, 3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
if not torch.cuda.is_available() and not SMOKE_TEST:
    print('!!! NO GPU. Go to Runtime -> Change runtime type -> T4 GPU, then run Cell 1 again.')

COLS = ['part', 'session', 'dataset', 'ratio', 'model', 'condition', 'seed', 'accuracy', 'spam_prec',
        'spam_rec', 'spam_f1', 'TN', 'FP', 'FN', 'TP', 'n_train', 'n_train_spam', 'n_test',
        'n_test_spam', 'runtime_min', 'gpu', 'finished_at']

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def tokenize(t): return re.findall(r'\b[a-zA-Z0-9]+\b', str(t).lower())
def build_vocab(texts):
    v = Counter(w for t in texts for w in tokenize(t)).most_common(MAX_VOCAB - 2)
    w2i = {w: i + 2 for i, (w, _) in enumerate(v)}; w2i['<PAD>'] = 0; w2i['<UNK>'] = 1
    return w2i
def encode_pad(t, w2i):
    s = [w2i.get(w, 1) for w in tokenize(t)]
    return s[:MAX_LEN] + [0] * (MAX_LEN - len(s))
def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(accuracy=round(accuracy_score(y, p), 6),
                spam_prec=round(precision_score(y, p, pos_label=1, zero_division=0), 6),
                spam_rec=round(recall_score(y, p, pos_label=1, zero_division=0), 6),
                spam_f1=round(f1_score(y, p, pos_label=1, zero_division=0), 6),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))

def done_keys(path):
    if not os.path.exists(path): return set()
    d = pd.read_csv(path, on_bad_lines='skip').dropna(subset=['seed'])
    return set(zip(d.part, d.session, d.dataset, d.ratio.astype(int), d.model, d.condition, d.seed.astype(int)))
def save_row(path, row):
    row = {c: row.get(c, '') for c in COLS}            # fixed column order, always
    line = pd.DataFrame([row]).to_csv(index=False, header=not os.path.exists(path))
    with open(path, 'a') as fh:                    # single write -> no half-written rows
        fh.write(line); fh.flush(); os.fsync(fh.fileno())

# ---------------- REAL GAN ----------------
def decode(vectors, words):
    out = []
    for v in vectors:
        sel = [words[i] for i in np.argsort(v)[-TOP_K_WORDS:]]
        if ADD_TRIGGER_TOKENS:
            if random.random() > 0.5: sel = ['URGENT:'] + sel
            if random.random() > 0.7: sel += ['click', 'here', 'now']
        out.append(' '.join(sel))
    return out

class Generator(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NOISE_DIM, 256), nn.LeakyReLU(0.2),
                                 nn.Linear(256, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
                                 nn.Linear(512, d), nn.ReLU())
    def forward(self, z):
        x = self.net(z)
        return x / (x.norm(dim=1, keepdim=True) + 1e-8)      # TF-IDF rows are L2-normalised

class Discriminator(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
                                 nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Dropout(0.3),
                                 nn.Linear(256, 1), nn.Sigmoid())
    def forward(self, x): return self.net(x)

def real_gan_spam(train_df, context, seed):
    # trained once per (context, seed); cached on Drive and re-used by LSTM and BERT
    cache = f'{SYNTH_DIR}/gan__{context}__seed{seed}.csv'
    if os.path.exists(cache): return pd.read_csv(cache, keep_default_na=False)
    set_seed(seed)
    spam = train_df[train_df.target == 1].text.tolist()
    vec = TfidfVectorizer(max_features=TFIDF_DIM)
    X = torch.tensor(vec.fit_transform(spam).toarray(), dtype=torch.float32)
    words, d = vec.get_feature_names_out(), X.shape[1]
    G, D = Generator(d).to(device), Discriminator(d).to(device)
    oG = optim.Adam(G.parameters(), lr=GAN_LR, betas=(0.5, 0.999))
    oD = optim.Adam(D.parameters(), lr=GAN_LR, betas=(0.5, 0.999))
    bce = nn.BCELoss()
    dl = DataLoader(TensorDataset(X), batch_size=GAN_BATCH, shuffle=True, drop_last=len(X) > GAN_BATCH)
    log, t0 = [], time.time()
    for ep in range(GAN_EPOCHS):
        gs = ds = 0.0; nb = 0
        for (real,) in dl:
            real = real.to(device); b = real.size(0)
            fake = G(torch.randn(b, NOISE_DIM, device=device)).detach()
            lD = bce(D(real), torch.full((b, 1), 0.9, device=device)) + bce(D(fake), torch.zeros(b, 1, device=device))
            oD.zero_grad(); lD.backward(); oD.step()
            lG = bce(D(G(torch.randn(b, NOISE_DIM, device=device))), torch.ones(b, 1, device=device))
            oG.zero_grad(); lG.backward(); oG.step()
            gs += lG.item(); ds += lD.item(); nb += 1
        log.append(dict(context=context, seed=seed, epoch=ep + 1, loss_G=gs / nb, loss_D=ds / nb))
    G.eval()
    with torch.no_grad():
        vecs = G(torch.randn(N_SYNTH, NOISE_DIM, device=device)).cpu().numpy()
    texts = decode(vecs, words)
    out = pd.DataFrame({'text': texts, 'target': 1})
    out.to_csv(cache + '.tmp', index=False); os.replace(cache + '.tmp', cache)   # atomic: never a half file
    pd.DataFrame(log).to_csv(GANLOG_CSV, mode='a', header=not os.path.exists(GANLOG_CSV), index=False)
    print(f'    GAN {context} seed={seed}: {len(X)} spam, {GAN_EPOCHS} epochs, {(time.time()-t0)/60:.1f} min, '
          f'final loss_G={log[-1]["loss_G"]:.3f} loss_D={log[-1]["loss_D"]:.3f}, unique={len(set(texts))/len(texts):.0%}')
    del G, D; torch.cuda.empty_cache()
    return out

# ---------------- classifiers (unchanged from the paper) ----------------
class SpamLSTM(nn.Module):
    def __init__(self, V, e=128, h=64):
        super().__init__()
        self.emb = nn.Embedding(V, e, padding_idx=0)
        self.lstm = nn.LSTM(e, h, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc = nn.Linear(h * 2, 1)
    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return self.fc(torch.cat((h[-2], h[-1]), 1)).squeeze(-1)

def run_lstm(tr, te, w2i, seed, epochs=5):
    set_seed(seed)
    Xtr = torch.tensor([encode_pad(t, w2i) for t in tr.text], dtype=torch.long)
    ytr = torch.tensor(tr.target.values, dtype=torch.float32)
    Xte = torch.tensor([encode_pad(t, w2i) for t in te.text], dtype=torch.long)
    pw = torch.tensor([int((ytr == 0).sum()) / max(int((ytr == 1).sum()), 1)]).to(device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    m = SpamLSTM(len(w2i)).to(device); opt = optim.Adam(m.parameters(), lr=0.001)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)
    m.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); l = lossf(m(xb), yb); l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xte), 1024):
            P.append((torch.sigmoid(m(Xte[i:i + 1024].to(device))) > 0.5).cpu().numpy().astype(int))
    del m; torch.cuda.empty_cache()
    return metrics(te.target.values, np.concatenate(P))

class EmailDS(Dataset):
    def __init__(s, texts, labels, tok):
        s.enc = tok(list(texts), truncation=True, padding=True, max_length=BERT_MAX_LEN, return_tensors='pt')
        s.y = torch.tensor(list(labels), dtype=torch.long)
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return {k: v[i] for k, v in s.enc.items()}, s.y[i]

def get_bert():
    from transformers import BertTokenizer, BertForSequenceClassification, BertConfig
    if SMOKE_TEST:
        vf = f'{OUT_DIR}/tiny_vocab.txt'
        open(vf, 'w').write('\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'] + [chr(97 + i) for i in range(26)]))
        return BertTokenizer(vf), BertForSequenceClassification(BertConfig(vocab_size=31, hidden_size=16,
                 num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, num_labels=2))
    return BertTokenizer.from_pretrained(BERT_NAME), BertForSequenceClassification.from_pretrained(BERT_NAME, num_labels=2)

def run_bert(tr, te, seed):
    from transformers import get_linear_schedule_with_warmup
    set_seed(seed)
    tok, m = get_bert(); m = m.to(device)
    trl = DataLoader(EmailDS(tr.text.values, tr.target.values, tok), batch_size=BERT_BATCH, shuffle=True)
    tel = DataLoader(EmailDS(te.text.values, te.target.values, tok), batch_size=BERT_BATCH * 2)
    opt = optim.AdamW(m.parameters(), lr=BERT_LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, 0, len(trl) * BERT_EPOCHS)
    for _ in range(BERT_EPOCHS):
        m.train()
        for b, y in trl:
            b = {k: v.to(device) for k, v in b.items()}
            m(**b, labels=y.to(device)).loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
    m.eval(); P, L = [], []
    with torch.no_grad():
        for b, y in tel:
            b = {k: v.to(device) for k, v in b.items()}
            P.extend(torch.argmax(m(**b).logits, 1).cpu().numpy()); L.extend(y.numpy())
    del m; torch.cuda.empty_cache()
    return metrics(L, P)

def run(part, session, dataset, ratio, model, condition, seed, tr, te, w2i=None, path=None):
    path = path or RESULTS_CSV
    if (part, session, dataset, int(ratio), model, condition, int(seed)) in done_keys(path):
        print(f'    skip (already saved): {session} {dataset} r={ratio} {model} {condition} seed={seed}'); return
    t0 = time.time()
    r = run_lstm(tr, te, w2i, seed) if model == 'LSTM' else run_bert(tr, te, seed)
    save_row(path, dict(part=part, session=session, dataset=dataset, ratio=ratio, model=model, condition=condition,
                        seed=seed, **r, n_train=len(tr), n_train_spam=int((tr.target == 1).sum()), n_test=len(te),
                        n_test_spam=int((te.target == 1).sum()), runtime_min=round((time.time() - t0) / 60, 2),
                        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                        finished_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    print(f'    SAVED {session} {dataset} r={ratio} {model} {condition} seed={seed}: '
          f'Acc={r["accuracy"]:.4f} F1={r["spam_f1"]:.4f} [{(time.time()-t0)/60:.1f} min]')

# ---------------- data (same sources / preprocessing as the paper) ----------------
def load_lingspam():
    u = "https://codeload.github.com/GomathiRagavi/email-spam-detection/zip/refs/heads/main"
    with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u).read())) as z:
        with z.open('email-spam-detection-main/lingspam.csv/lingspam.csv') as f: raw = pd.read_csv(f)
    raw['text'] = (raw.subject.fillna('') + ' ' + raw.message.fillna('')).str.strip()
    d = raw[['text', 'label']].rename(columns={'label': 'target'})
    return d[d.text.str.len() > 0].reset_index(drop=True)
def load_enron():
    hits = [p for p in glob.glob(f'{PROJECT_DIR}/**/enron_spam_data.csv', recursive=True)]
    raw = pd.read_csv(hits[0])
    raw['text'] = (raw.Subject.fillna('') + ' ' + raw.Message.fillna('')).str.strip()
    raw['target'] = raw['Spam/Ham'].map({'spam': 1, 'ham': 0})
    d = raw[['text', 'target']].dropna()
    return d[d.text.str.len() > 0].reset_index(drop=True)
def load_sms():
    u = "https://codeload.github.com/justmarkham/pycon-2016-tutorial/zip/refs/heads/master"
    with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u).read())) as z:
        n = next(f for f in z.namelist() if f.endswith('sms.tsv'))
        with z.open(n) as f: d = pd.read_csv(f, sep='\t', header=None, names=['label', 'text'])
    d['target'] = d.label.map({'spam': 1, 'ham': 0}); d = d[['text', 'target']].dropna()
    return d[d.text.str.len() > 0].reset_index(drop=True)
def smoke(nh, ns, s):
    r = np.random.RandomState(s); H = ['meeting', 'report', 'project', 'lunch', 'team', 'review']; S = ['free', 'win', 'cash', 'offer', 'prize', 'deal']
    mk = lambda W, k: [' '.join(r.choice(W + H[:2], 12)) for _ in range(k)]
    return pd.DataFrame({'text': mk(H, nh) + mk(S, ns), 'target': [0] * nh + [1] * ns})
def imbalanced_subset(df, ratio, seed=42):
    ham, spam = df[df.target == 0], df[df.target == 1]
    n = min(max(50, len(ham) // ratio), len(spam))
    sub = pd.concat([ham, spam.sample(n=n, random_state=seed)], ignore_index=True)
    return sub.sample(frac=1, random_state=seed).reset_index(drop=True)

print('Loading datasets...')
if SMOKE_TEST:
    DATA = {'LingSPAM': smoke(160, 40, 1), 'Enron': smoke(200, 200, 2), 'SMS_Spam': smoke(170, 30, 3)}
else:
    DATA = {'LingSPAM': load_lingspam(), 'Enron': load_enron(), 'SMS_Spam': load_sms()}
EXPECTED = {'LingSPAM': (2893, 481), 'Enron': (33665, 17120), 'SMS_Spam': (5572, 747)}
for k, d in DATA.items():
    n, s = len(d), int((d.target == 1).sum())
    ok = SMOKE_TEST or (n, s) == EXPECTED[k]
    print(f'  {k}: {n} emails, {s} spam  ->  {"OK, same as paper" if ok else "!!! DIFFERENT FROM PAPER " + str(EXPECTED[k])}')
SPLITS = {k: train_test_split(d, test_size=0.2, stratify=d.target, random_state=42) for k, d in DATA.items()}
print('Cell 2 finished. Saved results so far:', len(pd.read_csv(RESULTS_CSV)) if os.path.exists(RESULTS_CSV) else 0, 'runs')

# ===== CELL 3: Session 1 - LSTM GAN-Aug (3 datasets x 5 seeds)  ~10-15 min =====
for ds, (tr, te) in SPLITS.items():
    print(f'--- {ds} ---')
    w2i = build_vocab(tr.text.tolist())
    for seed in S1_LSTM_SEEDS:
        aug = pd.concat([tr, real_gan_spam(tr, f'S1_{ds}', seed)], ignore_index=True)
        run('S1', 'S1', ds, 0, 'LSTM', 'GAN-Aug', seed, aug, te, w2i)
print('CELL 3 DONE')

# ===== CELL 4: Session 1 - BERT GAN-Aug (3 datasets x 3 seeds)  ~1.5-2 h on T4 =====
for ds, (tr, te) in SPLITS.items():
    print(f'--- {ds} ---')
    for seed in S1_BERT_SEEDS:
        aug = pd.concat([tr, real_gan_spam(tr, f'S1_{ds}', seed)], ignore_index=True)   # same synthetic set as LSTM
        run('S1', 'S1', ds, 0, 'BERT', 'GAN-Aug', seed, aug, te)
print('CELL 4 DONE')

# ===== CELL 5: Session 2 - LSTM GAN-Aug (6 ratios x 5 seeds)  ~20-30 min =====
for ratio in S2_RATIOS:
    sub = imbalanced_subset(DATA['Enron'], ratio)
    tr, te = train_test_split(sub, test_size=0.2, stratify=sub.target, random_state=42)
    print(f'--- ratio {ratio}:1 | train spam={(tr.target==1).sum()} | test={len(te)} ---')
    w2i = build_vocab(tr.text.tolist())
    for seed in S2_LSTM_SEEDS:
        aug = pd.concat([tr, real_gan_spam(tr, f'S2_r{ratio}', seed)], ignore_index=True)
        run('S2', 'S2', 'Enron', ratio, 'LSTM', 'GAN-Aug', seed, aug, te, w2i)
print('CELL 5 DONE')

# ===== CELL 6: Session 2 - BERT GAN-Aug (6 ratios x seed 42)  ~2 h on T4 =====
for ratio in S2_RATIOS:
    sub = imbalanced_subset(DATA['Enron'], ratio)
    tr, te = train_test_split(sub, test_size=0.2, stratify=sub.target, random_state=42)
    print(f'--- ratio {ratio}:1 ---')
    aug = pd.concat([tr, real_gan_spam(tr, f'S2_r{ratio}', S2_BERT_SEED)], ignore_index=True)
    run('S2', 'S2', 'Enron', ratio, 'BERT', 'GAN-Aug', S2_BERT_SEED, aug, te)
print('CELL 6 DONE')

# ===== CELL 7: Section 5.1 - effect of using different test splits (Ling-Spam, LSTM)  ~5 min =====
# Inconsistent design: Baseline evaluated on split A, GAN-Aug evaluated on a different split B.
# Consistent design:   both evaluated on the same split.
d = DATA['LingSPAM']
for k in range(SPLIT_PAIRS):
    sa, sb = 100 + k, 200 + k                       # two different split seeds
    for name, split_seed in [('split_A', sa), ('split_B', sb)]:
        tr, te = train_test_split(d, test_size=0.2, stratify=d.target, random_state=split_seed)
        w2i = build_vocab(tr.text.tolist())
        aug = pd.concat([tr, real_gan_spam(tr, f'SPLIT_{split_seed}', 42)], ignore_index=True)
        run('SPLIT', name, 'LingSPAM', split_seed, 'LSTM', 'Baseline', 42, tr, te, w2i, path=SPLIT_CSV)
        run('SPLIT', name, 'LingSPAM', split_seed, 'LSTM', 'GAN-Aug', 42, aug, te, w2i, path=SPLIT_CSV)
print('CELL 7 DONE')

# ===== CELL 8: merge with the original Baseline / SMOTE / Back-translation results + statistics =====
def old_runs():
    rows = []
    for name in ['session1_lstm_results.csv', 'session1_bert_results.csv', 'session1_backtranslation_results.csv']:
        hits = [p for p in glob.glob(f'{PROJECT_DIR}/**/{name}', recursive=True) if 'backup' not in p and 'real_gan' not in p]
        if not hits: print('!!! not found:', name); continue
        d = pd.read_csv(hits[0]); d = d[d.condition != 'GAN-Aug']
        for _, r in d.iterrows():
            rows.append(dict(session='S1', dataset=r.dataset, ratio=0, model=r.model, condition=r.condition,
                             seed=int(r.seed), accuracy=r.accuracy, spam_f1=r.spam_f1, source='original'))
    hits = [p for p in glob.glob(f'{PROJECT_DIR}/**/session2_all_results.csv', recursive=True) if 'real_gan' not in p]
    if not hits: print('!!! not found: session2_all_results.csv')
    else:
        for f in list(csv.reader(open(hits[0])))[1:]:            # file mixes two row layouts
            if len(f) == 9:  r = dict(ratio=int(f[0]), model=f[1], condition=f[2], seed=int(f[3]), accuracy=float(f[4]), spam_f1=float(f[5]) if f[5] else np.nan)
            elif len(f) == 19: r = dict(ratio=int(f[0]), model=f[2], condition=f[3], seed=int(f[4]), accuracy=float(f[10]), spam_f1=float(f[13]))
            else: continue
            if r['condition'] != 'GAN-Aug': rows.append(dict(session='S2', dataset='Enron', source='original', **r))
    return pd.DataFrame(rows)

new = pd.read_csv(RESULTS_CSV, on_bad_lines='skip'); new['source'] = 'real_gan'
ALL = pd.concat([old_runs(), new[['session', 'dataset', 'ratio', 'model', 'condition', 'seed', 'accuracy', 'spam_f1', 'source']]], ignore_index=True)
ALL.to_csv(f'{OUT_DIR}/merged_results.csv', index=False)

def tci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return np.nan if len(v) < 2 else stats.sem(v) * stats.t.ppf(0.975, len(v) - 1)
def wil(b, a):
    try: return stats.wilcoxon(b, a, correction=True, zero_method='zsplit').pvalue   # same call as the paper
    except Exception: return np.nan

S = []
for (sess, ds, ratio, model), g in ALL.groupby(['session', 'dataset', 'ratio', 'model']):
    base = g[g.condition == 'Baseline'].set_index('seed')
    for cond, c in g.groupby('condition'):
        c = c.set_index('seed'); sd = sorted(set(c.index) & set(base.index))
        row = dict(session=sess, dataset=ds, ratio=ratio, model=model, condition=cond, n_seeds=len(c),
                   mean_acc=c.accuracy.mean(), ci_acc=tci(c.accuracy), mean_f1=c.spam_f1.mean(), ci_f1=tci(c.spam_f1))
        if cond != 'Baseline' and sd:
            row.update(delta_acc=c.accuracy[sd].mean() - base.accuracy[sd].mean(),
                       delta_f1=c.spam_f1[sd].mean() - base.spam_f1[sd].mean(),
                       seeds_f1_up=f'{int((c.spam_f1[sd] > base.spam_f1[sd]).sum())}/{len(sd)}',
                       wilcoxon_p_acc=wil(base.accuracy[sd].values, c.accuracy[sd].values) if len(sd) >= 3 else np.nan)
        S.append(row)
S = pd.DataFrame(S); S.to_csv(f'{OUT_DIR}/summary_for_paper.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(S.round(4).to_string(index=False))

if os.path.exists(SPLIT_CSV):
    sp = pd.read_csv(SPLIT_CSV, on_bad_lines='skip').set_index(['session', 'ratio', 'condition'])
    out = []
    for k in range(SPLIT_PAIRS):
        sa, sb = 100 + k, 200 + k
        try:
            out.append(dict(pair=k, inconsistent_delta=sp.loc[('split_B', sb, 'GAN-Aug'), 'accuracy'] - sp.loc[('split_A', sa, 'Baseline'), 'accuracy'],
                            consistent_delta=sp.loc[('split_A', sa, 'GAN-Aug'), 'accuracy'] - sp.loc[('split_A', sa, 'Baseline'), 'accuracy']))
        except KeyError: pass
    out = pd.DataFrame(out); out.to_csv(f'{OUT_DIR}/split_bias_summary.csv', index=False)
    print('\nSection 5.1 split-bias experiment:'); print(out.round(4).to_string(index=False))
print('\nCELL 8 DONE -- all files are in', OUT_DIR)

