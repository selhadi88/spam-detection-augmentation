# ===== CELL 9: fill Table 6 N/A -- LSTM Baseline + SMOTE-Aug for ratios 1:1, 2:1, 3:1 (5 seeds)  ~10 min =====
# Run Cell 1 and Cell 2 first (after a reconnect too). Saves every run to Drive; finished runs are skipped.
from imblearn.over_sampling import SMOTE
FILL_CSV = f'{OUT_DIR}/s2_fill_runs.csv'

def smote_spam(train_df, seed):                      # identical to the paper's SMOTE code
    vec = TfidfVectorizer(max_features=TFIDF_DIM)
    X = vec.fit_transform(train_df.text).toarray(); y = train_df.target.values
    n_spam = int((y == 1).sum())
    sm = SMOTE(sampling_strategy={1: n_spam + N_SYNTH}, random_state=seed, k_neighbors=min(5, n_spam - 1))
    Xr, _ = sm.fit_resample(X, y)
    return pd.DataFrame({'text': decode(Xr[len(X):], vec.get_feature_names_out()), 'target': 1})

for ratio in [1, 2, 3]:
    sub = imbalanced_subset(DATA['Enron'], ratio)
    tr, te = train_test_split(sub, test_size=0.2, stratify=sub.target, random_state=42)
    print(f'--- ratio {ratio}:1 | train spam={(tr.target==1).sum()} | test={len(te)} ---')
    w2i = build_vocab(tr.text.tolist())
    for seed in S2_LSTM_SEEDS:
        run('FILL', 'S2', 'Enron', ratio, 'LSTM', 'Baseline', seed, tr, te, w2i, path=FILL_CSV)
        if ('FILL', 'S2', 'Enron', ratio, 'LSTM', 'SMOTE-Aug', seed) not in done_keys(FILL_CSV):
            set_seed(seed)
            aug = pd.concat([tr, smote_spam(tr, seed)], ignore_index=True)
            run('FILL', 'S2', 'Enron', ratio, 'LSTM', 'SMOTE-Aug', seed, aug, te, w2i, path=FILL_CSV)
print(pd.read_csv(FILL_CSV)[['ratio', 'condition', 'seed', 'accuracy', 'spam_f1']].to_string(index=False))
print('CELL 9 DONE')
