# Paired comparisons (95% CI, exact Wilcoxon, TOST with a +-1 pp margin) for all runs.
# Input: results/ALL_RUNS.csv and results/ALL_RUNS_prob_metrics.csv. Output: results/T1-T4, T1_nd, T2_nd, summary_by_condition.
import numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # revision/
D = str(ROOT / 'results') + '/'
R = pd.read_csv(D + 'ALL_RUNS.csv'); M = pd.read_csv(D + 'ALL_RUNS_prob_metrics.csv')
key = ['session', 'dataset', 'ratio', 'model', 'condition', 'seed']
X = R.merge(M, on=key, how='left', suffixes=('', '_m'))
assert len(X) == 1300 and X.cm_matches_row.all()

def mets(tn, fp, fn, tp):
    tn, fp, fn, tp = [np.asarray(v, float) for v in (tn, fp, fn, tp)]
    acc = (tn + tp) / (tn + fp + fn + tp)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0)
    rec = tp / (tp + fn)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    hp = np.where(tn + fn > 0, tn / np.maximum(tn + fn, 1), 0); hr = tn / (tn + fp)
    hf1 = np.where(hp + hr > 0, 2 * hp * hr / np.maximum(hp + hr, 1e-12), 0)
    mcc = (tp * tn - fp * fn) / np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, macro_f1=(f1 + hf1) / 2, mcc=mcc, bal_acc=(rec + hr) / 2)
for k, v in mets(X.TN, X.FP, X.FN, X.TP).items(): X[k] = v
for k, v in mets(X.noexact_TN, X.noexact_FP, X.noexact_FN, X.noexact_TP).items(): X['dd_' + k] = v
for k, v in mets(X.nonear95_TN, X.nonear95_FP, X.nonear95_FN, X.nonear95_TP).items(): X['nd_' + k] = v
for c in ['acc', 'prec', 'rec', 'f1', 'macro_f1', 'mcc', 'bal_acc', 'pr_auc', 'dd_f1', 'nd_f1', 'noexact_pr_auc']:
    X[c] = X[c] * 100          # percentage points
X.to_csv(D + 'runs_with_metrics.csv', index=False)

DELTA = 1.0  # SESOI, percentage points of spam F1
def paired(base, cond, delta=DELTA):
    d = cond - base; n = len(d); m = d.mean(); s = d.std(ddof=1); se = s / np.sqrt(n)
    t975 = stats.t.ppf(0.975, n - 1); t95 = stats.t.ppf(0.95, n - 1)
    lo, hi = m - t975 * se, m + t975 * se
    p_t = stats.ttest_rel(cond, base).pvalue if s > 0 else 1.0
    try: p_w = stats.wilcoxon(cond, base, zero_method='wilcox', method='auto').pvalue if np.any(d != 0) else 1.0
    except ValueError: p_w = 1.0
    # TOST (paired t): H0 |mu| >= delta
    if s > 0:
        p1 = 1 - stats.t.cdf((m + delta) / se, n - 1); p2 = stats.t.cdf((m - delta) / se, n - 1); p_tost = max(p1, p2)
    else: p_tost = 0.0 if abs(m) < delta else 1.0
    lo90, hi90 = m - t95 * se, m + t95 * se
    dz = m / s if s > 0 else 0.0
    return dict(n=n, mean_d=m, sd_d=s, ci_lo=lo, ci_hi=hi, ci90_lo=lo90, ci90_hi=hi90, p_t=p_t, p_wilcoxon=p_w, p_tost=p_tost, dz=dz)
def verdict(r, alpha=0.05):
    if r['p_tost'] < alpha: return 'equivalent'
    if r['ci_lo'] > 0: return 'better'
    if r['ci_hi'] < 0: return 'worse'
    return 'inconclusive'

def compare(df, group, metric='f1', base='Baseline'):
    out = []
    for g, sub in df.groupby(group):
        b = sub[sub.condition == base].set_index('seed')[metric]
        for c in sorted(set(sub.condition) - {base}):
            s = sub[sub.condition == c].set_index('seed')[metric]
            seeds = sorted(set(b.index) & set(s.index))
            r = paired(b.loc[seeds].values, s.loc[seeds].values)
            out.append(dict(zip(group, g if isinstance(g, tuple) else (g,)), condition=c, metric=metric,
                            base_mean=b.loc[seeds].mean(), cond_mean=s.loc[seeds].mean(), **r))
    T = pd.DataFrame(out); T['verdict'] = T.apply(verdict, axis=1); return T

S1 = X[X.session == 'S1']; S2 = X[X.session == 'S2']
main_conds = ['Baseline', 'GAN-Aug', 'SMOTE-Aug', 'BackTrans', 'ROS', 'GAN-noTrig', 'SMOTE-noTrig']
T1 = pd.concat([compare(S1[S1.condition.isin(main_conds)], ['dataset', 'model'], m) for m in ['f1', 'pr_auc', 'acc', 'prec', 'rec', 'macro_f1', 'mcc', 'dd_f1']])
T1.to_csv(D + 'T1_session1_paired.csv', index=False)
T2 = pd.concat([compare(S2, ['ratio', 'model'], m) for m in ['f1', 'pr_auc', 'acc', 'prec', 'rec', 'dd_f1']])
T2.to_csv(D + 'T2_session2_paired.csv', index=False)
sweep = S1[(S1.model == 'LSTM') & S1.dataset.isin(['LingSPAM', 'SMS_Spam']) & S1.condition.str.match(r'^(Baseline|GAN-Aug|SMOTE-Aug|GAN-n|SMOTE-n)')]
T3 = compare(sweep, ['dataset', 'model'], 'f1'); T3.to_csv(D + 'T3_sweep.csv', index=False)
# direct contrasts between methods (e.g. GAN vs ROS, with vs without triggers)
def contrast(df, a, b, group, metric='f1'):
    out = []
    for g, sub in df.groupby(group):
        A = sub[sub.condition == a].set_index('seed')[metric]; B = sub[sub.condition == b].set_index('seed')[metric]
        seeds = sorted(set(A.index) & set(B.index))
        if not seeds: continue
        r = paired(A.loc[seeds].values, B.loc[seeds].values); out.append(dict(zip(group, g), contrast=f'{b} - {a}', **r))
    return pd.DataFrame(out)
T4 = pd.concat([contrast(S1, 'ROS', c, ['dataset', 'model']) for c in ['GAN-Aug', 'SMOTE-Aug']] +
               [contrast(S1, 'GAN-noTrig', 'GAN-Aug', ['dataset', 'model']), contrast(S1, 'SMOTE-noTrig', 'SMOTE-Aug', ['dataset', 'model'])])
T4['verdict'] = T4.apply(verdict, axis=1); T4.to_csv(D + 'T4_contrasts.csv', index=False)
# summary per condition
S = X.groupby(['session', 'dataset', 'ratio', 'model', 'condition']).agg(n=('seed', 'size'),
      f1=('f1', 'mean'), f1_sd=('f1', 'std'), prec=('prec', 'mean'), rec=('rec', 'mean'), acc=('acc', 'mean'),
      macro_f1=('macro_f1', 'mean'), mcc=('mcc', 'mean'), pr_auc=('pr_auc', 'mean'), pr_auc_sd=('pr_auc', 'std'),
      dd_f1=('dd_f1', 'mean')).reset_index()
S.to_csv(D + 'summary_by_condition.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
fmt = lambda T: T.round(3).to_string(index=False)
print('=== S1 spam F1 (pp) ==='); print(fmt(T1[T1.metric == 'f1'][['dataset', 'model', 'condition', 'n', 'base_mean', 'cond_mean', 'mean_d', 'ci_lo', 'ci_hi', 'p_wilcoxon', 'p_tost', 'verdict']]))
print('=== S1 PR-AUC ==='); print(fmt(T1[T1.metric == 'pr_auc'][['dataset', 'model', 'condition', 'base_mean', 'mean_d', 'ci_lo', 'ci_hi', 'p_wilcoxon', 'p_tost', 'verdict']]))
print('=== S1 dedup F1 ==='); print(fmt(T1[T1.metric == 'dd_f1'][['dataset', 'model', 'condition', 'base_mean', 'mean_d', 'ci_lo', 'ci_hi', 'p_tost', 'verdict']]))
print('=== S2 F1 ==='); print(fmt(T2[T2.metric == 'f1'][['ratio', 'model', 'condition', 'n', 'base_mean', 'mean_d', 'ci_lo', 'ci_hi', 'p_wilcoxon', 'p_tost', 'verdict']]))
print('=== sweep ==='); print(fmt(T3[['dataset', 'condition', 'base_mean', 'mean_d', 'ci_lo', 'ci_hi', 'p_tost', 'verdict']]))
print('=== contrasts ==='); print(fmt(T4[['dataset', 'model', 'contrast', 'n', 'mean_d', 'ci_lo', 'ci_hi', 'p_wilcoxon', 'p_tost', 'verdict']]))

# near-duplicate robustness
Tn = compare(S1[S1.condition.isin(main_conds)], ['dataset', 'model'], 'nd_f1'); Tn.to_csv(D + 'T1_nd.csv', index=False)
T2b = pd.concat([compare(S2, ['ratio', 'model'], m) for m in ['nd_f1']]); T2b.to_csv(D + 'T2_nd.csv', index=False)
print('=== near-dup S1 ==='); print(fmt(Tn[['dataset','model','condition','base_mean','mean_d','ci_lo','ci_hi','p_tost','verdict']]))
print('=== near-dup S2 ==='); print(fmt(T2b[['ratio','model','condition','mean_d','ci_lo','ci_hi','verdict']]))

# Holm correction over the 12 primary comparisons (GAN-Aug and SMOTE-Aug vs Baseline, spam F1, exact Wilcoxon)
H = T1[(T1.metric == 'f1') & T1.condition.isin(['GAN-Aug', 'SMOTE-Aug'])][['dataset', 'model', 'condition', 'mean_d', 'p_wilcoxon']].copy()
assert len(H) == 12
H = H.sort_values('p_wilcoxon').reset_index(drop=True); m = len(H)
H['p_holm'] = np.minimum(1, np.maximum.accumulate([(m - i) * p for i, p in enumerate(H.p_wilcoxon)]))
H.to_csv(D + 'T1_holm_primary.csv', index=False)
print('=== Holm (12 primary comparisons) ==='); print(fmt(H))
