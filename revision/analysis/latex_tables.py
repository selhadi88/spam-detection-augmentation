# LaTeX bodies of the result tables of the paper, written to results/latex_tables/.
import pandas as pd, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # revision/
D = str(ROOT / 'results') + '/'
X = pd.read_csv(D + 'runs_with_metrics.csv')
T1 = pd.read_csv(D + 'T1_session1_paired.csv'); T2 = pd.read_csv(D + 'T2_session2_paired.csv'); T3 = pd.read_csv(D + 'T3_sweep.csv')
T4 = pd.read_csv(D + 'T4_contrasts.csv'); Tn = pd.read_csv(D + 'T1_nd.csv'); Q = pd.read_csv(D + 'synthetic_quality.csv')
NAME = {'LingSPAM': 'Ling-Spam', 'Enron': 'Enron', 'SMS_Spam': 'SMS Spam'}
LAB = {'Baseline': 'Baseline', 'ROS': 'ROS', 'SMOTE-Aug': 'SMOTE', 'GAN-Aug': 'GAN', 'BackTrans': 'Back-translation',
       'GAN-noTrig': 'GAN (no phrases)', 'SMOTE-noTrig': 'SMOTE (no phrases)'}
VER = {'equivalent': 'Equivalent', 'better': 'Higher', 'worse': 'Lower', 'inconclusive': 'Inconclusive'}
f2 = lambda v: f'{v:.2f}'
sg = lambda v: (f'$+${v:.2f}' if v >= 0.005 else (f'$-${abs(v):.2f}' if v <= -0.005 else '0.00'))
ci = lambda lo, hi: f'[{sg(lo)}, {sg(hi)}]'
pv = lambda p: ('$<$0.001' if p < 0.001 else f'{p:.3f}')
out = {}

def g(ds, model, cond, session='S1', ratio=0):
    return X[(X.session == session) & (X.dataset == ds) & (X.model == model) & (X.condition == cond) & (X.ratio == ratio)]

# ---------- Table 4: Session 1 ----------
rows = []
for ds in ['LingSPAM', 'Enron', 'SMS_Spam']:
    for model in ['LSTM', 'BERT']:
        conds = ['Baseline'] + (['ROS'] if model == 'LSTM' else []) + ['SMOTE-Aug', 'GAN-Aug'] + (['BackTrans'] if ds == 'LingSPAM' else [])
        first = True
        for c in conds:
            s = g(ds, model, c)
            f1 = f"{s.f1.mean():.2f}$\\pm${s.f1.std():.2f}"
            base = f"{NAME[ds]} & {model} ({len(s)})" if first else ' & '
            first = False
            if c == 'Baseline':
                tail = ' & --- & --- & Reference'
            else:
                r = T1[(T1.metric == 'f1') & (T1.dataset == ds) & (T1.model == model) & (T1.condition == c)].iloc[0]
                tail = f" & {ci(r.ci_lo, r.ci_hi).replace('[', '').replace(']', '') if False else sg(r.mean_d) + ' ' + ci(r.ci_lo, r.ci_hi)} & {pv(r.p_wilcoxon)} & {VER[r.verdict]}"
            rows.append(f"{base} & {LAB[c]} & {f1} & {s.prec.mean():.2f} & {s.rec.mean():.2f} & {s.pr_auc.mean():.2f}{tail}\\\\")
        rows.append('\\midrule')
out['tab4'] = '\n'.join(rows[:-1])

# ---------- Table 5: phrase ablation and ROS contrasts (LSTM) ----------
rows = []
lab = {'GAN-Aug - GAN-noTrig': 'GAN with vs.\\ without phrases', 'SMOTE-Aug - SMOTE-noTrig': 'SMOTE with vs.\\ without phrases',
       'GAN-Aug - ROS': 'GAN vs.\\ ROS', 'SMOTE-Aug - ROS': 'SMOTE vs.\\ ROS'}
for ctr in lab:
    for ds in ['LingSPAM', 'Enron', 'SMS_Spam']:
        r = T4[(T4.contrast == ctr) & (T4.dataset == ds)].iloc[0]
        rows.append(f"{lab[ctr] if ds == 'LingSPAM' else ''} & {NAME[ds]} & {sg(r.mean_d)} {ci(r.ci_lo, r.ci_hi)} & {pv(r.p_wilcoxon)} & {VER[r.verdict]}\\\\")
    rows.append('\\midrule')
out['tab5'] = '\n'.join(rows[:-1])

# ---------- Table 6: Session 2 ----------
rows = []
mark = {'equivalent': '', 'inconclusive': '$^{\\dagger}$', 'better': '$^{+}$', 'worse': '$^{-}$'}
for ratio in [1, 2, 3, 5, 10, 20]:
    cells = [f'{ratio}:1', f'{100 / (ratio + 1):.1f}']
    for model in ['LSTM', 'BERT']:
        b = g('Enron', model, 'Baseline', 'S2', ratio)
        cells.append(f"{b.f1.mean():.2f}$\\pm${b.f1.std():.2f}")
        for c in ['GAN-Aug', 'SMOTE-Aug']:
            r = T2[(T2.metric == 'f1') & (T2.ratio == ratio) & (T2.model == model) & (T2.condition == c)].iloc[0]
            cells.append(f"{sg(r.mean_d)} {ci(r.ci_lo, r.ci_hi)}{mark[r.verdict]}")
    rows.append(' & '.join(cells) + '\\\\')
out['tab6'] = '\n'.join(rows)

# ---------- Table 7: synthetic quality ----------
rows = []
for ds in ['LingSPAM', 'Enron', 'SMS_Spam']:
    for m in ['Real training spam', 'SMOTE', 'GAN', 'Back-translation']:
        q = Q[(Q.dataset == ds) & (Q.method == m)]
        if not len(q): continue
        q = q.iloc[0]
        rows.append(f"{NAME[ds] if m == 'Real training spam' else ''} & {m} & {int(q.n):,} & {q.unique_pct:.1f} & {q.mean_tokens:.1f} & {q.distinct1:.3f} & {q.nn_cos_mean:.3f} & {q.near_copy_pct:.1f} & {q.trigger_pct:.1f}\\\\")
    rows.append('\\midrule')
out['tab7'] = '\n'.join(rows[:-1])

# ---------- Table 8: duplicates and robustness ----------
dup = {'LingSPAM': (579, 4, 59), 'Enron': (6733, 1106, 1736), 'SMS_Spam': (1115, 130, 146)}
rows = []
for ds in ['LingSPAM', 'Enron', 'SMS_Spam']:
    n, ex, nr = dup[ds]
    for model in ['LSTM', 'BERT']:
        cells = [NAME[ds] if model == 'LSTM' else '', f'{ex:,} ({100 * ex / n:.1f}\\%)' if model == 'LSTM' else '', f'{nr:,} ({100 * nr / n:.1f}\\%)' if model == 'LSTM' else '', model]
        for c in ['SMOTE-Aug', 'GAN-Aug']:
            a = T1[(T1.metric == 'f1') & (T1.dataset == ds) & (T1.model == model) & (T1.condition == c)].iloc[0]
            b = Tn[(Tn.dataset == ds) & (Tn.model == model) & (Tn.condition == c)].iloc[0]
            cells += [sg(a.mean_d), f"{sg(b.mean_d)} {ci(b.ci_lo, b.ci_hi)}"]
        rows.append(' & '.join(cells) + '\\\\')
out['tab8'] = '\n'.join(rows)

# ---------- Table 9: runtime ----------
R = X
def rt(session, model, ds, gpu):
    s = R[(R.session == session) & (R.model == model) & (R.dataset == ds) & (R.gpu.str.contains(gpu))]
    return f'{s.runtime_min.mean():.2f}' if len(s) else '---'
rows = []
for model in ['LSTM', 'BERT']:
    for ds in ['LingSPAM', 'Enron', 'SMS_Spam']:
        rows.append(f"{model} & {NAME[ds]} & {rt('S1', model, ds, 'T4')} & {rt('S1', model, ds, 'L4')} & {rt('S1', model, ds, 'A100')}\\\\")
out['tab9'] = '\n'.join(rows)

for k, v in out.items(): (ROOT / 'results' / 'latex_tables').mkdir(exist_ok=True); open(ROOT / 'results' / 'latex_tables' / f'{k}.tex', 'w').write(v + '\n')
print(out['tab4']); print(out['tab6']); print(out['tab9'])
