# Figures 3-7 of the paper from the paired-comparison tables.
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # revision/
D = str(ROOT / 'results') + '/'
O = str(ROOT.parents[0] / 'figures') + '/'
import os; os.makedirs(O, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10, 'savefig.dpi': 300})
NAME = {'LingSPAM': 'Ling-Spam', 'Enron': 'Enron', 'SMS_Spam': 'SMS Spam'}
LAB = {'ROS': 'Random oversampling', 'SMOTE-Aug': 'SMOTE', 'GAN-Aug': 'GAN', 'BackTrans': 'Back-translation'}
COL = {'ROS': '#7f7f7f', 'SMOTE-Aug': '#1f77b4', 'GAN-Aug': '#d62728', 'BackTrans': '#2ca02c'}
T1 = pd.read_csv(D + 'T1_session1_paired.csv'); T2 = pd.read_csv(D + 'T2_session2_paired.csv'); T3 = pd.read_csv(D + 'T3_sweep.csv')

# ---- Figure 3: Session 1 forest plot, paired difference in spam F1 with 95% CI ----
f = T1[T1.metric == 'f1']
fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), sharex=True)
for ax, ds in zip(axes, ['LingSPAM', 'Enron', 'SMS_Spam']):
    rows = []
    for model in ['LSTM', 'BERT']:
        for c in ['ROS', 'SMOTE-Aug', 'GAN-Aug', 'BackTrans']:
            r = f[(f.dataset == ds) & (f.model == model) & (f.condition == c)]
            if len(r): rows.append((model, c, r.iloc[0]))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-1, 1, color='#e8f0e8', zorder=0, label='Equivalence margin (±1 pp)')
    ax.axvline(0, color='k', lw=0.8)
    for yi, (model, c, r) in zip(y, rows):
        ax.errorbar(r.mean_d, yi, xerr=[[r.mean_d - r.ci_lo], [r.ci_hi - r.mean_d]], fmt='o', color=COL[c], ms=6, capsize=3, lw=1.6)
    ax.set_yticks(y); ax.set_yticklabels([f'{m}: {LAB[c]}' for m, c, _ in rows])
    nl = sum(1 for m, _, _ in rows if m == 'LSTM')
    ax.axhline(y[nl - 1] - 0.5, color='#bbbbbb', lw=0.8, ls='--')
    ax.set_title(NAME[ds]); ax.set_xlim(-2.2, 2.2); ax.set_xlabel('Δ Spam F1 (pp)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=1, frameon=False, fontsize=10)
fig.suptitle('Paired difference vs. Baseline: mean and 95% CI over seeds (LSTM 30, BERT 10)', fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 0.96)); fig.savefig(O + 'figure3.png'); plt.close(fig)

# ---- Figures 5 and 6: Session 2, paired difference vs ratio, with 95% CI ----
def s2plot(metric, fname, ylab):
    t = T2[T2.metric == metric]; ratios = [1, 2, 3, 5, 10, 20]; xs = np.arange(len(ratios))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, model in zip(axes, ['LSTM', 'BERT']):
        ax.axhspan(-1, 1, color='#e8f0e8', zorder=0, label='Equivalence margin (±1 pp)'); ax.axhline(0, color='k', lw=0.8)
        for k, c in enumerate(['GAN-Aug', 'SMOTE-Aug']):
            r = t[(t.model == model) & (t.condition == c)].set_index('ratio').loc[ratios]
            off = (k - 0.5) * 0.18
            ax.errorbar(xs + off, r.mean_d, yerr=[r.mean_d - r.ci_lo, r.ci_hi - r.mean_d], fmt='o-', color=COL[c], capsize=3, lw=1.4, ms=5, label=LAB[c])
        n = int(t[t.model == model].n.iloc[0])
        ax.set_xticks(xs); ax.set_xticklabels([f'{r}:1' for r in ratios]); ax.set_xlabel('Ham:spam ratio')
        ax.set_title(f'{model} ({n} seeds per ratio)')
    axes[0].set_ylabel(ylab); axes[0].legend(loc='lower left', frameon=False)
    fig.tight_layout(); fig.savefig(O + fname); plt.close(fig)
s2plot('f1', 'figure5.png', 'Δ Spam F1 vs. Baseline (pp)')
s2plot('pr_auc', 'figure6.png', 'Δ PR-AUC vs. Baseline (pp)')

# ---- Figure 7: heatmap of mean Δ spam F1 (Session 2), with equivalence result ----
t = T2[T2.metric == 'f1']; ratios = [1, 2, 3, 5, 10, 20]
cols = [('LSTM', 'GAN-Aug'), ('LSTM', 'SMOTE-Aug'), ('BERT', 'GAN-Aug'), ('BERT', 'SMOTE-Aug')]
Mx = np.array([[t[(t.model == m) & (t.condition == c) & (t.ratio == r)].mean_d.iloc[0] for (m, c) in cols] for r in ratios])
V = [[t[(t.model == m) & (t.condition == c) & (t.ratio == r)].verdict.iloc[0] for (m, c) in cols] for r in ratios]
fig, ax = plt.subplots(figsize=(7.6, 4.8))
im = ax.imshow(Mx, cmap='RdBu', vmin=-1, vmax=1, aspect='auto')
for i in range(len(ratios)):
    for j in range(len(cols)):
        mark = {'equivalent': '≈', 'inconclusive': '?', 'better': '+', 'worse': '−'}[V[i][j]]
        ax.text(j, i, f'{Mx[i, j]:+.2f}\n{mark}', ha='center', va='center', fontsize=10)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([f'{m}\n{LAB[c]}' for m, c in cols])
ax.set_yticks(range(len(ratios))); ax.set_yticklabels([f'{r}:1' for r in ratios]); ax.set_ylabel('Ham:spam ratio')
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label('Mean Δ Spam F1 (pp)')
ax.set_title('≈ equivalent within ±1 pp (TOST)   ? inconclusive', fontsize=10)
fig.tight_layout(); fig.savefig(O + 'figure7.png'); plt.close(fig)

# ---- Figure 4: augmentation intensity (Ling-Spam, SMS; LSTM, 30 seeds) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
ns = [250, 500, 1000, 2000]
for ax, ds in zip(axes, ['LingSPAM', 'SMS_Spam']):
    ax.axhspan(-1, 1, color='#e8f0e8', zorder=0, label='Equivalence margin (±1 pp)'); ax.axhline(0, color='k', lw=0.8)
    for k, m in enumerate(['GAN', 'SMOTE']):
        r = [T3[(T3.dataset == ds) & (T3.condition == (f'{m}-Aug' if n == 1000 else f'{m}-n{n}'))].iloc[0] for n in ns]
        x = np.arange(len(ns)) + (k - 0.5) * 0.16; mu = np.array([q.mean_d for q in r])
        ax.errorbar(x, mu, yerr=[mu - np.array([q.ci_lo for q in r]), np.array([q.ci_hi for q in r]) - mu], fmt='o-', color=COL[f'{m}-Aug'], capsize=3, lw=1.4, label=LAB[f'{m}-Aug'])
    ros = T1[(T1.metric == 'f1') & (T1.dataset == ds) & (T1.model == 'LSTM') & (T1.condition == 'ROS')].iloc[0]
    ax.errorbar(2 + 0.3, ros.mean_d, yerr=[[ros.mean_d - ros.ci_lo], [ros.ci_hi - ros.mean_d]], fmt='s', color=COL['ROS'], capsize=3, label='Random oversampling (1,000)')
    spam = {'LingSPAM': 385, 'SMS_Spam': 598}[ds]
    ax.set_xticks(range(len(ns))); ax.set_xticklabels([f'{n}\n(+{100 * n / spam:.0f}%)' for n in ns])
    ax.set_xlabel('Synthetic spam samples added (increase over real training spam)'); ax.set_title(f'{NAME[ds]} (LSTM, 30 seeds)')
axes[0].set_ylabel('Δ Spam F1 vs. Baseline (pp)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(O + 'figure4.png'); plt.close(fig)
print('figures written')
