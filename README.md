# Evaluation Methodology Matters: A Systematic Reassessment of GAN, SMOTE, and Back-Translation Data Augmentation for Email Spam Detection

**Authors:** Feras AbuAladas, Saad Ismail, Waheeb Abu-Ulbeh, Mamoun Abu Helou, Ghada Abdelhady
**Status:** Revised manuscript submitted to *IEEE Access* (resubmission of Access-2026-55018)

This repository contains the code, configurations, seeds, per-run results, and analysis scripts of the study. The revised version evaluates every condition on one stratified held-out test set per dataset, with 30 seeds for LSTM and 10 seeds for BERT, and reports paired differences with 95% confidence intervals, exact Wilcoxon signed-rank tests, and equivalence tests (TOST) with a smallest effect of interest of ±1 percentage point (pp) in spam F1.

---

## Main results (revised version, 1,300 training runs)

- For BERT on all three datasets, and for both classifiers on Enron and SMS Spam, every augmentation method was **equivalent to the Baseline within ±1 pp** of spam F1.
- The only gains, about 1 pp for LSTM on Ling-Spam (SMOTE +0.98 pp [+0.21, +1.74]; back-translation +1.19 pp [+0.48, +1.91]), were **matched by random oversampling** (+0.93 pp [+0.18, +1.67]) and were **not accompanied by higher PR-AUC**: precision increased and recall decreased, which indicates a shift of the decision threshold.
- Removing the inserted spam phrases, varying the number of synthetic samples (250 to 2,000), and excluding test messages duplicated in training did not change these conclusions.
- Imbalance study (Enron, ham:spam 1:1 to 20:1): 19 of 24 comparisons were equivalent to the Baseline; the other 5 were inconclusive.
- Comparing conditions on different random splits (10 split pairs) added variance (apparent gains up to about 2 pp) but **no systematic positive bias** (mean −0.02 pp and 0.00 pp on a common split).

---

## Datasets

| Dataset | N | Spam % | Ham:Spam | Domain |
|---|---|---|---|---|
| Ling-Spam (Androutsopoulos et al., 2000) | 2,893 | 16.6% | 5.01x | Academic email |
| Enron Spam (Wiechmann, 2023) | 33,665 | 50.9% | 0.97x | Corporate email |
| SMS Spam Collection (Almeida et al., 2011) | 5,572 | 13.4% | 6.47x | Mobile SMS |

See `data/README.md` for download links. Dataset files are not stored in this repository.

---

## Repository structure

```
├── revision/                              # Revised version (used for all results in the revised paper)
│   ├── notebooks/                         # Colab notebooks that produced the 1,300 runs (one cell each)
│   ├── analysis/
│   │   ├── paired_analysis.py             # Paired CIs, exact Wilcoxon, TOST -> results/T1-T4
│   │   ├── synthetic_quality.py           # Diagnostics of the synthetic samples (Table 6)
│   │   ├── figures.py                     # Figures 3-7
│   │   └── latex_tables.py                # Bodies of Tables 4-10
│   └── results/
│       ├── ALL_RUNS.csv                   # One row per run: confusion matrix, sizes, seed, GPU, runtime
│       ├── ALL_RUNS_prob_metrics.csv      # PR-AUC, ROC-AUC, and duplicate-filtered results from the probabilities
│       ├── runs_with_metrics.csv          # All metrics per run (pp)
│       ├── probabilities.zip              # Per-message spam probabilities of all 1,300 runs (see below)
│       ├── T1_session1_paired.csv         # Session 1 paired comparisons (all metrics)
│       ├── T2_session2_paired.csv         # Session 2 paired comparisons
│       ├── T3_sweep.csv                   # Augmentation-intensity experiment
│       ├── T4_contrasts.csv               # GAN/SMOTE vs ROS, with vs without inserted phrases
│       ├── T1_holm_primary.csv            # Holm correction over the 12 primary comparisons
│       ├── T1_nd.csv, T2_nd.csv           # Results after removing near-duplicate test messages
│       ├── summary_by_condition.csv
│       ├── synthetic_quality.csv
│       └── synthetic_samples/             # GAN and back-translated texts of seed 42
├── scripts/                               # Code of the original submission (Session 1 and Session 2)
├── real_gan/                              # Original GAN-Aug runs and split experiment
├── results/                               # Raw per-run results of the original submission
├── figures/                               # Figures 1-7 of the revised paper (+ editable Figure 1)
│   └── original_submission/               # Figures of the original submission
├── data/README.md
├── requirements.txt
└── LICENSE
```

### Which notebook produced which runs

| Notebook (`revision/notebooks/`) | Runs | GPU |
|---|---|---|
| `01_S1_LSTM_baseline_smote_L4` | Session 1 LSTM Baseline and SMOTE-Aug, 3 datasets, 30 seeds | L4 |
| `02_S1_LSTM_gan_T4` | Session 1 LSTM GAN-Aug, 3 datasets, 30 seeds | T4 |
| `03_S1_LSTM_backtrans_and_BERT_check_A100` | Session 1 LSTM back-translation (Ling-Spam), 30 seeds; BERT reproduction check | A100 |
| `04_S1_BERT_original_seeds_L4` | Session 1 BERT, original seeds first run on L4 | L4 |
| `05_S1_BERT_GAN_original_seeds_T4` | Session 1 BERT GAN-Aug, original seeds first run on T4 | T4 |
| `06_S1_BERT_A100` | Session 1 BERT, remaining original seeds and new seeds 2-8 | A100 |
| `07_S2_LSTM_and_GAN_ablations_T4` | Session 2 LSTM (GAN-Aug all ratios; Baseline/SMOTE-Aug 1:1-3:1); GAN ablations | T4 |
| `08_S2_BERT_GAN_seed42_A100` | Session 2 BERT GAN-Aug, seed 42 | A100 |
| `09_ablations_LSTM_L4` | ROS, SMOTE without phrases, SMOTE intensity (250/500/2,000) | L4 |
| `10_S2_A100_part1` | Session 2 LSTM Baseline/SMOTE-Aug 5:1-20:1; BERT seed 42 and seeds 0-3 at 5:1-20:1 | A100 |
| `11_S2_A100_part2` | Session 2 BERT seeds 0-3 at 1:1-3:1 | A100 |
| `12_collect_results_CPU` | Builds `ALL_RUNS.csv` and `ALL_RUNS_prob_metrics.csv` | CPU |

**Per-message probabilities.** `revision/results/probabilities.zip` contains one CSV file per run, named `<session>__<dataset>__r<ratio>__<model>__<condition>__seed<seed>.csv` (ratio 0 in Session 1), with the columns `test_index` (row of the test message in the fixed split), `y_true`, and `p_spam`. Applying the threshold 0.5 to `p_spam` reproduces the confusion matrix of every run in `ALL_RUNS.csv`, and PR-AUC is computed from these files.

Condition names in the result files: `Baseline`, `ROS` (random oversampling), `SMOTE-Aug`, `GAN-Aug`, `BackTrans`, `SMOTE-noTrig` / `GAN-noTrig` (without the inserted phrases), and `SMOTE-n250`, `-n500`, `-n2000` / `GAN-n250`, `-n500`, `-n2000` (number of synthetic samples).

---

## Experimental design (revised version)

**Data partitioning.** One stratified 80/20 train/test split (seed 42) per dataset, made before any training or augmentation and shared by all conditions. All data-dependent transformations are fitted on the training split only (LSTM vocabulary, TF-IDF representations, GAN). Synthetic samples are added to the training split only. No validation set is used; all hyperparameters were fixed in advance.

**Session 2.** For each ratio r in {1, 2, 3, 5, 10, 20}, all 16,545 Enron ham messages are kept and ⌊16,545/r⌋ spam messages are sampled without replacement (seed 42); the subset is split 80/20 with stratification (seed 42). Each ratio has its own fixed test set (6,618, 4,964, 4,412, 3,971, 3,640, and 3,475 messages).

**Seeds.**
- Session 1: LSTM {42, 0-28} (30 seeds); BERT {42, 0-8} (10 seeds).
- Session 2: LSTM {42, 0-8} (10 seeds); BERT {42, 0-3} (5 seeds).

**Classifiers.**
- LSTM: embedding 128, vocabulary of 10,000 training tokens, sequences of 50 tokens, single-layer bidirectional LSTM (64 units per direction; with one layer, no dropout is applied), BCEWithLogitsLoss with positive-class weight equal to the ham:spam ratio of the training set (recomputed after augmentation), Adam (lr 0.001), batch size 64, gradient clipping 1.0, 5 epochs.
- BERT: `bert-base-uncased`, maximum length 128, AdamW (lr 5e-5, weight decay 0.01), linear schedule without warm-up, batch size 16, 3 epochs.
- Decision rule: probability > 0.5 (LSTM), arg-max (BERT).

**Augmentation (1,000 samples unless stated otherwise).**
- GAN: generator Linear(100, 256), LeakyReLU(0.2), Linear(256, 512), BatchNorm, LeakyReLU(0.2), Linear(512, d), ReLU, L2 normalisation; discriminator Linear(d, 512), LeakyReLU, Dropout(0.3), Linear(512, 256), LeakyReLU, Dropout(0.3), Linear(256, 1), sigmoid. 100 epochs, Adam (2e-4, betas 0.5/0.999), batch size 64, label smoothing 0.9, TF-IDF (up to 1,000 terms) of training spam. A separate GAN is trained for every seed.
- SMOTE: imbalanced-learn, k = 5, TF-IDF (1,000 features) fitted on the training split.
- GAN and SMOTE vectors are decoded into text from the 15 highest-weighted terms; "URGENT:" is prepended with probability 0.5 and "click here now" appended with probability 0.3 (removed in the `-noTrig` ablation).
- Back-translation (Ling-Spam): 1,000 messages drawn with replacement from the 385 training spam messages, truncated to 64 words, Helsinki-NLP MarianMT en→fr→en (batch 32), generated once (seed 42).
- Random oversampling: 1,000 training spam messages drawn with replacement for each seed.

**Statistics.** Paired seed-level differences from the Baseline; 95% t-interval; exact two-sided Wilcoxon signed-rank test; TOST equivalence with margin ±1 pp; Holm correction over the 12 primary comparisons (GAN and SMOTE vs Baseline). A comparison is Equivalent if TOST p < 0.05, Higher/Lower if the 95% CI excludes zero without equivalence, and Inconclusive otherwise.

**Software.** PyTorch 2.14, Transformers 5.24, scikit-learn 1.6.1, imbalanced-learn 0.14.2 (Google Colab; NVIDIA T4, L4, and A100).

---

## Reproduction of the original runs

Before the new runs, the 188 runs of the original submission were re-executed with the original code. All 136 runs executed on their original GPU type and not involving SMOTE on Enron reproduced the stored confusion matrices exactly. Of the other 52 runs, 6 matched exactly and 46 differed slightly (median difference in accuracy 0.09 pp, maximum 0.76 pp), because of a change of GPU type for ten BERT runs and ties between equidistant nearest neighbours in SMOTE on Enron data. All results of the revised paper come from the re-executed runs (`revision/results/`). The columns `old_seed`, `saved_TN_FP_FN_TP`, and `match_saved` of `ALL_RUNS.csv` record this comparison for every original run.

---

## How to run

```bash
pip install -r requirements.txt
```

**Training runs (Google Colab).** Put the datasets in the Drive folder set in `PROJECT_DIR` and open the notebooks in `revision/notebooks/` in order. Each notebook is a single cell; it checks the GPU type, runs the original seeds first and compares them with the stored results, and writes every finished run and its per-message probabilities to `revision_runs/`. Notebook 12 collects all runs.

**Analysis (no GPU needed).**
```bash
python revision/analysis/paired_analysis.py
python revision/analysis/figures.py
python revision/analysis/latex_tables.py
python revision/analysis/synthetic_quality.py   # needs the datasets in data/
```

The code of the original submission (`scripts/`, `real_gan/`, `results/`) is kept for reference; `scripts/make_tables_and_figures.py` rebuilds the figures of the original submission in `figures/original_submission/`.

---

## License

- **Code** (all `.py` and `.ipynb` files): MIT License, see [`LICENSE`](LICENSE).
- **Results and figures** (`results/`, `revision/results/`, `figures/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). You may share and adapt them for any purpose, provided that you cite the paper below.
- **Datasets**: not included in this repository. Ling-Spam, Enron Spam, and the SMS Spam Collection are subject to the terms of their original sources (see `data/README.md`).

---

## Citation

```
F. AbuAladas, S. Ismail, W. Abu-Ulbeh, M. Abu Helou, and G. Abdelhady,
"Evaluation Methodology Matters: A Systematic Reassessment of GAN, SMOTE, and
Back-Translation Data Augmentation for Email Spam Detection Across Diverse
Datasets and Imbalance Levels," submitted to IEEE Access, 2026.
```
