# Evaluation Methodology Matters: A Systematic Reassessment of GAN, SMOTE, and Back-Translation Data Augmentation for Email Spam Detection

**Authors:** Feras AbuAladas, Saad Ismail, Waheeb Abu-Ulbeh, Mamoun Abu Helou, Ghada Abdelhady
**Status:** Manuscript submitted to *IEEE Access*

This repository contains the experiment code, the raw per-run results, and the script that rebuilds the paper's tables and figures. All comparisons use a single stratified held-out test set, report 95% confidence intervals over multiple seeds, and apply the Wilcoxon signed-rank test.

---

## Key findings

- **0/12 Wilcoxon tests are significant** (3 datasets × 2 architectures × GAN/SMOTE; all p > 0.05). Back-translation is not significant either (p = 0.250 for LSTM, 0.500 for BERT).
- **Evaluation design drives apparent gains.** On Ling-Spam (LSTM, 10 pairs of random splits), comparing the baseline and the GAN-augmented model on *different* test sets gave apparent accuracy gains of up to **+2.07%** (mean +0.60%). On the *same* test set the mean gain was **−0.02%** (Wilcoxon p = 0.715).
- **Imbalance study.** GAN augmentation shows its largest LSTM Spam-F1 gain at a 20:1 ham:spam ratio (**+0.66%**, positive in 4 of 5 seeds, Wilcoxon p = 0.438, not significant). BERT drops by 1.63% at the same ratio. SMOTE gives no consistent benefit at any ratio.
- **BERT without augmentation** achieves the best or near-best performance in all tested conditions.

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
├── scripts/
│   ├── session1_repeated_experiments.py   # Session 1: Baseline, SMOTE-Aug, Back-Translation (3 datasets)
│   ├── session2_imbalance_study.py        # Session 2: Baseline, SMOTE-Aug across 6 ham:spam ratios
│   ├── session2_resume_checkpointed.py    # Session 2: checkpointed runs for 3:1 BERT, 5:1, 10:1, 20:1
│   └── make_tables_and_figures.py         # Rebuilds Tables 4-6 and Figures 3-6 from results/
├── real_gan/
│   ├── Real_GAN_rerun.ipynb               # GAN-Aug runs (Sessions 1 and 2) + split-bias experiment (Colab)
│   ├── real_gan_rerun.py                  # Same notebook as a plain script (cells marked "# ===== CELL n")
│   └── cell9_fill_table6.py               # LSTM Baseline + SMOTE-Aug for ratios 1:1-3:1 (run after Cells 1-2)
├── results/                               # Raw per-run results used in the paper
├── figures/                               # Figures 1-6 of the paper (+ editable Figure 1 in .pptx)
├── data/README.md
└── requirements.txt
```

### Which code produced which result

| Result in the paper | Code | Raw results |
|---|---|---|
| Session 1: Baseline, SMOTE-Aug (LSTM 5 seeds, BERT 3 seeds) | `scripts/session1_repeated_experiments.py` | `results/session1_lstm_results.csv`, `results/session1_bert_results.csv` |
| Session 1: Back-Translation (Ling-Spam) | `scripts/session1_repeated_experiments.py` | `results/session1_backtranslation_results.csv` |
| Session 1 and Session 2: GAN-Aug (all datasets, all ratios) | `real_gan/` (Cells 3-6) | `results/real_gan_runs.csv` |
| Section V-A: test-split experiment (+2.07% / −0.02%) | `real_gan/` (Cell 7) | `results/split_bias_runs.csv` |
| Session 2: Baseline, SMOTE-Aug, LSTM 1:1-3:1 | `real_gan/cell9_fill_table6.py` | `results/s2_fill_runs.csv` |
| Session 2: Baseline, SMOTE-Aug, all other cells | `scripts/session2_imbalance_study.py`, `scripts/session2_resume_checkpointed.py` | `results/session2_baseline_smote.csv` (also contains the 1:1-3:1 LSTM rows) |

---

## Experimental design

**Common settings.** Single stratified 80/20 train/test split (seed 42) per dataset, applied before any training or augmentation. Augmentation is applied to the training data only. 1,000 synthetic spam samples per augmented run.

**Classifiers.**
- LSTM: bidirectional, single layer, 64 hidden units, embedding dimension 128, dropout 0.3, weighted BCE loss, Adam (lr 0.001), 5 epochs, batch size 64. Vocabulary of 10k tokens built from training data only; sequences padded to 50 tokens.
- BERT: `bert-base-uncased`, AdamW (lr 5e-5), linear scheduler, 3 epochs, batch size 16, maximum length 128.

**Augmentation.**
- GAN: generator (100-d noise → 256 → 512 with BatchNorm → TF-IDF dimension, L2-normalised output) and discriminator (1,000 → 512 → 256 → 1, dropout 0.3). Trained adversarially with BCE loss, Adam (lr 2e-4, betas 0.5/0.999), 100 epochs, batch size 64, label smoothing 0.9, on TF-IDF vectors (1,000 features) of training-set spam only. Generator and discriminator losses are logged per epoch (the notebook writes `gan_training_losses.csv` next to its results).
- SMOTE: k = 5 nearest-neighbour interpolation on TF-IDF vectors (1,000 features).
- GAN and SMOTE vectors are decoded into text in the same way: the 15 highest-weighted TF-IDF terms, with common spam phrases ("URGENT:", "click here now") randomly added.
- Back-translation: Helsinki-NLP MarianMT, en→fr→en, Ling-Spam only.

**Seeds.**
- Session 1: LSTM {42, 0, 1, 2, 3}; BERT {42, 0, 1}.
- Session 2: ratios 1:1, 2:1, 3:1, 5:1, 10:1, 20:1 (Enron, all ham kept, spam subsampled); LSTM 5 seeds and BERT 1 seed per ratio (108 runs).

**Statistics.**
- 95% CI = mean ± t(0.975, n−1) × SE across seeds.
- Wilcoxon signed-rank test on seed-level accuracy: `scipy.stats.wilcoxon(..., correction=True, zero_method='zsplit')`.

---

## How to run

```bash
pip install -r requirements.txt
```

**GAN-Aug runs (Google Colab, free T4 GPU is enough).**
1. Put `enron_spam_data.csv` anywhere in the Drive folder set in `PROJECT_DIR` (Cell 2).
2. Open `real_gan/Real_GAN_rerun.ipynb` in Colab and run the cells in order. Every run is saved to Drive immediately; after a disconnect, run Cells 1-2 again and the remaining cells continue where they stopped.
3. Ling-Spam and SMS Spam are downloaded automatically. Cell 2 checks that the dataset sizes match the paper.

**Baseline, SMOTE-Aug, Back-Translation (GPU recommended).**
```bash
python scripts/session1_repeated_experiments.py
python scripts/session2_imbalance_study.py
python scripts/session2_resume_checkpointed.py
```

**Tables and figures from the saved results (no GPU needed).**
```bash
python scripts/make_tables_and_figures.py
```

---

## Results summary

### Session 1: Wilcoxon p-values (accuracy, all non-significant)

| Dataset | Model | GAN-Aug | SMOTE-Aug |
|---|---|---|---|
| Ling-Spam | LSTM | 0.438 | 0.313 |
| Ling-Spam | BERT | 0.250 | 0.250 |
| Enron | LSTM | 0.438 | 0.500 |
| Enron | BERT | 0.250 | 0.250 |
| SMS Spam | LSTM | 1.000 | 0.813 |
| SMS Spam | BERT | 1.000 | 1.000 |

### Session 2: ΔSpam F1 versus Baseline

| Ratio | LSTM GAN | LSTM SMOTE | BERT GAN | BERT SMOTE |
|---|---|---|---|---|
| 1:1 | +0.0003 | −0.0008 | +0.0006 | +0.0014 |
| 2:1 | −0.0016 | +0.0007 | −0.0013 | +0.0003 |
| 3:1 | −0.0005 | −0.0038 | −0.0038 | +0.0022 |
| 5:1 | −0.0020 | −0.0035 | −0.0038 | −0.0062 |
| 10:1 | −0.0063 | −0.0049 | +0.0034 | +0.0066 |
| 20:1 | +0.0066 | −0.0034 | −0.0163 | −0.0025 |

---

## Citation

```
F. AbuAladas, S. Ismail, W. Abu-Ulbeh, M. Abu Helou, and G. Abdelhady,
"Evaluation Methodology Matters: A Systematic Reassessment of GAN, SMOTE, and
Back-Translation Data Augmentation for Email Spam Detection Across Diverse
Datasets and Imbalance Levels," submitted to IEEE Access, 2026.
```
