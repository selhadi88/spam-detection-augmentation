# Evaluation Methodology Matters: Reassessing GAN, SMOTE, and Back-Translation for Email Spam Detection

**Author:** Dr. Ghada Abdelhady (Gama)  
**Affiliation:** Associate Professor, Computer Systems Engineering, MSA University, Cairo, Egypt  
**Status:** Under preparation for Q1 journal submission

---

## Overview

This repository contains the complete experimental code, figures, and paper for a systematic reassessment of data augmentation methods for email spam detection. The study enforces rigorous single-test-set evaluation with confidence intervals and Wilcoxon signed-rank testing across multiple seeds.

### Key Findings

- **0/18 Wilcoxon tests significant** across 3 datasets, 2 architectures, 3 augmentation methods (all p > 0.05)
- GAN augmentation shows a narrow Spam F1 benefit for LSTM **only at ≥20:1 imbalance** (+1.74%)
- SMOTE provides **no consistent benefit** at any tested imbalance ratio
- **BERT Baseline without augmentation** is the optimal strategy in all conditions
- Prior reported improvements likely reflect **evaluation methodology artifacts**

---

## Datasets

| Dataset | N | Spam% | Ham:Spam | Domain |
|---|---|---|---|---|
| Ling-Spam (Androutsopoulos et al., 2000) | 2,893 | 16.6% | 5.01x | Academic email |
| Enron Spam (Wiechmann, 2023) | 33,665 | 50.9% | 0.97x | Corporate email |
| SMS Spam Collection (Almeida et al., 2011) | 5,572 | 13.4% | 6.47x | Mobile SMS |

---

## Repository Structure

```
spam_project/
├── paper/
│   └── paper_upgraded_final.docx       # Complete manuscript
├── scripts/
│   ├── session1_repeated_experiments.py # Multi-dataset study (5 seeds, CI, Wilcoxon)
│   ├── session2_imbalance_study.py      # Systematic imbalance study (6 ratios)
│   ├── session2_resume_checkpointed.py  # Checkpointed resume script for Session 2
│   ├── ds2_bert_only.py                 # Targeted DS2 BERT-only script
│   └── spam_experiment_colab.py         # Original Colab experiment script
├── figures/
│   ├── fig_framework.png                # Proposed framework flowchart
│   ├── fig1_three_datasets.png          # Dataset characteristics
│   ├── fig2_session1_ci.png             # Mean accuracy ± 95% CI (Session 1)
│   ├── fig3_imbalance_f1.png            # ΔSpam F1 vs imbalance ratio (KEY FIGURE)
│   ├── fig4_imbalance_acc.png           # ΔAccuracy vs imbalance ratio
│   └── fig5_heatmap.png                 # Augmentation effect heatmap
├── data/
│   └── README.md                        # Dataset download instructions
├── requirements.txt
└── README.md
```

---

## Experimental Design

### Session 1: Multi-Dataset Evaluation
- 3 datasets × 2 architectures (LSTM, BERT) × 4 conditions (Baseline, GAN, SMOTE, BackTrans)
- **5 seeds** for LSTM, **3 seeds** for BERT
- 95% confidence intervals reported for all conditions
- Wilcoxon signed-rank test for all 18 augmentation comparisons
- Back-translation via Helsinki-NLP MarianMT (en→fr→en)

### Session 2: Systematic Imbalance Study
- Enron corpus subsampled to 6 ratios: 1:1, 2:1, 3:1, 5:1, 10:1, 20:1
- 108 total experimental runs (LSTM: 5 seeds/ratio, BERT: 1 seed/ratio)
- Answers: "At what imbalance ratio, if any, does augmentation become beneficial?"

---

## How to Run

### Requirements
```bash
pip install torch transformers imbalanced-learn scikit-learn scipy numpy pandas
```

### Session 1 (Colab / Kaggle GPU recommended — ~1 hour on A100)
```bash
# Mount Drive on Colab, then:
python scripts/session1_repeated_experiments.py
```

### Session 2 (Colab / Kaggle GPU — ~1 hour on A100)
```bash
# Results checkpoint to Drive automatically
python scripts/session2_resume_checkpointed.py
```

---

## Results Summary

### Session 1 — Wilcoxon Tests (all non-significant)

| Dataset | Model | GAN p-value | SMOTE p-value |
|---|---|---|---|
| Ling-Spam (5.01x) | LSTM | 0.500 | 0.313 |
| Ling-Spam (5.01x) | BERT | 1.000 | 0.250 |
| Enron (0.97x) | LSTM | 0.625 | 0.500 |
| Enron (0.97x) | BERT | 0.250 | 0.250 |
| SMS Spam (6.47x) | LSTM | 0.750 | 0.813 |
| SMS Spam (6.47x) | BERT | 0.500 | 1.000 |

### Session 2 — ΔSpam F1 at 20:1 imbalance

| Architecture | GAN ΔF1 | SMOTE ΔF1 |
|---|---|---|
| LSTM | **+0.0174** ✓ (first positive signal) | −0.0033 |
| BERT | −0.0162 | −0.0025 |

---

## Citation

If you use this work, please cite:

```
Abdelhady, G. (2025). Evaluation Methodology Matters: A Systematic Reassessment 
of GAN, SMOTE, and Back-Translation Data Augmentation for Email Spam Detection 
Across Diverse Datasets and Imbalance Levels. [Journal TBD].
```

---

## License
MIT License — see LICENSE file.
