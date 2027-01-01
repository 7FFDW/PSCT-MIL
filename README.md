# PSCT-MIL: From Pathways to Phenotypes — Sparse Conditional Transport for Multimodal Cancer Survival Prediction

[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.1-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.10-3776AB.svg?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **Pathway-induced Sparse Conditional Transport MIL (PSCT-MIL)** for weakly supervised histology–transcriptomic cancer survival prediction.

<p align="center">
  <img src="assets/framework.jpg" width="100%" alt="PSCT-MIL Framework Overview"/>
</p>

## Highlights

- **Signed KEGG-Masked Pathway Context Encoding**: Aggregates member genes into 186 MSigDB KEGG pathways via a learnable signed masked linear projection, preserving opposing up- and down-regulated gene effects.
- **Pathway-Conditioned Prototype Adaptation (PPA)** & **Sparse Prototype Prior Generation (SPPG)**: Adapts shared morphological base anchors via bounded residuals and predicts an explicit sparse prototype prior with exact zeros via `sparsemax`.
- **Sparse Relaxed Transport Alignment (SRTA)**: Aligns WSI patches with patient-conditioned anchors through damped proximal dual updates and a calibrated slide-level dustbin, softly reconciling molecular expectation with observed morphology.
- **Transport-Induced Adaptive Directed Prototype Graph (TIADPG)**: Derives an asymmetric patient-specific prototype graph directly from the transport plan for directed message passing, mass- and flow-aware survival attention, and traceable prototype deletion effects.
- **Strict Zero-Leakage Evaluation**: Enforces patient-level five-fold cross-validation (`--strict-patient-split`), excludes TCGA normal-tissue samples (codes `10–19`), computes gene standardization and Kaplan–Meier cutoffs strictly on each training fold, and evaluates full slides at test time.

---

## Five-Cohort TCGA Benchmark Summary

Mean ± standard deviation of 5-fold held-out test C-index using frozen `UNI2-h` (1,536-d) patch features:

| Method | Modality | BLCA | BRCA | LUAD | UCEC | GBMLGG | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SNN | T | 0.565 ± 0.035 | 0.609 ± 0.103 | 0.593 ± 0.041 | 0.610 ± 0.085 | 0.856 ± 0.024 | 0.646 |
| SNNTrans | T | 0.566 ± 0.025 | 0.580 ± 0.039 | 0.577 ± 0.086 | 0.679 ± 0.057 | 0.853 ± 0.020 | 0.651 |
| CLAM | P | 0.559 ± 0.054 | 0.630 ± 0.064 | <u>0.618 ± 0.023</u> | 0.672 ± 0.077 | 0.840 ± 0.032 | 0.664 |
| DTFD-MIL | P | 0.567 ± 0.064 | 0.622 ± 0.068 | 0.617 ± 0.024 | 0.677 ± 0.085 | 0.836 ± 0.033 | 0.664 |
| PTCMIL | P | 0.580 ± 0.074 | 0.610 ± 0.092 | 0.589 ± 0.047 | 0.673 ± 0.082 | 0.824 ± 0.030 | 0.655 |
| MCAT | P + T | 0.586 ± 0.040 | 0.673 ± 0.072 | 0.586 ± 0.059 | <u>0.710 ± 0.079</u> | 0.869 ± 0.023 | <u>0.685</u> |
| ProSurv | P + T | 0.577 ± 0.037 | <u>0.709 ± 0.062</u> | 0.597 ± 0.069 | 0.656 ± 0.052 | 0.866 ± 0.040 | 0.681 |
| CIMA | P + T | <u>0.592 ± 0.053</u> | 0.635 ± 0.079 | 0.602 ± 0.034 | 0.701 ± 0.068 | 0.870 ± 0.027 | 0.680 |
| MDCS-MoAME | P + T | 0.570 ± 0.051 | 0.636 ± 0.141 | 0.578 ± 0.062 | 0.703 ± 0.041 | **0.874 ± 0.019** | 0.672 |
| **PSCT-MIL (Ours)** | **P + T** | **0.616 ± 0.068** | **0.715 ± 0.073** | **0.619 ± 0.056** | **0.713 ± 0.083** | <u>0.873 ± 0.021</u> | **0.707** |

---

## Repository Structure

```text
PSCT-MIL/
├── assets/
│   └── framework.jpg                 # Architecture overview (Figure 1)
├── configs/
│   └── cohorts.json                  # Validated per-cohort CLI hyperparameters
├── psct_mil/
│   ├── __init__.py
│   ├── model.py                      # PSCTMILSurvival, PPA, SPPG, SRTA, TIADPG, multi-loss objective
│   ├── survival_data.py              # Zero-leakage data loading, TCGA normal guard, C-index
│   ├── train.py                      # 5-fold CV training, EMA, IPCW td-AUC, KM statistics
│   ├── run_paper_experiments.py      # Full ablation suite (Tables 3-6, Figs. 2, 3, 6)
│   └── visualize_psct_transport.py   # Spatial prototype heatmaps & high-assignment patch export
├── scripts/
│   ├── run_cohort.py                 # Unified single-cohort launcher (train / ablations)
│   └── run_all_cohorts.sh            # Sequential 5-cohort benchmark script
├── tests/
│   └── test_smoke.py                 # Self-contained synthetic smoke test
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

```bash
conda create -n psct-mil python=3.10 -y
conda activate psct-mil
pip install -r requirements.txt
```

Run the synthetic tests for model training, checkpoint protection and visualization.

```bash
python tests/test_smoke.py
```

---

## Data Preparation

Organize preprocessed patch features (extracted from 20× `256×256` WSI patches using frozen `UNI2-h` into `.h5` files with datasets `features` `[N, 1536]` and `coords` `[N, 2]`), patient-level five-fold split CSVs, survival records, transcriptomic matrices, and the binary KEGG pathway–gene matrix (`186 × Q`) as follows:

```text
data/
├── TCGA/
│   └── <COHORT>/uni2_h/<slide_id>.h5
├── splits/
│   └── <COHORT>/fold_{1..5}.csv      # columns: train, val, test (patient-disjoint)
├── clinical/
│   └── <COHORT>.csv                  # columns: slide_id, case_id, survival_days, censorship (0=event, 1=censored; or event 0/1)
└── gene/
    ├── <COHORT>.csv                  # genes x samples expression matrix (TCGA normal codes 10-19 auto-excluded)
    └── kegg_pathway_gene_map.csv     # 186 KEGG pathways x genes binary membership matrix
```

TCGA WSIs, RNA-seq expression profiles, and survival records are publicly available via the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/). KEGG gene sets are obtained from [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/).

---

## Training & Evaluation

### Train a single cohort (5-fold zero-leakage CV)

```bash
python scripts/run_cohort.py --cohort BRCA --mode train --data-root data --output-root runs --device-ids 0
```

Supported `--cohort` values: `BLCA`, `BRCA`, `LUAD`, `UCEC`, `GBMLGG` (hyperparameters automatically loaded from `configs/cohorts.json`).

### Keep earlier runs

The first training run creates `runs/BRCA`. If that directory already exists, even when empty, a fresh run creates the next available subdirectory, such as `runs/BRCA/run_001` or `runs/BRCA/run_002`. All folds, checkpoints, normalization files and reports for that invocation stay together. Ablation runs follow the same rule under `runs/BRCA/paper_experiments`. The deprecated `--overwrite` flag also starts a separate run.

The program prints the actual output directory. Use that path as `--checkpoint-dir` for visualization. To reuse a specific run, pass its directory explicitly and keep the same data, patient splits and model settings.

```bash
python scripts/run_cohort.py --cohort BRCA --mode train --resume --output-dir runs/BRCA/run_001
```

With `--resume`, training evaluates saved fold models and trains missing folds. It updates reports in the selected directory. Ablations reuse completed experiment and fold entries. Run only one process at a time when resuming a given directory.

### Run all five TCGA cohorts

```bash
bash scripts/run_all_cohorts.sh data runs 0
```

### Run full ablation & sensitivity suite (Tables 3–6, Figs. 2, 3, 6)

```bash
python scripts/run_cohort.py --cohort BRCA --mode ablations --data-root data --output-root runs --device-ids 0
```

### Spatial prototype visualization

```bash
python psct_mil/visualize_psct_transport.py \
  --checkpoint-dir runs/GBMLGG \
  --fold 5 \
  --split test \
  --feat-dir data/TCGA/GBMLGG/uni2_h \
  --h5-dir data/TCGA/GBMLGG/uni2_h \
  --wsi-dir data/WSI/GBMLGG \
  --csv-dir data/splits/GBMLGG \
  --survival-csv data/clinical/GBMLGG.csv \
  --gene-expression data/gene/GBMLGG.csv \
  --pathway-map data/gene/kegg_pathway_gene_map.csv \
  --output-dir runs/GBMLGG/visualizations
```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{qiu2026psctmil,
  title={From Pathways to Phenotypes: Sparse Conditional Transport for Multimodal Cancer Survival Prediction},
  author={Qiu, Xuemei and Fan, Dawei and Wei, Lifang},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
