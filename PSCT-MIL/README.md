# PSCT-MIL

Minimal, standalone implementation of **Pathway-induced Sparse Conditional Transport Multiple Instance Learning (PSCT-MIL)** for multimodal survival prediction from pre-extracted WSI patch features and transcriptomic data.

The repository intentionally contains only source code and documentation. Dataset files, fold definitions, extracted features, checkpoints, and experimental outputs are not included.

## Files

```text
PSCT-MIL/
├── train.py          # data loading, five-fold training, evaluation, KM/AUC analysis
├── model.py          # PSCT-MIL model and optimization objectives
├── requirements.txt
├── .gitignore
└── README.md
```

`train.py` is self-contained and does not import code from the original CPDMIL project.

## Installation

Python 3.9 or newer is recommended. Install a PyTorch build compatible with your CUDA version first, then install the remaining packages:

```bash
pip install torch
pip install -r requirements.txt
```

## Input format

- **Patch features**: one `<slide_id>.pt` file per WSI. Each file must contain a tensor of shape `[N, D]`, or a dictionary whose `features` or `data` entry contains that tensor.
- **Fold directory**: `fold_1.csv` to `fold_5.csv`. Each file contains `train`, `val`, and `test` columns of slide IDs.
- **Survival CSV**: contains `slide_id` (or `file_name`), `survival_days` (or `survival_months`), and `censorship`, where `1` denotes censoring and `0` denotes an observed event.
- **Gene-expression matrix**: genes in the first column and patient/sample identifiers in the remaining column headers.
- **Pathway-gene map**: pathways in the first column and gene symbols in the remaining column headers. Entries are pathway membership weights.

TCGA sample identifiers are matched at the case level (for example, `TCGA-XX-YYYY`). Train, validation, and test partitions are checked again at patient level to prevent leakage.

## Training and testing

```bash
python train.py \
  --feat-dir /path/to/pt_features \
  --csv-dir /path/to/five_fold_splits \
  --survival-csv /path/to/survival.csv \
  --gene-expression /path/to/gene_expression.csv \
  --pathway-map /path/to/pathway_gene_map.csv \
  --output-dir runs/COHORT
```

The default command trains and tests folds 1--5, selects checkpoints by validation C-index, exports fold-level predictions and metrics to Excel, computes time-dependent AUC, and creates fold-specific Kaplan--Meier plots. Useful options include:

```bash
python train.py --help
python train.py ... --fold-list 1
python train.py ... --overwrite
python train.py ... --no-test --no-plot-km
```

Input paths can alternatively be supplied through `PSCT_FEAT_DIR`, `PSCT_SPLIT_DIR`, `PSCT_SURVIVAL_CSV`, `PSCT_GENE_EXPRESSION`, `PSCT_PATHWAY_MAP`, and `PSCT_OUTPUT_DIR` environment variables.

## Main defaults

- input dimension: 1024
- hidden dimension: 256
- pathway hidden dimension: 128
- prototypes: 16
- transport iterations: 6
- transport temperature: 0.15
- maximum instances per WSI: 10,000
- optimizer: AdamW, learning rate `5e-5`, weight decay `1e-4`
- survival mini-batch size: 8
- maximum epochs: 50; early-stopping patience: 8

All defaults can be overridden from the command line.

## Outputs

The output directory contains fold checkpoints, pathway normalization metadata, `results.json`, `psct_mil_test_results.xlsx`, and KM plots/statistics when testing is enabled.

