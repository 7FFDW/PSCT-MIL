#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:-data}
OUT_ROOT=${2:-runs}
GPU_ID=${3:-0}

for COHORT in BLCA BRCA LUAD UCEC GBMLGG; do
  echo "=== Running PSCT-MIL 5-fold CV on ${COHORT} ==="
  python scripts/run_cohort.py \
    --cohort "${COHORT}" \
    --mode train \
    --data-root "${DATA_ROOT}" \
    --output-root "${OUT_ROOT}" \
    --device-ids "${GPU_ID}"
done
