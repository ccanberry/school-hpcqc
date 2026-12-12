#!/bin/bash
# Rung R8 (exact GF(p2) DLA closure with GPU GEMMs, src/hpcqc/dla/gpu.py) on one A100 80 GB. Not submitted by the
# harness: the author submits it. Example usage:
#   sbatch scripts/slurm/r8_gpu_dla.sbatch                                   # default CASES below
#   CASES="maxcut:8:1090 maxcut:8:1091" BUDGET=70 sbatch scripts/slurm/r8_gpu_dla.sbatch
# Projection (FINDINGS 2.6): weighted MaxCut-8 QAOA, dim <= 32 766, basis 4 GiB (float32, spin-flip blocks);
# measured on the RTX 4070 Laptop as case G of reports/generated/bench/r8_gpu_dla.txt. An A100 has about 30x the
# FP64 GEMM rate of the laptop GPU (9.7 TFLOPS, 19.5 with FP64 tensor cores). MaxCut-9 needs dim <= 131 070 rows of
# 131 072 columns: 64 GiB in float32, which fits only with BUDGET >= 75 (no room for a second draw in parallel).
# Out of reach for any dense method: TSP-7 feasible (d = 720, two blocks of 360: up to 259 199 rows of 259 200
# columns, about 250 GB in float32).
# One draw/prime per line of output; run a second draw (DRAWS=1) or prime (PRIMES=2097097) to validate (spec 8.1).
#SBATCH --job-name=hpcqc-r8
#SBATCH --partition=PARTITION_NAME
#SBATCH --account=ACCOUNT_NAME
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
CASES=${CASES:-"maxcut:8:1090 maxcut:8:1091"}
BUDGET=${BUDGET:-70}
CAP=${CAP:-36000}
DRAWS=${DRAWS:-0,1}
PRIMES=${PRIMES:-2097133}
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/hpcqc}
mkdir -p logs reports/generated/bench
cd "${SLURM_SUBMIT_DIR:-.}"
nvidia-smi
# shellcheck disable=SC2086
uv run --no-sync python scripts/bench/r8_gpu_dla.py $CASES --bound --budget "$BUDGET" --cap "$CAP" --mode fp64 \
    --draws "$DRAWS" --primes "$PRIMES" | tee "reports/generated/bench/r8_gpu_dla_a100_${SLURM_JOB_ID:-local}.txt"
