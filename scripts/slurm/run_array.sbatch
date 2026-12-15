#!/bin/bash
# Run one YAML config as a SLURM array: task i of N executes `hpcqc run CFG --shard i/N --resume`.
# Usage:  sbatch --array=0-19 scripts/slurm/run_array.sbatch configs/probe/p1.yaml
# Edit the variables below for the TUM cluster (partition / account / time limit / GPU).
#SBATCH --job-name=hpcqc
#SBATCH --partition=PARTITION_NAME
#SBATCH --account=ACCOUNT_NAME
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%A_%a.out
## For lightning.gpu runs (>= 16-qubit penalty TSP) also request a GPU:
##SBATCH --gres=gpu:1
set -euo pipefail
CFG=${1:?usage: sbatch --array=0-(N-1) run_array.sbatch CONFIG.yaml}
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}
export HPCQC_THREADS=${HPCQC_THREADS:-1}        # single-thread BLAS is fastest for the exact DLA
export HPCQC_CACHE=${HPCQC_CACHE:-$HOME/.cache/hpcqc}
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/hpcqc}
mkdir -p logs
cd "${SLURM_SUBMIT_DIR:-.}"
uv run --no-sync hpcqc run "$CFG" --shard "$I/$N" --resume --jobs 1
