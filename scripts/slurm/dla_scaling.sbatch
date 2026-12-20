#!/bin/bash
# Probe P2 on a big-memory node: one family per array task.
# Usage:  sbatch --array=0-4 scripts/slurm/dla_scaling.sbatch
# Families: 0 tsp, 1 ring, 2 path, 3 maxcut, 4 molecule. Caps: TIME_CAP seconds and MEM_CAP GB per measurement.
#SBATCH --job-name=hpcqc-dla
#SBATCH --partition=PARTITION_NAME
#SBATCH --account=ACCOUNT_NAME
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
FAMILIES=(tsp ring path maxcut molecule)
FAM=${FAMILIES[${SLURM_ARRAY_TASK_ID:-0}]}
TIME_CAP=${TIME_CAP:-14400}
MEM_CAP=${MEM_CAP:-56}
export HPCQC_THREADS=1
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/hpcqc}
mkdir -p logs
cd "${SLURM_SUBMIT_DIR:-.}"
case $FAM in
  tsp)      SIZES=4,5,6,7 ;;
  ring|path) SIZES=4,6,8,10,12,14,16 ;;
  maxcut)   SIZES=6,8,10 ;;
  molecule) SIZES=2,4,10 ;;
esac
uv run --no-sync hpcqc dla-scaling --family "$FAM" --sizes "$SIZES" --time-cap "$TIME_CAP" --mem-cap "$MEM_CAP" \
    --out results/dla_scaling_a100
