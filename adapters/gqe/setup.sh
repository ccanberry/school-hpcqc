#!/bin/bash
# GQE adapter: NVIDIA CUDA-Q Solvers (cu12 build) with the gqe extras, plus an MPI library from PyPI (MPICH),
# in its own venv outside the NTFS mount.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
V=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}/gqe
UV=${UV:-uv}
$UV venv -q --python 3.11 "$V"
$UV pip install -q --python "$V/bin/python" "cudaq-solvers-cu12[gqe]==0.6.0" mpich
ln -sfn "$V" "$HERE/.venv"
"$HERE/.venv/bin/python" -c "import cudaq_solvers, os; print('gqe adapter ready'); os._exit(0)"
