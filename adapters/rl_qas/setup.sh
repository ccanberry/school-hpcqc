#!/bin/bash
# RL-QAS adapter: official repository at a pinned commit + shared RL venv (CUDA torch, qulacs, scipy, cma).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}
SRC=$ROOT/vendor/rl_qas
COMMIT=75346f2f4ab4961337a2a729fdf8a8d723bfe2df
UV=${UV:-uv}
[ -d "$SRC" ] || git clone -q https://github.com/mostaszewski314/RL_for_optimization_of_VQE_circuit_architectures.git "$SRC"
git -C "$SRC" checkout -q "$COMMIT"
V=$ROOT/rlqas
if [ ! -x "$V/bin/python" ]; then
  $UV venv -q --python 3.11 "$V"
  $UV pip install -q --python "$V/bin/python" "torch==2.15.0"      # PyPI Linux wheel = CUDA build (runs on CPU too)
  $UV pip install -q --python "$V/bin/python" qulacs "scipy<1.16" numpy matplotlib cma   # scipy<1.16: Fortran COBYLA (the official codes were written for it)
fi
ln -sfn "$V" "$HERE/.venv"
echo "rl_qas adapter ready"
