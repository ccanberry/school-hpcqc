#!/bin/bash
# TensorRL-QAS adapter: official repository at a pinned commit, installed into the shared RL venv (see rl_qas).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}
SRC=$ROOT/vendor/tensorrl_qas
COMMIT=af7173aa0c0e524244786848e84bd32115ebeebd
UV=${UV:-uv}
"$HERE/../rl_qas/setup.sh"                               # shared venv: torch, qulacs, scipy<1.16, cma
[ -d "$SRC" ] || git clone -q https://github.com/Aqasch/TensorRL-QAS.git "$SRC"
git -C "$SRC" checkout -q "$COMMIT"
V=$ROOT/rlqas
# repository requirements (qiskit pinned by the authors) + the warm start's quimb/JAX stack; scipy re-pinned
# because quimb pulls a newer one (SciPy >= 1.16 replaced the Fortran COBYLA the RL environments call)
$UV pip install -q --python "$V/bin/python" "qiskit==2.0.0" quimb more-itertools "jax[cuda13]==0.10.2" "scipy<1.16"
ln -sfn "$V" "$HERE/.venv"
echo "tensorrl_qas adapter ready"
