#!/bin/bash
# QuantumNAS adapter: torchquantum (mit-han-lab) cloned at a pinned commit, CUDA torch, own venv.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}
V=$ROOT/quantumnas
SRC=$ROOT/vendor/torchquantum
COMMIT=8dc3255c51477dd4c28892049571df032c77e2ff
UV=${UV:-uv}
[ -d "$SRC" ] || git clone -q https://github.com/mit-han-lab/torchquantum.git "$SRC"
git -C "$SRC" fetch -q origin && git -C "$SRC" checkout -q "$COMMIT"
$UV venv -q --python 3.11 "$V"
$UV pip install -q --python "$V/bin/python" "torch==2.15.0" torchvision   # PyPI Linux wheels = CUDA builds
$UV pip install -q --python "$V/bin/python" -e "$SRC"
ln -sfn "$V" "$HERE/.venv"
"$HERE/.venv/bin/python" -c "import torchquantum, qiskit; print('quantumnas adapter ready: qiskit', qiskit.__version__)"
