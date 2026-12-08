#!/bin/bash
# EVQE adapter: QUEASARS (DLR) from PyPI, in its own venv outside the NTFS mount, linked as adapters/evqe/.venv.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
V=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}/evqe
UV=${UV:-uv}
$UV venv -q --python 3.11 "$V"
$UV pip install -q --python "$V/bin/python" "queasars==0.3.3"
$UV pip uninstall -q --python "$V/bin/python" qiskit-aer || true      # replaced by the GPU build (same module)
$UV pip install -q --python "$V/bin/python" "qiskit-aer-gpu==0.18.4"
ln -sfn "$V" "$HERE/.venv"
"$HERE/.venv/bin/python" -c "import queasars, qiskit; print('evqe adapter ready: qiskit', qiskit.__version__)"
