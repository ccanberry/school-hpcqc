#!/bin/bash
# Qiskit for `hpcqc replay`, in its own environment outside the project folder.
set -euo pipefail
V=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}/replay; UV=${UV:-uv}
$UV venv -q --python 3.11 "$V"
$UV pip install -q --python "$V/bin/python" "qiskit==2.6.3" "qiskit-aer==0.18.4" scipy
"$V/bin/python" -c "import qiskit, qiskit_aer; print('replay ready: qiskit', qiskit.__version__)"
