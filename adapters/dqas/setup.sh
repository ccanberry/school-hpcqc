#!/bin/bash
# DQAS adapter: tensorcircuit-ng (Zhang's library, maintained fork) + TensorFlow CPU, own venv.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
V=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}/dqas
UV=${UV:-uv}
$UV venv -q --python 3.11 "$V"
$UV pip install -q --python "$V/bin/python" "tensorcircuit-ng==1.11.0" "tensorflow[and-cuda]==2.22.0"   # GPU build (CPU if none)
ln -sfn "$V" "$HERE/.venv"
"$HERE/.venv/bin/python" -c "import tensorcircuit as tc; print('dqas adapter ready: tensorcircuit', tc.__version__)"
