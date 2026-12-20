#!/bin/bash
# Conditional-GQE (GQCO) adapter: official repository at a pinned commit, its own venv with the authors' pinned
# requirements (torch 2.1.0 cu118, qiskit 1.2.0, cuda-quantum 0.8.0, lightning 2.3.3, torch_geometric 2.5.3, ...),
# without the notebook-only packages. The pretrained model must be downloaded by hand (see README).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}
SRC=$ROOT/vendor/gqco
COMMIT=a9508c3f38d72ee8de50bc1f64bdee639e160adc
UV=${UV:-uv}
[ -d "$SRC" ] || git clone -q https://github.com/shunyaist/generative-quantum-combinatorial-optimization.git "$SRC"
git -C "$SRC" checkout -q "$COMMIT"
V=$ROOT/gqco_cond
if [ ! -x "$V/bin/python" ]; then
  $UV venv -q --python 3.11 "$V"
  $UV pip install -q --python "$V/bin/python" "torch==2.1.0" --index-url https://download.pytorch.org/whl/cu118
  $UV pip install -q --python "$V/bin/python" "torch==2.1.0" wandb==0.17.4 "numpy>1.24,<2" pandas==2.2.2 tqdm==4.66.4 \
    seaborn==0.13.2 qiskit==1.2.0 ml-collections==0.1.1 transformers==4.42.1 cuda-quantum==0.8.0 pylatexenc==2.10 \
    numba==0.60.0 pyarrow==16.1.0 lightning==2.3.3 torch_geometric==2.5.3 ipython \
    --extra-index-url https://download.pytorch.org/whl/cu118 --index-strategy unsafe-best-match
fi
ln -sfn "$V" "$HERE/.venv"
[ -f "$SRC/model/model.ckpt" ] || echo "NOTE: download model.ckpt from https://zenodo.org/records/15858977 into $SRC/model/"
echo "conditional_gqe adapter ready"
