#!/bin/bash
# CRLQAS adapter: the authors' code from the anonymised repository (zip snapshot, sha256 recorded) + shared RL venv.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ADAPTER_VENV_ROOT:-$HOME/.venvs/hpcqc-adapters}
SRC=$ROOT/vendor/crlqas
SHA=727e64fc942933377fa836ff8de8c278791b011fbdfe1fe772213fae5d72cad2
mkdir -p "$SRC"
if [ ! -d "$SRC/qulacs_noiseless" ]; then
  curl -s -o "$SRC/crlqas.zip" "https://anonymous.4open.science/api/repo/CRLQAS/zip"
  echo "$SHA  $SRC/crlqas.zip" | sha256sum -c - || echo "WARNING: snapshot differs from the recorded one"
  (cd "$SRC" && python3 -c "
import zipfile; z = zipfile.ZipFile('crlqas.zip')
[z.extract(n, '.') for n in z.namelist() if n.startswith('qulacs_noiseless/') and '__pycache__' not in n]")
fi
[ -x "$ROOT/rlqas/bin/python" ] || "$HERE/../rl_qas/setup.sh"
ln -sfn "$ROOT/rlqas" "$HERE/.venv"
echo "crlqas adapter ready"
