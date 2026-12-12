#!/usr/bin/env bash
# Browser end-to-end tests of the GUI (tests/e2e): Playwright in its own venv, screenshots in tests/e2e/artifacts.
# Usage: scripts/e2e.sh [pytest args]     (first run: sets up ~/.venvs/hpcqc-e2e and the browser)
set -euo pipefail
cd "$(dirname "$0")/.."
E2E=${HPCQC_E2E_VENV:-$HOME/.venvs/hpcqc-e2e}
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
if [ ! -x "$E2E/bin/python" ]; then
  "$UV" venv "$E2E" --python 3.11 -q
  VIRTUAL_ENV="$E2E" "$UV" pip install -q playwright pytest pillow
  "$E2E/bin/playwright" install chromium-headless-shell
fi
# WSL/Ubuntu without the browser's system libraries: unpack them locally (no sudo)
LIBS=$HOME/.local/share/hpcqc-e2e/root/usr/lib/x86_64-linux-gnu
SHELL_BIN=$(ls -d "$HOME"/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell 2>/dev/null | tail -1 || true)
if [ -n "$SHELL_BIN" ] && ldd "$SHELL_BIN" | grep -q "not found" && [ ! -d "$LIBS" ]; then
  mkdir -p "$HOME/.local/share/hpcqc-e2e/debs" && (cd "$HOME/.local/share/hpcqc-e2e/debs" && apt-get download libnss3 libnspr4 libasound2)
  for d in "$HOME"/.local/share/hpcqc-e2e/debs/*.deb; do dpkg -x "$d" "$HOME/.local/share/hpcqc-e2e/root"; done
fi
[ -d "$LIBS" ] && export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HPCQC_PY=${HPCQC_PY:-$HOME/.venvs/hpcqc/bin/python}
mkdir -p tests/e2e/artifacts
"$E2E/bin/pytest" -p no:cacheprovider -o addopts="" -q tests/e2e "$@"
echo "screenshots: tests/e2e/artifacts/<test>/report.html"
