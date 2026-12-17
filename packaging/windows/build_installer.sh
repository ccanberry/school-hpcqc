#!/usr/bin/env bash
# Build the Windows installer of hpcqc lab from WSL (or Git Bash): dist/hpcqc-lab-setup-<version>.exe
#   packaging/windows/build_installer.sh            needs: uv, python3 with Pillow (icon), Inno Setup 6 (ISCC.exe)
# Steps: wheel (uv build) -> pinned requirements (uv export) -> uv.exe for Windows (cached) -> data (configs,
# estimator data, bibliography) -> icon -> ISCC. Everything is staged in packaging/windows/stage (gitignored).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
STAGE="$HERE/stage"
CACHE="$HERE/.cache"
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
ISCC=${ISCC:-"/mnt/c/Program Files (x86)/Inno Setup 6/ISCC.exe"}
UV_WIN_URL=${UV_WIN_URL:-https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip}
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$REPO/pyproject.toml" | head -1)
echo "hpcqc lab $VERSION"

rm -rf "$STAGE" && mkdir -p "$STAGE/wheels" "$STAGE/data" "$CACHE"

echo "- wheel"
(cd "$REPO" && "$UV" build --wheel --out-dir "$STAGE/wheels" -q)
python3 - "$STAGE/wheels" <<'EOF'
import sys, zipfile, glob
whl = glob.glob(sys.argv[1] + "/hpcqc-*.whl")[0]
names = zipfile.ZipFile(whl).namelist()
need = ["hpcqc/gui/static/index.html", "hpcqc/gui/static/app.js", "hpcqc/gui/static/builder.js", "hpcqc/gui/static/explorer.js", "hpcqc/gui/static/math.js", "hpcqc/gui/jobwrap.py"]
missing = [n for n in need if n not in names]
assert not missing, f"wheel lacks {missing}"
print("  ", whl.split("/")[-1], len(names), "files")
EOF

echo "- requirements (from uv.lock)"
(cd "$REPO" && "$UV" export --frozen --no-dev --no-emit-project --no-hashes -q -o "$STAGE/requirements.txt")
grep -c "==" "$STAGE/requirements.txt" | sed 's/^/   pinned packages: /'

echo "- uv.exe"
if [ ! -f "$CACHE/uv.exe" ]; then
  curl -fsSL "$UV_WIN_URL" -o "$CACHE/uv-win.zip"
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('uv.exe'))" "$CACHE/uv-win.zip" "$CACHE/uv.exe"
fi
cp "$CACHE/uv.exe" "$STAGE/uv.exe"

echo "- data"
mkdir -p "$STAGE/data/reports/generated" "$STAGE/data/data"
cp -r "$REPO/configs" "$STAGE/data/configs"
rm -rf "$STAGE/data/configs/gui"/* 2>/dev/null || true       # the author's GUI scratch configs stay out
cp "$REPO"/reports/generated/*.json "$STAGE/data/reports/generated/"
cp -r "$REPO/data/instances" "$STAGE/data/data/instances" 2>/dev/null || true
for bib in "$REPO/../turkish/bibliography.bib" "$REPO/../english/bibliography.bib"; do
  if [ -f "$bib" ]; then cp "$bib" "$STAGE/data/data/bibliography.bib"; break; fi
done

echo "- icon and notes"
python3 "$HERE/make_icon.py" "$STAGE/hpcqc.ico"
sed "s/@VERSION@/$VERSION/" "$HERE/INSTALL_NOTES.txt" | sed 's/$/\r/' > "$STAGE/INSTALL_NOTES.txt"

echo "- Inno Setup"
if [ ! -f "$ISCC" ]; then echo "ISCC.exe not found ($ISCC): install Inno Setup 6 or set ISCC=" >&2; exit 1; fi
WIN_ISS=$(wslpath -w "$HERE/hpcqc-lab.iss" 2>/dev/null || echo "$HERE/hpcqc-lab.iss")
"$ISCC" /Q "/DAppVersion=$VERSION" "$WIN_ISS"
ls -la "$REPO/dist/hpcqc-lab-setup-$VERSION.exe"
