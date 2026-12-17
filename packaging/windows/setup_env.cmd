@echo off
rem hpcqc lab: create the private Python environment at install time (run by the installer, logged to install.log).
rem   setup_env.cmd <app dir> gpu|nogpu
setlocal
set "APP=%~1"
set "LOG=%APP%\install.log"
set "UV=%APP%\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%APP%\python"
set "UV_CACHE_DIR=%APP%\uv-cache"
set "UV_LINK_MODE=copy"
set "PYTHONUTF8=1"
echo === hpcqc lab environment setup %DATE% %TIME% > "%LOG%"
rem only-managed: uv's own CPython (kept in {app}\python), never a system or Microsoft Store Python
rem --clear: an upgrade replaces the environment of the old version
"%UV%" venv "%APP%\venv" --clear --python 3.11 --python-preference only-managed --seed >> "%LOG%" 2>&1 || exit /b 11
for %%W in ("%APP%\wheels\hpcqc-*.whl") do set "WHEEL=%%~fW"
"%UV%" pip install --python "%APP%\venv\Scripts\python.exe" -r "%APP%\requirements.txt" "%WHEEL%" >> "%LOG%" 2>&1 || exit /b 12
if /I "%~2"=="gpu" (
  echo === optional GPU engine (CuPy, CUDA 12) >> "%LOG%"
  "%UV%" pip install --python "%APP%\venv\Scripts\python.exe" "cupy-cuda12x>=13.3" >> "%LOG%" 2>&1 || echo GPU support could not be installed: the CPU engine is used >> "%LOG%"
)
"%APP%\venv\Scripts\python.exe" -c "import hpcqc, pennylane, numpy; print('hpcqc', hpcqc.__version__, 'ok')" >> "%LOG%" 2>&1 || exit /b 13
"%UV%" cache clean >> "%LOG%" 2>&1
echo === done >> "%LOG%"
exit /b 0
