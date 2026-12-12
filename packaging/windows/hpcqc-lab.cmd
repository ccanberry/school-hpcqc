@echo off
rem hpcqc lab launcher: starts the GUI server and opens it in the browser.
rem Experiments and configs live in %USERPROFILE%\hpcqc-lab (kept on uninstall). Close this window to stop the
rem server; experiments that are running keep running and the next start re-attaches to them.
setlocal
set "APP=%~dp0"
set "PYTHONUTF8=1"
if not defined HPCQC_ROOT set "HPCQC_ROOT=%USERPROFILE%\hpcqc-lab"
if not exist "%HPCQC_ROOT%" mkdir "%HPCQC_ROOT%"
rem default configs, estimator data and bibliography: copied when missing or newer (your edits are kept)
xcopy "%APP%data\*" "%HPCQC_ROOT%\" /E /I /Q /Y /D >nul 2>&1
title hpcqc lab  -  server log (close to stop the server; running experiments continue)
echo hpcqc lab  -  data folder: %HPCQC_ROOT%
"%APP%venv\Scripts\hpcqc.exe" gui --open %*
if errorlevel 1 pause
