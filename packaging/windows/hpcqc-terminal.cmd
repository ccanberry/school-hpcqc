@echo off
rem A terminal with the hpcqc command line ready (hpcqc try / run / results / ...), data folder as working directory.
set "APP=%~dp0"
set "PYTHONUTF8=1"
if not defined HPCQC_ROOT set "HPCQC_ROOT=%USERPROFILE%\hpcqc-lab"
if not exist "%HPCQC_ROOT%" mkdir "%HPCQC_ROOT%"
xcopy "%APP%data\*" "%HPCQC_ROOT%\" /E /I /Q /Y /D >nul 2>&1
cd /d "%HPCQC_ROOT%"
title hpcqc terminal
cmd /k ""%APP%venv\Scripts\activate.bat" && echo hpcqc command line ready - try:  hpcqc --help"
