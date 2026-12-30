@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -X utf8 launch.py monitor %*
) else (
  py -3.11 -X utf8 launch.py monitor %*
)
if errorlevel 1 pause
