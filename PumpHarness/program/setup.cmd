@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
.venv\Scripts\python.exe -X utf8 check.py || goto fail
echo Ready.
pause
exit /b 0
:fail
echo Installation failed. Check the messages above.
pause
exit /b 1
