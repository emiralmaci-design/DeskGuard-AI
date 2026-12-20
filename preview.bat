@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" main.py --mode screen --timeout 0.5 --preview
) else (
    start "" python.exe main.py --mode screen --timeout 0.5 --preview
)
exit