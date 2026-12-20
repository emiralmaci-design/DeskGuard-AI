@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py --enroll
) else (
    python.exe main.py --enroll
)
pause