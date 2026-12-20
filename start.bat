@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" main.py --mode screen --timeout 0.5 --width 640 --height 480 --fps 15
) else (
    start "" pythonw.exe main.py --mode screen --timeout 0.5 --width 640 --height 480 --fps 15
)
exit