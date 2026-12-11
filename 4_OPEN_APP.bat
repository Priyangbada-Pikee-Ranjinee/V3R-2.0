@echo off
cd /d "%~dp0"
if not exist "%~dp0.venv-v3r\Scripts\pythonw.exe" (
    echo [X] Run 1_SETUP.bat first.
    pause & exit /b 1
)
start "" "%~dp0.venv-v3r\Scripts\pythonw.exe" -m app
