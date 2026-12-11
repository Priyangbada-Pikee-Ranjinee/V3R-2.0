@echo off
title V3R setup
cd /d "%~dp0"
echo ============================================
echo  V3R setup - takes 15-30 minutes, keep this window open
echo ============================================
py -3.11 --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo [X] Python 3.11 not found.
    echo     Install it from https://www.python.org/downloads/release/python-3119/
    echo     and tick "Add python.exe to PATH". Then double-click this file again.
    pause & exit /b 1
)
git --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo [X] Git not found. Install it from https://git-scm.com/download/win
    echo     with the default options. Then double-click this file again.
    pause & exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1"
if errorlevel 1 (
    echo.
    echo [X] Setup failed. Copy the red text above and send it to Claude.
    pause & exit /b 1
)
echo.
echo [OK] Setup finished. Next: drag a drone video onto 2_SPEED_TEST.bat
pause
