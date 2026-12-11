@echo off
title V3R speed test
cd /d "%~dp0"
if "%~1"=="" (
    echo Drag a video file onto this .bat file to test.
    pause & exit /b 1
)
set PY=%~dp0.venv-v3r\Scripts\python.exe
if not exist "%PY%" (
    echo [X] Run 1_SETUP.bat first.
    pause & exit /b 1
)
echo Testing Solv3R on the GPU, then on the CPU. The first run downloads the model (~0.5 GB).
echo Results are also saved to speed_test_results.txt
echo. > speed_test_results.txt
echo ---- Solv3R GPU (directml) ---- >> speed_test_results.txt
"%PY%" -m recon_server --selftest "%~1" --backend solv3r --device directml --image-size 336 --preset S4 --frames 8 >> speed_test_results.txt 2>&1
echo ---- Solv3R CPU ---- >> speed_test_results.txt
"%PY%" -m recon_server --selftest "%~1" --backend solv3r --device cpu --image-size 336 --preset S4 --frames 8 >> speed_test_results.txt 2>&1
type speed_test_results.txt | findstr /i "selftest error"
echo.
echo second_window_ms = time for 8 frames. Divide by 8 for the time per frame.
echo [OK] Done. Send speed_test_results.txt (or the lines above) to Claude.
start "" notepad speed_test_results.txt
pause
