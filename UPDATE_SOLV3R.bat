@echo off
title V3R - add Solv3R and the mesher
cd /d "%~dp0"
set PY=%~dp0.venv-v3r\Scripts\python.exe
if not exist "%PY%" (
    echo [X] Run 1_SETUP.bat first.
    pause & exit /b 1
)
echo Installing Solv3R (the new 3D engine) and checking Open3D (the mesher) ...
"%PY%" -m pip install --no-deps "git+https://github.com/ubc-vision/solv3r.git"
if errorlevel 1 (
    echo.
    echo [X] Download failed. Check your internet and double-click this file again.
    pause & exit /b 1
)
"%PY%" -m pip install "open3d==0.19.0" huggingface-hub safetensors
"%PY%" -c "import solv3r, open3d; print('SOLV3R OK  open3d', open3d.__version__)"
if errorlevel 1 (
    echo.
    echo [X] Check failed. Copy the red text above and send it to Claude.
    pause & exit /b 1
)
echo.
echo [OK] Done. Next: drag a drone video onto 2_SPEED_TEST.bat
pause
