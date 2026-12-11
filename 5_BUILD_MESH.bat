@echo off
title V3R - build textured mesh
cd /d "%~dp0"
set PY=%~dp0.venv-v3r\Scripts\python.exe
if not exist "%PY%" (
    echo [X] Run 1_SETUP.bat first.
    pause & exit /b 1
)
set RUN=%~1
if "%RUN%"=="" (
    for /f "delims=" %%d in ('dir /b /ad /o-n "runs\run_*" 2^>nul') do if not defined RUN set RUN=runs\%%d
)
if "%RUN%"=="" (
    echo [X] No run found. Map a video with the Solv3R engine first.
    pause & exit /b 1
)
echo Building the textured 3D mesh of %RUN% ...
"%PY%" -m mesher "%RUN%"
if errorlevel 1 (
    echo.
    echo [X] Mesh failed - see the message above.
    pause & exit /b 1
)
echo.
echo [OK] Mesh saved in %RUN%\mesh  (open the run in Blender to see it)
start "" "%RUN%\mesh\preview.png"
pause
