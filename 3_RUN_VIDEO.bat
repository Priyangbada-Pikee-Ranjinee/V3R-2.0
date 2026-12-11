@echo off
title V3R - find people in a drone video
cd /d "%~dp0"
if "%~1"=="" (
    echo Drag a drone video onto this .bat file.
    pause & exit /b 1
)
set PY=%~dp0.venv-v3r\Scripts\python.exe
if not exist "%PY%" (
    echo [X] Run 1_SETUP.bat first.
    pause & exit /b 1
)
set DEVICE=directml
set /p DEVICE=Deja View device - directml or cpu (Enter = directml): 
set ALT=0
set /p ALT=Drone height above ground in metres (Enter = unknown): 
echo.
echo Processing... press Ctrl+C to stop early (results so far are kept).
"%PY%" -m worker run --source "%~1" --detector models\yolo_rescue.onnx --set window_frames=4 --set dvlt_image_size=336 --set dvlt_steps=6 --set keyframe_interval_s=1.5 --set dvlt_device=%DEVICE% --set flight_altitude_m=%ALT% --set debug_artifacts=on > last_run_messages.txt
for /f "delims=" %%d in ('dir /b /ad /o-d runs') do (
    echo.
    echo [OK] Finished. Opening runs\%%d  - start with report.md and targets\targets.csv
    start "" "runs\%%d"
    goto :done
)
:done
pause
