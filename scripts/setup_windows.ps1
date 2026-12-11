# V3R worker environment for Windows + AMD RX 5700 XT (DirectML). Run from the repository root:
#
#     powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#
# Creates two virtual environments:
#   .venv-v3r     runtime: ONNX Runtime DirectML (YOLO) + torch-directml (Solv3R / Deja View) + Open3D (mesh)
#   .venv-export  one-off:  Ultralytics + CPU torch, only to export the YOLO model to ONNX
# They are separate because Ultralytics would upgrade torch past 2.4.1, which torch-directml needs.
# Requires: Python 3.11 (py launcher), Git, an up-to-date AMD Adrenalin driver (DirectX 12).

param(
    [switch]$SkipExport,
    [string]$PythonLauncher = "py",
    [string]$PythonVersion = "-3.11"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Step($text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }

Step "1/5 Runtime environment .venv-v3r (Python 3.11)"
& $PythonLauncher $PythonVersion -m venv .venv-v3r
$Py = Join-Path $Root ".venv-v3r\Scripts\python.exe"
& $Py -m pip install --upgrade pip wheel

Step "2/5 torch-directml (pins torch 2.4.1) for Deja View on the RX 5700 XT"
& $Py -m pip install "torch-directml==0.2.5.dev240914" "torchvision==0.19.1"

Step "3/5 ONNX Runtime DirectML + OpenCV for YOLO and video"
& $Py -m pip install onnxruntime-directml "opencv-python<5" numpy

Step "4/5 Deja View (nv-tlabs/dvlt) without its torch==2.5.1 pin, then its inference dependencies"
& $Py -m pip install --no-deps "git+https://github.com/nv-tlabs/dvlt.git"
& $Py -m pip install "accelerate==1.8.1" "hydra-core==1.3.2" "omegaconf==2.3.0" "open3d==0.19.0" `
    huggingface-hub safetensors h5py Pillow pydantic scipy tqdm rich matplotlib plotly requests

Step "4b/5 Solv3R (ubc-vision/solv3r) without its torch>=2.5 pin (runs on torch-directml's 2.4.1)"
& $Py -m pip install --no-deps "git+https://github.com/ubc-vision/solv3r.git"
& $Py -c "import solv3r, open3d; print('SOLV3R OK', open3d.__version__)"

Step "Check: GPU providers"
& $Py -c "import torch, torch_directml, onnxruntime as ort; print('torch', torch.__version__); print('DirectML GPU:', torch_directml.device_name(0)); print('ORT providers:', ort.get_available_providers())"

if (-not $SkipExport) {
    Step "5/5 Export the YOLO rescue detector to ONNX (separate .venv-export)"
    & $PythonLauncher $PythonVersion -m venv .venv-export
    $Ex = Join-Path $Root ".venv-export\Scripts\python.exe"
    & $Ex -m pip install --upgrade pip
    & $Ex -m pip install ultralytics onnx onnxslim
    & $Ex scripts\export_detector.py --out models
}

Write-Host "`nDone. In Blender: Edit > Preferences > Add-ons > V3R and set" -ForegroundColor Green
Write-Host "  Worker Python  = $Py"
Write-Host "  V3R Repository = $Root"
Write-Host "  Detector Model = $Root\models\yolo_rescue.onnx"
Write-Host "Then test Solv3R on your GPU:  $Py -m recon_server --selftest <your_video.mp4>"
