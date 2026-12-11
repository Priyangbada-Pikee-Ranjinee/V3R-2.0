# V3R + V3RSEMG: how the two projects connect

V3R is the live rescue app: drone video → Solv3R 3D → YOLO detections placed in 3D → Blender.
V3RSEMG is the research pipeline: Solv3R points → meshing methods (M1–M4, TSDF) → benchmarks.
They now share one data format, so each side can use the other's output.

## 1. What V3R saves for V3RSEMG

Every run with the Solv3R engine writes `runs/run_*/bundle/`:

| File | Content |
|---|---|
| `00000.npz`, `00001.npz`, ... | `color` (h,w,3) uint8, `depth` (h,w) z-depth, `extrinsic` (4,4) camera-to-world, `K` (3,3), `conf` (h,w), plus `frame_index`, `t_s`, `keyframe` (full-res JPEG path) |
| `level.json` | the Sim(3) from the bundle's frame to V3R's level frame (z up, ground at 0, metres when the flight height is known) |

These are exactly the keys `v3rsemg.bundle.load_bundle()` reads, so in V3RSEMG:

```python
from v3rsemg.bundle import load_bundle
frames = load_bundle(r"E:\...\V3R\runs\run_20261211_120000\bundle")
# run M2 / M3 / M4 / TSDF on frames exactly as on a Solv3R cache
```

Cameras and depth are already in one consistent frame (Solv3R streams in the frame of frame 0;
V3R's window alignment is identity for Solv3R).

## 2. What V3R took from V3RSEMG

`mesher/` is V3RSEMG's TSDF + full-resolution texture projection (`tsdf_fusion.py`,
`texture_project.py`), adapted:

1. **TSDF backend:** Open3D's legacy `ScalableTSDFVolume` returned **0 triangles** in Open3D 0.20
   for a plain plane and for V3RSEMG's own `fuse_tsdf` on a V3R bundle. `mesher` uses the tensor
   `VoxelBlockGrid` instead (CPU). If your Kaggle numbers came from a different Open3D version,
   pin it in `requirements.txt`.
2. **Full-res intrinsics:** scaled per axis from the Solv3R stretch grid (exact), instead of
   assuming the principal point is the image centre.
3. **Speed:** the best-view projection is vectorised over faces (no per-face Python loop).
4. **Alignment with detections:** the mesh is moved by `level.json`, so V3R's rescue pins sit on it.

## 3. A bug found in V3RSEMG while reading the code

`v3rsemg/texture.py`, `StreamTex.update()` uses `ext[:3,:3]` and `ext[:3,3]` as a
**world-to-camera** transform, but M4/M2/M3 pass `fr["extrinsic"]`, which `bundle.py` saves as
**camera-to-world** (`res.c2w`). The projected colours therefore come from the wrong pixels,
which may explain part of the low held-out PSNR (≈18 dB). Fix: invert first,
`w2c = np.linalg.inv(ext); R, t = w2c[:3,:3], w2c[:3,3]` (as `texture_project.py` already does).
`StreamTex.heldout()` and `render_view()` have the same issue.

## 4. Commands

```bat
5_BUILD_MESH.bat                         :: mesh the newest run (or drag a run folder onto it)
.venv-v3r\Scripts\python -m mesher runs\run_YYYYMMDD_HHMMSS --faces 300000 --voxel-ratio 0.005
.venv-v3r\Scripts\python -m recon_server --selftest video.mp4 --backend solv3r --device directml
```
