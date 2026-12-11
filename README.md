# V3R 2.0

**New in 2.0:** Solv3R streaming 3D engine (default; Déjà View still selectable) · textured 3D mesh
after every run (V3RSEMG TSDF + full-resolution colours) with the rescue pins on it · Mesh/Points
switch in Blender · per-frame RGB-D bundle in the V3RSEMG format for benchmarking ·
`5_BUILD_MESH.bat` and `UPDATE_SOLV3R.bat`.

V3R is a Blender 5.2 add-on for search and rescue. It turns live drone video into a 3D map and marks every **human, animal, tree, vehicle and boat** it finds in that map. The rescue team sees coloured pins with a camera snapshot, a sightings count and a "last seen" time.

- **3D reconstruction:** [Solv3R](https://github.com/ubc-vision/solv3r) (default) streams the video frame by frame and returns camera poses, depth maps and dense 3D points in one shared frame. [Déjà View](https://research.nvidia.com/labs/dvl/projects/dvlt/) (nv-tlabs/dvlt) stays selectable.
- **Textured mesh:** after a run, the V3RSEMG method (TSDF fusion → QEM decimation → colours from the full-resolution frames) turns the saved depth maps into a coloured mesh in the same frame as the rescue pins (`mesher/`, `python -m mesher <run>`).
- **Detection:** YOLO (YOLO-World with a rescue vocabulary, or YOLO11 COCO) on ONNX Runtime.
- **Target GPU:** AMD RX 5700 XT on Windows through DirectML. No CUDA is needed. A CPU mode is available for debugging.
- **Blender never freezes:** all heavy work runs in separate processes, and Blender only applies results on a timer.

![Synthetic test flight rendered in Blender 5.2: point cloud, flight path, rescue pins](docs/img/synthetic_run_preview.jpg)

*Synthetic test flight (tests/fakes): reconstructed ground, flight path at 50 m, pins on three people (red) and a dog (orange). Real footage needs the real Deja View model.*

## How it works

```mermaid
flowchart LR
    SRC["Drone video file / live stream"] --> W
    subgraph W["worker process (ONNX Runtime DirectML)"]
        K["keyframes: 1 sharp frame per interval"] --> Y["YOLO: human / animal / tree / vehicle / boat"]
        K --> P["window planner: 8 frames, 2 shared"]
        A["align window onto map (Sim3), level ground, scale to metres"] --> T["fuse sightings into targets"]
    end
    P -- "JSON lines" --> R["recon_server process: Solv3R or Deja View on torch-directml"]
    R -- "points, cameras (npz)" --> A
    W -- "JSON lines + npz files" --> B["Blender add-on: point cloud, flight path, target pins, target list"]
```

1. **Keyframes.** The worker keeps one sharp frame per `Keyframe Interval` (default 1 s) and rejects blurry ones. Each kept frame runs through YOLO.
2. **Windows.** Every 8 keyframes (the **STM Frames** setting) go to Déjà View as one *window*. Consecutive windows share 2 frames.
3. **Chaining.** Déjà View returns each window in its own arbitrary frame and scale. The shared frames give two 3D estimates of the same pixels, and a robust similarity fit chains each new window onto the map. A window that does not fit is rejected and counted.
4. **Levelling and metres.** The first window's ground plane becomes Z = 0, with the origin under the drone's first position and +Y pointing to the top of the image. Enter **Flight Altitude (m)** (height above ground, from the flight controller) to get metres; leave it at 0 and the map stays in relative units, clearly labelled.
5. **Placing targets.** Each detection is placed in 3D from Déjà View's points inside its box. Repeated sightings of the same person merge into one target.

## Quick start (Windows, no typing)

1. Double-click **`1_SETUP.bat`** (needs Python 3.11 and Git; 15–30 min).
2. Drag a drone video onto **`2_SPEED_TEST.bat`** and send `speed_test_results.txt` to the team.
3. Drag a drone video onto **`3_RUN_VIDEO.bat`**. When it finishes, the run folder opens:
   `report.md`, `targets\targets.csv`, snapshot crops, and the 3D map as `cloud\*.ply`.

Blender is optional; it only adds the live 3D view with pins.

## Install (Windows, RX 5700 XT)

Prerequisites: Python 3.11 (`py -3.11`), Git, a current AMD Adrenalin driver, and Blender 5.2.

```powershell
git clone https://github.com/MARS3256/V3R
cd V3R
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

The script creates `.venv-v3r` (the runtime: onnxruntime-directml, torch-directml, Déjà View). It also creates a throwaway `.venv-export` that exports `models\yolo_rescue.onnx` and `models\yolo_coco.onnx`. The first Déjà View start downloads the `nvidia/dvlt` weights from Hugging Face.

**Check the GPU path before the first flight** (this is the Gate-A measurement; please write the numbers into `docs/DECISIONS.md` D-012):

```powershell
.venv-v3r\Scripts\python -m recon_server --selftest path\to\any_drone_clip.mp4 --device directml
```

It prints the model load time and two window times. If DirectML fails, run the same command with `--device cpu` and see the Troubleshooting section.

### Laptops with integrated graphics (e.g. Ryzen 5 4600H, 8 GB RAM)

DirectML works on integrated Radeon graphics, but the GPU borrows its memory (~4 GB) from system RAM.
In the V3R panel open **Settings → Laptop Preset** (4 frames, 336 px, 6 steps, 1.5 s interval), close
other heavy apps before a run, and compare `--device directml` vs `--device cpu` with:

```powershell
.venv-v3r\Scripts\python -m recon_server --selftest clip.mp4 --device directml --image-size 336 --steps 6 --frames 4
```

Expect the map to build up behind the video rather than in real time.

## Desktop app (`python -m app`, or `4_OPEN_APP.bat`)

A small Tk window (no Blender needed): choose a video or stream, pick Laptop/Desktop and
directml/cpu, enter the drone height, press START. It shows a live top-down map (points, drone
path, coloured pins) and the rescue-target table (double-click opens the snapshot). **Open in
Blender** starts Blender with `app/blender_open_run.py`, which loads the V3R add-on (installed, or
straight from the repository) and imports the run with `v3r.load_run`.

## Blender setup

1. **Edit > Preferences > Add-ons > Install from Disk** and choose `dist/V3R_addon.zip`, or zip the `V3R` folder yourself.
2. In the V3R add-on preferences, set:
   - **Worker Python:** `...\V3R\.venv-v3r\Scripts\python.exe`
   - **V3R Repository:** `...\V3R`
   - **Detector Model:** `...\V3R\models\yolo_rescue.onnx`
   - **Runs Folder:** optional (default `...\V3R\runs`)

## Use

1. In the 3D Viewport, press `N` and open the **V3R** tab.
2. Choose a video with **Open File**, or type a **Stream Link** (`rtsp://`, `rtmp://`, `udp://`, `http://`). The icon next to the link shows whether the stream answers.
3. Enter **Flight Altitude (m)** if you know it.
4. Press **Start**. The status box shows: *loading_model* (Déjà View loading; the first run downloads weights), then *anchoring*, then *mapping*.
5. Point-cloud chunks, the flight path and target pins appear while the drone flies. Switch the viewport to **Material Preview** to see the point colours.
6. **Rescue Targets** lists every target. Select one and press **Focus** to frame it in the viewport, or **Snapshot** to open the camera crop.
7. Press **Stop** at any time. The worker finishes `report.md` and exits.

Pin colours: red = human, orange = animal, green = tree, blue = vehicle, cyan = boat.

## What a run writes (`runs/run_YYYYMMDD_HHMMSS/`)

| File | Content |
|---|---|
| `report.md` | yield, Déjà View latency (mean/p95), alignment error, rejection reasons, target table |
| `targets/targets.csv` | final targets: id, category, label, confidence, x y z, size, sightings, first/last seen, snapshot |
| `targets/*.jpg` | snapshot crop of every detection |
| `detect/detections.csv` | every detection, including ones that could not be placed (`located = 0`) |
| `detect/*.jpg` | keyframes with boxes (Debug Mode or first run on a file) |
| `ingest/keyframes/*.jpg`, `ingest/skipped.csv` | frames sent to Déjà View, and every keyframe decision with its reason |
| `windows/windows.csv`, `windows/w_XXXX/recon.npz` | per-window timing, alignment error, accept/reject, raw Déjà View output |
| `cloud/window_XXXX.npz` / `.ply` | aligned point cloud per window (the PLY opens in MeshLab/CloudCompare) |
| `worker.log`, `meta.json` | Déjà View server log, settings snapshot and machine info |

## Terminal use (no Blender)

```powershell
.venv-v3r\Scripts\python -m worker run --source flight.mp4 --detector models\yolo_rescue.onnx --set flight_altitude_m=60
.venv-v3r\Scripts\python -m worker run --stream --source rtmp://127.0.0.1/live/drone --detector models\yolo_rescue.onnx
.venv-v3r\Scripts\python -m worker probe --url rtsp://192.168.1.10:8554/live
```

## Tuning (Settings panel or `--set key=value`)

| Setting | Default | Turn it… |
|---|---|---|
| `flight_altitude_m` | 0 (relative) | to the AGL height for metres |
| `window_frames` (STM Frames) | 8 | down if VRAM runs out or windows are slow; up for more stable geometry |
| `keyframe_interval_s` | 1.0 | up for slow drones (more parallax), down for fast ones |
| `recon_backend` | solv3r | `solv3r` (streaming, depth, mesh) or `dvlt` (Déjà View windows) |
| `solv3r_preset` | S4 | S4 lightest, L4, L8 (Solv3R paper Table 8) |
| `build_mesh` | on | textured mesh after a finished run |
| `mesh_voxel_ratio` / `mesh_face_budget` | 0.01 / 200000 | finer voxel = more detail, more RAM |
| `dvlt_image_size` | 448 | 3D image long side: down (e.g. 336) for speed, up to 504 for detail |
| `dvlt_steps` | 8 | down for speed, up for quality (Déjà View's compute knob K) |
| `detector_conf` | 0.30 | down to catch more people (more false alarms) |
| `align_max_error_ratio` | 0.05 | up if many windows are rejected on good footage |

All settings, with ranges and reasons, are in `core/settings.py` and `core/_live_spec.py`.

## Troubleshooting

- **"DmlExecutionProvider not available".** Install `onnxruntime-directml` in `.venv-v3r`, or set Detector Backend to CPU. V3R never switches backend silently.
- **Déjà View fails on DirectML.** Set Deja View Device to CPU: the results are identical, just slower. Then record the error in `docs/DECISIONS.md` D-012 and see TODO-120.
- **Many rejected windows.** The video may be too fast for the interval or too blurry. Lower `keyframe_interval_s`, or check `windows/windows.csv` for the reason of each rejection.
- **Targets far apart for one person.** Set `flight_altitude_m`. The merge radius is 5 % of the flight height.

## Limits (measured or stated, not hidden)

- Positions are **relative to the launch point**. GPS coordinates need telemetry (D-000, TODO-122).
- Long flights drift: windows are chained without loop closure (TODO-121).
- COCO and YOLO-World were trained mostly on ground-level photos, so small people seen from high above will be missed more often (TODO-119). "Man" and "woman" are not distinguished.
- The `nvidia/dvlt` weights are licensed for **non-commercial research only**. Solv3R's code is Apache-2.0; check its model card for the weights' terms.
- Déjà View speed on the RX 5700 XT is **not yet measured**. Run `--selftest` and record the numbers.

## Development

```bash
pip install numpy opencv-python onnx onnxruntime pytest ruff mypy bpy==5.2.4   # bpy wheel = Python 3.13
ruff format core worker recon_server tests && ruff check core worker recon_server tests && mypy && pytest -q
```

The tests run without a GPU or Déjà View. `tests/test_worker_e2e.py` renders a synthetic flight, runs the real worker process with a real ONNX detector graph, and uses a fake Déjà View that returns every window in a different random frame. The tests check that people and the dog land within 1 m of their true positions. `tests/test_blender_addon.py` drives the add-on inside Blender 5.2 (`bpy`).

Project rules: `AGENTS.md`. Decisions: `docs/DECISIONS.md`. Unfinished features: `docs/TODO.md`. Work log: `plans/progress.md`.

## License

V3R is distributed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**. Déjà View code is Apache-2.0, and its weights are under the NVIDIA non-commercial license.

## Authors

- Muhammad As-Adur Rahman Sajid
- Abu Bakor Siddik
- Priyangbada Pikee Ranjinee
- Shahriar Tanveer
- Zeesad E Arham
