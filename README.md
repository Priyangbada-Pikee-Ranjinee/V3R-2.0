# V3R 2.0

V3R turns drone video into a **textured 3D map** and marks every **human, animal, tree, vehicle and boat** it finds, so rescue teams know where to go first. It runs on a normal Windows laptop with an AMD GPU (DirectML). No NVIDIA GPU, no training and no internet are needed during a mission.

![Synthetic test flight: map, flight path and rescue pins](docs/img/synthetic_run_preview.jpg)

**New in 2.0:** Solv3R 3D engine · **Solv3R-style 3D output**: dense photo-real point scene, Solv3R's browser viewer and a fly-around film with the rescue pins · luminous-blue app with a 3D VIEW tab · textured mesh after every run, with the rescue pins on it · **What to find** list (add any object word, no training) with a sensitivity slider · **distance and direction** of every target from the rescue base · **range** filter · **two-point scale** to real metres · **obstacles** (buildings, walls, trees, rubble) from the mesh, and rescue routes that go around them · per-frame RGB-D bundle (V3RSEMG format) for benchmarks.

## How it works

1. **Keyframes:** one sharp frame per second is kept from the video or live stream.
2. **Detection:** YOLO-World (rescue word list, zero-shot) finds people, animals, trees, vehicles and boats.
3. **3D:** [Solv3R](https://github.com/ubc-vision/solv3r) streams the frames and returns cameras, depth and 3D points in one shared frame ([Déjà View](https://research.nvidia.com/labs/dvl/projects/dvlt/) is still selectable).
4. **Targets:** each detection is placed in 3D from the depth inside its box, and repeated sightings merge into one target.
5. **Mesh:** after the run, TSDF fusion, QEM decimation and colours from the full-resolution frames give a coloured mesh in the same frame as the pins.
6. **Obstacles:** the mesh becomes a height map; anything standing above the ground (roofs, walls, trees, rubble) is an obstacle, the rest is walkable ground.
7. **Solv3R showcase:** the depth maps also become a dense point scene (`solv3r/scene.ply`), Solv3R's own browser viewer (`solv3r/viewer.html`, plays the flight frame by frame) and, on request, a fly-around film with the pins (`solv3r/film.mp4`).
8. **Rescue view:** the app shows the live map, each target's distance and clock direction from the rescue base, a range circle, and obstacles in red. Blender shows the mesh, the pins, the range ring, a route around obstacles and a flood level.

## Quick start (Windows)

You need Python 3.11, Git and (optionally) Blender 5.2+.

```
git clone https://github.com/Priyangbada-Pikee-Ranjinee/V3R-2.0.git
cd V3R-2.0
```

1. `1_SETUP.bat`: one-time install (15–30 min).
2. `2_SPEED_TEST.bat`: drag a video onto it to test GPU vs CPU speed.
3. `4_OPEN_APP.bat`: choose a video, choose **Solv3R + mesh**, then press **START**.
4. **Open in Blender**: see the 3D mesh with the pins.

Other tools: `3_RUN_VIDEO.bat` (no app), `5_BUILD_MESH.bat` (mesh a stopped run), `UPDATE_SOLV3R.bat` (upgrade an older install).

**Blender add-on:** install `V3R_addon_2.0.zip` from the [Releases](https://github.com/Priyangbada-Pikee-Ranjinee/V3R-2.0/releases) page (Edit → Preferences → Add-ons → ˅ → Install from Disk), then set Worker Python (`.venv-v3r\Scripts\python.exe`), V3R Repository, and Detector Model (`models\yolo_rescue.onnx`).

## Results (`runs/run_YYYYMMDD_HHMMSS/`)

| File | Content |
|---|---|
| `report.md` | summary and target table |
| `targets/targets.csv`, `targets/*.jpg` | every target's position and photo |
| `mesh/mesh.ply`, `preview.png` | textured 3D mesh and a top view |
| `cloud/*.ply` | point cloud per window |
| `bundle/*.npz` | colour, depth and camera per frame (V3RSEMG format) |

## Limits

1. Positions are relative to the launch point (no GPS yet), and metres need the drone height.
2. On a laptop, mapping runs slower than real time; a desktop GPU is needed for live speed.
3. Very small people seen from high up can be missed, and man/woman are not distinguished.
4. Déjà View weights: NVIDIA non-commercial licence. Solv3R code: Apache-2.0 (check the weights' model card).

More detail: `START_HERE.md` (step-by-step guide), `docs/DECISIONS.md`, `docs/V3RSEMG_INTEGRATION.md`.

## License

GPL-3.0-or-later.

## Authors

- Muhammad As-Adur Rahman Sajid
- Priyangbada Pikee Ranjinee
- Abu Bakor Siddik
- Shahriar Tanveer
- Zeesad E Arham
