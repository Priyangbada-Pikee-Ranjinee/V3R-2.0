# V3R Decisions

Append-only log of design decisions taken while building V3R. Each entry has an id, the
decision, the reason, and the evidence. A deviation from a task card threshold becomes an
entry here with its measured reason before work continues.

---

## D-000 Telemetry file format — BLOCKED, no sample supplied

**Status:** BLOCKED. This is the one T0 input that could not be produced.

The T0 card requires the exact telemetry format to be transcribed **from the real telemetry
CSV** and explicitly forbids inventing column names. No telemetry sample and no sample video
exist in the repository or on the build machine. Searched on 2026-11-17:

- repository tree (`/home/mars/Desktop/Study/cap/V3R`) — only source, plans, zips;
- the parent capstone tree `/home/mars/Desktop/Study/cap`;
- `/home/mars` up to depth 4 for `*.csv`, `*telemetry*`, `*flight*`, `*.mp4`, `*.srt`.

No file matched. Therefore this document deliberately records **no** column names, units,
angle conventions, altitude reference, or timestamp semantics. Inventing them would violate
the card's failure protocol and code rule R8 (no fake data).

**Unblock action:** the drone team supplies the real telemetry CSV together with the 10 s
sample video. The first task that reads it (T2, `ingest/telemetry.py`) must fill the
"Telemetry format (from the real sample)" section below **from the file**, then tick this
entry. Until then `FlightSample` in `core/dataclasses.py` is the only telemetry contract, and
it carries the field names fixed by the T0 card, not a file format.

### Telemetry format (from the real sample)

_Not yet recorded — blocked by D-000._

Required content when unblocked: column names in file order; units; angle convention
(degrees, 0–360 or ±180, yaw zero reference); altitude reference (ASL or relative); timestamp
semantics (video time vs UTC vs flight clock); expected frame rate.

---

## D-001 Settings registry is built fresh on every call

**Decision:** `core/settings.py` exposes `registry()` which constructs a new tuple of frozen
`Setting` entries on each call. `defaults()`, `describe()` and `validate()` all call it.
There is no module-level mutable registry.

**Reason:** code rule R6 forbids globals and singletons. A tuple built per call is immutable
and cheap (37 entries), so the rule is satisfied without a hidden global. The spec table
`_SPEC` is a module constant of plain tuples, not shared mutable state.

**Consequence:** callers must not cache `Setting` objects expecting identity; value equality
holds because `Setting` is a frozen dataclass.

---

## D-002 Worker-to-Blender wire format

**Decision:**

- Every message is one compact JSON object per line (`json.dumps(..., separators=(",", ":"))`).
- Each message carries a `type` tag (`status`, `origin`, `terrain`, `object_upsert`,
  `object_remove`, `error`). The plan's field tables do not list `type` as a field, but the
  Blender side cannot dispatch without it; it is part of the wire envelope, not the payload.
- `object_upsert` carries the wire field `"class"` (plan §4.9). Python reserves `class`, so
  the dataclass field is `class_name` and `wire_names = {"class_name": "class"}` maps it.
- Blender-to-worker traffic is only the bare line `stop` (not JSON), per plan §4.2.
- `from_line` rejects a missing or wrong `type`, unknown fields, and wrong field counts with
  `MessageError`; nothing is silently coerced.

**Reason:** the channel must be dispatchable, deterministic and round-trip-safe. The single
wire-name exception is documented here because it is visible to the Blender and worker code.

---

## D-003 Geometry conventions (shared contract for T4/T5)

**Decision:** `core/geo.py` fixes the following conventions. They may not change without a
new entry here.

- **World frame:** local East-North-Up, metres, X east, Y north, Z up, anchored at the first
  accepted telemetry fix (the launch point). Altitude is relative to that fix.
- **Geodetic conversion:** WGS84 `a = 6378137.0`, `e² = 6.69437999014e-3`, local
  equirectangular about the origin latitude. Accurate to millimetres over a few kilometres;
  this is a stated approximation, not a projection library.
- **Body frame:** x forward, y right, z down. At rest (level, yaw 0) body x is north, y east,
  z down.
- **Camera frame:** +Z optical axis, +X image right, +Y image down.
- **Mount tilt:** `mount_tilt_deg` is a forward tilt **from nadir** (0° = straight down).
  With a level body and 15° tilt the camera forward axis maps to `(0, sin 15°, -cos 15°)` in
  ENU (north and down). This matches the plan's lever-arm argument in §4.4.4.
- **Rotation composition:** `camera_rotation = B0 · Rx(roll) · Ry(pitch) · Rz(yaw) · Ry(tilt) · M0`,
  where `B0` maps body to ENU at rest and `M0` maps camera to body at rest. Positive yaw turns
  right/east, positive pitch is nose up, positive roll is right wing down.
- **Pixel centres:** pixel `(u, v)` samples at `(u + 0.5, v + 0.5)`; `fx = (W/2)/tan(fov_x/2)`,
  `cx = W/2`, `cy = H/2`, square pixels. The principal point is the image centre.
- **Ground intersection:** rays with `dz >= 0` (up or level) or a negative ray parameter
  (ground behind the camera) return `inf`, never a guessed distance.

**Reason:** T4 (back-projection) and T5 (scale fit) consume these four functions. Fixing the
conventions in one place makes their analytic unit tests meaningful and prevents an
unrecorded sign flip between modules.

---

## D-004 Run folder is owned solely by the debugio surface

**Decision:** `create_run_folder` is the only way to make a run folder, and `RunFolder` is the
only source of artifact paths. It refuses an existing run id with `RunFolderExistsError`.
The tree is created eagerly from `_TREE` so a run folder is complete before any stage runs.
Path construction physically lives in the private helper `core/_run_folder.py`; `core/debugio.py`
re-exports `RunFolder`, `create_run_folder`, `RunFolderExistsError` and `TELEMETRY_COLUMNS`
so every other module imports paths from `core.debugio` only (see D-009).

**Reason:** the plan (§4.2, §5.1) makes the worker the single writer of the run folder. One
path authority keeps the CLI and plugin artifact trees identical (plan §5.2).

---

## D-005 PNG write gate semantics

**Decision:** `png_gate(run, debug_mode, fingerprint)` returns `True` when:

- `debug_mode == "on"` — always; or
- `debug_mode == "always_first_run"` — when no **sibling** run folder has a `meta.json` with
  the same `input_fingerprint`.

`debug_mode == "off"` always returns `False`. Any other value raises `ValueError`. A sibling
`meta.json` that is missing or unreadable is skipped; that run simply does not count as a
previous run. CSVs and NPZ/PLY are always written regardless of this gate (plan §5.5).

**Reason:** implements the research-first rule without slowing demo runs. The gate reads
sibling `meta.json` files only; it never writes outside the current run folder.

---

## D-006 `meta.json` records a wall-clock timestamp

**Decision:** `meta.json` includes `created_at_utc`. This is metadata about the run, not
pipeline math.

**Reason:** the determinism rule (no wall-clock in pipeline math) is about reproducible
meshes. A provenance timestamp helps a human order runs. No geometry, depth, or mesh value
depends on it.

---

## D-007 Toolchain and Python version

**Decision:** `requires-python = ">=3.11"`; dev tooling is `pytest`, `ruff`, `mypy`, and the
runtime dependency is `numpy`. Pytest uses `pythonpath = ["."]` so tests import `core` without
installation. The `[gpu]` marker is registered and skipped when no GPU is present.

**Reason:** Blender 5.2 ships a Python new enough for `typing.Self` and modern dataclasses.
Keeping the core dependency-free (numpy only) is what makes the module importable in both the
worker venv and the test environment.

---

## D-008 No telemetry parser in T0

**Decision:** `ingest/telemetry.py` is not created in T0. `FlightSample` is defined, but no
code reads a telemetry file.

**Reason:** the card assigns the parser to T2 and forbids inventing a file format without the
real sample. Writing a parser now would be exactly the fake-data failure D-000 describes.

---

## D-009 debugio path code split to satisfy the 200-line rule

**Decision:** path construction lives in `core/_run_folder.py` (private helper).
`core/debugio.py` imports and re-exports `RunFolder`, `create_run_folder`,
`RunFolderExistsError` and `TELEMETRY_COLUMNS`, and owns the CSV appender, `meta.json`,
`input_fingerprint` and the PNG gate. No other module imports `core._run_folder`.

**Reason:** the T0 file list gave one file (`core/debugio.py`) for the whole §5 machinery.
Written whole it was 284 lines, over the 200-line limit in code rule R3. Splitting the pure
path helper out keeps both files under the limit while preserving the single public import
surface: other code still does `from core.debugio import ...`. The plan's intent (one path
authority, no stage building its own paths) is unchanged.

**Consequence:** a reviewer looking for path helpers should look in `core/debugio.py` first;
the implementation is one file down in `core/_run_folder.py`.

---

## Gate definitions (plan §9; copied here on Day 1)

- **Gate A (Day 1):** depth ONNX runs on the RX 5700 XT at ≤ 200 ms/frame, ≤ 2 GB VRAM, with
  visually sane output. Fail → same-day pivot (ncnn depth path, or `cpu_reference` with a
  smaller image), written here before other tasks continue.
- **Gate B (Day 3):** the CLI runs end-to-end on a real ≥ 3-min clip with telemetry, the
  §5.1 tree is fully populated, `report.md` has the required numbers, and the synthetic
  two-box test passes. Fail → Day 4 becomes a fix day; T11 drops to Day 6 and T13 is cut.
- **Gate C (Day 5):** §1.1 items 1–4 and 7 demonstrated live, and item 9 verified once on a
  real plugin run (artifact tree populated, `report.md` finalized on Stop). Fail → Days 6–7
  are fix-only; the demo shows CLI artifacts plus a partial plugin, honestly labelled.

A gate is never marked passed by an agent; an agent only produces the evidence.
---

## D-010 Live pipeline: Deja View windows + YOLO, alongside the telemetry plan

**Decision (2026-11-21, team request):** the first working build maps with **Deja View**
(nv-tlabs/dvlt, NeurIPS 2026, 117 M parameters) instead of the telemetry + Depth Anything
height-map pipeline. Deja View returns camera poses and dense per-pixel world points from a set
of frames, so the map no longer depends on the blocked telemetry format (D-000). The v2 plan's
telemetry modules (T2–T7) stay valid as the alternative and as the source of metric scale
once real telemetry exists.

**How it works:** keyframes (one sharp frame per `keyframe_interval_s`) are grouped into
windows of `window_frames` views; consecutive windows share `window_overlap` frames. Each
window is reconstructed in its own arbitrary frame and scale; the shared frames give two 3D
estimates for identical pixels, and a trimmed, confidence-weighted Umeyama Sim(3) fit
(`core/align.py`) chains the window onto the map. A window whose RMSE exceeds
`align_max_error_ratio` × scene depth is rejected and counted, never forced in. Window 0 is
levelled by a trimmed ground-plane fit (`core/ground.py`); `flight_altitude_m` (pilot / flight
controller AGL) turns relative units into metres. Units are always labelled (`m` / `relative`).

**Evidence:** `tests/test_worker_e2e.py` runs the real worker process against a synthetic
flight where the fake recon server returns every window in a different random similarity
frame; all targets land within 1 m of ground truth, in metres, with zero alignment residual.

**Known limit:** chaining accumulates drift over long flights (no loop closure). TODO-121.

## D-011 torch is allowed only inside recon_server/ (amends R12)

**Decision:** Deja View is PyTorch-only. It runs in its own process (`python -m recon_server`)
that talks JSON lines to the worker. No other package imports torch; `tests/test_zones.py`
fails the build otherwise. YOLO stays on ONNX Runtime.

**Reason for a separate process:** torch-directml and onnxruntime-directml each ship their own
`DirectML.dll`; loading both in one process risks a DLL version clash. Separate processes also
mean a Deja View crash is reported (`ReconError`) instead of killing the worker.

## D-012 Deja View on the RX 5700 XT: torch-directml 2.4.1 + flex_attention import shim

**Decision:** `dvlt_device = directml` uses Microsoft's torch-directml (0.2.5.dev240914, pins
torch 2.4.1). Deja View imports `torch.nn.attention.flex_attention` (torch ≥ 2.5) at load time,
but only calls it when a `block_mask` is passed; its inference path never builds one (checked in
`dvlt/model_components/layers/attention.py` and a grep for `create_block_mask`/`BlockMask`).
`recon_server/compat.py` registers a stub module that raises if ever called. The transformer runs
on DirectML; pose recovery and unprojection (SVD) run on the CPU in fp32.

**Status: not yet measured on the RX 5700 XT** (no AMD GPU on the build machine). The Gate-A
style check is `python -m recon_server --selftest <video>`; record its numbers here. If
DirectML fails or is too slow, `dvlt_device = cpu` runs the same model (slow, but correct), and
TODO-120 (ONNX export of Deja View for onnxruntime-directml) is the next step.

**Licence note:** the dvlt code is Apache-2.0, but the `nvidia/dvlt` weights are NVIDIA
non-commercial (research and evaluation only). Fine for the capstone; not for a product.

## D-013 YOLO models are exported once in a separate environment

**Decision:** `scripts/export_detector.py` runs in `.venv-export` (Ultralytics + CPU torch) and
writes `models/yolo_rescue.onnx` (YOLO-World v2 with the rescue vocabulary, includes `tree`) and
`models/yolo_coco.onnx` (YOLO11s, COCO). The runtime never imports Ultralytics. Labels map to
rescue categories through `worker/rescue_classes.json`; unmapped labels are ignored.

**Man / woman:** not distinguished. COCO and the rescue vocabulary detect `person` only;
inferring gender from nadir drone footage is unreliable and not needed to send a team.

## D-014 Live settings rows live in core/_live_spec.py

**Decision:** the live pipeline's 22 settings are a second constant table merged into the same
registry (`registry()` returns `_SPEC + LIVE_SPEC`). One registry, one validator; the split only
keeps `core/settings.py` under 200 lines. The worker reads them through the frozen
`worker.live_settings.LiveSettings` dataclass (R5).

## D-015 Blender add-on talks plain JSON; budget constants mirrored and tested

**Decision:** the add-on parses message lines with `json.loads` and dispatches on `type`; it does
not import `core` (a generic top-level name that could collide with other add-ons in Blender's
`sys.modules`). `MAX_UPDATES_PER_TICK`, `TICK_BUDGET_MS`, `STOP_TIMEOUT_S` mirror
`core/settings.py`; `tests/test_blender_addon.py` fails if they drift. The Blender tests run
against the `bpy==5.2.4` wheel.

**UI change:** `camera_fov` is no longer shown — Deja View estimates intrinsics itself, so the
value would have no effect (R10: no UI for inactive features). `STM Frames` now sets
`window_frames`, which is what "frames providing spatial data for a sequence" means here.

## D-016 Stream backlog: drop oldest pending keyframes; files wait instead

**Decision:** one window is with Deja View at a time (one GPU). Keyframes arriving meanwhile are
queued. For a live stream, pending keyframes beyond `max_backlog_keyframes` are dropped oldest
first and counted (`keyframes_dropped`, and each detection on them is logged as unplaced). For a
file, reading pauses instead, so nothing is lost. Detections on dropped keyframes or rejected
windows stay in `detect/detections.csv` and their snapshots in `targets/`, with `located = 0`.

## D-017 Solv3R is the default 3D engine; Deja View stays selectable

**Decision:** `recon_server` has two runners behind one `reconstruct(frame_paths)` contract:
`Solv3RRunner` (ubc-vision/solv3r, 117 M, streaming) and `DvltRunner`. Solv3R answers each frame
as it arrives in the world frame of frame 0, so the runner keeps ONE `StreamingSolver` for the
whole run, pushes every frame once and returns stored answers for overlap frames. The worker's
window alignment therefore collapses to identity (RMSE 0 in the tests) with no worker changes.
Solv3R also returns z-depth and intrinsics per frame; points are unprojected from them
(Solv3R's convention: no half-pixel offset). Images are resized per side to multiples of 14
without a crop, so `ModelGrid` gained a `stretch` mode and recon NPZs carry `grid="stretch"`.

**Why:** it streams (fits a live drone feed), keeps one consistent frame (no Sim(3) chain to
drift or reject), and gives depth maps, which the mesher needs. It is PyTorch-only and runs on
torch 2.4.1 (checked with random weights on CPU), so torch-directml works; `pip --no-deps`
skips its `torch>=2.5` pin. Presets S4 (laptop) / L4 (desktop) are the paper's Table 8 settings.

## D-018 Textured mesh: V3RSEMG's TSDF + full-res projection, adapted

**Decision:** accepted windows write each new frame to `run/bundle/NNNNN.npz` in the V3RSEMG
layout (`color, depth, extrinsic (c2w), K, conf` + `frame_index, t_s, keyframe`) with cameras and
depth moved into the map frame, and `level.json` holds the map-to-level Sim(3). After a finished
run, `mesher.build_mesh` fuses the bundle (TSDF), decimates (QEM, face budget), colours faces from
the ORIGINAL full-resolution keyframes (best view, occlusion-checked against the depth maps) and
applies `level.json`, so the mesh lies under the rescue pins. Outputs: `mesh/mesh.ply|.glb|.npz`,
`preview.png`, `mesh.json`. Blender loads `mesh.npz` and hides the points (toggle in the panel).

**Changes from V3RSEMG:** Open3D's legacy `ScalableTSDFVolume` returned 0 triangles in Open3D
0.20 for a plain plane (and for V3RSEMG's own `fuse_tsdf` on a V3R bundle), so the tensor
`VoxelBlockGrid` is used. Full-res intrinsics are scaled exactly from the stretch grid instead of
assuming a centred principal point. The projection is vectorised over faces. The voxel is a
ratio of the median depth, enlarged on long flights to cap the TSDF at ~4 M ground cells.
Note for V3RSEMG: `StreamTex.update` treats `extrinsic` (camera-to-world) as world-to-camera.

## D-019 Rescue area: base, clock directions, range, two-point scale, obstacles

**Decision:** distances are measured on the ground plane from a **rescue base** (default: launch
point; right-click the app map or "Set Base at 3D Cursor" in Blender). Directions are given on a
**clock face relative to the map** (12 o'clock = top of the drone's first image) because there is
no compass/GPS data and N/E/S/W would be wrong. Metres come from the flight height or, after the
run, from **two clicked points of known distance** (`run/scale.json`; Blender sets the scene unit
scale from it so the Measure tool reads metres). A **range** in metres filters pins and table rows
(only when metres are known). **WHERE** is "raised" when a target is >5 % of the flight height
(at least 1.5 m) above the ground plane (roof, wall, tree), else "ground".

**Obstacles:** the mesher rasterises the levelled mesh into a height grid (≤400 cells a side),
estimates bare ground with a grey opening wider than a house (0.4 × flight height), and marks
cells higher than the same raised threshold as obstacles (`mesh/heightmap.npz`). Blender routes
leg by leg with 8-connected A* over free cells (start/goal cells always allowed, so a person on a
roof is still reachable); without a grid the legs are straight.

**What to find:** YOLO-World is open-vocabulary, so the app's list (`models/objects.json`) is
baked into `models/yolo_rescue.onnx` by `scripts/export_detector.py` in `.venv-export`, and the
words are merged into `worker/rescue_classes.json` with their group. New groups: building,
hazard, other (pin colours in app, map and Blender). Sensitivity = `detector_conf`.

## D-020 Solv3R-style showcase output

**Decision:** the "final look" (dense photo-real points on a dark background, glowing cameras,
the solve played frame by frame, fly-around films) is produced with Solv3R's own code instead of
re-implementing or re-training anything: `solv3r.viewer.pack.stream_export` (dense filtered
points) and `save_stream_viewer` (the project-page viewer, one HTML file; three.js loads from
jsDelivr when it is opened) run on the run's bundle moved into the level frame, and the film
uses Solv3R's renderer copied into `showcase/render.py` (Apache-2.0, attribution in the file)
with V3R's rescue pins drawn on top. It runs as `python -m showcase` in its own process after the
mesh (torch stays out of the worker); the film is on request because it takes minutes on a CPU.
The app's 3D VIEW tab uses a small NumPy renderer in the same style (no torch in the app).
