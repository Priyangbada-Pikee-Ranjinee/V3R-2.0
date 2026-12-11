# V3R Progress

Newest entry first. One entry per task card or meaningful work chunk.

---

## 2026-11-21 — App redesign (dark "mission control" theme)

**Status:** done. `app/theme.py` (palette, ttk clam styles, FlatButton, Segmented toggle, StatTile,
pulsing StatusPill, font fallback); `window.py` re-laid out (header + status pill, stat tiles incl.
humans/animals counts, legend, colour-tagged target rows); `map_render.py` grid, metre scale bar,
glowing pins with id badges, empty-state text. Verification: ruff + mypy clean (53 files); pytest 89
passed; Xvfb run of the synthetic flight shows 4 targets on the restyled map.

---

## 2026-11-21 — Desktop app + Open in Blender

**Status:** done. `app/` (Tk): `window.py`, `map_render.py` (OpenCV top-down map, click-to-select),
`runner.py`, `state.py`, `blender_link.py`, `blender_open_run.py`; add-on `operators/load_run.py`
(+ panel button "Load Run Folder"); auto point/pin size from flight height; `4_OPEN_APP.bat`;
`START_HERE.md`. Verification: ruff + mypy clean (52 files); `pytest -q` 89 passed; app run on
Xvfb (Python 3.11 + Tk 9) against the synthetic flight: 4 targets, live map, selection highlight;
loader script run in `bpy` 5.2.4 imports 4 clouds + 4 targets.

---

## 2026-11-21 — Laptop preset (integrated GPU, 8 GB RAM)

**Status:** done. Build machine is an ASUS Vivobook M1502IA (Ryzen 5 4600H, integrated Radeon,
~496 MB dedicated + ~3.8 GB shared graphics memory, 8 GB RAM), not the RX 5700 XT of the plan.
Added `V3R/operators/presets.py` (Laptop: 4 frames / 336 px / 6 steps / 1.5 s; Desktop: defaults)
and panel buttons; README laptop section. Verification: `pytest -q` 84 passed.
**Next:** run `--selftest` for directml vs cpu on the laptop and record both in D-012.

---

## 2026-11-21 — Live pipeline · Deja View windows + YOLO rescue targets + Blender add-on

**Status:** done (software). **Not yet measured on the RX 5700 XT** — see Blockers.

**Decisions:** D-010 (Deja View pipeline), D-011 (torch only in recon_server), D-012 (torch-directml
+ flex_attention shim), D-013 (YOLO export env), D-014 (live settings table), D-015 (add-on JSON
+ mirrored budgets), D-016 (stream backlog policy). New TODOs: 119–122; TODO-109 in progress.

**Files created**

- `core/_live_spec.py` (22 settings), `core/live_messages.py` (pipeline_status, cloud, target_upsert,
  `parse_message`), `core/align.py` (Sim3, weighted Umeyama, trimmed re-fit), `core/ground.py`
  (trimmed plane fit, level frame, metric scale), `core/localize.py` (Deja View grid mapping, box →
  3D), `core/targets.py` (sighting fusion).
- `worker/` — `source.py`, `keyframes.py`, `detector.py`, `rescue_classes.json`, `recon_client.py`,
  `records.py`, `live_settings.py`, `mapping.py`, `planner.py`, `stages.py`, `artifacts.py`,
  `publisher.py`, `report.py`, `run_setup.py`, `config.py`, `app.py`, `cli.py`, `__main__.py`.
- `recon_server/` — `server.py` (JSON-line protocol, `--selftest`), `dvlt_runner.py`, `compat.py`.
- `V3R/` — `preferences.py`, `services/process_manager.py`, `services/scene_applier.py`,
  `services/stream_probe.py`, `operators/targets.py`; rewrote `services/reconstruction_service.py`,
  `properties/v3r_settings.py`, `panels/v3r_panel.py`, `operators/reconstruction.py`, `__init__.py`;
  manifest 1.1.0 with permissions.
- `scripts/setup_windows.ps1`, `scripts/export_detector.py`, `scripts/build_addon.py`.
- `tests/fakes/` (synthetic scene, fake recon server, real ONNX test detectors),
  `tests/test_live_geometry.py`, `tests/test_worker_units.py`, `tests/test_worker_e2e.py`,
  `tests/test_blender_addon.py`, `tests/test_zones.py`; `tests/test_contracts.py` extended.
- Edited: `core/settings.py`, `core/_run_folder.py` (windows/targets paths + CSV columns),
  `core/debugio.py` (re-exports), `pyproject.toml`, `AGENTS.md`, `README.md`, `docs/TODO.md`,
  `docs/DECISIONS.md`, `.gitignore`.

**Verification (Linux build box, Python 3.13 venv, `bpy==5.2.4`, onnxruntime 1.32 CPU)**

| Command | Result |
|---|---|
| `ruff format core worker recon_server tests scripts` | clean |
| `ruff check core worker recon_server tests scripts` | All checks passed |
| `mypy` | Success: no issues found in 43 source files |
| `pytest -q` | 83 passed (incl. the original 40) |
| e2e synthetic flight (`test_worker_e2e.py`) | 3 people + 1 dog, each found once, ≤ 0.75 m from truth, units m, 4/4 windows, alignment RMSE ≈ 0 |
| Blender add-on in `bpy` 5.2.4 (`test_blender_addon.py`) | Start → 4 cloud objects + GN points, 12-point flight path, 4 coloured markers, target list, Clear |
| `python scripts/build_addon.py` + `extensions.package_install_files` | installs and enables as `bl_ext.user_default.V3R` |
| `grep` torch outside `recon_server/` (`test_zones.py`) | none |

**Blockers**

- Deja View and YOLO weights could not be downloaded on the build box (Hugging Face / GitHub
  releases blocked), so real-model inference is untested here. On the RX 5700 XT box run
  `scripts/setup_windows.ps1`, then `python -m recon_server --selftest <clip>` and record
  load/window ms in D-012 (Gate-A style). If DirectML fails: `--device cpu`, then TODO-120.
- Telemetry (D-000) still missing → positions are launch-relative, metres only with the
  pilot-entered altitude.

**Next**

- Gate-A numbers for Deja View on DirectML; tune `dvlt_image_size` / `dvlt_steps` / `window_frames`.
- One real flight clip end to end; fill `report.md` numbers into RESULTS.md.
- TODO-119 (aerial-trained detector) before field use.

---

## 2026-11-17 — T0 · Skeleton, contracts, debug IO

**Status:** done, with one blocked input (telemetry format — D-000).

**Files created**

- `core/settings.py` — 37-entry settings registry: `registry()`, `defaults()`, `describe()`,
  `validate()`; `SettingsError` on unknown keys, wrong types, or out-of-range values.
- `core/dataclasses.py` — frozen dataclasses `FlightSample`, `Frame`, `KeyframeResult`,
  `DepthResult`, `ScaleFit`, `Region`; six message types with `to_line` / `from_line` and the
  wire field `"class"` mapped to `class_name`.
- `core/geo.py` — `enu_from_llh`, `camera_rotation`, `build_rays`, `ray_ground_distance`
  (pure numpy; conventions in D-003).
- `core/debugio.py` — public surface: `RunFolder`, `create_run_folder`, `CsvAppender`,
  `TELEMETRY_COLUMNS`, `input_fingerprint`, `write_meta`, `png_gate`.
- `core/_run_folder.py` — private path helper split out to stay under the 200-line rule (D-009).
- `docs/DECISIONS.md` — D-000 (telemetry blocked) through D-009, plus Gate A/B/C definitions.
- `docs/TODO.md` — register seeded with TODO-101..118 and the standing debug rule.
- `pyproject.toml` — pytest (`[gpu]` marker, `pythonpath`), ruff, mypy config.
- `tests/test_contracts.py`, `tests/test_geo.py`, `tests/test_debugio.py`.
- `AGENTS.md` — progress-log rule.

**Verification (run from repo root, venv at `.venv/`)**

| Command | Result |
|---|---|
| `.venv/bin/ruff format core tests` | clean |
| `.venv/bin/ruff check core tests` | All checks passed |
| `.venv/bin/mypy core tests` | Success: no issues in 10 source files |
| `.venv/bin/pytest -q` | 40 passed in 0.10s |
| `grep -rn "import torch\|from torch" core tests` | clean |
| `wc -l core/*.py` | all files ≤ 200 lines |

**T0 checklist**

- [x] pytest green without GPU (ruff format + ruff check + mypy clean)
- [x] debugio creates the full §5.1 tree (test covers every directory)
- [x] ENU conversion round-trips a known coordinate (100 m north/east, 12.5 m up)
- [ ] telemetry format written in `docs/DECISIONS.md` **from the real sample** — BLOCKED
- [x] TODO register seeded with TODO-101..118
- [x] no torch import anywhere

**Blockers**

- No real telemetry CSV and no sample video exist in the repo or on the build machine. Per the
  T0 failure protocol and rule R8, no column names were invented. See `docs/DECISIONS.md`
  D-000 for the unblock action and the search evidence.

**Next**

- T1 (GPU proof) can start independently.
- T2 needs the drone team's real telemetry CSV plus the 10 s sample video; it records the
  format in D-000 before writing `ingest/telemetry.py`.