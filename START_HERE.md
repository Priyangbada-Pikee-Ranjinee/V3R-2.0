# V3R 2.0 — start here (Windows)

V3R finds **people, animals, trees, vehicles and boats** in drone video and puts them on a map.

You need: **Python 3.11**, **Git**, and (optional) **Blender 5.2**. Internet for the first setup.

---

## A. One-time setup (about 20–30 minutes)

1. Unzip **V3R-main.zip** to `C:\` → you now have `C:\V3R-main`.
2. Open `C:\V3R-main` and **double-click `1_SETUP.bat`**.
3. Wait until the black window says **[OK] Setup finished**. Close it.

If it says *Python 3.11 not found* or *Git not found*, install that one and double-click `1_SETUP.bat` again.

## B. Every time: use the V3R app

1. **Double-click `4_OPEN_APP.bat`** → the V3R window opens.
2. **Step 1 — Video:** click **Choose video file...** and pick a drone video
   (or paste a live stream link and click **Check**).
3. **Step 2 — Settings:**
   - This computer: **Laptop**
   - 3D engine: **Solv3R + mesh** (new, default) · Solv3R (points only) · Deja View (old)
   - Run 3D on: **directml** (your laptop GPU) — if it fails, choose **cpu**
   - Drone height (m): type it if you know it, else leave **0**
4. Click the big green **START**.
5. Watch: the map on the right fills in; **red dots = people**, orange = animals, green = trees,
   blue = vehicles, cyan = boats, yellow line = drone path.
   The first time it downloads the 3D model, so the first few minutes show *loading_model*.
6. The **Rescue targets** list shows everything found. **Click** a row to highlight it on the map,
   **double-click** to see the photo of that person/animal.
7. Click **STOP** any time (the results so far are kept).
8. When a video finishes, V3R builds a **textured 3D mesh** (status *meshing*, ~1 minute).
   After a STOP, click **Build mesh** (or drag the run folder onto `5_BUILD_MESH.bat`).

**Already set up before December 2026?** Double-click `UPDATE_SOLV3R.bat` once to add Solv3R.

## C. See it in 3D (Blender)

1. In the V3R app click **Open in Blender (3D)**.
2. The first time it asks where Blender is: choose
   `C:\Program Files\Blender Foundation\Blender 5.2\blender.exe`.
3. Blender opens with the coloured 3D mesh (or the point map), the drone path and the pins.
   In the V3R tab, **Mesh / Points** switch between the two. Rotate with the **middle mouse
   button**, zoom with the **wheel**, press **N** → **V3R** tab for the target list
   (**Focus** jumps to a target, **Snapshot** shows its photo).

You don't have to install anything in Blender for this — the app loads V3R into Blender itself.

## D. Where are my results?

Click **Open results folder** in the app. The main files:

| File | What it is |
|---|---|
| `report.md` | summary + list of everyone found (open with Notepad) |
| `targets\targets.csv` | positions of every target (open with Excel) |
| `targets\*.jpg` | a photo of every detection |
| `detect\*.jpg` | video frames with boxes around what was found |
| `mesh\mesh.ply` | the textured 3D mesh (Blender, MeshLab, CloudCompare); `preview.png` = top view |
| `bundle\*.npz` | every frame's colour + depth + camera (V3RSEMG format, for the benchmarks) |

## E. If something goes wrong

- **Red text in a black window** → copy it and send it to Claude.
- **App status says `failed`** → click *Open results folder* and send the `report.md` and the
  `.stderr.log` file next to the run folder.
- **Very slow** → that is normal on a laptop; the map builds up behind the video.
