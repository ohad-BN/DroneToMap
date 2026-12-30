# V4 Reports Review, Stress Test Findings & Bug Backlog

> **Date:** 2026-12-30  
> **Branch:** `features` (`849bf80`, all 4 milestones `M4.1`–`M4.4` committed & pushed)  
> **Scope:** Independent audit of [`M4_1_REPORT.md`](M4_1_REPORT.md), [`M4_2_REPORT.md`](M4_2_REPORT.md), [`M4_3_REPORT.md`](M4_3_REPORT.md), [`M4_4_REPORT.md`](M4_4_REPORT.md), and [`V4_FEATURES_ROADMAP.md`](V4_FEATURES_ROADMAP.md) + automated Python & TypeScript stress tests.  
> **Purpose:** Capture every real bug, edge case, performance result, and missing seam **before** final merge with `unified-engine` or live demo sign-off.

---

## 1. Executive Summary

All automated unit suites pass (`50/50` Python API tests, `36/36` frontend test files / `121/121` tests, `0` TS errors, clean `git merge-tree` against `origin/unified-engine`). However, dedicated **stress tests and code audits** surfaced **3 High-severity bugs** and **5 Medium/Low issues** that normal unit tests did not catch.

| Severity | Count | Summary |
| :--- | ---: | :--- |
| **HIGH** | 3 | (1) Diagonal voxel wall scrapes count as **20 crashes instead of 1**; (2) Teleport clicks inside thick `≥ 5 m` buildings leave the drone trapped **inside the solid hitbox**; (3) `HologramOverview3D` **destroys & recreates the entire `WebGLRenderer`** whenever `crashEvents`, `notes`, or `courseGates` update. |
| **MEDIUM** | 4 | (4) `hologram_points.bin` has no CLI/post-train generator hook; (5) `hologram_points.py` `int64` cast overflow on `1e20` outlier splats; (6) `voxelMesher` main-thread fallback takes `289 ms` on `1.2M`-cell outdoor grids; (7) `Heading-Up` raster rotation sign & `Auto-Peel` thin-wall behavior need live visual verification. |
| **LOW** | 1 | (8) `CrashTracker` merges consecutive `NaN` `pointEnu` contacts silently (`NaN > 0.5 === false`). |

---

## 2. Stress Test Results (Measured Outputs)

### A. Python Stress Tests (`tests/api` + `hologram_points.py`)

| Test Case | Measured Result | Verdict |
| :--- | :--- | :--- |
| Full `tests/api` suite | **`50 passed in 14.00 s`** | **PASS** |
| Empty PLY (`0` vertices) | `count=0`, `bytes=8` (valid `D2MP` header) | **PASS** |
| NaN / ±Inf / extreme `SH0=999` / `opacity=1000` | Filtered to `count=1`, `rgb=[[255, 0, 128]]` (clamped cleanly) | **PASS** |
| **500,000-point** 3DGS PLY extraction | `count=120,000`, **`0.430 s`**, **`1.80 MB`** | **PASS** |
| Truncated `D2MP` with `uint32` count `0xFFFFFFFF` | Raised `ValueError: Invalid D2MP byte length: expected 64424509433, got 8.` | **PASS** |
| Extreme coordinate `1e20` | `RuntimeWarning: invalid value encountered in cast` at `hologram_points.py:137` | **BUG #5 (Medium)** |

### B. TypeScript Stress Tests (`esbuild` + Node `v24.11.1`)

| # | Test Case | Measured Result | Verdict |
| :--- | :--- | :--- | :--- |
| 1 | `CrashTracker` 50,000-tick continuous wall slide | **`45.7 ms`** (`< 0.001 ms/tick`), `total=1`, `crashes=1`, `historyLen=1` | **PASS** |
| 2 | `CrashTracker` **45° diagonal voxel wall** (20 frames, alternating `[0,-1,0]` / `[-1,0,0]`) | **`totalCount=20`** *(expected `1`)* | **BUG #1 (High)** |
| 3 | `CrashTracker` `maxHistory=0` + `NaN` + backward `nowMs` | `total=1`, `eventsLen=0` (did not crash) | **PASS** |
| 4 | `CrashTracker` repeated `NaN` `pointEnu` (50 ms apart) | `total=1` (silently merged via `NaN > 0.5 === false`) | **BUG #8 (Low)** |
| 5 | **1.2M-cell** outdoor grid (`200×200×30`) | `bounds=20.6 ms`, `minimap=9.7 ms` (`walls=1975`), `voxelMesher=289.2 ms` (`811,800 → 1,720` tris, **`99.8%` reduction**, `169` chunks) | **PASS** *(worker)* / **WARN** *(fallback)* |
| 6 | Teleport click at `(0,0)` inside **thick `5m×5m×4m` building** | `resolved=[0, 0, 3.3]`, **`STILL_SOLID=true`** | **BUG #2 (High)** |
| 7 | `Heading-Up` `worldToCanvas ↔ canvasToWorld` at `0.0001 px/m` | Round-trip error **`1.14e-10 m`** | **PASS** |
| 8 | Truncated `D2MP` `uint32` overflow (`0xFFFFFFFF`) | Threw `Invalid D2MP byte length: expected 64424509433, got 8.` | **PASS** |
| 9 | Solid `4×4×4` cube with negative origin `[-2, -3, -4]` | `768 → 12` tris (**`98.4%`**), **`0` flipped windings** | **PASS** |
| 10 | `18×18×18` solid cube across `16×16×16` chunk seams | `69,984 → 48` tris (**`99.9%`**), `8` chunks, `0` hidden interior faces | **PASS** |

---

## 3. Detailed Bug & Finding Register

### BUG #1 — `CrashTracker` Counts 20 Crashes on a Diagonal Voxel Wall Scrape *(HIGH)*
- **Where:** [`frontend/src/viewer/crashTracker.ts`](../../../frontend/src/viewer/crashTracker.ts) (`canContinueEpisode`, `normalBreakDeg: 45`).
- **Root Cause:** Sliding along a 45° diagonal wall represented by axis-aligned `20 cm` voxels causes `CollisionWorld.resolveSphere()` normals to alternate between `(0, -1, 0)` and `(-1, 0, 0)` (**90° flip** every voxel step). That exceeds `normalBreakDeg = 45°`, opening a brand-new crash episode every frame (`20` counts for one smooth scrape).
- **Recommended Fix (`M4.5.1`):**
  1. Keep `normalBreakDeg` strict for `source === "hitbox"` (smooth analytical boxes).
  2. For `source === "voxel"` + `surfaceClass === "wall"`, track a short exponential moving average (or compare against the last 2–3 normals / require a spatial or cooldown break rather than a single-frame `90°` step flip), **or** raise `voxelWallNormalBreakDeg` when both contacts are vertical walls (`|nz| <= 0.7`) moving continuously within `spatialBreakM`.
  3. Add the diagonal-wall oscillation case as a permanent regression test in `crashTracker.test.ts`.

### BUG #2 — `resolveTeleportTarget` Leaves Drone Trapped Inside Thick Buildings *(HIGH)*
- **Where:** [`frontend/src/viewer/minimapModel.ts`](../../../frontend/src/viewer/minimapModel.ts) (`resolveTeleportTarget`).
- **Root Cause:** Iterating `resolveSphere()` 4 times pushes at most `4 × 0.45 m = 1.8 m`. Clicking near the center of a `5 m × 5 m` building fails to escape (`STILL_SOLID = true`). Worse, because `z` may be closer to the roof than the sides (or clamped to `maxSafeZ`), it can push vertically onto the roof instead of horizontally into open space.
- **Recommended Fix (`M4.5.1`):**
  - If `collisionWorld.isPointSolid(raw)` (or after 1 push still inside), run a fast **expanding XY spiral / BFS ring search** (`step = 0.5 m`, up to `6 m` radius) at `targetZ` to find the nearest guaranteed-free open coordinate (falling back to the nearest `path.json` point if surrounded).

### BUG #3 — `HologramOverview3D` Destroys & Recreates `WebGLRenderer` on Live Updates *(HIGH)*
- **Where:** [`frontend/src/components/HologramOverview3D.tsx`](../../../frontend/src/components/HologramOverview3D.tsx) (main `useEffect` dependency array).
- **Root Cause:** `[trajectory, sceneBounds, collisionWorld, greedyMesh, floorPlanUrl, floorPlanMeta, hologramPointsBuffer, courseGates, notes, crashEvents]` are all in the **renderer creation** `useEffect`. Whenever `crashEvents`, `notes`, or `courseGates` updates while the overview is open, Three.js tears down and rebuilds the entire WebGL2 context, resetting the user's orbit camera angle and re-uploading textures/buffers.
- **Recommended Fix (`M4.5.2`):**
  - Decouple the `WebGLRenderer`, camera, orbit state, and `scene` lifecycle from dynamic marker updates (`crashEvents`, `notes`, `courseGates`) by putting each dynamic group in its own lightweight `useEffect` that only updates that group's children.

### BUG #4 — `hologram_points.bin` Has No CLI / Pipeline Hook *(MEDIUM)*
- **Where:** [`src/d2m/collision/hologram_points.py`](../../../src/d2m/collision/hologram_points.py) and [`src/d2m/collision/cli.py`](../../../src/d2m/collision/cli.py).
- **Impact:** Feature works end-to-end in unit tests and degrades gracefully (`404` ignored) in `HologramOverview3D`, **but** newly built scenes never get `hologram_points.bin` automatically yet.
- **Recommended Fix (`M4.5.2`):** Add a pure-CPU subcommand `d2m-collision hologram <run_dir>` (or optional flag inside `d2m-collision build`) — zero conflict with `unified-engine` (`worker.py` untouched).

### BUG #5 — `hologram_points.py` `int64` Cast Overflow on Outlier Splats *(MEDIUM)*
- **Where:** [`src/d2m/collision/hologram_points.py`](../../../src/d2m/collision/hologram_points.py#L137).
- **Root Cause:** `np.floor(xyz / voxel_m).astype(np.int64)` emits `RuntimeWarning: invalid value encountered in cast` for outlier coordinates like `1e20` (typical of far-away skybox/floater splats).
- **Recommended Fix (`M4.5.2`):** Reject extreme spatial outliers before voxel hashing (e.g., keep points within `|coord| < 1e4` m or robust percentile clip `p0.1..p99.9` + guard before `astype(np.int64)`).

### BUG #6 — `voxelMesher` Synchronous Fallback Exceeds `100 ms` on `1.2M`-Cell Grids *(MEDIUM)*
- **Where:** [`frontend/src/viewer/voxelMesher.ts`](../../../frontend/src/viewer/voxelMesher.ts) & [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx).
- **Measured:** `200×200×30` (`1.2M` cells) takes **`289.2 ms`**. In normal browsers the Web Worker runs this cleanly off the main thread (`voxelMesher.worker.ts`), so UI stays smooth; only the synchronous fallback stalls briefly.
- **Recommended Fix:** Optional — acceptable as-is because Worker is primary, or skip empty `16×16×16` chunks with a coarse occupancy pass if fallback speed matters.

### BUG #7 — Unverified Live WebGL2 & Canvas Visual Items *(MEDIUM — Live QA)*
Per the `PASS WITH CAVEATS` status across all four reports, these items still need a real human browser walkthrough on both an indoor and outdoor scene:
1. **`SceneMinimap` `Heading-Up` rotation sign:** verify raster image & North badge rotate in the exact opposite sense to drone yaw when turning left/right.
2. **`HologramOverview3D` `Auto-Peel` (`THREE.BackSide`):** verify hollow 1-voxel walls peel cleanly from outside *and* check whether looking from inside an enclosed room hides the wrong face.
3. **`SimOverlay3D` transparent Fresnel sorting:** verify `walls` (`renderOrder=1`, `depthWrite=false`) don't flicker against 3D racing gates or the Avata rival drone.
4. **HUD overlap check at `1280×720`:** verify `SceneMinimap`, `CrashBadge`, `HitboxLegend`, `FlightHud`, and `SimControlsDrawer` all have comfortable breathing room.

### BUG #8 — `CrashTracker` Silently Merges Consecutive `NaN` `pointEnu` Contacts *(LOW)*
- **Where:** [`frontend/src/viewer/crashTracker.ts`](../../../frontend/src/viewer/crashTracker.ts).
- **Root Cause:** `NaN > this.config.spatialBreakM` is `false`.
- **Recommended Fix (`M4.5.1`):** Sanitize `pointEnu` and `normalEnu` with `Number.isFinite()` checks at the top of `recordContacts()`, skipping malformed contacts cleanly.

---

## 4. Roadmap Review & Audit of `M4.1`–`M4.4` Reports

- **Report accuracy:** Every test count, build time, and scope claim in `M4_1_REPORT.md`–`M4_4_REPORT.md` matches actual executed runs cleanly, and all four reports honestly flagged L4 live visual verification as `PASS WITH CAVEATS`.
- **Merge safety vs. `unified-engine`:** **Excellent.** `git merge-tree --write-tree features origin/unified-engine` exits **`0`** with **zero** touched engine-owned paths (`native/`, `src/d2m/gs/`, `src/d2m/foveated/`, `src/d2m/api/worker.py`, `scripts/`, `start.bat`).
- **Missing test coverage noticed:** All `M4.x` tests are strong on unit/math/happy-path, but lacked adversarial geometry tests (diagonal voxel wall scrapes, thick `5 m` solid building teleports, outlier `1e20` PLY splats) — now captured above.

---

## 5. Recommended Next Fix Sprint (`M4.5.1`–`M4.5.2`)

1. **`M4.5.1` (High-Priority Bug Fixes — quick, isolated):**
   - Fix **BUG #1** (diagonal voxel wall normal hysteresis in `crashTracker.ts`).
   - Fix **BUG #2** (XY spiral free-space search in `resolveTeleportTarget`).
   - Fix **BUG #8** (finite `pointEnu`/`normalEnu` guard in `crashTracker.ts`).
   - Add permanent regression tests for all 3.
2. **`M4.5.2` (Hologram Polish & Outlier Hardening):**
   - Fix **BUG #3** (split dynamic marker groups out of `HologramOverview3D` renderer `useEffect`).
   - Fix **BUG #5** (outlier guard in `hologram_points.py`).
   - Add optional **BUG #4** CLI subcommand `d2m-collision hologram <run_dir>`.
3. **`M4.5.3` (Live Visual QA Checklist):**
   - Run `start.bat` on 1 indoor + 1 outdoor scene and check all 4 items in **BUG #7**.
