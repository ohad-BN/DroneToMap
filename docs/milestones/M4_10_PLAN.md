# M4.10 Plan — Photoreal 3DGS Miniature Diorama Overview, All-Axis Slicing & Sky/Cloud Filtering

> **Status:** Completed  
> **Depends On:** M4.8 (`M4_8_REPORT.md` PASS), M4.9 (`M4_9_REPORT.md` PASS — local uncommitted)  
> **Skills Loaded:** `docs/MILESTONE_PLAYBOOK.md` (Template A)  
> **Target VRAM Ceiling:** `0 MB` backend (100% CPU diorama extractor); browser WebGL2 `< 1.5 GB` (`diorama.splat` ~10–14 MB vs `splat.ply` 400–590 MB)

## 1. Objective & Scope

Replace the heavy, hitbox-cluttered point-cloud overview (`HologramOverview3D`) with a **fast, photoreal 3DGS tabletop miniature diorama** powered by the already-installed `@sparkjsdev/spark` (`2.5.0`) WebGL2 renderer — with **zero new npm/pip dependencies**, **full cross-OS support** (Windows / Linux / macOS Apple Silicon), **all-axis camera & slicing controls** (`Z` watermelon default + `X`, `Y`, and `Box` crop), and a **two-stage sky / cloud / floater elimination pipeline** so skies, clouds, mist, and stray air specks never block the model from above.

- **In Scope:**
  1. **Backend CPU-only sky/cloud-stripped `diorama.splat` + `diorama_meta.json` extractor** (`src/d2m/collision/diorama_splat.py`) with 5 measurable filtering stages: tight XY/Z playable envelope, low-opacity haze strip, giant bloated cloud/sky splat strip, overhead zenith sky-color strip, and 3D grid-density isolated-speck removal; capped to `<= 450,000` crisp surface splats (~14.4 MB).
  2. **CLI + Worker + Viewer API wiring** (`d2m-collision diorama`, non-fatal worker step after `tactical-map`, `GET /api/viewer/{job_id}/diorama-splat`, `GET /api/viewer/{job_id}/diorama-meta`, `has_diorama_splat` / `has_diorama_meta` bundle flags, `docs/api/openapi.json` refresh).
  3. **Fast Photoreal Spark `SplatMesh` + `SplatEdit` GPU Cropping & All-Axis Slicing** (`frontend/src/viewer/dioramaModel.ts`, rewritten `HologramOverview3D.tsx`):
     - Opens in `< 150 ms` to an interactive framed pedestal while streaming `diorama.splat` (~10–14 MB; falls back cleanly to `scene.splat` → `splat.ply` → `hologram_points.bin` on legacy un-upgraded runs).
     - **Sky/Bounds Crop (`SplatEdit` + `SplatEditSdfType.BOX`, `invert: true`)** ON by default — clips any remaining sky, clouds, horizon shells, or underground noise in real time even on raw `scene.splat` / `splat.ply` fallbacks.
     - **All-Axis Slicing (`Z` | `X` | `Y` | `Box`)** via Spark `SplatEdit` + `SplatEditSdfType.PLANE` (`MULTIPLY`, `opacity: 0`, tunable `softEdge`): default `Z` top-to-bottom "watermelon" slider (`0%–100%`), `Flip` (keep top vs bottom), presets (`Dollhouse`, `50%`, `1.5m`, `Full`), and a subtle translucent cut-plane rim indicator.
     - **Hitboxes OFF by default**, removing the main-thread `EdgesGeometry` / greedy voxel mesher freeze! When toggled ON, reuse the already-decoded lightweight **`tsdf_mesh.bin` (`D2MM`)** with clean occluded outlines + OBBs (and no smeared purple floor slabs).
     - **Full 3D orbit / tilt / pan / zoom**, presets (`Iso`, `Top`, `Side`, `Drone`), golden flight path tube, drone marker, crash pins, and Click-to-Fly.
  4. **UI cleanup:** Hide `PlaybackDock` while `showMap3D` is open (eliminates the `Z-CUT` slider overlap from the screenshot), replace the cluttered floating white `floor_plan.png` card with a clean subtle charcoal plinth/grid matching the M4.9 teal/charcoal/white aesthetic (Floor Plan / Points kept as optional OFF-by-default toggles).
  5. **Upgrade all 5 cached runs** in `C:\d2m_cache\runs\` with `diorama.splat` + `diorama_meta.json`, plus visual quality audit (before/after filter counts + top-down/isometric/50%-sliced previews).

- **Out of Scope:**
  - Server-side CUDA diorama streaming (would break macOS/Linux/browser parity and add drag latency).
  - Re-training 3DGS models or modifying `splat.ply` / `scene.splat` (source exports stay untouched).
  - Solid watertight boolean mesh caps on the watermelon cut face (deferred unless user wants a follow-up — Spark soft-edge cut + glowing rim plane gives crisp cross-sections at 60 FPS with zero extra geometry pass).
  - Committing/pushing git changes (wait for explicit user instruction).

---

## 2. Two-Stage Sky, Cloud & Blocker Elimination Design

Why simple height cropping alone isn't enough in outdoor/mixed 3DGS scenes:
- `prof_demo_0006_0_340`'s collision grid stretches from `x ∈ [-19.6, 39.6]`, `y ∈ [-16.8, 66.6]`, `z ∈ [-17.0, +23.6]`, while the actual drone path lives in `x ∈ [-4.4, 24.1]`, `y ∈ [-1.5, 51.1]`, `z ∈ [-1.7, 8.15]`. Giant sky/cloud Gaussians (1–50 m wide) and misty low-opacity specks sit both **outside** and **directly above** the building.

### Stage 1 — CPU Pre-Filter (`diorama.splat`, ~10–14 MB, runs once per scene)
Reads `scene.splat` (preferred, 48–61 MB; falls back to `splat.ply` when `scene.splat` is absent, e.g. `spirula_0006_full`), `path.json`, optional `collision_meta.json` + `collision_grid.bin`, and optional `tactical_map.json`:

| Filter | Default Rule | What It Removes |
|---|---|---|
| **1. Tight Playable Envelope (XY + Z)** | Union of `path.json` XY padded by `6.0 m` (clamped by `tactical_map` bounds + `4.0 m` when available); `z ∈ [floor_z - 0.6 m, z_cap]` where indoors `z_cap = ceiling_z + 0.6 m`, outdoors `z_cap = min(path_max_z + 4.0 m, solid_p98_z + 1.5 m)` | Far-field sky domes, horizon haze, distant hills/trees outside the scene, underground inverted floaters |
| **2. Low-Opacity Haze Strip** | Drop `alpha < 0.14` (stricter than export's `0.02`) | Semi-transparent clouds, fog sheets, blurry air mist |
| **3. Oversized Blob Strip** | Drop `max(scale_x, scale_y, scale_z) > max_scale_m` (`0.75 m` outdoors / `0.55 m` indoors) **or** extreme flat cloud sheets (`max_scale > 0.35 m` and `z > path_p75_z + 1.0 m` and `alpha < 0.45`) | Giant bloated sky/cloud Gaussians that hang overhead and occlude the diorama |
| **4. Zenith Sky-Color Strip** | Strictly above `sky_gate_z = max(floor_z + 3.0 m, path_p75_z)`: drop blue sky (`B > R + 0.08` and `B > 0.42`) **or** washed-out white/grey cloud (`min(R,G,B) > 0.78` and `max(R,G,B) - min(R,G,B) < 0.12`) unless supported near solid voxels | Blue sky patches and white clouds directly inside the XY crop box above the scene without touching brick/wood/cars/foliage |
| **5. Isolated Floater Strip** | Hash remaining points into `0.40 m` 3D cells; drop points whose cell + 26-neighbor count `< 3` | Detached floating white/grey air dust dots above the roof/courtyard (visible in current screenshot!) |
| **6. Crisp Surface Cap** | Cap to `450,000` splats sorted by **crisp importance** `alpha / (1.0 + max_scale)` (NOT `scale.prod() * alpha`, which prefers giant blurry blobs!) | Keeps walls, windows, cars, trees sharp while shrinking file to `<= 14.4 MB` |

Records every dropped count in `diorama_meta.json` (`counts.raw`, `dropped_bounds`, `dropped_opacity`, `dropped_scale`, `dropped_sky_color`, `dropped_isolated`, `dropped_cap`, `kept`, `crop_bounds_enu`, `floor_z`, `ceiling_z`, `is_indoor`, `source_file`).

### Stage 2 — Real-Time GPU `SplatEdit` Guardrails (Inside Spark WebGL2)
Verified directly against installed `@sparkjsdev/spark@2.5.0` (`dist/spark.module.js`):
1. **Coordinate Alignment:** Wrap `SplatMesh` inside `enuRoot` with `enuRoot.rotation.x = -Math.PI / 2`, mapping ENU `(x, y, z)` → Three.js Y-up `(x, z, -y)` identically to `tsdf_mesh.bin`, `collisionWorld`, `path.json`, and `enuToThree`.
2. **Outer Crop Edit (`cropEdit` — `SplatEdit` with `SplatEditSdfType.BOX`, `invert: true`, `MULTIPLY`, `color: white`, `opacity: 0`):**
   - `sdf.scale` holds **half-extents** `(hx, hy, hz)` (verified in `encodeSdf` & `SDF_TYPE_BOX` GLSL — NOT full size!).
   - With `Sky Crop` **ON** (default), clips everything outside `cropBounds` — guarantees clean dioramas even on fallback `scene.splat` / `splat.ply` runs without `diorama.splat`!
   - In **`Box` slice mode**, the user's `X/Y/Z` min/max sliders drive this exact same `BOX` SDF directly on the GPU.
3. **Active Slice Edit (`sliceEdit` — `SplatEdit` with `SplatEditSdfType.PLANE`, `MULTIPLY`, `color: white`, `opacity: 0`, `softEdge: 0.08`):**
   - Spark erases `sdfPos.z < 0` when `invert = false`:
     - **`Z` axis (Top↔Bottom watermelon):** `rotation.set(+Math.PI / 2, 0, 0)` (local `+Z` points `-Y` down → erases everything *above* cut height; `flip` sets `invert = true` to keep the top shell!).
     - **`X` axis (East↔West):** `rotation.set(0, -Math.PI / 2, 0)` (local `+Z` points `-X` → erases `x > cutX`).
     - **`Y` axis (North↔South):** `rotation.set(0, 0, 0)` (local `+Z` points `+Z_three`, i.e. `-Y_enu` → erases `y_enu > cutY_enu`).

---

## 3. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
|---|---|---|---|
| `diorama.splat` | `d2m.collision.diorama_splat` | Browser Spark `SplatMesh` | `<run>/diorama.splat` (standard 32-byte `.splat`: `<f4[3] pos, <f4[3] scale, u1[4] rgba, u1[4] rot`) |
| `diorama_meta.json` | `d2m.collision.diorama_splat` | API + `dioramaModel.ts` | `<run>/diorama_meta.json` (`version: 1`, `source_file`, `is_indoor`, `floor_z`, `ceiling_z`, `crop_bounds_enu`, `default_cut_z`, `counts`, `params`) |
| `GET /api/viewer/{job_id}/diorama-splat` | `routes_viewer.py` | `frontend/src/api/client.ts` | Binary `application/octet-stream` (ETag/size-friendly static file response) |
| `GET /api/viewer/{job_id}/diorama-meta` | `routes_viewer.py` | `frontend/src/api/client.ts` | JSON `DioramaMeta` |
| `ViewerBundleResponse.has_diorama_splat` / `has_diorama_meta` | `routes_viewer.py` | `ViewerPage.tsx` | Optional `boolean` flags (default `false`) |
| `d2m-collision diorama <scene>` | `d2m.collision.cli` | `worker.py` / manual upgrade | CPU-only, non-fatal, `0 MB VRAM` |

---

## 4. Phases, Sub-Phases & Execution Agenda

### Phase M4.10.P1 — Backend Sky-Free Diorama Splat Extractor & API
#### Sub-Phase M4.10.P1.1 — Core Extractor (`diorama_splat.py`)
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/diorama_splat.py` — pure NumPy + optional `scipy.ndimage` (CPU-only, cross-OS):
     - Readers for both 32-byte `.splat` (preferred — fast ~50 MB read) and binary little-endian 3DGS `.ply` (fallback for `spirula_0006_full`, reuses existing SH→RGB/sigmoid logic).
     - `compute_diorama_bounds(path_xyz, collision_meta, tactical_map, *, margin_xy_m, floor_pad_m, roof_pad_m)` → `DioramaBounds` (tight XY/Z, `is_indoor`, `floor_z`, `ceiling_z`).
     - `filter_diorama_splats(...)` applying the 5 sky/cloud/floater filters + crisp-importance cap (`max_splats=450_000`), returning filtered arrays + exact per-filter drop counts.
     - `write_diorama_artifacts(scene_dir, out_dir=None, ...)` writing `diorama.splat` + `diorama_meta.json` atomically (`tempfile` + `os.replace`).
  2. `[NEW]` `tests/unit/test_diorama_splat.py` — synthetic tests covering `.splat` & `.ply` parsing, bounds clamping, sky-blue/white cloud removal above `sky_gate_z` (and preserving blue/white objects near floor level!), giant bloated Gaussian removal, isolated floating speck removal, crisp-importance cap preference, empty-input handling, and atomic output schema.
- **VRAM / Runtime Budget:** `0 MB VRAM`, `< 3.5 s` CPU for a 1.6M-splat `scene.splat` (~8 s for 590 MB `splat.ply`).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_diorama_splat.py -q`

#### Sub-Phase M4.10.P1.2 — CLI, Worker & FastAPI Endpoints
- **Agenda:**
  1. `[MODIFY]` `src/d2m/collision/cli.py` — add `diorama` subcommand (`scene_dir`, `--out-dir`, `--max-splats`, `--min-opacity`, `--max-scale`, `--margin-xy`, `--keep-sky`).
  2. `[MODIFY]` `src/d2m/api/worker.py` — add non-fatal `diorama` step right after `tactical-map` inside `_run_collision_extras` (guarded by `_should_cancel()`).
  3. `[MODIFY]` `src/d2m/api/schemas.py` — add `DioramaMeta` (or dict-compatible schema) + `has_diorama_splat: bool = False`, `has_diorama_meta: bool = False` on `ViewerBundleResponse`.
  4. `[MODIFY]` `src/d2m/api/routes_viewer.py` — expose `GET /api/viewer/{job_id}/diorama-splat` (via `FileResponse` for zero double-buffering) and `GET /api/viewer/{job_id}/diorama-meta`, plus bundle flags in both bundle paths.
  5. `[NEW]` `tests/api/test_diorama_api.py` & `[MODIFY]` `tests/unit/test_m2_4_tiers_and_api.py` — API 200/404 contract + worker invocation order assertions.
  6. Refresh `docs/api/openapi.json` via `C:\d2m_cache\venv\Scripts\d2m-api.exe openapi --out docs/api/openapi.json`.
- **VRAM / Runtime Budget:** `0 MB VRAM`, `< 5 s` pytest.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/test_diorama_api.py tests/unit/test_m2_4_tiers_and_api.py -q`

### Phase M4.10.P2 — Frontend Diorama Math & Photoreal Spark Overview
#### Sub-Phase M4.10.P2.1 — Pure Diorama Geometry & Slicing State (`dioramaModel.ts`)
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/dioramaModel.ts`:
     - `SliceAxis = "z" | "x" | "y" | "box"`.
     - `resolveDioramaCropBox(meta, sceneBounds)` → Three.js Y-up `center`, `halfExtents` (exact `SplatEditSdfType.BOX` scale!), and ENU ranges.
     - `computePlaneSliceTransform(axis, frac01, cropBounds, flip)` → exact Three.js `position`, `rotationEuler` (`[rx, ry, rz]`), `invert`, and `cutValueEnu` + `labelM`.
     - `computeBoxSliceTransform(ranges01, cropBounds)` → exact `center` + `halfExtents` for 6-sided box crop.
     - `defaultSliceState(meta, sceneBounds)` → `axis: "z"`, `flip: false`, indoor default at `ceiling_z - 0.35 m` (converted to `0..1` slider fraction), outdoor default at `1.0` (sky already stripped!).
     - `selectDioramaAssetUrl(jobId, flags)` → prefers `diorama-splat`, then `scene.splat`, then `splat.ply`.
  2. `[NEW]` `frontend/src/viewer/__tests__/dioramaModel.test.ts` — verify ENU↔Three plane normals/signs (`Z` cuts above, `X` cuts east, `Y` cuts north, `flip` inverts), half-extents (`2 * scale === size`), fraction clamping, indoor default cut height, and fallback URL priority.
  3. `[MODIFY]` `frontend/src/api/types.ts` & `frontend/src/api/client.ts` — `DioramaMeta`, bundle flags, `viewerDioramaSplatUrl(jobId)`, `getViewerDioramaMeta(jobId)`.
- **VRAM / Runtime Budget:** Pure TS, runs in `< 1 s`.
- **Verification Command:** `npm --prefix DroneToMap(360MoreBetter)\frontend test -- dioramaModel`

#### Sub-Phase M4.10.P2.2 — Rewrite `HologramOverview3D.tsx` as Photoreal Spark 3DGS Diorama
- **Agenda:**
  1. `[MODIFY]` `frontend/src/components/HologramOverview3D.tsx`:
     - Instant dark charcoal pedestal + subtle architectural grid + golden flight path (`< 100 ms` first paint — **zero** `EdgesGeometry` freeze!).
     - Mount `SparkRenderer` + `SplatMesh` inside `enuRoot` (`rotation.x = -Math.PI / 2`) loading `dioramaSplatUrl` (fallback `scene.splat` / `splat.ply`, or `hologram_points.bin` only if no splat URL exists or Spark init fails) with non-blocking thin loading progress pill.
     - Attach **two** `SplatEdit` nodes (`cropEdit` `BOX` `invert: true` for Sky Crop ON by default; `sliceEdit` `PLANE` for `Z`/`X`/`Y` slicing, driven smoothly at 60 FPS inside `useEffect`/refs without recreating WebGL context!) plus a subtle translucent glowing cut-plane rim rectangle at the active slice height/position.
     - **Hitboxes layer OFF by default:** when toggled ON, render lightweight **`tsdfSurfaceMesh`** (`D2MM` Surface Nets mesh) with clean outline shader + OBB wireframe boxes (NO greedy voxel mesh rebuild, NO smeared purple floor slabs!).
     - **Optional layers OFF by default:** `Floor Plan`, `Points` (`D2MP`). **ON by default:** `Sky Crop`, `Path`, `Crashes`, `Base`.
     - **Controls Dock (`fixed bottom-5`, clean charcoal/teal/white palette matching M4.9):**
       - Axis tabs: **`Z` | `X` | `Y` | `Box`**
       - In `Z`/`X`/`Y`: smooth **`0%–100%`** slider + meters readout + **`Flip`** button + presets (`Dollhouse`, `50%`, `1.5m`, `Full`).
       - In `Box`: compact dual min/max sliders for `X`, `Y`, `Z` to peel walls from any side.
       - Layer pills: `Sky Crop`, `Hitboxes`, `Path`, `Crashes`, `Base`, `Plan`.
       - Camera presets: `Iso`, `Top`, `Side`, `Drone`, plus `Close` (`X`) and Click-to-Fly onto the active slice plane (using `cutValueEnu` height when slicing `Z` so clicking inside a sliced room drops you right into that room!).
     - **Clean WebGL lifecycle:** `mesh.dispose()`, `spark` cleanup, `renderer.dispose()`, **`renderer.forceContextLoss()`** on unmount to keep GPU RAM spotless alongside `BrowserScene`.
     - **Graceful `ResizeObserver` + `contextlost` fallback** (if browser denies WebGL2 context creation, drop cleanly to informative error banner instead of blank screen).
  2. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`:
     - **Stop triggering greedy voxel mesher when `showMap3D` opens** if `tsdfMeshRef.current` exists or hitboxes are OFF inside the overview (eliminates the ~5s main-thread stall!).
     - Pass `dioramaSplatUrl`, `dioramaMeta`, `tsdfSurfaceMesh`, and `fallbackSplatUrl` into `HologramOverview3D`.
     - **Hide `PlaybackDock` while `showMap3D` is open** (matches `viewerMode === "simulator"` and completely fixes the `Z-CUT` bar overlap!).
     - Also avoid fetching `hologram_points.bin` eagerly when `hasDioramaSplat` is true (save bandwidth/RAM).
     - Note for browser-mode GPU memory: pause `BrowserFrameClient` rendering while `showMap3D` is open (`dirtyRef` paused, already `invisible`) so the laptop GPU only animates the diorama at 60 FPS!
  3. `[MODIFY]` `frontend/src/components/__tests__/HologramOverview3D.test.tsx` — test default state (Hitboxes OFF, Sky Crop ON, Axis `Z`), axis switching (`X`/`Y`/`Box`), Flip button, `50%` preset, and clean close callback (gracefully handles jsdom missing WebGL2).
- **VRAM / Runtime Budget:** Single Spark diorama scene (~10–14 MB `.splat`, ~150–350 MB decoded GPU buffers on laptop GPU).
- **Verification Command:** `npm --prefix DroneToMap(360MoreBetter)\frontend run typecheck; npm --prefix DroneToMap(360MoreBetter)\frontend test; npm --prefix DroneToMap(360MoreBetter)\frontend run build`

### Phase M4.10.P3 — Real-Run Upgrade, Sky/Cloud Audit & Documentation
#### Sub-Phase M4.10.P3.1 — Upgrade 5 Cached Runs & Visual Filter Audit
- **Agenda:**
  1. Run `C:\d2m_cache\venv\Scripts\python.exe -m d2m.collision.cli diorama <run>` across all 5 cached runs (`pr2_0006_120_240_47k_3m`, `pr2_0006_120_240_47k_3m_1024`, `prof_demo_0006_0_340`, `spirula_0006_120s`, `spirula_0006_full`).
  2. Log real runtime, output size (`MB`), kept splat count, and exact per-filter drop percentages (`bounds`, `opacity`, `scale`, `sky_color`, `isolated`, `cap`).
  3. Render quick CPU matplotlib/PIL orthographic top-down + side cross-section + 50% Z-slice previews of `prof_demo_0006_0_340` and `spirula_0006_120s` into scratch dir and inspect them visually with `read_file` to confirm sky/clouds/floating air dust are gone and building walls/cars/trees remain intact!
  4. Write `docs/milestones/M4_10_REPORT.md` (Template B) and update `docs/CLI.md` / `docs/README.md`.
- **VRAM / Runtime Budget:** `0 MB VRAM`, ~20–40 s total across all 5 runs.
- **Verification Command:** Verify `diorama.splat` & `diorama_meta.json` exist on all 5 runs with `size_mb <= 15.0 MB` and inspected preview PNGs clean.

---

## 5. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
|---|---|---|
| **L1 Unit** | `pytest tests/unit/test_diorama_splat.py tests/api/test_diorama_api.py tests/unit/test_m2_4_tiers_and_api.py -q` + `vitest` (`dioramaModel`, `HologramOverview3D`, full frontend suite) | 100% pass, `typecheck` 0 errors, `vite build` succeeds |
| **L2 Math/Geom** | Unit tests verifying `enuRoot` (`-90° X`) ↔ `enuToThree`, `SDF_TYPE_BOX` half-extents (`2 * scale === size`), `SDF_TYPE_PLANE` normal/flip signs on `Z`/`X`/`Y`, and `resolveDioramaCropBox` finite non-degenerate bounds | Exact match `< 1e-5` tolerance, zero NaN/Inf |
| **L3 VRAM / GPU** | Backend extractor peak VRAM = `0 MB`; browser diorama loads `<= 14.4 MB` `diorama.splat` with clean `forceContextLoss()` on close | Well below `7,200 MB` hard cap; zero leaked WebGL contexts |
| **L4 Real-Data Integration** | Run `diorama` CLI on all 5 cached runs (`scene.splat` + `splat.ply` fallback on `spirula_0006_full`), plus visual PNG audit of `prof_demo_0006_0_340` & `spirula_0006_120s` (top, side, 50% slice) | All 5 succeed; sky/clouds/air specks removed, structure intact |
| **L5 Regression** | Full backend `pytest` smoke on viewer/collision/API tests + full frontend `vitest` + `vite build`; compare open-time work (no greedy mesher / no `EdgesGeometry` on overview open) and file size (`diorama.splat` ~14 MB vs `splat.ply` 400–590 MB) | Zero regressions; `~30×` smaller payload & instant modal paint |

---

## 6. Exit Gates (Pass/Fail)
- [x] `diorama.splat` + `diorama_meta.json` generated cleanly on all 5 cached runs (both `.splat` and `.ply` paths, including `spirula_0006_full` and automatic fallback for unaligned `spirula_0006_120s/scene.splat`).
- [x] Each `diorama.splat` is `<= 15.0 MB` (`13.73 MB`, `450,000` splats) with sky dome, oversized cloud blobs, low-opacity haze, overhead zenith sky-color splats, and isolated air specks filtered and logged.
- [x] Visual preview inspection confirms zero floating white cloud/dust canopy blocking `prof_demo_0006_0_340`, `spirula_0006_120s`, `spirula_0006_full`, or `pr2_0006_120_240_47k_3m` from above, and building walls/cars/ground remain crisp.
- [x] Opening `showMap3D` never invokes `EdgesGeometry` or greedy voxel meshing when `tsdf_mesh.bin` exists or Hitboxes are OFF.
- [x] Default overview state shows photoreal 3DGS miniature with **Sky Crop ON**, **Hitboxes OFF**, **`Z` axis slider (`0%–100%`)**, and **no `PlaybackDock` overlap**.
- [x] `Z`, `X`, `Y`, `Flip`, and `Box` slicing transforms pass L2 math tests; `Spark` `SplatEdit` + `SplatEditSdf` wired with `forceContextLoss()` disposal.
- [x] Full backend targeted tests, frontend `typecheck`, `vitest`, and `vite build` pass green.

---

## 7. Risks & Re-Plan Triggers
- **Risk 1 — Sky-color heuristic clips legitimate blue cars, pools, or white painted roofs:**
  - *Mitigation:* Gate sky-color stripping strictly above `sky_gate_z = max(floor_z + 3.0 m, path_p75_z)` (never touch ground/street level!) AND expose `--keep-sky` escape hatch.
  - *Re-plan trigger:* If visual preview audit on `prof_demo_0006_0_340` or `spirula_0006_120s` shows visible holes in roofs/upper facades → tighten saturation/height gate using `collision_grid` solid-surface proximity check.
- **Risk 2 — `SplatMesh.editable` or `SplatEdit` scene traversal quirk in Spark `2.5.0`:**
  - *Mitigation:* Put `cropEdit` and `sliceEdit` as **global** `SplatEdit` siblings of `enuRoot` directly under `scene` (matching `if (!splatMesh)` branch verified in `spark.module.js:12194`!), and call `spark.update()` / verify world-space matrix updates whenever sliders move.
  - *Re-plan trigger:* If `SplatEdit` does not clip `SplatMesh` during live browser testing → attach edits as children with `mesh.editable = true` and `mesh.edits = [cropEdit, sliceEdit]` (local-edit path in `spark.module.js:12215`) or apply custom `dyno` shader clip modifier directly on `SplatMesh`.
- **Risk 3 — Dual WebGL2 contexts on integrated GPUs (macOS/laptop) when `BrowserScene` is also mounted:**
  - *Mitigation:* `diorama.splat` is tiny (~14 MB), `BrowserFrameClient` pauses rendering while `showMap3D` is open, and `HologramOverview3D` calls `forceContextLoss()` on close.
  - *Re-plan trigger:* If user reports WebGL context loss or stutter on close/re-open → temporarily park/dispose `BrowserScene` on overview open and re-init on close (one active WebGL context at a time).
