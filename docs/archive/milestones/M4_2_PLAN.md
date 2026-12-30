# M4.2 Plan — Whole-Scene Informational Minimap

> **Status:** Completed  
> **Branch:** `features` (post-`M4.1` commit `9363268`)  
> **Depends On:** `M4.1` ([`M4_1_REPORT.md`](M4_1_REPORT.md) — `CrashSnapshot` / `CrashEvent[]`), `V3` (`M3.3` `CollisionWorld`, `M3.4` `FlightHud`), [`V4_FEATURES_ROADMAP.md`](V4_FEATURES_ROADMAP.md)  
> **Skills Loaded:** [`.agents/skills/milestone-planner/SKILL.md`](../../../.agents/skills/milestone-planner/SKILL.md)  
> **Target VRAM Ceiling:** `0 MB` additional GPU VRAM (pure browser Canvas2D/TS + tiny read-only JSON metadata route; hard project cap: `7,200 MB`)  
> **Cross-Engine / Cross-OS Scope:** Engine-agnostic (`unified-engine` Spirula + native/Python); zero CUDA/PyTorch/native edits; Windows/macOS/Linux browser-identical; graceful fallback when `floor_plan.png` / `floor_plan.json` are absent.

---

## 1. Objective & Scope

Replace the legacy `144×144 px` circular `24 m` voxel-polling radar (`TacticalMinimap` inside `FlightHud.tsx`) with a **fast, precomputed, interactive whole-scene architectural minimap** modeled after indoor GPS-denied drone Ground Control Stations (GCS), visible across **Playback, Free Fly, and Simulator** modes.

### In Scope
1. **Minimal additive floor-plan metadata endpoint:** add `GET /api/viewer/{job_id}/floor-plan/meta` serving `floor_plan.json` (`origin`, `metres_per_px`, `width`, `height`, `floor_z`, `cut_z`, `area_m2`) with graceful `404` when absent, plus typed frontend `FloorPlanMeta` and `getViewerFloorPlanMeta()`.
2. **Shared spatial bounds & auto floor/ceiling detector (`frontend/src/viewer/sceneBounds.ts`):** compute tight occupied XY bounds (trimming empty `15 m` voxel padding), `floorZ`, `ceilingZ` (nullable outdoors), and `isIndoor` from `FloorPlanMeta` (when available) or a pure-CPU vertical voxel histogram relative to `path.json`. Reusable directly by `M4.4` 3D Hologram Overview.
3. **Precomputed 2.5D multi-layer architectural map model (`frontend/src/viewer/minimapModel.ts`):**
   - One-time projection (`< 25 ms`) from `CollisionWorld` into an RGBA pixel buffer (`Uint8ClampedArray`) — **zero per-frame voxel polling**:
     - **Structural walls:** columns with `≥ 3` solid voxels vertically in wall band `[floorZ + 0.4, min(ceilingZ - 0.3, floorZ + 2.4)]`.
     - **Low obstacles / furniture:** solid voxels in `[floorZ + 0.25, floorZ + 1.2]` (below wall threshold).
     - **Open flyable floor footprint:** solid floor support in `[floorZ - 0.4, floorZ + 0.35]` without blocking wall.
     - **Overhead / low-ceiling warning cells:** solid voxels in `[floorZ + 1.2, floorZ + 2.3]` without full wall span.
   - Exact invertible 2D camera transform (`worldToCanvas` ↔ `canvasToWorld`) supporting both **North-Up** (`rot = 0`) and **Heading-Up** (`rot = droneYaw`), zoom, pan, `Fit to Scene`, and `Center on Drone`.
   - Exact `floor_plan.png` crop alignment (`sourceRect = (0, 0, meta.width, meta.height)`) stripping the `70 px` footer added by [`src/d2m/gs/floor_plan.py`](../../../src/d2m/gs/floor_plan.py) (`annotate()`) so real floor-plan underlays match ENU coordinates with sub-centimetre accuracy.
   - Safe Click-to-Teleport helper (`resolveTeleportTarget(worldXY, currentZ, bounds, collisionWorld)`) nudging clicked positions away from walls via `CollisionWorld.resolveSphere()`.
   - Elevation status helper (`computeElevationStatus()`) reporting AGL, ceiling clearance, and green/yellow/red alert state.
4. **Interactive `SceneMinimap` React component (`frontend/src/components/SceneMinimap.tsx`):**
   - Available across **Playback, Free Fly, and Simulator** modes (hidden during `showMap3D`, `streetViewOpen`, `floorPlanOpen`).
   - **Compact docked card** (`~240×184 px` rectangular architectural frame + `26 px` right-side **Vertical Elevation Tape**) positioned cleanly at left below the top-left bar (`left-4 top-[4.25rem]` in Playback/Free, `left-4 top-[7.5rem]` in Simulator — zero overlap with `FoveatedHud`, `PlaybackDock`, `FlightHud`, or `SimControlsDrawer`), collapsible to a small `MINIMAP` pill.
   - **Expanded interactive panel** (`~460×360 px`) with mouse wheel zoom, drag pan, **North-Up ↔ Heading-Up** compass toggle, `Fit` / `Follow` buttons, auto-chosen metre scale bar (`1/2/5/10/20 m`), underlay selector (`Voxels` / `Floor Plan` / `Both` when `floor_plan.png` exists), and **Click-to-Teleport** (in Free Fly & Simulator modes).
   - Live vector overlays: recorded `path.json` centerline + coverage halo + `START`/`END`, explicit `hitboxes.json` polygons + micro-labels, active racing spline & gates, pinned `notes.json`, `M4.1` `crashSnapshot.events` (`×` pins colored rose/amber), live flight breadcrumb trail (`≤ 250` points), and drone chevron + FOV cone.

### Out of Scope (Deferred to Later Milestones)
- 3D polygonal wall meshes (`M4.3`).
- 3D hologram overview (`M4.4`).
- Modifying `src/d2m/gs/floor_plan.py`, `src/d2m/api/worker.py`, `native/`, or any training/reconstruction pipeline.
- Multi-floor floor-picker UI (deferred to `M4.4` Z-cutaway slice).

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Contract Summary |
| :--- | :--- | :--- | :--- |
| `GET /api/viewer/{job_id}/floor-plan/meta` | `routes_viewer.py` | `client.ts` → `ViewerPage.tsx` | Returns `FloorPlanMetaResponse` (`origin: [float, float]`, `metres_per_px: float`, `width: int`, `height: int`, `floor_z: float`, `cut_z: float`, `area_m2: float`); `404` when `floor_plan.json` is absent |
| `FloorPlanMeta` & `getViewerFloorPlanMeta()` | `types.ts`, `client.ts` | `ViewerPage`, `sceneBounds.ts`, `minimapModel.ts` | Strictly typed mirror of `FloorPlanMetaResponse` |
| `SceneBounds`, `computeSceneBounds()` | `sceneBounds.ts` | `minimapModel.ts`, `SceneMinimap.tsx`, **`M4.4` `HologramOverview3D.tsx`** | `{ minX, maxX, minY, maxY, minZ, maxZ, floorZ, ceilingZ: number \| null, isIndoor: boolean, centerXY, sizeXY }` |
| `MinimapLayer`, `MinimapRaster`, `MinimapViewState`, `ElevationStatus` | `minimapModel.ts` | `SceneMinimap.tsx` | Pure TS data structures & helpers: `buildMinimapRaster()`, `worldToCanvas()`, `canvasToWorld()`, `floorPlanWorldBounds()`, `chooseScaleBarMeters()`, `resolveTeleportTarget()`, `computeElevationStatus()` |
| `SceneMinimapProps` | `SceneMinimap.tsx` | `ViewerPage.tsx` | Accepts `sceneBounds`, `collisionWorld`, `trajectory`, `floorPlanUrl?`, `floorPlanMeta?`, `dronePos`, `droneYaw`, `viewerMode`, `breadcrumbs`, `crashEvents`, `notes?`, `course?`, `racingSpline?`, `courseProgress?`, `onTeleport?` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M4.2.P1 — Floor-Plan Metadata Route & Shared `sceneBounds.ts`

#### Sub-Phase M4.2.P1.1 — Additive `GET /api/viewer/{job_id}/floor-plan/meta` Endpoint & Client
- **Agenda:**
  1. `[MODIFY]` [`src/d2m/api/schemas.py`](../../../src/d2m/api/schemas.py) — add `FloorPlanMetaResponse` (`origin: tuple[float, float]`, `metres_per_px: float`, `width: int`, `height: int`, `floor_z: float`, `cut_z: float`, `area_m2: float`; `extra="allow"`).
  2. `[MODIFY]` [`src/d2m/api/routes_viewer.py`](../../../src/d2m/api/routes_viewer.py) — add additive `GET /{job_id}/floor-plan/meta` reading `floor_plan.json` from `_resolve_job_run_dir()`, validating finite JSON via `reject_nan_json()`, and returning `404` when missing.
  3. `[MODIFY]` [`frontend/src/api/types.ts`](../../../frontend/src/api/types.ts) & [`frontend/src/api/client.ts`](../../../frontend/src/api/client.ts) — export `FloorPlanMeta` and `getViewerFloorPlanMeta(jobId, signal?)`.
  4. `[NEW]` `tests/api/test_floor_plan_meta_api.py` (following [`tests/api/test_m3_3_collision_api.py`](../../../tests/api/test_m3_3_collision_api.py)) & `[MODIFY]` [`frontend/src/api/__tests__/client.test.ts`](../../../frontend/src/api/__tests__/client.test.ts) — test `200` valid metadata, `404` missing `floor_plan.json`, and frontend client parsing.
- **VRAM / Runtime Budget:** `0 MB` VRAM; pure JSON file read (`< 2 ms`).
- **Depends On:** None.
- **Verification Command:**
  ```powershell
  C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/test_floor_plan_meta_api.py; npm --prefix frontend test -- src/api/__tests__/client.test.ts
  ```

#### Sub-Phase M4.2.P1.2 — Shared `sceneBounds.ts` & Auto Floor/Ceiling Detection
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/sceneBounds.ts` — implement `computeSceneBounds(collisionWorld, pathPositions, floorPlanMeta?)`:
     - When `floorPlanMeta` is provided, anchor `floorZ = floorPlanMeta.floor_z`.
     - Otherwise, build a pure-CPU vertical voxel occupancy histogram around the `pathPositions` XY neighborhood (`0.2 m` / `voxelM` bins) to find the dominant floor peak below the path.
     - Detect `ceilingZ` above the path (indoor if `> 50%` of path sample columns have solid overhead voxels within `floorZ + 1.5` to `floorZ + 6.0 m`; otherwise `ceilingZ = null`, `isIndoor = false`).
     - Compute tight occupied XY bounds enclosing solid voxels (or path/boxes fallback when `collisionWorld` is null), trimming empty outer padding with a modest `1.0 m` margin.
  2. `[NEW]` `frontend/src/viewer/__tests__/sceneBounds.test.ts` — test indoor box room detection, outdoor open-sky detection (`ceilingZ === null`), `floorPlanMeta` override anchoring, and null `CollisionWorld` path-only fallback.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 5 ms`.
- **Depends On:** `M4.2.P1.1` (types).
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/sceneBounds.test.ts
  ```

---

### Phase M4.2.P2 — Precomputed 2.5D Architectural Minimap Model (`minimapModel.ts`)

#### Sub-Phase M4.2.P2.1 — Implement `minimapModel.ts`
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/minimapModel.ts` — pure TypeScript, zero React/DOM dependency:
     - `buildMinimapRaster(collisionWorld, bounds): MinimapRaster` — single pass over occupied voxel grid columns producing `{ width, height, minX, maxX, minY, maxY, cellM, rgba: Uint8ClampedArray }` with crisp semantic colors:
       - Background (empty / unmapped): transparent (`0, 0, 0, 0`)
       - Open flyable floor: subtle dark slate (`rgba(30, 41, 59, 0.72)`)
       - Low obstacle / furniture: muted warm-gray (`rgba(148, 163, 184, 0.62)`)
       - Overhead / low-ceiling warning: subtle indigo-amber tint (`rgba(129, 140, 248, 0.35)`)
       - Structural wall (`≥ 3` vertical solid voxels): crisp high-contrast cyan-white (`rgba(56, 189, 248, 0.92)` or crisp edge accent)
     - `worldToCanvas(wx, wy, view, widthPx, heightPx)` and inverse `canvasToWorld(px, py, view, widthPx, heightPx)` supporting both `orientation: "north-up"` (`rot = 0`) and `"heading-up"` (`rot = droneYaw`).
     - `floorPlanWorldBounds(meta: FloorPlanMeta)` returning `{ west, north, east, south, sourceW: meta.width, sourceH: meta.height }` so `ctx.drawImage(img, 0, 0, meta.width, meta.height, ...)` cleanly strips the `70 px` footer added by `annotate()` in `floor_plan.py`.
     - `chooseScaleBarMeters(pxPerM, maxWidthPx)` picking clean values from `[1, 2, 5, 10, 20, 50, 100]`.
     - `resolveTeleportTarget(worldXY, currentZ, bounds, collisionWorld, radiusM?)` returning a safe ENU `Vec3` clamped to valid elevation and nudged out of walls via `collisionWorld.resolveSphere()`.
     - `computeElevationStatus(droneZ, bounds)` returning `{ aglM, ceilingClearanceM, level: "safe" | "warn" | "danger", frac }`.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 25 ms` on a `120×120×25` voxel grid.
- **Depends On:** `M4.2.P1.2`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend run typecheck
  ```

#### Sub-Phase M4.2.P2.2 — Unit, Math & Performance Tests (`minimapModel.test.ts`)
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/__tests__/minimapModel.test.ts` — verify:
     - Semantic pixel classification (wall column `≥ 3` voxels vs. single floor voxel vs. low furniture vs. overhead voxel).
     - Exact `worldToCanvas` ↔ `canvasToWorld` round-trip error **`< 1e-6 m`** across arbitrary pan, zoom, and yaw angles (`0`, `π/4`, `π/2`, `2.3 rad`) in both North-Up and Heading-Up modes.
     - `floorPlanWorldBounds()` alignment error **`< 0.01 m`** matching `floor_plan.py::annotate()` pixel math (`sourceH = meta.height`, stripping `+70 px` footer).
     - `chooseScaleBarMeters()` returns clean metric ticks.
     - `resolveTeleportTarget()` nudges clicks inside walls to free space outside the wall boundary.
     - `computeElevationStatus()` transitions `"safe"` → `"warn"` (`< 1.0 m`) → `"danger"` (`< 0.45 m`).
     - L3 perf check: `120×120×25` synthetic voxel grid rasterizes in **`< 25 ms`**.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 25 ms`.
- **Depends On:** `M4.2.P2.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/minimapModel.test.ts
  ```

---

### Phase M4.2.P3 — `SceneMinimap` Component & `FlightHud` Cleanup

#### Sub-Phase M4.2.P3.1 — Implement `SceneMinimap.tsx`
- **Agenda:**
  1. `[NEW]` `frontend/src/components/SceneMinimap.tsx` —
     - Caches the precomputed `MinimapRaster` onto an offscreen `<canvas>` once per `(collisionWorld, sceneBounds)` change (**zero per-frame voxel polling**).
     - Loads optional `floorPlanUrl` image once into an `HTMLImageElement` ref when available.
     - Renders crisp vector overlays onto the display canvas in order:
       1. Optional `floor_plan.png` cropped underlay (`Voxels` / `Floor Plan` / `Both` selector when available).
       2. Cached architectural voxel raster.
       3. Recorded `path.json` coverage halo + centerline + `START` (green) / `END` (rose) dots.
       4. Explicit `hitboxes.json` polygons (`building` amber, `obstacle` yellow, `nofly` crimson) with micro-labels when expanded.
       5. Active racing spline & current/next course gates.
       6. Pinned `notes.json` markers.
       7. Live flight breadcrumb trail (`rgba(34, 211, 238, 0.55)`).
       8. `M4.1` `crashEvents` **`×` pins** colored amber (`touch`) / rose (`crash`).
       9. Drone FOV cone + directional chevron + rotating North compass badge.
     - **Right-side Vertical Elevation Tape (`26 px`):** displays `ceilingZ` (or `OPEN` outdoors), `floorZ`, current altitude `z`, AGL readout, and color-coded green/yellow/red bar.
     - **Layout states:** `compact` (`240×184 px` + `26 px` tape, defaults to **Whole-Scene Auto-Fit**), `expanded` (`460×360 px` + tape, mouse-wheel zoom + drag pan + `Fit` / `Follow` / `North-Up ↔ Heading-Up` / underlay toggle + scale bar), and `collapsed` (small `MINIMAP` pill).
     - **Click-to-Teleport:** short pointer click (`≤ 4 px` drag) when `onTeleport` is provided (Free Fly & Simulator modes) converts pixel → world via `canvasToWorld()`, resolves safely via `resolveTeleportTarget()`, and invokes `onTeleport(targetVec3)`.
     - **Positioning:** `left-4 top-[4.25rem]` in Playback/Free Fly, `left-4 top-[7.5rem]` in Simulator (cleanly clearing top-left back bar, `FoveatedHud`, `PlaybackDock`, `FlightHud` speedometer/OSD, and `SimControlsDrawer`).
- **VRAM / Runtime Budget:** `0 MB` VRAM.
- **Depends On:** `M4.2.P2.2`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend run typecheck
  ```

#### Sub-Phase M4.2.P3.2 — Remove Legacy `TacticalMinimap` from `FlightHud.tsx` & Add Component Tests
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/components/FlightHud.tsx`](../../../frontend/src/components/FlightHud.tsx) — remove the legacy polling `TacticalMinimap` component and its call site inside `FlightHud` (keeping optional props on `FlightHudProps` intact so existing callers/tests do not break).
  2. `[NEW]` `frontend/src/components/__tests__/SceneMinimap.test.tsx` — test compact/expanded/collapsed transitions, North-Up ↔ Heading-Up toggle, underlay button visibility when `floorPlanMeta` is present vs. absent, elevation tape danger/warn/safe rendering, and Click-to-Teleport callback safety.
  3. Verify [`frontend/src/components/__tests__/FlightHud.test.tsx`](../../../frontend/src/components/__tests__/FlightHud.test.tsx) stays green.
- **VRAM / Runtime Budget:** `0 MB` VRAM.
- **Depends On:** `M4.2.P3.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/components/__tests__/SceneMinimap.test.tsx src/components/__tests__/FlightHud.test.tsx
  ```

---

### Phase M4.2.P4 — `ViewerPage` Integration (All 3 Modes) & Full Verification

#### Sub-Phase M4.2.P4.1 — Wire `SceneMinimap` into `ViewerPage.tsx`
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx) —
     - Store `collisionWorld` version/state so `sceneBounds` recomputes cleanly once `collisionWorld`, `trajectory`, or `floorPlanMeta` finish loading.
     - When `bundle.has_floor_plan` is true, fetch optional `getViewerFloorPlanMeta(jobId)` (silently ignore `404`).
     - Maintain a lightweight live flight breadcrumb ring buffer (`≤ 250` `Vec3` points, appending only when moved `≥ 0.25 m`; reset on `jobId` change and `startRace()`).
     - Derive current drone pose (`pos`, `yaw`) across **all 3 viewer modes** (`playback`, `free`, `simulator`).
     - Mount `<SceneMinimap />` whenever `!showMap3D && !streetViewOpen && !floorPlanOpen` (passing `onTeleport` in `free` and `simulator` modes only).
     - Teleport handler updates `freeCamRef` (Free Fly) or `simEngineRef.current.resetToPose(...)` (Simulator) and marks `dirtyRef.current = true`.
     - Zero changes to `viewerWs.ts`, `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, or `src/d2m/api/worker.py`.
- **VRAM / Runtime Budget:** `0 MB` VRAM.
- **Depends On:** `M4.2.P3.2`.
- **Verification Command:**
  ```powershell
  C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/test_floor_plan_meta_api.py; npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build
  ```

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `pytest tests/api/test_floor_plan_meta_api.py` + `npm --prefix frontend test` | 100% pass across new & existing suites |
| **L2 — Math / Geom** | `sceneBounds.test.ts` & `minimapModel.test.ts` | `worldToCanvas` ↔ `canvasToWorld` round-trip `< 1e-6 m` (both North-Up & Heading-Up); `floor_plan.png` crop alignment `< 0.01 m`; indoor/outdoor histogram classification accurate |
| **L3 — CUDA / VRAM & Frame Budget** | `minimapModel.test.ts` perf assertion (`< 25 ms`) | `0 MB` extra GPU VRAM; `120×120×25` voxel grid precomputes in `< 25 ms`; zero per-frame voxel polling |
| **L4 — Real-Data Integration** | Launch app on indoor scene (with `floor_plan.png` + `floor_plan.json`) & outdoor scene (or without `floor_plan.png`): verify compact auto-fit, expand pan/zoom, North-Up ↔ Heading-Up, elevation tape color changes, crash `×` pins from `M4.1`, click-to-teleport wall safety, all 3 modes (`Playback`/`Free`/`Simulator`) | Clean visual layout with zero overlaps at `1280×720` and `1920×1080` and zero console errors |
| **L5 — Baseline Regression** | `npm --prefix frontend test` + `git diff --name-only main` | Zero regressions; zero edits to `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, `src/d2m/api/worker.py` (clean merge surface with `unified-engine`) |

---

## 5. Exit Gates (Pass/Fail)

- [x] `GET /api/viewer/{job_id}/floor-plan/meta` returns valid metadata (`200`) or clean `404` when missing, with passing pytest + client test.
- [x] `sceneBounds.ts` accurately computes tight XY bounds, `floorZ`, `ceilingZ`, and `isIndoor` (both with and without `FloorPlanMeta`).
- [x] `minimapModel.ts` precomputes the 2.5D architectural raster in `< 25 ms` with **zero per-frame voxel polling**.
- [x] `SceneMinimap` defaults to whole-scene auto-fit, supports expand/collapse, pan/zoom, **North-Up ↔ Heading-Up**, elevation tape clearance alerts, scale bar, `M4.1` crash `×` pins, optional `floor_plan.png` underlay, and safe Click-to-Teleport.
- [x] Minimap is visible across **Playback, Free Fly, and Simulator** modes without overlapping existing HUD elements.
- [x] Legacy polling `TacticalMinimap` is removed from `FlightHud.tsx` without breaking tests.
- [x] `pytest tests/api/test_floor_plan_meta_api.py`, `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, and `npm --prefix frontend run build` all pass with zero errors.
- [x] `docs/archive/milestones/M4_2_REPORT.md` records real executed outputs before closeout.

---

## 6. Risks & Re-Plan Triggers

- **If** a real scene's `floor_plan.png` dimensions differ from `(meta.width, meta.height + 70)` (e.g., older generated file) → **Stop and re-plan** adaptive footer cropping check before drawing misaligned underlays.
- **If** huge outdoor voxel grids exceed the `25 ms` rasterization budget → **Stop and re-plan** strided column downsampling (`cellM = max(voxelM, maxSide / 256)`) rather than blocking the main thread.
- **If** `SceneMinimap` overlaps top-left controls or `FlightHud` speedometer at `1280×720` → **Stop and re-plan** responsive compact sizing / anchor slot before closeout.
- **If** any verification command fails **twice** on the same issue → **Stop and escalate / re-plan** per `docs/archive/MILESTONE_PLAYBOOK.md`.
