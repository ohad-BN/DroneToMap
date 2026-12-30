# M4.4 Plan — 3D Interactable Hologram Overview & Dollhouse Floor Plan

> **Status:** Completed  
> **Branch:** `features` (post-`M4.3` commit `927a659`)  
> **Depends On:** `M4.1` ([`M4_1_REPORT.md`](M4_1_REPORT.md) — `CrashEvent[]` impact markers), `M4.2` ([`M4_2_REPORT.md`](M4_2_REPORT.md) — `sceneBounds.ts`, `floor_plan.png`/`floor_plan.json` metadata API), `M4.3` ([`M4_3_REPORT.md`](M4_3_REPORT.md) — `voxelMesher.ts`, `hitboxShaders.ts`), [`V4_FEATURES_ROADMAP.md`](V4_FEATURES_ROADMAP.md)  
> **Skills Loaded:** [`.agents/skills/milestone-planner/SKILL.md`](../../.agents/skills/milestone-planner/SKILL.md)  
> **Target VRAM Ceiling:** `0 MB` additional server GPU VRAM (100% browser Three.js WebGL2 + optional pure-CPU NumPy point-cloud helper; hard project cap: `7,200 MB`)  
> **Cross-Engine / Cross-OS Scope:** Engine-agnostic (`unified-engine` Spirula + native/Python); zero CUDA/PyTorch/native edits; works identically on Windows/macOS/Linux and even during `409 Conflict` GPU lock.

---

## 1. Objective & Scope

Replace the uninformative ceiling/sky-occluded legacy `overview` camera and static 2D [`FloorPlanModal.tsx`](../../frontend/src/components/FloorPlanModal.tsx) / empty-void [`FlightMap3D.tsx`](../../frontend/src/components/FlightMap3D.tsx) with a **signature interactive 3D Hologram Dollhouse Overview** (`HologramOverview3D.tsx`) that automatically peels away ceilings and roofs, lets users slice vertically in real time with a glowing laser contour, orbit 360° from any angle, inspect crash pins / flight path / hitboxes / notes / gates, and **click anywhere inside to fly straight in**.

### In Scope
1. **3-Mechanism Ceiling & Sky Occlusion Solver:**
   - **Auto-detect floor/ceiling (`sceneBounds.ts` from `M4.2`):** indoors, automatically defaults Z-cutaway to **`ceilingZ - 0.35 m`** (stripping the ceiling before the user even touches a slider!); outdoors, defaults to full height (`maxZ`).
   - **Real-time Vertical Z-Cutaway Slider:** feeds `uClipEnabled`, `uClipZMin`, and `uClipZMax` directly into **`M4.3`'s `hitboxShaders.ts`** (already baked in!) — drawing a glowing cyan laser cross-section contour along the exact slice height. Quick presets: **`Auto Dollhouse`**, **`Wall Cut (1.5 m)`**, **`Full Shell`**, **`Low Slice (0.9 m)`**.
   - **Optional View-Dependent Wall Auto-Peel:** lightweight toggle using `uClipEnabled` / face-normal culling or subtle back-face fading so rotating 360° around an enclosed room never gets blocked by the wall closest to the orbit camera.
2. **Multi-Layer Hologram Stack (Composable & Progressive):**
   - **Layer 1 — Structural Hologram Shell (reuses `M4.3`):** greedily meshed `walls`, `floor`, `ceiling`, and explicit `hitboxes.json` volumes rendered with `createHitboxFillMaterial()` (`uScanlineStrength: 0.55`, `useBubbleFade: false`) and crisp `30°` crease-only edges.
   - **Layer 2 — Draped Floor Plan Texture (optional):** when `floor_plan.png` + `floor_plan.json` exist, projects the cropped image (stripping the `70 px` footer via `floorPlanWorldBounds()` from `M4.2`) onto a horizontal quad at `y = floorZ + 0.01 m` (Three.js Y-up).
   - **Layer 3 — Optional Pure-CPU Hologram RGB Point Cloud (`hologram_points.py` + `GET /api/viewer/{job_id}/hologram-points`):**
     - Pure NumPy helper extracting a voxel-downsampled, quantized RGB point cloud (`≤ 120,000` points, compact binary `< 2 MB` `hologram_points.bin`: magic `D2MP` + uint32 count + float32 `[x, y, z]` + uint8 `[r, g, b]`) from **any engine's** `splat.ply` (zero CUDA/PyTorch/Spirula dependency).
     - Graceful `404` when absent; renders inside `HologramOverview3D` as clipped `THREE.Points` honoring the same `uClipZMin` / `uClipZMax` shader!
   - **Layer 4 — Interactive Scene Markers:** 3D flight path tube (`START` green / `END` rose), live Avata-style drone indicator, active course gates, pinned notes, and **`M4.1` crash impact markers** (rose/amber spheres).
3. **Controls & Navigation (`HologramOverview3D.tsx`):**
   - Smooth orbit, pan (right-drag / shift-drag), and zoom (wheel/pinch-friendly for macOS trackpads).
   - Quick camera presets: **`Dollhouse`** (3/4 isometric), **`Top Blueprint`** (top-down orthographic-feel), **`Reset to Drone`**.
   - **Click-to-Fly-Here:** short click raycasts onto the floor plane (`y = floorZ`) or hologram shell, resolves safely via `resolveTeleportTarget()`, and jumps straight into Free Fly / Simulator (closing the overview automatically).
   - Layer toggles: `[Shell] [Plan] [Points] [Path] [Crashes] [Auto-Peel]`.
   - Seamlessly replaces `FlightMap3D` for `M` / `409 Conflict` fallback AND upgrades the **Floor Plan** button (`FloorPlanModal` can switch directly into 3D Hologram mode or open the 3D view directly).

### Out of Scope (Deferred)
- Server-side GPU `clip_z_max` rendering inside live CUDA/Spirula splat views (optional future hook once `unified-engine` lands).
- Multi-user editing or VR stereo rendering.
- Modifying `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, or `src/d2m/api/worker.py`.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Contract Summary |
| :--- | :--- | :--- | :--- |
| `extract_hologram_points()` & `write_hologram_points()` | `src/d2m/collision/hologram_points.py` | `GET /api/viewer/{id}/hologram-points` (optional) | Pure NumPy binary codec: header `D2MP` (4 B) + `uint32` count (4 B) + `N * 12 B` float32 ENU xyz + `N * 3 B` uint8 RGB (`N <= 120,000`) |
| `GET /api/viewer/{job_id}/hologram-points` | `routes_viewer.py` | `client.ts` → `HologramOverview3D` | Serves `hologram_points.bin` (`application/octet-stream`), `404` when absent |
| `parseHologramPoints()` & `defaultCutHeight()` | `frontend/src/viewer/hologramModel.ts` | `HologramOverview3D.tsx` | Pure TS decoder + auto-cutaway height math (`ceilingZ - 0.35 m` indoors, `maxZ` outdoors) + preset calculator |
| `HologramOverview3DProps` | `HologramOverview3D.tsx` | `ViewerPage.tsx` | Accepts `trajectory`, `sceneBounds`, `collisionWorld`, `greedyMesh`, `floorPlanUrl?`, `floorPlanMeta?`, `hologramPointsUrl?`, `tS`, `dronePos?`, `droneYaw?`, `courseGates?`, `notes?`, `crashEvents`, `bannerText?`, `onRetryLive?`, `onFlyTo?`, `onClose?` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M4.4.P1 — Pure-CPU Point Cloud Helper & `hologramModel.ts`

#### Sub-Phase M4.4.P1.1 — Optional Pure-CPU `hologram_points.py` & Additive Route
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/hologram_points.py` — pure NumPy reader of standard 3DGS `splat.ply` (reusing `load_ply_collision_points` header logic or reading `x,y,z,f_dc_0..2,opacity` directly), filters `sigmoid(opacity) > 0.35`, voxel-downsamples to `≤ 120,000` points (SH0 DC `0.5 + 0.28209479 * f_dc`), writes compact `D2MP` binary file (`< 2 MB`).
  2. `[MODIFY]` [`src/d2m/api/routes_viewer.py`](../../src/d2m/api/routes_viewer.py) — add additive `GET /{job_id}/hologram-points` returning `hologram_points.bin` (`404` when absent).
  3. `[NEW]` `tests/unit/test_hologram_points.py` — synthetic PLY → binary encode/decode round-trip test verifying header, cap, color clamping, and finite coords.
- **VRAM / Runtime Budget:** `0 MB` GPU VRAM (pure CPU NumPy).
- **Depends On:** None.
- **Verification Command:**
  ```powershell
  C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_hologram_points.py
  ```

#### Sub-Phase M4.4.P1.2 — Pure TS `hologramModel.ts` & Client Helper
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/api/client.ts`](../../frontend/src/api/client.ts) — add `getViewerHologramPoints(jobId, signal?)` returning `Promise<ArrayBuffer>`.
  2. `[NEW]` `frontend/src/viewer/hologramModel.ts` — implement:
     - `parseHologramPoints(buffer: ArrayBuffer)` returning Three.js Y-up `Float32Array` positions & normalized RGB colors (validates `D2MP` magic & byte length, zero NaN).
     - `computeDefaultCutZ(bounds: SceneBounds)` (`ceilingZ - 0.35` indoors, `maxZ + 0.5` outdoors).
     - `CUT_PRESETS` (`auto_dollhouse`, `wall_cut_15`, `low_slice_09`, `full_shell`) returning exact `clipZMax` relative to `bounds.floorZ`.
  3. `[NEW]` `frontend/src/viewer/__tests__/hologramModel.test.ts` — round-trip binary parse, bad-magic rejection, indoor/outdoor default cut height, and preset math checks.
- **VRAM / Runtime Budget:** `0 MB` server VRAM.
- **Depends On:** `M4.4.P1.1`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/viewer/__tests__/hologramModel.test.ts
  ```

---

### Phase M4.4.P2 — Interactive `HologramOverview3D.tsx`

#### Sub-Phase M4.4.P2.1 — Build `HologramOverview3D.tsx` Reusing `M4.2` & `M4.3`
- **Agenda:**
  1. `[NEW]` `frontend/src/components/HologramOverview3D.tsx` — Three.js WebGL2 interactive dollhouse hologram component:
     - **Ceiling-free default:** initializes `cutZMax = computeDefaultCutZ(sceneBounds)` and enables `uClipEnabled` on all `M4.3` shader materials + clipped `THREE.Points` shader for optional RGB points.
     - **Layers:**
       - `Shell`: greedily meshed `walls`, `floor`, `ceiling` (reusing `M4.3` `voxelMesher.ts` buffers + `hitboxShaders.ts` with `uScanlineStrength: 0.45`, `uUseBubbleFade: 0.0`, `30°` crease edges) + explicit `hitboxes.json` boxes.
       - `Plan`: optional cropped `floor_plan.png` texture plane at `y = floorZ + 0.01 m`.
       - `Points`: optional `D2MP` RGB point cloud clipped cleanly by `uClipZMin`/`uClipZMax`.
       - `Path`: glowing flight-path tube, `START`/`END` spheres, live drone cone, course gate toruses, pinned note pins.
       - `Crashes`: `M4.1` `crashEvents` clickable 3D markers (rose hard crash, amber touch) with subtle pulse.
     - **Auto-Peel toggle:** smoothly fades/hides front-facing exterior wall quads relative to camera orbit direction (`material.side = THREE.FrontSide` / back-face culling toggle — clean, zero shader cost, instant dollhouse clarity from every 360° angle!).
     - **HUD Controls Dock:** vertical Z-cutaway slider (`floorZ + 0.4 m` to `maxZ + 0.5 m`), quick presets (`Dollhouse`, `1.5 m`, `0.9 m`, `Full`), camera presets (`Isometric`, `Blueprint`, `Drone`), layer pills (`Shell`, `Plan`, `Points`, `Path`, `Crashes`, `Auto-Peel`), and optional `Retry Live CUDA` banner on `409 Conflict`.
     - **Click-to-Fly-Here:** short click (`≤ 4 px` drag) raycasts onto floor plane (`y = floorZ`) and calls `onFlyTo(resolveTeleportTarget(...))`.
     - Clean disposal of all geometries, materials, textures, and WebGLRenderer on unmount.
  2. `[NEW]` `frontend/src/components/__tests__/HologramOverview3D.test.tsx` — graceful jsdom render test verifying controls, Z-cutaway slider & presets, layer pills, `409` banner + Retry button, and Close button.
- **VRAM / Runtime Budget:** `0 MB` extra server VRAM; target `≥ 60 FPS` WebGL2.
- **Depends On:** `M4.4.P1.2`, `M4.3`.
- **Verification Command:**
  ```powershell
  npm --prefix frontend test -- src/components/__tests__/HologramOverview3D.test.tsx
  ```

---

### Phase M4.4.P3 — `ViewerPage.tsx` Wiring & Full Verification

#### Sub-Phase M4.4.P3.1 — Replace `FlightMap3D` & Upgrade Floor-Plan Entry in `ViewerPage.tsx`
- **Agenda:**
  1. `[MODIFY]` [`frontend/src/pages/ViewerPage.tsx`](../../frontend/src/pages/ViewerPage.tsx) —
     - Replace `<FlightMap3D ... />` with `<HologramOverview3D ... />` when `showMap3D` is active (reusing the cached greedy voxel mesh & building it automatically if `showMap3D` is opened before `showHitboxes`).
     - Wire `onFlyTo` to jump directly into Free Fly (or Simulator if active) at the clicked ENU location and close the overview cleanly.
     - Keep `FloorPlanModal` accessible via existing button OR open 3D Hologram directly with a toggle for the classic 2D PNG inside the toolbar (zero breaking regression for users expecting PNG download!).
     - Ensure `409 Conflict` fallback still automatically opens the interactive 3D Hologram with the `Retry Live CUDA` button.
- **VRAM / Runtime Budget:** `0 MB` extra server VRAM.
- **Depends On:** `M4.4.P2.1`.
- **Verification Command:**
  ```powershell
  C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_hologram_points.py tests/api/test_floor_plan_meta_api.py; npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build
  ```

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `pytest tests/unit/test_hologram_points.py` + `npm --prefix frontend test` | 100% pass across all new & existing suites |
| **L2 — Math / Geom** | `hologramModel.test.ts` & `test_hologram_points.py` | Exact `D2MP` binary encode/decode round-trip; bad magic rejected; `ceilingZ - 0.35 m` indoor auto-cut; ENU→Three.js Y-up axis mapping verified |
| **L3 — CUDA / VRAM & Frame Budget** | Pure browser WebGL2 + CPU NumPy | `0 MB` extra server GPU VRAM; point cloud capped at `≤ 120k` points (`< 2 MB`) |
| **L4 — Real-Data Integration** | Open viewer on indoor & outdoor scenes → press `M` (3D Hologram) → verify ceiling auto-removed indoors, drag Z-cutaway slider, rotate 360° with Auto-Peel, toggle `Shell`/`Plan`/`Points`/`Crashes`, click room floor to fly straight in, test `409` fallback | Smooth `≥ 60 FPS` orbit, zero console/WebGL errors |
| **L5 — Baseline Regression** | `npm --prefix frontend test` + `git diff --name-only main` | Zero regressions; zero edits to `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, or `src/d2m/api/worker.py` |

---

## 5. Exit Gates (Pass/Fail)

- [x] `hologram_points.py` + `GET /api/viewer/{job_id}/hologram-points` pass unit tests (`404` graceful when absent).
- [x] `hologramModel.ts` decodes `D2MP` cleanly and auto-selects ceiling-free `ceilingZ - 0.35 m` indoors.
- [x] `HologramOverview3D` reuses `M4.3` greedy mesh & shaders with real-time Z-cutaway slider, laser contour, presets, Auto-Peel, draped `floor_plan.png`, optional RGB points, crash markers, and Click-to-Fly-Here.
- [x] Works identically during `409 Conflict` GPU lock (`0` server GPU dependency).
- [x] `pytest`, `typecheck`, `vitest`, and `vite build` all pass with zero errors.
- [x] `docs/milestones/M4_4_REPORT.md` closed with real measured outputs.

---

## 6. Risks & Re-Plan Triggers

- **If** WebGL `THREE.BackSide` / `FrontSide` auto-peel hides interior faces on single-voxel thin walls → **Stop and re-plan** camera-normal dot-product fading or keep `DoubleSide` with default cutaway height.
- **If** `hologram_points.bin` download exceeds comfortable load times on slow links → **Stop and re-plan** progressive cap (`60k` points) or gzip transfer.
- **If** any verification command fails **twice** on the same issue → **Stop and escalate / re-plan** per `docs/MILESTONE_PLAYBOOK.md`.
