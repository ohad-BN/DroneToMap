# M4.9 Plan — Semantic Tactical Minimap (Multi-Floor Circular Compass Radar + Vectorized Teal/Charcoal/White Blueprint + Optional `OWLv2` Filtering)

> **Status:** Completed (`PASS` — see `docs/milestones/M4_9_REPORT.md`)  
> **Depends On:** M4.8 (`M4_8_REPORT.md`, pushed at `71f7a4f` on `features`)  
> **Branch:** `features` (cross-OS compatible: Windows / Linux / macOS; zero conflicts with `unified-engine`)  
> **Target VRAM Ceiling:** `0 MB` (pure-geometric default) / `< 2,500 MB` (optional `--semantic-ai` OWLv2 pass, sequential unload — hard project cap: `7,200 MB`)

---

## 1. Objective & Scope

### User Goal
Upgrade the existing `SceneMinimap` using the clean **TSDF/ESDF** physics geometry from M4.7 and an **optional local `OWLv2` semantic layer** to deliver a clean, tactical game-style radar inspired by reference tactical blueprints:
1. **Compact Mode (Small):** **Circular compass radar** with the **drone locked in the exact center** (Heading-Up rotation with rotating `N/E/S/W` compass ticks), zoomed tightly to the **individual room / corridor** around the drone, and **automatically switching floor level** as the drone climbs/descends.
2. **Expanded Mode (Big):** Full-scene interactive **top-down tactical blueprint** (keeping existing pan, zoom, Fit/Follow, North-Up ↔ Heading-Up, click-to-teleport, elevation tape, crash pins, notes, and course gates) with clear indoor/outdoor differentiation and crisp vectorized wall outlines.
3. **Selective Semantic Filtering (Show vs. Suppress):**
   - **SHOWN:** walls (crisp white vector outlines), doorways/openings, **cars** (minimal oriented rectangles), **trees & poles/columns** (**crisp circles**).
   - **EXCLUDED:** desks, chairs, tables, sofas, monitors, trash cans, **people**, and small transient clutter.

### Precision Palette — Teal / Charcoal / White (Matched to Reference Image 1)
| Map Layer | Hex / RGBA | Role |
|---|---|---|
| **Unseen / Exterior backdrop** | `#5b7065` | Muted desaturated sage-gray outside playable/seen area |
| **Playable outdoor ground** | `#2c3330` | Deep charcoal walkable outdoor space |
| **Indoor rooms (overhead ceiling verified)** | `#3b6973` | Muted tactical teal distinguishing indoor interiors |
| **Solid wall interior fill** | `#1f2523` | Dark structural anchor under wall stroke |
| **Crisp wall vector outlines** | `#f4f7f6` | Sharp off-white outline (`2.0 px` expanded, `2.2 px` radar) |
| **Doorways / wall openings** | `#d8e8e4` (dashed) | Thin tick/gap marker spanning `0.65–1.45 m` openings |
| **Poles / columns (circles)** | Stroke `#f4f7f6`, fill `#26302d`, center dot `#f4f7f6` | Crisp geometric circle fitted to vertical pillar/pole |
| **Trees (circles)** | Stroke `#f4f7f6`, fill `#456556`, subtle inner ring | Distinct muted botanical circle |
| **Cars (vehicles)** | Stroke `#f4f7f6`, fill `#37413d`, windshield ticks | Minimal oriented rectangle silhouette |
| **Drone marker (center)** | `#f2c230` + FOV `rgba(242, 194, 48, 0.16)` | Matches DroneToMap accent; locked at radar center |
| **Compass ring & ticks** | `rgba(244, 247, 246, 0.35)` / `N` in `#f2c230` | Clean circular bezel around compact radar |
| **Crash pins / course / notes** | Existing semantic colors | Preserved on top of the tactical layer |

### In Scope
- `[NEW]` `src/d2m/collision/tactical_map.py` — multi-floor detector, head-height ESDF/voxel slicer, indoor/outdoor ceiling classifier, `approxPolyDP` wall vectorization, doorway gap detector, circle fitter for poles/columns, optional `OWLv2` semantic keep/suppress projector, atomic `tactical_map.json` + optional per-floor compact mask PNG writer.
- `[MODIFY]` `src/d2m/collision/cli.py` — add `d2m-collision tactical-map <run_dir> [--semantic-ai] [--cpu-only]` subcommand.
- `[MODIFY]` `src/d2m/api/worker.py` — non-fatal call to `d2m-collision tactical-map <scene>` after `build` (pure geometric default so it runs in `< 1 s` on **all OSes** without modifying `splat.ply`).
- `[MODIFY]` `src/d2m/api/routes_viewer.py` & `src/d2m/api/schemas.py` — additive read-only `GET /api/viewer/{job_id}/tactical-map` + `has_tactical_map` flag on `ViewerBundleResponse`.
- `[NEW]` `frontend/src/viewer/tacticalMinimap.ts` — pure TypeScript tactical map types, floor auto-selector (with hysteresis), compass tick math, and high-craft Canvas2D renderer (circle radar + full blueprint + graceful fallback to `buildMinimapRaster()` in the exact teal/charcoal/white palette!).
- `[MODIFY]` `frontend/src/components/SceneMinimap.tsx` & `frontend/src/pages/ViewerPage.tsx` — circular compass radar in compact mode (drone locked at center, room-zoom ~`12 m` diameter, floor switcher pill), full tactical blueprint in expanded mode, bundle-gated fetch of `tactical_map.json`.

### Out of Scope
- Re-training 3DGS (`LangSplat` / `Feature 3DGS` / `2DGS`).
- Heavy new Python dependencies (`open3d`, `shapely`, `skimage`). Uses only already-installed `numpy`, `scipy`, `cv2`, `PIL`, and existing `transformers` (only when `--semantic-ai` is passed).
- Editing Spirula Studio or `native/`.

---

## 2. Interface Contracts & Artifacts

### `tactical_map.json` (`schema_version: "1.0"`)
```json
{
  "schema_version": "1.0",
  "coordinate_frame": "ENU_right_handed_meters",
  "palette": "teal_charcoal_white_v1",
  "semantic_ai": "none | owlv2",
  "bounds": { "min_x": -20.0, "max_x": 20.0, "min_y": -15.0, "max_y": 25.0 },
  "floors": [
    {
      "index": 0,
      "label": "F1",
      "floor_z": 0.0,
      "ceil_z": 2.9,
      "slice_z_min": 1.35,
      "slice_z_max": 1.95,
      "seen_polys": [[[x, y], ...]],
      "indoor_polys": [[[x, y], ...]],
      "wall_polys": [[[x, y], ...]],
      "wall_segments": [[x1, y1, x2, y2], ...],
      "doors": [{ "x": 1.2, "y": 3.4, "angle_rad": 1.57, "width_m": 0.92 }],
      "poles": [{ "x": 4.0, "y": 2.1, "r": 0.28, "source": "geom|owlv2" }],
      "trees": [{ "x": -6.2, "y": 8.4, "r": 0.85, "source": "owlv2" }],
      "cars": [{ "cx": -10.5, "cy": 4.2, "length_m": 4.3, "width_m": 1.9, "yaw_rad": 0.42 }],
      "stats": {
        "wall_polys": 14,
        "doors": 5,
        "poles": 3,
        "trees": 2,
        "cars": 1,
        "suppressed_clutter_cells": 48
      }
    }
  ]
}
```
- **API Endpoints (additive, read-only):**
  - `GET /api/viewer/{job_id}/tactical-map` → JSON `tactical_map.json` (clean 404 on legacy runs)
  - `ViewerBundleResponse.has_tactical_map: bool = False`

---

## 3. Architecture & Algorithms

### A. Multi-Floor Auto-Detection
1. Build a Z histogram (`0.10 m` bins) of horizontal floor-like voxels (solid voxel with free space immediately above it: `solid[i,j,k] & ~solid[i,j,k+1]`).
2. Find prominent peaks separated by `>= 2.2 m` (`scipy.signal.find_peaks` or simple vectorized local-max suppression), keeping peaks containing `>= 5%` of total horizontal surface area (and at least 1 floor anchored near the median `path.json` Z − `1.4 m`).
3. Assign labels `F1`, `F2`, `F3`, ... sorted ascending by `floor_z`.
4. **Hysteresis in UI:** Auto-selects the floor where `dronePos[2]` falls inside `[floor_z - 0.3, ceil_z + 0.3]`, with `0.35 m` deadband to prevent flickering near stairways. Users can also manually click a floor pill (`F1` / `F2` / `Auto`) to inspect another level.

### B. Geometric Layer Extraction (Pure CPU, `< 1 s`, Cross-OS)
For each floor `[floor_z, ceil_z]`:
1. **Seen / Playable Mask:** 2D XY mask of cells observed by ESDF (`esdf_grid.bin` within `[-0.8, 2.35]` or `collision_grid.bin` neighborhood within `6 m` of `path.json` stops on that floor), morphologically closed (`cv2.morphologyEx(MORPH_CLOSE, 9×9)`) and hole-filled so corridors form a clean continuous silhouette against the faded `#5b7065` exterior.
2. **Indoor vs. Outdoor Room Mask:** Per XY cell, check overhead solid voxels in `[floor_z + 2.1, floor_z + 4.5]`. Apply median blur + `MORPH_CLOSE`/`MORPH_OPEN` (removes skylight noise & tiny balcony edges) → polygonize via `cv2.findContours` + `cv2.approxPolyDP` into crisp `indoor_polys` (`#3b6973` teal!).
3. **Head-Height Wall Slice (cuts over desks/chairs, under ceilings):**
   - Extract occupied mask inside `[floor_z + 1.35, floor_z + 1.95]`.
   - Remove isolated specks (`area < 3 cells`) and apply optional semantic clutter suppression mask (Stage C).
4. **Circle Detection (Pillars / Poles):**
   - Connected components in the wall slice whose bounding diameter is `0.30–2.50 m`, vertical span `>= 1.6 m` (rules out low chairs/tables/boxes!), and circularity $4\pi A / P^2 \ge 0.55$ → fit `(x, y, r)` circles into `poles[]` and remove from `wall_polys`.
5. **Wall Vectorization & Optional Angle Regularization:**
   - Run `cv2.findContours(..., RETR_CCOMP, CHAIN_APPROX_SIMPLE)` → `cv2.approxPolyDP(cnt, eps=0.22 m, closed=True)` → snap near-axis segments (`< 7°` off dominant room angle estimated from Hough/edge histogram) for ultra-crisp blueprint lines!
6. **Doorway / Opening Detection:**
   - Along extracted `wall_segments`, detect collinear pairs separated by a gap of `0.65–1.45 m` whose midpoint is **strictly free air** (`esdf > +0.15 m` or not solid in slice) and reachable from the seen corridor → emit `doors[]` with `(x, y, angle_rad, width_m)`.

### C. Optional Local `OWLv2` Semantic Layer (`--semantic-ai`)
Reuses existing `src/d2m/collision/semantic_labeler.py` pose/projection helpers (`_quat_wxyz_to_rot`, `_look_rotation_from_forward`) — zero duplicate camera math:
- **Keep vocabulary:** `["car", "truck", "van", "tree", "pole", "street lamp", "door", "doorway"]`
- **Suppress vocabulary:** `["desk", "chair", "table", "office chair", "sofa", "couch", "person", "pedestrian", "monitor", "trash can"]`
- Run `google/owlv2-base-patch16-ensemble` (`fp16` on CUDA, CPU fallback) on up to `24` evenly sampled keyframes from `frames_index.json`.
- Project each 2D box center ray into 3D against `esdf_grid.bin` (or `collision_grid.bin` raymarch when ESDF is absent) to obtain a metric `(x, y, z)` hit point:
  - **`desk` / `chair` / `table` / `sofa` / `person` / `monitor` / `trash can`:** vote into a 2D `suppress_mask` (`>= 2` agreeing frames or single frame `score >= 0.45`). Any non-structural wall-slice blob covered `>= 60%` by `suppress_mask` is **erased** from the minimap slice (`stats.suppressed_clutter_cells`).
  - **`car` / `truck` / `van`:** cluster hits on each floor → fit minimal oriented rectangle (`4.2 m × 1.85 m` clamped sanity) → emit `cars[]`.
  - **`tree`:** cluster hits → emit `trees[]` as circles (`r = clamp(est_r, 0.45, 2.2)`).
  - **`pole` / `street lamp`:** merge/tag into `poles[]` (`r = clamp(est_r, 0.14, 0.45)`).
  - **`door` / `doorway`:** confirm/boost doorway candidates near the hit point.
- Unload model immediately (`del model, processor; gc.collect(); torch.cuda.empty_cache()`). If `frames_index.json` or offline weights are unavailable, gracefully emit `semantic_ai: "none"` with full pure-geometric output!

### D. Dual-Mode Minimap UI (`SceneMinimap.tsx` + `tacticalMinimap.ts`)
1. **Compact Mode (Default) — Circular Compass Radar:**
   - Size: `176 × 176 px` circular canvas (`rounded-full`, `clip()` mask, subtle dark bevel + crisp outer compass ring).
   - **Drone ALWAYS pinned at exact center `(W/2, H/2)`**, Heading-Up default (user can toggle North-Up if desired!).
   - Rotating compass ticks around bezel (`N` highlighted in `#f2c230`, `E/S/W` subtle white).
   - **Room-level zoom:** default `~12 m` visible diameter (`pxPerM = 176 / 12 ≈ 14.7 px/m`) — clearly displays the exact room/corridor, doorways, nearby poles/trees, and walls around the drone.
   - Tiny floor-level pill (`F1` / `F2` / `Auto`) hugging the rim when `floors.length > 1` (or compact elevation badge on single-floor scenes).
   - Click Expand button (`Maximize2`) → smoothly switches to full-scene **Expanded Tactical Blueprint**.
2. **Expanded Mode — Full-Scene Tactical Blueprint:**
   - Size: responsive centered/floating tactical overlay (`min(560px, 82vw) × min(440px, 68vh)`) preserving pan, wheel zoom, Fit, Follow, North-Up ↔ Heading-Up, click-to-teleport, elevation tape, crash pins, notes, course gates, and legend (`Wall`, `Door`, `Pole/Tree`, `Car`).
   - Exact **teal / charcoal / white** palette: `#5b7065` exterior → `#2c3330` outdoor → `#3b6973` indoor rooms → `#1f2523` solid wall core → crisp `#f4f7f6` vector outlines → dashed doors → circular trees/poles → minimal cars.
3. **Graceful Legacy Fallback:**
   - When a scene lacks `tactical_map.json`, `SceneMinimap` still uses the **exact new circular compass radar** + **teal/charcoal/white palette** over `buildMinimapRaster()` (zero ugly legacy cyan-on-black mismatch!).

---

## 4. Merge-Safety & Cross-OS Isolation
| Path | Status | Conflict / OS Risk |
|---|---|---|
| `src/d2m/collision/tactical_map.py` | **[NEW]** | None; pure CPU default (`numpy`/`scipy`/`cv2`), optional `OWLv2` |
| `src/d2m/collision/cli.py`, `src/d2m/api/worker.py` | **[MODIFY]** | Additive `tactical-map` subcommand + non-fatal worker step |
| `src/d2m/api/routes_viewer.py`, `schemas.py` | **[MODIFY]** | Additive read-only `GET /tactical-map` + `has_tactical_map` |
| `frontend/src/viewer/tacticalMinimap.ts` | **[NEW]** | Browser-native Canvas2D, zero WebGL contexts consumed! |
| `frontend/src/components/SceneMinimap.tsx`, `pages/ViewerPage.tsx` | **[MODIFY]** | Works identically in CUDA server & Spark WebGL2 browser modes |
| `native/`, `src/d2m/gs/`, `src/d2m/spirula/` | **UNTOUCHED** | Zero risk |

---

## 5. Phases, Sub-Phases & Execution Agenda

### Phase M4.9.P1 — Tactical Map Backend (`src/d2m/collision/tactical_map.py`)
#### Sub-Phase M4.9.P1.1 — Multi-Floor Detection, Vectorized Walls, Doors & Pole Circles
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/tactical_map.py` implementing:
     - `detect_floors(grid, origin, voxel_m, path_xyz)`
     - `build_floor_tactical_layer(...)` (seen mask, indoor ceiling mask, head-height wall slice, circle detection for poles, `approxPolyDP` wall vectorization + angle snapping, doorway gap detection)
     - `build_tactical_map(run_dir, *, semantic_ai=False, cpu_only=False)`
     - Atomic `write_tactical_map` / `load_tactical_map`
- **Verification:** `pytest tests/unit/test_tactical_map.py`

#### Sub-Phase M4.9.P1.2 — Optional Local `OWLv2` Keep/Suppress Semantic Projector
- **Agenda:**
  1. In `src/d2m/collision/tactical_map.py`, add:
     - `project_semantic_hits_to_map(...)` (pure CPU testable ray-to-ESDF/grid intersection + voting for `cars`, `trees`, `poles`, `doors`, and `suppress_mask` for `desk`/`chair`/`table`/`sofa`/`person`/`monitor`/`trash can`)
     - `run_owlv2_tactical_semantics(...)` (lazy `transformers` load, `fp16` on CUDA / CPU fallback, strict unload in `finally:`, graceful skip offline)
- **Verification:** `pytest tests/unit/test_tactical_map.py` (with mocked detector outputs confirming cars/trees/poles added AND desks/chairs/people erased!)

### Phase M4.9.P2 — CLI, Worker & Read-Only Viewer API
#### Sub-Phase M4.9.P2.1 — Wire `d2m-collision tactical-map`, `worker.py` & `/tactical-map`
- **Agenda:**
  1. `[MODIFY]` `src/d2m/collision/cli.py` — add `tactical-map` subcommand (`--semantic-ai`, `--cpu-only`).
  2. `[MODIFY]` `src/d2m/api/worker.py` — run non-fatal `d2m-collision tactical-map <scene>` after `build` (pure geometric default, `< 1 s`, cross-OS, check `_should_cancel()` first).
  3. `[MODIFY]` `src/d2m/api/schemas.py` & `routes_viewer.py` — add `GET /api/viewer/{job_id}/tactical-map` + `has_tactical_map` flag on `ViewerBundleResponse`.
  4. `[NEW]` `tests/api/test_tactical_map_api.py` — round-trip 200, missing 404, path traversal rejection, bundle flag check.
- **Verification:** `pytest tests/unit/test_tactical_map.py tests/api/test_tactical_map_api.py tests/unit/test_m2_4_tiers_and_api.py -q`

### Phase M4.9.P3 — Frontend Circular Compass Radar & Expanded Tactical Blueprint
#### Sub-Phase M4.9.P3.1 — Pure Tactical Model & Canvas2D Renderer (`tacticalMinimap.ts`)
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/tacticalMinimap.ts`:
     - Exact teal/charcoal/white palette constants (`TACTICAL_PALETTE`).
     - `selectActiveFloor(floors, droneZ, prevFloorIdx, manualFloorIdx)` with `0.35 m` hysteresis.
     - `computeCompassTicks(orientation, yawRad)` (`N/E/S/W` + 15° minor ticks).
     - `drawTacticalMapLayers(ctx, floor, viewState, mapW, mapH, mode)` drawing faded `#5b7065` exterior, `#2c3330` outdoor, `#3b6973` indoor rooms, `#1f2523` wall fill, `#f4f7f6` crisp outlines, dashed doors, circular poles/trees, minimal cars.
     - Fallback `recolorRasterTactical(raster)` for legacy scenes lacking `tactical_map.json`.
  2. `[NEW]` `frontend/src/viewer/__tests__/tacticalMinimap.test.ts`.

#### Sub-Phase M4.9.P3.2 — `SceneMinimap.tsx` & `ViewerPage.tsx` Upgrade
- **Agenda:**
  1. `[MODIFY]` `frontend/src/api/types.ts` & `client.ts` — add `TacticalMapFile`, `TacticalFloorLayer`, `getViewerTacticalMap(jobId)`, `has_tactical_map?`.
  2. `[MODIFY]` `frontend/src/components/SceneMinimap.tsx`:
     - **Compact mode:** circular compass radar (`176×176`), drone pinned at exact center, Heading-Up default, room-zoom (`~12 m` diameter), rotating `N/E/S/W` ticks, compact floor switcher pill (`Auto / F1 / F2`).
     - **Expanded mode:** full-scene tactical teal/charcoal/white blueprint + legend (`Wall`, `Door`, `Pole/Tree`, `Car`) + floor tabs + all existing interactive controls (pan/zoom/teleport/Fit/Follow/orientation/elevation tape/crash pins/notes/course).
  3. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx` — fetch `tactical_map.json` gated on `b.has_tactical_map` (zero 404 console spam) and pass to `SceneMinimap`.
  4. `[MODIFY]` `frontend/src/components/__tests__/SceneMinimap.test.tsx` — test circular compass compact mode, floor auto/manual switching, expand/collapse, and fallback rendering.
- **Verification:** `npm --prefix frontend run typecheck` + `npm --prefix frontend test` + `npm --prefix frontend run build`

### Phase M4.9.P4 — Real-Scene Upgrades, Visual Audit & Report (`M4_9_REPORT.md`)
- **Agenda:**
  1. Run `d2m-collision tactical-map <run_dir>` on all 5 cached runs in `C:\d2m_cache\runs\` (and generate a visual PNG preview of each floor in scratch dir so we can inspect the exact rendered teal/charcoal/white blueprint quality with `read_file`!).
  2. Run full backend & frontend test suites + production build.
  3. Update `docs/api/openapi.json`, `docs/CLI.md`, `README.md`, and write `docs/milestones/M4_9_REPORT.md`.

---

## 6. 5-Layer Testing Agenda

| Layer | Test File / Check | Pass Requirement |
|---|---|---|
| **L1 Unit (Backend)** | `tests/unit/test_tactical_map.py` | 100% pass: multi-floor separation, indoor/outdoor ceiling check, wall `approxPolyDP`, doorway gap detection, pole circle fit (rejects low furniture `< 1.6 m`), mocked `OWLv2` keeps `car`/`tree`/`pole` and **suppresses** `desk`/`chair`/`table`/`person`. |
| **L1 Unit & Build (Frontend)** | `tacticalMinimap.test.ts`, `SceneMinimap.test.tsx`, full Vitest + `tsc` + `vite build` | 100% pass: exact palette constants, floor hysteresis (`0.35 m` deadband), drone locked at exact radar center, rotating compass ticks, clean legacy fallback. |
| **L2 Math & Geometric Invariants** | World ↔ Canvas round-trip inside circular Heading-Up radar (`err < 0.05 px`), circle circularity `>= 0.55`, doorway width `0.65–1.45 m`, finite polygon vertices, valid unit yaw angles. | Zero NaN/Inf, invertible transforms, crisp snapped angles. |
| **L3 Performance & VRAM** | Pure-geometric CPU map `< 1.5 s` / `0 MB VRAM`; optional `--semantic-ai` OWLv2 `< 2,500 MB VRAM` (`<< 7,200 MB` cap), unloaded in `finally:`; Canvas2D minimap `0` extra WebGL contexts (safe with Spark WebGL2 on Mac/Linux!). | All budgets strictly met. |
| **L4 Synthetic Multi-Floor + Real-Scene Visual Audit** | Synthetic 2-story building (indoor rooms + outdoor courtyard + car + tree + pole + doorway + desks + chairs + standing person) **+** all 5 real runs in `C:\d2m_cache\runs\` rendered to preview PNGs and inspected visually via `read_file`. | **2 floors detected**, indoor teal ≠ outdoor charcoal, pole/tree rendered as circles, car silhouette kept, **desks/chairs/people erased**, visually matches reference Image 1 palette! |
| **L5 Regression & Merge-Safety** | `tests/api/test_tactical_map_api.py`, `test_m2_4_tiers_and_api.py`, full `pytest` + `vitest` + `vite build`; `git diff --check`; zero edits to `native/`, `src/d2m/gs/`, `src/d2m/spirula/`. | Zero regressions, clean legacy fallback when `tactical_map.json` is absent. |

---

## 7. Exit Gates (Pass/Fail)
- [ ] **Compact Radar UX:** Circular compass bezel, drone pinned at exact center, Heading-Up rotation with `N/E/S/W` ticks, room-level zoom (`~12 m` diameter), auto floor switcher with hysteresis.
- [ ] **Expanded Blueprint UX:** Full-scene teal (`#3b6973` indoor) / charcoal (`#2c3330` outdoor) / sage (`#5b7065` exterior) / crisp white (`#f4f7f6`) vector walls, plus pan/zoom/teleport/elevation tape/pins/legend.
- [ ] **Semantic Keep/Suppress:** Walls, doors, cars, trees & poles (circles) rendered cleanly; desks, chairs, tables, sofas & people suppressed (verified in synthetic L4 test with mocked OWLv2, graceful geometric fallback offline).
- [ ] **Cross-OS & Zero-WebGL-Overhead:** Pure Canvas2D on frontend (`0` extra WebGL contexts); pure CPU geometric default on backend (`< 1.5 s`, all OSes).
- [ ] **All 5 Cached Runs Upgraded + Visually Inspected:** Preview PNGs inspected with `read_file` to verify crisp readable teal/charcoal/white maps before closing.
- [ ] **Full Tests & Build Green:** Backend & frontend tests, `typecheck`, `vite build`, and `openapi.json` export all pass.

---

## 8. Risks & Re-Plan Triggers
- **If** real indoor scenes have partial ceilings (e.g., high atrium or gaps in TSDF ceiling), causing indoor rooms to flicker as outdoor → tune overhead ceiling check radius / morphological closing kernel (`9×9 → 13×13`) and lower hit threshold (`>= 2` voxels in `[+2.0, +6.0 m]`).
- **If** head-height slice `[+1.35, +1.95 m]` on outdoor scenes (`pr2_0006`) produces overly sparse wall polygons → fall back cleanly to wider vertical wall band (`[+0.8, +2.4 m]`) while preserving the `height >= 1.6 m` gate for pole/tree circles.
- **If** `OWLv2` ray projection on 360° keyframes misaligns due to missing intrinsics → limit `--semantic-ai` strictly to opt-in CLI flag while keeping pure-geometric tactical maps automatic and rock-solid on every run.
- **If** expanded blueprint overlays clutter small screens (`1280×720`) → cap expanded modal size to `min(560px, 80vw) × min(440px, 66vh)` and collapse legend pills gracefully.
