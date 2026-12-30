# M4.9 Completion Report — Semantic Tactical Minimap (Multi-Floor Circular Compass Radar + Teal/Charcoal/White Blueprint)

> **Status:** PASS  
> **Date:** 2026-12-30  
> **Plan Ref:** `docs/milestones/M4_9_PLAN.md`  
> **Branch:** `features` (cross-OS, zero extra WebGL contexts, zero conflicts with `unified-engine`)

## 1. Summary of Changes

### Backend — `src/d2m/collision/tactical_map.py`, CLI, Worker & API
- `[NEW]` `src/d2m/collision/tactical_map.py`:
  - **Multi-floor auto-detection** (`detect_floors`): smoothed Z-histogram of horizontal floor surfaces (`solid[..., :-1] & ~solid[..., 1:]`), peaks separated by `>= 2.2 m`, clamped to realistic flight-path elevation bands so smeared grid borders never create phantom floors.
  - **Natural playable silhouette (`seen_polys`):** computed strictly from subsampled `path.json` reach discs (`r = 5.5 m`, closed & hole-filled) and used to clip `wall_polys` and `indoor_polys` — eliminates smeared outer grid-box edges.
  - **Indoor vs. Outdoor classification (`indoor_polys`):** overhead ceiling coverage inside `[floor_z + 2.05, min(ceil_z + 1.5, floor_z + 5.0)]` smoothed morphologically to distinguish indoor tactical teal (`#3b6973`) rooms from deep charcoal (`#2c3330`) outdoor ground.
  - **Wall vectorization & doorway detection:** head-height slice `[floor_z + 1.35, floor_z + 1.95]` (wide-band fallback if sparse), speck filter (`>= 6` voxels), circular pole/column fitting (`height >= 1.6 m`, `circularity >= 0.55`, removed from `wall_polys`), `cv2.approxPolyDP` (`min_area_cells=1.5` so 1-voxel-thick walls survive `cv2.contourArea`), dominant-angle snapping (`<= 7°`), and collinear free-air doorway gap detection (`0.65–1.45 m`).
  - **Optional local `OWLv2` semantic keep/suppress pass (`--semantic-ai`):** reuses `_quat_wxyz_to_rot` and `_look_rotation_from_forward` from `semantic_labeler.py`; adds `cars[]` (minimal oriented rectangles), `trees[]`/`poles[]` (circles), confirms `doors[]`, and suppresses `desk`/`chair`/`table`/`sofa`/`person`/`monitor`/`trash can` clutter blobs (never erasing walls `>= 40` cells); unloads VRAM immediately (`< 2,500 MB`) and falls back gracefully offline.
  - Built-in `render_tactical_preview_png()` for automated visual audits.
- `[MODIFY]` `src/d2m/collision/cli.py` — added `d2m-collision tactical-map <run_dir> [--semantic-ai] [--cpu-only] [--preview <dir>]`.
- `[MODIFY]` `src/d2m/api/worker.py` — runs non-fatal `d2m-collision tactical-map <scene>` after `build` and `hologram` (with `_should_cancel()` check in between; `< 0.6 s` CPU, all OSes).
- `[MODIFY]` `src/d2m/api/schemas.py`, `src/d2m/api/routes_viewer.py` — added `GET /api/viewer/{job_id}/tactical-map` and `ViewerBundleResponse.has_tactical_map`.
- `[REGENERATE]` `docs/api/openapi.json` (OpenAPI 3.1.0).
- `[MODIFY]` `docs/CLI.md`, `docs/README.md`.

### Frontend — Circular Compass Radar & Expanded Tactical Blueprint
- `[NEW]` `frontend/src/viewer/tacticalMinimap.ts`:
  - Exact teal/charcoal/white palette (`#5b7065` exterior, `#2c3330` outdoor, `#3b6973` indoor, `#1f2523` wall core, `#f4f7f6` crisp outlines, `#d8e8e4` dashed doors, `#456556` tree circles, `#26302d` pole circles, `#37413d` car silhouettes, `#f2c230` drone & `N`).
  - `selectActiveFloor()` with `0.35 m` hysteresis deadband + manual override.
  - `computeCompassTicks()` + `drawCompassOverlay()` for rotating circular bezel.
  - `drawTacticalFloorLayers()` & `recolorRasterTactical()` fallback for legacy runs without `tactical_map.json`.
- `[MODIFY]` `frontend/src/components/SceneMinimap.tsx`:
  - **Compact mode:** `176×176` **circular compass radar**, drone pinned at exact center, Heading-Up default, room-level zoom (`~12 m` diameter), rotating `N/E/S/W` ticks, compact `AUTO·F1 / F1 / F2` floor pill, expand & collapse controls.
  - **Expanded mode:** `480×364` full-scene interactive tactical blueprint with legend (`Indoor`, `Outdoor`, `Wall`, `Door`, `Tree/Pole`, `Car`), floor selector tabs (`Auto`, `F1`, `F2`, ...), pan/zoom, click-to-teleport, Fit/Follow, orientation toggle, elevation tape, crash pins, notes, and course gates.
  - Pure Canvas2D (**`0` extra WebGL contexts** — safe alongside Spark WebGL2 on Mac/Linux).
- `[MODIFY]` `frontend/src/api/types.ts`, `frontend/src/api/client.ts`, `frontend/src/pages/ViewerPage.tsx` — bundle-gated `getViewerTacticalMap()` fetch (zero 404 console spam).

---

## 2. Verification Evidence

| Layer / Check | Command Run | Result | Key Measurement |
|---|---|---|---|
| **Backend Unit, API & Worker** | `pytest tests/unit/test_tactical_map.py tests/api/test_tactical_map_api.py tests/unit/test_m2_4_tiers_and_api.py -q` | **PASS** | **`20 passed in 4.24s`** |
| **Frontend Typecheck, Tests & Build** | `npm --prefix frontend run typecheck` + `test` + `build` | **PASS** | `tsc`: 0 errors; Vitest: **`40/40` files, `139/139` tests**; `vite build`: **`2063` modules in `3.55s`** |
| **OpenAPI Export** | `d2m-api openapi --out docs/api/openapi.json` | **PASS** | Exported OpenAPI 3.1.0 |
| **Visual PNG Audit (`read_file`)** | Rendered v1 → spotted smeared border rectangles → fixed `seen_mask` clipping → inspected v2 previews (`prof_demo_0006_0_340_f1.png`, `spirula_0006_120s_f1.png`, `spirula_0006_full_f1.png`) | **PASS** | Organic silhouette, teal indoor / charcoal outdoor, crisp white walls, circular poles |

### All 5 Real Cached Scenes Upgraded (`C:\d2m_cache\runs\`)
| Scene | Time | Size | Floors | `F1` Walls | Doors | Poles | Trees | Cars | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pr2_0006_120_240_47k_3m` | `0.24s` | `76.4 KB` | `2` | `4` | `3` | `0` | `0` | `0` | `0 MB` |
| `pr2_0006_120_240_47k_3m_1024` | `0.34s` | `98.3 KB` | `2` | `9` | `3` | `0` | `0` | `0` | `0 MB` |
| `prof_demo_0006_0_340` | `0.52s` | `132.5 KB` | `2` | `21` | `7` | `6` | `0` | `0` | `0 MB` |
| `spirula_0006_120s` | `0.37s` | `70.5 KB` | `3` | `15` | `2` | `8` | `0` | `0` | `0 MB` |
| `spirula_0006_full` | `0.50s` | `130.6 KB` | `2` | `31` | `0` | `6` | `0` | `0` | `0 MB` |

---

## 3. Bugs Caught & Fixed During Implementation
1. **Smeared Outer Grid-Border Rectangles (Visual Audit Fix):** In v1 preview PNGs, `seen_mask` included `floor_filled` boundary sheets extending to the outer `±10 m` grid edges, drawing giant straight-sided rectangles around corridors. Fixed by deriving `seen_mask` strictly from subsampled `path.json` reach discs (`r = 5.5 m`) and clipping `wall_slice` and `indoor_mask` strictly inside `seen_mask`.
2. **`cv2.contourArea` Dropping Thin 1-Voxel Walls:** `min_area_cells=5.0` dropped valid 131-voxel 1-pixel-thick synthetic walls because shoelace area along pixel centers was `4.0`. Lowered `min_area_cells=1.5` (specks `< 6` voxels are already removed upstream by `sizes >= 6`).
3. **`CourseProgress.activeIdx` Type Fix:** Fixed `activeGateIdx` → `activeIdx` in `SceneMinimap.tsx`.

## 4. Known Caveats & Optional Next Step
- The 5 cached runs above were generated in pure-geometric mode (`ai=none`, `< 0.55 s` each, `0 MB VRAM`), so `trees=0` and `cars=0` until `--semantic-ai` (`OWLv2`) is run on scenes containing extracted keyframes (`frames_index.json`).
- Not committed or pushed yet — restart the backend & frontend to test the new circular compass radar and expanded teal/charcoal/white tactical blueprint live!
