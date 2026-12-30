# M4.10 Completion Report — Photoreal 3DGS Miniature Diorama Overview, All-Axis Slicing & Sky/Cloud Filtering

> **Status:** PASS  
> **Date:** 2026-12-30  
> **Plan Ref:** `docs/milestones/M4_10_PLAN.md`  
> **GPU Tested:** Backend `0 MB VRAM` (100% CPU cross-OS); frontend WebGL2 `@sparkjsdev/spark@2.5.0`

## 1. Summary of Changes

Replaced the heavy point-cloud / hitbox-dominated 3D overview with a **fast, photoreal 3DGS tabletop miniature diorama** with **two-stage sky/cloud/floater filtering**, **all-axis camera & slicing (`Z`, `X`, `Y`, `Flip`, `Box`)**, and **zero `EdgesGeometry` / greedy-mesher startup lag** (zero new npm/pip dependencies, cross-OS Windows/Linux/macOS):

- **Backend (CPU-only, `0 MB VRAM`):**
  - `[NEW]` `src/d2m/collision/diorama_splat.py` — readers for 32-byte `.splat` (preferred) and binary little-endian `.ply` (fallback), ENU alignment sanity guard (`_records_align_with_path`, automatically falls back to `splat.ply` when legacy `scene.splat` is unaligned!), tight `path.json` / `tactical_map` / `collision_meta` bounds, 5-stage sky/cloud/floater filter (`bounds`, `opacity >= 0.14`, `max_scale <= 0.55 m` indoor / `0.75 m` outdoor + overhead cloud sheets, solid-voxel-protected overhead sky-blue/white zenith strip, `0.40 m` 27-neighbor isolated air-speck strip), and crisp-importance cap (`alpha / (1 + max_scale)`, `<= 450,000` splats).
  - `[MODIFY]` `src/d2m/collision/cli.py` — added `d2m-collision diorama <run_dir>`.
  - `[MODIFY]` `src/d2m/api/worker.py` — non-fatal `diorama` step after `tactical-map` (cancel-guarded).
  - `[MODIFY]` `src/d2m/api/schemas.py` & `src/d2m/api/routes_viewer.py` — added `GET /api/viewer/{job_id}/diorama-splat` (`FileResponse`), `GET /api/viewer/{job_id}/diorama-meta`, and `has_diorama_splat` / `has_diorama_meta` bundle flags; refreshed `docs/api/openapi.json`.
  - `[NEW]` `tests/unit/test_diorama_splat.py`, `tests/api/test_diorama_api.py`; `[MODIFY]` `tests/unit/test_m2_4_tiers_and_api.py`.
- **Frontend (Browser WebGL2 via `@sparkjsdev/spark@2.5.0`):**
  - `[NEW]` `frontend/src/viewer/dioramaModel.ts` & `frontend/src/viewer/__tests__/dioramaModel.test.ts` — pure ENU↔Three.js Y-up (`enuRoot.rotation.x = -Math.PI/2`) crop-box half-extents and `SDF_TYPE_PLANE` normal/flip transforms verified against installed `spark.module.js`.
  - `[MODIFY]` `frontend/src/components/HologramOverview3D.tsx` — instant dark charcoal architectural plinth/grid + golden path paint, asynchronous `SplatMesh` streaming (`diorama.splat`, ~13.73 MB vs 401–591 MB `splat.ply`), global `SplatEdit` `BOX` Sky Crop (**ON by default**), global `SplatEdit` `PLANE` all-axis watermelon slicing (`Z` default, `X`, `Y`, `Flip`, `Box`, presets `Dollhouse`/`50%`/`1.5m`/`Full`) with translucent teal cut-plane rim indicator, **Hitboxes OFF by default** (lazily reusing `tsdfSurfaceMesh` Fresnel silhouette + OBB edges when toggled ON), `ResizeObserver`, `webglcontextlost`, and `forceContextLoss()` disposal.
  - `[MODIFY]` `frontend/src/pages/ViewerPage.tsx` — removed `showMap3D` from the greedy voxel-mesher trigger (eliminating the ~5 s open freeze), hid `PlaybackDock` while `showMap3D` is open (eliminating the slider overlap), paused invisible live frame rendering via `showMap3DRef`, skipped eager `hologram_points.bin` fetch when a splat URL exists, and wired `diorama-splat` / `diorama-meta` / `tsdfSurfaceMesh`.
  - `[MODIFY]` `frontend/src/api/types.ts`, `frontend/src/api/client.ts`, `frontend/src/components/__tests__/HologramOverview3D.test.tsx`.
- **Docs:** Updated `docs/CLI.md`, `docs/README.md`, `docs/api/openapi.json`, and `docs/milestones/M4_10_PLAN.md`.

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| **L1 Unit & API** | `pytest tests/unit/test_diorama_splat.py tests/api/test_diorama_api.py tests/unit/test_m2_4_tiers_and_api.py -q` | PASS | `23 passed in 4.55s` |
| **L1 Frontend + Build** | `npm run typecheck; npm test -- --run; npm run build` | PASS | `0` TS errors; `41/41` files (`143/143` tests); `2064` modules built in `8.95s` |
| **L2 Math/Geom** | `dioramaModel.test.ts` | PASS | ENU→Three `BOX` half-extents (`2 * scale === span`), `Z`/`X`/`Y` `PLANE` signs + `Flip`, degenerate slider clamping |
| **L3 VRAM / Size** | Real CLI runs + `forceContextLoss()` | PASS | `0 MB` backend VRAM; `13.73 MB` `diorama.splat` (`~29–43×` smaller than `401–591 MB` `splat.ply`) |
| **L4 Real-Data Integration** | `python -m d2m.collision.cli diorama <run>` across all 5 cached runs + PNG preview audit | PASS | `5/5` succeeded in `0.57–1.69 s` (see table below) |
| **L5 Regression** | Full frontend test suite + `test_m2_4_tiers_and_api.py` | PASS | Zero regressions; greedy mesher & `EdgesGeometry` eliminated from overview open |

### Real Cached Run Filter Breakdown (`C:\d2m_cache\runs\`)

| Run | Source Chosen | Time | Output | Kept / Raw | Bounds | Opacity | Scale | Sky Color | Isolated | Cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pr2_0006_120_240_47k_3m` | `scene.splat` | `0.57 s` | `13.73 MB` | `450,000 / 1,696,433` | `263,296` | `529,446` | `668` | `11,607` | `765` | `440,651` |
| `pr2_0006_120_240_47k_3m_1024` | `scene.splat` | `0.58 s` | `13.73 MB` | `450,000 / 1,574,826` | `187,937` | `476,361` | `349` | `16,702` | `800` | `442,677` |
| `prof_demo_0006_0_340` | `scene.splat` | `0.65 s` | `13.73 MB` | `450,000 / 1,700,205` | `640,190` | `292,654` | `688` | `4,988` | `854` | `310,831` |
| `spirula_0006_120s` | **`splat.ply`** *(auto-fallback)* | `1.36 s` | `13.73 MB` | `450,000 / 1,999,999` | `486,472` | `436,180` | `1,003` | `4,457` | `744` | `621,143` |
| `spirula_0006_full` | `splat.ply` | `1.69 s` | `13.73 MB` | `450,000 / 2,499,995` | `315,905` | `378,062` | `2,536` | `11,864` | `916` | `1,340,712` |

Visual preview sheets saved in conversation scratch folder (`m410_previews/`) and inspected: `prof_demo_0006_0_340.png`, `spirula_0006_full.png`, `spirula_0006_120s_v2.png`, and `pr2_0006_120_240_47k_3m_v2.png`. All four show crisp building walls, warm interiors, trees, and ground vehicles with **zero sky domes, clouds, or floating air dust** and clean **50% Z-slices**.

## 3. Exit Gates Checklist

- [x] `diorama.splat` + `diorama_meta.json` generated on all 5 cached runs (`<= 15.0 MB` each).
- [x] Sky dome, oversized cloud blobs, haze, zenith sky-color patches, and isolated air specks filtered and logged.
- [x] Visual previews inspected clean (no blocking cloud/dust canopy).
- [x] Overview open skips greedy voxel meshing and `EdgesGeometry`.
- [x] Defaults: **Sky Crop ON**, **Hitboxes OFF**, **`Z` axis slider (`0%–100%`)**, **`PlaybackDock` hidden while overview open**.
- [x] `Z`, `X`, `Y`, `Flip`, and `Box` slicing verified in L2 math + component tests.
- [x] Backend tests, OpenAPI export, frontend `typecheck`, `vitest`, and `vite build` pass green.

## 4. Deviations, Bugs Found & Known Limitations

- **Real-data bug caught during visual audit:** `spirula_0006_120s/scene.splat` is an unaligned legacy normalized `[-1, 1]` export alongside an ENU-aligned `splat.ply`. Added `_records_align_with_path()` in `diorama_splat.py` to detect scale/overlap mismatch and automatically fall back to `splat.ply`; re-verified visually via `spirula_0006_120s_v2.png`.
- **Signature bug caught immediately:** `_load_optional_solid_grid()` initially passed `dims` instead of `collision_meta` to `decode_collision_grid()`; fixed and covered by unit tests.
- **Note on live WebGL visual verification:** jsdom tests do not provide a WebGL2 context, so live visual rendering inside `@sparkjsdev/spark`'s `SplatEdit` pipeline should be spot-checked in the browser when you restart the viewer (if `SplatEdit` ever ignores a global sibling node in Spark 2.5.0, the fallback noted in `M4_10_PLAN.md` Risk 2 is attaching edits via `splatMesh.editable = true; splatMesh.edits = [cropEdit, sliceEdit]`).
- **Git status:** Both `M4.9` (tactical minimap) and `M4.10` (diorama overview) remain uncommitted locally until requested.

## 5. Handoff Notes

- Refresh the running viewer/API backend to pick up `/api/viewer/{job_id}/diorama-splat` and `/diorama-meta`, then open the 3D Map overview on `prof_demo_0006_0_340` or `spirula_0006_full` and test `Z / X / Y / Box`, `Flip`, `Sky Crop`, and `Hitboxes`.
- All 5 cached runs already have `diorama.splat` + `diorama_meta.json` ready on disk — no re-training needed.
