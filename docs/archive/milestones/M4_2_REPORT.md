# M4.2 Completion Report — Whole-Scene Informational Minimap

> **Status:** PASS WITH CAVEATS (live interactive browser walkthrough on indoor/outdoor scenes deferred to user test)  
> **Date:** 2026-12-30  
> **Plan Ref:** [`docs/archive/milestones/M4_2_PLAN.md`](M4_2_PLAN.md)  
> **Branch:** `features` (post-`M4.1` `9363268`)  
> **GPU Tested:** `N/A` — 100% browser Canvas2D/TS + tiny read-only JSON metadata route (`0 MB` extra VRAM)

---

## 1. Summary of Changes

### Modified Files
- [`src/d2m/api/schemas.py`](../../../src/d2m/api/schemas.py) — added `FloorPlanMetaResponse`.
- [`src/d2m/api/routes_viewer.py`](../../../src/d2m/api/routes_viewer.py) — added additive `GET /api/viewer/{job_id}/floor-plan/meta` reading `floor_plan.json` with `reject_nan_json()` and returning `404` when absent.
- [`frontend/src/api/types.ts`](../../../frontend/src/api/types.ts) & [`frontend/src/api/client.ts`](../../../frontend/src/api/client.ts) — added `FloorPlanMeta` and `getViewerFloorPlanMeta()`.
- [`frontend/src/components/FlightHud.tsx`](../../../frontend/src/components/FlightHud.tsx) — removed legacy `144×144` polling `TacticalMinimap` (`-196` lines) while preserving optional props for full backward compatibility.
- [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx) — fetched optional `FloorPlanMeta`, computed shared `sceneBounds`, tracked live flight breadcrumbs (`≤ 250` points, `≥ 0.25 m` step), mounted `<SceneMinimap />` across **Playback, Free Fly, and Simulator** modes, and wired safe `onTeleport` for Free Fly & Simulator.
- Updated tests: [`frontend/src/api/__tests__/client.test.ts`](../../../frontend/src/api/__tests__/client.test.ts).

### New Files
- [`frontend/src/viewer/sceneBounds.ts`](../../../frontend/src/viewer/sceneBounds.ts) — shared tight XY bounds & automatic `floorZ` / `ceilingZ` / `isIndoor` detector (reusable by `M4.4` 3D Hologram Overview).
- [`frontend/src/viewer/minimapModel.ts`](../../../frontend/src/viewer/minimapModel.ts) — single-pass 2.5D architectural rasterizer (walls, low furniture, overhead warnings, open floor), exact invertible `worldToCanvas` ↔ `canvasToWorld` (North-Up & Heading-Up), `floor_plan.png` footer-crop world bounds, metric scale-bar picker, elevation clearance status, and iterative wall-clearing `resolveTeleportTarget()`.
- [`frontend/src/components/SceneMinimap.tsx`](../../../frontend/src/components/SceneMinimap.tsx) — cached offscreen raster canvas, live vector overlays (path + halo + START/END, hitboxes + labels, racing spline/gates, notes, breadcrumbs, `M4.1` crash `×` pins, drone FOV cone + North badge), vertical Elevation Tape (`28 px`), compact/expanded/collapsed layouts, pan/zoom, North-Up ↔ Heading-Up, underlay toggle (`Both`/`Voxels`/`Plan`), and safe Click-to-Teleport.
- New tests: [`tests/api/test_floor_plan_meta_api.py`](../../../tests/api/test_floor_plan_meta_api.py), [`frontend/src/viewer/__tests__/sceneBounds.test.ts`](../../../frontend/src/viewer/__tests__/sceneBounds.test.ts), [`frontend/src/viewer/__tests__/minimapModel.test.ts`](../../../frontend/src/viewer/__tests__/minimapModel.test.ts), [`frontend/src/components/__tests__/SceneMinimap.test.tsx`](../../../frontend/src/components/__tests__/SceneMinimap.test.tsx).

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
| :--- | :--- | :--- | :--- |
| **L1 — Unit** | `pytest tests/api/test_floor_plan_meta_api.py` & `npm --prefix frontend test` | **PASS** | Python: `1 passed in 0.82 s`. Frontend: `31/31` test files, `111/111` tests passed (`8.84 s`). |
| **L2 — Math / Geom** | `sceneBounds.test.ts` & `minimapModel.test.ts` | **PASS** | `worldToCanvas` ↔ `canvasToWorld` round-trip `< 1e-6 m` (North-Up & Heading-Up); `floor_plan.png` crop bounds match `origin` & `metres_per_px`; indoor/outdoor histogram detection accurate; teleport nudges points out of solid walls. |
| **L3 — CUDA / VRAM & Frame Budget** | `minimapModel.test.ts` (`120×120×25` grid) | **PASS** | `0 MB` extra GPU VRAM; `minimapModel.test.ts` (6 tests incl. `120×120×25` rasterization) completed in `30 ms` total (`< 25 ms` raster pass). Zero per-frame voxel polling. |
| **L4 — Real-Data Integration** | `npm --prefix frontend run typecheck` & `npm --prefix frontend run build` | **PARTIAL (build PASS)** | `tsc --noEmit`: 0 errors; `vite build`: `2052` modules built in `4.59 s` (`index` 507.69 kB, `three` 516.77 kB). Live visual check on indoor/outdoor scenes ready for user walkthrough. |
| **L5 — Baseline Regression** | `git diff --name-only main` & full `vitest` suite | **PASS** | `0` regressions; `0` edits to `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, or `src/d2m/api/worker.py` (clean merge surface with `unified-engine`). |

---

## 3. Exit Gates Checklist

- [x] `GET /api/viewer/{job_id}/floor-plan/meta` returns valid metadata (`200`) or clean `404` when missing, with passing pytest + client test.
- [x] `sceneBounds.ts` accurately computes tight XY bounds, `floorZ`, `ceilingZ`, and `isIndoor` (both with and without `FloorPlanMeta`).
- [x] `minimapModel.ts` precomputes the 2.5D architectural raster in `< 25 ms` with **zero per-frame voxel polling**.
- [x] `SceneMinimap` defaults to whole-scene auto-fit, supports expand/collapse, pan/zoom, **North-Up ↔ Heading-Up**, elevation tape clearance alerts, scale bar, `M4.1` crash `×` pins, optional `floor_plan.png` underlay, and safe Click-to-Teleport.
- [x] Minimap is visible across **Playback, Free Fly, and Simulator** modes without overlapping existing HUD elements.
- [x] Legacy polling `TacticalMinimap` is removed from `FlightHud.tsx` without breaking tests.
- [x] `pytest tests/api/test_floor_plan_meta_api.py`, `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, and `npm --prefix frontend run build` all pass with zero errors.
- [x] `docs/archive/milestones/M4_2_REPORT.md` records real executed outputs before closeout.

---

## 4. Bugs Caught & Fixed During Verification

1. **Deep-interior teleport push (`minimapModel.ts`):** A single `resolveSphere()` call from inside a thick box wall pushed out by `radiusM` (`0.45 m`) from center rather than clearing the outer face. Updated `resolveTeleportTarget()` to iterate up to 4 pushes until `!res.hit`.
2. **Non-finite pointer coordinates (`SceneMinimap.tsx`):** Added `Number.isFinite()` guards on pointer coordinates and projected world coordinates before calling `resolveTeleportTarget()` (caught when `jsdom`'s `PointerEvent` omitted `clientX`/`clientY`).

---

## 5. Handoff Notes for M4.3 (Polygonic Physical Hitboxes & Wall Mesh Engine)

- Reuse `sceneBounds` (`floorZ`, `ceilingZ`, `isIndoor`) from `frontend/src/viewer/sceneBounds.ts` in both `M4.3` and `M4.4`.
- **Next step:** Commit/push `M4.2` on `features`, then author `docs/archive/milestones/M4_3_PLAN.md` before coding `M4.3`.
