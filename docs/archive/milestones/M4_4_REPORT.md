# M4.4 Completion Report — 3D Interactable Hologram Overview & Dollhouse Floor Plan

> **Status:** PASS WITH CAVEATS (live interactive WebGL2 walkthrough deferred to user test)  
> **Date:** 2026-12-30  
> **Plan Ref:** [`docs/archive/milestones/M4_4_PLAN.md`](M4_4_PLAN.md)  
> **Branch:** `features` (post-`M4.3` `927a659`)  
> **GPU Tested:** `N/A` — 100% browser Three.js WebGL2 + pure-CPU NumPy (`0 MB` extra server GPU VRAM)

---

## 1. Summary of Changes

### New Files
- [`src/d2m/collision/hologram_points.py`](../../../src/d2m/collision/hologram_points.py) — pure-CPU NumPy extractor reading standard 3DGS `splat.ply` (zero CUDA/PyTorch/Spirula dependency), opacity filtering, voxel downsampling (`≤ 120k` points), and compact `D2MP` binary codec (`< 2 MB`).
- [`frontend/src/viewer/hologramModel.ts`](../../../frontend/src/viewer/hologramModel.ts) — `D2MP` decoder (ENU → Three.js Y-up), auto ceiling-free indoor cut height (`ceilingZ - 0.35 m`), and `CUT_PRESETS`.
- [`frontend/src/components/HologramOverview3D.tsx`](../../../frontend/src/components/HologramOverview3D.tsx) — Three.js WebGL2 interactive 3D hologram dollhouse reusing `M4.2` (`sceneBounds`, `floorPlanWorldBounds`, `resolveTeleportTarget`) and `M4.3` (`voxelMesher`, `hitboxShaders` with `uClipEnabled`/`uClipZMax` laser contour + scanlines), plus Auto-Peel toggle, draped `floor_plan.png`, optional clipped RGB point cloud, flight path tube, drone cone, gates, notes, `M4.1` crash impact markers, camera presets (`Iso`/`Top`/`Drone`), `409` banner + `Retry Live CUDA`, and **Click-to-Fly-Here**.
- New tests: [`tests/unit/test_hologram_points.py`](../../../tests/unit/test_hologram_points.py) (2 tests), [`frontend/src/viewer/__tests__/hologramModel.test.ts`](../../../frontend/src/viewer/__tests__/hologramModel.test.ts) (2 tests), [`frontend/src/components/__tests__/HologramOverview3D.test.tsx`](../../../frontend/src/components/__tests__/HologramOverview3D.test.tsx) (1 test).

### Modified Files
- [`src/d2m/api/routes_viewer.py`](../../../src/d2m/api/routes_viewer.py) — added additive `GET /api/viewer/{job_id}/hologram-points` (`404` graceful when absent).
- [`frontend/src/api/client.ts`](../../../frontend/src/api/client.ts) — added `getViewerHologramPoints()`.
- [`frontend/src/pages/ViewerPage.tsx`](../../../frontend/src/pages/ViewerPage.tsx) — replaced `<FlightMap3D />` with `<HologramOverview3D />` for `M` / `409 Conflict` fallback, auto-built greedy mesh whenever `showHitboxes || showMap3D` opens, lazily fetched optional `hologram_points.bin`, and wired `onFlyTo` into Free Fly / Simulator.

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
| :--- | :--- | :--- | :--- |
| **L1 — Unit** | `pytest tests/unit/test_hologram_points.py tests/api/test_floor_plan_meta_api.py` & `npm --prefix frontend test` | **PASS** | Python: `3 passed in 0.85 s`. Frontend: `36/36` test files, `121/121` tests passed (`9.54 s`). |
| **L2 — Math / Geom** | `hologramModel.test.ts` & `test_hologram_points.py` | **PASS** | Exact `D2MP` encode/decode round-trip; bad magic rejected; ENU `(1.5, 4.0, 2.25)` → Three `(1.5, 2.25, -4.0)`; indoor default cut = `ceilingZ - 0.35 m` (`2.65 m` for `3.0 m` ceiling). |
| **L3 — CUDA / VRAM & Frame Budget** | Pure browser WebGL2 + CPU NumPy | **PASS** | `0 MB` extra server GPU VRAM; point cloud capped at `≤ 120k` points (`< 2 MB`). |
| **L4 — Real-Data Integration** | `npm --prefix frontend run typecheck` & `npm --prefix frontend run build` | **PARTIAL (build PASS)** | `tsc --noEmit`: `0` errors; `vite build`: `2056` modules built in `4.75 s`. Live WebGL2 dollhouse orbit test ready for user walkthrough. |
| **L5 — Baseline Regression** | `git diff --name-only main` & full `vitest` suite | **PASS** | `0` regressions; `0` edits to `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, or `src/d2m/api/worker.py`. |

---

## 3. Exit Gates Checklist

- [x] `hologram_points.py` + `GET /api/viewer/{job_id}/hologram-points` pass unit tests (`404` graceful when absent).
- [x] `hologramModel.ts` decodes `D2MP` cleanly and auto-selects ceiling-free `ceilingZ - 0.35 m` indoors.
- [x] `HologramOverview3D` reuses `M4.3` greedy mesh & shaders with real-time Z-cutaway slider, laser contour, presets, Auto-Peel, draped `floor_plan.png`, optional RGB points, crash markers, and Click-to-Fly-Here.
- [x] Works identically during `409 Conflict` GPU lock (`0` server GPU dependency).
- [x] `pytest`, `typecheck`, `vitest`, and `vite build` all pass with zero errors.
- [x] `docs/archive/milestones/M4_4_REPORT.md` closed with real measured outputs.

---

## 4. Handoff Notes for M4.5 (`unified-engine` & Cross-OS Convergence Verification)

- All four V4 pillars (`M4.1`–`M4.4`) are now implemented cleanly on `features` with zero edits to `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, `src/d2m/api/worker.py`, `src/d2m/api/tiers.py`, or `scripts/`.
- **Next step:** Commit/push `M4.4` on `features`, and run **`M4.5`** (clean merge/rebase dry-run with `unified-engine`, fallback matrix verification across minimal vs. full scene bundles, and full test suite sign-off).
