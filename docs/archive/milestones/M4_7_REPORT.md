# M4.7 Completion Report — Robust TSDF + ESDF Physics Proxy & Smooth Surface Collision Mesh

> **Status:** PASS  
> **Date:** 2026-12-30  
> **Plan Ref:** `docs/archive/milestones/M4_7_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB)`  
> **Branch:** `features` (merge-safe with `origin/unified-engine`)

## 1. Summary of Changes

### Backend — Volumetric TSDF / ESDF & Hardened OBB Gates
- `[NEW]` `src/d2m/collision/tsdf_esdf.py`
  - **Weighted TSDF Fusion** (`integrate_depth_rays_into_tsdf`, `build_tsdf_from_ply_gpu`): reuses M4.6 `gsplat` multi-view depth-spread + grazing-angle rendering (`max_spread_m=0.10`, `max_incidence_deg=72.0`), pushes confirmed hallway air strongly positive (`+1.0`), integrates signed surface bands across `[d - trunc_m, d + trunc_m]`, deduplicates per-stop voxel weight (`<= 1.0` per stop), locks the flight corridor positive, and includes adaptive retry if pass-1 `ray_hit_pct < 25%`.
  - **Pure-CPU Cross-OS Fallback** (`build_tsdf_cpu_fallback`): strict opacity/scale gate + `cKDTree` Statistical Outlier Removal + ray-carved TSDF/ESDF corridor (zero CUDA/`gsplat` required).
  - **Euclidean Signed Distance Field (ESDF)** (`compute_esdf`, `encode_esdf_grid`, `decode_esdf_grid`): `scipy.ndimage.distance_transform_edt`, quantized to x-major `int8` `[-127, 127]` (`[-0.8 m, +2.4 m]` → `0.0126 m` resolution) + `zlib`.
  - **Pure-NumPy Surface Nets Mesh Extractor** (`extract_surface_nets_mesh`, `encode_tsdf_mesh`, `decode_tsdf_mesh`): zero new heavy Python dependencies; extracts smooth zero-crossing quads exclusively at `observed solid ↔ observed free` transitions, right-handed outward normals, sparse `connected_components` island pruning (`min_island_tris=40`), `zlib`-compressed `D2MM` binary codec.
- `[MODIFY]` `src/d2m/collision/object_extractor.py`
  - Added 4 hard physical gates on auto-extracted OBBs: **(1) path clearance** (`>= 0.35 m` from `path.json`), **(2) ESDF free-space purity** (`< 5%` interior voxels with `esdf > +voxel_m`), **(3) solidity / fill ratio** (`>= 0.28`), and **(4) physical size cap** (`<= 3.5 m` per axis).
  - Added rejection counters (`rejected_path`, `rejected_hollow`, `rejected_free_space`, `rejected_size`) to stats.
- `[MODIFY]` `src/d2m/collision/cli.py`
  - Added `--mode tsdf` as the new default (`choices=["tsdf", "consensus", "legacy"]`), writing `esdf_grid.bin`, `esdf_meta.json`, `tsdf_mesh.bin`, backward-compatible `collision_grid.bin`, and hardened `hitboxes.json`.
- `[MODIFY]` `src/d2m/api/schemas.py` & `src/d2m/api/routes_viewer.py`
  - Added read-only endpoints `GET /api/viewer/{job_id}/esdf/meta`, `GET /api/viewer/{job_id}/esdf`, and `GET /api/viewer/{job_id}/tsdf-mesh` (clean 404 on legacy runs, identical path-security guards).

### Frontend — Smooth ESDF Wall-Sliding & TSDF Surface Outlines
- `[MODIFY]` `frontend/src/api/types.ts` & `frontend/src/api/client.ts` — added `EsdfMeta`, `getViewerEsdfMeta`, `getViewerEsdfGrid`, `getViewerTsdfMesh`.
- `[NEW]` `frontend/src/viewer/tsdfMeshLoader.ts` — `D2MM` binary decoder with direct ENU→Three.js Y-up conversion (`(x, z, -y)`).
- `[MODIFY]` `frontend/src/viewer/collisionWorld.ts` — added `attachEsdf` / `attachEsdfArray`, O(1) trilinear `sampleEsdfDistance`, central-difference `sampleEsdfGradient`, smooth continuous ESDF contact resolution in `resolveSphere` (seamless fallback to voxel grid when ESDF is absent or out of bounds), and ESDF-aware `isPointSolid`.
- `[MODIFY]` `frontend/src/viewer/simOverlay3d.ts` & `frontend/src/pages/ViewerPage.tsx` — added `setTsdfSurfaceMesh()` routing the smooth Surface Nets mesh through M4.6 Two-Pass Hardware Depth-Prepass occluded outlines (zero X-Ray bleed), loading ESDF + `tsdf_mesh.bin` in parallel with graceful 404 fallback.

### Tests Added / Updated
- `[NEW]` `tests/unit/test_tsdf_esdf.py` (4 tests)
- `[MODIFY]` `tests/unit/test_object_extractor.py` (+1 comprehensive 4-gate test)
- `[NEW]` `tests/api/test_tsdf_esdf_api.py` (1 round-trip + 404 + traversal test)
- `[NEW]` `frontend/src/viewer/__tests__/esdfCollision.test.ts` (3 tests)

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| **L1 Unit & API (Backend)** | `pytest tests/unit/test_tsdf_esdf.py tests/unit/test_object_extractor.py tests/unit/test_depth_consensus.py tests/unit/test_semantic_labeler.py tests/api -q` | **PASS** | `66 passed in 27.07s` |
| **L1 Unit & Build (Frontend)** | `npm --prefix frontend run typecheck` + `test` + `build` | **PASS** | `tsc`: 0 errors; Vitest: `37/37` files, `126/126` tests; `vite build`: `2057` modules in `6.54s` |
| **L2 Math/Geom** | TSDF floater ray-carving, `int8` quantization (`<= 0.0126 m`), Surface Nets outward normals + island pruning + bit-exact `D2MM`, ESDF trilinear + 45° angled wall sliding (`|vn| < 0.05`) | **PASS** | All invariants satisfied, zero NaN/Inf |
| **L3 CUDA/VRAM** | Real GPU TSDF fusion across all 5 cached runs (RTX 4070 Laptop 8 GB) | **PASS** | Peak **`1,140.2 – 1,813.3 MB`** (`< 2,000 MB` target, `<< 7,200 MB` cap) |
| **L4 Synthetic Hallway & Real Scenes** | Synthetic 12 m × 3 m hallway with 15 mid-air floaters + all 5 real runs in `C:\d2m_cache\runs\` | **PASS** | `path_blocked=0.0%` on **all 5 real scenes**, `esdf > +0.4 m` in hallway center |
| **L5 M4.6 → M4.7 Regression & Merge-Safety** | Hallway purity audit below + `git merge-tree --write-tree features origin/unified-engine` | **PASS** | `path_hits: 4→0`, `hollow: 10→0 / 9→0`, `merge-tree exit 0` |

### All 5 Real Cached Scenes — TSDF + ESDF + Hallway Purity Audit

| Scene | Time | `path_blocked` | `ray_hit` (M4.6 → M4.7) | `esdf` | Surface Nets Mesh | Boxes (M4.6 → M4.7) | `path_hits` | `hollow` | Rejected (`path / hollow / free / size`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pr2_0006_120_240_47k_3m` | `34.42s` | **`0.0%`** | `73.7% → 83.85%` | `616.0 KB` | `44,602 tris (688.7 KB)` | `2 → 1` | **`0`** | **`0`** | `0 / 1 / 14 / 2` | `1,234.9 MB` |
| `pr2_0006_120_240_47k_3m_1024` | `35.19s` | **`0.0%`** | `82.2% → 89.71%` | `583.0 KB` | `45,658 tris (699.9 KB)` | `1 → 2` | **`0`** | **`0`** | `0 / 1 / 10 / 1` | `1,140.2 MB` |
| `prof_demo_0006_0_340` | `97.54s` | **`0.0%`** | `62.0% → 68.51%` | `1,503.0 KB` | `193,730 tris (3,002.3 KB)` | **`21 → 4`** | **`0`** (was `4`) | **`0`** (was `10`) | `0 / 11 / 73 / 30` | `1,237.3 MB` |
| `spirula_0006_120s` | `43.63s` | **`0.0%`** | **`16.9% → 30.31%`** | `1,167.0 KB` | `57,364 tris (911.2 KB)` | **`21 → 3`** | **`0`** (was `4`) | **`0`** (was `9`) | `0 / 11 / 44 / 33` | `1,448.7 MB` |
| `spirula_0006_full` | `81.68s` | **`0.0%`** | **`47.1% → 62.19%`** | `1,311.2 KB` | `108,352 tris (1,716.0 KB)` | `7 → 6` | **`0`** | **`0`** | `1 / 9 / 70 / 35` | `1,813.3 MB` |

---

## 3. Exit Gates Checklist
- [x] **Zero Hallway Phantom Boxes:** `path_hits == 0` and `hollow == 0` on **all 5/5** real cached runs.
- [x] **Smooth TSDF/ESDF Physics:** ESDF trilinear resolver + continuous gradient sliding verified (including 45° angled wall test).
- [x] **Clean Surface Proxy Mesh:** Pure-NumPy Surface Nets produces finite, outward-oriented `D2MM` `tsdf_mesh.bin` with disconnected islands pruned (`min_island_tris=40`).
- [x] **Zero X-Ray Regressions:** `SimOverlay3D.setTsdfSurfaceMesh()` renders through M4.6 Two-Pass Hardware Depth-Prepass occluded outlines (default `"outline"`).
- [x] **Backward Compatible:** Older runs without `esdf_grid.bin` / `tsdf_mesh.bin` silently fall back to `collision_grid.bin` + greedy voxel mesh.
- [x] **VRAM & Cross-OS Safe:** Peak VRAM `1,140–1,813 MB` (`<< 7,200 MB`); zero new heavy Python dependencies; CPU fallback passes deterministically.
- [x] **Merge-Safety:** Zero edits to `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, `src/d2m/api/worker.py`, `src/d2m/api/tiers.py`, `scripts/`, or `start.bat`; `git merge-tree --write-tree features origin/unified-engine` exited `0`.

---

## 4. Known Caveats & Next Steps
- **No heavy external packages added:** Surface Nets runs cleanly in pure NumPy/SciPy (slightly heavier triangle counts on huge scenes like `prof_demo_0006_0_340` at `193.7k tris / 3.0 MB`; optional quadric decimation can shrink further if needed).
- **Not committed/pushed yet** — waiting for user review / browser test.
- **Note for live browser test:** Restart the backend server so the 3 new endpoints (`/esdf/meta`, `/esdf`, `/tsdf-mesh`) are registered, then open any of the 5 upgraded scenes in Simulator mode — status badge will show **`· ESDF · TSDF (XX,XXX tris)`**.
