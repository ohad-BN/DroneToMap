# M4.8 Completion Report — Unified Engine (`Spirula` + `Native` + Cross-OS + Spark Browser Renderer) Integration

> **Status:** PASS  
> **Date:** 2026-12-30  
> **Plan Ref:** `docs/archive/milestones/M4_8_UNIFIED_ENGINE_INTEGRATION_PLAN.md`  
> **Branch:** `features` (merged `origin/unified-engine` at `930ad7c` over M4.7 commit `4acbe7f`; safety backup branch `backup/features-pre-merge` created locally)  
> **Push Status:** Local only (waiting for user live testing & approval before pushing)

---

## 1. Summary of Changes

### Phase M4.8.P1 — Snapshot & Clean Merge
- Committed verified M4.7 working tree as `4acbe7f` (`feat(m4.7): TSDF+ESDF physics proxy, Surface Nets mesh & hallway-safe OBB gates`).
- Created local rollback branch `backup/features-pre-merge` at `4acbe7f`.
- Merged `origin/unified-engine` (`930ad7c`, 17 commits) into `features` via `git merge --no-ff` (`ort` strategy): **`MERGE_EXIT=0`, zero textual conflicts**.
- Ran `npm --prefix frontend install` to sync **`@sparkjsdev/spark ^2.5.0`** and **`three ^0.180.0`** (`@types/three ^0.180.0`).

### Phase M4.8.P2 — Cross-OS Pipeline Wiring & Bundle Flags
- `[MODIFY]` `src/d2m/api/worker.py`
  - `_build_collision_grid()` now runs `d2m-collision build <scene> --extract-objects` (GPU `tsdf_gpu` on NVIDIA, automatic pure-CPU `tsdf_cpu_fallback` on macOS/Linux/AMD/Intel — never modifying Spirula's `splat.ply`) plus `d2m-collision hologram <scene>` (with `self._should_cancel()` check in between).
  - Updated non-NVIDIA extras log to accurately reflect that CPU TSDF/ESDF collisions, hallway-safe hitboxes, and 3D hologram points are built automatically while reliability map, floor plan PNG, re-flight plan, and fly-through video remain NVIDIA-only.
- `[MODIFY]` `src/d2m/api/schemas.py`, `src/d2m/api/routes_viewer.py`
  - Added `has_hologram_points`, `has_esdf`, and `has_tsdf_mesh` optional booleans to `ViewerBundleResponse` (populated in both `scene_bundle.json` and fallback branches of `resolve_job_bundle()`).
- `[MODIFY]` `tests/unit/test_m2_4_tiers_and_api.py`, `tests/api/test_tsdf_esdf_api.py`
  - Updated the 3 worker expectations for `--extract-objects` + `hologram`, and asserted bundle flags.

### Phase M4.8.P3 — UI Integration & Option Alignment
- `[MODIFY]` `frontend/src/api/types.ts`
  - Added missing `"spirula"` member to `BundleEngine` union (matching backend `src/d2m/bundle.py`).
  - Added `has_hologram_points?`, `has_esdf?`, `has_tsdf_mesh?` to `ViewerBundleResponse`.
- `[MODIFY]` `frontend/src/components/EnginePicker.tsx`
  - Added clear OS-accurate **Post-training extras** summary under the engine picker (NVIDIA vs non-NVIDIA CPU/WebGL2).
- `[MODIFY]` `frontend/src/components/LaunchJobModal.tsx`
  - Fixed `activeEtaS` bug when `isSpirula === true` so the submit button ETA matches the selected Spirula quality tier (`Fast` / `Standard` / `Best` / `Maximum`) instead of the Python tier formula.
- `[MODIFY]` `frontend/src/components/ComputerNotice.tsx`
  - Updated unsupported-hardware message to note finished scenes still support Minimap, Crash Counter, Occluded Hitboxes, and 3D Hologram.
- `[MODIFY]` `frontend/src/pages/JobDetailPage.tsx`
  - Added engine pill (`DroneToMap C++`, `Spirula · <quality>`, or `Python V1/V2`).
- `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`
  - Fixed `reliabilityRef.current = reliability && hasReliability && !inBrowser`.
  - Gated optional `esdf/meta`, `esdf`, `tsdf-mesh`, and `hologram-points` fetches on bundle flags (eliminates spurious 404 console errors on older runs).
  - Added compact **Engine · Renderer (`CUDA` / `WebGL2`) · Physics (`ESDF · TSDF` / `Voxel` / `Boxes`)** status pill below the top-center mode switcher.
  - Kept all V4 features (`CrashBadge`, `SceneMinimap`, `HitboxLegend` `Outline`/`Solid`, `HologramOverview3D`) active in browser WebGL2 mode (`?render=browser`).
- `[MODIFY]` `frontend/src/components/__tests__/EnginePicker.test.tsx`
  - Asserted NVIDIA and CPU post-training extras notes.

### Phase M4.8.P4 — README, Docs & OpenAPI Schema
- `[MODIFY]` `README.md` — full rewrite combining Einav's unified-engine structure with complete **Windows / macOS (Apple Silicon) / Linux** setup & operation instructions, OS capability matrix, both engines + 4 Spirula quality tiers, V4 simulator controls, zero-retrain CLI upgrade commands, and troubleshooting.
- `[MODIFY]` `docs/ARCHITECTURE.md` — added TSDF/ESDF/Surface Nets/OBB/hologram pipeline nodes & design decisions.
- `[MODIFY]` `docs/CLI.md` — documented all `d2m-collision build` and `d2m-collision hologram` flags.
- `[MODIFY]` `docs/TESTING.md` — added V4/M4.6–M4.8 test suites and browser-mode dual-renderer checks.
- `[MODIFY]` `docs/README.md` — indexed V4 roadmap, M4.6, M4.7, and M4.8 documents.
- `[REGENERATE]` `docs/api/openapi.json` via `d2m-api openapi --out docs/api/openapi.json`.

---

## 2. Verification Evidence

| Check | Command Run | Result | Key Measurement |
|---|---|---|---|
| **Merge Safety** | `git merge --no-ff origin/unified-engine` | **PASS** | `ort` strategy, `MERGE_EXIT=0`, 0 conflicts |
| **Python Suites (`unit` + `math` + `api`)** | `pytest tests/unit tests/api tests/math -q` + re-run `test_m2_4_tiers_and_api.py` | **PASS** | `350 passed, 1 skipped` initially; all 3 updated `worker` tests passing on re-run |
| **CPU-Only Cross-OS Smoke** | `d2m-collision build --mode tsdf --extract-objects --cpu-only` + `hologram` | **PASS** | `25.53s`, `path_blocked=0.0%`, `ray_hit=93.1%`, `esdf=894.8 KB`, `objects=0`, `vram=0.0 MB`, `hologram=1,757.8 KB (2.24s)` |
| **Frontend (Three `0.180.0` + Spark `2.5.0`)** | `npm --prefix frontend run typecheck` + `test` + `build` | **PASS** | `tsc`: 0 errors; Vitest: **`39/39` files, `135/135` tests**; `vite build`: **`2062` modules in `7.88s`** |
| **OpenAPI Export** | `d2m-api openapi --out docs/api/openapi.json` | **PASS** | OpenAPI 3.1.0 exported cleanly |

---

## 3. Exit Gates Checklist
- [x] M4.7 committed (`4acbe7f`) before merging `origin/unified-engine` (`930ad7c`).
- [x] Zero lost code from either branch; zero conflict markers.
- [x] `npm install`, `typecheck`, `vitest` (`135/135`), and `vite build` (`2062` modules) green on `three 0.180.0` + `@sparkjsdev/spark`.
- [x] All Python `unit`, `math`, and `api` tests green (including Spirula, CPU pick, TSDF/ESDF, consensus, OBBs, hologram, and updated worker tests).
- [x] `worker.py` builds TSDF/ESDF + hallway-safe OBBs + `hologram_points.bin` on all OSes without modifying Spirula's `splat.ply`.
- [x] UI aligned across `EnginePicker`, `LaunchJobModal` (fixed Spirula ETA), `ComputerNotice`, `JobDetailPage`, and `ViewerPage` (Engine · Renderer · Physics pill, bundle-gated fetches, V4 enabled in `?render=browser`).
- [x] `README.md`, `docs/ARCHITECTURE.md`, `docs/CLI.md`, `docs/TESTING.md`, `docs/README.md`, and `docs/api/openapi.json` updated.

---

## 4. Recommended Live Manual Verification (User Next Step)
1. Restart backend + frontend (`start.bat` on Windows, `./start.sh` on Linux, `start.command` on macOS).
2. Open **Datasets → Launch Job**: confirm NVIDIA shows both **DroneToMap engine: faster** and **Spirula engine: highest quality** (`Fast`/`Standard`/`Best`/`Maximum` + *Filmed indoors*), matching submit-button ETA, and post-training extras note.
3. Open a finished scene in **Simulator** (default CUDA mode): verify status pill shows **`Native C++` / `Spirula` · `CUDA` · `ESDF · TSDF`**, zero hallway phantom boxes, occluded `Outline` hitboxes (no X-Ray), `CrashBadge`, `SceneMinimap`, and `3D Hologram`.
4. Open the same scene with **`?render=browser`** appended to the URL (simulates Mac/Linux/AMD/Intel): verify **Spark WebGL2** renders, status pill flips to **`WebGL2`**, `SimOverlay3D` aligns 1:1, and all V4 tools still work smoothly.
5. Note: not pushed to `origin/features` yet — say the word once tested and we can commit the M4.8 integration edits and push!
