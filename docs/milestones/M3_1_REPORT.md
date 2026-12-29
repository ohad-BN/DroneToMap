# M3.1 Report — Scene Bundle Contract, `frames_index.json` & `devenav` Swap Layer

> **Status:** **`PASS`**  
> **Branch:** `devohad`  
> **Plan:** [M3_1_PLAN.md](M3_1_PLAN.md)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Peak VRAM:** **`0 MB`** *(CPU-only contract, CLI & API milestone)*

---

## 1. Summary of Delivered Artifacts

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **Bundle & Frame Index Core** | `src/d2m/bundle.py` | Frozen `scene_bundle.json` (`1.0`) + `frames_index.json` (`1.0`, `quat_wxyz` body-to-ENU), safe relative path validation, unit-quaternion + finite-float checks, atomic strict JSON writes |
| **Export Pipeline Hooks** | `src/d2m/gs/export.py`, `src/d2m/cli/train_gs.py`, `src/d2m/cli/blindspots.py` | `export_scene_bundle_artifacts(...)` automatically emits `frames_index.json` + `scene_bundle.json` alongside `path.json` (gracefully falls back when mocked/absent) |
| **API Schemas & Route** | `src/d2m/api/schemas.py`, `src/d2m/api/routes_viewer.py`, `src/d2m/api/routes_jobs.py` | `GET /api/viewer/{job_id}/bundle` (`ViewerBundleResponse`), strips host `extracted_dir`/`source_manifest`, synthesized fallback for legacy runs, traversal protection |
| **Frontend API Client** | `frontend/src/api/types.ts`, `frontend/src/api/client.ts` | `BundleEngine`, `FrameFormat`, `ViewerBundleResponse`, `getViewerBundle()` |
| **Backfill & Validate CLI** | `src/d2m/cli/bundle.py`, `pyproject.toml` | `d2m-bundle backfill` & `d2m-bundle validate` (`python -m d2m.cli.bundle`; `d2m-bundle.exe` entry point registered in `pyproject.toml`) |
| **L1/L2/API Tests** | `tests/unit/test_m3_1_bundle.py`, `tests/math/test_m3_1_bundle_invariants.py`, `tests/api/test_m3_1_bundle_api.py` | Unit, math invariants (`quat_wxyz` norm & `path.json` parity), `devenav` swap test, and FastAPI `TestClient` coverage |

---

## 2. 5-Layer Verification Evidence

| Layer | Command / Check | Measured Result |
| :--- | :--- | :--- |
| **L1 — Unit & API** | `pytest tests/unit/test_m3_1_bundle.py tests/api/test_m3_1_bundle_api.py -q` | **PASS** (included in `212 passed`) |
| **L2 — Math / Geom** | `pytest tests/math/test_m3_1_bundle_invariants.py -q` | **PASS** (`\|‖q‖ - 1\| < 1e-5`, monotonic `t_s`, exact `path.json` parity) |
| **L3 — VRAM / Perf** | CPU-only contract & CLI | **`0 MB` VRAM**; `M3.1` unit+math+API suite ran in `3.64 s` |
| **L4 — Real Anchors** | `python -m d2m.cli.bundle backfill` & `validate` on all 3 anchor runs | **`m2_5_0006_120s`:** `VALID` (`d2m_v2`, `376` frames, `rig_extrinsics=True`, `skybox=True`)<br>**`m10_5_hero_0006_25s`:** `VALID` (`d2m_v1`, `80` frames, pose-only fallback)<br>**`v2_indoor_0006_150_210`:** `VALID` (`d2m_v2`, `103` frames, `rig_extrinsics=True`, `skybox=False`) |
| **L5 — Full Regression** | `pytest -q` + `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build` | **`212 passed`** (`45.59 s`, `0` failed); TS `typecheck` **`0` errors**; Vitest **`15/15`** (`5` files); Vite build **`2.37 s`** (`0` errors) |

---

## 3. Known Notes & Handoff for `M3.2`, `M3.3`, and `M3.5`
- **Editable Script Note:** `pip install --no-deps --no-build-isolation -e .` hit `WinError 32` on `d2m-api.exe` because the Studio API server was actively running; `python -m d2m.cli.bundle` works immediately, and running `pip install --no-deps -e .` after stopping the server will materialize `C:\d2m_cache\venv\Scripts\d2m-bundle.exe`.
- **Ready for Parallel Execution:**
  - **`M3.2`** (Flight Physics, `yaw`/`pitch`/`roll`, `N`/`S`/`M` modes, Xbox Gamepad) can start immediately against `ViewerBundleResponse` and `cameraMath.ts`.
  - **`M3.3`** (Voxel Collisions & `hitboxes.json`) can populate `collision_meta_json`, `collision_grid_bin`, and `hitboxes_json` inside `scene_bundle.json`.
  - **`M3.5`** (Pause & 360° Street View) can consume `frames_index.json` (`quat_wxyz`, `rig_extrinsics`, `rel_front`, `rel_rear`) directly on `m2_5_0006_120s` and `v2_indoor_0006_150_210`.
