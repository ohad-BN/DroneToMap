# M3.1 Plan — Scene Bundle Contract, `frames_index.json` & `devenav` Swap Layer

> **Status:** `Completed (PASS — M3_1_REPORT.md)`  
> **Depends On:** `V2 M2.5` (`5601045`, `79dcb01`) + Phase 0 Indoor Test (`run-v2_indoor_0006_150_210`)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Playbook:** [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md)  
> **Branch:** `devohad`  
> **Target VRAM Ceiling:** **`0 MB` VRAM** *(CPU-only metadata, contract, CLI & API milestone; hard project cap: `7,200 MB`)*  
> **Testing Discipline:** Fast-first (`pytest` + `vitest` + `typecheck` + backfill/validate on real anchors — zero re-training).

---

## 1. Objective & Scope

Freeze the single **engine-agnostic Scene Bundle Contract** (`scene_bundle.json` + `frames_index.json`) so every upcoming `V3` simulator feature (`M3.2`–`M3.5`) reads strictly from standardized bundle metadata rather than reconstruction-engine internals. This keeps **100% of `V3` running on our own `DroneToMap V2` engine** while guaranteeing that Einav's C/C++ engine upgrades on `devenav` drop in transparently later with zero simulator rework.

- **In Scope (`M3.1`):**
  1. Freeze `scene_bundle.json` (`bundle_version: "1.0"`) and `frames_index.json` (`schema_version: "1.0"`) using **`quat_wxyz` (drone body-to-ENU)** matching `src/d2m/gs/export.py` and `path.json`, ~3 keyframes/s, supporting both `"dual_fisheye"` (raw `osv-extract` frames) and `"equirect"`.
  2. Capture optional **`rig_extrinsics`** (`top_lens`, `bottom_lens`, `top_extrinsic`, `bottom_extrinsic` copied from `poses.json`) inside `frames_index.json` so `M3.5` can project raw dual-fisheye frames in Three.js with zero manual DJI Studio stitching.
  3. Emit `scene_bundle.json` + `frames_index.json` automatically during `d2m-train` (`src/d2m/cli/train_gs.py`) and `d2m-blindspots` (`src/d2m/cli/blindspots.py`) exports — gracefully skipping optional image links when `manifest.json` or extracted JPEGs are absent.
  4. Add `GET /api/viewer/{job_id}/bundle` in `src/d2m/api/routes_viewer.py` with strict path containment (`src/d2m/api/security.py`), backward-compatible virtual fallback for older `V1`/`V2` jobs lacking `scene_bundle.json`, and zero-code drop-in support for `engine: "devenav"`.
  5. Mirror bundle types and `getViewerBundle(jobId)` in `frontend/src/api/{types,client}.ts`.
  6. Add `d2m-bundle` CLI (`pyproject.toml`: `d2m-bundle = "d2m.cli.bundle:main"`) with `backfill` and `validate` subcommands, and backfill all 3 anchor runs (`m2_5_0006_120s`, `m10_5_hero_0006_25s`, `v2_indoor_0006_150_210`) without re-training.
- **Out of Scope (deferred to later milestones):**
  - Flight physics, `yaw`/`pitch`/`roll` attitude, `N`/`S`/`M` modes, or Xbox Gamepad API (`M3.2`).
  - Voxel collision generation or `hitboxes.json` endpoints (`M3.3`).
  - Virtual course, skill drills, or DJI-style HUD (`M3.4`).
  - 360° image serving endpoints or Three.js pano viewer (`M3.5`).
  - Any `spirula-studio` code, linking, or export.
  - Re-training any existing model.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| **`scene_bundle.json`** | `src/d2m/bundle.py`, `d2m-train`, `d2m-bundle backfill`, `devenav` | `routes_viewer.py`, `M3.2`–`M3.5` | `<run_dir>/scene_bundle.json` (`bundle_version: "1.0"`) |
| **`frames_index.json`** | `src/d2m/bundle.py`, `d2m-train`, `d2m-bundle backfill`, `devenav` | `M3.5` routes & `pano360.ts` | `<run_dir>/frames_index.json` (`schema_version: "1.0"`, `quat_wxyz` body-to-ENU) |
| **`GET /api/viewer/{job_id}/bundle`** | `src/d2m/api/routes_viewer.py` | Frontend (`client.ts`) | `ViewerBundleResponse` (strict RFC 8259 JSON, no NaN/Inf) |
| **`d2m-bundle` CLI** | `src/d2m/cli/bundle.py` | Developers / CI / `devenav` | `d2m-bundle backfill` & `d2m-bundle validate` |

### 2.1 `scene_bundle.json` (`bundle_version: "1.0"`)

```json
{
  "bundle_version": "1.0",
  "scene_id": "v2_indoor_0006_150_210",
  "engine": "d2m_v2",
  "coordinate_frame": "ENU_right_handed_meters",
  "splat_path": "splat.ply",
  "skybox_path": null,
  "path_json": "path.json",
  "frames_index_json": "frames_index.json",
  "collision_meta_json": null,
  "collision_grid_bin": null,
  "hitboxes_json": null,
  "course_json": null,
  "extracted_dir": "C:\\d2m_cache\\extracted\\v2_indoor_0006_150_210"
}
```

- `engine`: `"d2m_v2" | "d2m_v1" | "devenav"`.
- All artifact fields (`splat_path`, `skybox_path`, `path_json`, `frames_index_json`, `collision_meta_json`, `collision_grid_bin`, `hitboxes_json`, `course_json`) must be **safe relative filenames/paths** inside `<run_dir>` (reject `..`, drive prefixes, absolute escapes).
- `extracted_dir` is an **internal server-only hint** used by `M3.5` when resolving raw `osv-extract` frames on disk; it is **never** leaked over HTTP API responses.

### 2.2 `frames_index.json` (`schema_version: "1.0"`)

```json
{
  "schema_version": "1.0",
  "coordinate_frame": "ENU_right_handed_meters",
  "enu_origin_m": [12.21595, 51.90355, 614.00751],
  "source_manifest": "C:\\d2m_cache\\extracted\\v2_indoor_0006_150_210\\manifest.json",
  "rig_extrinsics": {
    "top_lens": { "...": "copied verbatim from poses.json" },
    "bottom_lens": { "...": "copied verbatim from poses.json" },
    "top_extrinsic": { "...": "copied verbatim from poses.json" },
    "bottom_extrinsic": { "...": "copied verbatim from poses.json" }
  },
  "frame_count": 103,
  "frames": [
    {
      "frame_id": "004497",
      "frame_idx": 4497,
      "t_s": 150.019284,
      "pos": [0.0, 0.0, 0.0],
      "quat_wxyz": [0.132239, -0.021237, -0.019073, -0.990807],
      "format": "dual_fisheye",
      "rel_front": "front/frame_004497.jpg",
      "rel_rear": "rear/frame_004497.jpg",
      "rel_equirect": null
    }
  ]
}
```

- **`quat_wxyz` convention:** Identical to `path.json` (`src/d2m/gs/export.py`) — **drone body-to-ENU** unit quaternion `[w, x, y, z]` (`+X` East, `+Y` North, `+Z` Up). No `xyzw` reordering.
- Disk image paths (`rel_front`, `rel_rear`, `rel_equirect`) are stored as **relative paths** under `extracted_dir` (or `<run_dir>`) and resolved strictly via allowlist + containment checks in `M3.5`.

### 2.3 `GET /api/viewer/{job_id}/bundle` (`ViewerBundleResponse`)

```json
{
  "job_id": "run-v2_indoor_0006_150_210",
  "bundle_version": "1.0",
  "scene_id": "v2_indoor_0006_150_210",
  "engine": "d2m_v2",
  "coordinate_frame": "ENU_right_handed_meters",
  "has_splat": true,
  "has_skybox": false,
  "has_path": true,
  "has_frames": true,
  "frame_count": 103,
  "frame_format": "dual_fisheye",
  "has_rig_extrinsics": true,
  "has_collision": false,
  "has_hitboxes": false,
  "has_course": false,
  "synthesized_fallback": false
}
```

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M3.1.P1` — Core Bundle & `frames_index.json` Library + Export Wiring

#### Sub-Phase `M3.1.P1.1` — `src/d2m/bundle.py` Models, Validators & Atomic Writers
- **Agenda:**
  1. `[NEW]` `src/d2m/bundle.py`:
     - Pydantic v2 models: `BundleEngine = Literal["d2m_v1", "d2m_v2", "devenav"]`, `FrameFormat = Literal["dual_fisheye", "equirect"]`, `RigExtrinsicsBundle`, `FrameEntry`, `FramesIndex`, `SceneBundle`.
     - Strict validators:
       - Unit quaternion check (`|‖q‖ - 1.0| < 1e-4`), all floats finite (reject `NaN`/`Inf`).
       - Relative-path safety check rejecting `..`, leading `/` or `\`, drive prefixes (`:`), and control chars.
       - Monotonic `t_s` verification helper in `validate_bundle_invariants(...)`.
     - Atomic strict JSON writer (`allow_nan=False`, temp file + `os.replace`) matching backend hygiene rules.
     - `build_frames_index(pose_manifest, manifest_path=None)` — extracts `local_pos_m`, `att_wxyz`, `frame_idx`, `t_s`, and optional `top_lens`/`bottom_lens`/`top_extrinsic`/`bottom_extrinsic` from `poses.json`, joins `manifest.json` (`keyframes[*].{frame_idx, front_path, rear_path}`), and gracefully handles pose-only fallback (no image paths) when `manifest.json` is unavailable.
     - `write_scene_bundle(...)` & `load_and_validate_bundle(run_dir)` — verifies referenced files exist inside `run_dir` and returns structured validation diagnostics.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 0.5 s` per run.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m3_1_bundle.py -q`

#### Sub-Phase `M3.1.P1.2` — Automatic Export Hooks (`export.py`, `train_gs.py`, `blindspots.py`)
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/export.py`: add `export_scene_bundle_artifacts(out_dir, pose_manifest, *, engine="d2m_v2", manifest_path=None, poses_path=None)` calling `build_frames_index` + `write_scene_bundle`, detecting sibling `splat.ply`, `skybox.npz`, and `path.json` automatically.
  2. `[MODIFY]` `src/d2m/cli/train_gs.py`: call `export_scene_bundle_artifacts(...)` right after `export_path_json` at both single-pass export (line ~375) and chunk-merge export (line ~638). Keep non-fatal if optional `manifest.json` or raw images are missing.
  3. `[MODIFY]` `src/d2m/cli/blindspots.py`: call `export_scene_bundle_artifacts(...)` after `export_path_json` (lines ~272, ~471, ~675).
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 0.2 s` added to export step.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m3_1_bundle.py tests/math/test_m3_1_bundle_invariants.py -q`

---

### Phase `M3.1.P2` — Backend Bundle Resolver, API Route & Frontend Client Types

#### Sub-Phase `M3.1.P2.1` — API Schemas (`src/d2m/api/schemas.py`)
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/schemas.py`: add `BundleEngine = Literal["d2m_v1", "d2m_v2", "devenav"]`, `FrameFormat = Literal["dual_fisheye", "equirect"]`, and `ViewerBundleResponse` (frozen Pydantic model mirroring Section 2.3).
- **VRAM / Runtime Budget:** `0 MB` VRAM.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/api/test_m3_1_bundle_api.py -q`

#### Sub-Phase `M3.1.P2.2` — Bundle Resolver & `GET /api/viewer/{job_id}/bundle`
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/routes_jobs.py`: extend `ALLOWED_ARTIFACT_EXTS` with `.bin` (for upcoming `collision_grid.bin`) and ensure `scene_bundle.json` / `frames_index.json` are safely indexed in `collect_job_artifacts` without altering existing artifact downloads.
  2. `[MODIFY]` `src/d2m/api/routes_viewer.py`:
     - Add `resolve_job_bundle(store, job)` which reads and validates `scene_bundle.json` (and lightweight `frames_index.json` header metadata) when present in `job.source_run_dir` or job stages; otherwise synthesizes a backward-compatible fallback `ViewerBundleResponse` (`synthesized_fallback=True`) from `collect_job_artifacts` + `resolve_job_scene_files`.
     - Mount `GET /api/viewer/{job_id}/bundle` returning `StrictJSONResponse` after `_require_job` (`sanitize_filename` rejects traversal/control chars). Strip `extracted_dir` and `source_manifest` host paths from the HTTP payload.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 15 ms` per request.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/api/test_m3_1_bundle_api.py -q`

#### Sub-Phase `M3.1.P2.3` — Frontend TypeScript Contract & Client Helper
- **Agenda:**
  1. `[MODIFY]` `frontend/src/api/types.ts`: add `BundleEngine`, `FrameFormat`, and `ViewerBundleResponse` mirroring `schemas.py`.
  2. `[MODIFY]` `frontend/src/api/client.ts`: add `getViewerBundle(jobId: string, signal?: AbortSignal): Promise<ViewerBundleResponse>`.
- **VRAM / Runtime Budget:** Browser CPU only; zero new npm deps.
- **Verification Command:** `npm --prefix frontend run typecheck; npm --prefix frontend test`

---

### Phase `M3.1.P3` — Backfill CLI (`d2m-bundle`) & Real Anchor Validation

#### Sub-Phase `M3.1.P3.1` — `src/d2m/cli/bundle.py` & `pyproject.toml` Entry Point
- **Agenda:**
  1. `[NEW]` `src/d2m/cli/bundle.py`:
     - `d2m-bundle backfill <run_dir> [--poses <poses.json>] [--manifest <manifest.json>] [--engine d2m_v2|d2m_v1|devenav] [--force]`:
       - Auto-discovers matching `C:\d2m_cache\poses\<run_name>\poses.json` and its `source_manifest` when omitted.
       - Falls back cleanly to `path.json` pose-only metadata (zero error, `has_rig_extrinsics=False`, `rel_*=None`) when `poses.json` or `manifest.json` are absent.
       - Writes `frames_index.json` + `scene_bundle.json` atomically (`--force` overwrites existing bundle files).
     - `d2m-bundle validate <run_dir>`: validates schema, `quat_wxyz` unit norms, finite ENU positions, monotonic `t_s`, and file presence; prints summary and exits non-zero on any error.
  2. `[MODIFY]` `pyproject.toml`: add `d2m-bundle = "d2m.cli.bundle:main"` under `[project.scripts]` and reinstall editable package (`pip install --no-deps -e .`) inside `C:\d2m_cache\venv`.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 5 s` per run.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\d2m-bundle.exe --help`

#### Sub-Phase `M3.1.P3.2` — Backfill & Validate All 3 Anchor Runs
- **Agenda:**
  1. Inspect actual run/pose directories on disk under `C:\d2m_cache\runs\` (`m2_5_0006_120s`, `m10_5_hero_0006_25s` or actual hero folder name, `v2_indoor_0006_150_210`).
  2. Run `d2m-bundle backfill` + `d2m-bundle validate` on all 3 anchor runs without re-training.
  3. Smoke-check `resolve_job_bundle` / `GET /api/viewer/run-v2_indoor_0006_150_210/bundle` confirms `has_frames=True`, `frame_count=103`, `frame_format="dual_fisheye"`, `has_rig_extrinsics=True`, and `synthesized_fallback=False`.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 15 s` total.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\d2m-bundle.exe validate "C:\d2m_cache\runs\v2_indoor_0006_150_210"`

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `pytest tests/unit/test_m3_1_bundle.py tests/api/test_m3_1_bundle_api.py -q` | Schema validation, `quat_wxyz` & NaN rejection, path-traversal 400/403, synthesized fallback for legacy jobs, `devenav` engine tag accepted, CLI `backfill`/`validate` pass |
| **L2 — Math / Geom** | `pytest tests/math/test_m3_1_bundle_invariants.py -q` | `|‖q‖ - 1| < 1e-5`, finite ENU positions, monotonic `t_s`, `< 1e-3 m` pos & `< 1e-5` quat parity vs. `path.json` |
| **L3 — CUDA / VRAM / Perf** | CPU-only + `TestClient` latency check | `0 MB` VRAM; `GET /bundle` `< 15 ms`; `backfill` `< 5 s` per run |
| **L4 — Real-Data Integration** | `d2m-bundle backfill` & `validate` on `m2_5_0006_120s`, `m10_5_hero_0006_25s`, `v2_indoor_0006_150_210` | All 3 pass validation; indoor returns `frame_count=103`, `dual_fisheye`, `has_rig_extrinsics=True` |
| **L5 — Regression & Swap** | Full `pytest -q` (`203+` existing tests) + `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build` + synthetic `engine="devenav"` bundle test | Zero regressions across `V1`/`V2` API & UI; `devenav` bundle resolves identically with zero code edits |

---

## 5. Quantitative Exit Gates & Closeout

`M3.1` is complete **only** when all gates below pass and evidence is recorded in `docs/archive/milestones/M3_1_REPORT.md`:

- [x] `src/d2m/bundle.py`, `src/d2m/cli/bundle.py`, `d2m-bundle` CLI, export hooks, `GET /api/viewer/{id}/bundle`, and frontend `client.ts`/`types.ts` implemented cleanly.
- [x] All `L1`–`L5` checks actually executed and passing (`212` pytest + frontend `typecheck`, `15/15` vitest, and `vite build` with `0` errors).
- [x] All 3 real anchor runs (`m2_5_0006_120s`, `m10_5_hero_0006_25s`, `v2_indoor_0006_150_210`) backfilled and passing `d2m-bundle validate`.
- [x] Zero raw host paths (`extracted_dir`, `source_manifest`) leaked in `GET /api/viewer/{id}/bundle` response.
- [x] Synthetic `engine: "devenav"` bundle passes `d2m-bundle validate` and serves identically from `/bundle`.
- [x] `docs/archive/milestones/M3_1_REPORT.md` written with measured numbers, anchor validation outputs, and handoff notes for `M3.2`, `M3.3`, and `M3.5`.

### Escalation Rules
Stop and escalate before hacking past any failure if:
- Any verification step fails **twice**.
- Existing `203` pytest tests regress due to `ALLOWED_ARTIFACT_EXTS` or `routes_viewer.py` changes.
- Any real anchor run's `poses.json` / `manifest.json` differs structurally from the schema verified above.
