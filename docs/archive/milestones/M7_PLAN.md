# M7 Plan — FastAPI Backend Service & Single-GPU Job Orchestrator

> **Status:** Approved / Ready for Execution  
> **Depends On:** M0–M6 (`M6_REPORT.md`: **PASS**, `103/103` tests green)  
> **Skills Loaded:** `milestone-planner`, `osv-ingestion-and-telemetry`, `foveated-cuda-and-benchmarking`  
> **Target VRAM Ceiling:** **Single-GPU mutex** (at most 1 active pipeline job **OR** 1 live viewer session at a time; hard cap **`7,200 MB`**)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M6_REPORT.md`

### Verified Ground Truth (`C:\d2m_cache\venv` & M0–M6 Ready Modules)
* **Packages currently in `C:\d2m_cache\venv`:** `httpx` installed; `fastapi`, `uvicorn[standard]`, `python-multipart` **not yet installed** (install in `M7.P1.1` without touching `torch`, `gsplat`, `transformers`, or `opencv-python-headless`!).
* **Ready Standalone CLIs (called as isolated worker subprocesses):**
  * `osv-extract.exe` (`M1`) — raw `.OSV` dual-fisheye HEVC + ~4 kHz IMU + Gyro Veto
  * `d2m-warp.exe` (`M2`) — frozen `fp16` `Depth Anything V2` + parallax warper
  * `d2m-pose.exe` (`M3`) — IMU-seeded Joint Visual-Inertial-Depth BA (`C_enu_from_ned` fixed)
  * `d2m-train.exe` (`M4`) — native `gsplat 1.5.3` dual-fisheye temporal 3DGS
  * `d2m-blindspots.exe` (`M5`) — `VisDom` + depth/normal/aniso reg + optional decoupled Tier-2 repair
  * `d2m-render.exe` (`M6`) — CUDA foveated renderer benchmark & preview
* **Ready Python APIs:**
  * `d2m.bench.probe_osv.probe_osv_file` — `.OSV` inspection (skips macOS `._*` sidecars)
  * `d2m.bench.compare.compare_against_e6` — canonical A/B regression report vs legacy `e6`
  * `d2m.foveated.FoveatedRenderSession` + `TrajectoryPlayer` — zero-restart foveated JPEG/WebP streaming with decoupled `gpu_ms` vs `encode_ms`
  * `d2m.vram.vram_snapshot` — live CUDA VRAM telemetry
* **Existing Local Data & Pre-Built Runs:**
  * `..\data\DJI_*.OSV` (3 clips: `6.02 GB`, `7.54 GB`, `8.59 GB`)
  * `C:\d2m_cache\runs\{m4_slice_30s, m5_slice_30s, m6_slice_30s}` (`splat.ply`, `scene.splat`, `path.json`, `*_benchmark.json`, visual grids)
* **Shell / Environment Notes:** Windows **PowerShell 5.1** (`;` + `$LASTEXITCODE`, never `&&`/`||`), ASCII venv `C:\d2m_cache\venv\Scripts\python.exe`, `Set-Location "DroneToMap(360MoreBetter)"`, commit & push to `origin/devohad` after every phase.

---

## 1. Objective & Scope

Wrap the entire `M1–M6` pipeline behind a **production-clean FastAPI REST + WebSocket backend (`d2m-api serve`)** that powers both Swagger UI (`http://localhost:8000/docs`) and the upcoming **M8 React 6DOF web app**:

1. **System Health & Dataset Management (incl. Streamed Multi-GB `.OSV` Upload):**
   * `GET /api/health` — GPU info, live free/allocated VRAM, CUDA/gsplat patch status, ASCII cache status, active GPU job/viewer lock owner.
   * `GET /api/datasets` — lists valid `*.OSV` files in `D2M_DATA_DIR` + `uploads_dir` (filtering `._*` macOS AppleDouble sidecars).
   * `POST /api/datasets/upload` — **streamed `1 MiB` chunk upload** directly to disk (`.part` → atomic `.OSV` rename on completion; validates `.osv` extension & filename safety; zero multi-GB RAM buffering!).
   * `POST /api/osv/inspect` — runs M1 `probe_osv_file` returning streams, duration, GPS flag, and layout summary.
2. **Single-GPU VRAM-Locked Job Orchestrator with Subprocess Isolation & Checkpoints:**
   * Persistent atomic JSON job store under `C:\d2m_cache\jobs\` (survives server restarts).
   * Auto-discovers pre-existing real runs under `C:\d2m_cache\runs\*` (`m5_slice_30s`, `m6_slice_30s`, etc.) so Swagger & M8 can immediately browse artifacts and stream the real 3D scene!
   * Runs `M1 → M6` stages strictly in **isolated child subprocesses** (`creationflags=CREATE_NEW_PROCESS_GROUP` on Windows; clean cancel kills the entire process tree via `taskkill /T /F` so 100% of VRAM is reclaimed immediately by the OS!).
   * **Resumable checkpoints:** completed stages are marked in `job.json` and skipped cleanly on `POST /api/jobs/{id}/resume`.
   * **`mock_mode: bool`** option for fast CI tests & M8 frontend parallel development without waiting for CUDA training.
3. **Live Telemetry, Artifact Serving & `e6` Regression Parity:**
   * `WS /api/jobs/{id}/stream` — real-time stage transitions, progress %, log tail, elapsed time, and live VRAM `[MB]`.
   * `GET /api/jobs/{id}/artifacts/{name}` — safe allowlisted serving with **HTTP `Range` (`206 Partial Content`)** support for large `.ply` / `.splat` downloads.
   * `GET /api/jobs/{id}/compare/e6` — exact JSON parity with `d2m.bench.compare`.
4. **Live CUDA Foveated Viewer Backend (M6 Hook):**
   * `ViewerSessionManager` enforces **single-GPU mutual exclusion**: automatically yields/closes an idle viewer session before starting a training job (never collides in VRAM!).
   * `GET /api/viewer/{id}/path`, `POST /api/viewer/{id}/render` (single JPEG/WebP snapshot), `WS /api/viewer/{id}/render` (interactive pose + `mode` + `gaze_xy` + `debug_ring` → JPEG/WebP bytes + JSON telemetry), `POST /api/viewer/{id}/release`.
5. **Frozen OpenAPI Contract for M8:**
   * Export `docs/api/openapi.json` so the M8 React/TypeScript frontend can generate typed clients directly.

### Out of Scope (Deferred to Later Milestones)
* Vite + React + TypeScript dashboard & interactive WebGL2/WS 6DOF UI (**M8**).
* Full 3-`.OSV` multi-clip benchmark validation & desktop one-click launcher (**M9**).
* Running PyTorch/CUDA training inline inside the FastAPI async event loop (explicitly forbidden!).

---

## 2. REST & WebSocket Interface Contract

| Method & Path | Purpose | Key Payload / Response |
|---|---|---|
| `GET /api/health` | GPU, CUDA, cache, lock status | `{status, gpu_name, vram_total_mb, vram_allocated_mb, vram_free_mb, cache_dir, active_gpu_owner}` |
| `GET /api/datasets` | List available `.OSV` clips | `[{name, source, size_bytes, modified_ts}]` |
| `POST /api/datasets/upload` | Streamed `.OSV` upload (`1 MiB` chunks) | Multipart `file` → `{name, path, size_bytes}` (`.osv` only, safe filename) |
| `POST /api/osv/inspect` | Probe `.OSV` streams & layout | `{dataset_name}` → `probe_osv_file` JSON summary |
| `POST /api/jobs` | Create & enqueue pipeline job | `{dataset_name, slice_start_s, slice_end_s, work_res, max_gaussians, repair_blindspots, repair_backend, mock_mode}` → `JobRecord` |
| `GET /api/jobs` | List all jobs (incl. imported runs) | `[JobRecord]` |
| `GET /api/jobs/{id}` | Job details, stage checkpoints, benchmark | `JobRecord` |
| `GET /api/jobs/{id}/logs` | Tail of worker log (`?lines=200`) | `{job_id, lines: [...]}` |
| `POST /api/jobs/{id}/cancel` | Kill worker tree & release VRAM | `JobRecord` (`status="cancelled"`) |
| `POST /api/jobs/{id}/resume` | Resume from last incomplete stage | `JobRecord` (`status="queued"`) |
| `GET /api/jobs/{id}/artifacts` | List available job artifacts | `[{name, size_bytes, content_type}]` |
| `GET /api/jobs/{id}/artifacts/{name}` | Download artifact (`Range` supported) | Binary stream / image / JSON |
| `GET /api/jobs/{id}/compare/e6` | Compare job benchmark vs legacy `e6` | Exact `compare_against_e6` JSON (no `NaN`/`Inf`) |
| `WS /api/jobs/{id}/stream` | Live job progress + VRAM + log stream | JSON frames `{type, job_id, status, current_stage, progress_pct, vram_mb, log_lines}` |
| `GET /api/viewer/{id}/path` | Trajectory JSON for 3D route line & playback | `path.json` payload |
| `POST /api/viewer/{id}/render` | Single foveated frame render | `{t_s|viewmat, width, height, mode, gaze_xy, debug_ring, fmt}` → JPEG/WebP + telemetry headers |
| `WS /api/viewer/{id}/render` | Live interactive foveated stream | JSON request → JSON telemetry + binary JPEG/WebP frame |
| `POST /api/viewer/{id}/release` | Explicitly unload viewer GPU session | `{released: true, vram_allocated_mb}` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M7.P1 — API Dependencies, Settings, Security, Health & Streamed `.OSV` Upload

#### Sub-Phase M7.P1.1 — Install API Deps & Add `[api]` Extra
* **Agenda:**
  1. Install `fastapi`, `uvicorn[standard]`, `python-multipart` into `C:\d2m_cache\venv` (do **NOT** touch `torch`, `gsplat`, `transformers`, or `opencv-python-headless`!).
  2. `[MODIFY]` `pyproject.toml`: add `api = ["fastapi>=0.115", "uvicorn[standard]>=0.30", "python-multipart>=0.0.9"]` under `[project.optional-dependencies]` and `d2m-api = "d2m.cli.serve_api:main"` under `[project.scripts]`.

#### Sub-Phase M7.P1.2 — Security, Schemas, Settings & Core App (`health`, `datasets`, `upload`, `inspect`)
* **Agenda:**
  1. `[NEW]` `src/d2m/api/__init__.py`.
  2. `[NEW]` `src/d2m/api/settings.py`: `APISettings` reading `D2M_CACHE_DIR` (`C:\d2m_cache`), `D2M_DATA_DIR` (`..\data` relative to repo root), `D2M_UPLOADS_DIR` (`C:\d2m_cache\uploads`), `D2M_JOBS_DIR` (`C:\d2m_cache\jobs`), `D2M_RUNS_DIR` (`C:\d2m_cache\runs`), `D2M_CORS_ORIGINS` (`http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000`).
  3. `[NEW]` `src/d2m/api/security.py`: `sanitize_filename()`, `resolve_safe_child(root, name)` (rejects `..`, absolute paths, drive prefixes, symlinks escaping `root`), `validate_osv_extension()`, and `reject_nan_json()` helper.
  4. `[NEW]` `src/d2m/api/schemas.py`: frozen Pydantic v2 models (`JobStatus`, `StageName`, `StageCheckpoint`, `JobCreateRequest`, `JobRecord`, `HealthResponse`, `DatasetItem`, `UploadResponse`, `ViewerRenderRequest`).
  5. `[NEW]` `src/d2m/api/app.py`: FastAPI factory `create_app(settings=None)` with CORS middleware, strict JSON hygiene, `GET /api/health`, `GET /api/datasets`, streamed `POST /api/datasets/upload` (`1 MiB` chunk loop to `.part` → atomic `.OSV` rename, cleans `.part` on error!), and `POST /api/osv/inspect`.
  6. `[NEW]` `tests/api/test_api_health_and_datasets.py`: tests health schema, dataset filtering (`._*` ignored), streamed `.OSV` upload round-trip + bad extension rejection + path-traversal rejection (`../evil.osv` → `400`).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\api\test_api_health_and_datasets.py -v
  ```

---

### Phase M7.P2 — Persistent Job Store & Single-GPU Subprocess Worker Queue

#### Sub-Phase M7.P2.1 — Atomic JSON `JobStore` & Pre-Existing Runs Auto-Import
* **Agenda:**
  1. `[NEW]` `src/d2m/api/store.py`: thread-safe `JobStore` persisting `<jobs_dir>/<job_id>/job.json` via atomic write-temp + `os.replace`.
  2. `import_existing_runs(runs_dir)`: scans `C:\d2m_cache\runs\*` for completed runs containing `splat.ply` or `scene.splat` + `path.json`, registering them as read-only completed `JobRecord` entries (e.g. `run-m5_slice_30s`, `run-m6_slice_30s`) without duplicating on restart!

#### Sub-Phase M7.P2.2 — Single-GPU Mutex, Subprocess Runner, Cancel & Resume
* **Agenda:**
  1. `[NEW]` `src/d2m/api/worker.py`:
     * `JobOrchestrator` managing a FIFO background queue + `gpu_lock` callback (`acquire_gpu("job:<id>")` triggers `viewer_manager.release_all()` first so training and viewing never collide!).
     * Exact stage order: `extract` (`osv-extract`) → `depth` (`d2m-warp`) → `pose` (`d2m-pose`) → `train` (`d2m-train`) → `blindspots` (`d2m-blindspots`, if enabled) → `render_bench` (`d2m-render bench`).
     * Supports `mock_mode=True` (executes fast synthetic subprocess stages writing tiny valid outputs/logs) for fast automated CI & M8 development.
     * Writes stdout/stderr line-by-line to `<job_dir>/worker.log` and updates `StageCheckpoint` status (`pending → running → completed | failed | skipped`) + `progress_pct`.
     * **Clean cancel:** on Windows, sends `taskkill /PID <pid> /T /F` (fallback `proc.kill()`) to terminate child CUDA processes cleanly and reclaim 100% VRAM.
     * **Resume:** resets failed/cancelled stages to `pending` while skipping all `completed` stages!
  2. `[NEW]` `tests/api/test_job_orchestrator.py`:
     * Tests state machine (`queued → running → completed`, `running → cancelled → resumed → completed`).
     * Tests launching **2 concurrent mock jobs** executes strictly sequentially (zero overlap).
     * Tests `import_existing_runs` idempotency.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\api\test_job_orchestrator.py -v
  ```

---

### Phase M7.P3 — Job Routes, Byte-Range Artifacts, `compare/e6` & Telemetry WebSocket

#### Sub-Phase M7.P3.1 — `routes_jobs.py` & HTTP Range Streaming
* **Agenda:**
  1. `[NEW]` `src/d2m/api/routes_jobs.py`:
     * `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/logs`, `POST /api/jobs/{id}/cancel`, `POST /api/jobs/{id}/resume`.
     * `GET /api/jobs/{id}/artifacts` & `GET /api/jobs/{id}/artifacts/{name}` with **HTTP `Range: bytes=start-end` → `206 Partial Content`** support (required for smooth browser progressive `.splat`/`.ply` loading in M8!) and strict path-traversal rejection.
     * `GET /api/jobs/{id}/compare/e6`: loads job's canonical benchmark (`m6_benchmark.json` → `m5_benchmark.json` → `train_benchmark.json` → `pose_benchmark.json`) and returns `compare_against_e6(...)` JSON verified `allow_nan=False`.
     * `WS /api/jobs/{id}/stream`: sends initial snapshot, streams live updates + VRAM + new log lines every `0.4 s`, closes gracefully on terminal status or disconnect.
  2. Wire router into `src/d2m/api/app.py`.
  3. `[NEW]` `tests/api/test_api_jobs_and_compare.py`: tests full mock job lifecycle via `TestClient`, WebSocket stream events, byte-range `206` download, path-traversal `400`/`404`, and `compare/e6` parity against CLI `d2m.bench.compare`.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\api\test_api_jobs_and_compare.py -v
  ```

---

### Phase M7.P4 — Live CUDA Foveated Viewer Backend (`routes_viewer.py`)

#### Sub-Phase M7.P4.1 — `ViewerSessionManager` & WebSocket / REST Render Endpoints
* **Agenda:**
  1. `[NEW]` `src/d2m/api/routes_viewer.py`:
     * `ViewerSessionManager` holding at most **1 active `FoveatedRenderSession`** in VRAM (switching jobs closes the previous session cleanly; starting a GPU training job calls `release_all()` automatically; rejects viewer load with `409 Conflict` if a GPU training job is actively running!).
     * `GET /api/viewer/{id}/path` — returns `path.json` for M8 3D route line & playback.
     * `POST /api/viewer/{id}/render` — renders single JPEG/WebP frame at `t_s` (with `camera_mode`, `mode`, `gaze_xy`, `debug_ring`, `width`, `height`), returning image bytes + `X-D2M-GPU-MS`, `X-D2M-Encode-MS`, `X-D2M-VRAM-MB`, `X-D2M-FPS-GPU` headers.
     * `WS /api/viewer/{id}/render` — accepts JSON camera/mode updates, sends JSON telemetry frame followed by binary JPEG/WebP bytes (`send_json` + `send_bytes`).
     * `POST /api/viewer/{id}/release` — unloads GPU session and reports freed VRAM.
  2. Wire router + GPU-yield hook into `src/d2m/api/app.py`.
  3. `[NEW]` `tests/api/test_api_viewer_ws.py`: CUDA-guarded test verifying `POST /render`, `WS /render`, `GET /path`, `POST /release`, single-session swap, and `409 Conflict` when GPU mutex is held by a job.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\api\test_api_viewer_ws.py -v
  ```

---

### Phase M7.P5 — `d2m-api` CLI & Real `.OSV` / `m6_slice_30s` E2E Verification

#### Sub-Phase M7.P5.1 — CLI Entrypoint & Editable Reinstall
* **Agenda:**
  1. `[NEW]` `src/d2m/cli/serve_api.py`: `d2m-api serve [--host 127.0.0.1] [--port 8000] [--reload]` starting `uvicorn` cleanly with startup GPU/cache banner pointing to `http://localhost:8000/docs`.
  2. Reinstall editable `d2m` (`pip install -e . --no-build-isolation --no-deps`) and verify `d2m-api.exe --help`.

#### Sub-Phase M7.P5.2 — Real End-to-End Integration Test (`tests/integration/test_api_real_e2e.py`)
* **Agenda:**
  1. Verify via `TestClient` against the real workspace & `C:\d2m_cache`:
     * `GET /api/health` reports RTX 4070 & `cache_ascii_clean`.
     * `GET /api/datasets` lists all 3 real `.OSV` clips (zero `._*` sidecars).
     * `POST /api/osv/inspect` on `DJI_20261125163318_0005_D.OSV` returns valid `hevc` dual-fisheye stream summary.
     * Pre-existing `run-m6_slice_30s` (or `run-m5_slice_30s`) appears in `GET /api/jobs`, serves `GET /artifacts/scene.splat` with HTTP `206` Range, returns exact `compare/e6` JSON (`allow_nan=False`), serves `GET /api/viewer/{id}/path` (`104` frames), and streams real foveated `1280×720` JPEG frames over `WS /api/viewer/{id}/render` with `vram_mb < 3500`, then cleanly releases VRAM via `POST /release`!
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\integration\test_api_real_e2e.py -v
  ```

---

### Phase M7.P6 — Review Level, Frozen OpenAPI Contract & M8 Handoff Closeout

* **Agenda:**
  1. Export frozen `docs/api/openapi.json` from `create_app().openapi()` (contract for M8 React/TS frontend!).
  2. Run full M0–M7 `pytest -v` and `scripts\check_env.ps1`.
  3. Write **`docs/archive/milestones/M7_REPORT.md`** with exact endpoint list, test counts, VRAM/release verification, and handoff contract for **M8 (Vite + React + TypeScript Dashboard & Interactive 6DOF Viewer)**; update `README.md`; commit & push to `origin/devohad`.

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit & Security** | `pytest tests/api/test_api_health_and_datasets.py -v` | Pydantic schemas, `._*` filtering, streamed `.OSV` upload, bad extension & path-traversal rejection | **100% pass** (plus all 103 M0–M6 tests green!) |
| **L2 — JSON Hygiene** | `pytest tests/api/test_api_jobs_and_compare.py -v` | Strict `allow_nan=False` serialization, exact `compare/e6` schema parity, HTTP `206` byte ranges | Exact numeric parity |
| **L3 — Single-GPU Mutex & VRAM** | `test_job_orchestrator.py` + `test_api_viewer_ws.py` | 2 concurrent jobs serialize strictly; cancel kills child tree; viewer yields/409s cleanly; `release` frees VRAM | Zero overlap, zero leak |
| **L4 — Real `.OSV` & Scene E2E** | `pytest tests/integration/test_api_real_e2e.py -v` | Real 3-clip listing, real `0005_D.OSV` inspect, real `m6_slice_30s` Range download + `WS /viewer/render` JPEG | Exit `0`, `< 3,500 MB` viewer VRAM |
| **L5 — Regression** | Full M0–M7 `pytest -v` + `check_env.ps1` + `openapi.json` check | Zero regression on M0–M6, valid OpenAPI 3.x spec, `OVERALL : PASS` | All tests green, `OVERALL : PASS` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
1. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v` (all M0–M7 tests green)
2. `& "C:\d2m_cache\venv\Scripts\python.exe" -c "import json; from d2m.api.app import create_app; p='docs/api/openapi.json'; open(p,'w',encoding='utf-8').write(json.dumps(create_app().openapi(), indent=2))"`
3. `scripts\check_env.ps1` (`OVERALL : PASS`)

### Tier 2 — Agent Self-Review Checklist
- [ ] **No inline CUDA training** inside FastAPI async event loop (subprocess isolation verified).
- [ ] **Streamed `.OSV` upload** uses `1 MiB` disk chunks + atomic `.part → .OSV` rename (never buffers multi-GB file in RAM).
- [ ] **Strict path-traversal & extension security** across upload, inspect, and artifact endpoints.
- [ ] **Single-GPU mutex** verified between concurrent jobs AND between jobs and viewer sessions.
- [ ] **`docs/api/openapi.json`** generated cleanly with zero errors.
- [ ] **Zero regressions** across all 103 M0–M6 tests; `check_env.ps1` reports `OVERALL : PASS`.

### Tier 3 — Human / Lead Approval Gate (Before Starting M8)
Present `docs/archive/milestones/M7_REPORT.md` + how to run `d2m-api.exe serve` (`http://localhost:8000/docs`) to the user and confirm:
1. Swagger UI opens cleanly, lists real `.OSV` files + pre-built `m5_slice_30s` / `m6_slice_30s` runs, and can upload footage or trigger mock/real jobs.
2. Explicit green light to plan **M8 (Vite + React + TypeScript Dashboard & Interactive 6DOF Viewer)**.

---

## 6. Agent Execution Instructions

1. **Execute strictly in phase order:** `M7.P1 → M7.P2 → M7.P3 → M7.P4 → M7.P5 → M7.P6`.
2. **Commit & push to `origin/devohad` after every completed & verified phase.**
3. **Never touch `torch`, `gsplat`, `transformers`, or `opencv-python-headless`** when installing `fastapi`/`uvicorn`/`python-multipart`.
4. **Always use `taskkill /PID <pid> /T /F` (with fallback)** on Windows when cancelling worker subprocesses so child CUDA processes release VRAM immediately.
5. **Keep M8 CORS enabled** for `http://localhost:5173` and `http://127.0.0.1:5173`.
6. **STOP & ESCALATE** if any verification fails twice, a worker orphan leaks VRAM, or an existing M0–M6 test regresses.

---

## 7. Quantitative Exit Gates (Pass / Fail Checklist)

- [ ] `fastapi`, `uvicorn`, `python-multipart` installed cleanly without changing CUDA/ML package versions.
- [ ] Streamed `.OSV` upload works atomically with safe filename validation and `._*` filtering.
- [ ] Single-GPU mutex queues concurrent jobs sequentially; cancel terminates child tree; resume skips completed stages.
- [ ] HTTP `206` Range artifact serving, `compare/e6` JSON parity, `WS /api/jobs/{id}/stream`, and `WS /api/viewer/{id}/render` all pass tests.
- [ ] Real `m6_slice_30s` streams foveated `720p` frames over WebSocket under `< 3,500 MB` VRAM and releases cleanly.
- [ ] `docs/api/openapi.json` exported and valid.
- [ ] All M0–M7 tests pass (`pytest -v` green, `check_env.ps1` `OVERALL : PASS`).
- [ ] `docs/archive/milestones/M7_REPORT.md` written with handoff notes for M8.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| `pip install fastapi uvicorn[standard] python-multipart` attempts to upgrade `numpy`/`pydantic`/`torch` | Pin `--no-deps` or compatible ranges and immediately re-verify `torch`/`gsplat`/`pydantic` versions via `check_env.ps1`. |
| Windows `TestClient` WebSocket thread-safety quirk with CUDA context | Dispatch `FoveatedRenderSession` calls onto a dedicated single-thread executor / lock so CUDA calls stay serialized safely. |
| Large `.OSV` upload interrupted mid-stream | Delete `.part` file in `except`/`finally` so partial garbage never shows up in `GET /api/datasets`. |
| Worker subprocess fails to resolve `osv-extract.exe` / `d2m-train.exe` | Resolve sibling scripts from `Path(sys.executable).parent` with fallback to `[sys.executable, "-m", ...]`. |
