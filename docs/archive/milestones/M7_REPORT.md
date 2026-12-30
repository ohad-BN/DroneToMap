# M7 Completion Report — FastAPI Backend Service & Single-GPU Job Orchestrator

> **Status:** PASS (Ready for Tier-3 Human Sign-Off to Unlock M8)  
> **Date:** 2026-12-26  
> **Plan Ref:** `docs/archive/milestones/M7_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,188 MiB`, driver `621.47`, CUDA `12.8`)

---

## 1. Summary of Changes

* **Dependencies, Settings, Security, Health & Streamed `.OSV` Upload (`M7.P1` — `1aa3212`):**
  * Installed `fastapi 0.168.5`, `uvicorn 0.58.0`, `python-multipart 0.0.37` into `C:\d2m_cache\venv` without modifying `torch 2.7.1+cu128`, `gsplat 1.5.3`, `transformers 5.27.1`, `opencv-python-headless 5.1.0.95`, `pydantic 2.14.4`, `numpy 2.5.5`, or `httpx 0.29.0`.
  * Added `[api]` extra and `d2m-api = "d2m.cli.serve_api:main"` script entry in `pyproject.toml`.
  * `src/d2m/api/settings.py` — `APISettings` (`D2M_*` env vars, ASCII cache dirs, `1 MiB` upload chunks, `30 GiB` max upload, M8 CORS origins `http://localhost:5173` / `http://127.0.0.1:5173`).
  * `src/d2m/api/security.py` — `PathSecurityError`, `sanitize_filename`, `validate_osv_extension`, `resolve_safe_child`, `reject_nan_json`, and `StrictJSONResponse` (`allow_nan=False`).
  * `src/d2m/api/schemas.py` — Pydantic v2 contracts for health, datasets, uploads, `.OSV` inspect, jobs/checkpoints, artifacts, logs, and frozen `ViewerRenderRequest` / `ViewerReleaseResponse`.
  * `src/d2m/api/app.py` — FastAPI factory with CORS (exposing `X-D2M-GPU-MS`, `X-D2M-Encode-MS`, `X-D2M-VRAM-MB`, `X-D2M-FPS-GPU`, `Content-Range`, `Accept-Ranges`), `GET /api/health`, `GET /api/datasets` (filters `._*` AppleDouble sidecars and `.part` files), streamed `POST /api/datasets/upload` (`1 MiB` chunks to `.part` → atomic `os.replace`, cleans `.part` on error), and `POST /api/osv/inspect` wrapping `d2m.bench.probe_osv.probe_osv_file`.
* **Persistent Atomic `JobStore` & Single-GPU Subprocess Worker Queue (`M7.P2` — `d906944`):**
  * `src/d2m/api/store.py` — thread-safe (`RLock`) atomic JSON persistence (`write-temp + fsync + os.replace`), crash recovery (`running → failed` on restart), log append/tail, and idempotent `import_existing_runs(runs_dir)` supporting both direct scene runs (`m4_slice_30s`, `m5_slice_30s`) and indirect M6 report runs (`m6_slice_30s`).
  * `src/d2m/api/worker.py` — FIFO daemon `JobOrchestrator` enforcing single-GPU mutual exclusion, isolated child subprocesses (`osv-extract` → `d2m-warp` → `d2m-pose` → `d2m-train` → `d2m-blindspots` → `d2m-render`), realistic `mock_mode=True` subprocesses, Windows tree-cancel (`taskkill /PID <pid> /T /F` with fallback), and resumable stage checkpoints that skip completed stages.
* **Job Routes, HTTP `206` Range Artifacts, `compare/e6` & WS Telemetry (`M7.P3` — `eb86c90`):**
  * `src/d2m/api/routes_jobs.py` — full job CRUD, logs tail, cancel/resume (`409` on read-only imported runs), allowlisted artifact listing, `256 KiB` chunked HTTP `Range` (`206 Partial Content` / `416`), exact `d2m.bench.compare.compare_records` parity vs `E6_FIXTURE`, and `WS /api/jobs/{job_id}/stream`.
  * Wired `JobStore`, `JobOrchestrator` lifespan startup/shutdown, and `before_gpu_acquire_hooks` into `src/d2m/api/app.py`.
* **Live CUDA Foveated Viewer Backend (`M7.P4` — `559f490`):**
  * `src/d2m/api/routes_viewer.py` — `ViewerSessionManager` running at most 1 active `FoveatedRenderSession` serialized on a dedicated single-thread CUDA executor (`ThreadPoolExecutor(max_workers=1)`), auto-yielding VRAM before training jobs, returning `409 Conflict` when a job owns the GPU, and serving `GET /path`, `POST /render`, `WS /render`, and `POST /release`.
* **`d2m-api` CLI & Real E2E Integration Test (`M7.P5` — `ebe69ae`):**
  * `src/d2m/cli/serve_api.py` — `d2m-api serve` (GPU/VRAM/gsplat/Swagger startup banner) and `d2m-api openapi --out docs/api/openapi.json`.
  * `tests/integration/test_api_real_e2e.py` — real 3-`.OSV` listing, real `0005_D.OSV` inspect, and real `m6_slice_30s` HTTP `206` Range + `compare/e6` + live `720p` foveated WS stream + clean VRAM release.
* **Frozen OpenAPI Contract (`M7.P6`):**
  * `docs/api/openapi.json` — **OpenAPI `3.1.0`**, **`15` REST paths**, **`16` component schemas**, plus **2 WebSocket endpoints** (`/api/jobs/{job_id}/stream`, `/api/viewer/{job_id}/render`).

### Complete Endpoint Inventory
* **System & Datasets:** `GET /api/health`, `GET /api/datasets`, `POST /api/datasets/upload`, `POST /api/osv/inspect`
* **Jobs & Telemetry:** `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{job_id}`, `GET /api/jobs/{job_id}/logs`, `POST /api/jobs/{job_id}/cancel`, `POST /api/jobs/{job_id}/resume`, `GET /api/jobs/{job_id}/artifacts`, `GET /api/jobs/{job_id}/artifacts/{name}`, `GET /api/jobs/{job_id}/compare/e6`, `WS /api/jobs/{job_id}/stream`
* **Live Foveated Viewer:** `GET /api/viewer/{job_id}/path`, `POST /api/viewer/{job_id}/render`, `WS /api/viewer/{job_id}/render`, `POST /api/viewer/{job_id}/release`

---

## 2. Quick Launch (Swagger UI)

```powershell
& "C:\d2m_cache\venv\Scripts\d2m-api.exe" serve
```
* **Swagger UI:** `http://localhost:8000/docs`
* **Health check:** `http://localhost:8000/api/health`
* **Frozen OpenAPI schema:** `docs/api/openapi.json`

---

## 3. 5-Layer Verification Evidence

| Layer | Command / Suite | Result | Key Measurement |
|---|---|---|---|
| **L1 — Unit & Security** | `tests/api/test_api_health_and_datasets.py` | **PASS** | `18/18` passed (multi-chunk upload, `._*` filter, traversal/ext/size rejection, mocked inspect) |
| **L2 — JSON Hygiene & Range** | `tests/api/test_api_jobs_and_compare.py` | **PASS** | `3/3` passed (`allow_nan=False`, exact `compare/e6` parity, HTTP `200`/`206`/`416`, WS stream) |
| **L3 — Single-GPU Mutex & VRAM** | `test_job_orchestrator.py` + `test_api_viewer_ws.py` | **PASS** | `5/5` + `4/4` passed (strict FIFO serialization, tree-cancel/resume, session swap, `409` + auto-yield) |
| **L4 — Real `.OSV` & Scene E2E** | `tests/integration/test_api_real_e2e.py` | **PASS** | `2/2` passed (3 real `.OSV` clips, `0005_D.OSV` inspect, `m6_slice_30s` `720p` WS `< 3,500 MB`, release `< 100 MB`) |
| **L5 — Regression & Env Gate** | Full `pytest -v` + `scripts\check_env.ps1` + OpenAPI check | **PASS** | **`135 passed in 70.78s (0:01:10)`**, **`OVERALL : PASS`**, OpenAPI `3.1.0` (`15` paths / `16` schemas) |

**Gate exit codes:** `pytest=0 check_env=0`.  
**Environment snapshot:** `Python 3.12.10`, `NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB, 621.47`, `PyTorch 2.7.1+cu128 (CUDA 12.8)`, `gsplat 1.5.3 | opacity_reset=patched`, `smoke peak_vram_mb=1.15 / 1500.0`, `638.17 GB free on C:\d2m_cache`.

---

## 4. Tier-2 Agent Self-Review Checklist

- [x] **No inline CUDA training** inside the FastAPI async event loop (all `M1–M6` stages run in isolated child subprocesses).
- [x] **Streamed `.OSV` upload** writes `1 MiB` chunks to `.part` → atomic `os.replace` and deletes `.part` on error (zero multi-GB RAM buffering).
- [x] **Strict path-traversal & extension security** enforced across upload, inspect, jobs, artifacts, and viewer routes.
- [x] **Single-GPU mutex** verified both between concurrent jobs AND between jobs and viewer sessions (auto-yield + `409 Conflict`).
- [x] **`docs/api/openapi.json`** exported and verified strict RFC 8259 JSON (`OpenAPI 3.1.0`, `15` paths, `16` schemas).
- [x] **Zero regressions** across all 103 M0–M6 tests (**`135/135`** total passing; `check_env.ps1`: **`OVERALL : PASS`**).

---

## 5. Honest Notes & Proposed Changes

* **Windows `python-multipart` drive-prefix normalization:** `python-multipart` strips leading `C:\` from `Content-Disposition` filenames before FastAPI sees `file.filename`. Direct `validate_osv_extension("C:\\evil.osv")` raises `PathSecurityError`, and the HTTP test confirms uploads never escape `uploads_dir`.
* **Encoded slash routing:** Starlette rejects `%2F` inside non-`:path` route params (e.g., `/api/viewer/..%2Fevil/path`) with `404` before entering the handler, while `/api/viewer/bad..id/path` hits `sanitize_filename` and returns `400`.
* **Development `--reload` note:** Prefer running `d2m-api.exe serve` without `--reload` when executing real GPU jobs so the single-GPU in-process mutex and worker subprocess handle stay anchored to one server process.
* **Mock mode:** `mock_mode=True` runs real child Python subprocesses writing tiny valid artifacts so M8 frontend development and CI never need to wait for CUDA training.

---

## 6. Exit Gates Checklist

- [x] `fastapi`, `uvicorn`, `python-multipart` installed cleanly without changing CUDA/ML package versions.
- [x] Streamed `.OSV` upload works atomically with safe filename validation and `._*` filtering.
- [x] Single-GPU mutex queues concurrent jobs sequentially; cancel terminates child tree; resume skips completed stages.
- [x] HTTP `206` Range artifact serving, `compare/e6` JSON parity, `WS /api/jobs/{id}/stream`, and `WS /api/viewer/{id}/render` all pass tests.
- [x] Real `m6_slice_30s` streams foveated `720p` frames over WebSocket under `< 3,500 MB` VRAM and releases cleanly (`< 100 MB`).
- [x] `docs/api/openapi.json` exported and valid.
- [x] All M0–M7 tests pass (`135 passed in 70.78s`, `check_env.ps1` `OVERALL : PASS`).
- [x] `docs/archive/milestones/M7_REPORT.md` written with handoff notes for M8.

---

## 7. Handoff Notes for M8 (`Vite + React + TypeScript Dashboard & 6DOF Viewer`)

* **API Contract:** Generate typed clients directly from frozen `docs/api/openapi.json` (base URL `http://127.0.0.1:8000`).
* **CORS & Headers:** `http://localhost:5173` and `http://127.0.0.1:5173` are pre-allowed; `X-D2M-GPU-MS`, `X-D2M-Encode-MS`, `X-D2M-VRAM-MB`, `X-D2M-FPS-GPU`, `Content-Range`, and `Accept-Ranges` are exposed to browser JS.
* **Live 6DOF Viewer Protocol (`WS /api/viewer/{job_id}/render`):**
  * Send JSON `ViewerRenderRequest` (`t_s` or `viewmat` 4×4, `camera_mode`: `fpv|chase|overview|free`, `mode`: `off|balanced|aggressive`, `gaze_xy`, `debug_ring`, `width`, `height`, `fmt`).
  * Receive JSON metadata frame (`{"type": "frame", ...}`) followed immediately by binary JPEG/WebP frame bytes.
  * Send `{"action": "release"}` or `POST /api/viewer/{job_id}/release` when closing the viewer.
* **3D Route Line & Playback:** Fetch `GET /api/viewer/{job_id}/path` (`path.json` with `frames[].{frame_idx, t_s, pos, quat_wxyz}`) for the 3D path overlay, `START`/`END` markers, forward/reverse/pause/0.25×–4× scrubbing, and exact SE(3)+SLERP follow camera.
* **Progressive Scene Downloads:** `GET /api/jobs/{job_id}/artifacts/scene.splat` and `splat.ply` support HTTP `206` byte-range requests.
* **Recommended Next Step:** Run `d2m-api.exe serve` to smoke-test Swagger UI (`http://localhost:8000/docs`), then approve **planning M8 (`docs/archive/milestones/M8_PLAN.md`)**.
