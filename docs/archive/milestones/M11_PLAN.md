# M11 Plan — End-to-End 3-`.OSV` Validation, Regression Hardening, One-Click Windows Launcher & Product Release

> **Status:** Draft (Awaiting User Approval)  
> **Depends On:** `M0`–`M10.5` (`M0_REPORT.md`–`M10_5_REPORT.md`, `M10.5` status: `PASS`, HEAD `6b391df` on `devohad`)  
> **Skills Loaded:** `milestone-planner`, `osv-ingestion-and-telemetry`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Hardware Anchor:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, driver 621.47, CUDA 12.8)`, `63.1 GB` RAM, `C:\d2m_cache` (`> 600 GB` free); portability target: `6 GB RTX` laptop (`devenav`)  
> **Target VRAM Ceiling:** `< 4,500 MB` (hard project cap: `7,200 MB`)

---

## 1. Objective & Scope

### In Scope
1. **Complete Verified End-to-End 3-`.OSV` Coverage** across every real `.OSV` file in `../data/`:
   - **`DJI_20261125163318_0005_D.OSV`** (`6,024.71 MB`, `283.9837 s`, `8,510` frames, `1,135,822` IMU samples @ `3,986.1 Hz`, streams `fisheye=[0, 1] | djmd=[2, 3] | camd=[6]`, `h_close=17.55 m | v_close=1.55 m`):
     - Already verified on **`Quick 768px`** (`m10_p5_quick_0005_30s`: `9m 52s`, `1,096.5 MB` VRAM, `21.75 / 23.14 dB`) and **`Standard 1024px`** (`m9_p4_0005_30s`: `21.33 / 23.21 dB`, `0.318 px` Sampson).
     - **New in `M11`:** add **`m11_p1_0005_25s_ultraplus`** (`[10.0, 35.0 s]`, `Ultra+ 1536px` Chunked + `1080p` render bench) to prove `Ultra+` generalizes cleanly to trees, parked cars, and parking-lot geometry, completing the `Quick → Standard → Ultra+` 3-tier ladder on `0005`.
   - **`DJI_20261125163926_0006_D.OSV`** (`7,542.24 MB`, `356.723 s`, `10,690` frames, `1,426,785` IMU samples @ `3,986.1 Hz`, streams `fisheye=[0, 1] | djmd=[2, 3] | camd=[6]`, `h_close=4.27 m | v_close=0.53 m`):
     - Already verified across **`Standard`** (`m9_p4_0006_120s`), **`Ultra`** (`m10_p5_ultra_0006_120s`: `28m 53s`, `2,121.6 MB`, `94%` med GPU, `21.45 / 23.52 dB`), and the pinned **`Class Demo ★` `Ultra+ 1536px`** (`m10_5_hero_0006_25s`: `27m 11s`, `2,578.7 MB`, `96.0%` med GPU, `985,626` GS, `23.92 / 26.36 dB`, `SSIM 0.8636 / 0.8668`, `kf=588` `25.07 / 25.24 dB`, `338.8 FPS` `off` / `350.8 FPS` `balanced` / `408.1 FPS` `aggressive` @ `1080p`).
     - **In `M11`:** consolidate verified metrics directly with zero redundant retraining.
   - **`DJI_20261207143158_0008_D.OSV`** (`8,585.24 MB`, `405.6052 s`, `12,155` frames, `1,622,318` IMU samples @ `3,988.0 Hz`, streams `fisheye=[0, 1] | djmd=[2, 3] | camd=[6]`, `h_close=0.665 m | v_close=0.2029 m` full round-trip loop):
     - **New in `M11`:** first-ever **full-flight (`0..405.6 s`) end-to-end reconstruction (`m11_p1_0008_full_standard`)** via adaptive keyframing (`~220–360` kfs spanning 100% of the loop), M3 Rig-BA (real full-loop closure proof), M4 `Standard 1024px`, M6 `720p`/`1080p` render bench, and visual review.
2. **Regression Test Hardening & Disk-Space Safety:**
   - Fix the transient teardown race in `tests/api/test_api_viewer_ws.py` (`test_viewer_409_conflict_and_auto_yield_on_job_start`).
   - Add a pre-job low-disk warning/guard in `src/d2m/api/worker.py` backed by `detect_free_disk_gb()`.
   - Add unit tests in `tests/unit/test_m11_disk_preflight.py`.
3. **Fresh-Machine Setup, Cache Hygiene & One-Click Windows Launcher:**
   - Upgrade `scripts/setup_env.ps1` to install complete runtime extras (`[pose,api,dev]`), default-enable the `gsplat` opacity-reset patch (keeping `-PatchGsplatOpacityReset` alias + `-SkipOpacityPatch` opt-out), add optional `-WithDepth` and `-SkipFrontend`, check disk space, and run `npm ci` when `frontend/node_modules` is missing.
   - Add safe dry-run-by-default `scripts/clean_cache.ps1` (never touching `venv`, `..\data`, or `m10_5_hero_0006_25s`).
   - Add one-click `scripts/launch_app.ps1` + `scripts/launch_app.bat` (running `check_env.ps1`, GPU/RAM/disk banner, stale-port detection & `-StopExisting` cleanup on `8000`/`5173`, `-NoBrowser` switch, clean process-tree teardown), keeping `scripts/start_site.ps1` as a thin backwards-compatible wrapper.
4. **Final Product Documentation & Presentation Assets:**
   - Publish **`docs/archive/FINAL_BENCHMARK_REPORT.md`** consolidating all 3 `.OSV` flights, normalized per-100-frame speedups vs legacy `drone360` `e6`/`e10`/`e14`, PSNR/SSIM/Sampson/VRAM/GPU%/FPS metrics, visual proof gallery links, and honest caveats/failure cases.
   - Rewrite **`README.md`** (replacing the stale M8 temporary status README) with Mermaid architecture diagram, verified results table, 1-click Windows quickstart, `Class Demo ★` walkthrough, `6 GB RTX` (`devenav`) guide, `osv-extract` & full CLI reference, FastAPI `/docs` & WebSocket summary, cache cleanup, known limits, and `devohad → main` merge checklist.
   - Update `docs/archive/ROADMAP.md` with the `M11` plan link and final `PASS` status upon closeout.
5. **Final L1–L5 Release Gate, Cold-Start Browser E2E & `docs/archive/milestones/M11_REPORT.md`:**
   - Execute full automated sweep (`check_env.ps1`, `pytest -q`, 3× repeat of `test_api_viewer_ws.py`, `tsc --noEmit`, `vitest run`, `vite build`).
   - Execute live cold-start `scripts/launch_app.ps1 -NoBrowser` Browser E2E verifying all 3 `.OSV` models and `Class Demo ★` with `0` console errors, `0` failed requests, clean VRAM release, and clean port teardown.
   - Publish `docs/archive/milestones/M11_REPORT.md` (Template B) and close `M11`.

### Out of Scope
- Modifying `../drone360-gaussian-splatting/` or `../data/`.
- Destructively mutating the frozen `docs/api/openapi.json` contract.
- Merging `devohad → main` without explicit user instruction.
- Committing binary artifacts, model weights, `.ply`, `.splat`, `.osv`, `.npz`, `node_modules`, `dist`, or caches.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| `0008` Full-Flight `Standard` Run | `M11.P1.2` | `M11.P3.1`, `M11.P4.2` | `C:\d2m_cache\runs\m11_p1_0008_full_standard\` (`splat.ply`, `scene.splat`, `path.json`, `benchmark.json`, `eval_comparison.jpg`, `m6_render_report.json`) |
| `0005` `25 s` `Ultra+` Run | `M11.P1.3` | `M11.P3.1`, `M11.P4.2` | `C:\d2m_cache\runs\m11_p1_0005_25s_ultraplus\` (`splat.ply`, `scene.splat`, `path.json`, `benchmark.json`, `eval_comparison.jpg`, seam check if `>= 2` chunks, `m6_render_report.json`) |
| `0006` `Class Demo ★` (Existing) | `M10.5.P4` | `M11.P3.1`, `M11.P4.2` | `C:\d2m_cache\runs\m10_5_hero_0006_25s\` (read-only; never overwritten or deleted) |
| Viewer WS Race Fix | `M11.P2.1` | CI / `M11.P4.1` | `tests/api/test_api_viewer_ws.py` |
| Worker Disk Preflight Guard | `M11.P2.1` | `d2m-api` job queue | `src/d2m/api/worker.py` (`< 2.0 GB` hard abort for non-mock jobs, `< 15.0 GB` warning) |
| Disk Preflight Unit Tests | `M11.P2.1` | `M11.P4.1` | `tests/unit/test_m11_disk_preflight.py` |
| Upgraded Env Setup Script | `M11.P2.2` | Fresh Windows machines | `scripts/setup_env.ps1` |
| Cache Hygiene Helper | `M11.P2.2` | End users / devs | `scripts/clean_cache.ps1` (dry-run by default) |
| One-Click Windows Launcher | `M11.P2.3` | End users / `M11.P4.2` | `scripts/launch_app.ps1`, `scripts/launch_app.bat`, `scripts/start_site.ps1` (wrapper) |
| Final Consolidated Benchmark | `M11.P3.1` | Professor / Reviewers | `docs/archive/FINAL_BENCHMARK_REPORT.md` |
| Final Product README | `M11.P3.2` | End users / GitHub | `README.md` |
| Updated Master Roadmap | `M11.P3.2` / `M11.P4.3` | Project tracking | `docs/archive/ROADMAP.md` |
| Release Closeout Report | `M11.P4.3` | Project archive | `docs/archive/milestones/M11_REPORT.md` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M11.P1` — Complete 3-`.OSV` Benchmark Campaign (`0008` Full-Flight Loop + `0005` `Ultra+` Hero)

#### Sub-Phase `M11.P1.1` — `0008_D.OSV` Full-Flight Trajectory Probe & Keyframe Calibration
- **Agenda:**
  1. Run a fast read-only Python telemetry probe on `..\data\DJI_20261207143158_0008_D.OSV` (`405.6052 s`, `12,155` frames, `3,988.0 Hz` IMU) using `d2m.osv` helpers to compute total 3D arc length, horizontal span, altitude min/max/profile, speed distribution, and Gyro Veto rejection estimate.
  2. Select exact `--min-baseline` and `--min-angle` parameters targeting **`220–360` keyframes** covering the full `0..405.6 s` loop without starving turns or exceeding RAM/runtime budgets.
  3. Record chosen extraction parameters and expected RAM footprint (`<= 25%` of `63.1 GB` free RAM).
- **VRAM / Runtime Budget:** `0 MB` VRAM, `< 60 s` CPU.
- **Verification Command:** Python telemetry probe prints path length, altitude range, and projected keyframe count in `[220, 360]`.

#### Sub-Phase `M11.P1.2` — `0008_D.OSV` End-to-End Full-Flight Reconstruction (`m11_p1_0008_full_standard`)
- **Agenda:**
  1. Extract full flight with `osv-extract.exe extract "..\data\DJI_20261207143158_0008_D.OSV" --out "C:\d2m_cache\extracted\m11_p1_0008_full" --resize 2560 --min-baseline <B> --min-angle <A> --no-plots`.
  2. Solve Rig-BA (zero COLMAP, M2 depth skipped) with `d2m-pose.exe solve "C:\d2m_cache\extracted\m11_p1_0008_full\manifest.json" --out "C:\d2m_cache\poses\m11_p1_0008_full" --camera-mode single_lens --work-res 1024`. Verify Sampson error (`<= 0.45 px`) and full-loop closure (`h_close` / `v_close`) before starting M4.
  3. Train `Standard 1024px` 3DGS with `d2m-train.exe run` (`--camera-mode single_lens --work-res 1024 --iters 30000 --max-gaussians 1200000 --exposure-comp --exp-anchor-weight 0.05 --exp-offdiag-weight 1.0 --out "C:\d2m_cache\runs\m11_p1_0008_full_standard"`).
  4. Benchmark foveated viewer with `d2m-render.exe bench` at `1280×720` and `1920×1080` (`off`, `balanced`, `aggressive`) and run `python -m d2m.bench.compare` against `e6`.
  5. Visually inspect `C:\d2m_cache\runs\m11_p1_0008_full_standard\eval_comparison.jpg` with `read_file` (`MediaResolution="high"`).
- **VRAM / Runtime Budget:** Peak VRAM `< 3,000 MB` (hard cap `7,200 MB`); `~35–45 min` total wall time.
- **Verification Command:** Confirm `manifest.json`, `poses.json`, `splat.ply`, `scene.splat`, `path.json`, `benchmark.json`, `eval_comparison.jpg`, and `m6_render_report.json` all exist and pass thresholds.

#### Sub-Phase `M11.P1.3` — `0005_D.OSV` `25 s` `Ultra+` (`1536px` Chunked) Generalization Run (`m11_p1_0005_25s_ultraplus`)
- **Agenda:**
  1. Extract `0005` `[10.0, 35.0 s]` at `--resize 3840 --no-plots` into `C:\d2m_cache\extracted\m11_p1_0005_25s`.
  2. Solve M3 Rig-BA (`--camera-mode single_lens --work-res 1024`) into `C:\d2m_cache\poses\m11_p1_0005_25s`. Verify Sampson error `<= 0.35 px`.
  3. Train `Ultra+` chunked 3DGS (`--camera-mode single_lens --work-res 1536 --chunked --chunk-length-m 22 --chunk-overlap-kfs 4 --chunk-iters 15000 --chunk-max-gaussians 1000000 --max-gaussians 2200000 --importance-sampling --sky-weight 0.25 --exposure-comp --exp-anchor-weight 0.05 --exp-offdiag-weight 1.0`) into `C:\d2m_cache\runs\m11_p1_0005_25s_ultraplus`.
  4. Benchmark foveated viewer with `d2m-render.exe bench` at `1280×720` and `1920×1080`, and run `d2m.bench.compare` vs `e6`.
  5. Visually inspect `eval_comparison.jpg` (and chunk-seam comparison if `>= 2` chunks were produced) via `read_file` (`MediaResolution="high"`), comparing against `m10_p5_quick_0005_30s` (`21.75 dB`) and `m9_p4_0005_30s` (`21.33 dB`).
- **VRAM / Runtime Budget:** Peak VRAM `< 4,500 MB` (hard cap `7,200 MB`); `~22–28 min` total wall time.
- **Verification Command:** Confirm outputs, held-out PSNR/SSIM superiority over `0005` `Quick` and `Standard`, zero chunk-seam double-walls, and `>= 100 FPS` @ `1080p`.

---

### Phase `M11.P2` — Regression Hardening, Disk Preflight & One-Click Windows Setup/Launcher

#### Sub-Phase `M11.P2.1` — Fix `test_viewer_409_conflict_and_auto_yield_on_job_start` Race & Add Disk-Space Preflight
- **Agenda:**
  1. `[MODIFY]` `tests/api/test_api_viewer_ws.py` — inside the existing `20.0 s` wait loop of `test_viewer_409_conflict_and_auto_yield_on_job_start`, wait for **both** `status == "completed"` **and** `app.state.active_gpu_owner is None` before asserting cleanup, eliminating the microsecond teardown race with the worker `finally:` block.
  2. `[MODIFY]` `src/d2m/api/worker.py` — add a pre-job disk-space preflight helper using `detect_free_disk_gb(self._settings.cache_dir)` (imported from `d2m.api.tiers`):
     - Bypassed for `mock_mode=True` jobs.
     - Fails fast with an actionable error message if free disk space is `< 2.0 GB`.
     - Logs a clear warning line in job logs if free disk space is `< 15.0 GB`.
     - Configurable via env/constants (`D2M_MIN_FREE_DISK_GB`, `D2M_WARN_FREE_DISK_GB`) for clean testing.
  3. `[NEW]` `tests/unit/test_m11_disk_preflight.py` — CPU-only unit tests verifying hard abort below `2.0 GB`, warning below `15.0 GB`, normal pass above `15.0 GB`, and `mock_mode` bypass.
- **VRAM / Runtime Budget:** `0 MB` VRAM, `< 10 s`.
- **Verification Command:** `pytest tests/unit/test_m11_disk_preflight.py` + run `pytest tests/api/test_api_viewer_ws.py` **3× consecutively** (zero flakes).

#### Sub-Phase `M11.P2.2` — Upgrade `scripts/setup_env.ps1` & Add `scripts/clean_cache.ps1`
- **Agenda:**
  1. `[MODIFY]` `scripts/setup_env.ps1` — keep existing ASCII-path checks, CUDA check, PyTorch `2.7.1+cu128`, and `gsplat 1.5.3` wheel install; upgrade to:
     - Install complete runtime extras (`opencv-python-headless`, `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `python-multipart>=0.0.9`) alongside core+dev dependencies.
     - Add optional `[switch]$WithDepth` (installs `transformers>=4.44`, `huggingface_hub`, `safetensors` only if legacy M2 depth is requested) and `[switch]$SkipFrontend`.
     - Default-enable the `gsplat` opacity-reset bug patch (`[switch]$SkipOpacityPatch` opt-out while keeping `[switch]$PatchGsplatOpacityReset` alias for backwards compatibility).
     - Check free disk space on `$CacheDir` (`>= 20 GB` advisory warning).
     - Run `npm ci` in `frontend/` if `npm.cmd` is available and `frontend\node_modules` is missing (unless `-SkipFrontend`).
  2. `[NEW]` `scripts/clean_cache.ps1` — safe **dry-run-by-default** cache hygiene helper supporting `-CacheDir`, `-Apply`, `-CleanExtracted`, `-CleanDepth`, `-CleanJobs`, and `-KeepRuns <string[]>`:
     - Always prints per-folder size and total reclaimable GB before deleting anything.
     - **Hard protection:** never deletes `venv`, `wheels`, `pip_cache`, `torch_ext`, `..\data`, or `m10_5_hero_0006_25s`.
- **VRAM / Runtime Budget:** `0 MB` VRAM, `< 15 s` dry-run/syntax check.
- **Verification Command:** PowerShell AST syntax check on both scripts + run `powershell -ExecutionPolicy Bypass -File scripts\clean_cache.ps1` (dry-run only) and verify it reports sizes without deleting files.

#### Sub-Phase `M11.P2.3` — One-Click Windows Launcher (`scripts/launch_app.ps1`, `scripts/launch_app.bat`, `scripts/start_site.ps1`)
- **Agenda:**
  1. `[NEW]` `scripts/launch_app.ps1` — production launcher featuring:
     - Optional switches: `-CacheDir`, `-VenvDir`, `-ApiPort` (`8000`), `-UiPort` (`5173`), `-SkipEnvCheck`, `-StopExisting`, `-NoBrowser`.
     - Runs `scripts/check_env.ps1` (unless `-SkipEnvCheck`), prints concise GPU / VRAM / RAM / free-disk banner.
     - Checks TCP listeners on ports `8000` and `5173` via `Get-NetTCPConnection`; if busy and `-StopExisting` is set, cleanly stops only matching stale `d2m-api`/`node`/`vite` processes; otherwise exits cleanly with an actionable error naming the PID/port.
     - Starts `d2m-api.exe serve --host 127.0.0.1 --port <ApiPort>` and `npm.cmd run dev -- --host 127.0.0.1 --port <UiPort>`, polls `/api/health` and UI root, optionally opens default browser to `http://127.0.0.1:<UiPort>`, and cleanly terminates both process trees in `finally` (`taskkill.exe /PID <id> /T /F`).
  2. `[NEW]` `scripts/launch_app.bat` — double-clickable Windows batch wrapper calling `powershell -ExecutionPolicy Bypass -File "%~dp0launch_app.ps1" %*`.
  3. `[MODIFY]` `scripts/start_site.ps1` — replace body with a thin backwards-compatible forwarder invoking `& (Join-Path $PSScriptRoot "launch_app.ps1") @args` so existing commands keep working unchanged.
- **VRAM / Runtime Budget:** Idle API `< 50 MB` VRAM.
- **Verification Command:** Start `scripts/launch_app.ps1 -NoBrowser` in background, verify HTTP `200` on `/api/health`, `/api/tiers`, and `http://127.0.0.1:5173`, stop it cleanly, and assert zero listeners remain on ports `8000` and `5173`.

---

### Phase `M11.P3` — Final Benchmark Report, Product `README.md` & Release Documentation

#### Sub-Phase `M11.P3.1` — Publish `docs/archive/FINAL_BENCHMARK_REPORT.md`
- **Agenda:**
  1. `[NEW]` `docs/archive/FINAL_BENCHMARK_REPORT.md` consolidating exact measured metrics from:
     - `0005_D.OSV`: `Quick 768px` (`m10_p5_quick_0005_30s`), `Standard 1024px` (`m9_p4_0005_30s`), and `Ultra+ 1536px` (`m11_p1_0005_25s_ultraplus`).
     - `0006_D.OSV`: `Standard` (`m9_p4_0006_120s`), `Ultra` (`m10_p5_ultra_0006_120s`), and `Class Demo ★ Ultra+ 1536px` (`m10_5_hero_0006_25s`).
     - `0008_D.OSV`: Full-flight `405.6 s` `Standard 1024px` (`m11_p1_0008_full_standard`).
     - Legacy `drone360-gaussian-splatting` references: `e6` (`160` & `360` frames), `e10` (naive telemetry), `e14` (GLOMAP+rig).
  2. Include normalized **per-100-frames 360° video runtime table** (`Hero Ultra+` vs `Standard` vs `Legacy e6`), GPU utilization progression (`15.1% → 96.0%`), VRAM ceiling comparison (`< 7,200 MB` cap + `6 GB RTX` portability proof at `1,096.5 MB`), `1080p` foveated ON vs OFF FPS table (`209–408 FPS`), clickable `file:///` links to visual proofs, and an **Honest Limitations & Failure Cases** section (e.g., thin power lines/distant clouds, exposure drift across extreme sun-to-shade transitions, high per-frame cost of `1536px` Hero vs `Standard`).
- **VRAM / Runtime Budget:** Docs only (`0 MB`).
- **Verification Command:** Automated link/path check confirming all referenced `.md`/`.jpg` evidence paths exist on disk.

#### Sub-Phase `M11.P3.2` — Rewrite Product `README.md` & Update `docs/archive/ROADMAP.md`
- **Agenda:**
  1. `[MODIFY]` `README.md` — replace the outdated M8 temporary status README with the polished final product README containing:
     - Project overview & Mermaid end-to-end architecture diagram (`raw .OSV → osv-extract → Rig-BA → single_lens / Ultra+ Chunked 3DGS → Foveated CUDA Renderer → FastAPI + React 6DOF Studio`).
     - Verified headline benchmark table (with link to `docs/archive/FINAL_BENCHMARK_REPORT.md`).
     - **1-Click Windows Quickstart** (`scripts\setup_env.ps1` → `scripts\check_env.ps1` → double-click `scripts\launch_app.bat` or run `scripts\launch_app.ps1`).
     - **Class Presentation Demo Guide** (`Class Demo ★` `m10_5_hero_0006_25s`).
     - **Hardware Tiers & `6 GB RTX` (`devenav`) Guide** (`Quick / 6 GB`, `Standard`, `Ultra`, `Ultra+` auto-selection via `GET /api/tiers`).
     - **CLI Reference** (`osv-extract`, `d2m-pose`, `d2m-train`, `d2m-blindspots`, `d2m-render`, `d2m-api`, `d2m.bench.compare`) & **API Docs** (`/docs`, WebSocket endpoints).
     - **Disk & Cache Hygiene** (`scripts\clean_cache.ps1`).
     - **Known Limitations** & **`devohad → main` Merge Checklist**.
  2. `[MODIFY]` `docs/archive/ROADMAP.md` — link `docs/archive/milestones/M11_PLAN.md` under `M11` (keep status `IN PROGRESS` until `M11.P4` passes all gates).
- **VRAM / Runtime Budget:** Docs only (`0 MB`).
- **Verification Command:** Verify zero stale `"M8 ✅ → Next: M9"` or deprecated legacy M2-mandatory text remains in `README.md`.

---

### Phase `M11.P4` — Final L1–L5 Release Gate, Cold-Start Browser E2E & `M11_REPORT.md` Closeout

#### Sub-Phase `M11.P4.1` — Full Automated Regression Sweep (L1–L3)
- **Agenda:**
  1. Run `powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1` (must report `OVERALL: PASS`).
  2. Run full backend suite `C:\d2m_cache\venv\Scripts\pytest.exe -q` (confirm `>= 173 passed`, `0 failed`).
  3. Run `C:\d2m_cache\venv\Scripts\pytest.exe tests\api\test_api_viewer_ws.py -q` **3× consecutively** (confirm zero race flake).
  4. Run frontend checks in `frontend/`: `npx tsc --noEmit`, `npx vitest run`, and `npm run build` (zero errors).
- **VRAM / Runtime Budget:** Peak `< 2,500 MB` during CUDA unit/API tests, `< 3 min`.
- **Verification Command:** All four commands exit `0`.

#### Sub-Phase `M11.P4.2` — Live Cold-Start `launch_app.ps1` Browser E2E
- **Agenda:**
  1. Confirm ports `8000` and `5173` are free, then launch the stack strictly via `powershell -ExecutionPolicy Bypass -File scripts\launch_app.ps1 -NoBrowser` (background task).
  2. Invoke the `browser` subagent on `http://127.0.0.1:5173` to verify:
     - Home `/` renders **`Class Demo ★ · 1536px Ultra+`** pinned and lists all 3 `.OSV` datasets (`0005`, `0006`, `0008`).
     - Open and visually inspect each of the 3 milestone models in `/viewer/:id`:
       1. `run-m10_5_hero_0006_25s` (`Class Demo ★`, `0006` `25 s` `Ultra+`)
       2. `run-m11_p1_0005_25s_ultraplus` (`0005` `25 s` `Ultra+`)
       3. `run-m11_p1_0008_full_standard` (`0008` full-flight `405.6 s` `Standard`)
     - Verify live FPS/VRAM HUD, foveated `OFF → BAL → AGG → OFF` toggle, and flight playback controls on the viewer.
     - Return to `/`, verify VRAM released cleanly, **`0` console errors**, and **`0` failed network requests (`>= 400`)**.
  3. Stop `launch_app.ps1` cleanly and verify via `Get-NetTCPConnection` that zero listeners remain on ports `8000` and `5173`.
- **VRAM / Runtime Budget:** Viewer peak `< 1,000 MB`, drops cleanly to idle on return to `/`.
- **Verification Command:** Browser E2E host-verified facts + screenshot review + empty listener check on `8000`/`5173`.

#### Sub-Phase `M11.P4.3` — Publish `docs/archive/milestones/M11_REPORT.md` & Close `M11`
- **Agenda:**
  1. `[NEW]` `docs/archive/milestones/M11_REPORT.md` using **Template B** from `docs/archive/MILESTONE_PLAYBOOK.md`, recording every measured L1–L5 result across `0005`, `0006`, and `0008`, launcher verification evidence, Browser E2E evidence, and honest caveats.
  2. `[MODIFY]` `docs/archive/ROADMAP.md` — mark **`M11`** **`PASS`** (final release complete).
  3. Audit `git status` (zero `.ply`, `.splat`, `.osv`, `.npz`, `node_modules`, `dist`, or caches), commit, and push cleanly to `origin/devohad`.
- **VRAM / Runtime Budget:** `0 MB`.
- **Verification Command:** Clean `git status`, `git push origin devohad` succeeds, all Exit Gates checked `[x]`.

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `pytest tests/unit/test_m11_disk_preflight.py`, full `pytest -q`, `frontend`: `npx tsc --noEmit` & `npx vitest run` & `npm run build` | `100%` pass (`>= 173` backend tests, `>= 15` frontend tests, `0` TS/build errors) |
| **L2 — Math / Geom** | `pytest tests/math/`; `0008` full-flight M3 Rig-BA Sampson error & start→end loop closure; `0005` `Ultra+` Rig-BA Sampson error | `0008`: Sampson `<= 0.45 px`, loop closure `< 0.50 m` horiz/vert; `0005`: Sampson `<= 0.35 px` |
| **L3 — CUDA / VRAM** | `scripts\check_env.ps1`; `torch.cuda.max_memory_allocated()` logged on every `0005`/`0006`/`0008` stage & `1080p` bench; `pytest tests/api/test_api_viewer_ws.py` **3× repeat** | `OVERALL: PASS`; all peaks strictly **`< 7,200 MB`** (target `< 4,500 MB`); `3/3` zero flake & clean VRAM release |
| **L4 — Real `.OSV` Integration** | All 3 `.OSV` files (`0005` `6.02 GB`, `0006` `7.54 GB`, `0008` `8.59 GB`) reconstructed end-to-end + cold-start `scripts\launch_app.ps1 -NoBrowser` Browser E2E | All 3 models load & play smoothly; **`0` console errors**, **`0` failed network requests (`>= 400`)**, clean port teardown |
| **L5 — Baseline Regression (`e6`)** | `python -m d2m.bench.compare` for `0008` & `0005` `Ultra+` + consolidated `docs/archive/FINAL_BENCHMARK_REPORT.md` | Verified speedup & quality win vs `drone360` `e6`/`e10`/`e14`; honest deltas logged |

---

## 5. Exit Gates (Pass / Fail)

- [ ] All 3 real `.OSV` files (`0005`, `0006`, `0008`) reconstructed end-to-end with **zero OOM crashes** and peak VRAM **`< 7,200 MB`** (target `< 4,500 MB`).
- [ ] `0008_D.OSV` full-flight (`405.6 s`) completes end-to-end with M3 Rig-BA (`<= 0.45 px` Sampson), visually verified `Standard` 3DGS (`eval_comparison.jpg` inspected via `read_file`), and **`>= 100 FPS`** @ `1080p` foveated render bench.
- [ ] `0005_D.OSV` `25 s` `Ultra+` (`1536px` Chunked) outperforms `m9_p4_0005_30s` (`21.33 dB` raw) & `m10_p5_quick_0005_30s` (`21.75 dB` raw) visually and quantitatively, with zero chunk-seam double-walls and **`>= 100 FPS`** @ `1080p`.
- [ ] `scripts/setup_env.ps1` (idempotent full-deps check), `scripts/clean_cache.ps1` (dry-run verified), and `scripts/launch_app.ps1` + `scripts/launch_app.bat` cold-start & clean shutdown verified with **zero orphaned listeners** on `8000`/`5173`.
- [ ] `docs/archive/FINAL_BENCHMARK_REPORT.md` and final product `README.md` published, accurate, and link-verified (zero stale M8 placeholders).
- [ ] Full `pytest -q`, `tests/api/test_api_viewer_ws.py` (3× repeat), `tsc --noEmit`, `vitest run`, `vite build`, `scripts/check_env.ps1` (`OVERALL: PASS`), and live cold-start Browser E2E (`0` console errors, `0` failed requests) all green.
- [ ] `docs/archive/milestones/M11_REPORT.md` published and `M11` marked **`PASS`** in `docs/archive/ROADMAP.md`; clean `git status` pushed to `origin/devohad`.

---

## 6. Risks & Re-Plan Triggers

- **If** `0008_D.OSV` (`405.6 s`) has unexpected firmware/stream anomalies, excessive motion blur, or Rig-BA Sampson error `> 0.60 px` → **Stop and inspect `0008` telemetry/tracks** before running M4 training.
- **If** `0008_D.OSV` full-flight extraction exceeds `450` keyframes or `30 min` → **Re-tune `--min-baseline`/`--min-angle`** (or slice the loop cleanly) rather than overflowing RAM/runtime budgets.
- **If** any stage exceeds `7,200 MB` peak VRAM or OOMs → **Stop and re-plan** chunk/cache parameters immediately.
- **If** `0005` `Ultra+` shows chunk-seam double-walls or regresses below `M10 Quick 768` (`21.75 dB`) → **Stop and inspect** Voronoi ownership/overlap parameters.
- **If** cold-start `launch_app.ps1` leaves orphaned processes or hits `>= 1` console/network errors in Browser E2E → **Fix before closing `M11`**.
