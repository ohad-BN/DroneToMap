# M8 Plan — Frontend Dashboard, Live Telemetry & Interactive 6DOF 3D Viewer

> **Status:** Draft (Awaiting User Approval)  
> **Depends On:** M0–M7 (`M7_REPORT.md`: **PASS**, `135/135` tests green, `docs/api/openapi.json` frozen at OpenAPI `3.1.0`)  
> **Skills Loaded:** `milestone-planner`, `foveated-cuda-and-benchmarking`  
> **Target VRAM Ceiling:** **`< 3,500 MB`** during live CUDA viewer streaming (hard project cap: `7,200 MB`; automatic `POST /api/viewer/{job_id}/release` on viewer unmount + graceful Three.js 3D Map fallback on `409 Conflict` when a pipeline job holds the GPU)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M7_REPORT.md`, `docs/api/openapi.json`

### Verified Ground Truth (Local Toolchain & Ready Backend)
* **Frontend Toolchain (verified live):** `Node.js v24.11.1`, `npm 11.6.2`, `pnpm 11.29.1`.
* **Backend Service Ready:** `& "C:\d2m_cache\venv\Scripts\d2m-api.exe" serve` (`http://127.0.0.1:8000`, Swagger UI `/docs`, CORS pre-allowed for `http://localhost:5173` and `http://127.0.0.1:5173`, headers exposed: `X-D2M-GPU-MS`, `X-D2M-Encode-MS`, `X-D2M-VRAM-MB`, `X-D2M-FPS-GPU`, `Content-Range`, `Accept-Ranges`).
* **Frozen OpenAPI Contract:** `docs/api/openapi.json` (OpenAPI `3.1.0`, **`15` REST paths**, **`16` component schemas** + **2 WebSocket endpoints**).
* **Real Local Data & Ready Scenes:**
  * `..\data\` — 3 raw `.OSV` clips (`DJI_20261125163318_0005_D.OSV`, `0006_D.OSV`, `0008_D.OSV`).
  * `C:\d2m_cache\runs\{m4_slice_30s, m5_slice_30s, m6_slice_30s}` — auto-imported by M7 as `run-m4_slice_30s`, `run-m5_slice_30s`, `run-m6_slice_30s` (ready to fly immediately on first open!).
* **Shell / Repo Notes:** Windows **PowerShell 5.1** (`;` + `$LASTEXITCODE`, never `&&`/`||`), workspace path contains Hebrew characters & parentheses (`DroneToMap(360MoreBetter)`), commit & push to `origin/devohad` after every completed phase.

---

## 1. Objective, UX Vision & Scope

Build a **polished, responsive, richly animated, and effortless-to-use Vite + React + TypeScript web application** under `frontend/` that turns the M0–M7 reconstruction & CUDA foveated rendering stack into a complete, studio-grade product.

### Design Direction — "Mission-Control Clarity, Zero Clutter"
* **Visual Identity:** Signature **Night Concrete** canvas (`#0e1014` / `#15171a`), frosted-glass instrument panels (`rgba(24, 27, 34, 0.78)` with `backdrop-filter: blur(16px)` and crisp `1px solid rgba(255,255,255,0.08)` borders), **Safety-Yellow (`#f2c230`)** primary CTAs & 3D drone route line (matching the legacy `drone360` wayfinding DNA upgraded to modern dark glassmorphism), **Telemetry Cyan (`#38bdf8`)**, and semantic **Emerald (`#34d399`) / Amber (`#fbbf24`) / Rose (`#fb7185`)** status pills.
* **Typography:** `Inter Tight` (headings/KPIs), `Inter` (UI labels), `JetBrains Mono` (`tabular-nums` for FPS, VRAM, timestamps, coordinates, and PSNR deltas).
* **Motion & Polish (`framer-motion`):**
  * Smooth spring page transitions (`AnimatePresence`), staggered card reveals, animated 6-stage pipeline stepper with active-stage pulse & progress sweep, subtle hover elevation on cards, drag-and-drop upload zone glow, live pulsing WebSocket & GPU lock dot, animated modal backdrops, and sliding pill selectors for speed/camera/foveation modes.
  * Full **`@media (prefers-reduced-motion: reduce)`** support (`<MotionConfig reducedMotion="user">`).
* **Simplicity First ("3 Clicks from Footage to Flying in 3D"):**
  * Persistent minimal navigation (`Datasets`, `Jobs`, `Viewer`) + live GPU/VRAM pill in header.
  * Home screen opens with a **"Ready to Fly"** hero spotlight card (`run-m6_slice_30s` → instant **Launch 3D Viewer** button!) right above the `.OSV` upload dropzone and clip library.
  * Every technical parameter in the launch modal has sensible defaults and concise 1-line helper labels (advanced knobs tucked inside a clean collapsible section).

### In Scope (Locked User Features)
1. **Home / Datasets & Streamed `.OSV` Upload (`/`):**
   * Ready-to-Fly Completed Scenes hero strip (one-click launch into `/viewer/:jobId`).
   * Drag-and-drop multi-GB `.OSV` uploader (`POST /api/datasets/upload`) with XHR progress bar, MB/s throughput, elapsed/ETA, cancel button, and client-side `.osv` validation.
   * Dataset cards listing valid clips (`._*` filtered server-side) with **Inspect `.OSV`** modal (`POST /api/osv/inspect`: streams, duration, fisheye/metadata flags, anomalies) and **Reconstruct** launcher modal (`slice_start_s`, `slice_end_s`, `work_res`, `max_gaussians`, Tier-2 blindspot repair toggle + backend, **Fast Mock Run** toggle).
2. **Jobs Queue, Live Monitor, Diagnostics & `e6` Comparison (`/jobs`, `/jobs/:jobId`):**
   * Live WebSocket (`WS /api/jobs/{id}/stream`) animated 6-stage stepper (`extract → depth → pose → train → blindspots → render_bench`).
   * Real-time VRAM gauge (`0–8,188 MiB` with `7,200 MB` hard-cap marker), live streaming log console (auto-scroll toggle, copy logs), and **Cancel / Resume** controls (`read_only` badge on imported runs).
   * **Side-by-Side `drone360` `e6` Comparison Panel** displaying delta KPI cards + exact table matching `GET /api/jobs/{id}/compare/e6` verbatim (total/pose speedup, PSNR, SSIM, closure, peak VRAM pass/fail, warning banners).
   * Diagnostic **Artifacts Gallery** (`eval_comparison.jpg`, `offpath_probes.jpg`, `tier2_repair_grid.jpg`, `foveated_ab_comparison.jpg`) with zoom lightbox + direct download links (`.ply`, `.splat`, `path.json`, JSON reports).
3. **Full-Screen Interactive 6DOF 3D Viewer (`/viewer/:jobId`):**
   * **Primary Engine — Live CUDA Foveated Stream (`WS /api/viewer/{id}/render`):** 1-in-flight frame backpressure queue, binary JPEG/WebP `createImageBitmap` draw to full-bleed DPR canvas, **opening strictly on the drone flight path (`t = t_start`, never `(0,0,0)`)**.
   * **Free 6DOF Flight:** `WASD` forward/strafe, `Q/E` down/up, `Shift` sprint, drag-to-look (clamped pitch), scroll wheel dolly, `R` reset to flight path.
   * **Exact 3D Drone Route Line Overlay (`L`):** Pixel-aligned projection of `path.json` through active camera `K` + `viewmat` showing the glowing safety-yellow trajectory path, `START` / `END` badges, and live animated drone marker synced to playback.
   * **Full Flight-Recording Playback Controls (`PlaybackDock`):** Play **Forward**, Play **Backward (Reverse)**, **Pause/Resume (`Space`)**, **Variable Speed (`0.25×`, `0.5×`, `1×`, `2×`, `4×`)**, timeline scrubber (`mm:ss.d` + meters traveled), loop toggle, and camera modes: **Exact FPV Follow** (SE(3) + SLERP), **Chase (`C`)**, **Overview (`O`)**, and **Free Fly**.
   * **Live CUDA Foveated ("Tunnel Vision") HUD (`FoveatedHud`):** `F` cycles `OFF` / `BALANCED` / `AGGRESSIVE`, `G` toggles `#f2c230` foveal debug ring, optional cursor-gaze focus tracking toggle, resolution preset selector (`720p` / `1080p`), and live **FPS / `gpu_ms` / `encode_ms` / VRAM / Gaussian count** readouts + `?` keyboard shortcut sheet.
   * **Interactive Three.js WebGL2 3D Flight Map & Fallback (`M`):** Orbitable 3D route ribbon + camera frustum + ground grid requiring zero backend GPU; opens automatically with an informative banner if the backend returns `409 Conflict` during an active training job!
   * **Guaranteed VRAM Cleanup:** Automatically calls `POST /api/viewer/{id}/release` on unmount / route change (and closes WS cleanly).

### Out of Scope (Deferred to M9)
* Multi-clip end-to-end validation across all 3 real `.OSV` files (`0005` + `0006` + `0008`, `6.02–8.59 GB`).
* Desktop one-click Windows `.ps1`/`.bat` launcher packaging and final M9 release report.

---

## 2. Frontend Architecture & M7 Interface Contracts

### Tech Stack
| Layer | Package | Purpose |
|---|---|---|
| Build / Dev | `vite` (`^6`), `typescript` (`^5.7`) | Fast HMR, `/api` HTTP+WS proxy to `127.0.0.1:8000` |
| UI Framework | `react` (`^19`), `react-dom` (`^19`), `react-router-dom` (`^7`) | SPA routing (`/`, `/jobs`, `/jobs/:jobId`, `/viewer/:jobId`) |
| Styling & Motion | `tailwindcss` (`^4`, `@tailwindcss/vite`), `framer-motion` (`^12`), `lucide-react` | Dark concrete glassmorphism, crisp icons, spring animations |
| 3D Fallback / Map | `three` (`^0.172`), `@types/three` | Orbitable WebGL2 3D flight path map & `409` offline fallback |
| Testing | `vitest`, `@testing-library/react`, `@testing-library/jest-dom`, `jsdom` | L1 component & L2 math/geometry tests |

### API & WebSocket Mapping (`docs/api/openapi.json` — OpenAPI `3.1.0`)
| UI Feature | Endpoint | Protocol / Contract |
|---|---|---|
| Header GPU / VRAM Pill | `GET /api/health` | Polled every `5 s` (`gpu_name`, `vram_allocated_mb`, `vram_total_mb`, `active_gpu_owner`) |
| Datasets List | `GET /api/datasets` | Lists valid `*.OSV` clips (`uploads` & `data_dir`) |
| Streamed Upload Dropzone | `POST /api/datasets/upload` | XHR `multipart/form-data` with live upload progress & abort |
| `.OSV` Inspector Modal | `POST /api/osv/inspect` | `{dataset_name}` → streams, duration, metadata flag, anomalies |
| Launch Job Modal | `POST /api/jobs` | `JobCreateRequest` → `201 JobRecord` |
| Jobs Queue & Details | `GET /api/jobs`, `GET /api/jobs/{job_id}`, `GET /api/jobs/{job_id}/logs` | Polled/hydrated state + log tail |
| Live Job Telemetry | `WS /api/jobs/{job_id}/stream` | JSON frames `{type: "snapshot"|"update"|"terminal", status, current_stage, progress_pct, vram_mb, stages, log_lines}` |
| Cancel / Resume | `POST /api/jobs/{job_id}/cancel`, `POST /api/jobs/{job_id}/resume` | State updates; `409` handled cleanly on read-only runs |
| Artifacts & Lightbox | `GET /api/jobs/{job_id}/artifacts`, `GET /api/jobs/{job_id}/artifacts/{name}` | Direct URLs + HTTP `206` Range downloads |
| `e6` Baseline Comparison | `GET /api/jobs/{job_id}/compare/e6` | Verbatim deltas, speedups, VRAM pass/fail, warnings |
| 3D Flight Trajectory | `GET /api/viewer/{job_id}/path` | Canonical `path.json` (`frames[].{frame_idx, t_s, pos, quat_wxyz}`) |
| Live CUDA Foveated Stream | `WS /api/viewer/{job_id}/render` | Send `ViewerRenderRequest` JSON → recv JSON `{type:"frame", ...}` + binary JPEG/WebP; `409` triggers 3D Map fallback |
| Snapshot Export | `POST /api/viewer/{job_id}/render` | One-shot high-quality JPEG/WebP download (`X-D2M-*` headers) |
| Release GPU VRAM | `POST /api/viewer/{job_id}/release` | Fired on viewer unmount + explicit button |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M8.P1 — Scaffold, Design System, Typed API Client & Animated App Shell

#### Sub-Phase M8.P1.1 — Vite + React + TS + Tailwind + Vitest Scaffold
* **Agenda:**
  1. `[MODIFY]` `.gitignore`: add `frontend/node_modules/`, `frontend/dist/`, `frontend/.vite/`.
  2. `[NEW]` `frontend/` scaffold: `package.json`, `vite.config.ts` (dev proxy `/api` HTTP + `ws: true` → `http://127.0.0.1:8000`, `server.port: 5173`), `tsconfig.json` (strict mode), `vitest.config.ts`, `index.html` (Google Fonts `Inter Tight`, `Inter`, `JetBrains Mono`).
  3. Install deps via `npm install` (`react`, `react-dom`, `react-router-dom`, `framer-motion`, `lucide-react`, `three`, `@types/three`, `tailwindcss`, `@tailwindcss/vite`, `vitest`, `@testing-library/react`, `@testing-library/jest-dom`, `jsdom`, `@vitejs/plugin-react`, `typescript`, `@types/react`, `@types/react-dom`).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)\frontend"; npx tsc --noEmit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm run build
  ```

#### Sub-Phase M8.P1.2 — Typed OpenAPI Client, Glassmorphism Theme & `AppShell`
* **Agenda:**
  1. `[NEW]` `frontend/src/api/types.ts` — exact TypeScript types mirroring frozen `docs/api/openapi.json` (`HealthResponse`, `DatasetItem`, `UploadResponse`, `OSVInspectResponse`, `JobCreateRequest`, `JobRecord`, `StageCheckpoint`, `ArtifactItem`, `JobLogsResponse`, `CompareE6Response`, `JobStreamMessage`, `PathJson`, `ViewerRenderRequest`, `ViewerFrameMeta`, `ViewerReleaseResponse`).
  2. `[NEW]` `frontend/src/api/client.ts` — typed fetch wrapper, XHR `uploadOsvWithProgress()` with abort handle, WS URL builder (works with both Vite proxy and `VITE_API_BASE`).
  3. `[NEW]` `frontend/src/index.css` — Night Concrete + Safety-Yellow design tokens, glass utility classes, subtle grid/noise background texture, custom scrollbars, `prefers-reduced-motion` guard.
  4. `[NEW]` `frontend/src/hooks/useHealth.ts` + `frontend/src/components/ToastProvider.tsx` + `frontend/src/components/AppShell.tsx` (animated navigation bar, live GPU/VRAM pill, active mutex badge, backend-offline reconnect indicator).
  5. `[NEW]` `frontend/src/App.tsx` + `frontend/src/main.tsx` (`<MotionConfig reducedMotion="user">`, `AnimatePresence` route transitions, clean placeholder pages wired to routes `/`, `/jobs`, `/jobs/:jobId`, `/viewer/:jobId`).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)\frontend"; npx tsc --noEmit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm run build
  ```

---

### Phase M8.P2 — Datasets Gallery, Streamed `.OSV` Upload & Reconstruction Launcher

#### Sub-Phase M8.P2.1 — Animated Drag-and-Drop Multi-GB `.OSV` Uploader
* **Agenda:**
  1. `[NEW]` `frontend/src/components/UploadDropzone.tsx`: drag-over highlight & spring animation, file picker fallback, `.osv`/`.OSV` validation, blocks `._*` sidecars with friendly message, XHR progress bar (`%`, uploaded/total GB, MB/s, ETA), cancel/abort button, and success toast refreshing the dataset list.

#### Sub-Phase M8.P2.2 — `DatasetsPage`, Ready-to-Fly Hero, Inspector & Launch Modals
* **Agenda:**
  1. `[NEW]` `frontend/src/components/OsvInspectModal.tsx`: calls `POST /api/osv/inspect`, displays animated stream cards (dual HEVC fisheye resolution/FPS, `djmd` metadata badge, duration, anomalies).
  2. `[NEW]` `frontend/src/components/LaunchJobModal.tsx`: validates `slice_end_s > slice_start_s >= 0`, exposes presets (`Quick 30s`, `Balanced`, `High Detail`), Tier-2 blindspot repair toggle + backend selector (`telea_depth`, `auto`, `difix`, `none`), **Fast Mock Run** toggle, submits `POST /api/jobs` and navigates straight to `/jobs/:jobId`.
  3. `[NEW]` `frontend/src/pages/DatasetsPage.tsx`: **Ready-to-Fly Completed Scenes** hero strip (auto-featuring `run-m6_slice_30s` / latest completed run with instant **Fly in 3D** button & PSNR/FPS/VRAM chips), `UploadDropzone`, and searchable `.OSV` dataset card grid.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)\frontend"; npx tsc --noEmit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm run build
  ```

---

### Phase M8.P3 — Live Job Monitor, Streaming Telemetry, Diagnostics & `e6` Comparison

#### Sub-Phase M8.P3.1 — `useJobStream`, Animated Stage Stepper, VRAM Gauge & Log Console
* **Agenda:**
  1. `[NEW]` `frontend/src/hooks/useJobStream.ts`: connects to `WS /api/jobs/{job_id}/stream`, merges `snapshot`/`update`/`terminal` frames cleanly, tracks live log buffer & reconnect state.
  2. `[NEW]` `frontend/src/components/StageTimeline.tsx`: animated 6-stage horizontal/responsive stepper (`extract → depth → pose → train → blindspots → render_bench`) with elapsed time, exit codes, and pulsing active indicator.
  3. `[NEW]` `frontend/src/components/VramGauge.tsx`: animated radial/linear GPU memory meter (`0–8,188 MiB`, `7,200 MB` amber/rose danger marker, tabular-nums readout).
  4. `[NEW]` `frontend/src/components/LogConsole.tsx`: dark monospace log viewer with auto-scroll lock, filter input, copy-to-clipboard button.
  5. `[NEW]` `frontend/src/pages/JobsPage.tsx` (status filter pills, animated job cards, quick `Open Viewer` / `Inspect` actions) & `frontend/src/pages/JobDetailPage.tsx` (Cancel/Resume actions with `read_only` awareness, live telemetry, stage stepper, logs).

#### Sub-Phase M8.P3.2 — `CompareE6Panel` & Diagnostic `ArtifactsGallery`
* **Agenda:**
  1. `[NEW]` `frontend/src/components/CompareE6Panel.tsx`: fetches `GET /api/jobs/{job_id}/compare/e6`, renders animated delta KPI highlight cards (Total Speedup, Pose Speedup, ΔPSNR, Peak VRAM pass/fail), exact side-by-side numeric table matching API JSON verbatim (zero client rounding corruption), and structured warning callouts.
  2. `[NEW]` `frontend/src/components/ArtifactsGallery.tsx`: lists `GET /api/jobs/{job_id}/artifacts` grouped into visual diagnostics (thumbnail grid + animated zoom lightbox modal) and downloadable 3D/data assets (`splat.ply`, `scene.splat`, `path.json`, JSON reports).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)\frontend"; npx tsc --noEmit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm run build
  ```

---

### Phase M8.P4 — 6DOF Camera Math, SE(3)+SLERP Playback & 3D Route Projection

#### Sub-Phase M8.P4.1 — `cameraMath.ts` & `trajectory.ts`
* **Agenda:**
  1. `[NEW]` `frontend/src/viewer/cameraMath.ts`:
     * Right-handed OpenCV `lookAtW2C(eye, target, up)` (`det(R) === +1`, degenerate vertical-vector fallback).
     * Free-fly camera state `{pos, yaw, pitch}` with `viewmatFromFreeCamera()`, `moveFreeCamera(state, input, dt, sprint)` (`WASD`/`QE`), clamped pitch `[-85°, +85°]`, and strict `sanitizeFinite()` NaN guard.
     * `projectWorldPointsToScreen(points, viewmat, width, height, fovDeg)` returning 2D screen coords + visibility flag (`z > 0.1`) for pixel-exact 3D route line projection!
     * `freeCameraFromViewmat(viewmat)` so switching smoothly from `FPV`/`Chase`/`Overview` into `Free Fly` preserves the exact current viewpoint (zero camera jump!).
  2. `[NEW]` `frontend/src/viewer/trajectory.ts`:
     * Shortest-arc `slerpWxyz(q0, q1, alpha)`.
     * `TrajectoryController` parsed from `path.json`: `poseAt(t_s, mode: "fpv"|"chase"|"overview")`, `stepTime(t_s, dt_s, speed, reverse, loop)`, `distanceAt(t_s)`, `totalLengthM`, `durationS`.
     * Matches `src/d2m/foveated/camera.py` OpenCV axes (`+X right, +Y down, +Z forward`, ENU `+Z up`).

#### Sub-Phase M8.P4.2 — L2 Math & Geometry Vitest Suite
* **Agenda:**
  1. `[NEW]` `frontend/src/viewer/__tests__/cameraMath.test.ts`: verifies `R * R^T == I`, `det(R) == +1`, vertical look fallback, SLERP unit norm & antipodal shortest arc, forward/reverse/variable-speed/looping playback, seamless `viewmat → freeCamera` round-trip, screen projection center & behind-camera clipping, and zero NaN/Inf on extreme inputs.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)\frontend"; npx vitest run src/viewer/__tests__/cameraMath.test.ts
  ```

---

### Phase M8.P5 — Full-Screen Interactive 6DOF Viewer (CUDA Foveated Live Stream + Three.js 3D Map)

#### Sub-Phase M8.P5.1 — Backpressure-Safe `ViewerWsClient`
* **Agenda:**
  1. `[NEW]` `frontend/src/viewer/viewerWs.ts`:
     * Connects to `WS /api/viewer/{job_id}/render`.
     * **1-in-flight frame gate** (`pending` + `latestQueuedRequest`): rapid mouse drags/scrubbing coalesce cleanly so the browser never stalls behind queued frames!
     * Pairs JSON `frame` metadata frame with the immediately following binary JPEG/WebP `ArrayBuffer`/`Blob` and decodes via `createImageBitmap()` (with `Image` fallback for older environments).
     * Surfaces `409 Conflict` (`GPU busy`) distinctly via callback so the UI switches gracefully to `FlightMap3D`.
     * Explicit `release()` sends `{"action": "release"}`, closes WS, and calls `POST /api/viewer/{job_id}/release`.

#### Sub-Phase M8.P5.2 — Full-Screen Viewer UI, Route Line, Playback Dock, Foveation HUD & 3D Map
* **Agenda:**
  1. `[NEW]` `frontend/src/components/RouteOverlayCanvas.tsx`: transparent DPR-scaled overlay drawing the projected exact 3D flight path (safety-yellow gradient spline + traveled highlight), `START` / `END` floating badges, and animated live drone heading marker.
  2. `[NEW]` `frontend/src/components/PlaybackDock.tsx`: sleek bottom glass dock with **Reverse (`◄◄`)**, **Pause/Play (`Space`)**, **Forward (`►`)**, **Speed Pills (`0.25×`, `0.5×`, `1×`, `2×`, `4×`)**, loop toggle, smooth timeline scrubber with live `mm:ss.d` & distance meters, camera mode pills (**FPV**, **Chase `C`**, **Overview `O`**, **Free**), **Reset `R`**, **Route `L`**, and **3D Map `M`**.
  3. `[NEW]` `frontend/src/components/FoveatedHud.tsx`: compact top-right frosted telemetry badge showing live **FPS**, **`gpu_ms`**, **`encode_ms`**, **VRAM MB**, **Gaussian count**, **Foveated Mode (`F`: `OFF` / `BALANCED` / `AGGRESSIVE`)**, **Debug Ring (`G`)**, **Gaze Follow** toggle, resolution pill (`720p` / `1080p`), snapshot capture button (`POST /render`), and `?` shortcut overlay modal.
  4. `[NEW]` `frontend/src/components/FlightMap3D.tsx`: interactive **Three.js WebGL2** 3D orbit view displaying the full reconstructed drone path tube, `START`/`END` beacons, live moving drone cone, ground grid, and click-to-jump-to-timestamp support (also serves as automatic fallback on `409 Conflict` during training!).
  5. `[NEW]` `frontend/src/pages/ViewerPage.tsx`: ties together full-bleed canvas, pointer-drag + wheel + keyboard handlers (`WASD/QE/Shift/Space/F/G/C/O/L/M/R/Esc/?`), **opens strictly on `t = t_start` along the flight path**, smooth loading skeleton, GPU-busy (`409`) banner, and guaranteed unmount VRAM release.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)\frontend"; npx tsc --noEmit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm run build
  ```

---

### Phase M8.P6 — Component Tests, Live Visual E2E Verification, Review Level & Closeout

#### Sub-Phase M8.P6.1 — Vitest + React Testing Library Component Tests
* **Agenda:**
  1. `[NEW]` `frontend/src/test/setup.ts`.
  2. `[NEW]` `frontend/src/components/__tests__/CompareE6Panel.test.tsx` (verifies exact delta numbers, warning banners, VRAM pass/fail badge match API JSON verbatim).
  3. `[NEW]` `frontend/src/components/__tests__/PlaybackDock.test.tsx` (verifies Forward, Reverse, Pause, Speed `0.25×–4×`, Camera Mode switches, and Scrub callbacks).
  4. `[NEW]` `frontend/src/pages/__tests__/DatasetsPage.test.tsx` (verifies Ready-to-Fly hero card, `.osv` validation, sidecar warning, LaunchJobModal `slice_end_s <= slice_start_s` error guard).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)\frontend"; npx vitest run
  ```

#### Sub-Phase M8.P6.2 — Live Browser E2E & Visual Inspection Against Real `d2m-api.exe serve`
* **Agenda:**
  1. Start backend (`& "C:\d2m_cache\venv\Scripts\d2m-api.exe" serve`) and Vite dev server (`npm run dev -- --port 5173`) as background daemons.
  2. Exercise the live app end-to-end against real data (`3` `.OSV` clips + real `run-m6_slice_30s`):
     * Home `/`: verify GPU pill, Ready-to-Fly hero, 3 real `.OSV` clips, open `.OSV` Inspector modal.
     * Job Detail `/jobs/run-m6_slice_30s`: verify verbatim `e6` comparison table + diagnostic lightbox images.
     * 3D Viewer `/viewer/run-m6_slice_30s`: verify live CUDA foveated frames on flight path, projected safety-yellow route line + `START`/`END`, forward/reverse/speed playback, `Chase`/`Overview`/`Free` camera switches, `F` foveated mode toggle (`OFF` → `BALANCED` → `AGGRESSIVE`) + `G` debug ring, `M` Three.js 3D Map, **zero console errors**, and verify navigating back to `/` releases GPU VRAM (`active_gpu_owner === null`).
  3. Capture & visually inspect screenshots of **Datasets**, **Job Detail / `e6` Compare**, and **6DOF Viewer (with route line + debug ring)** using `read_file` to verify professional polish, layout alignment, contrast, and HUD legibility!
  4. Stop daemons cleanly and run full Tier-1 regression checks (`tsc --noEmit`, `npm run build`, `npx vitest run`, backend `pytest`, `scripts\check_env.ps1`).

#### Sub-Phase M8.P6.3 — Documentation & Closeout
* **Agenda:**
  1. `[NEW]` `docs/archive/milestones/M8_REPORT.md` — full 5-layer evidence, exact metrics, screenshot inspection findings, honest notes, and M9 handoff.
  2. `[MODIFY]` `README.md` — mark `M8 ✅`, add frontend launch snippet alongside `d2m-api.exe serve`.
  3. Commit & push to `origin/devohad` and present the Tier-3 approval gate.

---

## 4. 5-Layer Testing Strategy

| Layer | Test / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit & Component** | `npx vitest run` (API, `CompareE6Panel`, `PlaybackDock`, `DatasetsPage`) | Validation, WS state reducer, exact UI delta rendering, playback controls | **100% pass** |
| **L2 — Math & Geometry** | `npx vitest run src/viewer/__tests__/cameraMath.test.ts` | `det(R)=+1`, shortest-arc SLERP, reverse/speed playback, projection, NaN safety | Zero tolerance failures |
| **L3 — CUDA/VRAM & Mutex** | Live backend + viewer unmount & `409` fallback check | Live viewer `< 3,500 MB`, `POST /release` clears `active_gpu_owner`, graceful `409` fallback | Zero VRAM leak, zero crash |
| **L4 — Real `.OSV` & Scene E2E** | Live browser against `d2m-api.exe serve` + Vite (`run-m6_slice_30s`) | Full journey: datasets → inspect → `e6` compare → 6DOF viewer → route line → reverse/speed → foveated toggle | **Zero console errors**, visually verified |
| **L5 — Build & Regression** | `tsc --noEmit` + `npm run build` + backend `pytest` + `check_env.ps1` | Clean production bundle, verbatim `e6` parity, zero M0–M7 regression | Exit `0`, `135+` backend tests green, `OVERALL : PASS` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
1. `Set-Location "DroneToMap(360MoreBetter)\frontend"; npx tsc --noEmit; npm run build; npx vitest run`
2. `Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v`
3. `Set-Location "DroneToMap(360MoreBetter)"; .\scripts\check_env.ps1` (`OVERALL : PASS`)

### Tier 2 — Agent Self-Review Checklist
- [ ] **Visual excellence verified via screenshots:** crisp Night Concrete + Safety-Yellow aesthetic, balanced spacing, readable typography, zero overlapping HUD widgets on `1440×900` and `1280×720`.
- [ ] **Smooth animations + accessibility:** `framer-motion` transitions feel crisp and respect `prefers-reduced-motion`.
- [ ] **Camera opens strictly on the drone flight path** (`t = t_start`, never `(0,0,0)`).
- [ ] **All locked user features present & working:** free 6DOF flight, exact 3D route line, forward/backward/pause/`0.25×–4×` playback, FPV/Chase/Overview, live foveated toggle `F` & FPS/VRAM HUD, `.OSV` streamed upload, `e6` comparison.
- [ ] **Guaranteed GPU VRAM release** when leaving `/viewer/:jobId` and clean `409 Conflict` fallback to `FlightMap3D`.
- [ ] **Zero backend regressions** (`135+` pytest passing, `OVERALL : PASS`).

### Tier 3 — Human / Lead Approval Gate (Before Starting M9)
Launch backend + frontend locally and present `http://localhost:5173` + `docs/archive/milestones/M8_REPORT.md` to the user to confirm:
1. Visual quality, animations, and ease of use meet expectations.
2. Live 6DOF viewer flight, route line, forward/reverse/speed follow camera, and foveated toggle all feel smooth and responsive.
3. Explicit green light to plan **M9 (Full 3-`.OSV` Multi-Clip Validation, Regression Suite & One-Click Launcher)**.

---

## 6. Agent Execution Instructions

1. **Execute strictly in phase order:** `M8.P1 → M8.P2 → M8.P3 → M8.P4 → M8.P5 → M8.P6`.
2. **Commit & push to `origin/devohad` after every completed & verified phase** (never commit `frontend/node_modules/` or `frontend/dist/`).
3. **Never modify `../drone360-gaussian-splatting/`, `../data/`, or frozen `docs/api/openapi.json`.**
4. **Always use Vite's `/api` proxy (HTTP + WS)** so local development works seamlessly without hardcoding machine-specific hostnames.
5. **Keep viewer UX buttery:** always enforce 1-in-flight WebSocket frame backpressure and clean up `ImageBitmap` objects (`bitmap.close()`) after canvas draw to avoid browser GPU/RAM leaks.
6. **STOP & ESCALATE** if any verification fails twice, a Windows non-ASCII path breaks Vite/esbuild, or any M0–M7 backend test regresses.

---

## 7. Quantitative Exit Gates (Pass / Fail Checklist)

- [ ] `npx tsc --noEmit`, `npm run build`, and `npx vitest run` all pass with **zero errors**.
- [ ] Complete user journey works end-to-end against real `d2m-api.exe serve` with **zero console errors**.
- [ ] `CompareE6Panel` matches `GET /api/jobs/{id}/compare/e6` verbatim.
- [ ] Viewer opens on flight path, projects exact 3D route line, supports forward/reverse/pause/`0.25×–4×` playback, FPV/Chase/Overview/Free flight, and live foveated mode toggle (`OFF` / `BALANCED` / `AGGRESSIVE`).
- [ ] Viewer GPU VRAM stays `< 3,500 MB` and releases cleanly on unmount (`active_gpu_owner === null`).
- [ ] Screenshots visually inspected and archived/noted in `docs/archive/milestones/M8_REPORT.md`.
- [ ] Full backend `pytest -v` (`135+` green) and `scripts\check_env.ps1` (`OVERALL : PASS`).

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| Vite/esbuild/Tailwind fails due to Hebrew characters or parentheses in workspace path | Run check immediately in `M8.P1.1`; escalate before building workarounds if native binary fails to resolve path. |
| Rapid mouse dragging lags the WS foveated canvas | Ensure strict 1-in-flight frame coalescing + `bitmap.close()` + optional lower drag preview resolution (`720p` while moving, sharp settle when idle). |
| `409 Conflict` occurs while user tries to open viewer during training | Auto-switch cleanly to `FlightMap3D` (Three.js WebGL2 route orbit) with a friendly amber badge and retry button. |
| `lucide-react` / `framer-motion` / `tailwindcss v4` peer dep conflict with React 19 | Inspect exact npm error and pick compatible pinned minor version cleanly without downgrading React carelessly. |
| Browser console reports CORS or WS upgrade errors | Verify Vite proxy `ws: true` configuration and backend `D2M_CORS_ORIGINS`. |
