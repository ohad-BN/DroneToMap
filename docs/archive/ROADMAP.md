# Master Product Roadmap — `DroneToMap(360MoreBetter)` (0 to Complete Product)

> **Audience:** AI planning/coding agents and developers executing this project milestone by milestone.  
> **Rule:** Never build across multiple milestones blindly. Plan **one milestone at a time** into **Phases → Sub-Phases → Execution Agenda → 5-Layer Tests → Exit Gates** using `docs/archive/MILESTONE_PLAYBOOK.md` and `.agents/skills/milestone-planner/SKILL.md`.  
> **Hardware Anchor:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,188 MiB` VRAM, driver `621.47`), Windows PowerShell 5.1. Peak VRAM budget for every GPU stage: **`< 7,200 MB`**.  
> **Legacy Baseline (`../drone360-gaussian-splatting/` `e6` garage reference):** 62–66 min SfM (160 frames) / 4.6 h + 78 min BA (360 frames), **27.56 dB** on-path PSNR, **~19 dB** off-path (1–4 m), **0.13 m** path closure (`e10` naive telemetry = `-2.84 dB`, `1.90 m` closure; `e14` GLOMAP+rig = `-3.47 dB`, `1.30 m` closure).

---

## 1. Product Vision & End-to-End Architecture

A complete local-first spatial reconstruction product taking raw **DJI `.OSV` 360° drone video** (zero manual DJI Studio export) and delivering an interactive **6DOF Gaussian Splatting** environment significantly faster and sharper than `drone360-gaussian-splatting`:

* **Standalone Bypass CLI (`osv-extract`):** Reads dual-fisheye HEVC + unencrypted `dvtm_AVATA360` protobuf telemetry (~4 kHz IMU quaternions) directly from `.OSV`.
* **CUDA Core Engine:** Pre-trained `fp16` depth priors, `(0,0) → (1,0)` parallax warping, IMU-seeded joint pose & dual-fisheye calibration, native fisheye/tangent-plane temporal 3DGS (`gsplat`), two-tier blindspot handling, and foveated ("tunnel vision") CUDA rendering.
* **Backend Service:** FastAPI REST + WebSocket/SSE orchestrator with a single-GPU VRAM-locked job queue, resumable stage checkpoints, and artifact/telemetry streaming.
* **Frontend Web App:** Vite + React + TypeScript dashboard + full-screen interactive 6DOF viewer with flight-path playback, chase/overview modes, foveation A/B toggle, and live baseline comparison HUD.

---

## 2. Dependency Graph & Parallel Tracks

```mermaid
flowchart TD
    M0["M0: Workspace, CUDA Env & Benchmark Harness (PASS)"] --> M1["M1: Standalone DJI Studio Bypass (PASS)"]
    M1 --> M2["M2: Depth Priors & Parallax Warping (PASS)"]
    M1 --> M3["M3: IMU-Seeded Joint Pose & Calib (PASS)"]
    M2 --> M3
    M2 --> M4["M4: Temporal 3DGS Engine (PASS)"]
    M3 --> M4
    M4 --> M5["M5: Two-Tier Blindspot Engine (PASS)"]
    M4 --> M6["M6: CUDA Foveated Renderer (PASS)"]
    M1 --> M7["M7: Backend Service & Job Orchestrator (PASS)"]
    M5 --> M7
    M6 --> M7
    M7 --> M8["M8: Frontend Web App & 6DOF Viewer (PASS)"]
    M3 --> M9["M9: Dual-Lens Rig Engine v2 & GPU Saturation (PASS w/ caveats)"]
    M4 --> M9
    M6 --> M9
    M8 --> M9
    M9 --> M10["M10: API/UI v2, Auto-Tuning & Non-Degrading M5 (PASS w/ caveats)"]
    M5 --> M10
    M8 --> M10
    M10 --> M10_5["M10.5: Smart Ultra+ Chunked 3DGS & Class Hero Demo (PASS)"]
    M10_5 --> M11["M11: E2E Validation, Regression Suite & Release (PASS)"]
```

**Parallelizable opportunities (once interfaces are frozen):**
* **Track A (Core Reconstruction):** `M0 → M1 → M2 → M3 → M4 → M5 → M6 → M9`
* **Track B (API & UI Shell):** After `M1` freezes `manifest.json` and `benchmark.json` schemas, agents can build mock-backed `M7` API scaffolding and `M8` dashboard/viewer shells in parallel with `M4–M6`, then swap mock artifacts for live CUDA outputs (`M10`).

---

## 3. Milestone Index

| ID | Milestone | Status | Track | Primary Deliverable | Key Exit Gate |
|---|---|---|---|---|---|
| **M0** | Workspace, CUDA Env & Benchmark Harness | **PASS** | Foundation | Reproducible env + `osv_slice` + `benchmark.py` | CUDA smoke pass + `e6` comparator green |
| **M1** | Standalone DJI Studio Bypass (`osv-extract`) | **PASS** | Ingestion / CLI | Dual-fisheye demux + ~4 kHz IMU parser + Gyro Veto | Zero DJI Studio; verified `.OSV` extraction |
| **M2** | Depth Priors & `(0,0)→(1,0)` Warping Engine | **PASS** | Core Math | `Depth Anything V2` `fp16` + parallax warp + masks | Clean unprojection/reprojection + `< 2.5 GB` VRAM |
| **M3** | IMU-Seeded Joint Pose & Calibration Solver | **PASS** | Core Geometry | Joint pose + soft height + dual-fisheye extrinsics | Closure `< 0.25 m`, rot err `< 0.2°`, fast vs COLMAP |
| **M4** | Native Temporal 3DGS Engine (`gsplat`) | **PASS** | Core CUDA | Fisheye/cubemap 3DGS + Q1–Q5 upgrades | `< 7.2 GB` VRAM, `.splat`/`.ply` export |
| **M5** | Two-Tier Blindspot & Off-Path Engine | **PASS** | Quality | `VisDom` + depth/normal reg + optional `Difix3D+` | Beats `~19 dB` off-path baseline, fewer floaters |
| **M6** | CUDA Foveated ("Tunnel Vision") Renderer | **PASS** | Performance | Eccentricity-adaptive SH/tile CUDA renderer + toggle | **60–120+ FPS** foveated ON vs OFF speedup |
| **M7** | Backend Service & GPU Job Orchestrator | **PASS** | Backend | FastAPI + WS/SSE + VRAM-locked resumable queue | Full CLI pipeline driven via REST/WS reliably |
| **M8** | Frontend Web App & Interactive 6DOF Viewer | **PASS** | Frontend | Vite+React+TS dashboard + 6DOF viewer + HUD | Smooth E2E UI flow + foveation/compare toggles |
| **M9** | **Unstitched Dual-Lens Rig Engine v2 & GPU Saturation** | **PASS w/ caveats** | Core Quality & Speed | `docs/archive/milestones/M9_REPORT.md` (10 single-lens `1024px` crops + drone mask + 4-term Rig-BA + RAM cache) | **`91–93%` GPU**, `0.255–0.318 px` Sampson, `20m` (120 s), `240 FPS` @ 1080p (`23.35 dB` exp) |
| **M10** | Pipeline API/UI v2, Auto-Tuning & Non-Degrading M5 | **PASS w/ caveats** | Integration | `docs/archive/milestones/M10_REPORT.md` (`quick`/`standard`/`ultra` + exposure anchor + non-degrading M5 + UI v2) | `Quick 768` **`1.10 GB` / `9m 52s`**, `Ultra` **`21.45/23.52 dB`**, roof floater gone, **`209.4 FPS`** @ 1080p |
| **M10.5** | **Smart `Ultra+` Chunked 3DGS & 25 s Class Hero Demo** | **PASS** | Core Quality & Demo | `docs/archive/milestones/M10_5_REPORT.md` (`m10_5_hero_0006_25s`, `986k` GS @ `1536px`) | `kf=588` **`25.07/25.24 dB`**, overall **`23.92/26.36 dB`** (`SSIM 0.864`), **`338.8 FPS`** @ 1080p |
| **M11** | E2E Validation, Benchmarks & Release | **PASS** | Release | `docs/archive/milestones/M11_REPORT.md` + `docs/archive/FINAL_BENCHMARK_REPORT.md` + `scripts/launch_app.ps1` | All 3 `.OSV` validated (`<=3.45 GB` VRAM), `175/175` pytest, `0`-error E2E, launcher verified |

---

## 4. Detailed Milestone Specifications (`M0`–`M11`)

---

### M0 — Workspace, CUDA Environment & Benchmark Harness

* **Goal:** Establish a clean, reproducible Windows CUDA development environment on the RTX 4070 (8 GB VRAM), safe ASCII cache/build routing (around the Hebrew workspace path), deterministic short `.OSV` test slices, and the standardized `benchmark.json` comparison harness against `drone360` `e6`.
* **Depends On:** None (starting point).
* **Required Docs & Skills:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/BASELINE_DIAGNOSIS.md`, `.agents/skills/foveated-cuda-and-benchmarking/SKILL.md`.
* **Target Components:** Environment setup scripts (`scripts/`), project package skeleton (`src/d2m/`), `tests/`, benchmark harness.

#### Deliverables & Interface Contracts
* Clean repository layout (`src/d2m/{cli,osv,depth,pose,gs,blindspots,foveated,api,bench}/`, `tests/`, `frontend/`, `docs/archive/milestones/`).
* Configurable ASCII cache root (e.g., `D2M_CACHE_DIR=C:\d2m_cache`) to prevent Windows C++/CUDA/FFmpeg failures on non-ASCII characters (`קורסים/מונחה עצמים`).
* Verified Python + PyTorch (CUDA 12.x) + `gsplat` (checked for opacity-reset bugfix `&` vs `and` if `1.5.3`) + `ffmpeg` / `ffprobe` + `pytest` environment.
* `benchmark.py` defining canonical **`benchmark.json`** schema:
  `run_id`, `dataset`, `frame_count`, `stage_times_s` (`demux`, `depth`, `pose`, `opt`, `blindspots`, `export`), `psnr_onpath`, `ssim_onpath`, `lpips_onpath`, `psnr_offpath_1_4m`, `path_closure_horiz_m`, `path_closure_vert_m`, `gaussian_count`, `peak_vram_mb`, `fps_median`, `fps_p1`, `foveated_enabled`, `deltas_vs_e6`.
* `e6` legacy reference baseline JSON fixture copied from verified `drone360` numbers.

#### Suggested Phase Breakdown
1. **Phase 0.1 — Repo Skeleton & Config Management:** Create package structure, `pyproject.toml`, `.gitignore`, env config (`D2M_CACHE_DIR`), logging helpers.
2. **Phase 0.2 — Windows CUDA & Dependency Verification:** Install/verify PyTorch CUDA, `gsplat`, FFmpeg, OpenCV/PyAV, `pytest`; write `scripts/check_env.ps1` / `d2m.check_env`.
3. **Phase 0.3 — Benchmark Schema & `e6` Comparator:** Implement `benchmark.json` dataclass/validator, VRAM telemetry helper (`torch.cuda.max_memory_allocated()`), and CLI delta printer vs `e6`.
4. **Phase 0.4 — Real `.OSV` Probe & Slice Fixture Spec:** Inspect stream metadata (`ffprobe`) on all three `data/*.OSV` files (`6.02–8.59 GB`) and document the exact deterministic test slice parameters (15–30 s) for M1–M9.

#### Required Tests & Verification
* **Unit:** `benchmark.json` schema validation & delta calculation against `e6`.
* **Math:** N/A (placeholder smoke test for `numpy`/`scipy` rotation conventions).
* **CUDA/VRAM:** `gsplat` forward/backward rasterization micro-test on RTX 4070; confirm opacity-reset patch check passes; confirm `< 1 GB` idle/micro-test VRAM.
* **Integration:** `ffprobe` reads stream list of `data/DJI_20261125163318_0005_D.OSV` via ASCII path or safely quoted path.
* **Baseline Regression:** Comparator prints `e6` reference table (`62–66 min`, `27.56 dB`, `0.13 m`) cleanly.

#### Quantitative Exit Gates
* `check_env` exits `0` with CUDA device `NVIDIA GeForce RTX 4070 Laptop GPU` confirmed.
* `gsplat` CUDA extension executes forward + backward pass cleanly.
* All 3 `.OSV` files probed and their dual-video/metadata stream indices recorded in `M0_REPORT.md`.
* `pytest` passes 100%; `benchmark.json` comparator produces a valid markdown/JSON diff.

#### Known Pitfalls & Guardrails
* PowerShell 5.1 syntax only (no `&&`/`||`, no POSIX `grep`/`head`/`rm -rf`).
* Hebrew characters in workspace path break some native C++/CUDA wheels & FFmpeg filters — always support `D2M_CACHE_DIR`.
* Never touch or attempt to decrypt `.DAT` files.

---

### M1 — Standalone DJI Studio Bypass Program (`osv-extract`)

* **Goal:** Build a small, fast, self-contained **CLI + reusable Python library** that ingests raw DJI `.OSV` files directly, demuxes both raw fisheye HEVC video streams without stitching, decodes unencrypted `dvtm_AVATA360` protobuf telemetry (~4 kHz IMU quaternions), applies **Gyro Veto** blur rejection, performs **adaptive baseline/angle keyframing**, and outputs a clean `manifest.json` + preview/inspection report — **completely bypassing DJI Studio**.
* **Depends On:** M0.
* **Required Docs & Skills:** `docs/archive/BASELINE_DIAGNOSIS.md`, `docs/archive/PROJECT_BRIEF.md`, `.agents/skills/osv-ingestion-and-telemetry/SKILL.md`.
* **Target Components:** Standalone CLI (`osv-extract`), library (`src/d2m/osv/`), unit/integration tests.

#### Deliverables & Interface Contracts
* **CLI Commands:**
  * `osv-extract inspect <input.OSV>` — fast metadata/stream/telemetry summary (streams, duration, fps, GPS presence, height drift warning, IMU sample rate).
  * `osv-extract extract <input.OSV> --out <dir> [--start S --end S] [--gyro-thresh DEG_S] [--min-baseline M --min-angle DEG]` — writes:
    * `front/frame_XXXXXX.png|jpg` and `rear/frame_XXXXXX.png|jpg` (raw unstitched fisheye)
    * `telemetry.csv` / `telemetry.parquet` (per-frame ENU position, velocity, attitude, altitude, ISO, device timestamp `[µs]`)
    * `imu_highrate.npz` (`~134` orientation quaternions/frame ≈ 4 kHz, timestamps, angular velocity $\omega$)
    * `manifest.json` (canonical contract consumed by M2–M8: frame indices, timestamps, front/rear paths, gyro blur score, kept/vetoed flags, ENU coordinate metadata, lens calibration metadata if present, height-drift flag)
    * `inspection_report.md` + diagnostic plots (path XY, height profile, angular velocity histogram showing Gyro Veto threshold).
* Support multi-file `.OSV` sequences on one continuous timeline (flights split ~4 GB per file by DJI).
* Reusable protobuf parser adapted from `../drone360-gaussian-splatting/src/drone360/telemetry.py` (fields `3.1.1`, `3.1.2`, `3.2.3.1`, `3.2.11.1`, `3.4.14.2.1-3`, `3.4.14.3.1-3`, `3.4.14.4.1-4`, `3.3.2.1.3.1-4`).

#### Suggested Phase Breakdown
1. **Phase 1.1 — Dual-Stream `.OSV` Demuxer:** Demux front & rear HEVC tracks via FFmpeg/PyAV with start/end slicing support and zero re-stitching.
2. **Phase 1.2 — Protobuf Telemetry & High-Rate IMU Decoder:** Schema-less parser extracting per-frame fields + `~134` quats/frame (`3.3.2.1.3.1-4`), timestamp sync verification, NEU → right-handed **ENU** conversion.
3. **Phase 1.3 — Gyro Veto & Adaptive Keyframe Selector:** Compute angular velocity magnitude $\omega$ over each frame exposure window; reject motion-blurred frames; select keyframes by displacement/angle thresholds rather than blind fixed `--every S`.
4. **Phase 1.4 — Manifest, CLI, Multi-File Join & Diagnostic Report:** Build `osv-extract` CLI, `manifest.json` contract, diagnostic plots, and standalone packaging documentation.

#### Required Tests & Verification
* **Unit:** Protobuf varint/walker tests on captured binary fixture; NEU→ENU rotation handedness test (`det(R) == +1`, no mirroring); Gyro Veto threshold & adaptive keyframe logic tests.
* **Math:** Quaternion norms `|‖q‖ - 1.0| < 1e-5`; timestamp delta consistency matches stream FPS (~33.37 ms at 29.97 fps); finite-difference angular velocity check against quaternion derivative.
* **CUDA/VRAM:** Confirm ~0 MB VRAM usage (CPU/FFmpeg streaming; safe alongside future backend).
* **Integration:** Run `osv-extract extract` on a **30 s slice** of `DJI_20261125163318_0005_D.OSV`; verify matching frame counts between front, rear, and telemetry entries; inspect extracted sample frames visually to confirm unstitched raw fisheye.
* **Baseline Regression:** Compare extracted telemetry path against `drone360`'s `telemetry.py` output on the same file (must match horizontal positions within float tolerance and preserve height-drift diagnostics).

#### Quantitative Exit Gates
* Standalone CLI runs end-to-end on a 30 s `.OSV` slice with **zero DJI Studio involvement**.
* Frame-to-telemetry sync drift `< 1 frame interval`.
* `det(R_ENU) = +1.0` verified; quaternion norms within `1 ± 1e-5`.
* High-rate IMU stream decoded (~134 samples/frame or documented exact observed rate for these 3 `.OSV` files).
* `manifest.json` schema validated by Pydantic/JSON Schema and frozen for M2/M3/M7.

#### Known Pitfalls & Guardrails
* Verify actual track layout & field numbers inside `DJI_20261125163318_0005_D.OSV`, `0006_D.OSV`, and `0008_D.OSV` — do not assume identical fields across firmware versions without probing.
* Never pin decoded raw 4K frames in RAM for 6–8.6 GB videos; write keyframes directly to disk.
* Document whether intrinsic/extrinsic dual-fisheye lens calibration blocks exist inside the `.OSV` container metadata (as in `OSVplat`) vs. needing initialization in M3.

---

### M2 — Pre-Trained Depth & `(0,0) → (1,0)` Parallax Warping Engine

* **Goal:** Build the frozen `fp16` monocular depth stage (`Depth Anything V2` Small/Base) and a mathematically verified **$(0,0) \to (1,0)$ unprojection, rigid transform, parallax reprojection, and disocclusion mask engine** on native dual-fisheye/spherical rays — answering the professor's core mathematical challenge.
* **Depends On:** M1 (`manifest.json` + extracted keyframes).
* **Required Docs & Skills:** `docs/archive/ARCHITECTURE_SPEC.md`, `docs/archive/BLINDSPOTS_AND_TRAINING.md`, `.agents/skills/temporal-360-gs-and-warping/SKILL.md`.
* **Target Components:** `src/d2m/depth/`, `src/d2m/warp/`, CUDA/PyTorch prototype script, tests.

#### Deliverables & Interface Contracts
* Frozen `Depth Anything V2` runner (`fp16`, CPU→GPU keyframe streaming, explicit unload + `torch.cuda.empty_cache()`).
* Dual-fisheye / spherical ray generator $\vec{v}(u, v)$ ($\|\vec{v}\| = 1$) + inverse projection helpers.
* Metric scale alignment module (aligns relative depth $d_{\text{rel}}$ to metric scale using horizontal IMU/visual displacement — **never** anchored solely on drifting indoor height).
* Warping kernel/module implementing:
  * $X = d \cdot \vec{v}$
  * $X_{\text{new}} = R X + T$, $\vec{v}_{\text{new}} = X_{\text{new}} / \|X_{\text{new}}\|$
  * Forward/backward reprojection, Z-buffer visibility check, **consistency mask** (`|z_proj - d_t| < tau`), and **disocclusion mask** (holes exposed by parallax).
* CLI prototype `d2m-warp` outputting side-by-side warped preview image/video + numerical residual metrics + saved `depth/*.npz` (or compressed `float16` maps) referenced in `manifest.json`.

#### Suggested Phase Breakdown
1. **Phase 2.1 — Frozen Depth Runner (`fp16` Streaming):** Wrap `Depth Anything V2` Small/Base with configurable batch/resolution, timing, VRAM logging, and clean unload.
2. **Phase 2.2 — Fisheye / Spherical Ray & Unprojection Math:** Implement exact unit-ray table $\vec{v}(u,v)$ and projection/unprojection for raw dual-fisheye and unit-sphere tangent coordinates.
3. **Phase 2.3 — Metric Scale Anchor & $(0,0) \to (1,0)$ Rigid Warp:** Implement PyTorch/CUDA warping from frame `t-1` to `t` (and arbitrary user `(Δx, Δy, Δz)` preview offsets) + depth consistency & disocclusion mask computation.
4. **Phase 2.4 — Visual Prototype & Quantitative Residuals:** Generate demo warp renders `(0,0) → (1,0)` and `t-1 → t` photometric/depth residual reports on the M1 30 s `.OSV` slice.

#### Required Tests & Verification
* **Unit:** Round-trip `unproject(project(X))` accuracy; identity warp `(R=I, T=0)` returns exact input image/depth.
* **Math:** Synthetic known-geometry room (plane/box) test: verify exact analytic parallax shift when translating `(0,0,0) → (1,0,0)` and exact disocclusion mask location behind an occluder.
* **CUDA/VRAM:** Log peak VRAM during `Depth Anything V2` `fp16` pass (`target < 2.5 GB`) and verify VRAM drops back near `0` after unload.
* **Integration:** Run end-to-end on M1 30 s `.OSV` keyframes; verify warped `t-1 → t` alignment reduces pixel error vs. unwarped `t-1`.
* **Baseline Regression:** Log depth stage wall time per keyframe into `benchmark.json`.

#### Quantitative Exit Gates
* Synthetic `(0,0) → (1,0)` parallax test passes with `< 0.5 px` reprojection error.
* Identity warp error `< 1e-4` (depth) / visually identical (RGB).
* `Depth Anything V2` peak VRAM `< 2,500 MB` in `fp16`, cleanly freed on exit.
* Real `.OSV` consecutive keyframe warp (`t-1 → t`) produces coherent visual output with explicit disocclusion masks.

#### Known Pitfalls & Guardrails
* `Depth Anything V2` outputs **relative/affine-invariant** depth (inverse depth/disparity); verify exact sign and scale transform before unprojecting $X = d\vec{v}$!
* Do **not** assume pinhole intrinsics for raw ~180°+ fisheye frames; check distortion model carefully.
* Never leave depth model weights resident in VRAM after Stage 2 completes.

---

### M3 — IMU-Seeded Joint Pose & Dual-Fisheye Calibration Solver

* **Goal:** Replace the slow 1–5 hour batch COLMAP incremental mapper with a fast, accurate **IMU-seeded joint pose & dual-fisheye extrinsic calibration solver** that avoids the `-2.84 dB` (`e10`) and `-3.47 dB` (`e14`) regressions caused by naive telemetry or unrefined global poses.
* **Depends On:** M1, M2.
* **Required Docs & Skills:** `docs/archive/BASELINE_DIAGNOSIS.md`, `docs/archive/ARCHITECTURE_SPEC.md`, `.agents/skills/osv-ingestion-and-telemetry/SKILL.md`, `.agents/skills/temporal-360-gs-and-warping/SKILL.md`.
* **Target Components:** `src/d2m/pose/`, calibration utilities, CUDA/PyTorch differentiable optimizer.

#### Deliverables & Interface Contracts
* Pose graph / optimizer minimizing:
  $$\min_{\{R_t, T_t\}, (R_{\text{lr}}, T_{\text{lr}})} \mathcal{L}_{\text{photo/reproj}} + \lambda_d \mathcal{L}_{\text{depth}} + \lambda_R \|\Delta R_t - R_{\text{imu}}\|^2 + \lambda_{xy} \|\Delta T_t^{xy} - T_{\text{imu}}^{xy}\|^2 + \lambda_z \|\Delta T_t^z - T_{\text{imu}}^z\|^2$$
  with **soft indoor height weight** ($\lambda_z \ll \lambda_{xy}, \lambda_R$).
* **Inter-lens dual-fisheye calibration** (`(R_lr, T_lr)` + lens intrinsics refinement, `Seam360GS` / `SC-OmniGS` pattern) eliminating stitching/gap misalignment between front and rear sensors.
* **Lightweight loop-closure constraint** triggered when horizontal IMU position revisits an earlier location (critical for garage/building start-to-end closure).
* Outputs **`poses.json` / `cameras.npz`**: refined SE(3) pose per keyframe, dual-fisheye intrinsics & extrinsics, residual reprojection error (px / deg), loop closures detected, horizontal & vertical closure metrics `[m]`.

#### Suggested Phase Breakdown
1. **Phase 3.1 — IMU Pre-Integration & Initial Pose Trajectory:** Build continuous initial SE(3) poses from M1's ENU positions + ~4 kHz camera-orientation quaternions with height smoothing.
2. **Phase 3.2 — Dual-Fisheye Rig Model & Intrinsics Refinement:** Implement shared optical-rig parameterization (`front` & `rear` lenses linked by `(R_lr, T_lr)`) and differentiable fisheye projection.
3. **Phase 3.3 — Joint Visual + Depth + Soft-Height Optimizer:** Run multi-scale photometric/feature reprojection + depth-consistency refinement over sequential sliding windows (scales linearly with flight length).
4. **Phase 3.4 — Loop Closure & Pose Validation Suite:** Detect revisits (spatial proximity + visual check), close pose graph, evaluate start→end closure and sub-pixel reprojection residuals.

#### Required Tests & Verification
* **Unit:** SE(3) composition, Lie-algebra / quaternion gradient checks, loop-closure detector on synthetic round-trip path.
* **Math:** Recover planted perturbation (`±2°` rotation, `±0.2 m` translation, `±1.5°` inter-lens offset) on synthetic dual-fisheye pair to `< 0.1°` rotation / `< 0.02 m` translation.
* **CUDA/VRAM:** Peak VRAM `< 4.0 GB` on 30 s slice; verify runtime scales linearly (test 30 s vs 60 s).
* **Integration:** Run on M1 30 s `.OSV` slice AND a round-trip indoor clip segment (verify indoor height drift is corrected rather than locked).
* **Baseline Regression:** Compare pose step wall time and path closure against `e6` (`62–66 min`, `0.13 m`), `e10` (`22 min`, `1.90 m`), and `e14` (`7.9 min`, `1.30 m`).

#### Quantitative Exit Gates
* Residual rotation consistency `< 0.2°` (well below `e14`'s damaging `0.4°` ≈ 2 px error).
* Mean reprojection error `< 1.0 px` on keyframes.
* Round-trip path closure `< 0.25 m` horizontally and vertically (beating `e10`'s `1.90 m` and `e14`'s `1.30 m`).
* Projected pose solve time for 160 frames **dramatically faster than 62 min** (target `< 3–8 min`).

#### Known Pitfalls & Guardrails
* Never lock indoor height strictly to telemetry (`1.3–1.4 m` downward step drift!).
* Avoid independent optimization of front and rear frames (they are rigidly bolted together on the drone).
* Sub-pixel pose accuracy is non-negotiable for 3DGS quality — if residual error stays `> 0.3°`, **stop and fix M3** before starting M4!

---

### M4 — Native Dual-Fisheye / Spherical Temporal 3DGS Engine (CUDA / `gsplat`)

* **Goal:** Implement the core CUDA 3D Gaussian Splatting engine operating natively on **raw dual-fisheye / spherical tangent-plane** geometry (zero 8-crop explosion), using **temporal `t-1 → t` Gaussian initialization & incremental densification**, running strictly under **`7.2 GB` peak VRAM**, and exporting `.ply`, compact SH2 `.d3sh`, and `.spz`.
* **Depends On:** M2, M3.
* **Required Docs & Skills:** `docs/archive/ARCHITECTURE_SPEC.md`, `docs/archive/BLINDSPOTS_AND_TRAINING.md`, `.agents/skills/temporal-360-gs-and-warping/SKILL.md`.
* **Target Components:** `src/d2m/gs/`, CUDA rasterizer integration (`gsplat` fisheye / `ODGS` tangent-plane), exporters.

#### Deliverables & Interface Contracts
* Native fisheye / `ODGS` tangent-plane `gsplat` wrapper supporting forward + backward differentiation and joint pose/lens fine-tuning hook (from M3).
* **Temporal Incremental Scheduler:**
  * Seeds keyframe 0 from M2 depth unprojection (not random point cloud!).
  * When adding keyframe `t`, uses M2's disocclusion mask to **reuse consistent `t-1` Gaussians** and spawn new Gaussians only in newly visible / high-error regions.
  * Executes shorter, focused refinement passes instead of blind 30k-iter static optimization.
* **Memory-safe CPU/NVMe image streamer** (eliminates legacy `pin_memory` OOM on 5,000+ images).
* **Opacity-reset verification guard** (explicitly checks reset step fires; logs Gaussian count before/after).
* **Exporters:** Standard `splat.ply`, compact quantized SH degree-2 `scene.d3sh`, optional `.spz`, plus flight-path metadata JSON for viewers.

#### Suggested Phase Breakdown
1. **Phase 4.1 — Native Dual-Fisheye / Tangent-Plane Rasterizer Adapter:** Wrap `gsplat` fisheye / spherical projection with forward/backward tests and verify SH degree 0–3 handling.
2. **Phase 4.2 — Depth-Seeded Initialization & Temporal `t-1 → t` Loop:** Connect M2 depth unprojection & disocclusion masks to seed and incrementally grow Gaussians per keyframe.
3. **Phase 4.3 — Streaming DataLoader, Pruning & VRAM Guardrails:** Implement bounded-RAM CPU→GPU batching, opacity-reset guard, adaptive Gaussian count cap, and optional joint pose refinement hook.
4. **Phase 4.4 — Evaluation Runner & Compact Exporters:** Held-out PSNR/SSIM/LPIPS evaluator, `.ply` / `.d3sh` / `.spz` writers, `benchmark.json` emitter.

#### Required Tests & Verification
* **Unit:** Exporter round-trip (`.ply` / `.d3sh` load cleanly with matching Gaussian count & SH); opacity-reset firing assertion test.
* **Math:** Gradient check of custom camera projection wrapper (finite diff vs autograd); verify no NaN/Inf covariances or opacities.
* **CUDA/VRAM:** Stress test on streaming 200+ dual-fisheye frames; confirm **`torch.cuda.max_memory_allocated() < 7,200 MB`** and flat VRAM slope over time (no leaks).
* **Integration:** End-to-end `M1→M2→M3→M4` run on 30 s `.OSV` slice with held-out evaluation split (`10%`).
* **Baseline Regression:** Compare on-path PSNR/SSIM/LPIPS, total time, and Gaussian count vs `drone360` `e6` (`27.56 dB / 0.909 / 0.274`).

#### Quantitative Exit Gates
* Zero 8-crop pinhole conversion anywhere in the training path.
* Peak VRAM strictly **`< 7,200 MB`** on RTX 4070 Laptop GPU.
* Opacity reset verified to execute (logged before/after counts).
* On-path PSNR **matches or exceeds** comparable `drone360` baseline slice with **dramatically shorter total time** (no `-2.6 dB` regression).
* Exported `.d3sh` / `.ply` opens cleanly in a viewer.

#### Known Pitfalls & Guardrails
* Check installed `gsplat` version for the `strategy/default.py` `&` vs `and` opacity-reset bug discovered in `drone360`.
* Beware polar stretching if experimenting with equirectangular projection — prefer raw dual-fisheye (`Seam360GS` / `gsplat` fisheye) or `ODGS` tangent-plane.
* Watch for unbounded Gaussian growth inside close indoor scenes; tune densification threshold + pruning cap early.

---

### M5 — Two-Tier Blindspot & Off-Path Quality Engine

* **Goal:** Solve off-path floaters and unseen blindspots (`~19 dB` weakness of `drone360`) without slow diffusion-inside-training: **Tier 1** always-on geometric/temporal constraints + **Tier 2** optional decoupled `Difix3D+`-style Render → Repair → Retrain loop.
* **Depends On:** M4.
* **Required Docs & Skills:** `docs/archive/BLINDSPOTS_AND_TRAINING.md`, `.agents/skills/temporal-360-gs-and-warping/SKILL.md`.
* **Target Components:** `src/d2m/blindspots/`, regularization losses, optional repair runner.

#### Deliverables & Interface Contracts
* **Tier 1 (Always-on, zero diffusion):**
  * Multi-frame visibility tracking (`VisDom` pattern): count distinct training views observing each Gaussian; prune/block growth where `views < K` (configurable, default `K = 2`).
  * Depth & surface-normal smoothness regularization (`360-GS` / `PanoGS` pattern) anchoring flat indoor walls/floors/ceilings.
  * Optional dynamic-object / drone-body masking hook (reusing concept of `drone360.masks`).
* **Tier 2 (Optional, decoupled CLI flag `--repair-blindspots`):**
  * Identifies worst off-path virtual views (low accumulated opacity / large unseen mask).
  * Unloads 3DGS optimizer state → runs frozen single-step enhancer (`Difix3D+` style or depth-guided inpainting) in `fp16` at **batch size 1** → unloads enhancer → runs brief low-weight fine-tuning pass on repaired views.
* Off-path distance evaluation report (mirrors `drone360`'s `offpath.py` metric: PSNR at `0–1 m`, `1–2 m`, `2–4 m`, `4+ m` from flight path).

#### Suggested Phase Breakdown
1. **Phase 5.1 — `VisDom` Visibility Counter & Floater Pruning:** Add multi-view visibility accumulator and hard spatial culling during M4 optimization.
2. **Phase 5.2 — Depth & Normal Smoothness Regularizers:** Integrate M2 depth/normal priors into loss function with tunable weights (preventing over-smoothing fine edges).
3. **Phase 5.3 — Off-Path Blindspot Detector:** Generate virtual off-path camera probes + opacity/disocclusion hole masks ranking the worst regions.
4. **Phase 5.4 — Optional Tier-2 Decoupled Repair Loop:** Implement VRAM-isolated `Render → Repair (fp16, bs=1) → Retrain` script with strict before/after A/B toggle.

#### Required Tests & Verification
* **Unit:** Visibility counter correctness on synthetic occluded point; hole-mask detection threshold test.
* **Math:** Verify depth/normal regularizer decreases planar surface roughness on synthetic wall without shifting plane offset.
* **CUDA/VRAM:** Verify Tier 1 adds `< 500 MB` overhead; Tier 2 unloads 3DGS before loading repair model and peaks `< 7,200 MB` (`batch_size=1`, `fp16`).
* **Integration:** Run A/B test on same `.OSV` scene: `(M4 base)` vs `(M4 + Tier 1)` vs `(M4 + Tier 1 + Tier 2)`.
* **Baseline Regression:** Compare off-path PSNR (1–4 m) vs `drone360` `~19 dB` + side-by-side rendered PNGs of worst off-path angles.

#### Quantitative Exit Gates
* Tier 1 demonstrably reduces weak/floater Gaussian count and improves or preserves on-path PSNR (`drop < 0.2 dB`) while improving off-path PSNR/SSIM.
* Tier 2 runs cleanly within `7.2 GB` VRAM and never corrupts observed on-path geometry.
* Off-path visual comparison images archived in `M5_REPORT.md`.

#### Known Pitfalls & Guardrails
* Never run diffusion inside every 3DGS step (will OOM 8 GB VRAM and destabilize geometry).
* Keep Tier 2 strictly opt-in and low-weight so hallucinated pixels never override real captured footage.

---

### M6 — CUDA Foveated ("Tunnel Vision") Renderer

* **Goal:** Build the real-time **eccentricity-based foveated ("tunnel vision") CUDA renderer** inspired by `VRSplat` (72+ FPS) and `VR-HTGS` (120+ Hz), delivering sharp central-viewport quality and major FPS gains on the RTX 4070 with an instant A/B toggle (`foveated: on/off`).
* **Depends On:** M4 (and tested with M5 outputs).
* **Required Docs & Skills:** `docs/archive/ARCHITECTURE_SPEC.md`, `.agents/skills/foveated-cuda-and-benchmarking/SKILL.md`.
* **Target Components:** `src/d2m/foveated/`, CUDA kernel / `gsplat` extension or optimized render server, benchmark script.

#### Deliverables & Interface Contracts
* Eccentricity computation $\theta$ from active camera look direction $(\text{yaw}_0, \text{pitch}_0)$ per tile/Gaussian:
  * **Foveal zone ($\theta \le \theta_f$):** Full resolution, full SH degree (SH2/SH3), strict view-consistent depth sorting (`StopThePop`-style).
  * **Transition ring ($\theta_f < \theta \le \theta_p$):** Smooth blending to prevent visible seam/ring artifacts.
  * **Peripheral zone ($\theta > \theta_p$):** Coarser tile resolution / downsampled pass, SH0 base color only, aggressive culling of sub-pixel/low-opacity Gaussians.
* Configurable fovea angles, quality tiers (`off`, `balanced`, `aggressive`), and **zero-restart live toggle**.
* Frame-time streaming/benchmark harness reporting **median FPS, 1%-low FPS, frame time ms, foveal PSNR vs full render**.

#### Suggested Phase Breakdown
1. **Phase 6.1 — Full-Scene Baseline CUDA Renderer & Profiler:** Measure baseline render time breakdown (sort, SH eval, rasterize) on RTX 4070 across realistic Gaussian counts.
2. **Phase 6.2 — Eccentricity Classification & Dual/Heterogeneous Tile Dispatch:** Partition tiles/Gaussians into foveal vs peripheral zones with smooth boundary blending.
3. **Phase 6.3 — SH0 Peripheral Pruning & View-Consistent Sorting:** Skip high-degree SH evaluation & cull tiny splats outside the fovea; stabilize sorting to eliminate popping during camera rotation.
4. **Phase 6.4 — A/B Benchmark & Live Frame Output Interface:** Export clean Python/IPC frame-rendering interface for M7/M8 and generate ON-vs-OFF FPS + foveal-sharpness report.

#### Required Tests & Verification
* **Unit:** Eccentricity angle computation and zone assignment boundaries (no NaN at antipode $\theta = \pi$).
* **Math:** Inside foveal cone ($\theta < \theta_f$), PSNR against full-quality render **`> 38–40 dB`** (virtually indistinguishable).
* **CUDA/VRAM:** Peak VRAM `< 3.5 GB` during rendering on large models; zero CUDA illegal-memory-access errors under `CUDA_LAUNCH_BLOCKING=1`.
* **Integration:** Automated camera fly-through script recording median FPS, 1%-low FPS, and frame-time variance with `foveated=OFF` vs `balanced` vs `aggressive`.
* **Baseline Regression:** Confirm clear speedup vs non-foveated rendering and smooth real-time playback (`≥ 60 FPS`).

#### Quantitative Exit Gates
* Foveated mode achieves **significant FPS speedup** over non-foveated render (target **≥ 1.5–2.5×** faster, reaching **60–120+ FPS** depending on model size & resolution).
* Foveal center matches full render visually with no distracting boundary popping during rotation.
* Instant `ON/OFF` toggle works without crash or memory leak.

#### Known Pitfalls & Guardrails
* Avoid hard binary fovea ring boundaries — always blend smoothly or feather tile density.
* On high-resolution displays, ensure CPU-side frame transfer/encoding overhead doesn't mask the CUDA kernel speedup in benchmarks (time GPU kernel separately from display/network!).

---

### M7 — Backend Service & GPU Job Orchestrator

* **Goal:** Wrap the entire `M1–M6` pipeline behind a robust **FastAPI REST + WebSocket/SSE backend service** supporting `.OSV` inspection, resumable single-GPU VRAM-locked job execution, live progress/VRAM/FPS telemetry streaming, and artifact/comparison serving for the frontend.
* **Depends On:** M1 (for initial API contract/mock scaffolding); M5 + M6 (for full live execution).
* **Required Docs & Skills:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/MILESTONE_PLAYBOOK.md`.
* **Target Components:** `src/d2m/api/` (FastAPI app, job manager, worker runner, schemas), `tests/api/`.

#### Deliverables & Interface Contracts
* **REST Endpoints (OpenAPI documented):**
  * `GET /api/health` — GPU info, free VRAM, CUDA status, `D2M_CACHE_DIR` status.
  * `GET /api/datasets` — lists available `.OSV` files in `data/` & uploaded clips.
  * `POST /api/osv/inspect` — runs M1 `inspect` (returns stream info, GPS flag, IMU rate, duration, height-drift notice).
  * `POST /api/jobs` — creates a pipeline run (clip, slice range, stage toggles: `repair_blindspots`, `downscale`, `gyro_thresh`, `foveated_default`).
  * `GET /api/jobs` & `GET /api/jobs/{id}` — status, stage checkpoints, `manifest.json`, `benchmark.json`, `deltas_vs_e6`.
  * `POST /api/jobs/{id}/resume` & `POST /api/jobs/{id}/cancel` — safe cancellation + resume from last completed stage checkpoint.
  * `GET /api/jobs/{id}/artifacts/{name}` — serves `.ply`, `.d3sh`, `.spz`, flight path JSON, diagnostic plots, rendered previews.
  * `GET /api/jobs/{id}/compare/e6` — returns structured A/B metrics table against legacy `drone360` `e6`.
* **WebSocket / SSE Endpoint:** `WS /api/jobs/{id}/stream` — pushes live stage transitions, iteration/progress %, ETA, log tail, peak/current VRAM `[MB]`.
* **Optional Live CUDA Stream Endpoint (for M6 foveated viewport):** `WS /api/viewer/{id}/render` (accepts camera pose + `foveated` toggle, streams JPEG/WebP frames or metadata if user chooses server-side CUDA foveation mode alongside client-side WebGL2 viewer).
* **Single-GPU Mutex / Worker Queue:** Guarantees **at most one GPU job** executes at a time (prevents 8 GB VRAM collisions) and cleans CUDA cache between stages.

#### Suggested Phase Breakdown
1. **Phase 7.1 — OpenAPI Contracts, Settings & Mock Adapter:** Freeze Pydantic schemas, FastAPI skeleton, CORS config, health & dataset listing endpoints, plus mock runner so M8 can develop in parallel.
2. **Phase 7.2 — Single-GPU Job Queue & Resumable Checkpoints:** Persistent job store (JSON/SQLite), subprocess/worker isolation so crashed CUDA runs free VRAM cleanly, cancel/resume support.
3. **Phase 7.3 — Live WebSocket/SSE Telemetry & Artifact Server:** Real-time progress parser, VRAM polling, static/range-header serving for large `.ply`/`.d3sh` files.
4. **Phase 7.4 — Full Pipeline Wiring (M1–M6) & Security Hygiene:** Wire real CLI/Python stages, path-traversal guards, upload size/extension validation.

#### Required Tests & Verification
* **Unit:** Pydantic schema validation, path-traversal rejection, job state-machine transitions (`queued → running → failed → resumed → completed`).
* **Math:** N/A (verify JSON numeric precision & no `NaN`/`Infinity` serialization failures in `benchmark.json`).
* **CUDA/VRAM:** Verify launching 2 concurrent jobs queues the second cleanly without VRAM overlap; verify cancel kills child worker and releases GPU memory.
* **Integration:** Drive a complete 30 s `.OSV` job through `POST /api/jobs → WS stream → GET artifacts → GET compare/e6` via FastAPI `TestClient` / `httpx`.
* **Baseline Regression:** Confirm `/api/jobs/{id}/compare/e6` accurately matches CLI `benchmark.py` output.

#### Quantitative Exit Gates
* OpenAPI spec valid and auto-documented at `/docs`.
* Zero VRAM leakage across sequential/cancelled jobs.
* Resuming a stopped job skips already-completed stages reliably.
* All API integration tests pass cleanly with real `.OSV` slice.

#### Known Pitfalls & Guardrails
* Run heavy PyTorch/CUDA stages in a **separate worker subprocess** per job (never inline in the async FastAPI event loop) — this guarantees reliable cancellation and 100% OS-level VRAM reclamation.
* Guard all file paths strictly against non-ASCII & directory traversal issues.

---

### M8 — Frontend Web Application & Interactive 6DOF Viewer

* **Goal:** Build a polished, responsive **Vite + React + TypeScript** web application connecting to M7's API: a **reconstruction dashboard** (`.OSV` selection, Gyro Veto/telemetry charts, live progress/VRAM, `drone360` comparison) AND a **full-screen interactive 6DOF 3DGS viewer** with flight-path playback, chase/overview modes, foveated rendering toggle, and real-time FPS/VRAM HUD.
* **Depends On:** M7 OpenAPI contract (can start UI shell in parallel after M1/M7.1); full live integration requires M7 + M4/M5/M6 artifacts.
* **Required Docs & Skills:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `.agents/skills/foveated-cuda-and-benchmarking/SKILL.md`. *(Visual design reference: `../drone360-gaussian-splatting/src/drone360/web/viewer.html` dark-concrete `#15171a` + safety-yellow `#f2c230` aesthetic.)*
* **Target Components:** `frontend/` (Vite + React + TypeScript + Three.js / WebGL2 splat viewer or WebSocket CUDA foveated viewport client + charts).

#### Deliverables & Interface Contracts
* **Dashboard Views:**
  * **Home / Datasets:** Browse `data/*.OSV` (size, duration, GPS status, IMU rate, height-drift alert), configure reconstruction params (slice range, Gyro Veto threshold, Tier-2 blindspot repair toggle, downscale).
  * **Live Job Monitor:** WebSocket-connected stage timeline (`M1→M6`), progress bar, live log drawer, real-time VRAM gauge (`0–8188 MB`), Cancel / Resume controls.
  * **Inspection & Benchmark Comparison:** Diagnostic plots (flight path XY, vertical height profile, Gyro Veto histogram) + structured **side-by-side comparison table vs `drone360` `e6`** (time, PSNR on/off-path, closure, Gaussians, VRAM, FPS).
* **Interactive 6DOF Viewer:**
  * Loads exported `.d3sh` / `.ply` / `.spz` in WebGL2 (default client-side mode) **and** supports optional **CUDA Foveated Live Stream** mode (backed by M6/M7).
  * First-person WASD/Q/E + drag-to-look, Shift sprint, `R` reset to flight path (free 6DOF flight inside the photorealistic 3DGS environment).
  * **Exact Drone Route Line & Markers:** toggleable 3D line tracing the exact reconstructed flight trajectory (with `START` / `END` markers and a live drone position/orientation marker synced to playback).
  * **Full Flight-Recording Playback Controls (Exact 3D Follow Camera):** play **forward**, play **backward (reverse)**, **pause/resume** (`Space`), **variable speed** (`0.25×`, `0.5×`, `1×`, `2×`, `4×`), timeline scrubber with timestamp, and camera lock modes: **exact FPV drone-pose follow** (interpolated SE(3) position + SLERP orientation from M3), `Chase view (C)`, and `Top-down Overview (O)`.
  * `Walls/collision` toggle (when available).
  * **Foveated ("Tunnel Vision") toggle (`F`)** with visual mode indicator + live **FPS / frame-time / Gaussian count / VRAM HUD**.
  * Standalone single-file HTML export button or link (matching legacy `viewer_standalone.html` convenience).

#### Suggested Phase Breakdown
1. **Phase 8.1 — App Shell, Typed API Client & Design System:** Scaffold Vite+React+TS, generate TypeScript types from M7 `/openapi.json`, set up dark instrument-panel theme & routing.
2. **Phase 8.2 — Dataset Inspector & Live Job Monitor:** Build `.OSV` picker/inspector, job launch form, WS live stage timeline, VRAM bar, Cancel/Resume actions.
3. **Phase 8.3 — Interactive 6DOF Viewer Integration:** Integrate splat viewer with WASD/flight-path/chase/overview controls, path overlay, keyboard shortcuts, and foveation toggle + HUD (plus optional live CUDA foveated mode).
4. **Phase 8.4 — Diagnostics, `e6` Comparison View & UI Polish:** Build charts + `drone360` comparison view, empty/error states, responsive layout, automated UI tests.

#### Required Tests & Verification
* **Unit:** TypeScript type-check (`tsc --noEmit`), component tests (Vitest/RTL) for job form validation, WS state updates, comparison table deltas.
* **Math:** Camera control bounds & FOV/aspect resize handling; no NaN camera transforms on rapid mouse/key inputs.
* **CUDA/VRAM:** Verify browser viewer renders smoothly on RTX 4070 alongside backend idle without hogging GPU memory; verify live CUDA foveated mode (if active) respects `< 7.2 GB` cap.
* **Integration:** Playwright (or headless browser) smoke test loading the app against M7, viewing a real reconstructed `.OSV` slice model, toggling `Play`, `Overview`, and `Foveated`.
* **Baseline Regression:** Verify UI comparison table numbers match `GET /api/jobs/{id}/compare/e6` verbatim.

#### Quantitative Exit Gates
* `npm run build` and `tsc --noEmit` succeed with **zero errors**.
* Complete user journey works end-to-end with zero console errors: select `.OSV` → inspect → launch/monitor job → open 6DOF viewer → toggle foveation → inspect `e6` comparison.
* Smooth interactive frame rate in viewer with live FPS HUD visible.

#### Known Pitfalls & Guardrails
* Remember `drone360` viewer lessons: always open the camera **on the flight path** (where the model is sharp), never at scene origin `(0,0,0)`!
* Handle large `.d3sh`/`.ply` downloads with visible loading progress and graceful error states.

---

### M9 — Unstitched Dual-Lens Rig Engine v2, Resolution Sweet-Spot & GPU Saturation

> **Master Plan, Benchmarks, Testing Strategy & Review Rubric:** **[`docs/archive/RENDER_QUALITY_AND_GPU_REDESIGN.md`](RENDER_QUALITY_AND_GPU_REDESIGN.md)**

* **Goal:** Eliminate the root causes discovered in the `0006` forensic audit (`29.2–32.8 px` horizon seam jump + drone body blending, `1.03–4.85 px` M3 epipolar error, `15.1%` GPU utilization from CPU cache thrashing, legacy M5 overwrite, `1.8×` lens exposure gap, and under-training/over-pruning) by pivoting to **10 unstitched single-lens `90°` pinhole crops per keyframe at the empirically benchmarked `1024×1024` sweet spot** (`11.38 px/deg`, `+42%` sharper than base `drone360`, **`4.86×` faster** than `Native-3DGUT @ 2240px` at identical angular density!).
* **Depends On:** M0–M8 (`M0_REPORT.md` – `M8_REPORT.md`, status: `PASS`).
* **Required Docs & Skills:** `docs/archive/RENDER_QUALITY_AND_GPU_REDESIGN.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `.agents/skills/temporal-360-gs-and-warping/SKILL.md`, `.agents/skills/foveated-cuda-and-benchmarking/SKILL.md`.
* **Target Components:** `src/d2m/osv/drone_mask.py`, `src/d2m/gs/single_lens_crops.py`, `src/d2m/pose/{rig,schema,ba}.py`, `src/d2m/cli/{pose_solve,train_gs}.py`, `src/d2m/gs/{camera,cubemap,trainer,eval}.py`, `src/d2m/api/worker.py`, `frontend/src/components/LaunchJobModal.tsx`.

#### Deliverables & Empirical Sweet Spot
* **Standard ★ Default Sweet Spot (`RTX 4070 8 GB`):** M1 `--resize 2560` (`13.13 px/deg`), M2 **skipped (`0 s`)**, M3 `1024×1024` 4-term Rig-BA (`<= 0.35 px`), M4 `1024×1024` single-lens crops (`30k` iters, `1.0M–1.2M` GS, `3.81 GB` RAM, `~19.6 min` train, `~21–24 min` total for 120 s, `< 2.5 GB` peak VRAM).
* Automatic static per-lens drone-body mask (`drone_mask.npz` + PNG overlays).
* `StreamingSingleLensCropDataset` (`5` top + `5` bottom unstitched crops, `<= 25%` free RAM preload + NVMe ring-buffer fallback).
* Independent `top_lens`/`bottom_lens` 4-term Kannala-Brandt `(f, cx, cy, k1..k4)` self-calibration, cross-lens tie-points, stratified tracks (`>= 40`/kf), sparse-LM Rig-BA, and live `SO(3)×ℝ³` pose refinement (`pose_refine_lr = 1e-4`).
* Default per-`(kf, lens)` affine exposure compensation & `splatfacto`-parity detail/pruning (`grow_grad2d=0.00035`, `lambda_aniso=0.0005`, `prune_min_opacity=0.015`).

#### Phase Breakdown (`M9.P1` – `M9.P5`)
1. **Phase `M9.P1` — GPU Saturation Hotfix & Pipeline Cleanup:** Pre-pinned H2D staging, remove per-step `.item()` flushes, M1 `--resize 2560`, skip unused M2 depth, guard `worker.py._active_scene_dir()`, default `repairBlindspots: false`.
2. **Phase `M9.P2` — Static Drone-Body Mask & Unstitched 10-Crop RAM Dataset:** Build `drone_mask.py`, `single_lens_crops.py`, `--camera-mode single_lens`, and masked eval.
3. **Phase `M9.P3` — True Dual-Lens 4-Term Self-Calibration & Sub-`0.35 px` Rig-BA:** Independent `k1..k4`, cross-lens overlap ties, weak priors (`lambda_rot=0.2, lambda_xy=0.02`), `scipy` sparse LM (optional `pycolmap` Ceres fast-path), live `pose_refine_lr=1e-4`.
4. **Phase `M9.P4` — `splatfacto`-Parity Detail, Exposure Comp & Visual Proof Benchmark:** Tune `30k` / `1.2M` GS / exposure comp and verify visually on `0005` (30 s cars/trees) & `0006` (120 s).
5. **Phase `M9.P5` — Review Level, Full L1–L5 Verification & `M9_REPORT.md` Closeout.**

#### Quantitative & Visual Exit Gates
* Median GPU utilization **`>= 88%`** during Stage 2; `120 s` end-to-end **`<= 24 min`** (`<= 4,500 MB` peak VRAM).
* **`0 px` cross-lens seam** and **`0%` drone-body pixels** supervised.
* Independent SIFT median Sampson error **`<= 0.35 px`** across all 10 crops; cross-lens overlap residual **`<= 1.0 px`**.
* Held-out **`PSNR >= 27.5 dB`** & **`SSIM >= 0.88`** on `0005` & `0006`; sharp cars, solar panels, windows, and foliage in `eval_comparison.jpg` & live viewer (`>= 120 FPS @ 1080p`, `foveated=off`).

---

### M10 — Pipeline API/UI v2, Cross-Hardware Auto-Tuning & Non-Degrading Blindspot Upgrade

* **Goal:** Wire M9's validated unstitched dual-lens engine seamlessly into the FastAPI backend (`M7`) and React web app (`M8`) with honest resolution/ETA presets, automatic RAM/VRAM tiering for both `8 GB RTX 4070` and `6 GB RTX` laptops (`devenav`), an optional non-degrading unstitched M5 blindspot post-pass, and polished live-viewer SH2/playback verification.
* **Depends On:** M5, M8, M9 (`M9_REPORT.md` status: `PASS`).
* **Target Components:** `src/d2m/api/worker.py`, `src/d2m/api/schemas.py`, `src/d2m/cli/blindspots.py`, `frontend/src/components/LaunchJobModal.tsx`, `frontend/src/pages/`.

#### Deliverables & Interface Contracts
* **Three Honest UI Presets** backed by live hardware detection:
  * **`Quick / Low-VRAM`:** M1 `2048px`, M3/M4 `768px`, `20k` iters, `600k` GS (`~11–13 min` for 120 s, `< 1.5 GB` VRAM).
  * **`Standard ★` (Default):** M1 `2560px`, M3/M4 `1024px`, `30k` iters, `1.0M–1.2M` GS (`~21–24 min` for 120 s, `< 2.5 GB` VRAM).
  * **`Ultra Detail`:** M1 `3200px`, M3 `1024px`, M4 `1280px`, `30k` iters, `1.2M` GS (`~32–36 min` for 120 s, `< 3.0 GB` VRAM).
* Automatic **RAM/VRAM preflight & NVMe ring-buffer fallback** tested for constrained laptops (`<= 25%` free RAM rule).
* Migrated **`d2m-blindspots refine` v2** operating on `StreamingSingleLensCropDataset` with a strict **non-degrading guard** (automatically keeps M4 if held-out PSNR/SSIM drops).
* Verified live viewer playback, flight-path line, speed controls, `foveated=off` crisp default, and real-time VRAM/FPS HUD.

#### Quantitative Exit Gates
* All 3 presets launch cleanly from the UI, report accurate live ETAs & stage progress (M2 skipped when unused), and never let M5 degrade or overwrite a sharper M4 model.
* `Quick 768` preset verified under `< 1,600 MB` VRAM and NVMe fallback verified cleanly.
* `pytest`, `vitest`, `tsc --noEmit`, and `vite build` all green.

---

### M10.5 — Smart `Ultra+` (Chunked Spatial 3DGS, Sky-Downweight & 25 s Class Hero Demo)

* **Goal:** Close the gap between `M10 Ultra` (`19.19 dB` soft solar panels) and the verified `kf=588` `1536px` full-power proof (`25.18 raw / 26.32 exp dB`, `+5.99 dB`, `2.27 GB` VRAM) by making **Smart Chunked `Ultra+`** the default tier on `8 GB+` GPUs (`>= 16 GB` free RAM) and shipping a pinned, one-click **`25 s` Class Hero Demo** (`0006` `15–40 s` @ `1536px`).
* **Depends On:** `M9`, `M10` (`M10_REPORT.md`).
* **Plan Document:** `docs/archive/milestones/M10_5_PLAN.md`.
* **Target Components:** `src/d2m/gs/{chunked,trainer}.py`, `src/d2m/foveated/renderer.py`, `src/d2m/cli/train_gs.py`, `src/d2m/api/{schemas,tiers,worker}.py`, `frontend/src/components/{LaunchJobModal,AppShell}.tsx`, `frontend/src/pages/DatasetsPage.tsx`.

#### Deliverables & Locked Tier Behavior
* **`ultra_plus` (`Ultra+ ★`, Default on `>= 7 GB` VRAM & `>= 16 GB` free RAM):** `1536px` (`<= 35 s` Hero Mode, `22 m` chunks, `2.2M` merged GS, `~18–24 min`, `< 4.0 GB` VRAM) or `1280px` (`> 35 s`, `25 m` chunks, `3.2M` merged GS, `~36–46 min` for `60 s`, `< 4.8 GB` VRAM), with sky-downweight importance sampling and exact 3D Voronoi nearest-core ownership merge + global seam polish. `6 GB RTX` (`devenav`) remains on `Quick / 6 GB`.
* **Built-In Class Presentation Demo:** `C:\d2m_cache\runs\m10_5_hero_0006_25s` (`DJI_20261125163926_0006_D.OSV` `15.0–40.0 s`, `84` kfs, `43.7 m`, `2` overlapping chunks @ `1536px`), pinned in `DatasetsPage.tsx` and `AppShell.tsx`.

#### Quantitative Exit Gates
* `m10_5_hero_0006_25s` completes in `<= 28 min`, peak VRAM `< 4,500 MB`, held-out `kf=588 bot_down >= 23.5 raw / 24.5 exp dB` (`SSIM >= 0.80`), overall `>= +2.0 dB` raw vs `M10 Ultra`, zero chunk-seam double-walls, and `>= 100 FPS` `off` / `>= 140 FPS` `balanced` @ `1080p`.

---

### M11 — End-to-End Validation, Regression Suite & Product Release

* **Goal:** Prove the complete product beats `drone360-gaussian-splatting` across **all three real `.OSV` files** in `../data/` (`6.02 GB`, `7.54 GB`, `8.59 GB`), lock in automated regression tests, deliver a reproducible one-click Windows setup & launcher, and publish final documentation/demo artifacts.
* **Depends On:** M9, M10 (all prior milestones closed with passing `M<N>_REPORT.md`).
* **Required Docs & Skills:** All project docs & skills (`PROJECT_BRIEF.md`, `ROADMAP.md`, `MILESTONE_PLAYBOOK.md`, all 4 skills).
* **Target Components:** Release scripts (`scripts/`), full benchmark suite, `docs/archive/FINAL_BENCHMARK_REPORT.md`, user quickstart `README.md`.

#### Deliverables & Interface Contracts
* Full end-to-end benchmark runs on all 3 real flights:
  * `DJI_20261125163318_0005_D.OSV` (6.02 GB)
  * `DJI_20261125163926_0006_D.OSV` (7.54 GB)
  * `DJI_20261207143158_0008_D.OSV` (8.59 GB)
* `docs/archive/FINAL_BENCHMARK_REPORT.md` containing consolidated table + plots comparing **Legacy `drone360`** vs **New Product** (speedup factor, PSNR on/off-path, SSIM, LPIPS, path closure, Gaussian count, peak VRAM, foveated ON/OFF FPS).
* One-click Windows launcher script (`scripts/launch_app.ps1` / `.bat`) starting Backend (M7/M10) + Frontend (M8/M10) cleanly, plus clean setup/check script for a fresh Windows + NVIDIA machine.
* Final `README.md` with architecture diagram, quickstart, CLI usage (`osv-extract`), API docs link, hardware requirements, known limits, and screenshots/demo captures.

#### Suggested Phase Breakdown
1. **Phase 11.1 — Full-Dataset Benchmark Campaign:** Run end-to-end pipeline on all 3 full `.OSV` files (with resumable checkpoints), capture VRAM/time/PSNR/FPS metrics and screenshots.
2. **Phase 11.2 — Regression Test Consolidation & Bottleneck Polish:** Fix any long-flight edge cases (multi-GB streaming, OOM spikes, visual glitches), verify full `pytest` + frontend test suite.
3. **Phase 11.3 — Reproducible Setup & One-Click Launcher:** Write `setup.ps1`, `check_env.ps1`, and `launch_app.ps1`; verify cold start from clean check.
4. **Phase 11.4 — Final Report, Demo Assets & Product README:** Author `FINAL_BENCHMARK_REPORT.md`, `README.md`, and final walkthrough summary for professor/demo presentation.

#### Required Tests & Verification
* **Unit:** Full `pytest` suite + frontend unit/typecheck suite green.
* **Math:** Path closure & reprojection error report across all 3 flights.
* **CUDA/VRAM:** Peak VRAM logged for every full-length `.OSV` flight — all **`< 7,200 MB`**.
* **Integration:** Cold-start `launch_app.ps1` test opening dashboard, loading each reconstructed model, and verifying live API/viewer operation.
* **Baseline Regression:** Verified quantitative table proving the new architecture decisively outperforms `drone360-gaussian-splatting`.

#### Quantitative Exit Gates
* All 3 `.OSV` flights complete end-to-end with **zero OOM crashes** and peak VRAM `< 7,200 MB`.
* End-to-end reconstruction time is **dramatically faster** than `drone360` (`62 min`–`5.9 h` SfM+train).
* On-path & off-path quality matches/beats baseline with fewer floaters and valid metric scale.
* Foveated viewer runs smoothly in real time with verified ON-vs-OFF speedup.
* Clean `README.md` + `FINAL_BENCHMARK_REPORT.md` + working one-click launcher ready for presentation.

#### Known Pitfalls & Guardrails
* Budget disk space before running all 3 full `.OSV` extractions (keyframes + checkpoints for 22+ GB of source video!). Add cleanup flags (`--keep-keyframes`) and disk-space preflight check.
* Report honest failure cases (e.g., open moving water, extreme blur, unlit glass reflections) if encountered in any flight — never hide regressions.

---

## 5. Version 2 (`V2`) Roadmap — Pure Python + CUDA Quality & Speed Leap (`M2.1`–`M2.4`)

Following `M11` (`PASS`) and our independent `spirula-studio` (`2026.12.15`, `GPLv3`) SOTA benchmark on `0006` `0–120 s` (`13m 56s`, `2.0M` GS, `SSIM 0.922–0.954`), `V2` adopts clean-room academic ideas **implemented 100% in original Python + PyTorch + CUDA (`gsplat 1.5.3`)** — zero `GPLv3` code copying — while preserving our unique CUDA Foveated Renderer (`105–423 FPS @ 1080p`). See [docs/archive/milestones/V2_ROADMAP.md](milestones/V2_ROADMAP.md) for full baseline anchors and honest ceilings.

| ID | Milestone | Status | Plan Document | Primary Deliverable | Key Exit Gate |
|---|---|---|---|---|---|
| **M2.1** | Fast GPU Ingest (`nvdec`), Dense Rig-BA Seeding & `MCMCStrategy` Core | **PASS w/ caveats** | [M2_1_PLAN.md](milestones/M2_1_PLAN.md) · [M2_1_REPORT.md](milestones/M2_1_REPORT.md) | `-hwaccel cuda` (`107.6 s`) + `79,402` dense pts + `MCMCStrategy` + `rate-boost`/`schedule-scale` | `0006_120s`: **`27m 27s`** (`9m 12s` faster), **`22.21/24.15 dB`** (`SSIM 0.744/0.752`), **`3.48 GB`** VRAM |
| **M2.2** | Spatial 3D Bilateral Grid & Diff. Skybox | **PASS w/ caveats** | [M2_2_PLAN.md](milestones/M2_2_PLAN.md) · [M2_2_REPORT.md](milestones/M2_2_REPORT.md) | `src/d2m/gs/{bilagrid,skybox}.py` + `trainer.py`/`eval.py`/`train_gs.py` | `0006_120s`: **`22.56 raw / 23.58 exp dB`** (`max 33.54`), `SSIM 0.746`, **`4.36 GB`** VRAM |
| **M2.3** | Loop-Safe Multi-Pass Chunked `MCMC` & Full-Flight Scale | **L1–L3 PASS** | [M2_3_PLAN.md](milestones/M2_3_PLAN.md) · [M2_3_REPORT.md](milestones/M2_3_REPORT.md) | `chunked.py`/`trainer.py`/`train_gs.py` (`neighbor_dedup`, `pose_refine_lr=0`, `M2.2` state merge, `merge-chunks`) | **`199/199` pytest (`49.5 s`)**; real slice awaiting approval |
| **M2.4** | `V2` Auto-Tiers, Studio UI v2 & 4-Way Paper Benchmark | **PASS** | [M2_4_PLAN.md](milestones/M2_4_PLAN.md) · [M2_4_REPORT.md](milestones/M2_4_REPORT.md) | `tiers.py`/`worker.py`/`schemas.py`/UI v2 + [V2_BENCHMARK_REPORT.md](../V2_BENCHMARK_REPORT.md) | `6 GB` tier `1,500 MB`; UI build green; **`203/203`** pytest |
| **M2.5** | Targeted CUDA C++ Hot-Path Kernels (`1536–1600px`) | **PASS** | [M2_5_PLAN.md](milestones/M2_5_PLAN.md) | `src/d2m/cuda_ops/` (fused sky+bilagrid, masked MCMC Adam, fused SSIM) | **`3/3` parity pass**; `120 s` train **`37m 10s → 22m 30s` (`1.65×`)**, **`192 FPS`** w/ sky |
