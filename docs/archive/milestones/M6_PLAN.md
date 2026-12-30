# M6 Plan — CUDA Foveated ("Tunnel Vision") Renderer

> **Status:** Approved / Ready for Execution  
> **Depends On:** M0–M5 (`M5_REPORT.md`: **PASS**)  
> **Skills Loaded:** `milestone-planner`, `foveated-cuda-and-benchmarking`  
> **Target VRAM Ceiling:** `< 3,500 MB` (hard project cap: **`7,200 MB`**)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/ARCHITECTURE_SPEC.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M5_REPORT.md`

### Verified Ground Truth & Live RTX 4070 Pre-Plan Profile
* **Input Scene (`C:\d2m_cache\runs\m5_slice_30s\`):**
  * `splat.ply`: **`425,510` GS**, `100.64 MB` binary little-endian SH3.
  * `scene.splat`: **`425,510` GS**, `12.99 MB`, `32 B/GS` importance-sorted.
  * `path.json`: **`104` frames**, `52.15 m` trajectory length (`enu_origin_m`, timestamps, `pos`, ENU `quat_wxyz`).
* **Live Pre-Plan `gsplat 1.5.3` Pinhole Probe (`RTX 4070 Laptop GPU`, `8,188 MiB`, CUDA `12.8`):**
  * `1280×720`: Full SH3 = `4.72 ms` (`211.9 FPS`) → Dual-zone Foveated (`0.4×` SH0 pruned periphery + `0.36×` SH3 fovea) = `3.06 ms` (**`326.7 FPS`, `1.54×` speedup**).
  * `1920×1080`: Full SH3 = `6.16 ms` (`162.4 FPS`) → Dual-zone Foveated = `3.22 ms` (**`310.3 FPS`, `1.91×` speedup**).
  * Peak VRAM: **`397.5 MB`** (nearly `9×` below the `3,500 MB` target!).
* **Key Architectural Finding (Foveal Guard Margin):**
  * The naive unguarded foveal crop hit `32.7 dB` foveal PSNR because Gaussians whose centers sit just outside the crop edge had their tails frustum-clipped!
  * Adding a tile-aligned (`16 px`) **`+32 px` guard margin** around the foveal blend ring retains all contributing Gaussians inside the inner foveal cone, pushing foveal PSNR to **`>= 40 dB`** with negligible overhead — using 100% native `gsplat 1.5.3` CUDA kernels + PyTorch CUDA ops (zero Windows NVCC C++ compilation risk!).
* **Shell / Environment Notes:** Windows **PowerShell 5.1** (`;` + `$LASTEXITCODE`, never `&&`/`||`), ASCII venv `C:\d2m_cache\venv\Scripts\python.exe`, `Set-Location "DroneToMap(360MoreBetter)"`, commit & push to `origin/devohad` after every phase.

---

## 1. Objective & Scope

Build the **real-time eccentricity-based CUDA foveated ("tunnel vision") renderer (`d2m-render`)** inspired by `VRSplat` (72+ FPS) and `VR-HTGS` (120+ Hz), delivering:

1. **Zero-Restart Dual-Zone Foveated CUDA Pipeline:**
   * **Eccentricity $\theta$** computed between each camera pixel/tile ray and the active gaze direction (`gaze_x, gaze_y` normalized in `[0, 1]`, defaulting to viewport center `(0.5, 0.5)`).
   * **Foveal Zone ($\theta \le \theta_f$):** full pixel resolution, full SH degree (`SH3`), tile-aligned (`16 px`) `+32 px` guard margin around the crop so inner-core PSNR vs full render hits **`>= 40 dB`**.
   * **Transition Ring ($\theta_f < \theta \le \theta_p$):** smoothstep feather blending (zero hard ring seams or popping during camera rotation).
   * **Peripheral Zone ($\theta > \theta_p$):** downsampled CUDA rasterization pass (`0.40×` balanced / `0.30×` aggressive), `SH0` base color only, pre-sorted importance pruning (`top 45%` balanced / `top 30%` aggressive), and sub-pixel `radius_clip` culling.
   * **Three Live-Switchable Modes:** `off` | `balanced` | `aggressive` via zero-restart `renderer.set_mode(...)`, plus an optional safety-yellow (`#f2c230`) fovea debug ring overlay.
2. **Exact Trajectory Playback & Camera Modes (Shared Core for M7 & M8):**
   * `TrajectoryPlayer` loading `path.json` with exact **SE(3) linear position + quaternion SLERP interpolation**, supporting **forward**, **backward (reverse)**, **variable speed (`0.25×`–`4×`)**, arbitrary timeline scrubbing `t_s`, and **FPV / Chase / Overview** camera presets.
3. **M7/M8 Frame-Streaming Session Interface (`FoveatedRenderSession`):**
   * Clean Python API accepting `(viewmat, fov_deg, mode, gaze_xy, show_debug_ring)` and returning JPEG/WebP bytes plus separate **`gpu_ms`** (`torch.cuda.Event`) and **`encode_ms`** (CPU JPEG encode) telemetry so display/network overhead never masks CUDA speedup.
4. **Automated 100-Frame Fly-Through A/B Benchmark:**
   * Benchmarks `OFF` vs `BALANCED` vs `AGGRESSIVE` at `1280×720` and `1920×1080` across the real `m5_slice_30s` flight path, reporting median FPS, 1%-low FPS, frame time ms, foveal PSNR, peripheral PSNR, speedup, and peak VRAM, plus **`foveated_ab_comparison.jpg`**.

### Out of Scope (Deferred to Later Milestones)
* FastAPI REST / WebSocket HTTP server (**M7**).
* Vite + React + TypeScript dashboard & WebGL2/WS 6DOF UI (**M8**).
* Custom NVCC C++ rasterizer fork (only needed if `gsplat 1.5.3` fails a quantitative gate!).

---

## 2. Interface Contracts & Artifacts

| Artifact / CLI | Producer | Consumer | Path / Schema |
|---|---|---|---|
| `src/d2m/foveated/__init__.py` | M6.P1.1 | M6, M7 | Package exports |
| `src/d2m/foveated/camera.py` | M6.P1.1 | M6, M7, M8 | `CameraPose`, `compute_eccentricity_rad`, `build_foveal_blend_mask`, `TrajectoryPlayer` |
| `src/d2m/foveated/scene.py` | M6.P1.2 | M6, M7 | `GPUSceneBuffer` (loads `.ply` or `.splat`; pre-sorted importance buffers for zero-alloc peripheral pass) |
| `src/d2m/foveated/renderer.py` | M6.P2.1 | M6, M7 | `FoveatedMode`, `FoveatedConfig`, `FoveatedRenderer` (`set_mode`, `render`, guard margin, debug ring) |
| `src/d2m/foveated/stream.py` | M6.P3.1 | M7 `WS /api/viewer/{id}/render` | `FoveatedRenderSession` (`render_frame_bytes`, separate GPU vs JPEG timing) |
| `src/d2m/foveated/benchmark.py` | M6.P4.1 | M6.P5, M6.P6 | `run_flythrough_benchmark`, `foveated_ab_comparison.jpg`, `m6_render_report.json`, `m6_benchmark.json` |
| `src/d2m/cli/render_foveated.py` | M6.P5.1 | Users, M7 | `d2m-render bench` & `d2m-render preview` (registered in `pyproject.toml`) |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M6.P1 — Eccentricity Math, `TrajectoryPlayer` & `GPUSceneBuffer`

#### Sub-Phase M6.P1.1 — Eccentricity Math & Flight-Path `TrajectoryPlayer`
* **Agenda:**
  1. `[NEW]` `src/d2m/foveated/__init__.py`.
  2. `[NEW]` `src/d2m/foveated/camera.py`:
     * `@dataclass class CameraPose`: `viewmat: np.ndarray [4,4]`, `pos: np.ndarray [3]`, `quat_wxyz: np.ndarray [4]`, `t_s: float`.
     * `compute_eccentricity_rad(dirs_a, dirs_b) -> torch.Tensor`: numerically stable `atan2(||a × b||, a · b)` (zero NaN/Inf at `θ = 0` or antipode `θ = π`!).
     * `build_foveal_blend_mask(height, width, gaze_xy, fovea_frac, feather_frac, device) -> tuple[torch.Tensor, tuple[int,int,int,int]]`: cached smoothstep weight tensor `[Hf, Wf, 1]` + crop box `(x0, y0, wf, hf)` aligned to `16 px` tile boundaries.
     * `class TrajectoryPlayer`: loads `path.json`, provides `pose_at(t_s, mode="fpv"|"chase"|"overview")` with linear position + shortest-arc quaternion SLERP (supporting forward, backward/reverse, variable speed, and clamping/looping cleanly).
* **VRAM / Runtime Budget:** `< 50 MB` VRAM.

#### Sub-Phase M6.P1.2 — Importance-Sorted `GPUSceneBuffer` & Math Tests
* **Agenda:**
  1. `[NEW]` `src/d2m/foveated/scene.py`:
     * `GPUSceneBuffer.from_ply(ply_path, device="cuda:0")` (reuses `load_ply_to_gaussian_model`) and `GPUSceneBuffer.from_splat(splat_path, device="cuda:0")` (parses 32 B/GS SH0 `.splat` directly for ultra-fast M7/M8 loading!).
     * Precomputes descending `importance = scales.prod(-1) * opacities`, stores contiguous `full` tensors (`means, quats, scales, opacities, sh_full`) and sliced **zero-allocation peripheral views** cached per retention ratio (`0.45`, `0.30`) with `sh0` only.
  2. `[NEW]` `tests/math/test_foveated_eccentricity.py`:
     * Verifies `compute_eccentricity_rad` at `0°`, `45°`, `90°`, and exact antipode `180°` (zero NaN/Inf).
     * Verifies `build_foveal_blend_mask` smoothstep monotonicity (`1.0` in fovea core, `0.0` at outer edge, `16 px` tile alignment).
     * Verifies `TrajectoryPlayer` exact endpoint match, midpoint SLERP unit norm, shortest-arc sign-flip handling, forward/reverse determinism, and `fpv`/`chase`/`overview` valid `SO(3)` rotation matrices (`det == +1`).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_foveated_eccentricity.py -v
  ```

---

### Phase M6.P2 — `FoveatedRenderer` (`off` / `balanced` / `aggressive` + Guard Margin)

#### Sub-Phase M6.P2.1 — Dual-Zone Foveated CUDA Rasterizer
* **Agenda:**
  1. `[NEW]` `src/d2m/foveated/renderer.py`:
     * `FoveatedMode = Literal["off", "balanced", "aggressive"]`
     * `@dataclass class FoveatedConfig`:
       * `"off"`: single full-res `SH3` pass, `radius_clip=0.0`.
       * `"balanced"`: `periph_scale=0.40`, `periph_keep_frac=0.45`, `periph_radius_clip=1.0`, `fovea_frac=0.38`, `feather_frac=0.32`, `guard_margin_px=32`, `fovea_sh_degree=3`.
       * `"aggressive"`: `periph_scale=0.30`, `periph_keep_frac=0.30`, `periph_radius_clip=1.5`, `fovea_frac=0.28`, `feather_frac=0.28`, `guard_margin_px=32`, `fovea_sh_degree=2`.
     * `class FoveatedRenderer`:
       * Zero-restart `set_mode(mode)` (instant toggle, zero reallocation of scene tensors!).
       * `render(viewmat, width, height, *, fov_deg=70.0, gaze_xy=(0.5, 0.5), show_debug_ring=False, background=None) -> tuple[torch.Tensor, dict[str, float]]`:
         * Computes pinhole `K` from `(width, height, fov_deg)`.
         * In `off` mode: 1 full-res `gsplat.rasterization(..., camera_model="pinhole", packed=True)`.
         * In `balanced`/`aggressive` mode:
           1. Peripheral pass at `(Wp, Hp)` using pre-sliced `SH0` + `radius_clip` → bilinear upsample to `(H, W)`.
           2. Foveal pass on **guard-padded** crop `(x0 - g, y0 - g, Wf + 2g, Hf + 2g)` (clipped to `[0, W] × [0, H]`, `16 px` aligned) with full `SH3`/`SH2` and `radius_clip=0.0`.
           3. Slices out the inner `(x0, y0, Wf, Hf)` region from the guard-padded foveal render and composites via cached smoothstep `blend` mask onto the upsampled periphery!
           4. Optional safety-yellow `#f2c230` (`(242, 194, 48)`) fovea debug ring outline when `show_debug_ring=True`.
       * Measures pure GPU render time via `torch.cuda.Event` (only when `measure_gpu_ms=True` to avoid per-frame sync stalls when streaming).
  2. `[NEW]` `tests/cuda/test_foveated_cuda_vram.py`:
     * CUDA-guarded test on a synthetic multi-layer scene (`20k` GS, `1280×720`):
       * Asserts **foveal inner-core PSNR `>= 40.0 dB`** against `mode="off"` for `"balanced"` (guard margin verification!).
       * Asserts zero-restart toggle cycle `off → balanced → aggressive → off` produces flat VRAM (`delta < 50 MB`) and peak VRAM `< 3,500 MB`.
       * Asserts `show_debug_ring=True` draws `#f2c230` ring without altering foveal core pixels.
       * Run once under `$env:CUDA_LAUNCH_BLOCKING="1"` to prove zero illegal-memory-access errors!
* **VRAM / Runtime Budget:** `< 1,000 MB` VRAM on `m5_slice_30s` (hard target `< 3,500 MB`).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; $env:CUDA_LAUNCH_BLOCKING="1"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\cuda\test_foveated_cuda_vram.py -v; Remove-Item Env:CUDA_LAUNCH_BLOCKING
  ```

---

### Phase M6.P3 — `FoveatedRenderSession` Streaming Interface (M7/M8 Contract)

#### Sub-Phase M6.P3.1 — Frame Encoder & Decoupled Timing API
* **Agenda:**
  1. `[NEW]` `src/d2m/foveated/stream.py`:
     * `class FoveatedRenderSession`: wraps `GPUSceneBuffer`, `FoveatedRenderer`, and optional `TrajectoryPlayer`.
     * `render_frame(viewmat, width=1280, height=720, *, fov_deg=70.0, mode=None, gaze_xy=(0.5, 0.5), show_debug_ring=False, fmt="jpeg", quality=85) -> tuple[bytes, dict[str, Any]]`:
       * Separately times **`gpu_ms`** (`torch.cuda.Event`) vs **`encode_ms`** (D2H + `cv2.imencode`) and returns `(encoded_bytes, telemetry_dict)` with `mode`, `width`, `height`, `gpu_ms`, `encode_ms`, `total_ms`, `fps_gpu_est`, `vram_mb`.
     * `render_at_time(t_s, *, camera_mode="fpv", ...) -> tuple[bytes, dict[str, Any]]` (convenience hook for M7 playback streaming).
     * `close()` explicitly frees GPU tensors + `release_cuda_cache()`.
  2. `[NEW]` `tests/unit/test_foveated_stream_and_trajectory.py`:
     * Tests `GPUSceneBuffer.from_splat` byte-exact loading (CPU), `TrajectoryPlayer` playback speed/reverse checks, and (when CUDA available) `FoveatedRenderSession.render_frame` JPEG output decoding cleanly + telemetry keys + `close()` cleanup.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_foveated_stream_and_trajectory.py -v
  ```

---

### Phase M6.P4 — Automated 100-Frame Fly-Through A/B Benchmark

#### Sub-Phase M6.P4.1 — Benchmark Runner & Visual A/B Grid
* **Agenda:**
  1. `[NEW]` `src/d2m/foveated/benchmark.py`:
     * `run_flythrough_benchmark(ply_path, path_json, out_dir, *, resolutions=((1280,720),(1920,1080)), num_frames=100, camera_mode="fpv", device="cuda:0") -> dict[str, Any]`:
       * Samples `num_frames` evenly spaced poses along `TrajectoryPlayer`.
       * Runs warmup (`10` frames) then timed passes using `torch.cuda.Event` for **`off`**, **`balanced`**, and **`aggressive`** at each resolution.
       * Computes: `fps_median`, `fps_p1` (1%-low FPS from `p99` frame time), `frame_time_ms_median`, `frame_time_ms_p95`, `speedup_vs_off`, `foveal_psnr_db` (inner core vs `off`), `periph_psnr_db` (outside transition ring vs `off`), and `peak_vram_mb`.
       * Saves **`foveated_ab_comparison.jpg`** (`1920×1080` or highest res): 3-panel strip showing `OFF (FULL SH3) | BALANCED (WITH RING) | AGGRESSIVE` plus a zoomed foveal center crop comparing sharpness pixel-for-pixel!
       * Saves **`m6_render_report.json`** and canonical **`m6_benchmark.json`** (via `save_benchmark(BenchmarkRecord(...))`, populating `render.fps_median`, `render.fps_p1`, `render.frame_time_ms_median`, `render.foveated_enabled=True`, `render.foveal_psnr_db`, and `peak_vram_mb`).
* **VRAM / Runtime Budget:** `< 1,200 MB` VRAM; `< 30 s` total benchmark runtime!

---

### Phase M6.P5 — Standalone `d2m-render` CLI & Real `m5_slice_30s` Benchmark Run

#### Sub-Phase M6.P5.1 — CLI Entrypoint & Editable Reinstall
* **Agenda:**
  1. `[MODIFY]` `pyproject.toml`: add `d2m-render = "d2m.cli.render_foveated:main"` under `[project.scripts]`.
  2. `[NEW]` `src/d2m/cli/render_foveated.py`:
     * `d2m-render bench --ply <splat.ply> --path <path.json> --out <dir> [--frames 100] [--camera-mode fpv] [--device cuda:0]`
     * `d2m-render preview --ply <splat.ply> --path <path.json> --out <jpg> [--t 15.0] [--mode balanced] [--res 1920x1080] [--debug-ring] [--camera-mode fpv]`
  3. Reinstall editable `d2m` (`pip install -e . --no-build-isolation --no-deps`) and verify `d2m-render.exe --help`.

#### Sub-Phase M6.P5.2 — Real `m5_slice_30s` Fly-Through Benchmark (`C:\d2m_cache\runs\m6_slice_30s`)
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\d2m-render.exe" bench --ply "C:\d2m_cache\runs\m5_slice_30s\splat.ply" --path "C:\d2m_cache\runs\m5_slice_30s\path.json" --out "C:\d2m_cache\runs\m6_slice_30s" --frames 100
  ```
* Verify `m6_render_report.json`, `m6_benchmark.json`, and `foveated_ab_comparison.jpg` exist and meet all quantitative exit gates.

---

### Phase M6.P6 — Review Level, Full 5-Layer Verification & M7 Handoff Closeout

* **Agenda:**
  1. `[NEW]` `tests/integration/test_foveated_real.py` verifying all artifacts in `C:\d2m_cache\runs\m6_slice_30s` (`m6_benchmark.json`, `m6_render_report.json`, `foveated_ab_comparison.jpg`), `fps_median >= 60.0`, `foveal_psnr_db >= 38.0`, `speedup >= 1.4` at `1080p`, and `peak_vram_mb < 3500.0`.
  2. Run full M0–M6 `pytest -v`, `d2m.bench.compare m6_benchmark.json --baseline e6 --markdown`, and `scripts\check_env.ps1`.
  3. **Visually inspect `foveated_ab_comparison.jpg`** via `read_file` (verify crisp foveal center + smooth seamless peripheral transition!).
  4. Write **`docs/archive/milestones/M6_REPORT.md`** with exact `OFF` vs `BALANCED` vs `AGGRESSIVE` tables & handoff notes for **M7 (FastAPI Backend & GPU Job Orchestrator)**; update `README.md`; commit & push to `origin/devohad`.

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit** | `pytest tests/unit/test_foveated_stream_and_trajectory.py -v` | `.splat` zero-copy loader, `TrajectoryPlayer` forward/reverse/speed, `FoveatedRenderSession` JPEG bytes & telemetry | **100% pass** (plus all 94 M0–M5 tests green!) |
| **L2 — Math / Geom** | `pytest tests/math/test_foveated_eccentricity.py -v` | Eccentricity stability (`0` to `π`, zero NaN), smoothstep mask monotonicity, `16 px` tile alignment, SLERP `SO(3)` | Exact invariants |
| **L3 — CUDA & VRAM** | `CUDA_LAUNCH_BLOCKING=1 pytest tests/cuda/test_foveated_cuda_vram.py -v` | `foveal_PSNR >= 40 dB` (guard margin), leak-free `off ↔ balanced ↔ aggressive` toggle, `< 3,500 MB` VRAM, zero illegal accesses | Exit `0`, `< 3,500 MB` |
| **L4 — Real Scene Fly-Through** | `d2m-render bench` + `tests/integration/test_foveated_real.py` | 100-frame `m5_slice_30s` benchmark at `720p` & `1080p`; `>= 60 FPS`, speedup, `foveal_PSNR >= 38 dB`, visual check | Exit `0`, crisp renders |
| **L5 — Baseline Regression** | `d2m.bench.compare` + full `pytest -v` + `check_env.ps1` | Zero regression on M0–M5, `OVERALL : PASS`, verified foveated speedup vs `off` | All tests green, `OVERALL : PASS` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
1. `& "C:\d2m_cache\venv\Scripts\d2m-render.exe" bench --ply "C:\d2m_cache\runs\m5_slice_30s\splat.ply" --path "C:\d2m_cache\runs\m5_slice_30s\path.json" --out "C:\d2m_cache\runs\m6_slice_30s" --frames 100`
2. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v` (all M0–M6 tests green)
3. `& "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.compare "C:\d2m_cache\runs\m6_slice_30s\m6_benchmark.json" --baseline e6 --markdown`
4. `scripts\check_env.ps1` (`OVERALL : PASS`)

### Tier 2 — Agent Self-Review Checklist
- [ ] **GPU kernel timing (`torch.cuda.Event`)** measured cleanly separately from CPU JPEG encode.
- [ ] **Foveal guard margin (`+32 px`, `16 px` aligned)** prevents crop-edge Gaussian tail clipping (`foveal_PSNR >= 38–40 dB`).
- [ ] **Smoothstep transition ring** — zero hard binary seams in `foveated_ab_comparison.jpg`.
- [ ] **Zero-restart live toggle** (`off` / `balanced` / `aggressive`) tested with flat VRAM.
- [ ] **Peak VRAM `< 3,500 MB`** on RTX 4070 (`CUDA_LAUNCH_BLOCKING=1` clean).
- [ ] **Visual inspection** of `foveated_ab_comparison.jpg` performed via `read_file`.

### Tier 3 — Human / Lead Approval Gate (Before Starting M7)
Present `docs/archive/milestones/M6_REPORT.md` + `foveated_ab_comparison.jpg` to the user and confirm:
1. Foveal center sharpness matches full `SH3` visually while peripheral falloff looks natural ("tunnel vision").
2. `1080p` FPS, speedup vs `off`, and peak VRAM meet targets (`>= 60 FPS`, `>= 1.5×`, `< 3.5 GB`).
3. Explicit green light to plan **M7 (FastAPI Backend Service & Single-GPU Job Orchestrator)**.

---

## 6. Agent Execution Instructions

1. **Execute strictly in phase order:** `M6.P1 → M6.P2 → M6.P3 → M6.P4 → M6.P5 → M6.P6`.
2. **Commit & push to `origin/devohad` after every completed & verified phase.**
3. **Never confuse CPU JPEG encoding time with GPU render time** — always report both `gpu_ms` and `encode_ms` separately.
4. **Keep lesser-RTX compatibility (`devenav`):** support `--res 1280x720`, `.splat` loading (`13 MB` vs `100 MB` PLY), and `"aggressive"` preset cleanly.
5. **STOP & ESCALATE** if `foveal_PSNR < 38 dB` after guard margin, `1080p` FPS drops `< 60`, or `CUDA_LAUNCH_BLOCKING=1` reports any error.

---

## 7. Quantitative Exit Gates (Pass / Fail Checklist)

- [ ] Eccentricity math (`0` to `π`), smoothstep blend, and `TrajectoryPlayer` SLERP pass unit/math tests.
- [ ] `foveal_psnr_db >= 38.0 dB` (target `>= 40.0 dB`) inside inner foveal cone for `balanced` mode.
- [ ] `1080p` foveated speedup **`>= 1.5×`** over `off` with **`>= 60 FPS` median & 1%-low**.
- [ ] Peak VRAM **`< 3,500 MB`** during 100-frame fly-through benchmark; zero memory leak on live mode toggle.
- [ ] `CUDA_LAUNCH_BLOCKING=1` test run passes with zero CUDA errors.
- [ ] `m6_benchmark.json`, `m6_render_report.json`, and `foveated_ab_comparison.jpg` written and visually verified.
- [ ] All M0–M6 tests pass (`pytest -v` green, `check_env.ps1` `OVERALL : PASS`).
- [ ] `docs/archive/milestones/M6_REPORT.md` written with handoff notes for M7.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| `foveal_PSNR < 38 dB` even with `+32 px` guard margin | Increase `guard_margin_px` (`32 → 64 px`) and ensure `radius_clip=0.0` in foveal pass; verify inner-core mask strictly excludes feather band. |
| Hard seam visible at transition ring during camera rotation | Widen `feather_frac` (`0.32 → 0.45`) and raise `periph_scale` slightly (`0.40 → 0.50`). |
| `1080p` speedup `< 1.5×` on `m5_slice_30s` | Verify peripheral pass uses pre-sliced `SH0` tensors (zero per-frame gather!) and `radius_clip=1.0–1.5`. |
| M7/M8 JPEG encoding becomes CPU bottleneck | Switch `FoveatedRenderSession` to `quality=75–80` or optional `webp` / hardware resize, keeping `gpu_ms` clearly separated in HUD telemetry. |
