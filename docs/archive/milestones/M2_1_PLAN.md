# M2.1 Plan — Fast GPU Ingest (`nvdec`), Dense Rig-BA Seeding & `MCMCStrategy` Core

> **Status:** `Draft — Awaiting Approval`  
> **Depends On:** `M11` (`docs/archive/milestones/M11_REPORT.md` status: `PASS`)  
> **Master Roadmap:** `docs/archive/milestones/V2_ROADMAP.md`  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Branch:** `devohad` (base commit `555b583`)  
> **Target VRAM Ceiling:** **`<= 6,500 MB`** (`M2.1` soft target `<= 6,800 MB`; hard project cap: **`7,200 MB`**)

---

## 1. Objective & Scope

Deliver the first major `V2` leap in pure **Python + PyTorch + CUDA (`gsplat 1.5.3`)**, targeting the three highest-ROI bottlenecks exposed by our `spirula_0006_120s` SOTA comparison (`13m 56s`, `2.0M` GS, `160k` seed pts):

- **In Scope:**
  1. Hardware-accelerated dual-fisheye `.OSV` extraction via FFmpeg **`-hwaccel cuda` (`nvdec`)** with automatic CPU fallback and parallel dual-stream extraction (`M2.1.P1`).
  2. Decoupled **dense post-BA colored landmark triangulation** (`30,000 → 120,000` default, up to `200,000`) with quality gating + fast `cKDTree` Gaussian initialization (`M2.1.P2`).
  3. First-class **`MCMCStrategy`** support (decoupled from `with_ut`), `TrackedMCMCStrategy` telemetry, **`rate-boost` / `schedule-scale`** fast convergence schedule, and `SelectiveAdam` compatibility guard (`M2.1.P3`).
  4. Full 5-layer verification + real A/B benchmark on `DJI_20261125163926_0006_D.OSV` (`0–120 s`) vs `V1 m10_p5_ultra_0006_120s` and `Spirula SOTA` (`M2.1.P4`–`M2.1.P5`).
- **Out of Scope (deferred to `M2.2`–`M2.4`):**
  - Spatial 3D Bilateral Grid (`16×16×8`) & Differentiable Directional Skybox → **`M2.2`**.
  - Loop-safe multi-pass chunked `MCMC` merge (`M12` hotfix integration) & full `356.7 s` `0006` / `405.6 s` `0008` → **`M2.3`**.
  - API tier defaults, React Studio UI v2 presets & 4-way final paper report → **`M2.4`**.
  - Any `GPLv3` code copied from `../spirula-studio/`.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| `--hwaccel {auto,cuda,none}` + `--parallel-streams` | `src/d2m/cli/osv_extract.py` / `demux.py` | CLI / `M2.4` worker | Unchanged `manifest.json` schema (`C:\d2m_cache\extracted\m2_1_0006_120s`) |
| Dense post-BA `sparse_points.npz` (`>= 90k` RGB pts) | `src/d2m/cli/pose_solve.py` / `features.py` | `src/d2m/gs/init_points.py` | Unchanged `sparse_points.npz` (`xyz [N,3]`, `rgb [N,3]`) + `poses.json` |
| `TrainConfig` MCMC & fast-schedule fields | `src/d2m/gs/trainer.py` | `src/d2m/cli/train_gs.py` | `strategy`, `mcmc_noise_lr`, `mcmc_opacity_reg`, `mcmc_scale_reg`, `rate_boost`, `rate_boost_steps`, `schedule_scale` |
| `TrackedMCMCStrategy` telemetry | `src/d2m/gs/trainer.py` | `train_summary.json` | Adds `strategy`, `mcmc_relocated_total`, `mcmc_added_total`, `rate_boost`, `schedule_scale` |
| Real benchmark outputs | `M2.1.P4.2` | `M2.1_REPORT.md` & Studio UI | `C:\d2m_cache\runs\m2_1_0006_120s\` + `m2_1_0006_120s_render_bench\` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M2.1.P1` — Hardware-Accelerated `.OSV` Dual-Fisheye Extraction (`nvdec`)

#### Sub-Phase `M2.1.P1.1` — CUDA Decode Path, CPU Fallback & Parallel Streams
- **Agenda:**
  1. `[MODIFY]` `src/d2m/osv/demux.py`:
     - Add cached `probe_ffmpeg_cuda_hwaccel(ffmpeg_bin: str = "ffmpeg") -> bool` checking `ffmpeg -hwaccels` output for `cuda`.
     - Extend `build_ffmpeg_extract_cmd(..., hwaccel: str = "none")` to prepend `["-hwaccel", "cuda"]` before `"-i"` when `hwaccel == "cuda"`, keeping exact 0-based `select='eq(n\,...)'` + `scale` filter parity.
     - Extend `_extract_single_stream(..., hwaccel: Literal["auto", "cuda", "none"] = "auto")`: resolve `"auto"` via probe; if CUDA decode exits non-zero, emit a single clear warning log and retry once cleanly with `hwaccel="none"`.
     - Extend `extract_dual_fisheye_keyframes(..., hwaccel="auto", parallel_streams: bool = True)`: run front & rear stream extraction concurrently via `ThreadPoolExecutor(max_workers=2)` when `parallel_streams=True` (sequential fallback when `False`).
  2. `[MODIFY]` `src/d2m/cli/osv_extract.py`:
     - Expose `--hwaccel {auto,cuda,none}` (default `"auto"`) and `--parallel-streams / --no-parallel-streams` (default `True`).
- **VRAM / Runtime Budget:** `~200–400 MB` VRAM (freed immediately on FFmpeg exit); target `0006` `0–120 s` extract **`270.2 s → <= 100 s`** (`>= 2.7×` speedup).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_1_hwdecode.py -q`

#### Sub-Phase `M2.1.P1.2` — Hardware Decode Parity Tests
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_1_hwdecode.py`:
     - Verify `build_ffmpeg_extract_cmd` places `-hwaccel cuda` before `-i` and omits it when `hwaccel="none"`.
     - Verify mock non-zero CUDA return code triggers clean single fallback to CPU without losing frames.
     - Verify real `5 s` `.OSV` slice parity (when `data/` present): identical frame count & indices between `cuda` and `none`, and mean image `PSNR >= 45 dB`.
- **VRAM / Runtime Budget:** `< 500 MB` VRAM, `< 20 s` runtime.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_1_hwdecode.py -q`

---

### Phase `M2.1.P2` — Dense Post-BA Colored Seed Cloud (`100k–160k` Landmarks)

#### Sub-Phase `M2.1.P2.1` — Decouple Dense Triangulation from Fast Schur-LM BA
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/pose_solve.py` (inspect exact dense triangulation call site in `cmd_solve` before editing):
     - Keep Schur-LM BA fast (`--max-tracks` default `8000`).
     - Raise default `--dense-landmarks-cap` from `30000` → **`120000`** (allowing up to `200000`).
     - Raise default `--max-features` from `3000` → **`4000`** (keep `--match-window` `3` default for speed).
  2. `[MODIFY]` `src/d2m/pose/features.py` / `src/d2m/pose/handeye.py` (wherever post-BA dense triangulation runs):
     - Enforce geometric cleanliness filter on the expanded dense cloud: reprojection error `< 2.5 px`, triangulation parallax angle `>= 1.5°`, finite depth in `[0.3, 200.0] m` so extra points sharpen foliage/railings/cars rather than adding floaters.
- **VRAM / Runtime Budget:** `< 1,800 MB` peak VRAM; `0006` `0–120 s` pose solve **`<= 300 s`** (`5 min`), producing **`>= 90,000`** colored landmarks (vs `25,034` in `V1`).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_1_dense_seed.py -q`

#### Sub-Phase `M2.1.P2.2` — Fast Vectorized `init_gaussians_from_landmarks` Scaling
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/init_points.py`:
     - Verify/ensure `init_gaussians_from_landmarks` handles `120k–200k` points cleanly with `scipy.spatial.cKDTree` vectorized 3-NN scale estimation (no O(N²) distance matrix), logs init elapsed time & median initial scale, and keeps finite log-scales.
  2. `[NEW]` `tests/unit/test_m2_1_dense_seed.py`:
     - Test `150,000` synthetic landmarks initialize in **`< 3.0 s` on CPU**, zero NaN/Inf, finite scales, respects `max_init_gaussians`, and geometric outlier filter drops high-reproj / low-parallax points.
- **VRAM / Runtime Budget:** CPU `< 3 s`, GPU `< 500 MB` for `200k` init GS.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_1_dense_seed.py -q`

---

### Phase `M2.1.P3` — First-Class `MCMCStrategy` & Fast Convergence Schedule

#### Sub-Phase `M2.1.P3.1` — `TrackedMCMCStrategy`, Optimizer Guard, `noise_lr` Scaling & Fast Schedule
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/trainer.py`:
     - Add to `TrainConfig` (keeping `"default"` backward-compatible for all existing `V1` tests):
       - `strategy: Literal["default", "mcmc"] = "default"`
       - `mcmc_noise_lr: float = 5e5`
       - `mcmc_opacity_reg: float = 0.01`
       - `mcmc_scale_reg: float = 0.01`
       - `rate_boost: float = 1.0` (multiplies `scales`/`quats`/`sh0`/`shN` LR by `b`, `opacities` LR by `b²`, leaves `means` LR unchanged — inspired by `spirula` `training-speed.md`)
       - `rate_boost_steps: int = 0` (holds boost for `N` steps, linearly decays to `1.0` over the next `N` steps)
       - `schedule_scale: float = 1.0` (scales `refine_start_iter`, `refine_every` with floor `25`, `sh_ramp_every`, and `pose_start_step` proportionally for fast `10k–15k` runs)
     - Add `TrackedMCMCStrategy(MCMCStrategy)` subclass tracking `relocated_total` and `added_total` (mirroring `TrackedDefaultStrategy`).
     - Decouple MCMC instantiation from `cfg.with_ut`: select `TrackedMCMCStrategy` whenever `cfg.strategy == "mcmc"` OR `cfg.with_ut`.
     - **Scale-invariant noise guard:** Compute `eff_noise_lr = cfg.mcmc_noise_lr / max(strategy_scale, 1.0)` (verify no position explosion when `r_scene = 30–60 m`).
     - **Configurable regularization:** Replace hardcoded `0.005` in `_run_step` (line 410) with `cfg.mcmc_opacity_reg * opacities.mean() + cfg.mcmc_scale_reg * scales_lin.mean()`.
     - **`SelectiveAdam` compatibility guard:** Verify in `M2.1.P4.1` CUDA smoke whether `gsplat 1.5.3`'s `MCMCStrategy._relocate_gs` / `_add_new_gs` handles `SelectiveAdam` optimizer state safely; if incompatible, automatically force fused `torch.optim.Adam` when `strategy == "mcmc"` and log one info line.
     - Add `mcmc_relocated_total`, `mcmc_added_total`, `strategy`, `rate_boost`, and `schedule_scale` to `TrainResult` / step logs / `train_summary.json`.
     - Add helper `compute_rate_boost_multiplier(step, rate_boost, rate_boost_steps) -> float` (pure function, easy to L1/L2 test).
- **VRAM / Runtime Budget:** Peak VRAM **`<= 6,500 MB`** at `2.0M` GS (`1024px` `single_lens`); no extra persistent buffers beyond optimizer state.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_1_mcmc_and_schedule.py -q`

#### Sub-Phase `M2.1.P3.2` — CLI Flags & Telemetry Wiring
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/train_gs.py`:
     - Add flags: `--strategy {default,mcmc}`, `--mcmc-noise-lr`, `--mcmc-opacity-reg`, `--mcmc-scale-reg`, `--rate-boost`, `--rate-boost-steps`, `--schedule-scale`.
     - Write `strategy`, `mcmc_relocated_total`, `mcmc_added_total`, `rate_boost`, `schedule_scale` into `train_summary.json`.
     - Keep `default` behavior identical when flags are omitted so existing `V1` CLI calls & tests stay untouched.
- **VRAM / Runtime Budget:** Negligible.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\d2m-train.exe run --help` + `pytest tests/unit/test_m2_1_mcmc_and_schedule.py -q`

---

### Phase `M2.1.P4` — 5-Layer Verification & Real `0006` `120 s` A/B Benchmark

#### Sub-Phase `M2.1.P4.1` — Unit, Math & CUDA Smoke Suite (`L1`–`L3`)
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_1_mcmc_and_schedule.py`:
     - **L1:** `TrainConfig` defaults & CLI arg parsing, `TrackedMCMCStrategy` counter hooks, backward-compat check for `--strategy default`.
     - **L2:** `compute_rate_boost_multiplier` curve (`1.0` at off, `b` / `b²` during hold, linear decay to `1.0` by `2 * rate_boost_steps`), `noise_lr` scale invariance across `r_scene = 1, 10, 50 m`, and `schedule_scale` floor behavior.
     - **L3 (CUDA):** 200-step `MCMCStrategy` smoke test on synthetic `single_lens` dataset confirming relocation fires, GS count grows cleanly toward `cap_max`, finite params/loss, `SelectiveAdam` vs fused `Adam` check, peak VRAM `< 2,000 MB`.
  2. Run full `pytest` suite (`175+` existing tests + new `M2.1` tests) — zero regressions.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe -q`

#### Sub-Phase `M2.1.P4.2` — Real `.OSV` End-to-End Benchmark (`L4` + `L5`, `0006` `0–120 s`)
- **Agenda:**
  1. Extract `0006` `[0–120 s]` @ `3840px` with `--hwaccel cuda`:
     ```powershell
     C:\d2m_cache\venv\Scripts\osv-extract.exe extract "..\data\DJI_20261125163926_0006_D.OSV" `
       --out "C:\d2m_cache\extracted\m2_1_0006_120s" --start 0 --end 120 --resize 3840 --hwaccel cuda --no-plots
     ```
  2. Solve Rig-BA with dense post-BA cloud (`120k` cap, `4,000` features):
     ```powershell
     C:\d2m_cache\venv\Scripts\d2m-pose.exe solve "C:\d2m_cache\extracted\m2_1_0006_120s\manifest.json" `
       --out "C:\d2m_cache\poses\m2_1_0006_120s" --work-res 1024 --max-features 4000 --dense-landmarks-cap 120000
     ```
  3. Train single-pass `MCMC` `2.0M` GS (`15k` iters, `rate-boost`, `schedule-scale`, RAM preload `--cache-items 3600`):
     ```powershell
     C:\d2m_cache\venv\Scripts\d2m-train.exe run "C:\d2m_cache\extracted\m2_1_0006_120s\manifest.json" `
       --poses "C:\d2m_cache\poses\m2_1_0006_120s\poses.json" `
       --drone-mask-path "C:\d2m_cache\poses\m2_1_0006_120s\drone_mask.npz" `
       --out "C:\d2m_cache\runs\m2_1_0006_120s" `
       --camera-mode single_lens --strategy mcmc --work-res 1024 --iters 15000 `
       --max-gaussians 2000000 --rate-boost 2.0 --rate-boost-steps 5000 --schedule-scale 0.5 `
       --importance-sampling --exposure-comp --exp-anchor-weight 0.05 --exp-offdiag-weight 1.0 `
       --cache-items 3600 --preload-cache
     ```
  4. Benchmark CUDA Foveated Renderer (`720p` & `1080p`, 60 frames) + `e6` comparator:
     ```powershell
     C:\d2m_cache\venv\Scripts\d2m-render.exe bench `
       --ply "C:\d2m_cache\runs\m2_1_0006_120s\splat.ply" `
       --path "C:\d2m_cache\runs\m2_1_0006_120s\path.json" `
       --out "C:\d2m_cache\runs\m2_1_0006_120s_render_bench" --frames 60
     C:\d2m_cache\venv\Scripts\python.exe -m d2m.bench.compare "C:\d2m_cache\runs\m2_1_0006_120s\train_benchmark.json"
     ```
  5. **Mandatory Visual Inspection (`read_file`, `MediaResolution="high"`):** Compare `eval_comparison.jpg` and `foveated_ab_comparison.jpg` directly against `m10_p5_ultra_0006_120s` and `spirula_0006_120s_render_bench`.
- **VRAM / Runtime Budget:** Total wall time **`<= 26 min`**, peak VRAM **`< 6,800 MB`**.

---

### Phase `M2.1.P5` — Closeout Report & Handoff to `M2.2`
- **Agenda:**
  1. `[NEW]` `docs/archive/milestones/M2_1_REPORT.md` using `MILESTONE_PLAYBOOK.md` Template B with verified L1–L5 results, side-by-side table (`V1 m10` vs `V2 M2.1` vs `Spirula SOTA` vs `Legacy e6`), honest failure notes, and handoff into `M2.2` (Bilateral Grid + Differentiable Skybox).
  2. Update `docs/archive/milestones/V2_ROADMAP.md` & `docs/archive/ROADMAP.md` status for `M2.1`.

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 Unit** | `tests/unit/test_m2_1_hwdecode.py`, `test_m2_1_dense_seed.py`, `test_m2_1_mcmc_and_schedule.py` | 100% pass, deterministic CPU tests |
| **L2 Math/Geom** | `rate_boost` LR ratios (`1` / `b` / `b²`), `noise_lr` invariance, dense triangulation reprojection/parallax filter | Exact numeric tolerances, zero NaN/Inf |
| **L3 CUDA/VRAM** | 200-step `MCMCStrategy` synthetic CUDA test + `SelectiveAdam` vs fused `Adam` check | Relocation fires, finite params, peak **`< 2,000 MB`** (smoke) / **`< 6,800 MB`** (real) |
| **L4 Real `.OSV` Integration** | `0006` `0–120 s` end-to-end (`osv-extract --hwaccel cuda` → `d2m-pose` → `d2m-train --strategy mcmc`) | Clean exit `0`, `extract <= 110 s`, **`>= 90k` dense pts**, `total <= 26 min` |
| **L5 Baseline Regression** | `d2m-render bench` + `d2m.bench.compare` + visual inspection vs `m10_p5_ultra_0006_120s`, `spirula_0006_120s` & `e6` | **`>= +1.2 dB exp`**, **`>= +0.05 SSIM`** vs `m10`; `Class Demo ★` untouched |

---

## 5. Expected Results & Quantitative Exit Gates (Pass/Fail)

- [ ] `osv-extract --hwaccel cuda` on `0006` `0–120 s` completes in **`<= 110 s`** (`>= 2.4×` faster than `V1`'s `270.2 s`) with exact frame parity (`PSNR >= 45 dB` vs CPU extract).
- [ ] `d2m-pose solve` outputs **`>= 90,000`** colored landmarks (`>= 3.6×` `V1`'s `25,034`), `Sampson <= 0.35 px`, `reproj <= 0.55 px`, in **`<= 5 min`**.
- [ ] `d2m-train --strategy mcmc` (`15k` iters, `2.0M` GS, `1024px`) finishes `extract + pose + train` in **`<= 26 min`** (vs `V1`'s `36m 39s`).
- [ ] Peak VRAM stays strictly **`< 6,800 MB`** (hard cap `7,200 MB`), zero NaNs, zero OOM crashes.
- [ ] Held-out quality beats `m10_p5_ultra_0006_120s` (`21.45 raw / 23.52 exp dB`, `SSIM 0.723 / 0.741`) by **`>= +1.2 dB exp-matched`** and **`>= +0.05 SSIM`** (target `>= 24.7 dB exp / >= 0.78–0.82 SSIM` *before* `M2.2`'s Bilagrid + Skybox).
- [ ] Visual inspection confirms sharper pine trees, railings, parked cars, and roof textures with fewer floaters than `m10_p5_ultra_0006_120s`.
- [ ] `1080p` CUDA Foveated Renderer achieves **`>= 120 FPS` `off` / `>= 180 FPS` `balanced`**.
- [ ] Full `pytest` passes (`>= 185` tests, `0` failed); pinned `Class Demo ★` (`m10_5_hero_0006_25s`) untouched.

---

## 6. Risks & Re-Plan Triggers

- **If** `2.0M` GS `MCMCStrategy` exceeds **`6,800 MB` VRAM** at `1024px` → **Stop and re-plan** (step down to `1.5M` GS or inspect `SelectiveAdam` vs fused `Adam` memory overhead).
- **If** `MCMC` `noise_lr` causes Gaussians to explode or PSNR drops `< 21.5 dB` raw → **Stop and re-plan** (ablate `noise_lr` `5e4` vs `5e5` and `mcmc_opacity_reg` `0.005` vs `0.01` on a `2,000`-step slice before full run).
- **If** `-hwaccel cuda` changes frame numbering vs CPU `select` filter → enforce automatic CPU fallback or keyframe timestamp verification.
- **If** `SelectiveAdam` crashes or diverges inside `MCMCStrategy._relocate_gs` / `_add_new_gs` → switch automatically to fused `torch.optim.Adam` for `strategy == "mcmc"` and verify parity in `L3` smoke test.
- **If** the same verification step fails twice → **Stop and escalate to planning.**
