# M4 Plan — Native Dual-Fisheye / Spherical Temporal 3DGS Engine (CUDA / `gsplat`)

> **Status:** Approved / Ready for Execution  
> **Depends On:** M1 (`M1_REPORT.md`: **PASS**), M2 (`M2_REPORT.md`: **PASS**), M3 (`M3_REPORT.md`: **PASS**)  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Target VRAM Ceiling:** `< 5,500 MB` (hard project cap: **`7,200 MB`**)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/ARCHITECTURE_SPEC.md`, `docs/archive/BLINDSPOTS_AND_TRAINING.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M3_REPORT.md`

### Verified Ground Truth (`gsplat 1.5.3` & M1–M3 Inputs)
* **Native `gsplat 1.5.3` CUDA API (inspected live in `C:\d2m_cache\venv`):**
  * `camera_model: Literal['pinhole', 'ortho', 'fisheye', 'ftheta']` — **native CUDA fisheye rasterizer** (zero 8-crop pinhole splitting!).
  * `with_ut: bool` — **native 3DGUT Unscented Transform** for wide `> 180°` fisheye lenses.
  * `radial_coeffs` (`[C, 4]` for fisheye `k1, k2, k3, k4`) — directly accepts M3's calibrated Kannala-Brandt `(k1, k2, 0, 0)`.
  * `render_mode`: supports `"RGB"`, `"RGB+D"`, `"RGB+ED"` (expected depth inside the same CUDA pass).
  * `sh_degree`: native SH degree `0..3`.
  * Strategies: `DefaultStrategy` (**opacity-reset `&`→`and` bug already patched in M0!**), `MCMCStrategy`.
* **Verified M1 / M2 / M3 Inputs on Disk:**
  * `C:\d2m_cache\extracted\m1_slice_30s\manifest.json`: `104` raw front (`top_zenith`) + `104` raw rear (`bottom_nadir`) `3840×3840` fisheye JPGs.
  * `C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json`: `208` compressed `float16` depth maps (`768×768`).
  * `C:\d2m_cache\poses\m3_slice_30s\poses.json` + `cameras.npz` (`w2c_top [104,4,4]`, `w2c_bot [104,4,4]`, `enu_origin_m`, `intrinsics [f=231.57, cx=383.49, cy=383.47, k1=0.00039, k2=-0.00047]`) + `sparse_points.npz` (`845` landmarks, `mean_reproj_px = 0.8274 px`).
* **Legacy Export Compatibility (`../drone360-gaussian-splatting/src/drone360/web_export.py`):**
  * Standard binary little-endian `splat.ply` (`x, y, z, f_dc_0..2, f_rest_*, opacity, scale_0..2, rot_0..3`, `SH_C0 = 0.28209479177387814`).
  * Compact `.splat` (32 bytes/Gaussian: `pos float32×3 | scale float32×3 | RGBA uint8×4 | quat uint8×4`, sorted by `-(scale.prod() * opacity)` for progressive web loading).
* **Baseline to Beat (`e6` legacy garage):** `62–66 min` COLMAP + `30,000` static `splatfacto` iters → `27.56 dB` PSNR / `0.909` SSIM / `0.274` LPIPS (`pin_memory` OOM at ~5,000 crops).

---

## 1. Objective & Scope

Build the **core CUDA Temporal 3D Gaussian Splatting Engine (`d2m-train`)** operating natively on **raw dual-fisheye images**:
1. Wrap `gsplat 1.5.3` native **`camera_model="fisheye"`** (`with_ut=True` / verified 3DGUT compatibility) directly on M3's calibrated `w2c_top`, `w2c_bot`, `K`, and `radial_coeffs`.
2. Initialize Gaussians from **M3's `845` triangulated landmarks + keyframe 0's M2 depth unprojection** (never random points!).
3. Train in **two fast phases**:
   * **Stage 1 (Temporal Incremental Seeding `t = 0 → N-1`):** Advance sequentially along the flight; render current Gaussians at keyframe `t`; detect **disoccluded / unobserved / high-error pixels** (`alpha < 0.5` or `L1 > thresh` inside `active_circle_mask(0.94)`); unproject M2 depth there to spawn new Gaussians only where needed (respecting `max_gaussians` cap).
   * **Stage 2 (Global Polish):** Ramp SH degree `0 → 1 → 2 → 3`, run `DefaultStrategy` densify/prune with **verified opacity-reset firing counter**, and optionally fine-tune poses with tiny `so3_exp` deltas.
4. Stream images **CPU/NVMe → GPU (1 image/step, bounded LRU cache)** to stay strictly under **`7,200 MB` peak VRAM** (target **`< 5,500 MB`**).
5. Evaluate on a **deterministic `10%` held-out split** (PSNR, SSIM, `eval_comparison.jpg` best/median/worst) and export **`splat.ply`**, **`scene.splat`**, **`path.json`** (for M8 route line & exact forward/reverse/speed follow camera!), and **`train_benchmark.json`**.

### Out of Scope (deferred to later milestones)
* Tier-1 `VisDom` / Tier-2 decoupled `Difix3D+` blindspot repair (**M5**).
* CUDA foveated ("tunnel vision") renderer (**M6**).
* FastAPI backend (**M7**) and React/TypeScript frontend (**M8**).
* **8-crop pinhole splitting** (explicitly forbidden!).

---

## 2. Interface Contracts & Artifacts

| Artifact / CLI | Producer | Consumer | Path / Schema |
|---|---|---|---|
| `src/d2m/gs/camera.py` | M4.P1.1 | M4, M5, M6 | `gsplat`-ready `viewmats`, `Ks`, `radial_coeffs [N,4]`, `active_circle_mask` |
| `src/d2m/gs/rasterizer.py` | M4.P1.2 | M4, M5, M6 | Native fisheye `gsplat.rasterization` wrapper (`RGB+ED`) + masked L1 + SSIM loss |
| `src/d2m/gs/init_points.py` | M4.P2.1 | M4.P3 | Depth + landmark hybrid `GaussianModel` initializer |
| `src/d2m/gs/temporal.py` | M4.P2.2 | M4.P3 | Incremental `t-1 → t` disocclusion / high-error Gaussian seeder |
| `src/d2m/gs/dataset.py` | M4.P3.1 | M4.P3, M4.P4 | Bounded-RAM streaming dataset + deterministic `10%` held-out eval split |
| `src/d2m/gs/trainer.py` | M4.P3.2 | M4.P5, M5 | `TemporalFisheyeGSTrainer` (`VRAMTracker(limit_mb=7200.0, enforce=True)`) |
| `src/d2m/gs/eval.py` | M4.P4.1 | M4.P5, M5 | Masked PSNR/SSIM evaluator + `eval_comparison.jpg` generator |
| `src/d2m/gs/export.py` | M4.P4.2 | M6, M7, M8 | `splat.ply` (SuperSplat compatible), `scene.splat` (32 B/Gaussian), `path.json` |
| `d2m-train run` CLI | M4.P5.1 | Users, M7 worker | Writes `splat.ply`, `scene.splat`, `path.json`, `eval_comparison.jpg`, `train_benchmark.json` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M4.P1 — Native Fisheye `gsplat` Adapter & Active-Circle Masked Losses

#### Sub-Phase M4.P1.1 — Camera Adapter & Projection Alignment Check
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/camera.py`:
     * Loads M3 `cameras.npz` + `poses.json`, converts to `gsplat`-compatible `viewmats [N,4,4]`, `Ks [N,3,3]` (`[[f,0,cx],[0,f,cy],[0,0,1]]`), `radial_coeffs [N,4]` (`[k1, k2, 0.0, 0.0]`), and cached `active_circle_mask(w, h, 0.94)` tensor.
     * Note: explicitly verifies whether `gsplat 1.5.3` `camera_model="fisheye"` matches M3's `project_kb` pixel coordinates (`< 1.0 px`) live on CUDA!
* **VRAM / Runtime Budget:** `< 50 MB` VRAM.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_fisheye_gsplat_align.py -v
  ```

#### Sub-Phase M4.P1.2 — Fisheye Rasterizer Wrapper & Masked L1 + SSIM Loss
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/rasterizer.py`:
     * `render_fisheye(...)` wrapping `gsplat.rasterization(..., camera_model="fisheye", with_ut=True, packed=True, render_mode="RGB+ED")` (gracefully verifies `with_ut` + `radial_coeffs` support on `gsplat 1.5.3`, documenting exact flags used).
     * Differentiable fast Gaussian-window `ssim_loss` (pure PyTorch `F.conv2d`, zero extra package deps!), `psnr_metric`, and `masked_photometric_loss = 0.8 * L1 + 0.2 * (1 - SSIM)` evaluated strictly inside `active_circle_mask(0.94)`.
* **VRAM / Runtime Budget:** `< 500 MB` VRAM.

---

### Phase M4.P2 — Depth-Seeded Initialization & Temporal `t-1 → t` Incremental Seeding

#### Sub-Phase M4.P2.1 — Hybrid Depth + Landmark `GaussianModel` Initializer
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/init_points.py`:
     * Initializes `means`, `quats`, `scales` (log-scales from local distance/FOV spacing), `opacities` (logit space, initial sigmoid `0.5`), `sh0` (from RGB via `SH_C0`), and `shN` (zero init for degree `1..3`) from:
       * M3's `845` triangulated 3D landmarks, **plus**
       * subsampled M2 depth-unprojected points from keyframe `0` (`front` + `rear`, stride e.g. `8 px` inside active circle) scaled by robust median depth anchor.
     * Enforces finite bounds and initial cap (e.g. `<= 60,000` seed Gaussians).
* **VRAM / Runtime Budget:** `< 300 MB` VRAM.

#### Sub-Phase M4.P2.2 — Temporal `t-1 → t` Disocclusion / High-Error Seeder
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/temporal.py`:
     * Given current `GaussianModel` and a newly introduced keyframe `t` (`rgb`, `depth_m`, `viewmat`, `K`, `radial`, `mask`):
       1. Renders `(pred_rgb, pred_alpha, pred_depth)` under `torch.no_grad()`.
       2. Computes `seed_mask = mask & ((pred_alpha < 0.5) | (abs(pred_rgb - rgb).mean(-1) > err_thresh))`.
       3. Subsamples `seed_mask` pixels, unprojects M2 `depth_m` into world coordinates, filters out extreme depths / duplicates, and appends new Gaussians (respecting `max_gaussians`, default `300_000`)!
* **VRAM / Runtime Budget:** `< 600 MB` VRAM.

---

### Phase M4.P3 — Bounded-RAM Streaming Dataset & `TemporalFisheyeGSTrainer`

#### Sub-Phase M4.P3.1 — Streaming Dual-Fisheye Dataset & Deterministic Eval Split
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/dataset.py`:
     * Deterministic `10%` held-out split (`kf_idx % 10 == 5` held out for evaluation; never leaked into training!).
     * Bounded-size CPU LRU cache (e.g., max `32` decoded images in RAM) — transfers **1 image per step** to CUDA (permanently eliminates legacy `pin_memory` OOM!).
     * Note: caches the working-resolution RGB (`768×768` default, matching M2 depth & M3 intrinsics).
* **VRAM / Runtime Budget:** `0 MB` idle VRAM; `< 10 MB` per step transfer.

#### Sub-Phase M4.P3.2 — `TemporalFisheyeGSTrainer` (Temporal + Global Polish + Opacity-Reset Guard)
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/trainer.py`:
     * Uses `gsplat.strategy.DefaultStrategy` with explicit reset counter hook logging how many times opacity reset actually fired (`opacity_resets_fired >= 1`!).
     * **Stage 1 (Temporal Growth):** Iterates keyframes sequentially (`t = 0 → N-1`), triggers `temporal_seed_from_frame` on unseen/high-error regions, runs short local optimization bursts per keyframe.
     * **Stage 2 (Global Polish):** Samples random training `(frame, lens)` views, ramps active SH degree `0 → 1 → 2 → 3`, applies masked `0.8 * L1 + 0.2 * (1 - SSIM)` + gentle depth-scale regularization (suppressing sky/cloud runaway scale!), optional tiny `so3_exp` pose polish.
     * Wraps training in `VRAMTracker(limit_mb=7200.0, enforce=True)` and calls `release_cuda_cache()` on completion.
* **VRAM / Runtime Budget:** **`< 5,500 MB` peak VRAM** (hard enforce `< 7,200 MB`).
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\cuda\test_gs_trainer_vram.py -v
  ```

---

### Phase M4.P4 — Held-Out Evaluator & Standard Exporters

#### Sub-Phase M4.P4.1 — Held-Out Evaluator & `eval_comparison.jpg`
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/eval.py`: evaluates all held-out views strictly inside `active_circle_mask(0.94)`, computes mean PSNR & SSIM, and writes `eval_comparison.jpg` showing **best / median / worst** `(real | rendered)` side-by-side panels.

#### Sub-Phase M4.P4.2 — Exporters (`.ply`, `.splat`, `path.json`)
* **Agenda:**
  1. `[NEW]` `src/d2m/gs/export.py`:
     * `export_ply(model, out_path, min_opacity=0.02)` — standard binary little-endian 3DGS `.ply` (opens in SuperSplat, LichtFeld, legacy viewers!).
     * `export_splat(model, out_path, min_opacity=0.02)` — compact 32-byte/Gaussian `.splat` sorted by `-(scale.prod() * opacity)` for progressive web loading.
     * `export_path_json(pose_manifest, out_path)` — exports `enu_origin_m`, per-keyframe timestamps, positions, and quaternions (`att_wxyz`) for M8's **3D route line + forward/reverse/variable-speed follow camera**!
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_gs_export_and_dataset.py -v
  ```

---

### Phase M4.P5 — Standalone `d2m-train` CLI & Real `m1_slice_30s` Training Run

#### Sub-Phase M4.P5.1 — CLI Entrypoint & First Full Dual-Fisheye CUDA Run
* **Agenda:**
  1. `[MODIFY]` `pyproject.toml` — add `d2m-train = "d2m.cli.train_gs:main"`.
  2. `[NEW]` `src/d2m/cli/train_gs.py`:
     * `d2m-train run <manifest.json> --depth <depth_manifest.json> --poses <poses.json> --out <dir> [--iters 6000] [--work-res 768] [--max-gaussians 300000] [--sh-degree 3]`
     * Writes `splat.ply`, `scene.splat`, `path.json`, `eval_comparison.jpg`, `train_benchmark.json`.
  3. Reinstall editable `d2m` (`d2m-train.exe`) and run on **`m1_slice_30s`** (`104` keyframes = `208` raw fisheye images, `~6,000` iterations total vs legacy `30,000`!).

---

### Phase M4.P6 — Review Level, Full 5-Layer Verification & M5 Handoff Closeout

* Execute all L1–L5 tests, **visually inspect `eval_comparison.jpg`** via `read_file`, run `d2m.bench.compare train_benchmark.json --baseline e6 --markdown`, verify `scripts\check_env.ps1`, and write `docs/archive/milestones/M4_REPORT.md` with exact handoff paths for **M5**.

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit** | `pytest tests/unit/test_gs_export_and_dataset.py -v` | `.ply` header/binary layout, `.splat` 32 B/Gaussian count & sort order, `path.json` schema, deterministic `10%` eval split, LRU bound | **100% pass** (plus all 67 M0–M3 tests green!) |
| **L2 — Math / Geom** | `pytest tests/math/test_fisheye_gsplat_align.py -v` | **`gsplat` `camera_model="fisheye"` projects known 3D points to the same pixels as M3's `project_kb`** (`< 1.0 px`), finite autograd on Gaussian params, SSIM/PSNR exactness (`SSIM(x,x)==1.0`) | Exact alignment & finite grads |
| **L3 — CUDA & VRAM** | `pytest tests/cuda/test_gs_trainer_vram.py -v` | Mini training run on CUDA verifying **`peak_vram_mb < 5,500 MB`** (hard `< 7,200 MB`), opacity reset fires, zero NaN/Inf, VRAM released cleanly | Exit `0`, `< 5,500 MB` |
| **L4 — Real `.OSV` Integration** | `d2m-train run` on `m1_slice_30s` + `tests/integration/test_gs_train_real.py` | Produces `splat.ply`, `scene.splat`, `path.json`, `eval_comparison.jpg`, `train_benchmark.json`; finite held-out PSNR/SSIM; **visual check of real vs rendered!** | Exit `0`, coherent sharp renders |
| **L5 — Baseline Regression** | `d2m.bench.compare` `train_benchmark.json` vs `e6` + full `pytest -v` + `check_env.ps1` | Dramatically faster end-to-end vs `e6` (`62–66 min` SfM + `30k` train); zero regression on M0–M3 | All tests green, `OVERALL : PASS` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
1. `& "C:\d2m_cache\venv\Scripts\d2m-train.exe" run "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --depth "C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json" --poses "C:\d2m_cache\poses\m3_slice_30s\poses.json" --out "C:\d2m_cache\runs\m4_slice_30s"`
2. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v` (all M0–M4 tests green)
3. `& "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.compare "C:\d2m_cache\runs\m4_slice_30s\train_benchmark.json" --baseline e6 --markdown`
4. `scripts\check_env.ps1` (`OVERALL : PASS`)

### Tier 2 — Agent Self-Review Checklist
- [ ] **Zero 8-crop pinhole conversion** anywhere in `src/d2m/gs/`.
- [ ] **Native `gsplat` fisheye pixel alignment** verified directly against M3 `project_kb` (`< 1.0 px`)!
- [ ] **Streaming dataset** never pins all images in VRAM.
- [ ] **Opacity reset verified** (`opacity_resets_fired >= 1` logged).
- [ ] **Peak VRAM `< 7,200 MB`** (target `< 5,500 MB`) on RTX 4070.
- [ ] **Visual inspection of `eval_comparison.jpg`** performed via `read_file`.
- [ ] **`path.json`** includes `enu_origin_m`, timestamps, positions, and quaternions for M8.

### Tier 3 — Human / Lead Approval Gate (Before Starting M5)
Present `docs/archive/milestones/M4_REPORT.md` + `eval_comparison.jpg` to the user and confirm:
1. Rendered held-out fisheye views clearly match the real building, parking lot, cars, and trees!
2. Held-out PSNR / SSIM, total runtime (M1+M2+M3+M4), and peak VRAM decisively beat the legacy workflow direction.
3. Explicit green light to plan **M5 (Two-Tier Blindspot & Off-Path Quality Engine)**.

---

## 6. Agent Execution Instructions

1. **Execute strictly in phase order:** `M4.P1 → M4.P2 → M4.P3 → M4.P4 → M4.P5 → M4.P6`.
2. **Verify `gsplat` fisheye projection convention FIRST (in `M4.P1.1`)** before writing the trainer! Confirm whether `radial_coeffs` sign/order matches Kannala-Brandt `(k1, k2, 0, 0)` and whether `with_ut=True` works cleanly with `packed=True` and `render_mode="RGB+ED"` on `gsplat 1.5.3` Windows wheel.
3. **Stream 1 image/step from CPU LRU cache** — never put all 208 images onto CUDA at once.
4. **Always include `VRAMTracker(limit_mb=7200.0, enforce=True)`** around training.
5. **STOP & ESCALATE** if held-out PSNR stays `< 20 dB`, `gsplat` fisheye throws unsupported kernel error twice, or VRAM exceeds `7,200 MB`.

---

## 7. Exit Gates (Pass / Fail Checklist)

- [ ] `gsplat 1.5.3` native `camera_model="fisheye"` verified to match M3 `project_kb` (`< 1.0 px`).
- [ ] Temporal `t-1 → t` disocclusion seeder + `DefaultStrategy` opacity-reset counter (`>= 1`) working.
- [ ] Real `m1_slice_30s` training completes cleanly with **`peak_vram_mb < 7,200 MB`** (target `< 5,500 MB`).
- [ ] `splat.ply`, `scene.splat`, `path.json`, `eval_comparison.jpg`, and `train_benchmark.json` written and valid.
- [ ] Visual inspection of `eval_comparison.jpg` shows recognizable, coherent 3D reconstruction on real footage.
- [ ] All M0–M4 tests pass (`pytest -v` green, `check_env.ps1` green).
- [ ] `docs/archive/milestones/M4_REPORT.md` written with handoff notes for M5.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| `gsplat 1.5.3` Windows wheel does not support `with_ut=True` combined with `camera_model="fisheye"` or `render_mode="RGB+ED"` | Test `with_ut=False` (native fisheye Jacobian path in `gsplat 1.5.3`) and/or separate `"RGB"` render mode; document exact tested combination in `M4_REPORT.md`. |
| Sky/clouds in `top_zenith` lens spawn huge far-away floaters | Clamp max seed depth (`<= 60 m`), add slight opacity/scale regularization, and defer full sky/floater suppression to M5 `VisDom`. |
| Training time exceeds expectation on `768×768` | Profile per-iter ms first; check `packed=True` & Gaussian cap (`200k–300k`) before changing resolution. |
| Peak VRAM approaches `7,000 MB` | Lower `max_gaussians`, disable image GPU caching, and trigger `release_cuda_cache()` after Stage 1. |
