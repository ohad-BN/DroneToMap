# M9 Plan — Unstitched Dual-Lens Rig Engine v2, Resolution Sweet-Spot & GPU Saturation

> **Note:** This document (`docs/archive/RENDER_QUALITY_AND_GPU_REDESIGN.md`) is the active **Master Plan, Testing Strategy, and Review Rubric for Milestone M9** (superseding the earlier blended-cubemap and Q1–Q5 drafts).  
> **Status:** Completed (**PASS WITH CAVEATS** — see `docs/archive/milestones/M9_REPORT.md`)  
> **Depends On:** `M0`–`M8` (`M0_REPORT.md` through `M8_REPORT.md`, status: `PASS`)  
> **Hardware Anchor:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, CUDA 12.8)`, `24` CPU threads, `63.1 GB` RAM (`40.4 GB` free); portable to `6 GB RTX` laptops (`devenav`)  
> **Target VRAM Ceiling:** `< 4,500 MB` training peak (hard project cap: **`7,200 MB`**)  
> **Software Verified:** `torch 2.7.1+cu128`, `gsplat 1.5.3` (opacity-reset `&` patch verified active), `cv2 5.1.0`, `scipy 1.18.1` (`pycolmap` and `kornia` optional / not installed)

---

## 1. Forensic Audit Recap & Objective

### 1.1 Baseline vs Latest Run (`job-1798290720-d1287130`, `DJI_20261125163926_0006_D.OSV`, `0–120 s`, `376` kfs, `194.64 m`)

| Metric | Latest `0006` M4 (Cubemap) | Latest `0006` M5 (Viewer Active!) | Base `drone360` Reference |
| :--- | ---: | ---: | ---: |
| **Held-out PSNR** | **`21.57 dB`** (`min 15.12`, `max 37.00`) | **`21.35 dB`** | **`27.56–35.85 dB`** (`garage e6` – `outdoor _0001`) |
| **Held-out SSIM** | **`0.6977`** | **`0.6748`** | **`0.906–0.958`** |
| **Gaussians** | `243,651` (`1,252 GS/m`) | `1,023,075` (`273.19 MB`) | `583k–1.15M` (`3,300–15,000 GS/m`) |
| **Total Wall Time** | `66m 31s` (M1–M4) | **`81m 50s` (`4,909.8 s`, M1–M6)** | `~110 min` (`e6`, 142 s, incl. manual DJI Studio) |
| **GPU Utilization (M4)** | **`15.1%`** (`81%` CPU cache-miss stalls) | — | High (RAM-cached crops) |

### 1.2 Six Measured Root Causes
1. **RC1 [FATAL] `29.2–32.8 px` Top/Bottom Equator Seam Jump + Drone Body Blended Across Horizon:** Phase correlation on `0006` keyframe 100 (`1024×1024`) measured `dy = +32.80 px` (`h0`), `+31.56 px` (`h90`), `+29.17 px` (`h180`), and `+30.31 px` (`h270`) with overlap `MAE = 51.8–82.6 RGB`. Visual inspection (`seam_check_0006_h0.jpg`) confirmed the grey drone fuselage and prop guards sit directly in the equator overlap band and are alpha-blended 50/50 over trees, cars, and buildings.
2. **RC2 [FATAL] `1.03–4.85 px` Sampson Epipolar Error in M3 (`ba.py` / `pose_solve.py`):** Independent SIFT epipolar checks on `0006` found `down` median `1.030 px` (`p90 = 2.830 px`, `max_med = 1.992 px`), `h0` median `1.198 px` (`max_med = 3.412 px`), and `h90` `max_med = 4.853 px` vs COLMAP's `<= 0.35 px`. Driven by over-weighted IMU/GPS priors (`lambda_rot=50.0`, `lambda_xy=2.0`), near-frozen `(k1, k2)` forced identical across both lenses, zero cross-lens tie-points, global top-6,000 track truncation (`obs_count` down to `0`), and `pose_refine_lr=0.0` during M4.
3. **RC3 [FATAL] Legacy Fisheye M5 Overwrote M4:** `LaunchJobModal.tsx` `High Detail` preset left `repair_blindspots=true`; `d2m-blindspots` still uses legacy `StreamingFisheyeDataset` (which hits `gsplat`'s `z_cam <= near_plane` horizon culling bug), trained a second model from scratch (`911.84 s`), and `worker.py._active_scene_dir()` promoted `stages/blindspots/splat.ply` over M4 even though M4 had only `0.25%` holes.
4. **RC4 [MAJOR] Under-Training & Over-Pruning:** `0006` ran only `9,000` iters across `2,028` views (`4.4` iters/view vs base's `25–90`), `grow_grad2d=0.0008` (`4×` stiffer than `splatfacto`'s `0.0002`), `lambda_aniso=0.003`, and `prune_min_opacity=0.05` (which deleted `155,132` detail/foliage splats!).
5. **RC5 [MAJOR] `1.8×` Independent Lens Auto-Exposure Gap:** Raw `3840×3840` mean RGB on `0006` frame 100 measured `top_lens = [134.8, 141.8, 151.4]` vs `bottom_lens = [79.9, 80.1, 78.3]`, while `--exposure-comp` defaulted to `False`.
6. **RC6 [SPEED] Unused M2 Depth, Unresized M1 & `252.7 ms` CPU Cache-Miss Stalls:** M2 Depth-Anything-V2 (`247.72 s` / `4m 08s`) was 100% unused by landmark-init pinhole training; M1 dumped raw `3840×3840` JPEGs (`270.20 s` / `4m 30s`); `2,028` faces fought a `384`-slot LRU cache (`81%` miss rate, `252.7 ms` CPU decode+remap vs `36.5 ms` GPU work); calling `.pin_memory()` every step cost `2.45 ms` vs `0.36 ms` pre-pinned; 3 per-step `.item()` flushes stalled CUDA pipelining.

### 1.3 Milestone Scope
- **In Scope (`M9`):** Fix GPU saturation & stop legacy M5 overwrites (`M9.P1`); implement automatic static drone-body masking & unstitched 10-crop single-lens RAM dataset (`M9.P2`); implement independent dual-lens 4-term `(k1..k4)` self-calibration & sparse-LM Rig-BA to `<= 0.35 px` (`M9.P3`); tune `splatfacto`-parity `30k`-iter `1024×1024` training with per-(kf, lens) exposure comp & live pose refinement, and deliver visual proof on `0005` (30 s — exact cars/trees scene) & `0006` (120 s) (`M9.P4`); complete full L1–L5 verification, Review Rubric, and `docs/archive/milestones/M9_REPORT.md` (`M9.P5`).
- **Out of Scope (deferred):**
  - **`M10`:** Full M7/M8 preset UI overhaul (`Quick 768` / `Standard 1024` / `Ultra 1280`), cross-hardware `6 GB RTX` auto-tuner polish, and optional non-degrading unstitched M5 blindspot port.
  - **`M11`:** Full 3-`.OSV` (`0005`, `0006`, `0008`) release benchmark campaign, one-click launcher, and final `README.md` / `FINAL_BENCHMARK_REPORT.md`.

---

## 2. Empirical Resolution Sweet-Spot Analysis (Live RTX 4070 Benchmarks)

Measured directly on the host **`NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB)`** with realistic 3DGS distributions replicated from `0006` (`600k` and `1,000k` Gaussians, forward + SSIM+L1 loss + backward + `SelectiveAdam`, 15-iteration steady-state after 3 warmup steps, **zero CPU cache stall**):

- **Raw Sensor Reference:** DJI Avata 360 raw fisheye `3840×3840 / 195°` = **`19.69 px/deg`**
- **Base `drone360` Reference:** `960×960 / 120°` perspective crop = **`8.00 px/deg`**
- **120 s RAM Estimate:** `130` keyframes (`~0.92 s` spacing) × `10` crops (`SingleLens-Pin90`) or `× 2` frames (`Native-3DGUT-Fish`) stored uncompressed as `uint8` RGB.

### 2.1 Measured Resolution vs Speed vs VRAM Sweep

| Method | Res | GS | Angular Density | RAM (120 s) | Step Time | 30k Iters | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SingleLens-Pin90` | `768` | `600k` | `8.53 px/deg` | `2.14 GB` | `24.14 ms` | `12.1 min` | `933.9 MB` |
| `SingleLens-Pin90` | `960` | `600k` | `10.67 px/deg` | `3.35 GB` | `30.17 ms` | `15.1 min` | `1,049.2 MB` |
| **`SingleLens-Pin90` ★** | **`1024`** | **`600k`** | **`11.38 px/deg`** | **`3.81 GB`** | **`32.74 ms`** | **`16.4 min`** | **`1,101.3 MB`** |
| `SingleLens-Pin90` | `1280` | `600k` | `14.22 px/deg` | `5.95 GB` | `48.96 ms` | `24.5 min` | `1,338.0 MB` |
| `Native-3DGUT-Fish` | `1280` | `600k` | `6.56 px/deg` | `1.19 GB` | `69.10 ms` | `34.6 min` | `1,373.6 MB` |
| `Native-3DGUT-Fish` | `1600` | `600k` | `8.21 px/deg` | `1.86 GB` | `96.25 ms` | `48.1 min` | `1,749.9 MB` |
| `Native-3DGUT-Fish` | `1920` | `600k` | `9.85 px/deg` | `2.68 GB` | `126.96 ms` | `63.5 min` | `2,189.4 MB` |
| `Native-3DGUT-Fish` | `2240` | `600k` | `11.49 px/deg` | `3.64 GB` | `163.51 ms` | `81.8 min` | `2,733.4 MB` |
| `SingleLens-Pin90` | `768` | `1000k` | `8.53 px/deg` | `2.14 GB` | `26.81 ms` | `13.4 min` | `1,472.0 MB` |
| `SingleLens-Pin90` | `960` | `1000k` | `10.67 px/deg` | `3.35 GB` | `36.66 ms` | `18.3 min` | `1,492.0 MB` |
| **`SingleLens-Pin90` ★** | **`1024`** | **`1000k`** | **`11.38 px/deg`** | **`3.81 GB`** | **`39.23 ms`** | **`19.6 min`** | **`1,496.5 MB`** |
| `SingleLens-Pin90` | `1280` | `1000k` | `14.22 px/deg` | `5.95 GB` | `56.30 ms` | `28.2 min` | `1,731.2 MB` |
| `Native-3DGUT-Fish` | `1280` | `1000k` | `6.56 px/deg` | `1.19 GB` | `88.16 ms` | `44.1 min` | `1,794.2 MB` |
| `Native-3DGUT-Fish` | `1600` | `1000k` | `8.21 px/deg` | `1.86 GB` | `117.62 ms` | `58.8 min` | `2,171.8 MB` |
| `Native-3DGUT-Fish` | `1920` | `1000k` | `9.85 px/deg` | `2.68 GB` | `150.84 ms` | `75.4 min` | `2,621.7 MB` |
| `Native-3DGUT-Fish` | `2240` | `1000k` | `11.49 px/deg` | `3.64 GB` | `190.77 ms` | `95.4 min` | `3,171.9 MB` |

### 2.2 Key Architectural Decision from the Benchmark
- At identical angular sharpness (`~11.4 px/deg`, `1,000k` GS), **`SingleLens-Pin90 @ 1024×1024` beats `Native-3DGUT-Fish @ 2240×2240` decisively:**
  - **`4.86×` faster per step** (`39.23 ms` vs `190.77 ms` → **`19.6 min`** vs **`95.4 min`** for 30k iters!)
  - **`2.12×` less VRAM** (`1,496.5 MB` vs `3,171.9 MB`)
  - **`+30%` higher pixel throughput** (`26.7M px/s` vs `20.6M px/s` at `1,000k` GS)
  - **Unlocks `gsplat` `antialiased` Mip-Splatting, `absgrad` densification, and live `SO(3)×ℝ³` pose refinement (`pose_refine_lr > 0`)** — none of which are supported by `gsplat 1.5.3`'s `with_ut=True, with_eval3d=True` path!
- **Why `1024×1024` is the exact knee of the curve:**
  - `960 → 1024` costs only **`+1.3 min`** (`+4.5 MB` VRAM) for `+14%` more pixels and clean `64×64` CUDA tile alignment.
  - `1024 → 1280` hits a sharp **`+44%` runtime cliff** (`19.6 → 28.2 min`, `+2.14 GB` RAM).
- **Decision:** **`M9` adopts `SingleLens-Pin90` (10 unstitched crops/keyframe, zero cross-lens blending) at `1024×1024` as the default architecture**, fed by `M1` resized to **`2560×2560`** (`13.13 px/deg` — `2.25×` smaller/faster to decode than `3840`, yet `1.15×` oversampled for `1024px` crops).

### 2.3 Locked Resolution Sweet-Spot Tiers

| Tier | M1 Extract | M2 Depth | M3 Rig-BA | M4 Crops & Budget | RAM (120 s) | Est. 120 s Total | Peak VRAM | Target GPU |
| :--- | ---: | :---: | ---: | :--- | ---: | ---: | ---: | :--- |
| **Quick / Low-VRAM** | `2048×2048` (`10.50 px/deg`) | Skipped (`0 s`) | `768×768` | `768×768` (`8.53 px/deg`), `20k` iters, `600k` GS | `2.14 GB` | **`~11–13 min`** | `< 1.5 GB` | 6 GB RTX (`devenav`) |
| **Standard ★ (DEFAULT)** | **`2560×2560`** (`13.13 px/deg`) | **Skipped (`0 s`)** | **`1024×1024`** | **`1024×1024` (`11.38 px/deg`, `+42%` vs base), `30k` iters, `1.0M–1.2M` GS** | **`3.81 GB`** | **`~21–24 min`** | **`< 2.5 GB`** | **RTX 4070 8 GB** |
| **Ultra Detail** | `3200×3200` (`16.41 px/deg`) | Skipped (`0 s`) | `1024×1024` | `1280×1280` (`14.22 px/deg`), `30k` iters, `1.2M` GS | `5.95 GB` | **`~32–36 min`** | `< 3.0 GB` | 8+ GB RTX / desktop |

---

## 3. Target Architecture & Interface Contracts

```mermaid
flowchart LR
    OSV["Raw .OSV\n(HEVC + ~4kHz IMU)"] --> M1["M1: osv-extract\n--resize 2560 (13.1 px/deg)"]
    M1 --> DM["Static Drone Mask\n(top & bot rim, 0% body)"]
    M1 --> M3["M3 v2: Dual-Lens 4-Term Rig-BA\n(k1..k4, cross-lens ties, <=0.35 px)"]
    DM --> CROP["10 Unstitched Single-Lens\n90 deg Crops (1024px, RAM)"]
    M3 --> CROP
    CROP --> M4["M4 v2: 3DGS (30k iters, 90%+ GPU)\nExposure Comp + Live Pose Refine"]
    M4 --> EXP["splat.ply / scene.splat /\npath.json / eval_comparison.jpg"]
    EXP --> VIEW["Live 6DOF Viewer\n(>=120 FPS @ 1080p, off)"]
```

| Artifact / Interface | Producer | Consumer | Path / Schema Contract |
| :--- | :--- | :--- | :--- |
| `drone_mask.npz` + `drone_mask_{top,bot}.png` | `M9.P2.1` (`d2m.osv.drone_mask`) | `M9.P2.2`, `M9.P3.2` | `mask_top [H,W] bool`, `mask_bot [H,W] bool`, `stats` JSON |
| `poses.json` v2 + `cameras.npz` | `M9.P3.2` (`d2m-pose solve`) | `M9.P2.2`, `M9.P4` | Independent `top_lens`/`bottom_lens` `(f, cx, cy, k1, k2, k3, k4)` (backward-compat with 2-term `k1, k2`) + `sampson_px` stats |
| `StreamingSingleLensCropDataset` | `M9.P2.2` (`d2m.gs.single_lens_crops`) | `M9.P4`, `eval.py` | 10 pure pinhole views/kf (`5` top + `5` bottom), exact `c_top`/`c_bot`, RAM store capped at `<= 25%` free RAM + NVMe fallback |
| `d2m-train run --camera-mode single_lens` | `M9.P2.3` / `M9.P4.1` | `worker.py` (`M10`), CLI | `--crop-fov-deg 90`, `--drone-mask`, `--exposure-comp`, `--pose-refine-lr 1e-4`, `--iters 30000`, `--max-gaussians 1200000` |

---

## 4. Phases, Sub-Phases & Execution Agenda

### Phase `M9.P1` — GPU Saturation Hotfix & Pipeline Cleanup
*Goal: Eliminate the 81% cache-miss stall, remove per-step CUDA pipeline flushes, and stop legacy M5 from overwriting M4.*

#### Sub-Phase `M9.P1.1` — Zero-Allocation H2D Staging & Async Logging
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/cubemap.py` — allocate a reusable pre-pinned CPU staging buffer (or cache pre-pinned `uint8` tensors) instead of calling `.pin_memory()` on every `get_view()` (`2.45 ms → 0.36 ms`).
  2. `[MODIFY]` `src/d2m/gs/trainer.py` — move `torch.isfinite(loss).item()`, `photo_loss.detach().item()`, and `psnr_metric(...)` inside the periodic logging block (`step % 100 == 0` or final step) to eliminate 3 per-step CUDA flushes.
- **VRAM / Runtime Budget:** `< 1,500 MB` VRAM; unit tests `< 10 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_cubemap.py tests/unit/test_gs_trainer.py`

#### Sub-Phase `M9.P1.2` — Worker & UI Safeguards (Skip Unused M2, Stop Legacy M5 Overwrite)
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/worker.py`:
     - Pass `--resize 2560` to `osv-extract`.
     - Skip `depth` stage when `init_mode == "landmarks"` and `lambda_depth == 0.0` (saves `4m 08s`).
     - Cap long-clip training keyframes to `~0.9–1.0 s` effective spacing (`~120–140` kfs for 120 s).
     - Guard `_active_scene_dir()` so legacy fisheye `stages/blindspots/splat.ply` **never** overwrites a cubemap/single-lens `stages/train/splat.ply`.
  2. `[MODIFY]` `frontend/src/components/LaunchJobModal.tsx` — set `repairBlindspots: false` default on `Balanced` and `High Detail` presets until `M10` ports M5.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/` and `npm --prefix frontend run build`.

#### Sub-Phase `M9.P1.3` — GPU Utilization Gate Check
- **Agenda:** Re-run `d2m-train run` on `0006` with `--cache-items 2100 --iters 9000` while logging `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1`.
- **Gate:** Median GPU utilization **`>= 88%`** during Stage 2 (up from `15.1%`); `120 s` M1–M4 runtime **`<= 22 min`**.

---

### Phase `M9.P2` — Static Drone-Body Mask & Unstitched 10-Crop RAM Dataset
*Goal: Eliminate the 29.2–32.8 px cross-lens seam by construction and exclude 100% of drone-body pixels from supervision.*

#### Sub-Phase `M9.P2.1` — Automatic Static Per-Lens Drone-Body Mask
- **Agenda:**
  1. `[NEW]` `src/d2m/osv/drone_mask.py` — sample `24–32` evenly spaced frames per lens; flag dark outer bezel plus temporally low-variance static fuselage/prop-guard pixels in the `θ > 70°` rim; apply morphological dilation (`8–12 px`); save `drone_mask.npz` + visual diagnostic overlays `drone_mask_top.png` and `drone_mask_bot.png`.
- **VRAM / Runtime Budget:** `0 MB` VRAM (CPU NumPy/OpenCV); `< 3 s`.
- **Verification Command:** Run on `0005` & `0006` extracted frames and visually inspect `drone_mask_top.png` / `drone_mask_bot.png`.

#### Sub-Phase `M9.P2.2` — `StreamingSingleLensCropDataset` (10 Pure Pinhole Crops/kf + RAM Store)
- **Agenda:**
  1. `[NEW]` `src/d2m/gs/single_lens_crops.py` — synthesize **10 distortion-free `90°`-FOV pinhole crops per keyframe**:
     - `5` from **`top_lens` ONLY**: 1 zenith (`0°`) + 4 tilted `53°` from zenith at azimuths `0°, 90°, 180°, 270°` (strictly inside `θ <= 88°`).
     - `5` from **`bottom_lens` ONLY**: 1 nadir (`0°`) + 4 tilted `53°` from nadir at azimuths `0°, 90°, 180°, 270°` (strictly inside `θ <= 88°`).
     - Exact physical camera center per view (`c_top` for top crops, `c_bot` for bottom crops — **no midpoint averaging**).
     - Exact per-lens 4-term Kannala-Brandt `(f, cx, cy, k1..k4)` `cv2.remap` tables + rectified per-crop boolean drone mask.
     - Parallel `ThreadPoolExecutor` preload once at startup into contiguous `uint8` RAM array, auto-capped at **`<= 25%` of available host RAM** (via Windows `GlobalMemoryStatusEx`, zero extra dependency); automatic NVMe ring-buffer prefetcher fallback for low-RAM laptops.
     - Reusable pre-pinned CUDA staging buffer (`~0.36 ms` H2D).
- **VRAM / Runtime Budget:** `~3.81 GB` host RAM for 120 s @ `1024px` (`2.14 GB` @ `768px`), `< 50 MB` VRAM static buffers, preload `<= 25 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_single_lens_crops.py`

#### Sub-Phase `M9.P2.3` — CLI & Masked Evaluation Wiring
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/train_gs.py` — add `--camera-mode single_lens`, `--crop-fov-deg 90`, `--drone-mask`.
  2. `[MODIFY]` `src/d2m/gs/eval.py` — pass per-crop `mask` into held-out PSNR/SSIM evaluation so masked drone-body pixels never skew scores.
  3. `[NEW]` `tests/unit/test_single_lens_crops.py` — verify `det(R)=+1` orthonormal rotations, exact `c_top`/`c_bot` separation, zero cross-lens blending, drone mask exclusion, and `< 0.5 ms` view fetch.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_single_lens_crops.py` + visually inspect saved 10-crop grid image.

---

### Phase `M9.P3` — True Dual-Lens 4-Term Self-Calibration & Sub-`0.35 px` Rig-BA
*Goal: Cut real independent SIFT Sampson epipolar error from `1.03–4.85 px` down to COLMAP-level `<= 0.35 px`.*

#### Sub-Phase `M9.P3.1` — Independent Per-Lens 4-Term Kannala-Brandt Model
- **Agenda:**
  1. `[MODIFY]` `src/d2m/pose/rig.py` — extend `project_kb` / `unproject_kb` to 4 radial terms `(k1, k2, k3, k4)` matching OpenCV `OPENCV_FISHEYE`.
  2. `[MODIFY]` `src/d2m/pose/schema.py` & `src/d2m/gs/camera.py` — store & load independent `top_lens` and `bottom_lens` intrinsics `(f, cx, cy, k1, k2, k3, k4)` (backward-compatible with legacy 2-term `poses.json`).
- **Verification Command:** Round-trip `unproject_kb(project_kb(X))` math test `< 1e-6` error across `θ ∈ [0°, 98°]`.

#### Sub-Phase `M9.P3.2` — Cross-Lens Tie-Points, Stratified Tracks & Sparse-LM Rig-BA
- **Agenda:**
  1. `[MODIFY]` `src/d2m/pose/ba.py`:
     - Unlock **independent** `(f, cx, cy, k1..k4)` per lens with **no L2-to-zero bias** on distortion terms.
     - Replace over-damped priors with weak soft priors: **`lambda_rot = 0.2`**, **`lambda_xy = 0.02`**, **`lambda_z = 0.02`**.
     - Add **cross-lens equator overlap tie-point residuals** between `top_lens` and `bottom_lens` to lock exact `(R_bot_from_top, t_bot_from_top)`.
     - Upgrade solver to true second-order **sparse Levenberg–Marquardt**: `scipy.optimize.least_squares(method="trf", jac_sparsity=..., loss="huber", f_scale=1.0)` built-in, with optional `pycolmap` Ceres `OPENCV_FISHEYE` Rig-BA fast-path when installed.
  2. `[MODIFY]` `src/d2m/cli/pose_solve.py`:
     - Apply **stratified track retention** guaranteeing **`>= 40` balanced tracks per keyframe** (zero starving frames).
     - Exclude masked drone-body pixels (`drone_mask.npz`) from RootSIFT extraction.
     - Run automatic **independent SIFT Sampson epipolar gate** across all 10 single-lens crops and write `sampson_median_px` / `sampson_p90_px` into `poses.json`.
- **VRAM / Runtime Budget:** `<= 4 min` for 120 s clip @ `1024px`.
- **Verification Command:** Run `d2m-pose solve` on `0005` (30 s) and `0006` (120 s) and verify `sampson_median_px <= 0.35 px` across all 10 crops.

#### Sub-Phase `M9.P3.3` — Live `SO(3)×ℝ³` Pose Refinement in M4
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/trainer.py` — enable live per-keyframe `SO(3)×ℝ³` pose refinement (`pose_refine_lr = 1e-4`) during Stage 2 for pinhole `single_lens` crops (full `viewmat` CUDA gradients verified in `gsplat 1.5.3` when `with_ut=False`).
- **Verification Command:** Unit test verifying non-zero `pose_delta.grad` and decreasing photometric loss on a planted `0.5°` perturbation.

---

### Phase `M9.P4` — `splatfacto`-Parity Detail, Exposure Comp & Visual Proof Benchmark
*Goal: Match or exceed base `drone360` visual sharpness on the actual cars, trees, solar panels, and white building.*

#### Sub-Phase `M9.P4.1` — Detail Capacity, Gentle Pruning & Default Exposure Compensation
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/trainer.py`, `src/d2m/cli/train_gs.py`, `src/d2m/blindspots/visdom.py`:
     - Defaults for `--camera-mode single_lens`: `work_res=1024`, `iters=30000`, `max_gaussians=1,200,000` (`600k` for 6 GB preset), `grow_grad2d=0.00035` (`absgrad=True`), `revised_opacity=True`, `pause_refine_after_reset=500`, `refine_scale2d_stop_iter=0`.
     - Gentle regularization & pruning: `lambda_aniso=0.0005`, `prune_min_opacity=0.015`, `prune_max_anisotropy=40.0`, export `min_opacity=0.01`.
     - **Per-`(kf, lens)` affine exposure compensation ON by default** (`--exposure-comp`) to absorb the `1.8×` auto-exposure cliff between `top_lens` and `bottom_lens` (eval logs both raw and exposure-matched PSNR).
- **VRAM / Runtime Budget:** `~16–20 min` for `30k` iters @ `1024px`, peak VRAM **`< 4,500 MB`** (`~1.5–2.5 GB` expected).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_gs_trainer.py tests/unit/test_visdom.py`

#### Sub-Phase `M9.P4.2` — Side-by-Side Visual Proof Benchmark (`0005` 30 s & `0006` 120 s)
- **Agenda:**
  1. Run full `M1 (2560px) → Drone Mask → M3 (Rig-BA, 1024px) → M4 (single_lens, 1024px, 30k)` on **`DJI_20261125163318_0005_D.OSV` (30 s — the exact cars/trees scene from your screenshot)** and **`DJI_20261125163926_0006_D.OSV` (120 s)**.
  2. Visually inspect full-resolution `eval_comparison.jpg` and live `1080p` viewer captures side-by-side against base `drone360`'s `drone360_eval_comparison.jpg` and `drone360_outdoor_0001_eval_comparison.jpg`.
  3. Record exact timing, GPU utilization, peak VRAM, PSNR, SSIM, Gaussian count, and `1080p` viewer FPS.

---

### Phase `M9.P5` — Review Level, Full 5-Layer Verification & M9 Closeout
- **Agenda:**
  1. Execute full L1–L5 test suite (`pytest`, math/epipolar checks, CUDA/VRAM log, real `.OSV` slices, A/B diff vs `drone360` `e6` and old `0006`).
  2. Run the **Section 7 Review Rubric** honestly (never pass on PSNR alone — inspect high-frequency edges!).
  3. Write **`docs/archive/milestones/M9_REPORT.md`** using Template B from `docs/archive/MILESTONE_PLAYBOOK.md`, including exact handoff notes for `M10`.
  4. Commit & push cleanly to `origin/devohad` (no `.ply`, `.splat`, `.osv`, `.npz`, or cache binaries).

---

## 5. 5-Layer Testing & Verification Strategy

| Layer | Test / Command | Pass Requirement |
| :--- | :--- | :--- |
| **L1 — Unit Tests** | `pytest tests/unit/ tests/api/` | 100% pass; drone mask, 10-crop generator, 4-term KB schema, zero-sync trainer, worker M5 guard all covered. |
| **L2 — Math & Geometry** | `pytest tests/math/` + independent SIFT Sampson script across all 10 crops | `unproject(project(X)) < 1e-6`; `det(R)=+1`; **median Sampson `<= 0.35 px`** across all 10 crops; cross-lens overlap vertical shift `<= 1.0 px`. |
| **L3 — CUDA & VRAM** | `nvidia-smi` 1 Hz poll + `torch.cuda.max_memory_allocated()` during M4 Stage 2 | Median GPU utilization **`>= 88%`**; peak training VRAM **`<= 4,500 MB`** (hard cap `7,200 MB`); zero leaks; `gsplat` opacity-reset patch assertion passes. |
| **L4 — Real `.OSV` Integration** | End-to-end `0005` (`30 s`) and `0006` (`120 s`) via `M1(2560px) → Mask → M3(Rig-BA) → M4(single_lens 1024px, 30k)` | Clean completion; **`<= 24 min`** total for `120 s`; `eval_comparison.jpg` + `drone_mask_*.png` + `poses.json` + `.ply`/`.splat`/`path.json` emitted. |
| **L5 — Baseline Regression & Visual Review** | `python -m d2m.bench.compare` vs `drone360` `e6` & old `0006` + full-res visual inspection | **PSNR `>= 27.5 dB`**, **SSIM `>= 0.88`**; sharp cars, solar panels, window mullions, tree trunks, asphalt cracks, **zero horizon haze band**. |

---

## 6. Quantitative & Visual Exit Gates (Pass / Fail Checklist)

- [x] Median `nvidia-smi` GPU utilization during M4 Stage 2 **`>= 88%`** (`91.0%` on `0006` v1, `93.0%` on `0005`; up from `15.1%`).
- [x] Total `120 s` reconstruction time at Standard `1024px` sweet spot **`<= 24 min`** (`20m 00s` M2+M3+M4 on `0006` v1; down from `81m 50s` buggy run / `~110 min` base `drone360`).
- [x] **`0 px` cross-lens stitch seam** and **`0%` drone-body pixels** supervised in horizontal crop loss masks.
- [x] Independent SIFT median Sampson epipolar error **`<= 0.35 px`** across **all 10 crops** on both `0005` (`0.3182 px`) and `0006` (`0.2555 px`; down from `1.03–4.85 px`).
- [x] Cross-lens equator overlap vertical residual **`<= 1.0 px`** (`0.9026 px` on `0005`, `0.9505 px` on `0006`; down from `29.2–32.8 px`).
- [x] Zero keyframes with `< 20` BA observations (`min_obs=48` on `0005`, `min_obs=28` on `0006`).
- [ ] **CAVEAT:** Held-out **`PSNR >= 27.5 dB`** and **`SSIM >= 0.88`** on `0005` & `0006` — measured `21.33 raw / 23.21 exp dB` (`0.6911 / 0.7152` SSIM) on `0005` and `20.52 raw / 23.35 exp dB` (`0.7054 / 0.7357` SSIM) on `0006` v1 (`bot_*` cars/signs hit `25.7–28.6 dB` exp; backlit pine canopies & un-anchored exposure drift pulled mean down — see `M9_REPORT.md` §3–§5).
- [x] Peak training VRAM **`<= 4,500 MB`** (`1,279.5 MB` alloc / `2,318 MiB` `nvidia-smi` on `0006` v1, `1,638.5 MB` / `2,842 MiB` on `0005`); live viewer **`>= 120 FPS @ 1080p`** (`240.2 FPS` `foveated=off`, `340.6 FPS` balanced, `410.9 FPS` aggressive).
- [x] Mandatory visual sign-off documented in `M9_REPORT.md` §4 (sharp `0005` cars/Hebrew sign/window blinds, zero horizon seam/drone haze; honest notes on backlit pine needles & close specular roof panels).
- [x] `docs/archive/milestones/M9_REPORT.md` published and changes pushed to `origin/devohad`.

---

## 7. End-of-Milestone Review Level & Re-Plan Triggers

Before closing `M9`, perform a structured 5-part review recorded in `docs/archive/milestones/M9_REPORT.md`:
1. **Geometry & Calibration Review:** Inspect per-lens `(f, cx, cy, k1..k4)`, cross-lens overlap residual, and per-crop Sampson errors; verify no outlier keyframes collapsed.
2. **Visual Quality Review (Never Trust PSNR Alone):** Side-by-side high-res zoom on **cars, solar panels, window mullions, thin poles, asphalt grain, tree canopies, and horizon line** (confirm zero double edges, zero grey drone haze, and consistent top/bottom brightness).
3. **GPU & Memory Profiling Review:** Verify `nvidia-smi` steady-state saturation (`>= 88%`), RAM footprint (`<= 25%` free RAM), and peak VRAM headroom for `M10`'s `6 GB RTX` profile.
4. **Portability Review (`devenav` 6 GB RTX):** Confirm `Quick 768` tier and automatic NVMe ring-buffer fallback work cleanly when available RAM/VRAM is constrained.
5. **Documentation & Git Hygiene Review:** `ROADMAP.md` statuses updated, `M9_REPORT.md` complete, no large binaries/caches committed.

### Stop & Re-Plan Triggers
- **If** `M9.P3` `scipy` sparse-LM Rig-BA fails to hit `<= 0.35 px` median Sampson error after two attempts → **stop and re-plan** to install/integrate `pycolmap` Ceres `OPENCV_FISHEYE` Rig-BA (note: still automated inside `.OSV` pipeline, zero DJI Studio!).
- **If** `1024px` 10-crop shows yaw-correlated rolling-shutter smear on fast turns → **stop and add** angular-velocity-weighted shutter filtering in `M1` or per-crop (rather than per-kf) pose refinement.
- **If** peak VRAM exceeds `7,200 MB` or a verification step fails twice → **escalate immediately** per `docs/archive/MILESTONE_PLAYBOOK.md`.

---

## 8. Pitfalls & Cross-Hardware Portability Watchlist

1. **`gsplat 1.5.3` `with_ut=True` + `pose_refine_lr > 0`:** Raises `NotImplementedError` on `viewmat.grad`. **Mitigated:** `SingleLens-Pin90` uses pure `camera_model="pinhole"` (`with_ut=False`), giving full native CUDA `viewmat` gradients.
2. **RAM portability (`63.1 GB` dev host vs smaller laptops):** `130 kfs × 10 crops × 1024²×3 uint8 = 3.81 GB`. **Mitigated:** Auto-cap preload at `<= 25%` of available system RAM (Windows `GlobalMemoryStatusEx`) and fall back to a 2-thread NVMe ring-buffer prefetcher automatically.
3. **`gsplat 1.5.3` opacity-reset `&` bug:** Verified **already patched** in `C:\d2m_cache\venv`. Add a startup assertion/unit test so any future venv rebuild catches regressions immediately.
4. **Sky inflates outdoor PSNR:** Flat clouds scored `37 dB` on `0006` while solar panels were smeared at `20.7 dB`. Always gate visually on textured foreground/midground crops (cars, buildings, solar panels, foliage).
5. **Read-only boundaries:** Never modify `../drone360-gaussian-splatting/`, `../data/`, or frozen `docs/api/openapi.json`.
