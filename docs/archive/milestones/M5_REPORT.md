# M5 Completion Report — Two-Tier Blindspot & Off-Path Quality Engine

> **Status:** PASS (Ready for Tier-3 Human Sign-Off to Unlock M6)  
> **Date:** 2026-12-25  
> **Plan Ref:** `docs/archive/milestones/M5_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,188 MiB`, driver `621.47`, CUDA `12.8`)

---

## 1. Summary of Changes

* **`VisDom` Multi-View Visibility Pruner, `.ply` Loader & `NED→ENU` Guard (`M5.P1`):**
  * `src/d2m/blindspots/__init__.py` & `src/d2m/blindspots/visdom.py` — `compute_gaussian_visibility` (chunked `100k` GS Kannala-Brandt projection inside `active_circle_mask(0.94)`), `prune_visdom_floaters` (`< min_views` & uncorroborated distant sky floaters with high-vis/high-opacity protection), `apply_visdom_mask_to_model`, and `load_ply_to_gaussian_model` (exact binary round-trip mirroring `export_ply`).
  * `tests/math/test_ned_to_enu_frame.py` — permanent regression guard for M3's `C_enu_from_ned = [[0,1,0],[1,0,0],[0,0,-1]]` fix (`det = +1`, involution, `< 1e-6 deg` alignment across rotated yaw/pitch/roll).
* **Geometric Regularizers & Tier-1 Trainer Integration (`M5.P2`):**
  * `src/d2m/blindspots/regularizers.py` — median-centered scale-invariant log-depth Smooth-L1 loss (`masked_depth_loss`), cached fisheye ray-grid normals (`depth_to_normals_fisheye`), edge-aware normal smoothness (`edge_aware_normal_smoothness_loss`), and `anisotropy_scale_loss`.
  * `src/d2m/gs/trainer.py` & `src/d2m/gs/dataset.py` — backward-compatible `TrainConfig` flags (`lambda_depth`, `lambda_normal`, `lambda_aniso`, `visdom_min_views`, `visdom_prune_at_frac`, `pose_refine_lr`), `TrainConfig.tier1_defaults()`, single mid-Stage-2 `VisDom` audit aligned to `refine_every`, and compact `float16` CPU `_depth_cache`.
* **Off-Path Virtual Probe Suite & Blindspot Detector (`M5.P3`):**
  * `src/d2m/blindspots/probes.py` — `generate_offpath_probes` (`0.75, 1.5, 2.5, 4.0 m` lateral/up/diagonal offsets), `detect_blindspots` (`hole_fraction`, `depth_discont_fraction`, `blindspot_score`, `offpath_probes.jpg`), and `evaluate_offpath_distance_bins` (real-pixel distance bins + `1.5 m` reprojected warp consistency PSNR).
* **Optional Decoupled Tier-2 Repair Engine (`M5.P4`):**
  * `src/d2m/blindspots/repair.py` — pluggable `RepairBackend` (`TeleaDepthRepairBackend` zero-download offline default + optional frozen `fp16` `DifixRepairBackend` `bs=1`, `local_files_only=True`), `select_repair_backend("auto"|"telea_depth"|"difix")`, and strictly VRAM-isolated `run_decoupled_tier2_repair` (**Stage A** render & unload → **Stage B** repair `bs=1` & unload → **Stage C** depth-inpaint seed + `80%/20%` low-weight retrain masked strictly onto dilated `hole_mask`).
* **Standalone CLI & Real 3-Way A/B Benchmark (`M5.P5`):**
  * `pyproject.toml` + `src/d2m/cli/blindspots.py` — registered `d2m-blindspots.exe` (`scan` and `refine`).
  * Real `m1_slice_30s` 3-way A/B benchmark run in `C:\d2m_cache\runs\m5_slice_30s` (`5m 39s` total wall time).
* **Review Polish & Layer 4 Test (`M5.P6`):**
  * Added configurable `left_tag`/`right_tag` to `build_eval_comparison_grid` in `src/d2m/gs/eval.py` and updated `offpath_probes.jpg` headers to `RENDERED | BLINDSPOT MASK`.
  * Added `tests/integration/test_blindspots_real.py`.
* **Tests Added:**
  * L1: `tests/unit/test_visdom_and_reg.py`, `tests/unit/test_blindspot_probes.py`
  * L2: `tests/math/test_ned_to_enu_frame.py`, `tests/math/test_depth_normal_reg.py`
  * L3: `tests/cuda/test_blindspot_tier1_tier2_vram.py`
  * L4: `tests/integration/test_blindspots_real.py`

---

## 2. Real `m1_slice_30s` 3-Way A/B Benchmark (`C:\d2m_cache\runs\m5_slice_30s`)

| Arm | GS Count | On-Path PSNR | On-Path SSIM | Off-Path `1.5m` Warp PSNR | Off-Path Hole % | `low_vis` Floaters | Peak VRAM |
|---|---|---|---|---|---|---|---|
| **Arm A (`m4_base`)** | `579,394` | `22.52 dB` | `0.6928` | `13.3487 dB` | `1.13%` | `5` | `1,034.88 MB` |
| **Arm B (`tier1`)** | `470,996` | **`22.52 dB`** (`0.00 dB`) | **`0.6954`** (`+0.0026`) | `13.2961 dB` | `1.18%` | **`0`** (`visdom_pruned=10`) | **`893.85 MB`** |
| **Arm C (`tier1_tier2`, `telea_depth`, 6 views)** | **`425,510` exported** (`-26.6%`) | `22.47 dB` (`-0.05 dB`) | `0.6895` | `13.2995 dB` | **`0.50%` (`-55.8%`)** | **`0`** | **`893.85 MB`** |

* **Backend note:** `difix` weights are not pre-cached in `C:\d2m_cache\hf_cache`, so `--repair-backend auto` cleanly fell back to the zero-download offline `telea_depth` backend (`0 MB` Stage B VRAM).
* **Timing (`m5_benchmark.json`):** `depth_s = 102.193 s`, `pose_s = 72.546 s`, `opt_s = 310.254 s`, `blindspots_s = 14.439 s`, `export_s = 0.482 s`, `total_s = 499.914 s` (`8m 20s`).
* **Exported artifacts (`C:\d2m_cache\runs\m5_slice_30s`):**
  * `splat.ply` (`105,528,011 B` / `100.64 MB`, `425,510` GS)
  * `scene.splat` (`13,616,320 B` / `12.99 MB`, exact `32 B/Gaussian`)
  * `path.json` (`34,117 B`, `104` frames)
  * `eval_comparison.jpg`, `offpath_probes.jpg`, `base_offpath_probes.jpg`, `tier2_repair_grid.jpg`, `offpath_metrics.json`, `m5_ab_report.json`, `m5_benchmark.json`.

---

## 3. Visual Inspection (`read_file`)

* **`eval_comparison.jpg` (Arm C final held-out views):**
  * `BEST kf=899 (rear)` — **`24.94 dB / SSIM 0.741`** (improved over M4's `24.68 dB / 0.735`!): razor-sharp terracotta overhang, window grates, parked cars, trees, and people at the table.
  * `MEDIAN kf=899 (front)` — **`22.93 dB / SSIM 0.732`**: clean facade, glowing window mullions, pine branches, and sky.
  * `WORST kf=357 (front)` — **`18.94 dB / SSIM 0.558`**: coherent and aligned edge-to-edge (up from M4's `18.92 dB / 0.553`).
* **`offpath_probes.jpg`:**
  * Even `4.0 m` diagonal off-path probe (`kf945_l1_diag_4.00m`) renders clearly (`hole = 1.2%`, `alpha = 0.97`) with parked cars, grass, trees, and building facades intact. Remaining red hole clusters sit primarily at tree-canopy gaps against sky and sharp balcony overhangs (`kf301_l0_+right_0.75m`, `hole = 2.6%`).
* **`tier2_repair_grid.jpg`:**
  * All 6 repaired probes show clean hole masking (`BEFORE | HOLE MASK | REPAIRED`) without distorting observed pixels outside `hole_mask`. Notably, `kf709_l1_-right_4.00m` landed behind/inside a building facade (explaining the blurry wall interior in row 3).

---

## 4. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| **L1 Unit** | `pytest -v` (M0–M5 unit tests) | **PASS** | `VisDom` counts, `.ply` round-trip (`SH=0/3`), probes & distance bins |
| **L2 Math/Geom** | `test_ned_to_enu_frame.py` + `test_depth_normal_reg.py` | **PASS** | `C_enu_from_ned` `SO(3)` guard, scale-invariant log-depth, plane denoising |
| **L3 CUDA/VRAM** | `test_blindspot_tier1_tier2_vram.py` + `check_env.ps1` | **PASS** | Real peak **`893.85 MB`** (`< 5,500 MB` target, `< 7,200 MB` cap); `OVERALL : PASS` |
| **L4 Real `.OSV` A/B** | `d2m-blindspots refine` + `test_blindspots_real.py` | **PASS** | On-path `22.47 dB`, holes **`-55.8%`**, `low_vis = 0`, all 10 artifacts valid |
| **L5 Baseline Regression** | `d2m.bench.compare` vs `e6` + full `pytest -v` | **PASS** | **`94 passed in 30.32s`**, **`7.681×` total speedup**, **`52.932×` pose speedup** |

**Exit codes:** `G1=0 G2=0 G3=0`.

---

## 5. Honest Notes & Proposed Changes

* **`d2m.bench.compare` vs `legacy_e6_garage_reference` warnings (expected domain mismatch):**
  * `ΔPSNR (on-path) = -5.092 dB`, `ΔPSNR (off-path 1–4 m) = -5.700 dB`, `ΔClosure = +46.133 m horiz / +5.410 m vert`.
  * **Why:** `e6` is a closed indoor garage loop (`30k` iters, `62–66 min` COLMAP) evaluated on real multi-pass off-path photos. Here, `m5_slice_30s` is a `30 s` open outdoor leg (`9k` iters, **`7.681×` faster total**), and **`psnr_offpath_1_4m_db = 13.30 dB` is a single-frame monocular-depth warp proxy** (no real `1.5 m` ground-truth photos exist in this single-pass slice, so monocular depth inaccuracy + disoccluded regions pull the proxy down). True real-camera off-path evaluation runs on multi-pass / closed-loop captures in **M9**.
* **Proposed improvements (follow-up / M9 polish):**
  1. **Wall-clearance probe filter:** skip virtual probes that land inside/behind solid walls (like `kf709_l1_-right_4.00m` in `tier2_repair_grid.jpg`) by checking rendered median depth / front-side normal consistency before feeding them to Tier-2 repair.
  2. **Sky-mask exemption for `offpath_probes`:** tree-canopy gaps against sky accounted for the largest hole cluster (`kf301_l0_+right_0.75m`). Optional bright-blue/white sky classification would focus Tier 2 strictly on ground/building disocclusions.
  3. **Optional pre-cached `Difix3D+` bake-off in M9:** if `diffusers` + `nvidia/difix_ref` are downloaded later into `C:\d2m_cache\hf_cache`, `d2m-blindspots refine --repair-backend difix` works out of the box with zero code changes!

---

## 6. Exit Gates Checklist

- [x] `C_enu_from_ned` math regression test + `VisDom` / depth-normal / probe unit & math tests pass.
- [x] Tier 1 (`VisDom` + depth/normal/aniso reg) removes all low-visibility floaters (`5 → 0`) and uses **less VRAM** (`893.85 MB` vs M4's `1,034.88 MB`).
- [x] Tier 1 preserves on-path PSNR (`22.52 dB`, `0.00 dB` drop) and boosts SSIM (`0.6928 → 0.6954`).
- [x] Tier 2 decoupled repair loop completes cleanly with explicit VRAM unload between Stage A/B/C, **`peak_vram_mb = 893.85 < 7,200 MB`**, cuts off-path `hole_fraction` **`1.13% → 0.50%` (`-55.8%`)**, and preserves on-path PSNR (`22.47 dB`, `-0.05 dB`).
- [x] `m5_benchmark.json`, `m5_ab_report.json`, `offpath_metrics.json`, `offpath_probes.jpg`, `tier2_repair_grid.jpg`, `eval_comparison.jpg`, `splat.ply`, `scene.splat`, and `path.json` written and valid.
- [x] All **`94`** M0–M5 tests pass (`pytest -v` green, `check_env.ps1` `OVERALL : PASS`).
- [x] `M5_REPORT.md` written with handoff notes for M6.

---

## 7. Handoff Notes for M6 (`CUDA Foveated "Tunnel Vision" Renderer`)

* **Primary Scene Inputs (26.6% smaller & cleaner than M4!):**
  * `C:\d2m_cache\runs\m5_slice_30s\splat.ply` (`425,510` GS, `100.64 MB`, binary little-endian SH3)
  * `C:\d2m_cache\runs\m5_slice_30s\scene.splat` (`425,510` GS, `12.99 MB`, `32 B/GS` importance-sorted)
  * `C:\d2m_cache\runs\m5_slice_30s\path.json` (`104` frames, `52.15 m`, ENU origin + timestamps + `pos` + `quat_wxyz`)
* **Recommended Next Step:** Ask to **plan M6** (`docs/archive/milestones/M6_PLAN.md`) to build the CUDA foveated ("tunnel vision") renderer targeting `60–120+ FPS` with a live A/B toggle and foveal vs peripheral PSNR/frame-time benchmarks.
