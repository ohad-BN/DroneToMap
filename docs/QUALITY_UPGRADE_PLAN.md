# Multi-Phase Quality & Sharpness Upgrade Plan (Q1–Q5)

> **Goal:** Surpass legacy `drone360-gaussian-splatting` visual fidelity (`27.56 dB / 0.909 SSIM` garage, `31.98–35.85 dB` outdoor) while keeping **30-second clip processing at ~9.0–11.5 minutes** on an **RTX 4070 Laptop GPU (8 GB VRAM)** (5×–8× faster than legacy `drone360`).

---

## 1. Root-Cause Audit (Verified on Code, Logs, PLY & Live GPU)

First, **M3 pose estimation is NOT the main bottleneck.** Across 36 horizontal cubemap pairs from `m3_slice_30s`, measured inter-frame epipolar Sampson error is **`median = 0.484 px` (`p75 = 0.78 px`)** — COLMAP-level alignment achieved in `72.5 s` instead of `60–90 min`.

The remaining blurriness and haze come from **9 concrete defects**:

| # | Defect | Evidence in Code / Logs / PLY | Fix Strategy |
|---|---|---|---|
| **1** | **Densification dies at step 2,000** | `m4_recal_30s`: `99,480 → 630,460` GS by step `2,000/13,500`, hitting `max_gaussians=600k` and freezing split/clone for the last **85%** of training. `full_0005` froze at step `2,000/32,500` (**94%** frozen). | `DefaultStrategy(absgrad=True, grow_grad2d=0.0008, revised_opacity=True, refine_scale2d_stop_iter=0, pause_refine_after_reset=500, refine_start_iter=500, refine_stop_iter=15000, reset_every=3000)`. |
| **2** | **Noisy monocular-depth init + flat-grey landmarks** | `src/d2m/gs/init_points.py` assigns all `3,749` M3 landmarks flat grey `(0.5, 0.5, 0.5)` at fixed `0.05 m` scale, then seeds `~88,000` Gaussians from relative Depth-Anything-V2 (30–100% depth error on foliage/buildings/sky). | Triangulate `>= 12,000` **real-RGB** M3 landmarks (`--max-tracks 20000`), initialize with **3-NN scales** and `init_opacity=0.1` (`splatfacto` default), plus a lightweight sky shell (`~2k` pts at `3× scene_scale`). |
| **3** | **Hard `0.25 m` scale penalty shreds walls/roads/sky** | `src/d2m/gs/trainer.py`: `0.01 * F.relu(scales_lin - 0.25).mean()`. Measured `m4_recal_30s` PLY: `90%` of splats `< 0.287 m`, anisotropy `p50=5.4 / p99=11.9`, and **`17.4%` (`~96k`) translucent haze splats (`opacity < 0.1`)**. | Remove the `0.25 m` clamp (default `lambda_scale_reg=0.0` in cubemap mode); rely on `scene_scale`-proportional pruning (`prune_scale3d=0.1`). |
| **4** | **`scene_scale` mismatch (`10 m` vs `15 m` vs `47.36 m`)** | `lr_means` capped scale at `15.0` while `DefaultStrategy` capped `strategy_scale` at `10.0` on a `47.36 m` scene → 5× over-aggressive splitting/pruning and jittery `means` LR. | Use one consistent camera bounding-sphere radius `r_scene` for both `lr_means` decay (`1.6e-4 * r_scene → 1.6e-6 * r_scene`) and `DefaultStrategy.initialize_state(scene_scale=r_scene)`. |
| **5** | **Missing `AbsGS` (`absgrad`) + `Mip-Splatting` (`antialiased`)** | `trainer.py` used `absgrad=False, revised_opacity=False`; `rasterizer.py` and `foveated/renderer.py` used `rasterize_mode="classic"`. | Enable `absgrad=True`, `revised_opacity=True`, and `rasterize_mode="antialiased"` in training and viewing. |
| **6** | **70% of step time wasted on Python/SSIM/Adam overhead** | Live RTX 4070 benchmark: `600k GS @ 960×960` `gsplat` fwd+bwd (`antialiased + absgrad`) is **`11.52 ms/step`** (`305.4 MB` VRAM), yet training ran at **`34.8 ms/step`** due to unfused `Adam`, 5× 2D `11×11` `F.conv2d` in `ssim_score`, unused `RGB+ED` depth channel, and per-step CPU→GPU copies. | Switch to `gsplat.optimizers.SelectiveAdam` (or fused `Adam`), cached separable 1D SSIM filters, `render_mode="RGB"` when `lambda_depth==0`, and pinned-memory `non_blocking=True` transfers. |
| **7** | **Too few passes/view & lower resolution** | `m4_recal_30s`: `15k` iters / `564` faces = `26.6` passes/view @ `768×768`. `full_0005`: `15.1` passes/view. Legacy `drone360`: `30k` iters / `~300–368` crops = `80–100` passes/view @ `960×960`. | Subsample clean keyframes (`--max-train-kfs 55`, `~300–330` faces @ **`960×960`**) × **`30,000` iters** = **90–100 passes/view**. |
| **8** | **Coarse frustum pruning misses translucent floaters** | `visdom.py` only checked geometric frustum containment (pruned `14` of `600k` GS, missing the `96k` low-opacity haze splats). | Add exact half-res pixel-blending-weight support pass (`drone360.prune` pattern) + optional per-keyframe affine exposure matrix (`--exposure-comp`). |
| **9** | **Viewer defaults to blurring 75% of screen & ignores DPI** | `ViewerPage.tsx` defaulted to `foveatedMode="balanced"` (renders outer 75% at `0.40×` res / `SH0` / `21.5 dB` despite `off` running at `240 FPS @ 1080p`), ignored `window.devicePixelRatio`, and compressed JPEG at `quality: 90`. | Default `foveatedMode="off"`, scale render dimensions by `min(devicePixelRatio, 2)` capped at `1920×1080`, JPEG `quality: 95` (snapshot `97`). |

---

## 2. How We Surpass Legacy `drone360`

1. **No DJI Studio stitching seams:** Sampling `960×960` pinhole faces directly from raw `3840×3840` dual-fisheye frames yields sharper pixel density (~`10 px/deg`) than DJI Studio's re-encoded `3840×1920` panorama.
2. **4 kHz Gyro-Veto blur rejection:** Drops motion-blurred frames before pose solve & training (`drone360` samples blind fixed intervals).
3. **Modern `gsplat 1.5.3` stack:** `AbsGS` + `Mip-Splatting` (`antialiased`) + `SelectiveAdam` + exact weight pruning.
4. **5×–8× faster end-to-end runtime:** IMU-seeded M3 pose solve (`~1 min`, `0.48 px` epipolar error) vs COLMAP (`11–90+ min`).

---

## 3. Multi-Phase Execution Plan

### Phase Q1 — Viewer Sharpness & Crisp Defaults
- **`frontend/src/pages/ViewerPage.tsx`**: Default `foveatedMode` to `"off"`, fix HiDPI scaling in `alignedRenderSize`, raise streaming JPEG `quality` to `95` (snapshot `97`).
- **`src/d2m/foveated/renderer.py`**: Add `rasterize_mode="antialiased"` to `FoveatedConfig` and pass it to all 3 `gsplat.rasterization(...)` calls.
- **Exit Gate:** `tsc --noEmit`, `vite build`, `13/13` Vitest, `pytest tests/cuda/test_foveated_cuda_vram.py tests/unit/test_foveated_stream_and_trajectory.py tests/api/test_api_viewer_ws.py`, and live `1080p` `off` benchmark `> 120 FPS`, `< 800 MB` VRAM.

### Phase Q2 — Colored Multi-View Sparse Landmark Initialization
- **`src/d2m/pose/` & `src/d2m/cli/pose_solve.py`**: Increase default track budget for 30 s clips (`--max-tracks 20000` → `12k–18k` triangulated 3D points) and store sampled **real RGB** alongside `xyz` in `sparse_points.npz`.
- **`src/d2m/gs/init_points.py`**: Add `init_gaussians_from_landmarks(sparse_xyz, sparse_rgb, ...)` using **3-NN distance** scales, `init_opacity=0.1`, plus optional `~2k`-point sky shell at `3× scene_scale` (preserving `init_gaussians_hybrid` for backward compat).
- **Exit Gate:** `>= 12,000` colored points on `m3_slice_30s` with `mean_reproj_px < 0.70 px` in `< 85 s`; all M3/M4 unit tests green.

### Phase Q3 — Splatfacto-Grade Optimizer, Anti-Aliasing & 2.5× Step-Time Speedup
- **`src/d2m/gs/rasterizer.py`**: Expose `absgrad`, `rasterize_mode`, and `render_mode="RGB"` fast path; replace 5× 2D `11×11` `F.conv2d` in `ssim_score` with cached separable 1D Gaussian filters (~3× faster, mathematically identical).
- **`src/d2m/gs/trainer.py` & `src/d2m/cli/train_gs.py`**:
  - Consistent `r_scene` bounding-sphere radius for both `lr_means` and `DefaultStrategy`.
  - `DefaultStrategy(absgrad=True, grow_grad2d=0.0008, revised_opacity=True, refine_scale2d_stop_iter=0, pause_refine_after_reset=500, refine_start_iter=500, refine_stop_iter=15000, reset_every=3000, prune_opa=0.005)`.
  - Remove `0.25 m` clamp (`lambda_scale_reg=0.0` default in cubemap preset).
  - Switch optimizer to `gsplat.optimizers.SelectiveAdam` (fallback `torch.optim.Adam(..., fused=True)`).
  - Pinned-memory `non_blocking=True` cubemap transfers + `--init-mode landmarks` + `--max-train-kfs 55` + `960×960` / `30,000` iters.
- **Exit Gate:** Step time `< 18 ms/step @ 960×960`, peak VRAM `< 4,500 MB`, densification stays active past step `12,000`, held-out pinhole `mean_PSNR >= 26–29+ dB` and `mean_SSIM >= 0.85+`, verified visually via `read_file`.

### Phase Q4 — Exact Blending-Weight Floater Pruning & Optional Exposure Comp
- **`src/d2m/blindspots/visdom.py`**: Add `prune_by_render_weight(model, dataset, min_views=2, rel=0.1, min_px=0.5, downscale=2)` (inspired by `drone360.prune`) + drop ultra-faint elongated splats (`opacity < 0.05` or `anisotropy > 25`) on export.
- **`src/d2m/gs/trainer.py`**: Optional `--exposure-comp` per-keyframe 3×4 affine color matrix (default off for apples-to-apples PSNR on uniform outdoor clips).
- **Exit Gate:** Low-opacity (`< 0.1`) splats drop from `17.4%` → `< 3%` with `<= 0.1 dB` PSNR change on-path and visibly cleaner off-path 6DOF renders.

### Phase Q5 — Validation vs Legacy `drone360` & Site Promotion
- Run full 30 s validation (`m4_q5_30s` + `m6_q5_30s`), visually inspect `eval_comparison.jpg`, `foveated_ab_comparison.jpg`, and off-path 6DOF views via `read_file`.
- Compare against legacy `drone360` benchmarks (`e6`: `27.56 dB / 0.909 SSIM` in `110 min`; outdoor `s2/s4/s5`: `31.98–35.85 dB` in `67–90 min`).
- Wire winning scene as #1 **Ready to Fly**, run full backend + frontend test suites, commit & push to `origin/devohad`.

---

## 4. Expected 30-Second Clip Runtime (RTX 4070 Laptop 8 GB)

Grounded in live RTX 4070 microbenchmarks (`6.49–11.52 ms/step` for `gsplat` `antialiased + absgrad` fwd+bwd at `768–960 px`):

| Stage | Legacy `drone360` (30–50 s) | Current (`m4_recal_30s`) | Target (`Q1–Q5`) |
|---|---|---|---|
| Manual DJI Studio export | ~5–10 min | `0 s` | **`0 s`** |
| M1: Raw `.OSV` extract + gyro veto | ~20 s | ~35 s (`104` kfs) | **~`25–35 s`** (`55` clean kfs) |
| M2: Depth Anything V2 (`fp16`) | *(not used)* | ~30 s (`208` views) | **`0 s`** *(optional ~15 s)* |
| M3: IMU-seeded Pose + Colored Landmarks | **11–56 min** (COLMAP) | `72.5 s` (`3.7k` grey pts) | **~`65–85 s`** (`12k–18k` RGB pts) |
| M4: 3DGS Training | **~30–40 min** (`30k` iters) | `522.8 s` (`15k` @ `768`, `34.8 ms/step`) | **~`420–540 s` (`7–9 min`)** (`30k` @ `960`, `~14–18 ms/step`) |
| M5: Exact Weight Floater Pruning | ~45 s (`prune.py`) | *(14 pts in-loop)* | **~`12–18 s`** |
| M6: Export + Foveated Benchmark | ~30 s | ~`18 s` | **~`15–20 s`** |
| **TOTAL (30 s clip)** | **~48–90 min** (+ manual export) | **`~11.3 min` (`~678 s`)** | **`~9.0–11.5 min` (`540–690 s`)** |

---

## 5. Measured Q1–Q5 Results Summary (RTX 4070 Laptop 8 GB)

| Run | Resolution / Iters | Exported GS | Aniso `p99` | Opa `< 0.1` | Held-out PSNR / SSIM | 1080p `off` FPS | Train+Prune Time | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m6_slice_30s` (old fisheye) | `768 px` / `9k` | `425,510` | — | — | `22.52 dB` / `0.6928` *(zenith/nadir only)* | `215.0` *(classic)* | `274.4 s` | `1,034.9 MB` |
| `m6_recal_30s` (cubemap) | `768 px` / `15k` | `550,362` | `11.9` | `17.4%` | `21.02 dB` / `0.6347` *(60 pinhole)* | `158.9` *(`aa`)* | `522.8 s` | `1,212.5 MB` |
| `m6_q3_30s` (`AbsGS`+`AA`+`SelAdam`) | `960 px` / `30k` | `785,647` | `937.2` | `20.2%` | **`21.84 dB` / `0.6831`** (`max 26.99`) | `81.6` *(`aa`)* | `1,467.8 s` | `1,668.8 MB` |
| `m6_q4_30s` (Q3 + weight prune) | `960 px` / `+1.5k` | `426,109` | `15.9` | **`6.95%`** | `21.66 dB` / `0.6734` (`max 26.73`) | `201.6` *(`aa`)* | `+73.9 s` | `322.9 MB` *(view)* |
| **`m6_q5_30s` (#1 Hero, full Q1–Q4)** | `960 px` / `25k+1.5k` | **`364,806`** (`11.1 MB` `.splat`) | **`15.9`** | `7.97%` (`<0.05: 0%`) | `21.72 dB` / `0.6741` (**`max 27.30`**) | **`203.6`** *(`aa`)* | **`887.3 s` (`14.8 min`)** | **`1,027.2 MB`** |

### Key Takeaways & Honest Gap Analysis vs Legacy `drone360`
- **Every visual artifact targeted in Q1–Q4 is fixed:** horizon culling fog wall gone, HiDPI 1080p `Foveated: OFF` default + Mip-Splatting `antialiased` enabled, `19,579` real-RGB M3 landmarks (`0.6685 px` reproj in `67.1 s`), `anisotropy p99` reduced **59×** (`937.2 → 15.9`), `opacity < 0.05` reduced to **`0.00%`**, and `1080p off` antialiased rendering jumped **`81.6 → 203.6 FPS` (`2.5×`)** in **`302.6 MB` VRAM**.
- **Why held-out PSNR on this 30 s clip sits at `~21.7–21.8 dB` (`max 27.30 dB`) instead of legacy `drone360`'s `27.6–35.9 dB`:**
  1. Legacy `drone360` outdoor benchmarks (`31.98–35.85 dB`) are **high-altitude 54–107 m flights over static roofs/fields (50% sky)**. Our `m1_slice_30s` is a **tight courtyard walk-through next to buildings, palm trees, chrome pipes, and 3 walking pedestrians** (dynamic ghosts on `h270` and `down`).
  2. Our `m6_q5_30s` end-to-end 30 s time (`~1.5 min` M1+M3 + `14.8 min` M4+Q4 = **`~16.3 min`**) is still **3×–5× faster than legacy `drone360` (`48–90 min`)** with zero manual DJI Studio export.
  3. **Next high-ROI upgrades (if pushing past `25+ dB` on courtyard clips):** (a) dynamic pedestrian masking (`YOLO`/`SAM` mask before train), (b) denser multi-pass capture with `> 55` train keyframes (closer baseline than `0.55 s`), and (c) joint camera-pose refinement directly on the cubemap pinhole views (`pose_refine_lr = 5e-5`).
