---
name: temporal-360-gs-and-warping
description: Design and implement native dual-fisheye/spherical 3D Gaussian Splatting, depth-based (0,0)->(1,0) parallax warping, temporal t-1 to t Gaussian initialization, joint pose refinement, two-tier blindspot handling, and 8 GB VRAM streaming. Use when planning or coding reconstruction, warping, training/optimization, or blindspot repair stages.
---

# Temporal 360° 3DGS & Warping Skill

Use this skill when building Stages 2–5 of `DroneToMap(360MoreBetter)` (depth priors, $(0,0) \to (1,0)$ warping, pose refinement, `gsplat` optimization, and blindspot handling).

## Architectural Rules
1. **No 8-crop pinhole explosion & no COLMAP batch mapper.** Operate on native **dual-fisheye** (`gsplat` fisheye / `Seam360GS` pattern) or **unit-sphere tangent-plane** (`ODGS` pattern) projections.
2. **No deep-network training from scratch.** Keep `Depth Anything V2` (and optional `Difix`) strictly frozen in `fp16` inference mode. Optimize **only** per-scene Gaussians + per-scene poses/lens offsets.
3. **Stay strictly under 7.2 GB peak VRAM** on the local `RTX 4070 Laptop GPU (8 GB)`.

## Core Math: $(0,0) \to (1,0)$ Reprojection & Temporal Reuse
For pixel ray unit vector $\vec{v}$ and metric-aligned depth $d$:
1. Unproject: $X = d \cdot \vec{v}$
2. Transform by relative IMU/refined pose $(R, T)$: $X_{\text{new}} = R \cdot X + T$
3. Reproject into frame `t` camera model and compare against depth $d_t$:
   - $|z_{\text{proj}} - d_t| < \tau$: **consistent** → carry over / update frame `t-1` Gaussian.
   - Large residual or missing projection: **disocclusion** → initialize new Gaussian(s) from frame `t`.

## Joint Pose Refinement (Avoiding `e10`/`e14` Regressions)
- Remember from `docs/archive/BASELINE_DIAGNOSIS.md`: naive telemetry pose replacement lost **-2.84 dB**, and GLOMAP+rig (`0.4°` error ≈ 2 px) lost **-3.47 dB**.
- Always jointly refine poses `(R_t, T_t)` and relative dual-fisheye extrinsics with photometric/reprojection loss during optimization.
- Add soft regularization keeping horizontal translation/orientation anchored to IMU while allowing height to adjust smoothly.

## Two-Tier Blindspot Strategy
- **Tier 1 (Always-on):** Multi-frame temporal fusion + **Visible Domain Filtering (`VisDom`)** (prune/block Gaussians seen by `< K` views) + monocular depth/normal smoothness losses for flat walls/floors.
- **Tier 2 (Optional, decoupled):** Render worst off-path views with visibility masks → run frozen single-step enhancer (`Difix3D+` style) in `fp16` (batch size 1, after unloading optimizer state) → short fine-tuning pass.

## 8 GB VRAM Lifecycle Rules
1. Never keep `Depth Anything V2`, 3DGS optimizer state, and `Difix` loaded at the same time. Unload and call `torch.cuda.empty_cache()` between stages.
2. Never pin all keyframes into VRAM (prevents legacy `pin_memory` OOM). Stream mini-batches from CPU/SSD.
3. Verify periodic **opacity reset** actually executes (watch out for the `gsplat 1.5.3` `&` vs `and` precedence bug!).
4. Log `torch.cuda.max_memory_allocated() / 1e6` MB in every run.
