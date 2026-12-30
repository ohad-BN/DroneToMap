# BLINDSPOTS, TRAINING SCOPE & 8 GB VRAM PLAYBOOK

> **Audience:** Agents designing ML/optimization stages and memory management for `DroneToMap(360MoreBetter)`.

---

## 1. What Needs to Be "Trained" (and What Must NOT Be)

A critical distinction for planning: **we are NOT training any deep neural network from scratch.**

| Component | Train from Scratch? | Mode | Notes |
|---|---|---|---|
| Monocular Depth (`Depth Anything V2` Small/Base) | **NO** | Frozen pre-trained inference (`fp16`) | ~1–2 GB VRAM; fast per-keyframe depth |
| Single-step 2D Artifact Repair (`Difix` / Inpainting) | **NO** | Frozen pre-trained inference (`fp16`) | Optional Tier-2 decoupled step only |
| Optical Flow / Feature Tracker (if needed) | **NO** | Frozen pre-trained / classical CUDA | Use only if IMU + depth needs fallback |
| **3D Gaussians** (position, scale, rotation, opacity, SH) | **Yes — per-scene optimization** | CUDA optimization (`gsplat`) | Directly optimized on the input `.OSV` video |
| **Camera Poses & Dual-Fisheye Offset** | **Yes — per-scene refinement** | Joint optimization over IMU prior | Prevents `-2.6 to -3.5 dB` pose error |

Because we start from **IMU + depth priors + warped frame `t-1` Gaussians**, per-scene optimization should converge in **far fewer iterations** than `drone360`'s 30,000-iteration static from-scratch baseline.

---

## 2. Two-Tier Blindspot / Disocclusion Strategy

When moving freely in 6DOF (e.g., `(0,0) → (1,0)` or off the drone's flight path), previously hidden regions become visible. Research shows a **two-tier** approach is far faster and cleaner than running diffusion inside the training loop:

### Tier 1 — Always-On, Zero-Diffusion Geometric & Temporal Control
1. **Multi-Frame Temporal Fusion:** Check whether a disoccluded pixel in frame `t` is actually visible in neighboring keyframes (`t-k ... t+k`). Most small parallax holes close naturally without hallucination.
2. **Visible Domain Filtering (`VisDom` pattern):** Enforce a hard multi-view visibility check during densification/pruning—block Gaussians from spawning/expanding into 3D regions observed by fewer than `K` training views (e.g., `K = 2` for wide 360° captures). This directly attacks the off-path floaters that survived `drone360.prune`.
3. **Depth & Normal Regularization (`360-GS` / `PanoGS` pattern):** Anchor flat indoor surfaces (garage floors, walls, ceilings) with monocular depth & surface-normal smoothness losses so sparse regions stay flat instead of exploding into stretched ellipsoids.

### Tier 2 — Decoupled "Render → Repair → Retrain" (Only for Real Unseen Holes)
If large holes remain in genuinely unseen regions after Tier 1:
* **Do NOT** run diffusion inside every optimization step (unstable + slow + exceeds 8 GB VRAM).
* Instead use a **decoupled 3-step loop** (inspired by **NVIDIA `Difix3D+`**, **`AuraFusion360`**, and **`Inpaint360GS`**):
  1. **Render** selected flawed off-path virtual views + rendered depth/visibility masks (`mask = unseen / low-opacity`).
  2. **Repair** only those 2D views using a **frozen, single-step** enhancer (e.g., `Difix` or depth-aware inpainting) in `fp16`, one image at a time.
  3. **Retrain** the 3DGS model for a short fine-tuning pass (e.g., a few hundred to ~2,000 iterations) treating repaired views as low-weight supervisory targets.

---

## 3. 8 GB VRAM Engineering Playbook (`RTX 4070 Laptop GPU`)

Every planning decision must stay safely under **`~7.0–7.2 GB` peak VRAM** (leaving ~1 GB headroom for Windows DWM / CUDA allocator fragmentation):

| Subsystem | Expected VRAM Budget | Required Safeguards |
|---|---|---|
| `.OSV` dual-fisheye demux & IMU parse | ~0 GB (CPU / FFmpeg) | Process sequentially; save only selected keyframes to disk |
| `Depth Anything V2` (Small/Base, `fp16`) | ~1.0–2.0 GB | Load → run keyframes → **unload & `torch.cuda.empty_cache()`** before 3DGS! |
| `gsplat` temporal optimization | ~3.0–5.5 GB | **Never cache all images in VRAM (`pin_memory` OOM!).** Stream mini-batches of crops/frames from CPU/NVMe |
| Gaussian count cap | Scales with count | Prune low-opacity / huge / non-visible splats periodically; verify opacity reset runs! |
| Optional `Difix3D+` Tier-2 pass | ~4.0–6.5 GB (`fp16` + offload) | Run **after** unloading 3DGS optimizer state; batch size = **1** image |
| Foveated CUDA Viewer | ~1.5–3.5 GB | Quantized SH2/compact storage + viewport culling |

### Memory Safety Rules for Agents
1. **Separate heavy stages by VRAM lifecycle** (extract → depth → unload → optimize → unload → optional repair → view). Never keep Depth + 3DGS Optimizer + Diffusion loaded simultaneously.
2. **Track peak VRAM in every benchmark:** Log `torch.cuda.max_memory_allocated() / 1e6` MB.
3. **Support `--downscale` and `--keyframe-stride` flags** from day one so developers can run quick 2-minute sanity tests on a short slice of a 6–8.6 GB `.OSV` file before running full flights.
