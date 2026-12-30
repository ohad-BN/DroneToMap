# ARCHITECTURE SPEC — New Winning Direction (`Direct-OSV Temporal Foveated 3DGS`)

> **Goal:** True **6DOF** 3D reconstruction from raw DJI `.OSV` 360° video with dramatically lower runtime than `drone360-gaussian-splatting` and equal-or-better visual quality, executable on an **RTX 4070 Laptop GPU (8 GB VRAM)**.

---

## 1. Strategic Choice (Why Option B Wins)

From the literature synthesis (`docs/archive/research_summary_and_strategy.md`), three directions were evaluated:

| Option | Reference Papers | Speed | True 6DOF Quality | 8 GB VRAM Feasibility | Decision |
|---|---|---|---|---|---|
| **A. Instant Feed-Forward 3DoF+** | `Splatialize`, `StreamSplat` | Fastest (~49 ms/frame, 1200× speedup) | Limited 6DOF near path only | High (inference) | Good fallback/preview mode |
| **B. Direct-OSV Dual-Fisheye + Joint IMU/Depth + Temporal 3DGS + Foveated CUDA** | `OSVplat`, `Seam360GS`, `SPaGS`, `ODGS`, `PFGS360`, `VIGS-SLAM`, `VRSplat`, `VR-HTGS` | **Fast (minutes, linear scaling)** | **Full 6DOF, metric scale, no seams** | **High** (with frame streaming + `fp16`) | **RECOMMENDED WINNER** |
| **C. Full Custom VI-360-GS-SLAM** | `VIGS-SLAM` + `ODGS-SLAM` | Real-time online (0.11–0.18 s tracking) | Very high | Low–Medium (high build risk) | Too complex for initial MVP |

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    A["Raw DJI .OSV File<br/>(6-8.6 GB dual-HEVC + protobuf meta)"] --> B["Stage 1: Direct OSV Demux & Telemetry<br/>(Front/Rear Dual-Fisheye + 4 kHz IMU + GPS/ISO)"]
    B --> C["Gyro Veto & Adaptive Keyframing<br/>(Drop motion-blurred frames + select by baseline/angle)"]
    C --> D["Stage 2: Pre-trained Monocular Depth (fp16)<br/>(Depth Anything V2 Small/Base, streamed CPU->GPU)"]
    D --> E["Stage 3: IMU-Seeded Pose Init & Joint Refinement<br/>(ENU transform, horizontal prior, soft height prior, visual reprojection)"]
    E --> F["Stage 4: Temporal Incremental 3DGS<br/>(Warped t-1 Gaussians -> init t, gsplat Fisheye/ODGS tangent-plane)"]
    F --> G["Stage 5: Two-Tier Blindspot Guard<br/>(Tier 1: VisDom + depth/normal reg | Tier 2: Optional Difix3D+ repair)"]
    G --> H["Stage 6: CUDA Foveated ('Tunnel Vision') Viewer<br/>(High SH/density in active viewport, sparse periphery)"]
```

---

## 3. Mathematical Core — The $(0,0) \to (1,0)$ Problem

For any 360° or fisheye pixel with unit viewing ray $\vec{v}$ (from camera intrinsics / dual-fisheye calibration) and metric-aligned depth $d$:

1. **Unprojection to 3D:**
   $$X = d \cdot \vec{v}$$
2. **Rigid Frame Transform from pose $P_0$ to $P_1$ (seeded by IMU relative $(R, T)$):**
   $$X_{\text{new}} = R \cdot X + T$$
3. **Parallax & Disocclusion Mask:**
   * Reproject $X_{\text{new}}$ through the target camera model (native fisheye or unit-sphere tangent plane per `ODGS` to avoid polar stretching).
   * Compare reprojected depth against target frame depth $d_1$:
     * Small residual $|z_{\text{proj}} - d_1| < \tau$: **consistent surface** → reuse/update existing Gaussian directly (temporal consistency).
     * Large residual or missing projection: **disocclusion / blindspot** → seed new Gaussians from frame `t` (or trigger Tier-2 repair if never observed across any frame).

### Why Dual-Fisheye / Tangent-Plane Beats Equirectangular & 8 Crops
* **`OSVplat` evidence:** Raw dual-fisheye yields **~2× more 3D points with lower reprojection error** than stitched panoramas.
* **`SPaGS` evidence:** Optimized spherical ray-splat rendering reaches **~26 min training / 83+ FPS** (1.5× faster than `OmniGS`, 3× faster than cubemap).
* **`Seam360GS` evidence:** Optimizing dual-fisheye extrinsics/calibration jointly removes lens-seam artifacts baked into DJI Studio exports.

---

## 4. Pipeline Stage Specifications

### Stage 1: Direct `.OSV` Ingestion (No DJI Studio)
* Demux front and rear raw HEVC fisheye streams directly using `ffmpeg` / PyAV (reference: `OSVplat` & Shotcut/MLT `osv` module).
* Decode protobuf `"CAM meta"` stream (reuse/adapt `../drone360-gaussian-splatting/src/drone360/telemetry.py`, fields `3.1.x`–`3.4.x`).
* Extract **~134 camera-orientation quaternions per frame (~4 kHz)** for:
  * **Gyro Veto:** compute angular velocity $\omega$ inside each frame's exposure window; reject frames exceeding blur threshold.
  * **Relative rotation prior $R_{t-1 \to t}$:** eliminates blind rotation search.
* Convert NEU → **ENU** right-handed coordinates immediately.

### Stage 2: Depth Priors (Pre-Trained, Frozen, `fp16`)
* Run `Depth Anything V2` (Small/Base, `fp16`, batched carefully) on selected keyframes.
* Align relative depth scale to metric units using IMU/visual displacement (remember: **indoor height telemetry drifts 1.3–1.4 m**, so anchor scale primarily on horizontal motion / triangulated feature pairs).

### Stage 3: Pose Tracking & Joint Optimization
* Do **NOT** repeat `e10`'s mistake (naive telemetry pose replacement = `-2.84 dB`).
* Initialize poses from IMU orientation + horizontal translation + smoothed soft height.
* Jointly refine `(R_t, T_t, camera_offset)` with **visual photometric / reprojection residuals** (and simple loop-closure detection when returning near an earlier horizontal position, e.g., garage start/end).
* Target sub-pixel alignment (`< 0.1–0.2°` residual rotation error; remember `0.4°` caused `-3.5 dB` in `e14`).

### Stage 4: Temporal Incremental 3DGS (`gsplat` CUDA)
* Use `gsplat` with native **fisheye / wide-angle camera model** (or `ODGS` tangent-plane projection).
* **Temporal Initialization:** When ingesting keyframe `t`, warp/carry over frame `t-1`'s Gaussians rather than starting from random points or waiting for a full COLMAP cloud.
* Only allocate extra densification iterations to **newly observed / high-error / disoccluded regions**.
* Apply `drone360`'s known `gsplat 1.5.3` opacity-reset bugfix check (`and` vs `&`) if using that exact version; prefer checking newer `gsplat` releases supporting fisheye natively.

### Stage 5: Two-Tier Blindspot Handling
* **Tier 1 (Always-on, cheap):** Temporal fusion across nearby frames + **Visible Domain Filtering (`VisDom`)** + depth/normal regularization (`360-GS` / `PanoGS`).
* **Tier 2 (Optional, decoupled):** Render worst off-path views → pass through single-step pre-trained enhancer (`Difix3D+` style) in `fp16` → run brief fine-tuning pass.

### Stage 6: CUDA Foveated ("Tunnel Vision") Viewer
* Inspired by `VRSplat` (72+ FPS) and `VR-HTGS` (120+ Hz heterogeneous tiles):
  * Partition rendered screen/sphere around active camera look vector $(\text{yaw}_0, \text{pitch}_0)$.
  * **Foveal region (center):** full Gaussian count, full SH degree (2–3), full pixel resolution, accurate depth sorting (`StopThePop`-style).
  * **Peripheral region (outer FOV):** reduced SH degree (0), lower tile resolution / aggressive culling of tiny/low-opacity splats.

---

## 5. Key Risks & Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Indoor height telemetry drift (1.3–1.4 m) | **High** (confirmed in `drone360`) | Soft height prior + visual/depth vertical constraint + loop closure |
| 8 GB VRAM exhaustion on long `.OSV` (6–8.6 GB videos) | **High** if naive | Stream keyframes from CPU/SSD; `fp16` depth; cap Gaussian count with pruning |
| Residual dual-fisheye lens seam / offset | **Medium** | Jointly optimize relative lens extrinsic rotation/translation (`Seam360GS` pattern) |
| Moving objects / reflections / water | **Medium** | Reuse optional masking (`drone360.masks`) or gyro/depth outlier rejection |
| Non-ASCII workspace path (`קורסים/מונחה עצמים`) | **High** (Windows C++/CUDA tools) | Keep temp/venv/build dirs in an ASCII path (e.g. `C:\d2m_cache`) if a tool fails |

---

## 6. Key Quantitative Evidence From Literature

* **`OSVplat`:** Raw dual-fisheye + IMU (1–4 kHz) → ~2× more 3D points with lower error vs stitched panorama + automatic Gyro Veto.
* **`SPaGS` (Eurographics 2025):** ~26 min training (1.5× faster than `OmniGS`, 3× faster than cubemap), **83+ FPS** rendering.
* **`PFGS360` (CVPR 2026):** Pose-free 360° video 3DGS, **+4.42 dB PSNR** vs prior baselines on egocentric subsets, `RPE_t ≈ 0.018`.
* **`ODGS-SLAM` (CVPR 2026):** Online 360° tracking at **0.11–0.18 s/frame**, **ATE ~0.03 m** (~3 cm).
* **`StreamSplat` (ICLR 2026):** Feed-forward dynamic 3DGS, **1,200× speedup** vs optimization (~49 ms/frame on A100).
* **`VRSplat` / `VR-HTGS` (2025–2026):** Foveated CUDA rendering hitting **72+ FPS** and **120+ Hz** on multi-million Gaussian scenes.

---

## 7. Implemented `V2` Architecture (`M2.1`–`M2.5`, Pure Python + Clean-Room CUDA C++)

The live production architecture extends Stages 1–6 with five clean-room milestones (zero `GPLv3` code copied):

1. **Stage 1 (`M2.1`) — Hardware `.OSV` Ingest (`src/d2m/osv/demux.py`):** FFmpeg `-hwaccel cuda` (`nvdec`) with automatic single CPU retry cuts `0006` `0–120 s` extract from **`270.2 s → 107.6 s` (`2.51×`)**.
2. **Stage 3 (`M2.1`) — Dense Post-BA Colored Seed Cloud (`src/d2m/pose/handeye.py`, `pose_solve.py`):** Decoupled post-BA triangulation (`min_parallax_deg=1.5°`, `max_reproj_px=2.5`, `max_depth_m=200.0`) yields **`79,402` colored landmarks** (`3.17×` `V1`) at **`0.3115 px` median Sampson**.
3. **Stage 4 (`M2.1` + `M2.2`) — `MCMCStrategy` + ENU Cubemap Skybox + 3D Bilateral Grid:**
   - `TrackedMCMCStrategy` (`src/d2m/gs/trainer.py`) decouples MCMC from `with_ut` with scale-invariant `noise_lr` and `0.002` opacity/scale regularization.
   - `DirectionalSkybox` (`src/d2m/gs/skybox.py`): branchless single-`F.grid_sample` 6-face ENU cubemap with smooth **horizon masking** (`zenith=0.700`, `nadir=0.000` — stops sidewalk bleed into the lower skybox).
   - `BilateralGridAppearance` (`src/d2m/gs/bilagrid.py`): identity-initialized per-view `3×4` trilinear grid (`auto` `8×8×6` / `16×16×8`) with detached luminance guidance and subsampled identity anchor (`1.589 → 0.937 ms/step`).
4. **Stage 4b (`M2.3`) — Loop-Safe Multi-Pass Chunking (`src/d2m/gs/chunked.py`):**
   - `neighbor_dedup` merge (exact Voronoi only between `|a - b| <= 1`; integer-voxel dedup `0.08 m` across revisited loops `|a - b| >= 2`).
   - Global pose-frame lock (`pose_refine_lr=0.0` inside chunks), cross-chunk `skybox` & `bilagrid` state merging, `keep2` before `polish_model`, adaptive `auto_polish_iters`, `--save-chunks-dir`, and `d2m-train merge-chunks` (`< 20 s` offline CPU re-merge).
5. **CUDA Hot-Path Extension (`M2.5`, `src/d2m/cuda_ops/`):**
   - Lazy JIT-compiled into ASCII `C:\d2m_cache\cuda_ext\d2m_cuda_ops` (`nvcc 12.8` + `MSVC`) with exact automatic PyTorch fallback (`HAS_D2M_CUDA_OPS`).
   - **3 clean-room kernels:** `fused_sky_bilagrid` (forward/backward + live `fused_sky_composite`), `masked_adam_step` (visibility-masked Adam matching `MCMCStrategy` state dicts), and `fused_ssim` (11×11 Gaussian window).
   - Verified **`1.65×` faster `120 s` training** (`37m 10s → 22m 30s` at `1024px`, `1.8M` GS cap), **`1.40M` final GS**, and **`192 FPS balanced @ 1080p`** with live `skybox.npz` rendering.
6. **API / UI (`M2.4`):** `engine_version: "v2" | "v1"` across `schemas.py`, `tiers.py`, `worker.py`, `LaunchJobModal.tsx`, `GET /api/viewer/{id}/skybox`, and automatic `skybox.npz` loading inside `FoveatedRenderSession`.
