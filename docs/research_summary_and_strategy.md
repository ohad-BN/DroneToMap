# Research Summary, Baseline Comparison & Winning Strategy for 360° Drone 3D Reconstruction

> **Purpose:** This document synthesizes the 2024–2026 research literature (**26 academic papers**) and market landscape (**17 commercial & open-source products/tools**) on real-time 6DOF 3D reconstruction from 360° drone video (`.OSV`), compares them directly against our baseline repository (`drone360-gaussian-splatting`), and proposes a fundamentally different **winning product strategy** that breaks past the optimization ceiling identified by the professor.

---

## Executive Summary

The existing `drone360-gaussian-splatting` pipeline produces solid initial results (~27.6–28.1 dB PSNR on-path for a parking garage, 32–36 dB on high outdoor flights), **but it is architecturally trapped**:
1. It throws away the raw dual-fisheye `.OSV` sensor data by requiring an exported **stitched equirectangular video** from DJI Studio.
2. It splits every panorama into **8 separate pinhole crops** (`960×960`, 120° FOV) so legacy COLMAP and pinhole `splatfacto` can run on them.
3. Because of that, **COLMAP incremental SfM dominates runtime** (62–66 min for 160 frames; **4.6 hours + 78 min refinement** for 360 frames). Every attempt to speed up SfM inside this crop-based architecture (*telemetry poses*, *GLOMAP*, *GLOMAP + rig*) lost **2.6–3.5 dB PSNR**.
4. Training is **static, from-scratch, and ignores temporal continuity** between consecutive video frames, and rendering lacks **foveated ("tunnel vision")** prioritization.

**Core Insight from Recent Research (2024–2026):** The winning path forward is **not** to optimize `drone360`'s pinhole-crop + COLMAP + static-`splatfacto` loop. It is to **change the architecture** along four axes:
* **Raw dual-fisheye / native spherical 3DGS** (no DJI Studio stitching, no 8-crop explosion).
* **Tightly-coupled IMU/telemetry + depth-assisted pose estimation or pose-free SLAM** (replace slow batch COLMAP with online/sequential tracking).
* **Temporal / feed-forward Gaussian initialization & depth warping** (reuse frame $t-1$'s Gaussians instead of starting from scratch, solving the $(0,0) \to (1,0)$ parallax problem directly).
* **CUDA-native foveated ("tunnel vision") rendering** (concentrate GPU budget and Gaussian detail inside the user's active viewport).

---

# Part 1: Research Summary by Project Topic

## Topic 1: Direct `.OSV` Ingestion, Camera Models & Spherical 3DGS

Traditional 3DGS assumes a narrow-FOV pinhole camera. Consumer 360° cameras (like DJI Osmo 360 / Avata 360 `.OSV`) capture **two raw ~180°+ fisheye streams plus embedded IMU/GPS/lens telemetry** inside one container.

### Key Papers
| Paper | Venue / Year | Core Contribution | Why It Matters to Us |
|---|---|---|---|
| **OmniGS** | arXiv 2024 (`2404.03202`) | Analytical derivatives for spherical camera projection; custom GPU rasterizer that splats 3D Gaussians directly onto equirectangular space. | Eliminates the 8-crop pinhole workaround and speeds up optimization. |
| **ODGS** | arXiv Oct 2024 (`2410.20686`) | Projects each Gaussian onto a **tangent plane perpendicular to its ray** on the unit sphere, avoiding polar stretching. | Cleaner geometry than naive equirectangular projection; backbone for `ODGS-SLAM`. |
| **SPaGS** | Eurographics / CGF 2025 | Ray-casting-based 3DGS for spherical panoramas with exact spherical axis-aligned bounding boxes; validated on **drone-captured 360° footage**. | Fast, accurate rendering tuned specifically for 360° drone capture. |
| **360-GS** | 3DV 2025 | Tangent-plane projection + **room layout priors** (walls/floors/ceilings) to prevent floaters in sparse indoor panoramas. | Directly addresses the texture-less wall/garage floater problem. |
| **SC-OmniGS** | ICLR 2025 | Differentiable omnidirectional camera model that **jointly optimizes intrinsics, extrinsics (poses), and Gaussians**. | Crucial for imperfect consumer 360° cameras with calibration drift. |
| **Seam360GS** | ICCV 2025 | Embeds a **dual-fisheye camera model** directly inside 3DGS optimization, solving lens separation gaps and stitching distortions. | Directly matches raw `.OSV` dual-fisheye streams—no stitching seams baked into the 3D scene! |
| **3DGUT / Fisheye-GS** *(related)* | Recent 3DGS camera-model work | Stable wide-angle / fisheye (>200° FOV) projection directly inside CUDA rasterization (supported in modern `gsplat`). | Lets us train natively on raw fisheye lenses without warping to pinhole crops. |

### Key Open-Source `.OSV` & Telemetry Tools
* **`OSVplat` (`pgodlews/OSVplat`):** Open-source pipeline designed specifically for **raw DJI `.OSV` dual-fisheye files** → Gaussian Splats (`.ply`, `.sog`, `.spz`). Demuxes both raw lens streams, skips stitching, and parses embedded IMU & lens calibration metadata directly.
* **`telemetry-parser` (AdrianEddy ecosystem):** Reference reverse-engineering framework for parsing DJI/camera internal IMU, gyroscope, accelerometer, and GPS metadata tracks (`dvtm_*`).
* **Shotcut / MLT `osv` module:** Open-source reference implementation for dual-stream HEVC demuxing (front lens, rear lens, metadata track) of `.OSV` containers.

---

## Topic 2: Replacing Slow COLMAP — Telemetry/IMU, Pose-Free & 360° SLAM

Instead of waiting hours for batch incremental SfM over thousands of pinhole crops, 2025–2026 research uses **full-sphere geometry**, **depth priors**, and **tightly-coupled IMU constraints**.

### Key Papers
| Paper | Venue / Year | Core Contribution | Key Takeaway for Our Project |
|---|---|---|---|
| **PFGS360** | arXiv Mar 2026 (`2603.23324`) | **Pose-free** 360° video 3DGS using spherical consistency-aware pose estimation + depth-inlier-aware densification. | Eliminates COLMAP entirely while exploiting consistent monocular depth priors. |
| **ODGS-SLAM** | CVPR 2026 | Dense visual SLAM built on `ODGS` using full 360° panoramic sequences (RGB/RGB-D) for real-time tracking and mapping. | 360° FOV gives vastly better rotation/translation observability under rapid drone turns. |
| **Cube-Splat** | ECCV 2026 | 360° GS-SLAM via **cubemap factorization** (shared optical center virtual views) with adjoint-consistent optimization. | Formally models what our `drone360` repo did ad hoc with crops—but inside a real-time SLAM loop. |
| **PanoGS-SLAM** | arXiv | Panoramic 3DGS-SLAM using sphere-consistent photometric loss + depth-guided Gaussian initialization. | Reduces equirectangular distortion errors during online tracking. |
| **VIGS-SLAM** | ECCV 2026 | **Tightly-coupled Visual-Inertial 3DGS SLAM**: jointly optimizes poses, depth, and IMU states (with bias modeling & loop closure). | Solves the exact failure mode of our repo's `e10` experiment (where naive telemetry poses drifted without joint optimization). |
| **Gi-SLAM** | arXiv 2025 | Gaussian-Inertial SLAM tightly coupling IMU constraints to anchor rapid camera motion. | High-frequency inertial priors stabilize Gaussian updates during fast flight. |
| **TRGS-SLAM** | Mar 2026 | IMU-aided 3DGS-SLAM with **B-spline trajectory optimization** for blurry, rolling-shutter, noisy video. | Useful for indoor/low-light drone motion blur (like the parking garage). |
| **GOLD-SLAM** | Late 2026 | Omnidirectional + **IMU + LiDAR-depth** 3DGS SLAM with unified spherical geometry. | Best-in-class multi-sensor reference architecture if depth sensors are available. |
| **CoSphere-SLAM** | Late 2026 | Multi-agent panoramic 3DGS-SLAM with spherical loop closure. | Relevant for future scaling (multi-flight / large building mapping). |

---

## Topic 3: The Math Problem — From $(0,0)$ to $(1,0)$ (Depth Warping, Parallax & 360° NVS)

To move freely from $P_0 = (0,0,0)$ to $P_1 = (1,0,0)$ given a 360° frame, a pixel direction unit vector $\vec{v}(\theta, \phi)$ and estimated depth $d$ unproject to 3D:

$$X = d \cdot \vec{v}(\theta, \phi)$$

Moving the virtual camera by $(R, T)$ reprojects every point to:

$$X_{\text{new}} = R \cdot X + T$$

This creates **parallax** (near objects shift faster than far ones) and exposes **occluded regions (holes)** that must either be filled by:
1. **Multi-frame temporal fusion** (seeing behind the object from frame $t-1$ or $t+1$), or
2. **Multi-layer / foundation-depth-guided Gaussian representations**.

### Key Papers
| Paper | Venue / Year | Core Contribution |
|---|---|---|
| **Splatter-360** | 2024–2025 | **Generalizable wide-baseline 360° 3DGS** with no per-scene optimization. Performs multi-view matching directly in the spherical domain (**spherical sweep**), using a bi-projection encoder + cross-view attention to estimate depth and splat Gaussians instantly. |
| **PanoGS** | 2026 | **Foundation-depth-guided** high-resolution 3DGS from sparse panoramic inputs for interactive Web3D exploration; uses monocular foundation depth priors to suppress depth-warping artifacts. |
| **360-GS** | 3DV 2025 | Combines tangent-plane Gaussians with planar layout priors to stabilize parallax across flat walls/floors. |

---

## Topic 4: Temporal Consistency, Streaming & Feed-Forward Video 3DGS

In video from a moving drone, frame $t$ is heavily correlated with frame $t-1$. Re-optimizing the entire scene from scratch wastes massive GPU compute.

### Key Papers
| Paper | Venue / Year | Core Contribution | Relevance |
|---|---|---|---|
| **Splatialize** | Insta360 Research, Dec 2026 | Converts **ordinary monocular 360° video of any length** into a 4D Gaussian representation for **real-time stereo playback with limited 6DOF (3DoF+)**—**feed-forward, no SfM/poses, no per-scene optimization**. Uses overlapping tangent views, keyframe multi-layer Gaussians (SHARP priors), optical-flow deformation fields, and depth-consistency tracking. | **Closest match to a fast "instant 6DOF from 360° video" product direction.** |
| **StreamSplat** | ICLR 2026 | **Online, feed-forward reconstruction** of dynamic 3D scenes from uncalibrated video streams of arbitrary length. Uses probabilistic 3D Gaussian sampling, bidirectional deformation fields, and adaptive Gaussian fusion. | Ideal blueprint for reusing frame $t-1$ Gaussians and fusing new geometry in real time. |
| **4DGS360** | 2026 | Diffusion-free 360° dynamic Gaussian reconstruction from a single video using occlusion-aware init and 3D tracking (`AnchorTAP3D`). | Strong ideas for preventing drift across extreme viewpoints. |
| **SGSS** | ACM MMSys 2025 | **Streaming 6DOF navigation** of 3DGS scenes via spatial partitioning, importance-based pre-sorting, and incremental WebGL2 visibility streaming. | Solves the product delivery problem: big drone maps running smoothly in a viewer. |
| **GIFStream** | CVF | End-to-end compressed 4D Gaussian immersive video using a canonical space + deformation field + time-dependent feature stream (~30 Mbps real-time). | Shows how to compress large video-to-6DOF outputs for practical sharing. |

---

## Topic 5: Foveated Rendering ("Tunnel Vision") & High-Speed CUDA Engines

In a 360° scene, rendering every direction and peripheral pixel at full Gaussian fidelity wastes GPU cycles. Foveated rendering aligns GPU compute with **where the user is actually looking**.

### Key Papers
| Paper | Venue / Year | Core Contribution |
|---|---|---|
| **VR-Splatting** | I3D 2025 / PACMCGIT | **Hybrid foveated architecture:** low-detail smooth Gaussians in the periphery + sharp neural points (with a tiny CNN) strictly inside the fovea. |
| **VRSplat** | PACMCGIT May 2025 | **Single-dispatch foveated CUDA rasterizer** combining `Mini-Splatting` compression, `StopThePop` view-consistent sorting, and Optimal Projection. Hits 72+ FPS on VR headsets. |
| **Fov-GS** | IEEE TVCG 2025 | **Foveated 3DGS for dynamic scenes** guided by Human Visual System (HVS) eccentricity, separating static/dynamic updates by gaze angle. |
| **VR-HTGS** | VMV 2026 | **Heterogeneous tile-based rasterizer** adapting tile resolution dynamically around gaze coordinates; keeps millions of Gaussians running past **120 Hz**. |

### Key Open-Source CUDA / GPU Engines
* **`gsplat` (`nerfstudio-project/gsplat`):** Industry-standard CUDA-accelerated 3DGS rasterizer. Now supports **fisheye, FTheta, pinhole, and LiDAR sensor models**, sparse 3DGS, multi-GPU, and MCMC densification.
* **`LichtFeld Studio` (`MrNeRF/LichtFeld-Studio`):** Fast local open-source CUDA trainer & editor (alternative to Postshot); exports `.ply`, `.sog`, `.spz`.
* **`SuperSplat` (PlayCanvas):** Open-source browser-based 3DGS viewer/editor.
* **`Brush`:** Open-source WebGPU-based 3DGS trainer/renderer (works on non-NVIDIA GPUs too).

---

## Topic 6: Commercial Product Landscape (10 Products)

| Product | Type | `.OSV` / 360° Support | Key Positioning |
|---|---|---|---|
| **FreeGaussian** | Commercial platform | **Native raw DJI `.OSV` + IMU** | Automatic metric scale, level floors, no stitching seams. |
| **360 Gaussian Pro** | Commercial tool | **Native raw `.OSV` / 360°** | Specialized 360° capture prep & splat workflow. |
| **Splatica** | Commercial platform | 360° / drone video | Automated virtual tour 3DGS hosting. |
| **Jawset Postshot** | Desktop (CUDA) | Indirect (needs prep/crops) | High-fidelity local training & control, NVIDIA GPU required. |
| **XGRIDS (PortalCam / Lixel + LCC)** | Enterprise HW + SW | Multi-lens 360° + **LiDAR** | Survey-grade digital twins & industrial AEC; expensive hardware. |
| **Polycam** | Mobile / Web Cloud | 360° web upload (paid tier) | Creator-friendly cloud processing & sharing. |
| **Luma AI** | Mobile / Cloud | Standard video focus | Polished UX, weaker on raw 360° walkthrough ingestion. |
| **KIRI Engine** | Mobile / Web Cloud | General video/photo | Cross-platform cloud photogrammetry & 3DGS. |
| **MipMap** | Cloud / Desktop | 360° alternatives | Cloud/desktop alternative to bypass local hardware limits. |
| **Splatware** | Cloud / Desktop | 360° alternatives | Cloud/desktop alternative for 360° splatting. |

---

# Part 2: Deep Comparison vs. `drone360-gaussian-splatting`

## Side-by-Side Architecture Comparison

| Dimension | Current `drone360-gaussian-splatting` | State-of-the-Art (2024–2026 Research & Tools) |
|---|---|---|
| **Input Format** | Stitched equirectangular 4K `.mp4` exported manually from DJI Studio (separate `.OSV` used only post-hoc for scale check) | **Raw dual-fisheye `.OSV`** demuxed directly (`OSVplat`, `Seam360GS`, `FreeGaussian`)—no stitching artifacts, no manual export |
| **Camera Representation** | Splits each frame into **8 pinhole crops** (`960×960`, 120° FOV) → 8× image explosion | **Native spherical / tangent-plane / dual-fisheye** camera model (`OmniGS`, `ODGS`, `Seam360GS`, `gsplat` fisheye) |
| **Pose Estimation (SfM)** | Batch **COLMAP 3.9.1 incremental mapper**: **62–66 min** (160 frames), **4.6 h + 78 min BA** (360 frames) | **Tightly-coupled Visual-Inertial SLAM** (`VIGS-SLAM`, `ODGS-SLAM`), **Pose-free + depth priors** (`PFGS360`), or **Feed-forward** (`Splatialize`, `StreamSplat`) |
| **Use of DJI IMU / Telemetry** | Used *after* COLMAP via Umeyama alignment (or naive pose init `e10`, which lost **-2.6 dB** due to height drift) | **Jointly optimized** with visual features/Gaussians (`VIGS-SLAM`, `SC-OmniGS`, `TRGS-SLAM`), giving real-time metric scale and drift resistance |
| **Training Paradigm** | **Static `splatfacto`**, 30k iterations from scratch, no temporal link between frame $t-1$ and $t$ | **Incremental / temporal / feed-forward** reuse of previous frames' Gaussians (`StreamSplat`, `Splatialize`, `Splatter-360`) |
| **Depth / Parallax Handling** | Depth Anything V2 used only *post-hoc* for virtual drone collision tests; not used in training/warping | **Consistent depth priors baked into Gaussian initialization & densification** (`PFGS360`, `PanoGS`, `Splatter-360`) |
| **Off-Path 6DOF Quality** | Garage: **27.56 dB on-path → ~19 dB at 1–4 m off-path**; floaters remain even after pruning (`drone360.prune`) | Layout/tangent constraints (`360-GS`, `ODGS`) + depth priors (`PanoGS`) + dual-fisheye seam removal (`Seam360GS`) |
| **Rendering Speed / Viewport Focus** | Full-scene standard rasterizer (`scene.d3sh` SH deg 2, 26.29 dB browser export); **no foveation** | **Foveated single-dispatch / heterogeneous-tile CUDA rasterizer** (`VRSplat`, `VR-HTGS`, `Fov-GS`) → 72–120+ FPS |
| **Scale of Known Bottlenecks** | `pin_memory` OOM on long flights (~5,000 crops); slow SfM scales super-linearly | Streaming / partitioned loading (`SGSS`, `GIFStream`) + online keyframe processing |

## Why the Professor's Optimizations Hit a Dead End

The repo's own experiment logs prove the bottleneck is **architectural, not tuneable**:
* **Telemetry pose replacement (`2026-11-telemetry-sfm.md`):** 3× faster SfM (62 min → 22 min), **but -2.6 to -2.8 dB PSNR** (27.56 → 24.72 dB; 24.97 dB with rig constraint). Start-to-end drift jumped from 0.13 m to **1.9 m** because sequential matching + drifted indoor height telemetry lacked loop closure and joint inertial optimization.
* **Global SfM / GLOMAP (`2026-11-global-sfm.md`):** Plain GLOMAP collapsed (**15.65 dB**). Even with COLMAP 4's camera rig model (8× faster, 7.9 min), accuracy was off by ~0.4° (~2 px), causing **-3.5 dB PSNR** (24.09 dB). Adding a 47-min final BA only recovered 0.3 dB (24.36 dB).
* **Floaters, exposure comp, `splatfacto-big`, scale reg (`roadmap.md`):** All tried—**zero meaningful gain away from the flight path**.
* **More frames (`2026-11-offpath-quality.md`):** 2× frames gave +1–2 dB near the path, **4.5× gave no further gain**, while SfM runtime exploded.

> **Diagnosis:** Every attempted fix tried to make *COLMAP + 8 stitched pinhole crops + static `splatfacto`* go faster or look better. The ceiling comes from **splitting the sphere into uncalibrated pinhole crops, estimating poses disconnected from IMU/depth, and training static Gaussians from scratch**.

---

# Part 3: Winning Product Strategy (A Different Direction)

Below is a comparison of **three distinct architectural directions** away from `drone360-gaussian-splatting`:

| Strategy | Core Architecture | Speed | Visual / 6DOF Quality | Feasibility (Semester / GPU) | Best For |
|---|---|---|---|---|---|
| **Option A: Instant Feed-Forward 3DoF+ / Limited 6DOF** (`Splatialize`-inspired) | Raw 360° frames → Depth estimator → Unproject to multi-layer Gaussians → Optical-flow / warp from frame $t-1$ to $t$ (no COLMAP!) | **Fastest** (near real-time / seconds per clip) | High near path; **limited 6DOF** (degrades far from trajectory) | **High** (clean CUDA/PyTorch prototype) | Fast interactive playback & instant preview product |
| **Option B: Direct Dual-Fisheye + IMU/Depth-Guided Incremental 3DGS** (**Recommended Winner**) | Raw `.OSV` dual-fisheye + parsed IMU → Joint IMU/depth-assisted pose tracker (no COLMAP crops!) → Incremental temporal 3DGS (`gsplat` fisheye / `ODGS` tangent-plane) → **Foveated CUDA viewer** | **Fast** (minutes, not hours; scales linearly) | **High** (true 6DOF, metric scale, no seams, fewer floaters) | **High–Medium** (reuses `OSVplat` / `gsplat` CUDA + custom temporal & foveated layers) | **True product upgrade** over `drone360`—faster *and* better-looking |
| **Option C: Full Tightly-Coupled VI-360-GS-SLAM** (`VIGS-SLAM` + `ODGS-SLAM`) | Custom real-time visual-inertial factor graph + spherical 3DGS SLAM with loop closure | Real-time online | Very high 6DOF & tracking robustness | **Low–Medium** (very high engineering complexity from scratch) | Research-grade robotics / autonomous flight stack |

## Recommended Winning Architecture: **Option B (Phased Hybrid)**

### Old Pipeline (`drone360`) vs. New Pipeline (Recommended)

```mermaid
flowchart TD
    subgraph OLD["Old Baseline: drone360-gaussian-splatting (Slow / Hit Ceiling)"]
        O1["DJI Studio Export<br/>(Stitched 4K MP4)"] --> O2["Split into 8 Pinhole Crops<br/>(8x image explosion)"]
        O2 --> O3["COLMAP Incremental SfM<br/>(1-5 hours, no IMU)"]
        O3 --> O4["Static splatfacto<br/>(30k iters from scratch)"]
        O4 --> O5["Standard Viewer<br/>(No foveation)"]
    end

    subgraph NEW["Proposed New Direction: Direct-OSV Temporal Foveated 3DGS"]
        N1["Raw DJI .OSV File<br/>(Dual-Fisheye + IMU/GPS)"] --> N2["Direct Dual-Stream Demux<br/>+ IMU/Calibration Parser"]
        N2 --> N3["Depth- & IMU-Assisted Tracking<br/>(Online / Joint Optimization, No Pinhole Crops)"]
        N3 --> N4["Incremental / Temporal 3DGS<br/>(Init frame t from warped frame t-1 Gaussians)"]
        N4 --> N5["CUDA Foveated ('Tunnel Vision') Viewer<br/>(High detail in active viewport, sparse periphery)"]
    end
```

### Concrete 4-Phase Execution Plan (Matching Professor's Hints)

1. **Phase 1 — Direct `.OSV` & IMU Extraction (Days 1–3)**
   * Stop relying on DJI Studio exports. Use/adapt `OSVplat` / `telemetry-parser` concepts on our actual `.OSV` files in `data/` to extract:
     * Raw front & rear fisheye frames
     * High-frequency IMU (gyro, accelerometer), gravity vector, lens calibration, and GPS/altitude.
   * **Win:** Eliminates stitching seams and manual export; provides exact metric scale and orientation priors immediately.

2. **Phase 2 — Prototype the $(0,0) \to (1,0)$ Depth Warping & Temporal Reuse (Weeks 1–2)**
   * Build a clean, standalone CUDA/PyTorch prototype: take frame $t$ and its depth map $d$, unproject $X = d \cdot \vec{v}(\theta,\phi)$, apply relative IMU/pose $(R, T)$ to warp to frame $t+1$ (or $(0,0) \to (1,0)$).
   * Initialize frame $t+1$'s Gaussians from frame $t$'s warped Gaussians (updating only newly disoccluded regions & motion—inspired by `StreamSplat` and `Splatialize`).
   * **Win:** Solves the professor's exact mathematical challenge AND directly tests temporal consistency speedup + quality gain.

3. **Phase 3 — Native Spherical / Fisheye 3DGS Training & Pose Refinement (Weeks 2–4)**
   * Replace the 8-crop pinhole pipeline with `gsplat`'s native **fisheye / wide-angle camera model** (or tangent-plane `ODGS` / `Seam360GS` formulation) + **joint pose/calibration refinement** (`SC-OmniGS` / `PFGS360` ideas) so residual IMU drift doesn't cause the -2.6 dB loss seen in `e10`.
   * Add lightweight depth/planar regularization (`360-GS` / `PanoGS`) to suppress garage/corridor floaters.
   * **Win:** Eliminates the 1–5 hour COLMAP bottleneck while maintaining sub-pixel alignment.

4. **Phase 4 — Foveated ("Tunnel Vision") CUDA Viewer (Weeks 4–6)**
   * Implement viewport-aware rendering inspired by `VRSplat` / `VR-HTGS`:
     * Full Gaussian density / SH degree / crisp sorting inside the user's central viewing cone.
     * Downsampled / low-SH / pruned peripheral tiles outside the viewport.
   * **Win:** Noticeably sharper perceived image quality ("more beautiful") at dramatically higher FPS ("faster") on the same NVIDIA GPU.

---

## Key Metrics to Beat (Against `drone360` Baseline)

To prove the new direction beats the old repo on the **same `.OSV` footage** (`data/`):
* **End-to-end reconstruction time:** Beat **66 min** (160 frames) / **5.9 hours** (360 frames) → target **< 5–15 min** (or near real-time for Option A preview).
* **On-path PSNR (garage):** Match or beat **27.56–28.1 dB** (do *not* repeat the -2.6 / -3.5 dB drop of `e10`/`e14`).
* **Off-path PSNR (1–4 m away):** Beat **~19 dB** with visibly fewer floaters.
* **Interactive FPS:** Real-time **60–120+ FPS** with foveated rendering enabled vs. baseline viewer.
* **Workflow friction:** Single-step **raw `.OSV` input** (zero manual DJI Studio export).
