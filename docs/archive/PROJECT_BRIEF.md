# PROJECT BRIEF — DroneToMap (`360MoreBetter`)

> **Audience:** AI coding/planning agents and developers working on this repository.  
> **Language:** English (canonical technical specification).  
> **Status:** Pre-planning / research complete; ready for architecture & MVP planning.

---

## 1. Mission Statement

Build a **dramatically faster, higher-quality, interactive 6DOF 3D reconstruction pipeline** from raw **DJI 360° `.OSV` drone video** running on **NVIDIA CUDA**, replacing the slow, ceiling-bound architecture of the legacy baseline repository (`../drone360-gaussian-splatting/`).

The professor explicitly instructed us **NOT** to keep optimizing the legacy pipeline (`DJI Studio export → 8 pinhole crops → COLMAP incremental SfM → static splatfacto`). Multiple optimization attempts already failed to produce a meaningfully better product. We must pursue a **fundamentally different architectural direction**.

---

## 2. Workspace Layout & Ground-Truth Assets

| Path | Role |
|---|---|
| `../data/DJI_20261125163318_0005_D.OSV` | Raw DJI 360° flight video (**6,024.7 MB / ~6.02 GB**) |
| `../data/DJI_20261125163926_0006_D.OSV` | Raw DJI 360° flight video (**7,542.2 MB / ~7.54 GB**) |
| `../data/DJI_20261207143158_0008_D.OSV` | Raw DJI 360° flight video (**8,585.2 MB / ~8.59 GB**) |
| `../drone360-gaussian-splatting/` | Legacy baseline repo (reference for metrics, telemetry schema, failure modes) |
| `docs/archive/3d_360_drone_reconstruction.md` | Original Hebrew project brief & professor's hints |
| `docs/archive/research_summary_and_strategy.md` | Literature review summary (26 papers, 17 commercial/OSS tools) |
| `docs/archive/PROJECT_BRIEF.md` | **This file** — master agent onboarding & rules |
| `docs/archive/BASELINE_DIAGNOSIS.md` | Quantitative breakdown of `drone360` bottlenecks & `.OSV` protobuf schema |
| `docs/archive/ARCHITECTURE_SPEC.md` | Proposed winning architecture, math, pipeline stages & target metrics |
| `docs/archive/BLINDSPOTS_AND_TRAINING.md` | What to train (and NOT train), blindspot filling & 8 GB VRAM playbook |
| `docs/archive/ROADMAP.md` | Master 0-to-product roadmap (10 milestones `M0`–`M9`, CLI, CUDA, backend, frontend) |
| `docs/archive/MILESTONE_PLAYBOOK.md` | Agent protocol & templates for planning/testing/closing each milestone |
| `docs/archive/milestones/` | Per-milestone plans (`M<N>_PLAN.md`) and handoff reports (`M<N>_REPORT.md`) |
| `.agents/skills/` | Specialized workspace skills for agents implementing each subsystem |

---

## 3. Target Hardware & Runtime Constraints

Measured locally on this development machine:
* **OS:** Windows (PowerShell 5.1 shell)
* **GPU:** `NVIDIA GeForce RTX 4070 Laptop GPU`
* **VRAM:** **`8,188 MiB` (~8 GB VRAM)**
* **Driver:** `621.47` (CUDA 12.x compatible)

### Hard Engineering Rules Imposed by Hardware
1. **No foundation-model training from scratch.** Never plan to train diffusion models, optical-flow networks, or large feed-forward transformers locally.
2. **Stream/page frames from CPU/disk.** Never pin thousands of full-resolution images into VRAM (the legacy repo hit `CUDA error: out of memory` in `pin_memory` at ~5,000 crops).
3. **Prefer `fp16` / `bf16` for all pre-trained inference** (e.g., monocular depth estimation).
4. **Do NOT leave Windows non-ASCII path traps:** Note the workspace path contains Hebrew characters (`קורסים/מונחה עצמים`). Some native tools (e.g., older COLMAP/CUDA extensions) fail on non-ASCII paths; keep build/cache/temp outputs in safe ASCII paths if a tool requires it.

---

## 4. Non-Negotiable Architectural Rules (Pivot Constraints)

When planning or implementing code in `DroneToMap(360MoreBetter)`:
1. **NO manual DJI Studio export step.** Ingest raw `.OSV` directly (dual-fisheye video streams + embedded protobuf IMU/telemetry).
2. **NO 8-crop pinhole explosion.** Do NOT split every 360° frame into 8 independent pinhole images for legacy COLMAP. Use native dual-fisheye / spherical / tangent-plane camera modeling.
3. **NO batch COLMAP incremental SfM as the primary pose solver.** Use embedded high-rate IMU/orientation + visual/depth-assisted tracking and joint pose refinement.
4. **NO blind trust of indoor telemetry height.** Telemetry altitude drifts **1.3–1.4 m** indoors (documented in `BASELINE_DIAGNOSIS.md`). Always treat height as a soft prior to be refined jointly.
5. **NO static from-scratch training ignoring temporal continuity.** Reuse warped/initialized geometry from frame `t-1` when adding frame `t`.
6. **Design for Foveated ("Tunnel Vision") CUDA rendering.** Concentrate Gaussian detail, sorting precision, and SH degree inside the user's active viewing cone.

---

## 5. Success Criteria (Must Beat Legacy Baseline)

| Metric | Legacy `drone360` Baseline | New Target |
|---|---|---|
| Input workflow | Manual DJI Studio MP4 export + `.OSV` | **Direct raw `.OSV` ingestion** (single command) |
| Pose + mapping time (160 frames) | **62–66 min** (SfM alone) | **< 5–10 min** (end-to-end target) |
| Pose + mapping time (360 frames) | **4.6 h + 78 min BA** (SfM alone) | **Linear scaling**, target **< 15–20 min** |
| On-path PSNR (garage benchmark) | **27.56–28.1 dB** | **≥ 27.5–28.5+ dB** (no -2.6/-3.5 dB regression!) |
| Off-path PSNR (1–4 m away) | **~19 dB** with floaters | **Measurably higher + visibly fewer floaters** |
| Interactive viewer FPS | Baseline full-scene rasterizer | **60–120+ FPS** with foveated CUDA rendering |
| Path closure (start-to-end, garage) | 0.13 m (COLMAP), 1.9 m (naive telemetry `e10`) | **< 0.25 m** via joint pose refinement |

---

## 6. Available Project Skills

Agents should load the relevant skill(s) before implementing or planning each subsystem:
* `.agents/skills/milestone-planner/SKILL.md` — Standardized agent workflow for decomposing any milestone (`M0`–`M9`) into Phases → Sub-Phases → Agenda → 5-Layer Tests → Exit Gates & handoff reports.
* `.agents/skills/osv-ingestion-and-telemetry/SKILL.md` — Raw `.OSV` dual-fisheye demuxing, DJI Avata 360 protobuf telemetry decoding, Gyro Veto blur filtering, indoor height-drift guardrails.
* `.agents/skills/temporal-360-gs-and-warping/SKILL.md` — Native fisheye/spherical 3DGS, $(0,0) \to (1,0)$ depth warping math, temporal `t-1 → t` Gaussian reuse, joint pose refinement, two-tier blindspot filling, 8 GB VRAM management.
* `.agents/skills/foveated-cuda-and-benchmarking/SKILL.md` — Viewport-adaptive foveated CUDA rendering (`VRSplat`/`VR-HTGS` patterns) and standardized benchmarking against `drone360`.
