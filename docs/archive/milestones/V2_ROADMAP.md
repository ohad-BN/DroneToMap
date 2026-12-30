# Version 2 (`V2`) Master Roadmap — Pure Python + CUDA Quality & Speed Leap

> **Status:** `DRAFT — Awaiting Approval`  
> **Branch:** `devohad` (base commit `555b583`, following `M11` `PASS`)  
> **Hardware Anchor:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB VRAM, CUDA 12.8)`, `63.1 GB` RAM, Windows PowerShell 5.1  
> **Hard VRAM Cap:** **`7,200 MB`** (target `<= 6,500–6,800 MB` for `2.0M` GS single-pass)  
> **Portability Target:** Preserve `6 GB RTX` (`devenav`) compatibility via `Quick` / capped presets.

---

## 1. Strategic Objective & Clean-Room Attribution Policy

**Goal:** Reach **~85–90% of `spirula-studio`'s visual quality** on `DJI Avata 360` (`.OSV`) footage using **100% original Python + PyTorch + CUDA (`gsplat 1.5.3`) code** — while keeping **zero `GPLv3` code contamination** and preserving our unique **CUDA Foveated Renderer (`105–423 FPS @ 1080p`, up to `2.38×` speedup)**, 6DOF Drone Studio UI, and automated `e6` benchmark suite.

### Clean-Room Attribution Policy
- **Zero code copied from `spirula-studio` (`GPLv3`).** No `.cpp`, `.cu`, `.slang`, or shader files from `../spirula-studio/` are copied or linked into `DroneToMap(360MoreBetter)`.
- All `V2` modules are written from scratch in Python/PyTorch/CUDA, referencing:
  - **Public academic papers:** `3DGS-MCMC` (Kheradmand et al., NeurIPS 2024), `Bilateral Grid` / `PPISP` appearance modeling, `Spherical Voronoi` directional skybox (Di Sario et al., CVPR 2026), and Dual-Fisheye Rig-BA.
  - **Architectural inspiration:** high-level design insights observed during our `spirula-studio` (`2026.12.15`, `GPLv3`) benchmark — explicitly cited in README, reports, and presentation slides alongside an independent **SOTA Reference** row.

---

## 2. Verified Baseline Anchor Table (`DJI_20261125163926_0006_D.OSV`, RTX 4070 8 GB)

| Pipeline / Run | Scope | Extract | Pose / SfM | Train (`opt_s`) | Total Time | Final GS | Quality (PSNR / SSIM) | `1080p` Foveated FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`Legacy e6`** *(ref)* | Garage `142 s` (`160 f`) | Manual Studio | `62–66 min` | `~30k` static | `62–66+ min` | — | `27.56 dB / 0.909` | — |
| **`V1` `m10_p5_ultra_0006_120s`** *(meas.)* | `0006` `0–120 s` (`376` kfs) | `270.2 s` | `214.9 s` (`25,034` pts) | `28m 34s` (`25k`, `1024px`) | **`36m 39s`** | `759,107` | `21.45 raw / 23.52 exp dB`, `SSIM 0.723 / 0.741` | `209 / 271 / 307` (`525 MB`) |
| **`V1` `m12_full_0006_hero_1536`** *(meas.)* | `0006` **`0–356.7 s`** (`649` kfs, `16` ch) | `305.4 s` | `345.0 s` (`24,815` pts) | `3h 13m 20s` (`1536px`) | **`3h 28m`** | `2,843,777` | `18.42 raw / 19.46 exp dB`, `SSIM 0.762` *(merge collapse from `23.8 dB` chunks!)* | `98 / 191 / 232` (`1,965 MB`) |
| **`Spirula Studio 2026.12.15`** *(SOTA ref, meas.)* | `0006` `0–120 s` (`239` pairs) | **`51.5 s`** (`180.8 FPS`) | **`68.1 s`** (`478/478`, `160,286` pts) | **`11m 57s`** (`15k`, `skybox`, `ppisp`) | **`13m 56s`** | **`2,000,000`** | Train tail `23.7–25.2 dB`, **`SSIM 0.922–0.954`** | **`210 / 257 / 307`** (`1,382 MB`, our renderer!) |
| **`V2` Target** *(Python + CUDA)* | `0006` `0–120 s` | **`~60–90 s`** | **`~3.5–5 min`** (`100k–160k` pts) | **`~14–20 min`** (`15k` `MCMC`, `2M` GS + `Bilagrid` + `Skybox`) | **`~19–26 min`** | **`~2,000,000`** | **`>= 24.5–26.5 dB exp`**, **`SSIM >= 0.85–0.90`** | **`>= 120 / 180+ / 240+`** (`< 6.8 GB` train VRAM) |

*(Note: `Class Demo ★` `m10_5_hero_0006_25s` remains pinned and untouched as the `V1` presentation anchor.)*

---

## 3. Dependency Graph

```mermaid
flowchart LR
    M11["M11: V1 Release (PASS)"] --> M2_1["M2.1: HW Decode, Dense Rig-BA & MCMC Core"]
    M2_1 --> M2_2["M2.2: 3D Bilateral Grid & Diff. Skybox"]
    M2_2 --> M2_3["M2.3: Loop-Safe Chunked MCMC & Full-Flight Scale"]
    M2_3 --> M2_4["M2.4: V2 Auto-Tiers, UI v2 & 4-Way Paper Benchmark"]
```

---

## 4. Four-Milestone `V2` Decomposition (`M2.1`–`M2.4`)

| ID | Milestone | Plan / Status | Primary Modules & Deliverables | Key Exit Gate |
| :--- | :--- | :--- | :--- | :--- |
| **`M2.1`** | **Fast GPU Ingest (`nvdec`), Dense Rig-BA Seeding & `MCMCStrategy` Fast-Schedule Core** | [M2_1_PLAN.md](M2_1_PLAN.md) · [M2_1_REPORT.md](M2_1_REPORT.md) (**`PASS w/ caveats`**) | `src/d2m/osv/demux.py`, `src/d2m/cli/osv_extract.py`, `src/d2m/cli/pose_solve.py`, `src/d2m/pose/handeye.py`, `src/d2m/gs/init_points.py`, `src/d2m/gs/trainer.py`, `src/d2m/cli/train_gs.py` | `0006_120s`: **`107.6 s`** extract (`2.51×`), **`79,402`** dense pts, **`27m 27s`** total, **`22.21/24.15 dB`**, `SSIM 0.744/0.752`, **`3.48 GB`** VRAM, **`179/247/298 FPS @ 1080p`** |
| **`M2.2`** | **Spatial 3D Bilateral Grid (`16×16×8`) & Differentiable Directional Skybox** | [M2_2_PLAN.md](M2_2_PLAN.md) · [M2_2_REPORT.md](M2_2_REPORT.md) (**`PASS w/ caveats`**) | New `src/d2m/gs/{bilagrid,skybox}.py`; integrated in `trainer.py`, `eval.py`, `train_gs.py` | `0006_120s`: **`22.56 raw / 23.58 exp dB`** (`max 33.54`, gap `1.02 dB`), `SSIM 0.746`, **`4.36 GB`** VRAM, **`209/254/289 FPS @ 1080p`** |
| **`M2.3`** | **Loop-Safe Multi-Pass Chunked `MCMC` & Full-Flight Scale (`M12` Hotfix Integration)** | [M2_3_PLAN.md](M2_3_PLAN.md) · [M2_3_REPORT.md](M2_3_REPORT.md) (**`L1–L3 PASS`**) | `chunked.py`, `trainer.py`, `train_gs.py` (`neighbor_dedup`, `pose_refine_lr=0`, `M2.2` state merge, `keep2` before polish, `merge-chunks`) | **`199/199` pytest (`49.5 s`)**; real slice & full `0006`/`0008` awaiting approval |
| **`M2.4`** | **`V2` Auto-Tiers (`6 GB`/`8 GB`), Studio UI v2 & 4-Way Paper Benchmark** | [M2_4_PLAN.md](M2_4_PLAN.md) · [M2_4_REPORT.md](M2_4_REPORT.md) (**`PASS`**) | `src/d2m/api/{tiers,worker,schemas,routes_viewer}.py`, `stream.py`, `frontend/`, `docs/V2_BENCHMARK_REPORT.md` | `6 GB` tier `1,500 MB`; UI build **`2.64 s`** (`0` err); **`203/203`** pytest; 4-way paper report published |
| **`M2.5`** | **Targeted Clean-Room CUDA C++ Hot-Path Kernels (`1536–1600px`)** | [M2_5_PLAN.md](M2_5_PLAN.md) (**`PASS`**) | New `src/d2m/cuda_ops/{__init__.py,kernels.cu,bindings.cpp}` (fused sky+bilagrid, masked MCMC Adam, fused SSIM) | **`3/3` parity pass**; `0006_120s` train **`37m 10s → 22m 30s` (`1.65×`)**, **`1.40M` GS**, **`192 FPS @ 1080p`** w/ sky |

---

## 5. Honest Ceilings — Python + CUDA vs. Native C++ (`spirula-studio`)

Be transparent in all reports and professor presentations about what pure Python + `gsplat 1.5.3` will and will **not** beat:

1. **Image quality on `120 s` (`2.0M` GS):** Achievable **~85–90%** of `spirula-studio` because rendering, gradients, SSIM, and Adam already run inside compiled CUDA kernels.
2. **VRAM capacity ceiling (`8 GB` RTX 4070):** Python + `gsplat` caps comfortably at **`~3.5–4.5M` GS** per pass, vs **`10M` full-SH3 GS** in `spirula`'s custom C++ quantized training kernels. Writing custom quantized CUDA training kernels is intentionally out of scope for `V2`.
3. **Residual wall-clock speed:** Native C++ with zero Python dispatch overhead + GPU video decode + Vulkan SfM stays **`~1.4×–2.0×` faster** than Python + `gsplat` even after `M2.1`'s `nvdec` and `rate-boost`.
4. **Hard low-texture SfM:** Learned feature matchers (`ALIKED`/`LightGlue`, `LoMa`, `GP3P`) outperform `RootSIFT` on featureless white walls (e.g., `0008` indoor balloon). On textured outdoor flights (`0005`, `0006`), our `Rig-BA` already achieves `0.256–0.318 px` Sampson error.
