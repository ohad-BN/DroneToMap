# DroneToMap (`360MoreBetter`) — `V2`

Local-first spatial reconstruction turning **raw DJI Avata 360 `.OSV` drone video** directly into an interactive **6DOF 3D Gaussian Splatting** studio — with **zero manual DJI Studio export**, **zero COLMAP**, **100% original Python + PyTorch + CUDA C++ (`gsplat 1.5.3` + `d2m_cuda_ops`)**, and **real-time CUDA foveated rendering (`129–423 FPS @ 1080p`)**.

> **Status:** **`V1` (`M0`–`M11`) & `V2` (`M2.1`–`M2.5`) Complete** (Branch: `devohad`, `203/203` pytest + `3/3` `M2.5` CUDA parity)  
> **Hardware Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, CUDA 12.8)` · Auto-tunes for `6 GB RTX` laptops (`Quick / 6 GB`, **`1,097–1,500 MB`** VRAM)  
> **Benchmarks & Clean-Room Attribution:** [docs/V2_BENCHMARK_REPORT.md](docs/V2_BENCHMARK_REPORT.md) · [docs/FINAL_BENCHMARK_REPORT.md](docs/FINAL_BENCHMARK_REPORT.md)

---

## `V2` Architecture (`M2.1`–`M2.5`)

```mermaid
flowchart LR
    OSV["Raw DJI .OSV\n(Dual-Fisheye HEVC + ~4 kHz IMU)"] --> M1["osv-extract (nvdec)\n-hwaccel cuda + Gyro Veto\n(2.51x faster: 107.6 s / 120 s)"]
    M1 --> M3["d2m-pose (Dense Rig-BA)\n79.4k Colored Landmarks\n0.31 px Sampson (Zero COLMAP)"]
    M3 --> M4["d2m-train (V2 MCMC + CUDA Ops)\nHorizon Skybox + 3D Bilagrid\n+ neighbor_dedup Chunks"]
    M4 --> CU["d2m_cuda_ops (Clean-Room .cu)\n1. fused_sky_bilagrid\n2. masked_adam_step\n3. fused_ssim (1.65x faster!)"]
    CU --> M6["d2m-render\nCUDA Foveated Renderer\n+ Live skybox.npz (192 FPS @ 1080p)"]
    M6 --> API["d2m-api (FastAPI)\nV2/V1 Engine Toggle + /skybox\nSingle-GPU Mutex + /docs"]
    API --> UI["React 18 + Three.js Studio\nLive Monitor + 6DOF Viewer\n+ Foveation A/B + e6 Compare"]
```

### What's New in `V2` (100% Original Code — Zero `GPLv3` Contamination)
- **`M2.1` — GPU Ingest, Dense Rig-BA & `MCMCStrategy`:** FFmpeg `-hwaccel cuda` (`2.51×` faster extract), decoupled post-BA colored landmark cloud (`25k → 79.4k` pts, `0.3115 px` Sampson), `TrackedMCMCStrategy`, and fast-schedule flags.
- **`M2.2` — ENU Cubemap Skybox & 3D Bilateral Grid:** Branchless single-`grid_sample` **6-face ENU cubemap skybox** with `horizon_mask=True` (`zenith=0.700`, `nadir=0.000` — zero ground bleed!), identity-initialized per-view **`BilateralGridAppearance`** (`auto` `8×8×6` / `16×16×8`), subsampled identity anchor, and honest held-out eval.
- **`M2.3` — Loop-Safe Chunked `MCMC`:** **`neighbor_dedup`** merge (exact Voronoi for `|a-b| <= 1`, coarse voxel dedup `0.08 m` for revisited loops `|a-b| >= 2`), global pose-frame lock (`pose_refine_lr=0`), cross-chunk `skybox` & `bilagrid` state merge, `keep2` before polish, adaptive `auto_polish_iters`, `--save-chunks-dir`, and **`d2m-train merge-chunks`** (`< 20 s` offline CPU re-merge).
- **`M2.4` — Auto-Tiers, Studio UI v2 & Paper Report:** `engine_version: "v2" | "v1"` across API/tiers/worker (`Quick / 6 GB` **`1,500 MB`** VRAM), `GET /api/viewer/{id}/skybox`, live WebSocket `skybox.npz` loading, React `V2 / V1` selector, and [docs/V2_BENCHMARK_REPORT.md](docs/V2_BENCHMARK_REPORT.md).
- **`M2.5` — Clean-Room CUDA C++ Hot-Path Kernels (`src/d2m/cuda_ops/`):** Lazy JIT-compiled into ASCII `C:\d2m_cache\cuda_ext\d2m_cuda_ops` with automatic PyTorch fallback when MSVC/`nvcc` is absent (`fused_sky_bilagrid`, `masked_adam_step`, `fused_ssim`).

---

## Headline Verified Results (`DJI_20261125163926_0006_D.OSV`, RTX 4070 8 GB)

| Run | Scope | Engine / Mode | Final GS | Train Time | Peak VRAM | Held-Out PSNR (Raw / Exp) | SSIM | `1080p` FPS (`off/bal/agg`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`m2_5_0006_120s`** | `120 s` *(Campus)* | **`V2 M2.5` CUDA (`1024px`)** | **`1,395,317`** | **`22m 30s`** | `4,368 MB` | `22.28 / 23.04 dB` (`max 32.78`) | `0.737` | **`145 / 192 / 226`** *(w/ sky)* |
| `m2_2_0006_120s` | `120 s` *(Campus)* | `V2 M2.2` Python (`1024px`) | `801,349` | `37m 10s` | `4,357 MB` | **`22.56 / 23.58 dB`** (`max 33.54`) | **`0.746`** | `93 / 166 / 184` *(w/ sky)* |
| `m2_1_0006_120s` | `120 s` *(Campus)* | `V2 M2.1` MCMC (`1024px`) | `747,249` | **`19m 26s`** | `3,480 MB` | `22.21 / 24.15 dB` | `0.744` | `179 / 247 / 298` *(no sky)* |
| `v2_hero_0006_20_30` | `10 s` *(Hero)* | `V2` `1536px` (`+Sky+Bila`) | `634,817` | `33m 42s` | **`2,816 MB`** | `21.13 / 23.44 dB` *(tr `25.80`)* | **`0.836`** (`med 0.883`) | `88 / 129 / 133` *(w/ sky)* |
| **`m10_5_hero_0006_25s` ★** | `25 s` *(Class Demo)* | `V1` `Ultra+` 2-ch (`1536px`) | `985,626` | `27m 12s` | `2,579 MB` | **`23.92 / 26.36 dB`** | **`0.864`** | **`339 / 351 / 408`** |
| `m10_p5_ultra_0006_120s` | `120 s` *(Campus)* | `V1` `Ultra` (`1024px`) | `759,107` | `28m 34s` | `2,122 MB` | `21.45 / 23.52 dB` | `0.723` | `209 / 271 / 307` |
| *`Spirula 2026.12.15` (SOTA ref)* | `120 s` *(Campus)* | *C++/Vulkan (`1600px`)* | `2,000,000` | *`11m 57s`* | — | *`23.7–25.2` (train tail)* | *`0.922–0.954`* | *`210 / 257 / 307`* |
| *Legacy `drone360` `e6`* | *Garage `142 s`* | *Manual Studio + COLMAP* | — | *`62–66 m` SfM* | — | *`27.56 dB` (on-path)* | *`0.909`* | — |

---

## One-Click Windows Quickstart

### Prerequisites
- Windows 10/11 with PowerShell 5.1+
- NVIDIA RTX GPU (`>= 6 GB` VRAM recommended) + CUDA 12.x driver
- Python `3.10–3.12` (`3.12` recommended for prebuilt `gsplat 1.5.3` wheel)
- `ffmpeg` / `ffprobe` on `PATH` (`-hwaccel cuda` used automatically when available)
- Node.js LTS (`npm`) for the React 3D Studio UI
- *(Optional, for `M2.5` CUDA kernels)* CUDA Toolkit `12.8` + MSVC Build Tools (auto-fallback to PyTorch if absent)
- Raw `.OSV` file(s) in `..\data\` (or `D2M_DATA_DIR`)

### 1. Setup & Verify
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1
```

### 2. Launch the Studio (1-Click)
- **Double-click:** `scripts\launch_app.bat` (or `.\scripts\launch_app.ps1`)
- **UI:** `http://127.0.0.1:5173` · **Swagger API:** `http://127.0.0.1:8000/docs`
- Pinned demo: **`Class Demo ★` (`m10_5_hero_0006_25s`)** · Also registered: **`run-m2_1_0006_120s`**, **`run-m2_2_0006_120s`**, **`run-m2_5_0006_120s`**, **`run-v2_hero_0006_20_30`**

---

## `V2` CLI Reference

All CLIs live in `C:\d2m_cache\venv\Scripts\`:

```powershell
# 1. Hardware-accelerated extract (nvdec with automatic CPU fallback)
osv-extract extract "..\data\DJI_20261125163926_0006_D.OSV" `
  --out "C:\d2m_cache\extracted\clip" --start 0 --end 120 --resize 3840 --hwaccel cuda --no-plots

# 2. Dense dual-lens Rig-BA (120k colored landmark cap, zero COLMAP)
d2m-pose solve "C:\d2m_cache\extracted\clip\manifest.json" `
  --out "C:\d2m_cache\poses\clip" --work-res 1024 --max-features 4000 --dense-landmarks-cap 120000

# 3. Train V2 (MCMC + Horizon Skybox + 3D Bilagrid + M2.5 CUDA kernels)
d2m-train run "C:\d2m_cache\extracted\clip\manifest.json" `
  --poses "C:\d2m_cache\poses\clip\poses.json" `
  --drone-mask-path "C:\d2m_cache\poses\clip\drone_mask.npz" `
  --out "C:\d2m_cache\runs\clip_v2" `
  --camera-mode single_lens --strategy mcmc --work-res 1024 --iters 15000 --max-gaussians 1800000 `
  --mcmc-noise-lr 50000 --mcmc-opacity-reg 0.002 --mcmc-scale-reg 0.002 `
  --skybox --skybox-res 64 --appearance-mode bilagrid --bilagrid-shape auto --importance-sampling

# 4. Chunked loop-safe training + offline CPU re-merge (< 20 s)
d2m-train run ... --chunked --merge-mode neighbor_dedup --auto-polish-iters --save-chunks-dir "C:\d2m_cache\chunks\clip"
d2m-train merge-chunks "C:\d2m_cache\chunks\clip" --out "C:\d2m_cache\runs\clip_remerged" --merge-mode neighbor_dedup

# 5. Benchmark foveated CUDA renderer (auto-loads sibling skybox.npz!)
d2m-render bench --ply "C:\d2m_cache\runs\clip_v2\splat.ply" --path "C:\d2m_cache\runs\clip_v2\path.json" --out "C:\d2m_cache\runs\clip_bench"
```

---

## Hardware Tiers & API Overview

| Tier | Target Hardware | Extract / M3 / M4 | `V2` Features | Est. VRAM |
| :--- | :--- | :--- | :--- | ---: |
| **`quick`** | `6 GB RTX` (`devenav`) | `2048 / 768 / 768` | `nvdec`, `mcmc`, `skybox`, `affine` | `~1.1–1.5 GB` |
| **`standard`** | `8 GB RTX` | `2560 / 1024 / 1024` | `nvdec`, `mcmc`, `skybox`, `bilagrid` | `~1.3–2.5 GB` |
| **`ultra`** | `8+ GB RTX` | `3200 / 1024 / 1024` | `nvdec`, `mcmc`, `skybox`, `bilagrid` | `~2.1–3.0 GB` |
| **`ultra_plus` ★** | `8+ GB RTX` (`>=16 GB` RAM) | `3200 / 1024 / 1536` (`<=35 s`) | `+ neighbor_dedup`, `auto_polish`, `--save-chunks-dir` | `~2.6–4.5 GB` |

- **Key Endpoints (`/docs`):** `GET /api/health`, `GET /api/tiers`, `POST /api/jobs` (`engine_version: "v2" | "v1"`), `GET /api/viewer/{id}/skybox`, `POST/WS /api/viewer/{id}/render` (auto-loads `skybox.npz`), `GET /api/viewer/{id}/bundle`, `/collision/*`, `/hitboxes`, `/course`, `/frames/*`.

---

## `V3` Interactive Flight Simulator (`M3.1`–`M3.6`)

Built on top of `DroneToMap V2` (`d2m_v2`) via the engine-agnostic `scene_bundle.json` contract — see [V3_ROADMAP.md](docs/milestones/V3_ROADMAP.md) and [V3_DEMO_PLAYBOOK.md](docs/milestones/V3_DEMO_PLAYBOOK.md):
- **6DOF Flight Physics & Xbox Controller:** `N` (Normal), `S` (Sport), and `M` (Manual/Acro) modes, continuous `yaw`/`pitch`/`roll`, `FPV`/`Chase`/`LOS` views, `Hover Brake`, `RTH`, and Xbox Gamepad API (`Mode 1/2/3`, deadzone, EXP curves, haptics).
- **Real Voxel & Hitbox Collisions (`d2m-collision`):** Automatic 3D voxel occupancy grid (`collision_grid.bin`) + explicit `hitboxes.json` (`aabb`/`obb`), wall-sliding physics, 6-direction proximity raycasts, and debug wireframe overlay.
- **Virtual Courses & DJI-Style Flight HUD:** `path_gates`, `hover_box`, and `slalom` drills with 3D rings, heading compass tape, SVG artificial horizon, `H`/`H.S`/`V.S`/`D`, and 360° obstacle radar.
- **Pause & Real 360° Footage Inspector ("Street View"):** Press `V` / Xbox `A` anywhere to inspect the nearest real captured dual-fisheye `.OSV` photo in Three.js (`pano360.ts`), pan/tilt/zoom, step `Prev/Next`, and A/B compare vs. 3DGS.

---

## Clean-Room Attribution & Known Limitations

- **Zero `GPLv3` code copied** from `spirula-studio`. All `V2` Python and CUDA C++ modules are original implementations citing public literature (`3DGS-MCMC`, Bilateral Guided Upsampling, ENU cubemap skybox, `VRSplat`/`VR-HTGS`, and Rig-BA). `spirula-studio` `2026.12.15` is cited strictly as an independent **SOTA benchmark reference**.
- **Honest ceilings:** Native C++/Vulkan remains faster on `1600px` full-frame pipelines and higher on fine-foliage SSIM (`0.922–0.954` vs `0.737–0.836` held-out). Specular dark glass (solar panels) and swaying pine needles remain challenging for static 3DGS.
