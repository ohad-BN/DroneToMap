# DroneToMap `V2` Consolidated Benchmark Report (Paper-Ready)

> **Project:** `DroneToMap(360MoreBetter)` — Raw DJI `.OSV` 360° → Interactive 6DOF Gaussian Splatting  
> **Branch:** `devohad` (`M2.1`–`M2.4`, 100% original Python + PyTorch + CUDA `gsplat 1.5.3`)  
> **Hardware:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB VRAM, CUDA 12.8)`, `63.1 GB` RAM, Windows 11 Pro  
> **Hard VRAM Cap:** `7,200 MB` (`Quick / 6 GB` tier: `<= 2,000 MB` estimated)

---

## 1. Consolidated 4-Way Comparison Table

Baseline: `DJI_20261125163926_0006_D.OSV` (`0–120 s`, `376` keyframes, `194.88 m` outdoor campus flight) except `Legacy e6` (`142 s` shaded indoor garage reference).

| Metric | `Legacy e6` *(Garage 142 s)* | `V1` `m10_p5_ultra_0006_120s` | `V2 M2.1` (`MCMC`) | `V2 M2.2` *(Python)* | **`V2 M2.5` *(CUDA ops)*** | `Spirula Studio` *(SOTA ref)* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Extract** | Manual DJI Studio | `270.2 s` | **`107.64 s`** (`2.51×`) | `107.64 s` *(reused)* | `107.64 s` *(reused)* | `51.5 s` (`180.8 FPS`) |
| **Pose / SfM** | `62–66 min` (`160 f`) | `214.9 s` (`25,034` pts) | **`234.25 s`** (`79,402` pts, `0.3115 px`) | `234.25 s` *(reused)* | `234.25 s` *(reused)* | `68.1 s` (`160,286` pts, `1.42 px`) |
| **Train (`opt_s`)** | `~30k` static | `28m 34s` (`25k`, `1024px`) | **`19m 26s`** *(no sky/bila)* | `37m 10s` (`2,229.9 s`) | **`22m 30s` (`1,350.3 s`, `1.65×`!)** | `11m 57s` (`1600px`) |
| **Peak Train VRAM** | — | — | **`3,479.6 MB`** | `4,357.2 MB` | **`4,368.2 MB`** (`60.7%` cap) | — |
| **Final GS** | — | `759,107` | `747,249` (`1.5M` pre) | `801,349` (`1.8M` pre) | **`1,395,317`** (`1.74×` denser!) | `2,000,000` |
| **Held-Out Raw PSNR** | `27.56 dB` *(on-path)* | `21.45 dB` | `22.21 dB` | **`22.56 dB`** (`max 33.54`) | **`22.28 dB`** (`max 32.78`) | `23.7–25.2` *(train tail)* |
| **Held-Out Exp PSNR** | — | `23.52 dB` | **`24.15 dB`** | `23.58 dB` | **`23.04 dB`** (*gap **`0.76 dB`**!*) | — |
| **Held-Out SSIM (raw/exp)** | `0.909` *(on-path)* | `0.7229 / 0.7410` | `0.7436 / 0.7521` | **`0.7460 / 0.7475`** | `0.7369 / 0.7380` | `0.922–0.954` |
| **`1080p` Foveated FPS** | — | `209 / 271 / 307` | `179 / 247 / 298` *(no sky)* | `93 / 166 / 184` *(w/ sky)* | **`145 / 192 (1.32×, 59.1 dB) / 226`** *(w/ sky)* | `210 / 257 / 307` |
| **Render VRAM** | — | `525 MB` | `516.1 MB` | `644.5 MB` | **`967.3 MB`** (`1.40M` GS) | `1,381.6 MB` |

¹ *Post-`M2.2` hotfix (`9b94301`) replaced the 6-face Python sync loop in `skybox.sample_dirs` with a branchless single `F.grid_sample` atlas (`1080p` balanced **`90.5 → 166.3 FPS`**!), added `horizon_mask=True` (`zenith=0.700`, `nadir=0.000`), and subsampled `bilagrid.identity_anchor_loss()` (`1.589 → 0.937 ms/step`).*

### Additional Verified Anchors
- **Pinned `V1` Class Hero Demo (`m10_5_hero_0006_25s`, `0006` `25 s`, `2` chunks @ `1536px`):** `986k` GS, **`23.92 dB raw / 26.36 dB exp`**, **`SSIM 0.8636`**, **`338.8 FPS @ 1080p`**.
- **`V1` Overnight Full `0006` (`m12_full_0006_hero_1536`, `356.7 s`, `16` chunks @ `1536px`):** `3h 28m`, `2.84M` GS, `18.42 raw / 19.46 exp dB` (global Voronoi collapse root causes **fixed in `M2.3`**, `25e3503`: `neighbor_dedup`, `pose_refine_lr=0`, `M2.2` state merge, `keep2` before polish, `auto_polish_iters`, `merge-chunks`).

---

## 2. Visual Evidence Gallery

- **`M2.1` (`MCMC`):** [eval_comparison.jpg](file:///C:/d2m_cache/runs/m2_1_0006_120s/eval_comparison.jpg) · [foveated_ab_comparison.jpg](file:///C:/d2m_cache/runs/m2_1_0006_120s_render_bench/foveated_ab_comparison.jpg)
- **`M2.2` (`+Skybox +Bilagrid`):** [eval_comparison.jpg](file:///C:/d2m_cache/runs/m2_2_0006_120s/eval_comparison.jpg) · [skybox_equirect.png](file:///C:/d2m_cache/runs/m2_2_0006_120s/skybox_equirect.png) · [foveated_ab_comparison.jpg](file:///C:/d2m_cache/runs/m2_2_0006_120s_render_bench_sky/foveated_ab_comparison.jpg)

---

## 3. Clean-Room Attribution Policy

**Zero `GPLv3` code was copied or linked from `spirula-studio`.** Every `V2` module in `DroneToMap(360MoreBetter)` is **100% original Python + PyTorch + CUDA (`gsplat 1.5.3`)**.

| `V2` Module | Academic / Architectural Basis | File |
| :--- | :--- | :--- |
| **`nvdec` dual-stream extract** | FFmpeg `-hwaccel cuda` with single CPU fallback | `src/d2m/osv/demux.py` |
| **Dense post-BA seed cloud** | Midpoint triangulation + parallax/reprojection filtering + `cKDTree` | `src/d2m/pose/handeye.py`, `src/d2m/cli/pose_solve.py` |
| **`MCMCStrategy` fast core** | `3DGS-MCMC` (Kheradmand et al., NeurIPS 2024) via `gsplat 1.5.3` | `src/d2m/gs/trainer.py` |
| **Differentiable ENU Skybox** | Cubemap environment modeling (branchless single `grid_sample` atlas + horizon mask) | `src/d2m/gs/skybox.py` |
| **3D Bilateral Grid** | Bilateral Guided Upsampling (Gharbi et al.) / `PPISP` style appearance | `src/d2m/gs/bilagrid.py` |
| **`neighbor_dedup` chunk merge** | Adjacent Voronoi + coarse voxel loop dedup + state merge | `src/d2m/gs/chunked.py` |
| **Foveated CUDA renderer** | `VRSplat` / `VR-HTGS` eccentricity-adaptive rendering + skybox compositing | `src/d2m/foveated/renderer.py` |

*(High-level design insights were informed by benchmarking `spirula-studio` `2026.12.15` (`GPLv3`) as an independent SOTA reference row.)*

---

## 4. Honest Ceilings (Python + CUDA vs. Native C++ / Vulkan)

1. **Indoor vs outdoor comparison:** `Legacy e6` (`27.56 dB`) measured a shaded indoor garage (`160 f`, no sky/wind); `0006` `0–120 s` is `195 m` outdoor campus with backlit pine needles and dynamic sky.
2. **VRAM capacity:** Python + `gsplat 1.5.3` caps comfortably around `~3.5–4.5M` GS on an `8 GB` RTX 4070 vs `10M` quantized GS in native C++ engines.
3. **Residual speed & SSIM:** Native C++/Vulkan with custom fused kernels stays `~1.4×–2.0×` faster and currently achieves higher fine-foliage SSIM (`0.922–0.954` vs `0.746` before re-running with the `M2.2` hotfixes).
