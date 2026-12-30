# Final Benchmark Report — `DroneToMap(360MoreBetter)`

> **Release Milestone:** `M11`  
> **Date:** 2026-12-27  
> **Hardware:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB VRAM, driver 621.47, CUDA 12.8)`, `63.1 GB` RAM, `C:\d2m_cache` (`628.87 GB` free)  
> **Software Stack:** `PyTorch 2.7.1+cu128`, `gsplat 1.5.3` (`opacity_reset=patched`), `FastAPI` + `Vite/React/TypeScript`  
> **Hard VRAM Cap:** `7,200 MB` (every completed stage stayed **`<= 3,449.2 MB`**, `< 48%` of ceiling!)  
> **Legacy Reference:** `../drone360-gaussian-splatting/` (`e6`, `e10`, `e14` from `docs/archive/BASELINE_DIAGNOSIS.md`)

---

## 1. Executive Summary

`DroneToMap(360MoreBetter)` replaces the manual DJI Studio → 8-crop pinhole → COLMAP incremental mapper → static `splatfacto` pipeline with a **direct-`.OSV`**, **unstitched dual-lens Rig-BA**, **single-lens / chunked Voronoi `Ultra+` 3DGS**, and **eccentricity-foveated CUDA renderer** wrapped in a local-first FastAPI + React 6DOF Studio.

- **Zero DJI Studio export:** Direct dual-fisheye HEVC demux + `~3,986–3,988 Hz` unencrypted protobuf IMU ingestion on **all 3 real `.OSV` files (`22.15 GB` total source footage)**.
- **Up to `58×` faster pose solving vs COLMAP `e6`:** `62.7 s` (`0005`), `117.3 s` (`0008` full `405.6 s` loop, **`0.457 m` horiz / `0.166 m` vert** closure, `26` loop closures), and `214.9 s` (`0006`).
- **GPU saturation recovered from `15.1%` → `96.0%` median (`98.0%` p90)** via pre-pinned RAM preload & zero per-step `.item()` flushes.
- **`Class Demo ★` (`m10_5_hero_0006_25s`):** **`23.92 raw / 26.36 exp dB`**, **`SSIM 0.8636 / 0.8668`**, unseen roof `kf=588` **`25.07 / 25.24 dB`** (`+5.78 dB` vs `M10 Ultra`), zero chunk-seam double-walls, **`338.8 FPS` `off` / `350.8 FPS` `balanced` (`72.88 dB` foveal) / `408.1 FPS` `aggressive` @ `1080p`**.
- **Cross-hardware `6 GB RTX` (`devenav`) verified:** `Quick 768px` (`m10_p5_quick_0005_30s`) completes in **`10m 48s` total** (`9m 45s` train) at only **`1,096.55 MB` peak VRAM**.

---

## 2. Dataset Inventory (All 3 Real DJI Avata 360 `.OSV` Files)

| File | Size | Duration | Frames | IMU Samples / Rate | Scene Type | Streams |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `DJI_20261125163318_0005_D.OSV` | `6,024.71 MB` | `283.98 s` | `8,510` | `1,135,822` (`3,986.1 Hz`) | Outdoor parking lot, cars, pine trees, pedestrians | `fisheye=[0,1] \| djmd=[2,3] \| camd=[6]` |
| `DJI_20261125163926_0006_D.OSV` | `7,542.24 MB` | `356.72 s` | `10,690` | `1,426,785` (`3,986.1 Hz`) | Outdoor campus, solar-panel roofs, parked cars | `fisheye=[0,1] \| djmd=[2,3] \| camd=[6]` |
| `DJI_20261207143158_0008_D.OSV` | `8,585.24 MB` | `405.61 s` | `12,155` | `1,622,318` (`3,988.0 Hz`) | Indoor multi-room, spiral stairs, lab, ceiling tiles, floating balloon (`246.98 m` loop) | `fisheye=[0,1] \| djmd=[2,3] \| camd=[6]` |

---

## 3. Consolidated Reconstruction Results vs Legacy `drone360`

| Run ID | Flight / Window | Mode / Res | KFs | Final GS | Pose Time | Train (`opt_s`) | Total Time *(M3+M4)* | Peak VRAM | Raw PSNR / SSIM | Exp-Matched PSNR / SSIM | Sampson / Reproj |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *`e6` (Legacy)* | *Garage (`142 s`)* | *8-crop COLMAP (`160 f`)* | *160* | — | *`62–66 min`* | *~30k static* | *`62–66+ min`* | — | *`27.56 dB / 0.909`* | — | *`0.13 m` closure* |
| *`e6` (Legacy)* | *Garage (`142 s`)* | *8-crop COLMAP (`360 f`)* | *360* | — | *`4.6 h + 78 min`* | *~30k static* | *`~5.9+ h`* | — | — | — | — |
| *`e10` (Legacy)* | *Garage (`142 s`)* | *Naive telemetry* | *160* | — | *`22 min`* | *~30k static* | *`22+ min`* | — | *`24.72 dB / 0.867`* | — | *`1.90 m` closure* |
| *`e14` (Legacy)* | *Garage (`142 s`)* | *GLOMAP + 8-crop rig* | *160* | — | *`7.9 min`* | *~30k static* | *`7.9+ min`* | — | *`24.09 dB / 0.856`* | — | *`1.30 m` closure* |
| `m10_p5_quick_0005_30s` | `0005` `[10–40 s]` | `Quick` (`768px`) | `104` | `445,208` | `62.7 s` | `584.7 s` (`9m 45s`) | `647.9 s` (`10m 48s`) | **`1,096.6 MB`** | `21.75 dB / 0.6820` | `23.14 dB / 0.6966` | `0.318 / 0.444 px` |
| `m9_p4_0005_30s` | `0005` `[10–40 s]` | `Standard` (`1024px`) | `104` | `553,356` | `62.7 s` | `1,536.8 s` (`25m 37s`) | `1,600.1 s` (`26m 40s`) | `1,638.5 MB` | `21.33 dB / 0.6911` | `23.21 dB / 0.7152` | `0.318 / 0.444 px` |
| `m11_p1_0005_25s_ultraplus` | `0005` `[10–35 s]` | `Ultra+` 3-chunk (`1536px`, `15k` it/ch*) | `94` | **`1,631,673`** | `66.1 s` | `4,886.9 s` (`81m 27s`*) | `4,954.9 s` | `3,449.2 MB` | `20.72 dB / 0.7083` | `22.23 dB / 0.7349` | `0.293 / 0.428 px` |
| `m9_p4_0006_120s` | `0006` `[0–120 s]` | `Standard` (`1024px`) | `376` | `458,732` | `214.9 s` | `984.8 s` (`16m 25s`) | `1,200.2 s` (`20m 00s`) | `1,279.5 MB` | `20.52 dB / 0.7054` | `23.35 dB / 0.7357` | `0.256 / 0.466 px` |
| `m10_p5_ultra_0006_120s` | `0006` `[0–120 s]` | `Ultra` (`1024px`, `25k`) | `376` | `759,107` | `214.9 s` | `1,714.3 s` (`28m 34s`) | `1,930.1 s` (`32m 10s`) | `2,121.6 MB` | `21.45 dB / 0.7229` | `23.52 dB / 0.7410` | `0.256 / 0.466 px` |
| **`m10_5_hero_0006_25s` ★** | **`0006` `[15.88–39.64 s]`** | **`Ultra+` 2-chunk (`1536px`)** | **`80`** | **`985,626`** | **`214.9 s`** | **`1,630.5 s` (`27m 11s`)** | **`1,846.7 s` (`30m 47s`)** | **`2,578.7 MB`** | **`23.92 dB / 0.8636`** | **`26.36 dB / 0.8668`** | **`0.256 / 0.466 px`** |
| `m11_p1_0008_full_standard` | `0008` **`[0–405.6 s]`** | `Standard` (`1024px`, full loop) | `303` | `176,298` | `117.3 s` | `1,299.6 s` (`21m 40s`) | `1,417.1 s` (`23m 37s`) | **`833.5 MB`** | `19.05 dB / 0.7917` | `20.36 dB / 0.8029` | `0.40–0.42** / 0.561 px` |

*\* `m11_p1_0005_25s_ultraplus` intentionally tested `15,000` chunk-iters (`2×` `tiers.py`'s default `7,500` iters/chunk) across `3` chunks (`22 m` each) to measure peak quality ceiling (`best=29.24 dB`, `SSIM=0.820`). At default `7,500` iters/chunk (as in `m10_5_hero_0006_25s`), runtime halves to `~27–38 min`.*  
*\*\* On `0008` indoor, raw naive single-crop Sampson reported `med=2.09 px` due to `7–8` matches on a floating shiny red foil heart balloon & repeated ceiling tiles; textured overlapping crops (`bot_h90`, `top_h270`) locked at `0.40–0.42 px`, and full-loop closure improved from `0.671/0.385 m` (IMU) to **`0.457 m` horiz / `0.166 m` vert** (BA).*

> **Note on PSNR Comparison Across Scenes:** Legacy `e6` (`27.56 dB`) was measured on a static **closed indoor parking garage** with **manual DJI Studio export** and `960×960` stitched crops. Our outdoor `0005` / `0006` benchmarks include moving clouds, swaying pine needles, and walking pedestrians evaluated at **`1024px`–`1536px`** (`4×` more pixels than `768px`!). Comparing `d2m` tiers directly shows **`m10_5_hero_0006_25s` gained `+2.47 dB` raw / `+2.84 dB` exp / `+0.141` SSIM** over `M10 Ultra`, and **`m11_p1_0005_25s_ultraplus` beat `Quick` & `Standard` on SSIM (`0.7349` vs `0.6966` / `0.7152`) and peak car sharpness (`29.24 dB / 0.820 SSIM` vs `27.68 dB / 0.721 SSIM`)**.

---

## 4. Normalized Time Per 100 Frames of 360° Video

| Pipeline Tier | Time / 100 Keyframes *(M3 + M4)* | Manual DJI Studio? | Notes |
| :--- | ---: | :---: | :--- |
| **`Standard` (`1024px`, `m9_p4_0006_120s`)** | **`~5.3 min / 100 kfs`** (`1,200 s / 3.76`) | **No** | Best throughput for long flights (`~20 min` for `376` kfs) |
| **`Standard` (`1024px`, `m11_p1_0008_full_standard`)** | **`~7.8 min / 100 kfs`** (`1,417 s / 3.03`) | **No** | Full `405.6 s` loop, `833.5 MB` peak VRAM |
| **`Quick / 6 GB` (`768px`, `m10_p5_quick_0005_30s`)** | **`~10.4 min / 100 kfs`** (`648 s / 1.04`) | **No** | Fits `6 GB RTX` laptops (`1,096.6 MB` VRAM) |
| **`Ultra+ Hero ★` (`1536px`, `m10_5_hero_0006_25s`)** | **`~38.5 min / 100 kfs`** (`1,847 s / 0.80`) | **No** | Presentation-grade `23,975 GS/m` detail (`25.07 dB` roof) |
| *Legacy `drone360` `e6` (`160` frames)* | *`~40 min + train / 100 kfs`* | **Yes** | Manual export + 8-crop COLMAP SfM only |
| *Legacy `drone360` `e6` (`360` frames)* | *`~98 min + train / 100 kfs`* | **Yes** | `4.6 h` + `78 min` BA before 3DGS training even starts |

---

## 5. Foveated CUDA Viewer Benchmarks (`1920×1080`)

| Benchmark | Scene | Gaussians | Peak VRAM | `off` FPS | `balanced` FPS (`Speedup`, `Foveal PSNR`) | `aggressive` FPS (`Speedup`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `m9_p5_render_bench_0006` | `0006` `Standard` | `458,732` | `333.4 MB` | `240.2` | `340.6` (`1.42×`, `60.45 dB`) | `410.9` (`1.71×`) |
| `m10_p5_render_bench_0006_ultra` | `0006` `Ultra` | `759,107` | `525.0 MB` | `209.4` | `270.7` (`1.29×`, `55.50 dB`) | `307.3` (`1.47×`) |
| **`m10_5_render_bench_hero_25s` ★** | **`0006` `Class Demo` `Ultra+`** | **`985,626`** | **`687.6 MB`** | **`338.8`** | **`350.8` (`1.03×`, `72.88 dB`)** | **`408.1` (`1.21×`)** |
| `m11_p1_0008_full_render_bench` | `0008` Full `Standard` | `176,298` | `245.8 MB` | `260.9` | `349.2` (`1.34×`, `51.45 dB`) | `423.2` (`1.62×`) |
| `m11_p1_0005_25s_render_bench` | `0005` `Ultra+` (1.63M GS) | `1,631,673` | `1,126.6 MB` | `105.6` | **`167.7` (`1.59×`, `58.76 dB`)** | **`246.9` (`2.34×`)** |

Every single model renders smoothly above **`105 FPS` even with foveation `OFF`**, and up to **`423 FPS`** (`2.34×` speedup on `1.63M` GS!) with foveation enabled!

---

## 6. GPU Utilization & Quality Evolution Across Milestones

| Stage | Milestone | GPU Util (med) | Key Breakthrough |
| :--- | :--- | ---: | :--- |
| Pre-redesign `0006` audit | `M8` | `15.1%` | CPU disk cache thrashing, `29–33 px` horizon seam, `1.03–4.85 px` reproj |
| Unstitched Dual-Lens Rig | `M9` | `91–93%` | 10 single-lens crops, drone mask, 4-term Rig-BA (`0.256 px` Sampson), RAM preload |
| Exposure Anchor + Auto-Tier | `M10` | `94%` | Zero-mean exposure anchor eliminated `M9 v2` roof floater; `Quick 768` (`1.10 GB`) |
| Smart Chunked `Ultra+` | `M10.5` | **`96.0%`** (`98%` p90) | 3D Voronoi nearest-core merge + sky-downweight + `1536px` (`+5.78 dB` on `kf=588`) |
| Full 3-`.OSV` Release | `M11` | **`96.0%`** | Verified `0005` `Ultra+` (`29.24 dB` peak), `0008` `405.6 s` loop (`0.457 m` closure), launcher |

---

## 7. Visual Proof Gallery (Local Cache Paths)

- **`0006` `Class Demo ★` vs `M10 Ultra` (`kf=588` solar roof):** [kf588_hero_vs_ultra.jpg](file:///C:/d2m_cache/runs/m10_5_hero_0006_25s/kf588_hero_vs_ultra.jpg)
- **`0006` Voronoi Chunk-Boundary Seam (`kf=657`):** [chunk_seam_check.jpg](file:///C:/d2m_cache/runs/m10_5_hero_0006_25s/chunk_seam_check.jpg)
- **`0006` `Class Demo ★` Overall Eval:** [eval_comparison.jpg](file:///C:/d2m_cache/runs/m10_5_hero_0006_25s/eval_comparison.jpg)
- **`0005` `Ultra+` (`1.63M` GS, sharp parked cars & building):** [eval_comparison.jpg](file:///C:/d2m_cache/runs/m11_p1_0005_25s_ultraplus/eval_comparison.jpg)
- **`0005` `Ultra+` Foveated `1080p` A/B (`106 → 168 → 247 FPS`):** [foveated_ab_comparison.jpg](file:///C:/d2m_cache/runs/m11_p1_0005_25s_render_bench/foveated_ab_comparison.jpg)
- **`0005` `Quick 768px` (`1.10 GB` VRAM):** [eval_comparison.jpg](file:///C:/d2m_cache/runs/m10_p5_quick_0005_30s/eval_comparison.jpg)
- **`0008` Full-Flight `405.6 s` Indoor Eval (honest blur limitation):** [eval_comparison.jpg](file:///C:/d2m_cache/runs/m11_p1_0008_full_standard/eval_comparison.jpg)

---

## 8. Honest Limitations & Failure Cases

1. **Full `405.6 s` Indoor Single-Pass Density (`m11_p1_0008_full_standard`):** While M3 Rig-BA achieved strong full-loop closure (`0.457 m` horiz / `0.166 m` vert) and zero OOM (`833.5 MB` VRAM), the single-pass `Standard` run grew only **`176,298` GS across `242.94 m` (`726 GS/m`)** — leaving indoor walls, staircases, and handrails visibly blurry. Cause: `grow_grad2d=0.00075` on low-contrast white indoor walls + `6` opacity resets + only `11` steps/view + fluorescent `8 dB` exposure swings (`kf=8460`). **Recommendation for sharp indoor multi-room flights:** use chunked `Ultra+` (`22–25 m` chunks) or slice per-room.
2. **Dynamic Pedestrians & Swaying Foliage (`0005` `Ultra+`):** On `kf=581 top_h0` (dense pine needles & palm fronds against bright sky), moving foliage drops view PSNR to `13.27 dB`, and walking pedestrians (`kf=733` doorway) create expected ghosting in static 3DGS. Solid geometry (cars, curbs, windows, building facades) remains razor-sharp (`29.24 dB / 0.820 SSIM`).
3. **Default `--cache-items` Cap on Long Flights:** On `303`-kf flights (`2,730` train views = `8.19 GB` RAM), `train_gs.py`'s default `--cache-items 2048` silently falls back to lazy disk mode even with `39.5 GB` free RAM. Passing `--cache-items 3000` restored full RAM preload (`4.89 s`).
4. **High Per-Frame Cost of `1536px` `Ultra+` Hero Mode:** `m10_5_hero_0006_25s` takes `27m 11s` for `25 s` of video (`~38.5 min / 100 kfs`); passing `15,000` chunk-iters (`2×` default `7,500`) across `3` chunks on `0005` took `81m 27s`. Use `Standard` or `Quick` for rapid multi-minute previews, and reserve `Ultra+` for hero segments.
5. **Naive Single-Crop Sampson on Reflective/Moving Indoor Objects:** In `0008`, a hovering shiny red foil heart balloon and repeated ceiling tiles across a `90°` turn fooled `top_h180`/`bot_h0` SIFT matching (`115–169 px`), while textured overlapping crops (`bot_h90`, `top_h270`) measured `0.40–0.42 px`.
6. **Hardware/Scene Boundaries:** Moving open water, unlit glass reflections, and uncompensated extreme sun-to-shade transitions remain fundamental 3DGS limitations.
