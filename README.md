# DroneToMap (`360MoreBetter`)

Local-first spatial reconstruction turning **raw DJI Avata 360 `.OSV` drone video** directly into an interactive **6DOF 3D Gaussian Splatting** studio — with **zero manual DJI Studio export**, **zero 8-crop pinhole COLMAP**, and **real-time CUDA foveated rendering (`105–423 FPS @ 1080p`)**.

> **Status:** **`M0`–`M11` Complete** (Release Branch: `devohad`)  
> **Hardware Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, CUDA 12.8)` · Also auto-tunes for `6 GB RTX` laptops (`Quick / 6 GB`, **`1,096.6 MB`** peak VRAM)  
> **Full Benchmarks & Visual Proofs:** [docs/FINAL_BENCHMARK_REPORT.md](docs/FINAL_BENCHMARK_REPORT.md)

---

## Architecture

```mermaid
flowchart LR
    OSV["Raw DJI .OSV\n(Dual-Fisheye HEVC + ~4 kHz IMU)"] --> M1["osv-extract\nDemux + Gyro Veto\n+ Adaptive Keyframes"]
    M1 --> M3["d2m-pose (Rig-BA)\nDual-Lens 4-Term Self-Calib\n+ Loop Closure (Zero COLMAP)"]
    M3 --> M4["d2m-train (gsplat 1.5.3)\n10 Unstitched Single-Lens Crops\n+ Exposure Anchor + Ultra+ Chunks"]
    M4 --> M5["d2m-blindspots (Optional)\nNon-Degrading v2\nAuto-Revert Guard"]
    M4 --> M6["d2m-render\nCUDA Foveated Renderer\n(off / balanced / aggressive)"]
    M6 --> API["d2m-api (FastAPI)\nSingle-GPU Mutex Queue\nREST + WS Telemetry + /docs"]
    API --> UI["React 18 + Three.js Studio\nLive Monitor + 6DOF Viewer\n+ Follow Camera + e6 Compare"]
```

---

## Headline Verified Results

| Run | Flight / Scope | Mode | Final GS | Pose / Train | Peak VRAM | Quality (Raw / Exp) | `1080p` FPS (`off` / `bal` / `agg`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`m10_5_hero_0006_25s` ★** | `0006` `25 s` *(Class Demo)* | `Ultra+` 2-ch (`1536px`) | `985,626` | `3.6 m` / `27.2 m` | `2,579 MB` | **`23.92 / 26.36 dB`** (`SSIM 0.864`) | **`339 / 351 / 408`** |
| `m11_p1_0005_25s_ultraplus` | `0005` `25 s` *(Cars/Trees)* | `Ultra+` 3-ch (`1536px`*) | `1,631,673` | `1.1 m` / `81.4 m`* | `3,449 MB` | `20.72 / 22.23 dB` (`peak 29.24 dB`) | **`106 / 168 / 247`** |
| `m10_p5_ultra_0006_120s` | `0006` `120 s` *(Campus)* | `Ultra` (`1024px`) | `759,107` | `3.6 m` / `28.6 m` | `2,122 MB` | `21.45 / 23.52 dB` (`SSIM 0.723`) | **`209 / 271 / 307`** |
| `m9_p4_0006_120s` | `0006` `120 s` *(Campus)* | `Standard` (`1024px`) | `458,732` | `3.6 m` / `16.4 m` | `1,280 MB` | `20.52 / 23.35 dB` (`SSIM 0.705`) | **`240 / 341 / 411`** |
| `m10_p5_quick_0005_30s` | `0005` `30 s` *(6 GB RTX)* | `Quick` (`768px`) | `445,208` | `1.0 m` / `9.7 m` | **`1,097 MB`** | `21.75 / 23.14 dB` (`SSIM 0.682`) | — |
| `m11_p1_0008_full_standard` | `0008` `405.6 s` *(Indoor Loop)* | `Standard` (`1024px`) | `176,298` | `2.0 m` / `21.7 m` | **`833 MB`** | `19.05 / 20.36 dB` (`0.457 m` close) | **`261 / 349 / 423`** |
| *Legacy `drone360` `e6`* | *Garage `142 s` (160/360 f)* | *Manual Studio + COLMAP* | — | *`62–66 m` / `5.9 h` SfM* | — | *`27.56 dB / 0.909`* | — |

*\* `m11_p1_0005_25s_ultraplus` ran `15,000` chunk-iters (`2×` default `7,500`) across `3` chunks.*

---

## One-Click Windows Quickstart

### Prerequisites
- Windows 10/11 with PowerShell 5.1+
- NVIDIA RTX GPU (`>= 6 GB` VRAM recommended) + CUDA 12.x driver
- Python `3.10–3.12` (`3.12` recommended for prebuilt `gsplat 1.5.3` wheel)
- `ffmpeg` / `ffprobe` on `PATH`
- Node.js LTS (`npm`) for the React 3D Studio UI
- Raw `.OSV` file(s) placed in `..\data\` (sibling to this repo) or via `D2M_DATA_DIR`

### 1. Setup Environment (idempotent, ASCII-safe `C:\d2m_cache\venv`)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
```
Optional flags: `-WithDepth` (legacy M2 Depth Anything V2 extras), `-SkipFrontend`, `-SkipOpacityPatch`, `-CacheDir C:\d2m_cache`.

### 2. Verify CUDA & `gsplat` Patch
```powershell
powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1
```

### 3. Launch the Full Studio (1-Click)
- **Double-click:** `scripts\launch_app.bat`
- **Or PowerShell:**
  ```powershell
  .\scripts\launch_app.ps1
  ```
  Useful flags: `-StopExisting` (clears stale listeners on ports `8000`/`5173`), `-NoBrowser`, `-SkipEnvCheck`, `-ApiPort 8000`, `-UiPort 5173`. (`scripts\start_site.ps1` forwards directly to `launch_app.ps1`.)

The launcher starts:
- **React 6DOF Studio UI:** `http://127.0.0.1:5173`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### Class Presentation Demo (`Class Demo ★`)
On the Home dashboard (`/`), **`m10_5_hero_0006_25s`** (`0006` `25 s` @ `1536px` `Ultra+`, `985,626` GS) is pinned as **`Class Demo ★ · 1536px Ultra+`**. Click **`Fly in 3D`** (or top-nav **`3D Viewer`**) to fly immediately:
- **WASD / Q / E** + mouse drag: free 6DOF flight (`Shift` sprint, `R` reset)
- **Playback Dock:** Forward / Reverse / Pause (`Space`), speed (`0.25×`–`4×`), timeline scrubber, `FPV` / `Chase (C)` / `Overview (O)`
- **`F`:** Live CUDA Foveation toggle (`OFF` / `BAL` / `AGG`) with real-time FPS & VRAM HUD

---

## Hardware Tiers & `6 GB RTX` (`devenav`) Guide

`GET /api/tiers` automatically recommends a safe preset based on detected VRAM and free system RAM:

| Tier | Target Hardware | Extract / M3 / M4 Res | Mode | Est. Peak VRAM |
| :--- | :--- | :--- | :--- | ---: |
| **`quick`** | `6 GB RTX` (`devenav`) / `< 10 GB` free RAM | `2048` / `768` / `768` | Single-pass `600k` GS | `~1.1–1.5 GB` |
| **`standard`** | `8 GB RTX`, `10–16 GB` free RAM | `2560` / `1024` / `1024` | Single-pass `900k` GS | `~1.3–2.5 GB` |
| **`ultra`** | `8+ GB RTX` | `3200` / `1024` / `1024` | Single-pass `1.2M` GS | `~2.1–3.0 GB` |
| **`ultra_plus` ★** *(Default)* | `8+ GB RTX`, `>= 16 GB` free RAM | `3200` / `1024` / `1536` (`<=35 s`) or `1280` (`>35 s`) | Chunked Voronoi + Sky-Downweight | `~2.6–4.5 GB` |

When estimated crop RAM exceeds `25%` of free host RAM, the worker automatically enables an **NVMe ring-buffer crop cache** and cleans it up after training.

---

## CLI Reference

All CLIs live in `C:\d2m_cache\venv\Scripts\`:

```powershell
# 1. Inspect or extract raw .OSV dual-fisheye + ~4 kHz IMU + Gyro Veto
osv-extract inspect "..\data\DJI_20261125163926_0006_D.OSV"
osv-extract extract "..\data\DJI_20261125163926_0006_D.OSV" --out "C:\d2m_cache\extracted\clip" --start 15 --end 40 --resize 3840 --no-plots

# 2. Dual-lens 4-term Rig-BA & static drone mask (zero COLMAP)
d2m-pose solve "C:\d2m_cache\extracted\clip\manifest.json" --out "C:\d2m_cache\poses\clip" --work-res 1024

# 3. Train Ultra+ chunked 3DGS (or omit --chunked for Standard/Quick)
d2m-train run "C:\d2m_cache\extracted\clip\manifest.json" `
  --poses "C:\d2m_cache\poses\clip\poses.json" `
  --out "C:\d2m_cache\runs\clip_ultraplus" `
  --camera-mode single_lens --work-res 1536 --chunked --importance-sampling --exposure-comp

# 4. Optional non-degrading blindspot pass (auto-reverts if quality drops)
d2m-blindspots refine "C:\d2m_cache\extracted\clip\manifest.json" `
  --poses "C:\d2m_cache\poses\clip\poses.json" --base-run "C:\d2m_cache\runs\clip_ultraplus" `
  --out "C:\d2m_cache\runs\clip_bs" --camera-mode single_lens --hole-trigger 0.015

# 5. Benchmark foveated CUDA renderer (720p & 1080p)
d2m-render bench --ply "C:\d2m_cache\runs\clip_ultraplus\splat.ply" --path "C:\d2m_cache\runs\clip_ultraplus\path.json" --out "C:\d2m_cache\runs\clip_bench"

# 6. Compare against legacy drone360 e6 baseline
C:\d2m_cache\venv\Scripts\python.exe -m d2m.bench.compare "C:\d2m_cache\runs\clip_ultraplus\train_benchmark.json"

# 7. Launch API server standalone (Swagger UI at http://127.0.0.1:8000/docs)
d2m-api serve --host 127.0.0.1 --port 8000
```

---

## Disk & Cache Hygiene

Raw `.OSV` files, extracted frames, depth maps, jobs, and runs are stored outside Git in `C:\d2m_cache`. Run the safe **dry-run-by-default** cleanup tool anytime:

```powershell
# Inventory only (deletes nothing)
powershell -ExecutionPolicy Bypass -File scripts\clean_cache.ps1

# Preview & delete old extracted/depth/job caches (protects venv & m10_5_hero_0006_25s)
powershell -ExecutionPolicy Bypass -File scripts\clean_cache.ps1 -CleanExtracted -CleanDepth -Apply
```

The backend job worker also enforces a pre-job disk-space guard (`D2M_MIN_FREE_DISK_GB=2.0` hard abort, `D2M_WARN_FREE_DISK_GB=15.0` warning).

---

## API Overview (`/docs`)

- **System:** `GET /api/health` (GPU, VRAM, RAM, disk, recommended tier), `GET /api/tiers`
- **Datasets:** `GET /api/datasets`, `POST /api/datasets/upload` (streamed), `POST /api/osv/inspect`
- **Jobs:** `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/resume`, `POST /api/jobs/{id}/cancel`, `GET /api/jobs/{id}/artifacts/{name}` (HTTP `206` Range), `GET /api/jobs/{id}/compare/e6`, `WS /api/jobs/{id}/stream`
- **Live CUDA Viewer:** `POST/WS /api/viewer/{id}/render`, `POST /api/viewer/{id}/release`

---

## Known Limitations

- **Long indoor single-pass flights** (e.g., `0008` `405.6 s` / `243 m` `Standard`) can under-grow Gaussians (`726 GS/m`) on low-contrast white walls; use chunked `Ultra+` for crisp indoor multi-room detail.
- **Dynamic objects & swaying foliage** (pedestrians, wind-blown pine needles, clouds) remain challenging for static 3DGS.
- **Long flights > 204 keyframes (`2,048` train views)** benefit from passing `--cache-items <N>` when free RAM permits (`<= 25%` budget).
- See full honest analysis in [docs/FINAL_BENCHMARK_REPORT.md](docs/FINAL_BENCHMARK_REPORT.md#8-honest-limitations--failure-cases).

---

## Release & Branch Merge Checklist (`devohad → main`)

- [x] `M0`–`M11` reports completed in `docs/milestones/`
- [x] `scripts\check_env.ps1` reports `OVERALL: PASS`
- [x] Full `pytest`, `tsc --noEmit`, `vitest run`, `vite build`, and live cold-start Browser E2E pass
- [x] Zero binary artifacts (`.ply`, `.splat`, `.osv`, `.npz`, `node_modules`, `dist`, caches) tracked in Git
- [ ] Run final PR / merge review before merging `devohad` into `main`
