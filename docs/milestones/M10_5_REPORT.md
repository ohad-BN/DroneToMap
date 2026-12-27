# M10.5 Report — Smart `Ultra+` (Chunked Spatial 3DGS, Sky-Downweight Sampling & Built-In 25 s Class Hero Demo)

> **Status:** **PASS** *(All quantitative, visual, performance, and E2E Exit Gates passed)*  
> **Date:** 2026-12-27  
> **Branch / Commits:** `devohad` (Plan: `ee2364d`, `P1`: `8f2ad42`, `P2`: `8afe5c6`, `P3`: `54d6330`, `P4`: closeout commit)  
> **Hardware:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, driver 621.47, CUDA 12.8)`, `63.1 GB` RAM, `630.56 GB` free on `C:\d2m_cache`, `gsplat 1.5.3` (`opacity_reset=patched`)  
> **Next Milestone:** `M11` — Full 3-`.OSV` Benchmark Suite (`0005`, `0006`, `0008`), Windows Launcher & Final Release

---

## 1. Summary of Deliverables

| Phase | Commit | Primary Deliverable | Verification |
| :--- | :--- | :--- | :--- |
| **`M10.5.P1`** | `8f2ad42` | Sky-downweight texture/crop importance sampler (`trainer.py`), `FoveatedConfig.far_plane: 200 → 1000 m` (`renderer.py`), chunked spatial 3DGS + exact 3D Voronoi nearest-core ownership merge (`src/d2m/gs/chunked.py`), CLI flags (`train_gs.py`), `test_m10_5_chunked_gs.py` | `13/13` targeted, `170/170` `pytest` |
| **`M10.5.P2`** | `8afe5c6` | Additive `ultra_plus` default tier (`schemas.py`, `tiers.py`) with adaptive `1536px` (`<=35 s`) / `1280px` (`>35 s`) resolution, chunked `worker.py` flags, expanded API/tier tests | `34/34` `tests/api/`, `170/170` `pytest` |
| **`M10.5.P3`** | `54d6330` | 4-tier `LaunchJobModal.tsx` (`Ultra+` default on `8 GB+` / `>= 16 GB` RAM + `Class Hero (25 s · 1536px)` quick window), `DatasetsPage.tsx` `Class Demo ★` pinning, dynamic `AppShell.tsx` navbar link, updated Vitest tests | `tsc` 0 errors, `15/15` Vitest, `vite build` `3.92 s` |
| **`M10.5.P4`** | closeout | Official **`m10_5_hero_0006_25s`** Class Hero Demo (`2` chunks @ `1536×1536`), `kf=588` A/B + chunk-seam visual proofs, `1080p` viewer benchmark, live Browser E2E (`0` errors, `0` failed requests), full L1–L5 sweep & `M10_5_REPORT.md` | **ALL EXIT GATES PASS** |

---

## 2. Quantitative Results (`m10_5_hero_0006_25s` vs `M10 Ultra` & `m10_5_roof_proof`)

### 2.1 Reconstruction Quality & GPU Efficiency

| Run | Scope / Mode | Crop Res | Final GS (`GS/m`) | Train Time | Peak Alloc / `nvidia-smi` | Med / p90 GPU | Held-Out Mean (Raw / Exp) | Mean SSIM (Raw / Exp) | `kf=588 bot_down` (Raw / Exp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m10_p5_ultra_0006_120s` *(M10)* | `120 s` single-pass (`13.5` st/v) | `1024px` | `759,107` (`3,893/m`) | `28m 53s` | `2,121.6 MB` / `3,970 MiB` | `94%` / `97%` | `21.45 / 23.52 dB` | `0.7229 / 0.7410` | `19.19 / 20.60 dB` (`0.720`) |
| `m10_5_roof_proof` *(local proof)* | `3.1 s` roof (`80` st/v) | `1536px` | `1,032,558` (`188k/m`) | `13m 58s` | `2,272.5 MB` / — | — | *(single target view)* | — | `25.19 / 26.38 dB` (`0.852`) |
| **`m10_5_hero_0006_25s`** *(Class Demo ★)* | **`25 s` `2`-chunk `Ultra+` + Sky-Downweight** | **`1536px`** | **`985,626` (`23,975/m`)** | **`27m 11s`** | **`2,578.7 MB` / `4,461 MiB`** | **`96.0%` / `98.0%`** | **`23.92 / 26.36 dB`** *(**`+2.47 / +2.84`**)* | **`0.8636 / 0.8668`** *(**`+0.141`**)* | **`25.07 / 25.24 dB`** *(`0.843` @ `1536px`; `24.97 / 25.13` @ `1024px`, **`+5.78 dB`**)* |

- **Per-Chunk Breakdown (`m10_5_hero_0006_25s`, `72` train kfs / `720` views, `80` held-out views):**
  - Preload: `720` `1536×1536` crops in **`2.442 s`** (`4,860 MB` RAM).
  - **Chunk 1/2 (`fidx 477..657`, `core=36, all=40, arc=21.5 m, r=13.0 m`):** `794,002` GS, train PSNR `27.89 dB`, `820.5 s`, `2,391.7 MB` VRAM.
  - **Chunk 2/2 (`fidx 662..1189`, `core=36, all=40, arc=19.0 m, r=9.9 m`):** `829,860` GS, train PSNR `25.71 dB`, `720.2 s`, `2,578.7 MB` VRAM.
  - **3D Voronoi Merge:** `1,623,862` input GS → `1,149,540` unique owned GS (`623,685` + `525,855`, `0` cap trimmed).
  - **Global Seam Polish (`1,000` iters) + `keep2`:** `loss=0.0140`, `train_psnr=34.50 dB` (`78.1 s`) → **`985,626` final GS** (`233.11 MB` `.ply`, `30.08 MB` `.splat`).
  - **Worst Held-Out View Floor:** jumped from `13.74 dB` (`M10 Ultra`) to **`19.39 dB` (`+5.65 dB`)**!

### 2.2 Foveated CUDA Viewer Benchmark (`985,626` GS, `687.6 MB` peak VRAM)

| Resolution | `off` | `balanced` | `aggressive` |
| :--- | :--- | :--- | :--- |
| `1280×720` | `376.0 FPS` (`2.66 ms`) | `415.7 FPS` (`2.40 ms`, `1.11×`, `74.21 dB` foveal) | `455.8 FPS` (`2.19 ms`, `1.21×`, `37.57 dB` foveal) |
| **`1920×1080`** | **`338.8 FPS`** (`2.95 ms`) | **`350.8 FPS`** (`2.85 ms`, `1.03×`, **`72.88 dB` foveal**) | **`408.1 FPS`** (`2.45 ms`, `1.21×`, `37.31 dB` foveal) |

### 2.3 Legacy `e6` Comparator (`d2m.bench.compare`)
- `m10_5_hero_0006_25s`: **`2.08×` total speedup**, **`17.87×` pose speedup**, **`dSSIM = -0.0454`**, **`dPSNR = -3.64 dB` raw** (`-1.20 dB` exp-matched vs indoor `e6` garage reference, on an open-air outdoor 360° flight with clouds & foliage), VRAM `2,578.72 / 7,200 MB` (`pass: true`).

---

## 3. Visual Review & Chunk-Seam Proof

- **Held-Out `kf=588 bot_down` A/B (`C:\d2m_cache\runs\m10_5_hero_0006_25s\kf588_hero_vs_ultra.jpg`):**
  - Massive leap over `M10 Ultra`: individual solar cell frames, aluminum mounting brackets, AC unit grilles, white roof rust stains, and dangling cables are crisp and clean at `2.4×` zoom, with **zero dark roof floater** and only a `0.16 dB` raw-vs-exp gap (`24.97 raw / 25.13 exp dB` @ `1024px`).
- **Chunk-Boundary Seam Check (`C:\d2m_cache\runs\m10_5_hero_0006_25s\chunk_seam_check.jpg`, `kf=657`):**
  - `bot_down`: **`26.90 raw / 27.33 exp dB`** (`SSIM 0.8651`) — **zero double-wall, ghosting, or exposure step** across the Chunk 0 / Chunk 1 Voronoi boundary.
  - `bot_h0`: **`23.10 raw / 23.30 exp dB`** (`SSIM 0.7601`) — crisp pink bougainvillea, trees, satellite dish, solar array, distant apartment building, and sky horizon.
- **Overall `eval_comparison.jpg` (`C:\d2m_cache\runs\m10_5_hero_0006_25s\eval_comparison.jpg`):**
  - Even the **worst** held-out view (`kf=1142 bot_h90`, `19.39 dB`) shows sharp parked white cars, metal walkway grating, red building facade, pine trunks, and limestone hillside.

---

## 4. Live Browser E2E Verification (`http://127.0.0.1:5173`)

- **Home `/`:** Pinned **`run-m10_5_hero_0006_25s`** as **`Class Demo ★ · 1536px Ultra+`** (`single_lens`, `23.92 dB`, `986k GS`, `2,579 MB`), top-nav **`3D Viewer`** linked directly to `/viewer/run-m10_5_hero_0006_25s`.
- **`LaunchJobModal`:** All 4 cards rendered; **`Ultra+`** carried **`Auto`** badge, toggled **`1536px Hero · ~22 min`** (`[15, 40]`) ↔ **`1280px Chunked · ~39 min`** (`[0, 60]`), and **`Class Hero (25 s · 1536px)`** restored `[15, 40]`.
- **3D Viewer:** Opened `/viewer/run-m10_5_hero_0006_25s` crisply at default `OFF` / `1080p` (`85–92 FPS`, `269–271 MB`), toggled `OFF → BAL → AGG → OFF`, played cleanly (`0:00.0 → 0:01.1`, `3.9 / 41.1 m`), and released VRAM cleanly on return to `/` (`249 → 10 MB`, no lingering lock).
- **Console Errors:** **`0`** | **Failed Network Requests (`>= 400`):** **`0` (`50/50` clean)**.

---

## 5. Exit Gates & 5-Part Review Rubric

- [x] `m10_5_hero_0006_25s` (`25 s`, `1536px`, `2` chunks) completed in **`27m 11s`** (`<= 28 min`), peak VRAM **`2,578.7 MB`** (`< 4,500 MB`).
- [x] Held-out **`kf=588 bot_down`** reached **`25.07 / 25.24 dB`** (`SSIM 0.8432`) @ `1536px` (`>= 23.5 / 24.5 dB`, `>= 0.80`).
- [x] Chunk-boundary seam (`kf=657`) clean with **zero double-wall or exposure step** (`26.90 / 27.33 dB` `bot_down`).
- [x] Overall held-out mean PSNR **`+2.47 dB` raw** over `M10 Ultra` (`21.45 → 23.92 dB`, `>= +2.0 dB`).
- [x] `d2m-render bench` @ `1080p`: **`338.8 FPS` `off`**, **`350.8 FPS` `balanced`** (`687.6 MB` VRAM).
- [x] `GET /api/tiers` recommends `"ultra_plus"` on `RTX 4070 / 63 GB RAM`, `"standard"` on `12 GB RAM`, `"quick"` on `6 GB RTX` (`devenav`).
- [x] Live Browser E2E passes with **`0` console errors**, **`0` failed requests**, and clean VRAM release.
- [x] `FoveatedConfig.far_plane == 1000.0` m.
- [x] Full `pytest` (`170/170`), `vitest` (`15/15`), `tsc --noEmit`, `vite build` (`2.36 s`), and `check_env.ps1` (`OVERALL: PASS`) all green.

### 5-Part Review Rubric
1. **Photorealism & `kf=588` Proof Parity:** **PASS** — `25.07 dB` (`SSIM 0.843`) on unseen `kf=588`, virtually matching the standalone roof proof.
2. **Chunk-Seam Integrity:** **PASS** — exact 3D Voronoi nearest-core ownership + `4`-kf overlap + `1,000`-iter global seam polish eliminated all double-walls and exposure seams.
3. **Interactive Viewer Smoothness:** **PASS** — `338.8 FPS` `off` / `350.8 FPS` `balanced` @ `1080p` on `985,626` GS.
4. **Cross-Hardware Safety:** **PASS** — `devenav` `6 GB RTX` stays safely auto-routed to `Quick / 6 GB` (`1.1 GB` VRAM).
5. **Class Presentation Readiness & Git Hygiene:** **PASS** — 1-click **`Class Demo ★`** pinned on `/` and top nav; zero binaries/caches committed.

---

## 6. Handoff Notes for `M11`
- **`m10_5_hero_0006_25s`** is ready to present directly in class (`Fly in 3D` from `/` or top nav `3D Viewer`).
- **`M11` scope:** Run full release benchmark sweep on `0005`, `0006`, and `0008` (`0008_D.OSV` still needs its first end-to-end run), add `scripts/launch_app.ps1` + `scripts/setup.ps1`, publish `FINAL_BENCHMARK_REPORT.md`, and finalize user `README.md`.
