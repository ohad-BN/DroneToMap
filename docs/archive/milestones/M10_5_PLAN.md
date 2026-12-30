# M10.5 Plan — Smart `Ultra+` (Chunked Spatial 3DGS, Sky-Downweight Sampling & Built-In 25 s Class Hero Demo)

> **Status:** Approved / Ready for Execution (awaiting user go-ahead to begin `M10.5.P1`)  
> **Date:** 2026-12-27  
> **Depends On:** `M9` (`M9_REPORT.md`: `PASS w/ caveats`), `M10` (`M10_REPORT.md`: `PASS w/ caveats`)  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Hardware Anchor:** Primary `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, CUDA 12.8)`; Secondary target `6 GB RTX` laptops (`devenav`)  
> **Target VRAM Ceiling:** `< 4,000 MB` (`Ultra+` Hero `25 s` @ `1536px`), `< 4,800 MB` (`Ultra+` `60–120 s` @ `1280px`), hard project cap: **`7,200 MB`**

---

## 1. Objective, Motivation & Locked Product Decisions

### 1.1 Why `M10.5` Exists (Directly Driven by the `kf=588` `1536px` Full-Power Proof)
In `M10.P5`, `m10_p5_ultra_0006_120s` beat both `M9 v1` and `M9 v2` quantitatively (`21.45 raw / 23.52 exp dB`, `0.7229` SSIM, dark roof floater gone), **but still looked visibly soft** on close solar panels (`19.19 raw dB`). A controlled local proof (`C:\d2m_cache\runs\m10_5_roof_proof`, zero repo changes, **`kf=588` completely held out**) proved that **M1–M3 geometry is already photogrammetrically sharp** (`mean_reproj = 0.411 px`, `obs = 506`), and the *only* bottleneck was optimization budgeting (`13.5` steps/view, `3,893 GS/m`, `1024px`, `grow_grad2d = 0.00075`):

| Run (Held-Out Unseen `kf=588 bot_down`) | Crop Res | Steps / View | Raw PSNR | Exp PSNR | SSIM (raw / exp) | Peak VRAM | Visual Result |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `m10_p5_ultra_0006_120s` *(M10)* | `1024px` | `13.5` | `19.19 dB` | `20.60 dB` | `0.7204 / 0.7288` | `2,121.6 MB` | Soft/smeared solar grid & AC units |
| **`m10_5_roof_proof`** *(@ `1024px`)* | `1536px` | **`80.0`** | **`25.18 dB` (`+5.99`)** | **`26.32 dB` (`+5.72`)** | **`0.8414 / 0.8498`** | **`2,272.5 MB`** | Razor-sharp cells, cables, brackets & rust |
| **`m10_5_roof_proof`** *(@ `1536px`)* | `1536px` | **`80.0`** | **`25.19 dB`** | **`26.38 dB`** | **`0.8518 / 0.8613`** | **`2,272.5 MB`** | Virtually indistinguishable from DJI GT |

*Evidence files:* `C:\d2m_cache\runs\m10_5_roof_proof\kf588_fullpower_proof.jpg` and `kf588_1536_gt_vs_proof.jpg`.

### 1.2 Locked Product Decisions
1. **Default Tier on `8 GB+` GPUs (`>= 16 GB` free RAM):** **`Ultra+ ★` (`ultra_plus`)** — Smart Chunked Spatial 3DGS + Sky-Downweight Importance Sampling:
   - **`<= 35 s` (Hero Mode):** **`1536×1536`** crops, `~2` overlapping chunks, `~18–24 min`, `< 4.0 GB` VRAM.
   - **`> 35 s` (`60–120 s`):** **`1280×1280`** crops, `~4–6` overlapping chunks, `~36–46 min` for `60 s`, `< 4.8 GB` VRAM.
   - *Portability preserved:* `6 GB RTX` (`devenav`, `< 7,000 MB` VRAM or `< 10 GB` free RAM) keeps **`Quick / 6 GB`** auto-recommended; `8 GB` with `10–16 GB` free RAM recommends **`Standard`**.
2. **Built-In Class Presentation Demo:** **Short Hero Clip (`25 s`)** — **`DJI_20261125163926_0006_D.OSV` `[15.0 .. 40.0 s]`** (`84` keyframes, `43.7 m` flight span, `mean_reproj = 0.466 px`, containing the exact `kf=588` solar-panel roof + pine trees + courtyard + distant buildings), built end-to-end with `Ultra+` (`2` overlapping chunks @ **`1536×1536`**, `~18–24 min`, `< 4.0 GB` VRAM) and pinned as the **`Class Demo ★`** one-click Ready-to-Fly spotlight in both `DatasetsPage.tsx` and `AppShell.tsx`.

### 1.3 Scope
- **In Scope (`M10.5`):**
  - Sky-downweight texture/crop importance sampler in `trainer.py` and `FoveatedConfig.far_plane: 200.0 → 1000.0` in `renderer.py`.
  - Chunked spatial 3DGS engine (`src/d2m/gs/chunked.py`) with overlapping arc-length trajectory chunks, per-chunk local landmark filtering, gentle render-weight prune, exact 3D Voronoi nearest-core ownership merge, sky-shell deduplication, and brief global seam polish.
  - CLI flags on `d2m-train run` (`--chunked`, `--chunk-length-m`, `--chunk-overlap-kfs`, `--chunk-max-gaussians`, `--chunk-iters`, `--importance-sampling`) + enriched `train_summary.json`.
  - Additive `ultra_plus` tier in `schemas.py`, `tiers.py`, `worker.py`, `types.ts`, `LaunchJobModal.tsx` (default on `8 GB+` / `>= 16 GB` RAM + `Class Hero (25 s · 1536px)` window button).
  - `Class Demo ★` hero pinning in `DatasetsPage.tsx` and dynamic hero target in `AppShell.tsx`.
  - Real `m10_5_hero_0006_25s` build, chunk-seam + `kf=588` visual proof, `1080p` viewer benchmark, live Browser E2E, full L1–L5 sweep & `docs/archive/milestones/M10_5_REPORT.md`.
- **Out of Scope (deferred to `M11`):**
  - Full 3-`.OSV` release campaign (`0005`, `0006`, `0008`), `scripts/launch_app.ps1`, cold-start `scripts/setup.ps1`, `FINAL_BENCHMARK_REPORT.md`, and final user `README.md`.

---

## 2. Locked Tier Matrix & Interface Contracts

### 2.1 Four-Tier Reconstruction Matrix

| Tier ID | UI Label | Auto-Recommended When | M1 Resize | M3 `work_res` | M4 Mode & Res | Strategy / Cap | `grow_grad2d` / `refine` / `reset` | Est. `25 s` / `60 s` | Peak VRAM |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: |
| `quick` | **Quick / 6 GB** | `< 7 GB` VRAM (`devenav`) or `< 10 GB` RAM | `2048px` | `768px` | `single_lens` `768px` | Single-pass · `16k` it · `600k` GS | `0.00075` / `150` / `3000` | `~7–9m` / `~10–12m` | `< 1.5 GB` |
| `standard` | **Standard** | `>= 7 GB` VRAM & `10–16 GB` free RAM | `2560px` | `1024px` | `single_lens` `1024px` | Single-pass · `20k` it · `900k` GS | `0.00075` / `150` / `3000` | `~12–15m` / `~16–18m` | `< 2.5 GB` |
| `ultra` | **Ultra Detail** | Manual selection | `3200px` | `1024px` | `single_lens` `1024px` | Single-pass · `25k` it · `1.2M` GS (`reset=3000+keep2`) | `0.00050` / `100` / `3000` | `~18–22m` / `~24–28m` | `< 3.0 GB` |
| **`ultra_plus`** | **`Ultra+ ★`** *(Default)* | **`>= 7 GB` VRAM & `>= 16 GB` free RAM** | `3200px` | `1024px` | `single_lens` **`1536px`** (`<=35 s`) / **`1280px`** (`>35 s`) | **Chunked + Sky-Downweight** · `7.5k`/chunk (`22–25 m`, `4` overlap kfs) · `2.2M` (`<=35 s`) / `3.2M` (`>35 s`) merged GS | **`0.00025`** / `100` / `3000` | **`~18–24m`** / **`~36–46m`** | **`< 4.0–4.8 GB`** |

#### `ultra_plus` Adaptive Chunking Defaults
- **`slice_duration_s <= 35 s` (Hero Mode):** `work_res = 1536`, `chunk_length_m = 22.0` (`~2` chunks), `overlap_kfs = 4`, `chunk_max_gaussians = 1_100_000`, `chunk_iters = 7_500`, `max_total_gaussians = 2_200_000`, `grow_grad2d = 0.00025`, `refine_every = 100`, `reset_every = 3000`, `polish_iters = 1_000`.
- **`slice_duration_s > 35 s` (`60–120 s`):** `work_res = 1280`, `chunk_length_m = 25.0` (`~4–6` chunks), `overlap_kfs = 4`, `chunk_max_gaussians = 850_000`, `chunk_iters = 7_500`, `max_total_gaussians = 3_200_000`, `grow_grad2d = 0.00025`, `refine_every = 100`, `reset_every = 3000`, `polish_iters = 1_200`.

### 2.2 Interface Contracts & Backward Compatibility

> **OpenAPI Compatibility Rule:** All additions to `src/d2m/api/schemas.py` and `frontend/src/api/types.ts` are **strictly optional/additive**. Frozen `docs/api/openapi.json` is never mutated destructively, and legacy `JobCreateRequest` payloads continue to validate and run cleanly.

| Artifact / Interface | Producer | Consumer | Contract |
| :--- | :--- | :--- | :--- |
| `TierId` *(additive union)* | `M10.5.P2.1` | `schemas.py`, `tiers.py`, `types.ts` | `Literal["quick", "standard", "ultra", "ultra_plus"]` |
| `JobCreateRequest` *(additive)* | `M10.5.P2.1` | `worker.py`, `LaunchJobModal.tsx` | Optional `chunked: bool \| None = None`, `chunk_length_m: float \| None = None`, `chunk_overlap_kfs: int \| None = None`, `importance_sampling: bool \| None = None` |
| `src/d2m/gs/chunked.py` | `M10.5.P1.2` | `train_gs.py`, unit tests | `TrajectoryChunk`, `partition_trajectory_chunks()`, `compute_view_sampling_weights()`, `merge_chunk_models()`, `ChunkedSingleLensTrainer` |
| `d2m-train run` *(additive CLI)* | `M10.5.P1.3` | `worker.py` | `--chunked / --no-chunked`, `--chunk-length-m`, `--chunk-overlap-kfs`, `--chunk-max-gaussians`, `--chunk-iters`, `--importance-sampling / --no-importance-sampling` |
| `FoveatedConfig.far_plane` | `M10.5.P1.1` | `FoveatedRenderer` | Raised `200.0 → 1000.0` m (parity with `src/d2m/gs/rasterizer.py`) |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M10.5.P1` — Sky-Downweight Importance Sampler & Chunked Spatial 3DGS Engine
*Goal: Stop wasting gradient steps on blank blue sky, fix viewer `far_plane` parity, and build single-GPU overlapping-chunk training + seamless Voronoi merge.*

#### Sub-Phase `M10.5.P1.1` — Importance Sampler (`trainer.py`) & Viewer `far_plane` (`renderer.py`)
- **Dependencies:** `M10` (`3b8aa5d`) complete.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/trainer.py` — add `importance_sampling: bool = False` and `sky_weight: float = 0.25` to `TrainConfig`.
     - Implement `compute_view_sampling_weights(dataset, train_views, sky_weight=0.25)`:
       - Downsample each training view (when cached/loaded) to `128×128` grayscale, compute Laplacian/Sobel edge energy, normalize robustly (`[0.25, 1.5]`), and multiply by crop prior (`bot_* = 1.0`, `top_h* = 0.75`, `top_up = sky_weight`).
       - Precompute normalized CDF tensor/array once before Stage 2 for `O(1)` sampling (`rng.random()` + binary search) with zero per-step GPU sync!
       - Also support passing an optional external `view_weights` or fallback to crop prior when views are lazy/NVMe-streamed.
  2. `[MODIFY]` `src/d2m/foveated/renderer.py` — raise `FoveatedConfig.far_plane` default from `200.0` to `1000.0` m (matching `rasterizer.py`).
- **VRAM / Runtime Budget:** `< 1 MB` extra VRAM; `< 1.5 s` weight precomputation.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m10_p1_exposure_anchor.py tests/unit/test_m9_p4_single_lens_train.py -v`

#### Sub-Phase `M10.5.P1.2` — Chunked Spatial 3DGS Engine (`[NEW] src/d2m/gs/chunked.py`)
- **Dependencies:** `M10.5.P1.1`.
- **Agenda:**
  1. `[NEW]` `src/d2m/gs/chunked.py`:
     - **`TrajectoryChunk` dataclass:** `chunk_id`, `core_kf_positions`, `all_kf_positions` (core + `overlap_kfs` on each side), `core_centers_w` `[K, 3]`, `chunk_center_w` `[3]`, `radius_m`, `arc_length_m`.
     - **`partition_trajectory_chunks(cameras, kf_positions, chunk_length_m=22.0, overlap_kfs=4, min_core_kfs=8)`:** Splits ordered flight trajectory by cumulative arc length; guarantees every training keyframe belongs to **exactly one** core chunk, and adds `overlap_kfs` context frames on both ends for seamless multi-view boundary overlap.
     - **`merge_chunk_models(chunk_models, chunks, max_total_gaussians=2_200_000, sky_dedup_dist_m=150.0)`:**
       - Exact **3D Voronoi nearest-core ownership**: for each non-sky Gaussian in chunk `c`, compute distance to all chunk core camera centers; keep only Gaussians whose closest core camera belongs to chunk `c` (eliminates duplicate overlapping walls cleanly without double-density seams!).
       - Sky-shell deduplication: for distant Gaussians (`dist_to_path > sky_dedup_dist_m`), retain from chunk `0` (or keep evenly thinned subset capped to avoid stacked sky shells).
       - Optional `max_total_gaussians` cap trim ranked by `opacity × mean_scale_clamped` (never drops solid opaque surfaces blindly).
     - **`ChunkedSingleLensTrainer`:**
       - Clones lightweight dataset views per chunk (reusing the parent dataset's cached/NVMe images without duplicating RAM!), filters `sparse_xyz` to points within local radius (`<= max(40.0, chunk.radius_m * 3.0)`) around each chunk, sets local `camera_radius_m`, runs `TemporalFisheyeGSTrainer.train()` sequentially on CUDA, applies gentle per-chunk `prune_by_render_weight`, offloads each chunk `GaussianModel` to CPU + calls `release_cuda_cache()`.
       - Merges all chunk models on CPU via `merge_chunk_models()`, uploads merged model once, runs brief global `polish_model(..., iters=polish_iters, exposure_state=merged_exp_state)` to harmonize seam brightness & cross-chunk boundaries, applies gentle final `keep2` (`min_opa=0.015`, `max_aniso=40.0`), and records exact per-chunk telemetry.
- **VRAM / Runtime Budget:** Strictly single-chunk resident during training (`< 3.5 GB` peak); merged polish `< 4.8 GB` peak (well under `7,200 MB` hard cap).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m10_5_chunked_gs.py -v`

#### Sub-Phase `M10.5.P1.3` — CLI Wiring & Unit Tests
- **Dependencies:** `M10.5.P1.2`.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/train_gs.py` — add additive CLI flags to `run`: `--chunked / --no-chunked` (default `False`), `--chunk-length-m` (default `22.0`), `--chunk-overlap-kfs` (default `4`), `--chunk-max-gaussians` (default `1_100_000`), `--chunk-iters` (default `7_500`), `--importance-sampling / --no-importance-sampling` (default `False`), `--sky-weight` (default `0.25`).
     - When `args.chunked` is `True` and `args.camera_mode == "single_lens"`, invoke `ChunkedSingleLensTrainer` and write `chunking` metadata (`num_chunks`, `chunks` list with `kf_range`, `final_gs`, `train_time_s`, `peak_vram_mb`, `merged_before_cap`, `merged_after_polish`) into `train_summary.json`.
  2. `[NEW]` `tests/unit/test_m10_5_chunked_gs.py` — test:
     - `partition_trajectory_chunks()` covers every core keyframe exactly once with symmetric overlaps and handles short trajectories cleanly (`1` chunk fallback).
     - `merge_chunk_models()` assigns Gaussians strictly to nearest core chunk (zero double-wall duplication), deduplicates distant sky-shell points, and enforces `max_total_gaussians`.
     - `compute_view_sampling_weights()` downweights blank sky (`top_up`) cleanly relative to textured ground/roof views (`bot_down`).
     - CLI flag parsing + 2-chunk tiny CUDA end-to-end synthetic train/merge/polish check (`finite` outputs, bounded VRAM).
- **VRAM / Runtime Budget:** `< 500 MB` VRAM in unit tests; `< 15 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m10_5_chunked_gs.py tests/unit/test_m10_p1_exposure_anchor.py -v`

---

### Phase `M10.5.P2` — `ultra_plus` Default Tier, API & Worker Wiring
*Goal: Make `ultra_plus` the smart default on `8 GB+` GPUs (`>= 16 GB` RAM) while keeping `6 GB RTX` (`devenav`) safely on `Quick / 6 GB`.*

#### Sub-Phase `M10.5.P2.1` — `ultra_plus` Tier Spec & Additive Schemas
- **Dependencies:** `M10.5.P1` complete.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/schemas.py` — extend `TierId` with `"ultra_plus"`; add optional fields `chunked: bool | None = None`, `chunk_length_m: float | None = None`, `chunk_overlap_kfs: int | None = None`, `importance_sampling: bool | None = None` to `JobCreateRequest`.
  2. `[MODIFY]` `src/d2m/api/tiers.py`:
     - Add `TIERS["ultra_plus"]` matching Section 2.1 verbatim (`recommended_default=True`, clear `recommended_default=False` on `standard`).
     - Add adaptive helpers `resolve_ultra_plus_params(slice_duration_s)` returning `1536px` / `22 m` / `2.2M` GS (`<= 35 s`) vs `1280px` / `25 m` / `3.2M` GS (`> 35 s`).
     - Update `recommend_tier(vram_total_mb, avail_ram_mb)`:
       - `vram_total_mb < 7000.0` or `0.0 < avail_ram_mb < 10_000.0` → `"quick"`
       - `avail_ram_mb >= 16_000.0 or avail_ram_mb == 0.0` → `"ultra_plus"`
       - else → `"standard"`
     - Update `estimate_eta_s()` and `estimate_ram_mb()` for chunked `ultra_plus` (`~18–24 min` `25 s`, `~36–46 min` `60 s`).
- **VRAM / Runtime Budget:** CPU only; `< 1 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/test_m10_tiers_and_worker.py -v`

#### Sub-Phase `M10.5.P2.2` — Upgrade `worker.py` & Expand API Tests
- **Dependencies:** `M10.5.P2.1`.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/worker.py` — when resolved tier is `"ultra_plus"` (or `req.chunked` is `True`), emit `--chunked --importance-sampling --chunk-length-m ... --chunk-overlap-kfs 4 --chunk-max-gaussians ... --chunk-iters ... --grow-grad2d 0.00025 --post-prune-polish ...` and adaptive `--work-res` (`1536` `<=35 s` / `1280` `>35 s`). Handle NVMe fallback cleanly (note per-chunk cache cleanup in `finally`).
  2. `[MODIFY]` `tests/api/test_m10_tiers_and_worker.py` — add assertions for:
     - `RTX 4070` (`8188 MB` VRAM, `40000 MB` RAM) recommends `"ultra_plus"`.
     - `RTX 4070` with tight RAM (`12000 MB`) recommends `"standard"`.
     - `6 GB RTX` (`devenav`, `6144 MB` VRAM, `8000 MB` RAM) still recommends `"quick"`.
     - `ultra_plus` emits `1536px` + `--chunked --importance-sampling` on `25 s` slice and `1280px` on `60 s` slice.
- **VRAM / Runtime Budget:** CPU only; `< 10 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/ -v`

---

### Phase `M10.5.P3` — Frontend Default `Ultra+` UX & One-Click Class Demo Spotlight
*Goal: Surface `Ultra+ ★` cleanly as the default on `8 GB+` GPUs and put the `25 s` `1536px` Class Hero Demo one click away from Home `/` and the top navbar.*

#### Sub-Phase `M10.5.P3.1` — `types.ts` & `LaunchJobModal.tsx` (`Ultra+ ★` + `Class Hero` Window)
- **Dependencies:** `M10.5.P2.1`.
- **Agenda:**
  1. `[MODIFY]` `frontend/src/api/types.ts` — extend `TierId` with `"ultra_plus"`; add optional `chunked`, `chunk_length_m`, `chunk_overlap_kfs`, `importance_sampling` fields on `JobCreateRequest` and `chunking` metadata on `JobMetrics`.
  2. `[MODIFY]` `frontend/src/components/LaunchJobModal.tsx`:
     - Add **`Ultra+ ★`** card (4-column grid on desktop, 2×2 on mobile) showing adaptive resolution (`1536px Hero` when `sliceEnd - sliceStart <= 35 s`, `1280px Chunked` when `> 35 s`), chunk count, sky-downweight badge, VRAM est, and honest dynamic ETA.
     - Add compact **`Class Hero (25 s · 1536px)`** quick-window button setting `15–40 s` (or `10–35 s` for `0005_D.OSV`) alongside the slice numeric inputs.
     - Submit `chunked`, `importance_sampling`, `chunk_length_m`, `chunk_overlap_kfs` when `ultra_plus` is selected.
- **Verification Command:** `cd frontend; npx tsc --noEmit`

#### Sub-Phase `M10.5.P3.2` — `DatasetsPage`, `AppShell` Dynamic Hero Link & Tests
- **Dependencies:** `M10.5.P3.1`.
- **Agenda:**
  1. `[MODIFY]` `frontend/src/pages/DatasetsPage.tsx` — pin `m10_5_hero_*` / `ultra_plus` real completed runs first (ahead of `m10_*` / `m9_p4_*`, with `mock_mode` still excluded) and display a **`Class Demo ★ · 1536px Ultra+`** badge on the hero Ready-to-Fly card.
  2. `[MODIFY]` `frontend/src/components/AppShell.tsx` — replace the hardcoded `/viewer/run-m6_q5_30s` link on the top-nav `"3D Viewer"` button with the dynamic highest-priority completed real hero scene (defaulting to `/viewer/run-m10_5_hero_0006_25s` while loading).
  3. `[MODIFY]` `frontend/src/components/__tests__/LaunchJobModal.test.tsx` — test all 4 tier cards render, `ultra_plus` auto-selects on `8 GB / 40 GB RAM` and switches `1536px` (`<=35 s`) ↔ `1280px` (`>35 s`), `Class Hero (25 s)` button sets slice window cleanly, and `6 GB RTX` still auto-selects `quick`.
- **Verification Command:** `cd frontend; npx tsc --noEmit; npm test -- --run; npm run build`

---

### Phase `M10.5.P4` — Built-In Class Hero Demo (`0006` `15–40 s`, `25 s` @ `1536px`), Visual Proof & `M10_5_REPORT.md`
*Goal: Build, visually inspect, benchmark, and wire the exact showcase 3D model you will present in class.*

#### Sub-Phase `M10.5.P4.1` — Build `m10_5_hero_0006_25s` & Visual Seam/Sharpness Proof
- **Dependencies:** `M10.5.P1`–`M10.5.P3` complete.
- **Agenda:**
  1. Verify cached `0006` extract (`C:\d2m_cache\jobs\job-1798290720-d1287130\stages\extract\manifest.json`) and `M9.P3` poses (`C:\d2m_cache\poses\m9_p3_0006_120s\{poses.json,drone_mask.npz}`).
  2. Run `d2m-train.exe run` on the **`[15.0 .. 40.0 s]`** (`84` kfs, `43.7 m`, `2` overlapping chunks) slice → `C:\d2m_cache\runs\m10_5_hero_0006_25s` with `Ultra+` Hero params (`--camera-mode single_lens --chunked --importance-sampling --work-res 1536 --chunk-length-m 22 --chunk-overlap-kfs 4 --chunk-max-gaussians 1100000 --chunk-iters 7500 --max-gaussians 2200000 --grow-grad2d 0.00025 --refine-every 100 --reset-every 3000 --post-prune-polish 1000 --exp-anchor-weight 0.05 --exp-offdiag-weight 1.0`) and 1 Hz `nvidia-smi` logging. *(Est. `~18–24 min`, `< 4,000 MB` VRAM.)*
  3. Visually inspect (`read_file` with `MediaResolution="high"`):
     - `eval_comparison.jpg` (overall best/median/worst held-out views).
     - **3-way `kf=588 bot_down` + `2.4×` zoom comparison:** `GT` vs `M10 Ultra (1024px)` vs `m10_5_hero_0006_25s (Ultra+ 1536px)` vs `m10_5_roof_proof`.
     - **Chunk-boundary seam render** (camera at midpoint between Chunk `0` and Chunk `1`) checking for double-walls, ghosting, or exposure step.
- **VRAM / Runtime Budget:** `< 4,500 MB` peak VRAM; `~18–24 min`.

#### Sub-Phase `M10.5.P4.2` — Viewer Benchmark, Live Browser E2E, L1–L5 Sweep & `M10_5_REPORT.md`
- **Dependencies:** `M10.5.P4.1` passes visual inspection.
- **Agenda:**
  1. Run `d2m-render.exe bench` on `m10_5_hero_0006_25s\splat.ply` @ `720p` and `1080p` (`60` frames). Verify `>= 100 FPS` `off`, `>= 140 FPS` `balanced`, `< 1,500 MB` viewer VRAM.
  2. Live Browser E2E (`d2m-api.exe serve` + `npm --prefix frontend run dev` via `browser` subagent):
     - Home `/` pins **`m10_5_hero_0006_25s`** as **`Class Demo ★ · 1536px Ultra+`**.
     - `LaunchJobModal` auto-selects **`Ultra+ ★`**, toggles `1536px` (`<=35 s`) ↔ `1280px` (`>35 s`), and `Class Hero (25 s)` sets window cleanly.
     - 1-click **`Fly in 3D`** and top-nav **`3D Viewer`** open `m10_5_hero_0006_25s` crisply at `1080p`/`OFF`, play forward smoothly, toggle `OFF`/`BAL`/`AGG`, **`0` console errors**, **`0` failed requests**, and clean VRAM release on return to `/`.
  3. Run full `scripts\check_env.ps1`, `pytest -q`, `cd frontend; npx tsc --noEmit; npm test -- --run; npm run build`, `d2m.bench.compare`.
  4. Write `docs/archive/milestones/M10_5_REPORT.md` (Template B), update `docs/archive/ROADMAP.md` (`M10.5` → `PASS`, `M11` → `NEXT`), commit & push cleanly to `origin/devohad`.

---

## 4. 5-Layer Testing & Verification Plan

| Layer | Test / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit & Component** | `pytest tests/unit/ tests/api/` + `cd frontend; npm test -- --run` | 100% pass (`~170+` backend tests, `~15+` frontend tests), `tsc --noEmit` & `vite build` clean |
| **L2 — Math & Geometry** | `test_m10_5_chunked_gs.py` | Arc-length chunk partitioning exact (each core kf covered once); 3D Voronoi ownership merge eliminates duplicate walls; sky-downweight CDF finite & normalized |
| **L3 — CUDA & VRAM** | `scripts\check_env.ps1` + 1 Hz `nvidia-smi` during `m10_5_hero_0006_25s` & `d2m-render bench` | `OVERALL : PASS`; Hero train **`< 4,500 MB`** VRAM (hard cap `7,200 MB`); viewer VRAM `< 1,500 MB` & released on unmount |
| **L4 — Real `.OSV` & Browser E2E** | `m10_5_hero_0006_25s` (`25 s` @ `1536px`) + live Browser E2E | Crisp 2-chunk Hero Demo, zero chunk seam/double-wall, `0` console errors & `0` failed requests |
| **L5 — Baseline Regression (`e6` & `M10`)** | `d2m.bench.compare` + A/B vs `M10 Ultra` & `m10_5_roof_proof` | `kf=588 bot_down` **`>= 23.5 raw / 24.5 exp dB`** (`SSIM >= 0.80`), overall **`>= +2.0 dB` raw** vs `M10 Ultra` (`21.45 dB`), `1080p` **`>= 100 FPS` `off`** |

---

## 5. Quantitative & Visual Exit Gates (Pass/Fail Checklist)

- [ ] `m10_5_hero_0006_25s` (`25 s`, `1536px`, `2` chunks) completes in **`<= 28 min`** with peak VRAM **`< 4,500 MB`** (hard cap `7,200 MB`).
- [ ] Held-out **`kf=588 bot_down`** reaches **`>= 23.5 dB` raw / `>= 24.5 dB` exp** (`SSIM >= 0.80`), visually resolving solar cell grids, AC fan grilles, brackets, and rust cleanly.
- [ ] Chunk-boundary midpoint render shows **zero double-wall duplication or visible exposure seam**.
- [ ] Overall held-out mean PSNR on `0006` `15–40 s` improves **`>= +2.0 dB` raw** over `M10 Ultra` (`21.45 dB`).
- [ ] `d2m-render bench` @ `1080p` achieves **`>= 100 FPS` `off`** and **`>= 140 FPS` `balanced`** on the merged `~1.8–2.2M` GS Hero Demo (`< 1,500 MB` VRAM).
- [ ] `GET /api/tiers` recommends **`"ultra_plus"`** on `RTX 4070 8 GB / 63 GB RAM`, `"standard"` on `8 GB / 10–16 GB RAM`, and still **`"quick"`** on `6 GB RTX` (`devenav`, `6144 MB` VRAM).
- [ ] Live Browser E2E opens **`Class Demo ★`** in 1 click from Home `/` and top nav with **`0` console errors**, **`0` failed requests**, and clean VRAM release on unmount.
- [ ] `FoveatedConfig.far_plane` raised to `1000.0` m (matching `rasterizer.py`).
- [ ] Full `pytest`, `vitest`, `tsc --noEmit`, `vite build`, and `check_env.ps1` all green; `docs/archive/milestones/M10_5_REPORT.md` published & pushed to `origin/devohad`.

---

## 6. End-of-Milestone Review Rubric & Re-Plan Triggers

### 5-Part Review Rubric (Recorded in `docs/archive/milestones/M10_5_REPORT.md`)
1. **Photorealism & `kf=588` Proof Parity:** Compare `m10_5_hero_0006_25s` side-by-side against `GT`, `M10 Ultra`, and `m10_5_roof_proof`.
2. **Chunk-Seam Integrity:** Inspect chunk-boundary midpoint render for double-walls, ghosting, or exposure step.
3. **Interactive Viewer Smoothness:** Confirm `>= 100 FPS` `off` / `>= 140 FPS` `balanced` @ `1080p` on merged `~1.8–2.2M` GS.
4. **Cross-Hardware Safety:** Confirm `6 GB RTX` (`devenav`) still defaults to `Quick / 6 GB` and `8 GB / 63 GB` defaults to `Ultra+ ★`.
5. **Class Presentation Readiness & Git Hygiene:** 1-click **`Class Demo ★`** works immediately from Home `/` and navbar; zero binaries/caches committed.

### Stop & Re-Plan Triggers
- **If** chunk boundary shows a visible double-wall or exposure step (`> 0.5 dB` jump across seam) → **stop and re-plan** (`overlap_kfs`: `4 → 6`, `polish_iters`: `1000 → 1800`, or soft-blend overlap weights).
- **If** merged global polish exceeds `5,500 MB` VRAM on RTX 4070 → **stop and re-plan** (run polish at `1024px` or trim `max_total_gaussians`: `2.2M → 1.8M` / `3.2M → 2.6M`).
- **If** `m10_5_hero_0006_25s` `1080p` `off` FPS drops `< 90 FPS` → **stop and re-plan** (tighten gentle opacity/scale tail trim before export).
- **If** any verification fails twice → **stop and escalate** per `docs/archive/MILESTONE_PLAYBOOK.md`.
