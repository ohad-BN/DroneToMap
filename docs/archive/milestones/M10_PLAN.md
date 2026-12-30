# M10 Plan — Pipeline API/UI v2, Canonical Exposure Anchoring, Cross-Hardware Auto-Tuning & Non-Degrading M5

> **Status:** Approved / Ready for Execution (awaiting user go-ahead to begin `M10.P1`)  
> **Date:** 2026-12-27  
> **Depends On:** `M5` (`M5_REPORT.md`: `PASS`), `M8` (`M8_REPORT.md`: `PASS`), `M9` (`M9_REPORT.md`: `PASS WITH CAVEATS`)  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Hardware Anchor:** Primary `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, CUDA 12.8)`; Secondary target `6 GB RTX` laptops (`devenav`)  
> **Target VRAM Ceiling:** `< 1,600 MB` (`Quick 768`), `< 3,000 MB` (`Standard 1024` / `Ultra Detail`), hard project cap: **`7,200 MB`**

---

## 1. Objective, Motivation & Scope

### 1.1 Why M10 Exists (Directly Driven by M9 Findings)
`M9` proved the unstitched 10-crop single-lens dual-fisheye architecture (`91–95%` GPU utilization, `0.255–0.318 px` Sampson error, `0.90–0.95 px` cross-lens overlap residual, `20m 00s` for `120 s` `0006`, `240.2 FPS` @ `1080p` viewer, razor-sharp `0005` cars/Hebrew sign/window blinds). However, four integration and quality gaps remain before `M11`'s full 3-`.OSV` release campaign:
1. **Backend/UI Wiring Lag:** `src/d2m/api/worker.py` still defaults to legacy `cubemap` training without `--camera-mode single_lens` or `--drone-mask-path`, and `LaunchJobModal.tsx` still displays legacy `512/768/1024` presets without accurate ETAs or `6 GB RTX` RAM/VRAM preflight.
2. **Un-Anchored Exposure Drift (`+1.9` to `+4.6 dB`):** Per-`(kf, physical_lens)` `3×3` affine `exposure_comp` lacks a zero-mean / identity anchor across training views, letting canonical 3DGS brightness drift away from held-out views (`0006` `top_up`: `21.90 raw` → `26.01 dB` exp-matched).
3. **`Ultra` Density vs Floater Tradeoff (Observed in User Visual Review):** On the `0006` 120 s tests, the user rightly ranked **`0005` 30 s > `0006` v2 > `0006` v1** on crispness of cars/buildings/windows. `v2`'s `1.73×` more Gaussians (`795k` vs `459k`) produced sharper geometry, *but* removing `keep2` (post-polish opacity cleanup) and cutting resets `4 → 3` spawned a dark `0.7–0.8 m` floating smudge on the white solar roof (`kf=588`). `M10` must give **`Ultra Detail`** `v2`-class density (`1.2M` GS + denser keyframes) **while keeping `reset_every=3000` + `keep2` opacity/anisotropy cleanup** so there is zero solar-roof floater.
4. **Legacy Fisheye M5:** `d2m-blindspots refine` still runs legacy `StreamingFisheyeDataset`, requires `--depth`, and retrains from scratch (causing the old `81m 50s` run). `M10` ports `M5` onto `StreamingSingleLensCropDataset` as a fast, optional, strictly **non-degrading** fine-tune post-pass.

### 1.2 Scope
- **In Scope (`M10`):**
  - Canonical zero-mean exposure anchoring + off-diagonal regularization in `trainer.py` and `--nvme-cache-dir` + enriched telemetry in `train_gs.py`.
  - Hardware-aware auto-tiering module (`src/d2m/api/tiers.py`), additive OpenAPI-compatible health/job fields, `GET /api/tiers`, and `JobOrchestrator` (`worker.py`) upgrade to `single_lens` + `drone_mask.npz` + automatic NVMe fallback.
  - Non-degrading unstitched `M5` blindspot engine v2 (`probes.py`, `repair.py`, `blindspots.py`) with optional `--depth` and hole-fraction fast-skip.
  - Frontend `LaunchJobModal.tsx` 3-preset hardware-aware overhaul, live ETA & RAM/NVMe preflight bar, `DatasetsPage.tsx` `single_lens` hero prioritization, `JobDetailPage.tsx` Rig-BA/exposure badges, and `ViewerPage.tsx` crisp `1080p` / `foveated="off"` verification.
  - Full L1–L5 verification, real `Quick 768` + `Ultra` roof-floater check + live Browser E2E, and `docs/archive/milestones/M10_REPORT.md`.
- **Out of Scope (deferred to `M11`):**
  - Full 3-`.OSV` (`0005`, `0006`, `0008`) release benchmark campaign.
  - One-click Windows launcher (`scripts/launch_app.ps1`), cold-start `setup.ps1`, `FINAL_BENCHMARK_REPORT.md`, and final user `README.md`.

---

## 2. Locked Hardware-Aware Tier Matrix & Interface Contracts

### 2.1 Reconstruction Tier Matrix

| Tier ID | UI Label | Target GPU | M1 Resize | M3 `work_res` | M4 Mode & Res | Iters / Max GS | `grow_grad2d` / `refine_every` / `reset_every` | `kf_spacing_s` (Cap) | Est. `120 s` Time | Peak VRAM | Est. RAM (`120 s`) |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `quick` | **Quick / 6 GB** | `6 GB RTX` (`devenav`), low RAM | `2048px` | `768px` | `single_lens` `768px` | `16k` / `600k` | `0.00075` / `150` / `3000` | `1.10 s` (`110`) | `~11–13 min` | `< 1.5 GB` | `~1.8 GB` (+ auto NVMe) |
| `standard` | **Standard ★** *(Default 8 GB+)* | `RTX 4070 8 GB` | `2560px` | `1024px` | `single_lens` `1024px` | `20k` / `900k` | `0.00075` / `150` / `3000` | `0.92 s` (`135`) | `~19–22 min` | `< 2.5 GB` | `~3.8 GB` |
| `ultra` | **Ultra Detail** | `8+ GB RTX` / desktop | `3200px` | `1024px` | `single_lens` `1024px` *(opt. `1280`)* | `25k` / `1.2M` | `0.00050` / `100` / `3000` *(4 resets + `keep2`!)* | `0.65 s` (`190`) | `~30–35 min` | `< 3.0 GB` | `~5.5 GB` |

> **Why `ultra` keeps `reset_every=3000` + `keep2`:** Preserves `v2`/`0005`-class crispness on buildings, windows, and cars while eliminating the `0.7–0.8 m` dark solar-roof floater observed in `0006` v2 (`reset_every=4500`, no post-polish opacity filter).

### 2.2 Interface Contracts & Backward Compatibility

> **OpenAPI Compatibility Rule:** All additions to `src/d2m/api/schemas.py` and `frontend/src/api/types.ts` are **strictly optional/additive**. Frozen `docs/api/openapi.json` is never mutated destructively, and legacy `JobCreateRequest` payloads lacking `tier` continue to validate and run cleanly.

| Artifact / Interface | Producer | Consumer | Contract |
| :--- | :--- | :--- | :--- |
| `src/d2m/api/tiers.py` | `M10.P2.1` | `app.py`, `worker.py`, tests | `TierSpec`, `TIERS: dict[TierId, TierSpec]`, `detect_host_memory()`, `recommend_tier(vram_total_mb, avail_ram_mb) -> TierId`, `estimate_eta_s(tier, slice_s, repair_blindspots) -> dict`, `should_use_nvme_cache(est_ram_mb, avail_ram_mb) -> bool` |
| `GET /api/tiers` | `M10.P2.1` | `LaunchJobModal.tsx` | Returns `{"recommended_tier": TierId, "avail_ram_mb": float, "vram_total_mb": float, "tiers": list[TierSpecDict]}` |
| `HealthResponse` *(additive)* | `M10.P2.1` | `AppShell.tsx`, `LaunchJobModal.tsx` | Optional `ram_total_mb`, `ram_avail_mb`, `recommended_tier`, `nvme_cache_free_gb` |
| `JobCreateRequest` *(additive)* | `M10.P2.1` | `worker.py`, `LaunchJobModal.tsx` | Optional `tier: Literal["quick","standard","ultra"] \| None = None`, `camera_mode: Literal["single_lens","cubemap","fisheye"] = "single_lens"`, `iters: int \| None = None`, `grow_grad2d: float \| None = None`, `refine_every: int \| None = None`, `reset_every: int \| None = None`, `nvme_fallback: bool \| None = None` |
| `d2m-train run --nvme-cache-dir` | `M10.P1.2` | `worker.py` | Passes NVMe ring-buffer dir into `StreamingSingleLensCropDataset(..., nvme_cache_dir=...)`; `train_summary.json` adds `preload`, `sampson_median_px`, `cross_lens_overlap_px`, `exp_matched_psnr_db` |
| `d2m-blindspots refine --camera-mode single_lens` | `M10.P3.2` | `worker.py` | `--depth` optional; accepts `--drone-mask-path`, `--hole-trigger 0.015`; runs fine-tune only on `base-run/splat.ply`; writes `decision: "kept_base" \| "skipped_low_holes" \| "accepted_repair"` in `m5_ab_report.json` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M10.P1` — Canonical Exposure Anchoring & CLI Polish
*Goal: Close the `+1.9` to `+4.6 dB` raw-vs-exposure-matched PSNR gap without hurting exp-matched quality, and expose NVMe fallback cleanly on `d2m-train`.*

#### Sub-Phase `M10.P1.1` — Zero-Mean Canonical Exposure Anchor (`trainer.py`)
- **Dependencies:** `M9.P4` (`f412638`) complete.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/trainer.py` — add `exp_anchor_weight: float = 0.05` and `exp_offdiag_weight: float = 0.05` to `TrainConfig`.
     - In `TemporalFisheyeGSTrainer.train()` Stage 2 (when `cfg.exposure_comp` is active and `exp_a_param` / `exp_b_param` exist), add a differentiable **batch/global canonical anchor**:
       - `mean_a = exp_a_param.mean(dim=0)` penalized toward `I_3`: `exp_anchor_weight * (mean_a - I_3).pow(2).mean()`.
       - `mean_b = exp_b_param.mean(dim=0)` penalized toward `0`: `exp_anchor_weight * mean_b.pow(2).mean()`.
       - Off-diagonal penalty `exp_offdiag_weight * (exp_a_param * (1 - I_3)).pow(2).mean()` to prevent cross-channel color rotation fighting SH coefficients while preserving independent brightness/WB gains per `(kf, lens)`.
  2. `[NEW]` `tests/unit/test_m10_p1_exposure_anchor.py` — verify:
     - Symmetric `+30% / -30%` `top`/`bot` gain stays centered near `mean(exp_a) ≈ I_3`, `mean(exp_b) ≈ 0`.
     - Off-diagonal entries stay bounded (`< 0.05` RMS) while diagonal gains still absorb the `top`/`bot` brightness gap.
     - `polish_model(..., exposure_state=...)` remains finite and consistent.
- **VRAM / Runtime Budget:** `< 1 MB` extra VRAM; `< 10 s` unit tests.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m10_p1_exposure_anchor.py tests/unit/test_m9_p4_single_lens_train.py -v`

#### Sub-Phase `M10.P1.2` — `--nvme-cache-dir` & Enriched `train_summary.json` (`train_gs.py`)
- **Dependencies:** `M10.P1.1`.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/train_gs.py` — add `--nvme-cache-dir` (default `None`) to `build_parser()` for both `run` and `prune`, passing `nvme_cache_dir=args.nvme_cache_dir` into `StreamingSingleLensCropDataset`.
  2. `[MODIFY]` `src/d2m/cli/train_gs.py` — enrich `train_summary.json` with:
     - `camera_mode`, `preload` dict (from `dataset.preload_train_views()`), `sampson_median_px`, `sampson_p90_px`, `cross_lens_overlap_px` (read from `pm.stats`), and `exposure_anchor` weights.
- **VRAM / Runtime Budget:** `0 MB` extra VRAM; `< 5 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m9_p4_single_lens_train.py tests/unit/test_single_lens_crops.py -v`

---

### Phase `M10.P2` — Cross-Hardware Auto-Tiering & Backend Orchestrator v2
*Goal: Make `d2m-api` + `JobOrchestrator` default to M9's `single_lens` pipeline with honest `quick` / `standard` / `ultra` tiering and `6 GB RTX` NVMe fallback.*

#### Sub-Phase `M10.P2.1` — `tiers.py`, Additive Schemas & `GET /api/tiers`
- **Dependencies:** `M10.P1` complete.
- **Agenda:**
  1. `[NEW]` `src/d2m/api/tiers.py` — define frozen `TierId = Literal["quick", "standard", "ultra"]`, `TierSpec` dataclass implementing Section 2.1 matrix verbatim, cross-platform `detect_host_ram_mb()` (Windows `GlobalMemoryStatusEx`, POSIX `/proc/meminfo` fallback), `recommend_tier(vram_total_mb, avail_ram_mb)` (`"quick"` if `vram_total_mb < 7000` or `avail_ram_mb < 10_000`, else `"standard"`), `should_use_nvme_cache(est_ram_mb, avail_ram_mb)` (`est_ram_mb > 0.25 * avail_ram_mb`), and `estimate_eta_s(tier, slice_duration_s, repair_blindspots)`.
  2. `[MODIFY]` `src/d2m/api/schemas.py` — add optional/additive fields to `HealthResponse` (`ram_total_mb`, `ram_avail_mb`, `recommended_tier`, `nvme_cache_free_gb`) and `JobCreateRequest` (`tier`, `camera_mode`, `iters`, `grow_grad2d`, `refine_every`, `reset_every`, `nvme_fallback`) with backward-compatible defaults (`camera_mode="single_lens"`, `repair_blindspots=False`).
  3. `[MODIFY]` `src/d2m/api/app.py` — populate new `HealthResponse` fields in `GET /api/health` and expose `GET /api/tiers`.
- **VRAM / Runtime Budget:** `0 MB` VRAM (CPU only); `< 1 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/ -k "health or tiers or schema" -v`

#### Sub-Phase `M10.P2.2` — Upgrade `JobOrchestrator` (`worker.py`) to M9 `single_lens` v2
- **Dependencies:** `M10.P2.1`.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/worker.py`:
     - Resolve effective tier parameters via `tiers.resolve_job_tier(req)` (`req.tier` if given, else infer `"quick"` / `"standard"` / `"ultra"` from `work_res`/`max_gaussians` for backward compatibility).
     - `extract` stage: pass `--resize <tier.m1_resize> --no-plots`.
     - `depth` stage: **skip automatically** when `camera_mode in ("single_lens", "cubemap")` and `not req.repair_blindspots` (saving `~4m 08s`!). Also skip if `camera_mode == "single_lens"` because M10's M5 v2 does not require `--depth`.
     - `pose` stage: pass `--work-res <tier.m3_work_res>` (outputs `poses.json` v2 + `drone_mask.npz`).
     - `train` stage: pass `--camera-mode <req.camera_mode> --work-res <tier.m4_work_res> --iters <eff_iters> --max-gaussians <eff_max_gs> --grow-grad2d <eff_grow> --refine-every <eff_refine_every> --reset-every <eff_reset_every> --max-train-kfs <eff_kfs> --cache-items <max_train_kfs * 10 + 64> --preload-cache`; pass `--drone-mask-path <pose_dir/drone_mask.npz>` when present; if `nvme_fallback` is `True` or `should_use_nvme_cache(...)` triggers, pass `--nvme-cache-dir <stage_dir/crop_cache>` and remove `crop_cache` cleanly in `finally` after training finishes (reclaiming GBs of disk).
     - `_finalize_metrics()`: copy `sampson_median_px`, `cross_lens_overlap_px` (from `poses.json`), `exp_matched_psnr_db`, `exp_matched_ssim`, `camera_mode`, and `tier` into `job.metrics`.
- **VRAM / Runtime Budget:** Orchestrator CPU only; `job` stage ceilings match Section 2.1.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/test_job_orchestrator.py -v`

#### Sub-Phase `M10.P2.3` — API Tiering & Worker Unit Tests
- **Dependencies:** `M10.P2.2`.
- **Agenda:**
  1. `[NEW]` `tests/api/test_m10_tiers_and_worker.py` — test:
     - `6 GB RTX` (`devenav`, `vram=6144 MB`, `avail_ram=8000 MB`) recommends `"quick"` and triggers `nvme_fallback`.
     - `8 GB RTX 4070` (`vram=8188 MB`, `avail_ram=40000 MB`) recommends `"standard"` and uses RAM preload.
     - `GET /api/tiers` and `GET /api/health` return valid JSON with no `NaN`/`Inf`.
     - `_build_stage_command()` emits exact `single_lens` flags (`--resize`, `--drone-mask-path`, `--iters`, `--max-gaussians`, `--grow-grad2d`, `--refine-every`, `--reset-every`, `10`-crop `cache_items`, `--nvme-cache-dir`).
     - Legacy `JobCreateRequest` payload without `tier`/`camera_mode` still validates & runs cleanly.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 10 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/api/ -v`

---

### Phase `M10.P3` — Non-Degrading Unstitched `M5` Blindspot Engine v2
*Goal: Replace the legacy fisheye M5 retrain-from-scratch pass with a fast, optional, strictly non-degrading `StreamingSingleLensCropDataset` fine-tune pass.*

#### Sub-Phase `M10.P3.1` — Pinhole Off-Path Probes & Single-Lens Repair Path
- **Dependencies:** `M10.P2` complete (can run in parallel with `M10.P4.1` if desired).
- **Agenda:**
  1. `[MODIFY]` `src/d2m/blindspots/probes.py` — add `camera_model: str = "fisheye"` and `fov_deg: float = 90.0` support to `detect_blindspots()` and `evaluate_offpath_distance_bins()` so `single_lens` scenes probe with distortion-free `90°` pinhole cameras (`with_ut=False`, exact `K` from probe resolution) without requiring fisheye circles.
  2. `[MODIFY]` `src/d2m/blindspots/repair.py` — ensure `run_decoupled_tier2_repair()` skips monocular `--depth` unprojection when `sample.depth_m.numel() == 0` (using rendered expected depth `pred_depth` from `RGB+ED` for hole seeding!) and handles `camera_model="pinhole"` + `all_valid_mask` cleanly.
- **VRAM / Runtime Budget:** `< 2,500 MB` VRAM (`fp32` pinhole raster + optional `telea_depth`); zero foundation-model download required for `telea_depth`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m5*.py tests/unit/test_blindspots*.py -v`

#### Sub-Phase `M10.P3.2` — Upgrade `d2m-blindspots` CLI & Wire into `worker.py`
- **Dependencies:** `M10.P3.1`.
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/blindspots.py`:
     - Make `--depth` optional (`default=None`).
     - Add `--camera-mode {single_lens,cubemap,fisheye}` (default `single_lens`), `--drone-mask-path`, `--hole-trigger 0.015`, `--fine-tune-only` (default `True` when `--base-run` is given and `camera_mode == "single_lens"` — **never retrains from scratch!**).
     - When `mean_hole_fraction < hole_trigger`, copy/export base artifacts untouched and write `decision: "skipped_low_holes"` in `m5_ab_report.json`.
     - After repair + short fine-tune polish, re-evaluate held-out PSNR/SSIM (both raw & exp-matched) and `mean_hole_fraction`. If `psnr_after < psnr_base - 0.05` OR `hole_after > hole_base + 0.002`, **revert to base model**, export base artifacts, and write `decision: "kept_base"`.
  2. `[MODIFY]` `src/d2m/api/worker.py` — update `blindspots` stage command to pass `--camera-mode single_lens`, `--drone-mask-path` (if present), `--base-run <train_dir>`, and only pass `--depth` if `depth_manifest.json` exists.
- **VRAM / Runtime Budget:** `< 2,500 MB` VRAM; `< 90 s` when triggered (`< 15 s` when fast-skipped).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m10_p3_blindspots_v2.py -v`

#### Sub-Phase `M10.P3.3` — Unit Tests & Real-Data `m9_p4_0005_30s` Smoke Check
- **Dependencies:** `M10.P3.2`.
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m10_p3_blindspots_v2.py` — test:
     - `hole_trigger` fast-skip leaves base artifacts intact with `decision == "skipped_low_holes"`.
     - Non-degrading guard reverts to `base_model` with `decision == "kept_base"` when repaired PSNR drops `> 0.05 dB`.
     - Pinhole `90°` off-path probe executes cleanly without `--depth`.
  2. Run live smoke check on `C:\d2m_cache\runs\m9_p4_0005_30s` (`d2m-blindspots refine ... --base-run C:\d2m_cache\runs\m9_p4_0005_30s --camera-mode single_lens --repair-blindspots --repair-backend telea_depth --out C:\d2m_cache\runs\m10_p3_bs_smoke_0005`) and confirm `< 90 s`, `< 2,500 MB` VRAM, and zero PSNR regression.
- **VRAM / Runtime Budget:** `< 2,500 MB` VRAM; `< 90 s`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m pytest tests/unit/test_m10_p3_blindspots_v2.py -v` + real smoke exit code `0`.

---

### Phase `M10.P4` — Frontend Dashboard v2, Hardware-Aware Presets & Live Viewer Polish
*Goal: Surface the new M9/M10 tiers, honest ETAs, RAM/NVMe preflight, Rig-BA accuracy badges, and crisp viewer defaults cleanly in React.*

#### Sub-Phase `M10.P4.1` — Typed Client & `LaunchJobModal.tsx` Overhaul
- **Dependencies:** `M10.P2.1` (`GET /api/tiers` + additive `HealthResponse`).
- **Agenda:**
  1. `[MODIFY]` `frontend/src/api/types.ts` & `frontend/src/api/client.ts` — add optional additive types (`TierId`, `TierSpec`, `TiersResponse`, additive `HealthResponse` / `JobCreateRequest` fields) and `getTiers()`.
  2. `[MODIFY]` `frontend/src/components/LaunchJobModal.tsx`:
     - Replace legacy `512/768/1024` presets with **3 honest hardware-aware cards**: **`Quick / 6 GB`**, **`Standard ★`**, **`Ultra Detail`**, showing resolution, GS cap, iters, estimated VRAM, and live computed **ETA** for the selected `(sliceEnd - sliceStart)`.
     - Auto-select `recommended_tier` from `GET /api/tiers` / `health` on open (e.g. `Quick / 6 GB` on `devenav`, `Standard ★` on `RTX 4070`).
     - Display compact **RAM / NVMe Preflight Bar** (e.g., `RAM: 3.8 / 40.4 GB free — Fast RAM Cache` or amber `NVMe ring fallback enabled`).
     - Label Tier-2 Blindspot Repair honestly as **`Non-degrading Unstitched M5 (optional)`** (default `OFF`, never hides/overwrites sharper M4).
- **VRAM / Runtime Budget:** Frontend only; `0 MB` backend VRAM.
- **Verification Command:** `cd frontend; npx tsc --noEmit`

#### Sub-Phase `M10.P4.2` — `DatasetsPage`, `JobDetailPage` & `ViewerPage` Polish
- **Dependencies:** `M10.P4.1`.
- **Agenda:**
  1. `[MODIFY]` `frontend/src/pages/DatasetsPage.tsx` — prioritize verified `single_lens` completed runs (or highest `psnr_onpath_db` / newest) for the **Ready-to-Fly** hero spotlight, showing `single_lens` & `exp-matched PSNR` pill when present.
  2. `[MODIFY]` `frontend/src/pages/JobDetailPage.tsx` & `frontend/src/components/StageTimeline.tsx` — render `Skipped (M9 single_lens)` cleanly on the `depth` stage pill; show **Sampson median (`px`)**, **cross-lens overlap (`px`)**, and **exp-matched PSNR/SSIM** badges from `job.metrics` when present.
  3. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx` — verify `foveated="off"` + `1080p` default remains intact, crisp playback speed controls (`0.25×`–`4×`, reverse/pause/forward), route overlay toggle, and VRAM release on unmount.
- **VRAM / Runtime Budget:** Frontend only.
- **Verification Command:** `cd frontend; npx tsc --noEmit; npm run build`

#### Sub-Phase `M10.P4.3` — Frontend Component Tests
- **Dependencies:** `M10.P4.2`.
- **Agenda:**
  1. `[NEW]` `frontend/src/components/__tests__/LaunchJobModal.test.tsx` — test:
     - All 3 preset cards render with accurate specs and dynamic ETA updates when `sliceEnd` changes.
     - `recommended_tier: "quick"` auto-selects `Quick / 6 GB` and displays the NVMe fallback banner when `est_ram_mb > 0.25 * ram_avail_mb`.
     - Submitting dispatches `tier`, `camera_mode: "single_lens"`, and `repair_blindspots: false` cleanly.
  2. Run full frontend test & build gate.
- **Verification Command:** `cd frontend; npx tsc --noEmit; npm test -- --run; npm run build`

---

### Phase `M10.P5` — Real-Data Verification, Live Browser E2E, Review & `M10_REPORT.md`
*Goal: Prove every M10 upgrade end-to-end on real hardware with zero regressions, publish `M10_REPORT.md`, and prepare cleanly for `M11`.*

#### Sub-Phase `M10.P5.1` — Real `Quick 768` + Exposure-Anchor Gate, `Ultra` Floater Check & Browser E2E
- **Dependencies:** `M10.P1`–`M10.P4` complete.
- **Agenda:**
  1. **Exposure-Anchor + `Quick 768` Real Check (`0005` 30 s):** Run `d2m-train run` on `0005` 30 s using `quick` tier params (`768px`, `16k` iters, `600k` GS, canonical exposure anchor ON) → `C:\d2m_cache\runs\m10_p5_quick_0005_30s`. Verify peak VRAM **`< 1,600 MB`**, runtime **`<= 10 min`**, and raw-vs-exp PSNR gap shrinks by **`>= 0.8 dB`** vs M9's `1.88 dB` gap (`21.33 → 23.21 dB`).
  2. **`Ultra` Floater Guard Check (`0006` 120 s):** Run targeted `d2m-train run` with `ultra` tier config (`1.2M` GS, `grow=0.0005`, `refine_every=100`, **`reset_every=3000` + `keep2`**, canonical exposure anchor ON) → `C:\d2m_cache\runs\m10_p5_ultra_0006_120s` *(only after `Quick 768` passes!)*; visually inspect `eval_comparison.jpg` + `kf=588` solar roof to verify **no `0.7 m` dark floater** and crisper buildings/cars than v1.
  3. **Live Browser E2E:** Start `d2m-api.exe serve` + `npm --prefix frontend run dev`, verify via browser subagent:
     - Home `/` loads with live GPU + RAM pill, `GET /api/tiers` active.
     - Open `LaunchJobModal` on `0005_D.OSV`: switch `Quick / 6 GB` → `Standard ★` → `Ultra Detail`, verify live ETA & RAM preflight updates, launch a **Fast Mock Run**, confirm `depth` & `blindspots` skip cleanly on WS stream.
     - Open live 6DOF viewer on a real `M9`/`M10` `single_lens` model, verify forward/reverse playback, `OFF`/`BAL`/`AGG` toggle, `0` console errors, `0` failed requests, and clean VRAM release on return to Home `/`.
- **VRAM / Runtime Budget:** `< 1,600 MB` (`Quick 768`), `< 3,000 MB` (`Ultra`); ~40 min combined GPU runs.
- **Verification Command:** Visual `read_file` check + browser host verification.

#### Sub-Phase `M10.P5.2` — Full L1–L5 Sweep, `M10_REPORT.md` & Closeout
- **Dependencies:** `M10.P5.1`.
- **Agenda:**
  1. Run full `pytest -q`, `scripts\check_env.ps1`, `cd frontend; npx tsc --noEmit; npm test -- --run; npm run build`, and `d2m.bench.compare` on new M10 runs.
  2. Write `docs/archive/milestones/M10_REPORT.md` using Template B from `docs/archive/MILESTONE_PLAYBOOK.md` (with exact measured numbers, visual review, `6 GB RTX` handoff checklist, and `M11` release notes).
  3. Update `docs/archive/ROADMAP.md` (`M10` → `PASS`, `M11` → `NEXT`), commit & push cleanly to `origin/devohad` (zero binaries/caches tracked).
- **Verification Command:** Clean `git status` + pushed commit on `origin/devohad`.

---

## 4. 5-Layer Testing & Verification Plan

| Layer | Test / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit & Component** | `pytest tests/unit/ tests/api/` + `cd frontend; npm test -- --run` | 100% pass (`~165+` backend tests, `~16+` frontend Vitest tests), `tsc --noEmit` & `vite build` clean |
| **L2 — Math & Geometry** | `tests/math/` + `test_m10_p1_exposure_anchor.py` | Exposure anchor keeps `mean(exp_a) ≈ I_3`, `mean(exp_b) ≈ 0`; pinhole probes orthonormal & NaN-free |
| **L3 — CUDA & VRAM** | `scripts\check_env.ps1` + 1 Hz `nvidia-smi` during `Quick 768` & `Ultra` | `OVERALL : PASS`; `Quick 768` **`< 1,600 MB`** VRAM; `Ultra` **`< 3,000 MB`** VRAM (hard cap `7,200 MB`); viewer VRAM released on unmount |
| **L4 — Real `.OSV` & Browser E2E** | `0005` `Quick 768` + `0006` `Ultra` + `m10_p3_bs_smoke_0005` + live Browser E2E | Clean end-to-end; NVMe fallback verified; `0` console errors & `0` failed network requests in live browser |
| **L5 — Baseline Regression (`e6` & `M9`)** | `python -m d2m.bench.compare` + A/B vs `M9` `0005`/`0006` v1 | Raw-vs-exp gap drops `>= 0.8 dB` on `0005`; `M5` causes `0.00 dB` regression; `Ultra` shows no solar-roof floater |

---

## 5. Quantitative & Functional Exit Gates (Pass/Fail Checklist)

- [ ] `GET /api/tiers` and additive `HealthResponse` fields live and backward-compatible with `docs/api/openapi.json`.
- [ ] `JobOrchestrator` (`worker.py`) launches `single_lens` + `drone_mask.npz` by default, skips unused `depth`, sizes `10`-crop caches properly, and auto-enables/cleans NVMe cache when RAM is low.
- [ ] Canonical exposure anchor reduces raw-vs-exp PSNR gap on `0005` by **`>= 0.8 dB`** without regressing exp-matched PSNR by `> 0.3 dB`.
- [ ] `Quick 768` completes on real `0005` 30 s with peak VRAM **`< 1,600 MB`** and runtime **`<= 10 min`**.
- [ ] `Ultra Detail` (`reset_every=3000` + `keep2`) visually improves buildings/cars/windows over `0006` v1 **without** spawning `v2`'s `0.7 m` dark solar-roof floater (peak VRAM **`< 3,000 MB`**).
- [ ] `d2m-blindspots refine --camera-mode single_lens` runs without `--depth`, never retrains from scratch, and enforces strict non-degrading revert (`skipped_low_holes` / `kept_base` / `accepted_repair`).
- [ ] `LaunchJobModal.tsx` renders 3 honest presets (`Quick / 6 GB`, `Standard ★`, `Ultra Detail`), auto-selects `recommended_tier`, shows live ETA & RAM/NVMe preflight.
- [ ] Live Browser E2E passes with **`0` console errors**, **`0` failed requests**, smooth `1080p` playback, and clean VRAM release on unmount.
- [ ] Full `pytest`, `vitest`, `tsc --noEmit`, `vite build`, and `check_env.ps1` all green.
- [ ] `docs/archive/milestones/M10_REPORT.md` published, `ROADMAP.md` updated, and cleanly pushed to `origin/devohad`.

---

## 6. End-of-Milestone Review Rubric & Re-Plan Triggers

### 5-Part Review Rubric (Recorded in `docs/archive/milestones/M10_REPORT.md`)
1. **API & Schema Compatibility Review:** Verify legacy `JobCreateRequest` payloads and OpenAPI `/docs` render cleanly with zero breaking field renames.
2. **Exposure & Visual Quality Review:** Inspect raw vs exp-matched PSNR gap, `0005` cars/signs, and `0006` `kf=588` solar roof side-by-side against `M9` `v1` and `v2`.
3. **`6 GB RTX` (`devenav`) Portability Review:** Confirm `Quick 768` `< 1,600 MB` VRAM and clean NVMe ring-buffer fallback + disk cleanup.
4. **Non-Degrading M5 Safety Review:** Verify M5 never overwrites a sharper M4 model and finishes in `< 90 s`.
5. **UI/UX Polish & Git Hygiene Review:** Clean Night Concrete + Safety-Yellow visual polish, accurate dynamic ETAs, zero committed binaries/caches.

### Stop & Re-Plan Triggers
- **If** canonical exposure anchoring reduces `exp_matched_psnr_db` by `> 0.5 dB` or causes color cast → **stop and re-plan** (switch from `3×3` affine to simpler per-lens scalar gain+bias or bilateral grid).
- **If** `Ultra` (`reset_every=3000` + `keep2`) still spawns the `0.7 m` roof floater on `0006` `kf=588` → **stop and re-plan** (`min_cam_clearance_m` tuning or opacity decay adjustment).
- **If** `Quick 768` exceeds `1,600 MB` peak VRAM or any verification fails twice → **stop and escalate immediately** per `docs/archive/MILESTONE_PLAYBOOK.md`.
- **If** browser E2E reveals API CORS/WS errors or VRAM leak on unmount → fix and re-verify before closing `M10`.
