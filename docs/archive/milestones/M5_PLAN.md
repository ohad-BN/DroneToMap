# M5 Plan — Two-Tier Blindspot & Off-Path Quality Engine

> **Status:** Approved / Ready for Execution  
> **Depends On:** M0 (`M0_REPORT.md`: **PASS**), M1 (`M1_REPORT.md`: **PASS**), M2 (`M2_REPORT.md`: **PASS**), M3 (`M3_REPORT.md`: **PASS**), M4 (`M4_REPORT.md`: **PASS**)  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Target VRAM Ceiling:** Tier 1: `+< 500 MB` over M4 (`~1.5 GB` total) | Tier 2: **`< 6,500 MB`** (hard project cap: **`7,200 MB`**)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/BLINDSPOTS_AND_TRAINING.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M4_REPORT.md`

### Verified Ground Truth from M4 (`M4_REPORT.md`)
* **Real `m1_slice_30s` Baseline (`C:\d2m_cache\runs\m4_slice_30s\`):**
  * `104` keyframes (`208` raw dual-fisheye images @ `768×768`), `188` train / `20` held-out eval views (`pos % 10 == 5`).
  * Held-out PSNR: **`22.5236 dB`** (`min = 18.92 dB`, `max = 24.68 dB`) | Held-out SSIM: **`0.69281`**.
  * Train PSNR: **`24.30 dB`** | Train loss: `0.4939 → 0.0757` | `opacity_resets_fired = 2`.
  * Exported Gaussians: **`579,394`** (`splat.ply`: `137.03 MB`, `scene.splat`: `17.68 MB`, `path.json`: `104` frames / `52.15 m`).
  * Runtime: **`274.37 s`** (`4m 34s`) training | **`449.80 s`** (`7m 30s`) M2+M3+M4 total (`8.537×` faster than legacy `e6` SfM alone; M3 pose `52.932×` faster).
  * Peak VRAM: **`1,034.88 MB`** (nearly `7×` below the `7,200 MB` ceiling!).
  * `render_fisheye(...)` in `src/d2m/gs/rasterizer.py` already executes `gsplat.rasterization(..., camera_model="fisheye", with_ut=False, packed=True, render_mode="RGB+ED")`, returning `(rgb [H,W,3], alpha [H,W], expected_depth [H,W], meta)` in a **single CUDA pass** — no extra render pass is required for depth regularization!
* **M3 Fixed ENU Inputs (`C:\d2m_cache\poses\m3_slice_30s\`):**
  * `C_enu_from_ned = [[0,1,0],[1,0,0],[0,0,-1]]` fix in `src/d2m/cli/pose_solve.py` raised landmarks `845 → 3,749`, lowered `mean_reproj_px` `0.8274 → 0.6589 px`, and improved temporal warp MAE `30.078 → 19.156` (`-10.922`).
* **M4.P6 Tightened Cap Guard (`src/d2m/gs/trainer.py`):**
  * `strategy.grow_grad2d`, `strategy.grow_scale3d`, and `strategy.grow_scale2d` are all suppressed when `N >= max_gaussians`.
* **Legacy Off-Path Benchmark to Beat:** `drone360` drops to **`~19 dB`** off-path (`1–4 m`) due to single-view floaters and unseen disocclusions surviving naive opacity pruning.
* **Shell / Environment Notes:** Windows **PowerShell 5.1** (use `;` + `$LASTEXITCODE`, never `&&`/`||`), ASCII venv `C:\d2m_cache\venv\Scripts\python.exe`, `Set-Location "DroneToMap(360MoreBetter)"`, always commit & push to `origin/devohad` after each phase.

---

## 1. Objective & Scope

Build the **Two-Tier Blindspot & Off-Path Quality Engine (`d2m-blindspots`)** that suppresses off-path floaters, sharpens periphery/sky/wall geometry, quantifies off-path degradation across distance bins (`0–1 m`, `1–2 m`, `2–4 m`, `4+ m`), and optionally repairs genuinely unseen blindspots **without ever running diffusion inside the 3DGS optimization loop**:

1. **Tier 1 — Always-On, Zero-Diffusion Geometric & Visibility Control:**
   * **`VisDom` Multi-View Visibility Filtering:** Count distinct training cameras observing each Gaussian inside `active_circle_mask(0.94)` (and frustum/depth bounds); prune floaters seen by `< K` views (default `K = 2`, configurable via `--min-views` with safe sky/far-background exemption).
   * **M2 Depth & Surface-Normal Smoothness Regularization:** Scale-invariant log-depth consistency against M2 `depth_m`, edge-aware surface-normal smoothness computed from `RGB+ED` `expected_depth` (weighted by `exp(-|∇I| / tau)` so sharp building edges & tree branches stay crisp!), and anisotropy scale regularization preventing needle/pancake ellipsoids.
   * **Optional Tiny `so3_exp` Pose Polish Hook:** Per-frame residual pose refinement (`pose_refine_lr`, default `0.0` so existing runs stay reproducible; tested in A/B).
   * **`C_enu_from_ned` Math Regression Guard:** Lock M3's `NED → ENU` frame fix with a permanent `tests/math/` test so it can never silently regress.
2. **Off-Path Virtual Probe & Blindspot Detector:**
   * Generate lateral, vertical, and diagonal virtual off-path camera probes (`0.5 m`, `1.5 m`, `2.5 m`, `4.0 m` perpendicular to the drone's path in `path.json`), render `(rgb, alpha, expected_depth)`, compute hole/uncertainty masks (`alpha < alpha_thresh` or isolated depth discontinuity), rank worst views, and emit **`offpath_probes.jpg`** + **`offpath_metrics.json`**.
   * Measure distance-binned real-pixel off-path fidelity (evaluating held-out views by distance to nearest training camera, plus an optional masked-neighborhood / hole-coverage proxy when no real off-path ground truth exists at `2–4 m`).
3. **Tier 2 — Optional Decoupled `Render → Repair → Retrain` (`--repair-blindspots`):**
   * Strictly VRAM-isolated 3-stage lifecycle (never co-load 3DGS optimizer state + enhancer weights!):
     1. **Render** top-`M` worst off-path virtual views + binary hole/low-alpha masks to disk/CPU; **unload GPU state & `release_cuda_cache()`**.
     2. **Repair** 1 image at a time (`batch_size=1`, `fp16` where neural) using a pluggable `RepairBackend`:
        * `telea_depth` (**default offline zero-download backend**): OpenCV `INPAINT_TELEA` / depth-aware bilateral hole filling strictly on masked regions.
        * `difix` (**optional frozen `fp16` neural enhancer**, e.g., `nvidia/difix_ref` / HuggingFace Diffusers if installed & cached): single-step artifact repair, graceful fallback notice if weights/deps unavailable (no crash!).
        **Unload enhancer weights & `release_cuda_cache()`.**
     3. **Retrain** loaded 3DGS model for a short low-weight fine-tuning pass (`~300–600` iters, low weight `lambda_repair = 0.1–0.25` strictly on repaired blindspot views interleaved with full-weight real training views so observed on-path geometry is NEVER corrupted!).
4. **3-Way A/B Benchmark:** Compare `(M4 base)` vs `(M4 + Tier 1)` vs `(M4 + Tier 1 + Tier 2)` on `m1_slice_30s` and emit `m5_benchmark.json` + `m5_ab_report.json` + visual side-by-side grids.

### Out of Scope (Deferred to Later Milestones)
* CUDA foveated ("tunnel vision") renderer & 60–120+ FPS viewer benchmarks (**M6**).
* FastAPI backend orchestrator & WebSocket/SSE telemetry (**M7**).
* React / TypeScript 6DOF web dashboard & follow-camera viewer (**M8**).
* **Training any neural network from scratch** or **running diffusion inside every 3DGS training step** (explicitly forbidden!).

---

## 2. Interface Contracts & Artifacts

| Artifact / CLI | Producer | Consumer | Path / Schema |
|---|---|---|---|
| `src/d2m/blindspots/__init__.py` | M5.P1.1 | M5, M7 | Package exports |
| `src/d2m/blindspots/visdom.py` | M5.P1.1 | M5.P2, M5.P5 | `VisDomReport`, `compute_gaussian_visibility(...)`, `prune_visdom_floaters(...)` |
| `src/d2m/blindspots/regularizers.py` | M5.P2.1 | M5.P2.2, M4 trainer | `masked_depth_loss`, `depth_to_normals_fisheye`, `edge_aware_normal_smoothness_loss`, `anisotropy_scale_loss` |
| `src/d2m/gs/trainer.py` (extended) | M5.P2.2 | M5.P5, M7 | Backward-compatible `TrainConfig` flags: `lambda_depth`, `lambda_normal`, `lambda_aniso`, `visdom_min_views`, `visdom_prune_at_frac`, `pose_refine_lr` |
| `src/d2m/blindspots/probes.py` | M5.P3.1–P3.2 | M5.P4, M5.P5, M8 | `OffPathProbe`, `generate_offpath_probes`, `detect_blindspots`, `evaluate_offpath_distance_bins`, writes `offpath_probes.jpg` & `offpath_metrics.json` |
| `src/d2m/blindspots/repair.py` | M5.P4.1–P4.2 | M5.P5, M7 | `RepairBackend`, `TeleaDepthRepairBackend`, `DifixRepairBackend`, `run_decoupled_tier2_repair`, writes `tier2_repair_grid.jpg` |
| `src/d2m/cli/blindspots.py` | M5.P5.1 | Users, M7 worker | `d2m-blindspots scan` & `d2m-blindspots refine` (registered in `pyproject.toml`) |
| `m5_benchmark.json` | M5.P5.2 | M5.P6, `bench.compare` | Canonical `BenchmarkRecord` populating `stage_times.blindspots_s` & `quality.psnr_offpath_1_4m_db` |
| `m5_ab_report.json` | M5.P5.2 | M5.P6, `M5_REPORT.md` | Exact 3-way A/B metrics (`m4_base`, `tier1`, `tier1_tier2`), Gaussian counts, hole %, on-path & off-path deltas, VRAM peaks |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M5.P1 — `VisDom` Multi-View Visibility Pruner & `NED→ENU` Regression Guard

#### Sub-Phase M5.P1.1 — `VisDom` Visibility Accumulator & Floater Pruning
* **Agenda:**
  1. `[NEW]` `src/d2m/blindspots/__init__.py`.
  2. `[NEW]` `src/d2m/blindspots/visdom.py`:
     * `VisDomReport` dataclass (`total_before`, `kept`, `pruned_low_vis`, `pruned_sky_floater`, `min_views`, `view_count_histogram`, `elapsed_s`).
     * `compute_gaussian_visibility(means, cameras, train_views, *, active_mask_frac=0.94, min_depth_m=0.4, max_depth_m=80.0, device="cuda:0") -> torch.Tensor`:
       * Projects `means [N, 3]` into each training `(kf_pos, lens_id)` view using Kannala-Brandt `project_kb` (`d2m.pose.rig`) and accumulates integer `vis_count [N]` (distinct training views where a Gaussian projects inside `active_circle_mask(0.94)` with `z_c > 0` and `min_depth_m <= r <= max_depth_m`).
       * Optionally uses chunking (`chunk_size=100_000`) so peak VRAM overhead stays **`< 200 MB`** even for `600k` Gaussians!
     * `prune_visdom_floaters(model_or_arrays, vis_count, *, min_views=2, max_dist_from_path_m=55.0, path_centers=None, sky_protect_min_z_m=None) -> tuple[keep_mask, VisDomReport]`:
       * Flags Gaussians with `vis_count < min_views` as uncorroborated single-view floaters.
       * Flags extreme outlier Gaussians beyond `max_dist_from_path_m` with low opacity/visibility as runaway sky/far floaters (while optionally sparing genuinely multi-view observed distant skyline Gaussians where `vis_count >= 5`).
     * `load_ply_to_gaussian_model(ply_path, device="cuda:0") -> GaussianModel`:
       * Exact binary little-endian `.ply` loader mirroring `src/d2m/gs/export.py` (channel-major `f_rest` transpose back to `[N, K_rest, 3]`, validates finite values & SH degree) — reused by M5.P3, M5.P4, and M5.P5 CLI!
* **VRAM / Runtime Budget:** `< 200 MB` VRAM; `< 5 s` on `600k` GS × `188` views on RTX 4070.

#### Sub-Phase M5.P1.2 — `C_enu_from_ned` Math Guard & `VisDom` Unit Tests
* **Agenda:**
  1. `[NEW]` `tests/math/test_ned_to_enu_frame.py`:
     * Verifies `C_enu_from_ned = [[0,1,0],[1,0,0],[0,0,-1]]` satisfies `det == +1`, `C @ C.T == I`, `C @ C == I`, and maps a synthetic drone flying `+North` / `+East` / `+Up` with matching `R_ned_from_body` so camera translation direction matches `< 1e-6 deg` (regression guard for the bug caught in M4.P5!).
  2. `[NEW]` `tests/unit/test_visdom_and_reg.py`:
     * Tests `compute_gaussian_visibility` on synthetic points observed by `0`, `1`, `2`, and `4` cameras (`min_views=2` prunes `0` and `1`, keeps `2` and `4`).
     * Tests `load_ply_to_gaussian_model` exact round-trip against `export_ply` (positions, log-scales, logit-opacities, quats, `sh0`, `shN`).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_ned_to_enu_frame.py tests\unit\test_visdom_and_reg.py -v
  ```

---

### Phase M5.P2 — Depth, Edge-Aware Normal & Anisotropy Regularizers + Tier-1 Trainer Integration

#### Sub-Phase M5.P2.1 — Geometric Regularizers (`src/d2m/blindspots/regularizers.py`)
* **Agenda:**
  1. `[NEW]` `src/d2m/blindspots/regularizers.py`:
     * `masked_depth_loss(pred_depth, gt_depth_m, mask, *, alpha_mask=None, min_depth_m=0.4, max_depth_m=60.0) -> torch.Tensor`:
       * Scale-and-shift-safe **Huber / L1 loss in log-depth space** (`|log(d_pred) - log(d_gt)|` centered by per-frame valid median offset so global M2 depth bias never pulls 3D geometry off-plane!). Evaluated strictly inside `mask & (alpha > 0.5)` and valid depth range.
     * `depth_to_normals_fisheye(depth_map, K, radial_coeffs=None) -> torch.Tensor`:
       * Computes `[H, W, 3]` unit surface normals from 3D back-projected neighbor rays (`dx_p × dy_p`), normalized safely with epsilon clamping.
     * `edge_aware_normal_smoothness_loss(pred_normals, gt_rgb, mask, *, edge_sigma=0.08) -> torch.Tensor`:
       * Penalizes `1 - cos(n_i, n_j)` on horizontal/vertical neighbors weighted by `exp(-|I_i - I_j|_1 / edge_sigma)` so flat parking-lot pavement & walls stay smooth while sharp building corners/windows/trees stay crisp!
     * `anisotropy_scale_loss(scales_lin, *, max_ratio=10.0) -> torch.Tensor`:
       * `F.relu(s_max / (s_min + 1e-6) - max_ratio).mean()` — stops needle/spike Gaussians from poking into off-path views!
  2. `[NEW]` `tests/math/test_depth_normal_reg.py`:
     * Synthetic noisy plane test verifying `edge_aware_normal_smoothness_loss` drops surface roughness without shifting mean plane depth offset.
     * Verifies `masked_depth_loss` is `0.0` when `pred_depth == gt_depth` (and invariant to a constant multiplicative factor), and finite autograd through all 3 losses.
* **VRAM / Runtime Budget:** `< 150 MB` VRAM overhead.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_depth_normal_reg.py -v
  ```

#### Sub-Phase M5.P2.2 — Tier-1 Integration into `TemporalFisheyeGSTrainer`
* **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/trainer.py`:
     * Add backward-compatible fields to `TrainConfig` (defaulting to `0.0` / disabled unless requested so existing callers stay unchanged, plus a convenience preset `TrainConfig.tier1_defaults()`):
       * `lambda_depth: float = 0.0` (Tier 1 preset: `0.03`)
       * `lambda_normal: float = 0.0` (Tier 1 preset: `0.015`)
       * `lambda_aniso: float = 0.0` (Tier 1 preset: `0.002`)
       * `visdom_min_views: int = 0` (Tier 1 preset: `2`)
       * `visdom_prune_at_frac: float = 0.5` (run `VisDom` visibility audit + floater opacity drop once mid-Stage-2 right before a refinement step, and once post-Stage-2 audit)
       * `pose_refine_lr: float = 0.0` (optional tiny `so3_exp` pose polish delta hook; disabled by default)
     * When `lambda_depth > 0`, pass `need_depth=True` in Stage 2 `dataset.get_view(...)` (remember `self._depth_cache` already exists in `StreamingFisheyeDataset`; bump `_max_depth_cache_items` to `256` only when `lambda_depth > 0` or stream cleanly without stalling CPU!).
     * Add `visdom_pruned_count: int = 0` to `TrainResult`.
     * Ensure `DefaultStrategy` Adam state stays 100% consistent when `VisDom` prunes mid-training: zero `params["opacities"].data[prune_mask] = -10.0` right before a refinement step (same proven pattern as flight-corridor clearance pruning in M4.P5!).
* **VRAM / Runtime Budget:** `+< 500 MB` over M4 (`~1.5 GB` total on RTX 4070).
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\cuda\test_gs_trainer_vram.py -v
  ```

---

### Phase M5.P3 — Off-Path Virtual Probe Suite & Blindspot Detector

#### Sub-Phase M5.P3.1 — Virtual Off-Path Probe Generator & Hole Detector
* **Agenda:**
  1. `[NEW]` `src/d2m/blindspots/probes.py`:
     * `@dataclass class OffPathProbe`: `probe_id`, `kf_pos`, `frame_idx`, `lens_id`, `offset_m`, `offset_vec_w`, `bin_label` (`"0-1m"`, `"1-2m"`, `"2-4m"`, `"4+m"`), `viewmat [1,4,4]`, `K [1,3,3]`, `radial [1,4]`.
     * `generate_offpath_probes(cameras, kf_positions, *, offsets_m=(0.75, 1.5, 2.5, 4.0), max_probes=24) -> list[OffPathProbe]`:
       * Computes local flight-tangent right/up axes from consecutive camera centers in `cameras.w2c_bot`, places lateral (`±right`), upward (`+up`), and diagonal probes per sampled keyframe across both `front` and `rear` lenses.
     * `detect_blindspots(model, probes, width, height, active_mask, *, alpha_hole_thresh=0.6, depth_jump_ratio=0.35, out_grid_path=None, device="cuda:0") -> dict[str, Any]`:
       * Renders `(rgb, alpha, expected_depth)` for every probe under `torch.no_grad()`.
       * Defines `hole_mask = active_mask & (alpha < alpha_hole_thresh)` and `edge_artifact_mask = active_mask & (grad_log_depth > depth_jump_ratio) & (alpha < 0.9)`.
       * Scores each probe by `hole_fraction`, `mean_alpha`, `depth_discont_fraction`, and combined `blindspot_score`.
       * Groups stats by distance bin (`0-1m`, `1-2m`, `2-4m`, `4+m`).
       * Writes **`offpath_probes.jpg`** (top worst probes showing `RENDERED | ALPHA/HOLE OVERLAY (red = blindspot)`) and returns structured metrics dict.

#### Sub-Phase M5.P3.2 — Real-Pixel Distance-Binned Off-Path Evaluator
* **Agenda:**
  1. In `src/d2m/blindspots/probes.py`, add `evaluate_offpath_distance_bins(model, dataset, *, extra_dist_offsets=None, device="cuda:0") -> dict[str, Any]`:
     * For every real held-out view in `dataset.eval_views`, computes exact Euclidean distance `[m]` to the nearest training camera center (`w2c_bot`).
     * Bins held-out PSNR/SSIM into `0-1m`, `1-2m`, `2-4m`, `4+m` (reporting `null` cleanly for unpopulated bins rather than fabricating numbers!).
     * Also computes **reprojected off-path consistency** (optional bonus metric): warps real nearest held-out view into `1.5 m` probe using M2 depth and reports consistency PSNR where unoccluded — gives an honest real-pixel **`psnr_offpath_1_4m_db`** proxy alongside virtual `hole_fraction`!
  2. `[NEW]` `tests/unit/test_blindspot_probes.py`:
     * Tests probe offset magnitudes/bins, synthetic wall-with-hole detection (`hole_fraction` accurately flags masked missing patch), and `offpath_probes.jpg` layout.
* **VRAM / Runtime Budget:** `< 400 MB` VRAM; `< 5 s` for 24 probes.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_blindspot_probes.py -v
  ```

---

### Phase M5.P4 — Optional Tier-2 Decoupled `Render → Repair → Retrain` Engine

#### Sub-Phase M5.P4.1 — Pluggable `RepairBackend` (`telea_depth` + Optional Frozen `fp16` `difix`)
* **Agenda:**
  1. `[NEW]` `src/d2m/blindspots/repair.py`:
     * `class RepairBackend(Protocol)`: `name: str`, `load() -> None`, `repair(rgb_u8, hole_mask, depth_m=None) -> np.ndarray`, `unload() -> None`.
     * `TeleaDepthRepairBackend` (**zero-download, offline, CPU/tiny-RAM default**):
       * Smoothly inpaints ONLY dilated `hole_mask` pixels using `cv2.inpaint(..., inpaintRadius=5, flags=cv2.INPAINT_TELEA)` followed by masked bilateral blending across the seam (`sigmaColor=35, sigmaSpace=7`) so observed pixels outside `hole_mask` remain bit-identical!
     * `DifixRepairBackend` (**optional frozen `fp16` single-step enhancer, `batch_size=1`**):
       * Dynamically imports `diffusers` / checks local HF cache (`C:\d2m_cache\hf_cache`) for single-step `Difix` (`nvidia/difix_ref` or configurable `--difix-model-id`).
       * Loads strictly in `torch.float16` with `enable_attention_slicing()` / CPU offload safeguards, processes **1 image at a time**, and explicitly deletes model + `release_cuda_cache()` in `unload()`.
       * **Never crashes silently:** if `diffusers` or cached weights are missing, raises a clear `RuntimeError` with install command, and CLI `--repair-backend auto` gracefully selects `difix` if available else `telea_depth` (logging exact backend used!).

#### Sub-Phase M5.P4.2 — VRAM-Isolated Decoupled 3-Step Repair Loop
* **Agenda:**
  1. In `src/d2m/blindspots/repair.py`, add `run_decoupled_tier2_repair(...)`:
     * **Stage A (Render):** Load `GaussianModel` on CUDA, render top-`max_repair_views` worst off-path probes (`hole_fraction >= min_hole_frac`), save `(probe, pred_rgb_u8, hole_mask, pred_depth)` to CPU memory/temp dir, **delete GPU model & optimizer + call `release_cuda_cache()`** (assert/log VRAM drops near `0 MB` before Stage B!).
     * **Stage B (Repair):** Wrap in `VRAMTracker(limit_mb=vram_limit_mb, enforce=True, label="tier2_repair")`: `backend.load()` → repair 1 view at a time → `backend.unload()` + `release_cuda_cache()`. Save **`tier2_repair_grid.jpg`** (`BEFORE | HOLE MASK (red) | REPAIRED` rows).
     * **Stage C (Short Low-Weight Retrain):** Reload `GaussianModel` + lightweight Adam optimizers onto CUDA, run `retrain_iters` (default `400`) interleaving:
       * `80%` real training views (`weight = 1.0`, masked `L1+SSIM`, prevents corrupting on-path geometry!)
       * `20%` repaired off-path views (`weight = repair_loss_weight`, default `0.15`, **loss weighted onto `hole_mask` + soft seam ring** so real observed regions are never overwritten!).
       * Sync model, assert finite values, release cache, return `Tier2RepairResult` (exact backend used, views repaired, VRAM peaks per sub-stage A/B/C, timings, before/after hole fraction).
  2. `[NEW]` `tests/cuda/test_blindspot_tier1_tier2_vram.py`:
     * L3 CUDA test: creates a synthetic scene with a deliberate unseen hole, runs Tier-1 trainer (`lambda_depth=0.03, lambda_normal=0.015, visdom_min_views=2`), then runs decoupled Tier-2 `TeleaDepthRepairBackend` repair (`retrain_iters=60`), asserting:
       * Stage A → Stage B → Stage C VRAM handoff succeeds with **`peak_vram_mb < 5,500 MB`** (hard `< 7,200 MB`).
       * `tier2_repair_grid.jpg` written and valid.
       * Repaired view hole fraction decreases (or mean alpha rises) without NaN/Inf.
       * On-path synthetic PSNR drop `< 0.5 dB`.
* **VRAM / Runtime Budget:** Stage A `< 1.2 GB`, Stage B (`telea_depth`: `0 MB`; `difix fp16`: `< 6,500 MB`), Stage C `< 2.0 GB`.
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\cuda\test_blindspot_tier1_tier2_vram.py -v
  ```

---

### Phase M5.P5 — Standalone `d2m-blindspots` CLI & Real `m1_slice_30s` 3-Way A/B Run

#### Sub-Phase M5.P5.1 — CLI Entrypoint & Editable Reinstall
* **Agenda:**
  1. `[MODIFY]` `pyproject.toml`: add `d2m-blindspots = "d2m.cli.blindspots:main"` under `[project.scripts]`.
  2. `[NEW]` `src/d2m/cli/blindspots.py`:
     * **`d2m-blindspots scan`** `<manifest> --depth <depth_manifest> --poses <poses.json> --ply <splat.ply> --out <dir>`
       * Loads `splat.ply`, runs `VisDom` visibility audit (non-destructive stats), generates off-path probes, writes `offpath_probes.jpg` and `offpath_metrics.json`.
     * **`d2m-blindspots refine`** `<manifest> --depth <depth_manifest> --poses <poses.json> --out <dir> [--base-run <m4_dir>] [--iters 9000] [--work-res 768] [--max-gaussians 350000] [--min-views 2] [--lambda-depth 0.03] [--lambda-normal 0.015] [--lambda-aniso 0.002] [--repair-blindspots] [--repair-backend auto|telea_depth|difix] [--retrain-iters 400] [--vram-limit-mb 7200]`
       * Runs Tier-1 training (`M4 + Tier 1`), evaluates held-out on-path PSNR/SSIM + off-path probes/bins, optionally runs decoupled Tier-2 (`--repair-blindspots`), exports `splat.ply`, `scene.splat`, `path.json`, `eval_comparison.jpg`, `offpath_probes.jpg`, `tier2_repair_grid.jpg`, **`m5_benchmark.json`** (canonical `BenchmarkRecord`), and **`m5_ab_report.json`** (3-way comparison against `--base-run`).
  3. Reinstall editable `d2m` (`pip install -e . --no-build-isolation --no-deps`) and verify `d2m-blindspots.exe --help`.

#### Sub-Phase M5.P5.2 — Real `m1_slice_30s` 3-Way A/B Benchmark (`C:\d2m_cache\runs\m5_slice_30s`)
* **Agenda:**
  1. First run `d2m-blindspots scan` on existing `C:\d2m_cache\runs\m4_slice_30s\splat.ply` to capture the exact **`M4 base` off-path baseline** (`offpath_metrics.json`, `offpath_probes.jpg`, `VisDom` low-view floater count!).
  2. Run `d2m-blindspots refine` **with `--repair-blindspots --repair-backend auto`** against `--base-run C:\d2m_cache\runs\m4_slice_30s` writing into `C:\d2m_cache\runs\m5_slice_30s` (with `--max-gaussians 350000` so results stay fast and compact!).
  3. Compare exact metrics across all 3 arms:
     * Arm A: `M4 base` (`22.5236 dB` / `0.69281` SSIM / `579,394` GS)
     * Arm B: `M4 + Tier 1` (`VisDom` + log-depth + edge-aware normal + anisotropy)
     * Arm C: `M4 + Tier 1 + Tier 2` (decoupled `Render → Repair → Retrain`)
* **Verification Command:**
  ```powershell
  Set-Location "DroneToMap(360MoreBetter)"; & "C:\d2m_cache\venv\Scripts\d2m-blindspots.exe" refine "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --depth "C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json" --poses "C:\d2m_cache\poses\m3_slice_30s\poses.json" --base-run "C:\d2m_cache\runs\m4_slice_30s" --out "C:\d2m_cache\runs\m5_slice_30s" --repair-blindspots --repair-backend auto
  ```

---

### Phase M5.P6 — Review Level, Full 5-Layer Verification & M6 Handoff Closeout

* **Agenda:**
  1. `[NEW]` `tests/integration/test_blindspots_real.py` verifying all outputs in `C:\d2m_cache\runs\m5_slice_30s` (`m5_benchmark.json`, `m5_ab_report.json`, `offpath_metrics.json`, `offpath_probes.jpg`, `tier2_repair_grid.jpg`, `eval_comparison.jpg`, `splat.ply`, `scene.splat`, `path.json`), finite metrics, VRAM `< 7,200 MB`, and `tier1.visdom_pruned_count >= 0`.
  2. Run full M0–M5 `pytest -v`, `d2m.bench.compare` vs `e6`, and `scripts\check_env.ps1`.
  3. **Visually inspect** `eval_comparison.jpg`, `offpath_probes.jpg`, and `tier2_repair_grid.jpg` via `read_file`!
  4. Write **`docs/archive/milestones/M5_REPORT.md`** with exact 3-way A/B table, honest notes, and handoff paths for **M6 (CUDA Foveated "Tunnel Vision" Renderer)**; update `README.md`; commit & push to `origin/devohad`.

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit** | `pytest tests/unit/test_visdom_and_reg.py tests/unit/test_blindspot_probes.py -v` | `VisDom` view counts & pruning mask, `.ply` loader exact round-trip, off-path probe geometry & hole detector | **100% pass** (plus all 80 M0–M4 tests green!) |
| **L2 — Math / Geom** | `pytest tests/math/test_ned_to_enu_frame.py tests/math/test_depth_normal_reg.py -v` | `C_enu_from_ned` `SO(3)` invariant + zero translation error; scale-invariant log-depth loss; planar normal smoothness lowers roughness without offset drift; finite autograd | Exact invariants & finite grads |
| **L3 — CUDA & VRAM** | `pytest tests/cuda/test_blindspot_tier1_tier2_vram.py -v` | Tier 1 adds `< 500 MB`; Tier 2 unloads between Stage A/B/C, peaks `< 5,500 MB` (hard `< 7,200 MB`), zero NaN/Inf | Exit `0`, `< 5,500 MB` |
| **L4 — Real `.OSV` A/B** | `d2m-blindspots refine` + `tests/integration/test_blindspots_real.py` | 3-way real A/B (`M4 base` vs `Tier 1` vs `Tier 1 + Tier 2`) on `m1_slice_30s`; valid exports, `offpath_probes.jpg`, `tier2_repair_grid.jpg`, `m5_ab_report.json` | Exit `0`, coherent visual improvement |
| **L5 — Baseline Regression** | `d2m.bench.compare m5_benchmark.json --baseline e6 --markdown` + full `pytest -v` + `check_env.ps1` | Zero regression on M0–M4, `OVERALL : PASS`, on-path PSNR preserved (`drop < 0.2 dB` vs M4) | All tests green, `OVERALL : PASS` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
1. `& "C:\d2m_cache\venv\Scripts\d2m-blindspots.exe" refine "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --depth "C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json" --poses "C:\d2m_cache\poses\m3_slice_30s\poses.json" --base-run "C:\d2m_cache\runs\m4_slice_30s" --out "C:\d2m_cache\runs\m5_slice_30s" --repair-blindspots --repair-backend auto`
2. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v` (all M0–M5 tests green)
3. `& "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.compare "C:\d2m_cache\runs\m5_slice_30s\m5_benchmark.json" --baseline e6 --markdown`
4. `scripts\check_env.ps1` (`OVERALL : PASS`)

### Tier 2 — Agent Self-Review Checklist
- [ ] **Zero diffusion inside the 3DGS optimization loop** (Tier 2 is strictly decoupled Render → Unload → Repair → Unload → Retrain).
- [ ] **`C_enu_from_ned` math regression test** passing under `tests/math/`.
- [ ] **`VisDom` visibility audit** logs exact pruned counts (`low_vis`, `sky_floater`) and histogram.
- [ ] **Exact 3-way A/B table** (`M4 base` vs `Tier 1` vs `Tier 1 + Tier 2`) computed on the identical `m1_slice_30s` split.
- [ ] **Peak VRAM strictly `< 7,200 MB`** across all stages (Tier 1 `+< 500 MB` over M4).
- [ ] **Visual inspection** performed via `read_file` on `eval_comparison.jpg`, `offpath_probes.jpg`, and `tier2_repair_grid.jpg`.
- [ ] **All exported files valid:** `splat.ply`, `scene.splat`, `path.json`, `m5_benchmark.json`, `m5_ab_report.json`.

### Tier 3 — Human / Lead Approval Gate (Before Starting M6)
Present `docs/archive/milestones/M5_REPORT.md` + `offpath_probes.jpg` + `tier2_repair_grid.jpg` + `eval_comparison.jpg` to the user and confirm:
1. Off-path blindspot / floater reduction is visually convincing without blurring buildings/cars/trees.
2. On-path PSNR is preserved (`drop < 0.2 dB` vs M4's `22.52 dB`, ideally improved!) within `< 7,200 MB` VRAM.
3. Explicit green light to plan **M6 (CUDA Foveated "Tunnel Vision" Renderer & Real-Time Engine)**.

---

## 6. Agent Execution Instructions

1. **Execute strictly in phase order:** `M5.P1 → M5.P2 → M5.P3 → M5.P4 → M5.P5 → M5.P6`.
2. **Commit & push to `origin/devohad` after every completed & verified phase.**
3. **Never co-load heavy models in VRAM:** assert/log `release_cuda_cache()` between Stage A (Render), Stage B (Repair), and Stage C (Retrain).
4. **Keep lesser-RTX compatibility (`devenav`, 4–6 GB VRAM):** respect `--work-res`, `--max-gaussians`, `--vram-limit-mb`, and keep `telea_depth` zero-download offline backend working cleanly without `diffusers`.
5. **Maintain honest reporting:** copy every PSNR/SSIM/hole%/VRAM/time metric verbatim from tool outputs; if `difix` is unavailable on disk, report clearly that Tier 2 ran with `telea_depth` (never claim `difix` ran when it didn't!).
6. **STOP & ESCALATE** if any verification fails twice, peak VRAM exceeds `7,200 MB`, or Tier 1 drops held-out on-path PSNR by `> 0.5 dB`.

---

## 7. Quantitative Exit Gates (Pass / Fail Checklist)

- [ ] `C_enu_from_ned` math regression test + `VisDom` / depth-normal / probe unit & math tests pass.
- [ ] Tier 1 (`VisDom` + depth/normal/aniso reg) reduces low-visibility floater count and adds **`< 500 MB`** VRAM overhead over M4.
- [ ] Tier 1 preserves or improves on-path PSNR vs M4 (`drop < 0.2 dB`, target `>= 22.3 dB` on `m1_slice_30s`) while reducing off-path `hole_fraction` / improving off-path consistency PSNR.
- [ ] Tier 2 decoupled repair loop completes cleanly with explicit VRAM unload between stages and **`peak_vram_mb < 7,200 MB`** (no corruption of observed on-path geometry).
- [ ] `m5_benchmark.json`, `m5_ab_report.json`, `offpath_metrics.json`, `offpath_probes.jpg`, `tier2_repair_grid.jpg`, `eval_comparison.jpg`, `splat.ply`, `scene.splat`, `path.json` all written and valid.
- [ ] All M0–M5 tests pass (`pytest -v` green, `check_env.ps1` `OVERALL : PASS`).
- [ ] `docs/archive/milestones/M5_REPORT.md` written with handoff notes for M6.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| Depth or normal smoothness regularizer over-smooths textures (`on-path PSNR` drops `> 0.2 dB` vs M4) | Halve `lambda_depth` / `lambda_normal` (e.g., `0.01 / 0.005`), sharpen `edge_sigma` (`0.08 → 0.04`), and re-run A/B before advancing. |
| `VisDom` over-prunes valid distant skyline/building Gaussians | Lower `min_views` from `2` to `1` for far points (`> 25 m`) or exempt high-opacity (`> 0.8`) Gaussians. |
| `difix` weights unavailable or OOMs on `8 GB` RTX 4070 | Fall back cleanly to `TeleaDepthRepairBackend` (`--repair-backend telea_depth`), log exact fallback in `m5_ab_report.json` & `M5_REPORT.md`, and keep `difix` strictly opt-in. |
| Tier-2 fine-tuning degrades observed on-path PSNR (`> 0.3 dB` drop) | Reduce `repair_loss_weight` (`0.15 → 0.05`), lower `retrain_iters` (`400 → 200`), and mask loss strictly inside `hole_mask`. |
| `d2m-blindspots refine` exceeds `7,200 MB` VRAM | Lower `--max-gaussians` (e.g., `300,000 → 250,000`), ensure `need_depth` doesn't pin float32 arrays on GPU, and call `release_cuda_cache()` between stages. |
