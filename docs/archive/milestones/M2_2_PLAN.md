# M2.2 Plan — Spatial 3D Bilateral Grid & Differentiable Directional Skybox

> **Status:** `Draft — Awaiting Approval`  
> **Depends On:** `M2.1` ([M2_1_REPORT.md](M2_1_REPORT.md) status: `PASS WITH HONEST CAVEATS`, committed `641f74d` on `devohad`)  
> **Master Roadmap:** [V2_ROADMAP.md](V2_ROADMAP.md)  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Branch:** `devohad` (base commit `641f74d`)  
> **Target VRAM Ceiling:** **`<= 6,500 MB`** (hard project cap: **`7,200 MB`**)  
> **Portability Target:** `6 GB RTX` (`devenav`) safe via compact grid shapes & `appearance_mode` flag

---

## 1. Objective & Scope

Close the biggest remaining visual gap between `V2 M2.1` (`22.21 raw / 24.15 exp dB`, `SSIM 0.744 / 0.752`) and `spirula-studio` SOTA (`SSIM 0.922–0.954`) using **100% original Python + PyTorch + CUDA (`gsplat 1.5.3`)** modules (zero `GPLv3` code copied):

1. **Why `M2.1` stalled at `24.15 dB exp / 0.752 SSIM`:**
   - **No skybox:** `render_fisheye` composites over black `(0,0,0)`, forcing foreground Gaussians to paint the sky on `top_up` / `top_h*` crops — wasting capacity and blurring backlit pine needles / palm fronds (`kf=2795 top_up`: `14.80 dB`).
   - **Global-only affine exposure (`3×4` per lens):** Cannot correct *within-frame* shadow-to-sky dynamic range, lens vignetting, or indoor↔outdoor doorway contrast (especially severe on `0008`).
   - **Heavy post-prune drop:** `Q4 Prune` removed `~50%` of Gaussians (`1.50M → 747k`), partly because faint sky splats competed with solid geometry.

- **In Scope (`M2.2`):**
  1. Clean-room **`DirectionalSkybox`** module (`src/d2m/gs/skybox.py`): differentiable 6-face ENU cubemap skybox with world-ray lookup for `pinhole` and `fisheye`, edge-aware smoothness TV loss, and `.npz`/`.png` export (`M2.2.P1`).
  2. Clean-room **`BilateralGridAppearance`** module (`src/d2m/gs/bilagrid.py`): per-view 3D bilateral affine grid (`W×H×D`, default `16×16×8` for `<= 1,000` views / `8×8×6` auto-budget for `single_lens` `3,000+` crops) with native CUDA trilinear `F.grid_sample`, detached luminance guidance, total variation (TV) smoothness, and global identity anchor (`M2.2.P2`).
  3. Clean trainer, polish, eval & CLI integration (`src/d2m/gs/trainer.py`, `src/d2m/gs/eval.py`, `src/d2m/cli/train_gs.py`) ensuring **backward compatibility** with `V1` (`appearance_mode="affine"`, `skybox_enabled=False` when flags omitted), **polish-stage parity** (frozen `skybox` + `bilagrid` passed into `polish_model` so post-prune polish never paints sky back onto black!), and **honest held-out eval** (`bilagrid` never fitted to GT!) (`M2.2.P3`).
  4. Full 5-layer tests + real `0006` `0–120 s` A/B benchmark vs `M2.1` (`22.21 / 24.15 dB`), `V1 m10` (`21.45 / 23.52 dB`), and `Spirula SOTA` — **plus** quick indoor↔outdoor contrast verification slice on `0008` (`M2.2.P4`–`M2.2.P5`).
- **Out of Scope (deferred to `M2.3`–`M2.4`):**
  - Loop-safe multi-pass chunked `MCMC` merge (`M12` hotfix integration) & full `356.7 s` `0006` / `405.6 s` `0008` → **`M2.3`**.
  - Studio UI v2 preset wiring, WebGL skybox shader loading, `6 GB` tier defaults & 4-way final paper report → **`M2.4`**.
  - Any `GPLv3` code copied from `../spirula-studio/`.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| `DirectionalSkybox` (`nn.Module`) | `src/d2m/gs/skybox.py` | `trainer.py`, `eval.py`, `train_gs.py` | 6-face ENU cubemap `[6, 3, S, S]` (default `S=64`, logit-RGB → `sigmoid`), `sample_rays(dirs_w)`, `ray_dirs_world(viewmat, K, H, W, camera_model, radial)`, `tv_loss()`, `save_npz()` / `load_npz()` |
| `BilateralGridAppearance` (`nn.Module`) | `src/d2m/gs/bilagrid.py` | `trainer.py`, `train_gs.py` | `grids [N_keys, 12, D, H_g, W_g]` initialized to exact identity `3×4`; `apply(rgb, key_idx)` via `F.grid_sample(..., align_corners=False)`; `tv_loss(key_idx)`; `identity_anchor_loss()` |
| `TrainConfig` `M2.2` fields | `src/d2m/gs/trainer.py` | `src/d2m/cli/train_gs.py` | `appearance_mode: Literal["none", "affine", "bilagrid"]`, `bilagrid_shape: tuple[int,int,int]`, `bilagrid_lr: float`, `bilagrid_tv_weight: float`, `bilagrid_anchor_weight: float`, `skybox: bool`, `skybox_res: int`, `skybox_lr: float`, `skybox_tv_weight: float`, `skybox_init_rgb: tuple[float,float,float] \| None` |
| `TrainResult` `M2.2` state | `src/d2m/gs/trainer.py` | `polish_model`, `eval.py`, `train_gs.py` | `skybox_state: dict \| None`, `bilagrid_state: dict \| None` |
| Exported skybox assets | `src/d2m/cli/train_gs.py` | `M2.4` viewer / inspection | `skybox.npz` (`faces [6,3,S,S]` float32 `[0,1]`) + `skybox_equirect.png` (2:1 visual preview) |
| CLI flags | `src/d2m/cli/train_gs.py` | CLI / `M2.3`–`M2.4` | `--skybox`, `--skybox-res`, `--skybox-lr`, `--skybox-tv-weight`, `--appearance-mode {none,affine,bilagrid}`, `--bilagrid-shape WxHxD`, `--bilagrid-lr`, `--bilagrid-tv-weight`, `--bilagrid-anchor-weight`, `--skip-sky-shell` (auto when `--skybox` enabled) |

### Explicit `BilateralGrid` VRAM Budget Analysis

Each grid entry stores `12` float32 channels (`3×4` affine matrix). With fused `Adam` (`params + m + v = 3×`):

| Scenario | View Keys (`N`) | Shape (`W×H×D`) | Param Memory | Total w/ Adam | Notes |
| :--- | ---: | :--- | ---: | ---: | :--- |
| Compact (`single_lens` `120 s`, `auto` default) | `3,380` | `8×8×6` | **`62.3 MB`** | **`~187 MB`** | Safe on `6 GB` & `8 GB` GPUs; no cross-crop spatial leakage! |
| Full (`single_lens` `120 s`, high-res) | `3,380` | `16×16×8` | `332.2 MB` | `~997 MB` | Fits `8 GB` RTX 4070 (`~4.5 GB` total w/ `MCMC 1.5M`!) |
| Small / `fisheye` / Hero `25 s` | `<= 800` | `16×16×8` | `<= 78.6 MB` | `<= 236 MB` | Auto-upgraded when `N <= 1,000` |
| `DirectionalSkybox` (`6×64×64×3`) | `1` | `S=64` | **`0.29 MB`** | **`< 1.0 MB`** | Negligible VRAM |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M2.2.P1` — Differentiable Directional Skybox (`src/d2m/gs/skybox.py`)

#### Sub-Phase `M2.2.P1.1` — 6-Face ENU Cubemap Skybox & Exact Ray Generator
- **Agenda:**
  1. `[NEW]` `src/d2m/gs/skybox.py`:
     - `DirectionalSkybox(nn.Module)`:
       - Stores `self.logits = nn.Parameter(...)` of shape `[6, 3, res, res]` (default `res=64`), initialized from `init_rgb` (or mean sky brightness estimated from top-facing training views, fallback `(0.62, 0.74, 0.90)`).
       - Face order: `+X, -X, +Y, -Y, +Z, -Z` in **ENU world coordinates** (isotropic at zenith `+Z`, zero polar pinching on `top_up` drone crops!).
       - `sample_dirs(dirs_w: torch.Tensor) -> torch.Tensor`: normalizes `[H, W, 3]` world rays, selects dominant axis face per pixel, maps remaining 2 coords to `[-1, 1]`, samples `torch.sigmoid(self.logits)` via `F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False)`. Fully differentiable wrt `self.logits`!
       - `compute_camera_rays_cam(K, width, height, camera_model="pinhole", radial_coeffs=None) -> Tensor [H, W, 3]`: cached unit rays in camera frame (exact pinhole `(u-cx)/fx, (v-cy)/fy, 1` and Kannala-Brandt fisheye unprojection for `camera_model="fisheye"` reusing `d2m.pose.rig` / Newton inverse).
       - `sample_view(viewmat, K, width, height, camera_model="pinhole", radial_coeffs=None) -> Tensor [H, W, 3]`: rotates cached camera rays by `R_c2w = viewmat[0, :3, :3].T` and calls `sample_dirs`.
       - `tv_loss() -> Tensor`: quadratic finite-difference smoothness across adjacent texels inside each face (plus optional light seam-consistency across the 12 cube edges via `sample_dirs` on boundary vectors so sky has zero visible cube seams!).
       - `export_equirect_image(height=256, width=512) -> np.ndarray (u8 RGB)`: renders clean 2:1 panorama preview for visual inspection in `M2.2_REPORT.md` and future UI.
       - `save_npz(path)` / `DirectionalSkybox.from_npz(path, device)`.
- **VRAM / Runtime Budget:** `< 1 MB` VRAM; `< 0.15 ms` forward+backward at `1024×1024` on RTX 4070.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_2_skybox.py -q`

#### Sub-Phase `M2.2.P1.2` — Skybox Unit & Geometric Tests
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_2_skybox.py`:
     - Verify ray direction unit norms (`|‖d‖ - 1| < 1e-5`) for both `pinhole` and `fisheye`.
     - Verify cube-face mapping continuity across all 6 faces & 12 edges (adjacent directions return identical RGB within tolerance).
     - Verify gradient flows cleanly through `comp_rgb = pred_rgb + (1 - alpha) * sky_rgb` into `skybox.logits` and converges to a planted synthetic gradient sky in `< 100` steps.
     - Verify `save_npz` / `from_npz` round-trip and `export_equirect_image` shape/range.
- **VRAM / Runtime Budget:** CPU/CUDA `< 10 s`, `< 200 MB` VRAM.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_2_skybox.py -q`

---

### Phase `M2.2.P2` — Spatial 3D Bilateral Grid (`src/d2m/gs/bilagrid.py`)

#### Sub-Phase `M2.2.P2.1` — Identity-Initialized Per-View `3×4` Bilateral Grid
- **Agenda:**
  1. `[NEW]` `src/d2m/gs/bilagrid.py`:
     - `parse_bilagrid_shape(spec: str | tuple[int,int,int]) -> tuple[int,int,int]`: validates `(W, H, D)` with safe bounds `W, H in [4, 32]`, `D in [4, 16]`.
     - `select_auto_bilagrid_shape(num_views: int, requested: str = "auto") -> tuple[int,int,int]`: returns `(16, 16, 8)` when `num_views <= 1000`, else `(8, 8, 6)` so `single_lens` `3,380`-crop runs stay **`< 200 MB` VRAM**!
     - `BilateralGridAppearance(nn.Module)`:
       - Parameter `self.grids`: `[N_keys, 12, D, H_g, W_g]` initialized strictly to identity `3×4` affine (`c in {0, 5, 10} → 1.0`, else `0.0`).
       - `forward(rgb: Tensor [H, W, 3], key_idx: int) -> Tensor [H, W, 3]`:
         - Computes detached luminance guidance `lum = (0.299*r + 0.587*g + 0.114*b).clamp(0.0, 1.0)`.
         - Builds normalized 3D grid `[1, 1, H, W, 3]` `(x, y, lum) ∈ [-1, 1]` (cached `(x, y)` mesh per `(H, W, device)`!).
         - Slices `grid = self.grids[key_idx].unsqueeze(0)` (`[1, 12, D, H_g, W_g]`) and runs `F.grid_sample(grid, coords, mode="bilinear", padding_mode="border", align_corners=False)`.
         - Applies per-pixel `3×4` affine color transform: `out = einsum` / explicit multiply-add for speed (no large intermediate matrix alloc!).
       - `tv_loss(key_idx: int | None = None) -> Tensor`: smooth quadratic TV along `W`, `H`, and luma `D` axes (evaluated on active `key_idx` per step so compute is **`O(1)`**, not `O(N_views)`!).
       - `identity_anchor_loss() -> Tensor`: anchors the global mean across all views toward identity `3×4` (`(mean_grid - eye_3x4)^2.mean()`), preserving the exact M10 anti-drift guarantee!
       - `to_state()` / `load_state()` helpers for `polish_model` and checkpointing.
- **VRAM / Runtime Budget:** `~187 MB` total (`8×8×6`, `3,380` crops) / `~997 MB` (`16×16×8`, `3,380` crops); `< 0.35 ms` forward+backward at `1024×1024`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_2_bilagrid.py -q`

#### Sub-Phase `M2.2.P2.2` — Bilateral Grid Unit & Math Tests
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_2_bilagrid.py`:
     - Verify exact identity at init: `max|grid(rgb, 0) - rgb| < 1e-6`.
     - Verify spatially varying correction: fit a synthetic frame with dark-left / bright-right vignette + shadow shift and confirm PSNR improves by **`>= +10 dB`** with smooth TV loss.
     - Verify `tv_loss == 0.0` at init and `identity_anchor_loss == 0.0` at init, both strictly positive after perturbation.
     - Verify `select_auto_bilagrid_shape` VRAM sizing and `O(1)` active-key TV backward pass.
     - Verify gradients flow cleanly to both `rgb` and `self.grids`, zero NaN/Inf.
- **VRAM / Runtime Budget:** CPU/CUDA `< 10 s`, `< 250 MB` VRAM.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_2_bilagrid.py -q`

---

### Phase `M2.2.P3` — Trainer, Polish, Eval & CLI Integration

#### Sub-Phase `M2.2.P3.1` — `trainer.py` & `eval.py` Wiring (Backward-Compatible + Polish Parity)
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/trainer.py`:
     - Add `TrainConfig` fields (all defaulting to `V1`-compatible behavior when omitted):
       - `appearance_mode: str = "affine"` *(mapped cleanly from `exposure_comp`: `"none"` if `False` and not overridden, `"affine"` if `True`, `"bilagrid"` when explicitly chosen)*
       - `bilagrid_shape: str = "auto"`
       - `bilagrid_lr: float = 2e-3`
       - `bilagrid_tv_weight: float = 10.0`
       - `bilagrid_anchor_weight: float = 0.05`
       - `skybox: bool = False`
       - `skybox_res: int = 64`
       - `skybox_lr: float = 1e-2`
       - `skybox_tv_weight: float = 0.05`
     - Add `skybox_state: dict[str, Any] | None = None` and `bilagrid_state: dict[str, Any] | None = None` to `TrainResult`.
     - In `_run_step(...)`:
       - After `render_fisheye(...)`, if `skybox is not None`:
         ```python
         sky_rgb = skybox.sample_view(eff_viewmat, sample.K, w, h, camera_model=cam_model, radial_coeffs=sample.radial)
         pred_rgb = pred_rgb + (1.0 - pred_alpha).unsqueeze(-1) * sky_rgb
         ```
         and add `float(cfg.skybox_tv_weight) * skybox.tv_loss()` when `skybox_opt is not None`.
       - For appearance correction: if `bilagrid is not None and bg_key_idx is not None`: apply `pred_rgb = bilagrid(pred_rgb, bg_key_idx)` and add `tv_loss(bg_key_idx)` + `identity_anchor_loss()` when `bg_opt is not None`. Otherwise fall through unchanged to `exp_params` (`affine`).
       - Note on sky initialization in `train(...)`: when `cfg.skybox=True` and `cfg.init_mode == "landmarks"`, default `sky_shell_points=0` unless user explicitly requested a shell (so we don't seed redundant far-field sphere Gaussians right on top of the skybox!). Estimate `init_rgb` from mean brightness of upper-facing (`top_up` or upper half) sampled training views (capped fast sample of `<= 16` views).
       - In `polish_model(...)`: accept optional `skybox_state` and `bilagrid_state`, restore frozen `DirectionalSkybox` and frozen `BilateralGridAppearance` during post-prune polish so **sky never reverts to black during polish!**
  2. `[MODIFY]` `src/d2m/gs/eval.py`:
     - Add optional `skybox: DirectionalSkybox | None = None` parameter to `evaluate_heldout(...)`.
     - When `skybox` is passed, composite `pred_rgb = pred_rgb + (1.0 - alpha).unsqueeze(-1) * sky_rgb` for **both** raw metrics and comparison JPEG!
     - **Honest eval rule:** `BilateralGridAppearance` is **NOT** applied/fitted on held-out eval views — raw PSNR measures true uncheated reconstruction, and closed-form `_fit_channel_affine` reports `exp_matched_PSNR` identically to `V1`/`M2.1` for apples-to-apples comparison!
- **VRAM / Runtime Budget:** `< 500 MB` added over `M2.1` (`~4.0 GB` peak at `1.5M` GS, `< 5.8 GB` at `2.0M` GS — well below `7,200 MB`).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_2_integration.py -q`

#### Sub-Phase `M2.2.P3.2` — CLI Flags, Export & Summary Telemetry
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/train_gs.py`:
     - Add flags:
       - `--skybox / --no-skybox` (default `False`)
       - `--skybox-res` (default `64`)
       - `--skybox-lr` (default `1e-2`)
       - `--skybox-tv-weight` (default `0.05`)
       - `--appearance-mode {none,affine,bilagrid}` (default `None` → derives from `--exposure-comp` for 100% backward compat)
       - `--bilagrid-shape` (default `"auto"`)
       - `--bilagrid-lr` (default `2e-3`)
       - `--bilagrid-tv-weight` (default `10.0`)
       - `--bilagrid-anchor-weight` (default `0.05`)
     - Auto-set `sky_shell_points=0` when `--skybox` is enabled and `--sky-shell-points` was not explicitly overridden.
     - Pass `skybox_state` + `bilagrid_state` into `trainer.polish_model(...)` and `skybox` object into `evaluate_heldout(...)`.
     - Export `skybox.npz` and `skybox_equirect.png` into `out_dir` when `--skybox` is enabled.
     - Record `skybox` & `appearance_mode` / `bilagrid_shape` metadata in `train_summary.json`.
     - **Important `Q4 Prune` fix check:** pass `skybox` (or check that `prune_by_render_weight` does not over-prune valid thin foliage) and keep `eff_prune_min_opa` reasonable (also inspect how many GS remain after prune so we don't needlessly drop `1.5M → 747k`!).
- **VRAM / Runtime Budget:** Negligible.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\d2m-train.exe run --help` + `pytest tests/unit/test_m2_2_integration.py -q`

---

### Phase `M2.2.P4` — 5-Layer Verification & Real `0006` `0–120 s` A/B Benchmark

#### Sub-Phase `M2.2.P4.1` — Integration & CUDA Smoke Tests (`L1`–`L3`)
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_2_integration.py`:
     - **L3 (CUDA):** 200-step synthetic `single_lens` training run with `--skybox` + `--appearance-mode bilagrid` + `--strategy mcmc`, verifying:
       - `skybox.logits` and `bilagrid.grids` both receive gradients and update cleanly.
       - `polish_model` preserves skybox compositing (no black-background regression after prune!).
       - `evaluate_heldout(..., skybox=...)` produces finite PSNR/SSIM and leaves `bilagrid` unused on held-out views.
       - `skybox.npz` & `skybox_equirect.png` export cleanly; peak VRAM `< 2,000 MB`.
     - Backward compatibility check: default `TrainConfig()` matches `V1`/`M2.1` behavior unchanged.
  2. Run full `pytest` suite (`185+` existing tests + all new `M2.2` tests) — `0` failed.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe -q`

#### Sub-Phase `M2.2.P4.2` — Real `.OSV` A/B Benchmark (`L4` + `L5`, `0006` `0–120 s`)
- **Agenda:**
  1. Reuse verified `M2.1` extraction & poses directly (apples-to-apples A/B isolation!):
     - Manifest: `C:\d2m_cache\extracted\m2_1_0006_120s\manifest.json` (`376` kfs)
     - Poses: `C:\d2m_cache\poses\m2_1_0006_120s\poses.json` (`79,402` pts, `0.3115 px` Sampson)
  2. Run `M2.2` `0006` `0–120 s` (`MCMC` + **`--skybox`** + **`--appearance-mode bilagrid`**):
     ```powershell
     C:\d2m_cache\venv\Scripts\d2m-train.exe run `
       "C:\d2m_cache\extracted\m2_1_0006_120s\manifest.json" `
       --poses "C:\d2m_cache\poses\m2_1_0006_120s\poses.json" `
       --drone-mask-path "C:\d2m_cache\poses\m2_1_0006_120s\drone_mask.npz" `
       --out "C:\d2m_cache\runs\m2_2_0006_120s" `
       --camera-mode single_lens --strategy mcmc --work-res 1024 --iters 15000 `
       --max-gaussians 1800000 --mcmc-noise-lr 50000 `
       --mcmc-opacity-reg 0.002 --mcmc-scale-reg 0.002 `
       --refine-start-iter 500 --refine-every 100 `
       --skybox --skybox-res 64 --skybox-lr 1e-2 --skybox-tv-weight 0.05 `
       --appearance-mode bilagrid --bilagrid-shape auto `
       --bilagrid-lr 2e-3 --bilagrid-tv-weight 10.0 --bilagrid-anchor-weight 0.05 `
       --importance-sampling --nvme-cache-dir "C:\d2m_cache\tmp\nvme_m2_2"
     ```
     *(Clean up `C:\d2m_cache\tmp\nvme_m2_2` right after completion!)*
  3. Benchmark CUDA Foveated Renderer (`720p` & `1080p`, 60 frames) + `e6` comparator:
     ```powershell
     C:\d2m_cache\venv\Scripts\d2m-render.exe bench `
       --ply "C:\d2m_cache\runs\m2_2_0006_120s\splat.ply" `
       --path "C:\d2m_cache\runs\m2_2_0006_120s\path.json" `
       --out "C:\d2m_cache\runs\m2_2_0006_120s_render_bench" --frames 60
     C:\d2m_cache\venv\Scripts\python.exe -m d2m.bench.compare "C:\d2m_cache\runs\m2_2_0006_120s\train_benchmark.json"
     ```
  4. **Mandatory Visual Inspection (`read_file`, `MediaResolution="high"`):**
     - `C:\d2m_cache\runs\m2_2_0006_120s\eval_comparison.jpg` (check `kf=2795 top_up` backlit trees specifically!)
     - `C:\d2m_cache\runs\m2_2_0006_120s\skybox_equirect.png` (check smooth, seamless sky with no buildings baked in!)
     - `C:\d2m_cache\runs\m2_2_0006_120s_render_bench\foveated_ab_comparison.jpg` (side-by-side vs `M2.1` & `Spirula SOTA`!)
  5. *(Optional quick ablation if needed for `0008` indoor↔outdoor proof):* run a `25 s` `0008` doorway slice with `--skybox --appearance-mode bilagrid` if time allows.
- **VRAM / Runtime Budget:** Train wall time **`<= 24 min`**, peak VRAM **`< 6,500 MB`**.

---

### Phase `M2.2.P5` — Closeout Report & Handoff to `M2.3`
- **Agenda:**
  1. `[NEW]` `docs/archive/milestones/M2_2_REPORT.md` using Template B with verified L1–L5 numbers, 5-column comparison (`Legacy e6` vs `V1 m10` vs `V2 M2.1` vs **`V2 M2.2`** vs `Spirula SOTA`), visual proof links (`eval_comparison.jpg`, `skybox_equirect.png`, `foveated_ab_comparison.jpg`), and honest caveats.
  2. Update `M2.2` status in `docs/archive/milestones/V2_ROADMAP.md` and `docs/archive/ROADMAP.md`.

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 Unit** | `test_m2_2_skybox.py`, `test_m2_2_bilagrid.py`, `test_m2_2_integration.py` | 100% pass, deterministic CPU tests |
| **L2 Math/Geom** | Unit ray norms, cubemap seam continuity, exact identity init (`< 1e-6`), TV/anchor loss properties, zero NaN/Inf | Strict numeric pass |
| **L3 CUDA/VRAM** | 200-step synthetic `MCMC + Skybox + Bilagrid` smoke + polish parity | Peak **`< 2,000 MB`** (smoke) / **`< 6,500 MB`** (real), zero leaks |
| **L4 Real `.OSV` Integration** | `0006` `0–120 s` reuse `M2.1` manifest+poses → `d2m-train --strategy mcmc --skybox --appearance-mode bilagrid` | Clean exit `0`, exports `skybox.npz` + `skybox_equirect.png`, **`<= 24 min`** train |
| **L5 Baseline Regression** | `d2m-render bench` + `d2m.bench.compare` + high-res visual inspection vs `M2.1`, `V1 m10`, `Spirula` & `e6` | Beats `M2.1` (`22.21 / 24.15 dB`, `0.744 / 0.752 SSIM`) cleanly; `Class Demo ★` untouched |

---

## 5. Expected Results & Quantitative Exit Gates (Pass/Fail)

- [ ] `DirectionalSkybox` learns a clean, seamless 6-face ENU cubemap (`skybox_equirect.png` free of foreground buildings baked into sky) and exports `skybox.npz`.
- [ ] `BilateralGridAppearance` initializes to exact identity (`< 1e-6`), uses `auto` budget sizing (`<= 200 MB` w/ Adam on `3,380` crops), and is **never** applied to held-out GT during evaluation.
- [ ] `polish_model` preserves both frozen `skybox` and frozen `bilagrid` (no post-prune black-sky regression!).
- [ ] Peak train VRAM stays strictly **`< 6,500 MB`** (hard cap `7,200 MB`) at `1.8M` GS `1024px`.
- [ ] Held-out quality on `0006` `0–120 s` improves clearly over `M2.1` (`22.21 raw / 24.15 exp dB`, `SSIM 0.744 / 0.752`):
  - **Gate:** **`>= 23.0 dB raw / >= 25.0 dB exp`**, **`SSIM >= 0.80`** (stretch target: **`25.5–26.5 dB exp / SSIM >= 0.85`**).
  - **Visual Gate:** Backlit tree canopy (`kf=2795 top_up`) and sky-edge foliage show visibly cleaner separation and less haze than `M2.1`.
- [ ] `1080p` CUDA Foveated Renderer stays **`>= 150 FPS off / >= 200 FPS balanced`** (`516–1,200 MB` VRAM).
- [ ] Full `pytest` suite passes (`195+` tests, `0` failed); `Class Demo ★` untouched.

---

## 6. Risks & Re-Plan Triggers

- **If** `bilagrid` `TV` weight is too low and the grid absorbs foreground texture / blurry drift → **Stop and re-plan** (`bilagrid_tv_weight` ablation `5.0` vs `10.0` vs `25.0` on a `1,500`-step slice before full run).
- **If** `DirectionalSkybox` absorbs dark building facades/trees (because `alpha` stays too low early in training) → increase `skybox_tv_weight` (`0.05 → 0.2`) and/or warm up skybox LR only after step `300`.
- **If** `eval` renders black background around thin foliage when `alpha < 1` → verify `skybox` is passed into `evaluate_heldout` and `polish_model` identically to training.
- **If** `1.8M` GS + `Bilagrid` exceeds **`6,500 MB` VRAM** → switch `--bilagrid-shape 8x8x6` explicitly or lower `--max-gaussians` to `1,500,000`.
- **If** the same verification step fails twice → **Stop and escalate to planning.**
