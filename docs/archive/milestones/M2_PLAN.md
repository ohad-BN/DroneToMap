# M2 Plan — Pre-Trained Depth & `(0,0) → (1,0)` Parallax Warping Engine

> **Status:** Approved / Ready for Execution  
> **Depends On:** M1 (`docs/archive/milestones/M1_REPORT.md` status: **PASS**)  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`  
> **Target VRAM Ceiling:** `< 2,500 MB` (hard project cap: `7,200 MB`)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/ARCHITECTURE_SPEC.md`, `docs/archive/BLINDSPOTS_AND_TRAINING.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M1_REPORT.md`

### Verified Handoff Inputs from M1
* **Primary Input Manifest:** `C:\d2m_cache\extracted\m1_slice_30s\manifest.json` (`standard_30s` slice of `DJI_20261125163318_0005_D.OSV`, `10.0–40.0 s`)
  * `104` raw front + `104` raw rear unstitched **`3840×3840` fisheye JPGs**
  * Right-handed **ENU** positions & normalized attitude quaternions (`|‖q‖ - 1| < 1e-5`)
  * `1,135,822` high-rate IMU quaternions archived @ **`3,986.1 Hz`** in `imu_highrate.npz`
* **Venv Python:** `C:\d2m_cache\venv\Scripts\python.exe` (`Python 3.12.10`, `torch 2.7.1+cu128`, `gsplat 1.5.3` patched)
* **M2 Dependency Gap (verified):** `transformers`, `huggingface_hub`, `timm`, `cv2`, `torchvision` are **not yet installed** in `C:\d2m_cache\venv`. Prefer HuggingFace native `transformers` + `huggingface_hub` (`depth-anything/Depth-Anything-V2-Small-hf`, optional `Base-hf`) — zero git-clone hacks, native `fp16`, cache routed to `C:\d2m_cache\hf_cache`.

---

## 1. Objective & Scope

Build the **frozen `fp16` monocular depth stage** and a mathematically verified **`(0,0) → (1,0)` unprojection, rigid transform, parallax reprojection, and disocclusion mask engine** on native dual-fisheye / spherical rays:
1. Run frozen pre-trained **`Depth Anything V2`** (`Small-hf` default, `Base-hf` optional) in **`fp16`** streaming keyframes **CPU → GPU** and explicitly freeing VRAM (`unload` + `torch.cuda.empty_cache()`) when finished.
2. Implement exact **dual-fisheye & unit-sphere ray geometry** ($\vec{v}(u, v)$, $\|\vec{v}\| = 1$) with clean round-trip `project` / `unproject` (no 8-crop pinhole explosion!).
3. Align relative/affine-invariant depth maps to metric scale anchored on **horizontal IMU displacement** (never solely on drifting indoor telemetry height).
4. Implement the core **`(0,0) → (1,0)` parallax warping engine** (PyTorch/CUDA):
   $$X = d \cdot \vec{v}, \qquad X_{\text{new}} = R X + T, \qquad \vec{v}_{\text{new}} = \frac{X_{\text{new}}}{\|X_{\text{new}}\|}$$
   plus **Z-buffer visibility**, **temporal consistency mask** (`|z_proj - d_t| < tau`), and **disocclusion mask** (holes exposed by parallax for M4/M5!).
5. Deliver a standalone CLI prototype **`d2m-warp`** producing side-by-side `(0,0) → (1,0)` and `t-1 → t` warped previews + numerical residual metrics + compressed `depth/*.npz` (`float16`) indexed in an updated `manifest_depth.json`.

### Out of Scope (deferred to later milestones)
* Training/fine-tuning any depth neural network (**strictly frozen inference only**).
* Joint pose refinement & dual-fisheye extrinsic calibration (**M3**).
* 3DGS training & temporal Gaussian densification (**M4**).
* Diffusion/Tier-2 blindspot inpainting (**M5**).
* Foveated viewer (**M6**), Backend (**M7**), Frontend (**M8**).

---

## 2. Interface Contracts & Artifacts

| Artifact / CLI | Producer | Consumer | Path / Schema |
|---|---|---|---|
| `src/d2m/depth/model.py` | M2.P1 | M2.P4, M3, M4 | Frozen `DepthAnythingV2Runner` (`fp16`, streaming, explicit `unload()`) |
| `src/d2m/depth/rays.py` | M2.P2 | M2.P3, M3, M4 | Equidistant fisheye & spherical unit-ray generator + `project` / `unproject` |
| `src/d2m/depth/scale.py` | M2.P3 | M2.P3, M3, M4 | Relative-depth → metric-scale aligner (positive finite depth, horizontal anchor) |
| `src/d2m/depth/warp.py` | M2.P3 | M4, M5 | `warp_frame(...)` returning `(warped_rgb, warped_depth, valid_mask, consistency_mask, disocclusion_mask)` |
| `depth/front/frame_XXXXXX.npz` & `depth/rear/frame_XXXXXX.npz` | M2.P4 | M3, M4, M5 | Compressed `float16` depth maps (`depth_rel` / `depth_m` + `meta`) |
| `depth_manifest.json` | M2.P4 | M3, M4, M7 | Sidecar manifest linking each M1 keyframe index to its `front`/`rear` depth paths, scale params, peak VRAM, timing |
| `d2m-warp` CLI | M2.P4 | Users, M2 demo | Generates side-by-side `(0,0)→(1,0)` and `t-1→t` preview PNGs + JSON residual report |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M2.P1 — Frozen `Depth Anything V2` `fp16` Streaming Runner

#### Sub-Phase M2.P1.1 — Dependency Install & ASCII HuggingFace Cache Config
* **Agenda:**
  1. Install `transformers`, `huggingface_hub`, and `accelerate` (or minimal safetensors deps — **do NOT upgrade/touch `torch` or `gsplat`!**) into `C:\d2m_cache\venv`.
  2. Set `HF_HOME` / `TRANSFORMERS_CACHE` inside `C:\d2m_cache\hf_cache` (pure ASCII path).
  3. Update `pyproject.toml` with optional `[depth]` extra documenting these packages.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `~1–2 min` download.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -c "import torch, transformers, gsplat; print(torch.__version__, transformers.__version__, gsplat.__version__)"
  ```

#### Sub-Phase M2.P1.2 — Streaming `DepthAnythingV2Runner` (`fp16` + Explicit Unload)
* **Agenda:**
  1. `[NEW]` `src/d2m/depth/model.py`:
     * Loads `depth-anything/Depth-Anything-V2-Small-hf` (default; optional `Base-hf`) in **`torch.float16`** on `cuda:0`.
     * Accepts a path or PIL image, resizes to inference resolution (default `518` or configurable `--depth-res`), runs `torch.inference_mode()`, bilinearly resizes predicted **inverse relative depth (disparity)** back to target working resolution (default `768×768` or `960×960` — **NOT** full `3840×3840` on 8 GB VRAM unless requested!).
     * Converts relative disparity strictly to safe positive relative depth (`d_rel = 1.0 / max(disp, eps)`) with clear docstring documenting sign convention (`near = small d_rel`, `far = large d_rel`).
     * Supports `unload()` deleting model/processor and calling `release_cuda_cache()`.
     * Provides `run_depth_batch_on_manifest(manifest_path, out_dir, ...)` streaming keyframes **one by one from CPU/disk** (never pins all images in RAM/VRAM), logging `peak_vram_mb` via `VRAMTracker(limit_mb=2500.0)`.
* **VRAM / Runtime Budget:** **`< 2,500 MB` peak VRAM**, ~0.05–0.2 s/image on RTX 4070.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_depth_model_logic.py -v
  ```

---

### Phase M2.P2 — Native Dual-Fisheye & Spherical Ray Geometry

#### Sub-Phase M2.P2.1 — Exact Unit-Ray Table, `project` & `unproject`
* **Agenda:**
  1. `[NEW]` `src/d2m/depth/rays.py`:
     * Implements clean **equidistant fisheye camera model** (`r = f * theta`, standard for ~180°–200° DJI dual-fisheye lenses) as PyTorch/NumPy functions:
       * `build_fisheye_rays(width, height, fov_deg=190.0) -> (rays [H,W,3], valid_circle_mask [H,W])` (unit vectors $\|\vec{v}\| = 1$, `+z` forward, `+x` right, `+y` down/up explicitly documented).
       * `project_fisheye(points_cam [N,3], width, height, fov_deg=190.0) -> (uv [N,2], z_radial [N], valid_mask [N])`
       * `unproject_fisheye(depth [H,W], fov_deg=190.0) -> (points_cam [H,W,3], valid_mask [H,W])` (`X = d * v`).
     * Implements **equirectangular / unit-sphere** helpers (`dirs_to_equirect_uv`, `equirect_uv_to_dirs`) for spherical consistency checks and `ODGS`-style tangent-plane reference.
     * Enforces valid-circle FOV masking (corners outside the circular fisheye image are strictly marked `valid=False`!).
* **VRAM / Runtime Budget:** `< 100 MB` VRAM, `< 1 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_rays_and_warp.py -k rays -v
  ```

---

### Phase M2.P3 — Metric Scale Anchor & `(0,0) → (1,0)` Rigid Parallax Warper

#### Sub-Phase M2.P3.1 — Horizontal-Anchored Metric Scale Alignment
* **Agenda:**
  1. `[NEW]` `src/d2m/depth/scale.py`:
     * Converts relative depth `d_rel` to bounded metric depth `d_m = clip(scale * d_rel + shift, min_m, max_m)` (default `min_m=0.2, max_m=80.0`).
     * Provides `estimate_relative_scale_from_pair(d_rel_0, d_rel_1, baseline_horiz_m)` and robust median normalization helper so `M2` works cleanly even before `M3` optimizes exact per-frame poses.
     * Explicitly rejects `NaN`/`Inf`/negative depth values.
* **VRAM / Runtime Budget:** `0 MB` VRAM.

#### Sub-Phase M2.P3.2 — PyTorch/CUDA `(0,0) → (1,0)` Parallax Warper & Disocclusion Masks
* **Agenda:**
  1. `[NEW]` `src/d2m/depth/warp.py`:
     * Core function `warp_frame(rgb_src, depth_src, R_src_to_dst, T_src_to_dst, *, fov_deg=190.0, depth_dst=None, consistency_tol_m=0.5, splat_radius_px=1)`:
       1. Unproject valid fisheye pixels: $X = d_{\text{src}} \cdot \vec{v}$.
       2. Transform to target frame: $X_{\text{dst}} = X R^T + T$.
       3. Project through target fisheye model → `(u, v, r_dst, in_fov)`.
       4. **Z-buffer resolution** (closest radial depth wins per target pixel — eliminates background bleeding through foreground occluders!).
       5. Compute masks:
          * `valid_mask`: target pixels hit by at least one projected point.
          * `disocclusion_mask`: target pixels inside the valid fisheye circle that received **no** projection (holes exposed by parallax!).
          * `consistency_mask` (when `depth_dst` provided): pixels where `|r_proj - depth_dst| <= consistency_tol_m` (ready for **M4 temporal Gaussian reuse!**).
       6. Return `(warped_rgb, warped_depth, valid_mask, consistency_mask, disocclusion_mask, stats)`.
     * **Bonus:** Also expose `warp_frame_equirect(...)` or virtual pinhole tangent view helper so humans can visually inspect a `(0,0) → (1,0)` warp without fisheye distortion!
* **VRAM / Runtime Budget:** `< 500 MB` VRAM for `768×768` frames.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_rays_and_warp.py -v
  ```

---

### Phase M2.P4 — Standalone `d2m-warp` CLI & Real `standard_30s` Prototype

#### Sub-Phase M2.P4.1 — Batch Depth Extraction + Warp Demo CLI
* **Agenda:**
  1. `[MODIFY]` `pyproject.toml` — add `[project.scripts]` entry `d2m-warp = "d2m.cli.warp_demo:main"` and `[depth]` optional extra.
  2. `[NEW]` `src/d2m/cli/warp_demo.py`:
     * `d2m-warp depth <manifest.json> --out <dir> [--model small|base] [--work-res 768] [--max-frames N]`
       * Runs `DepthAnythingV2Runner` (`fp16`, streaming) over front & rear keyframes, writes compressed `float16` `.npz` maps + `depth_manifest.json`, logs `depth_s` & `peak_vram_mb`, **unloads model cleanly**.
     * `d2m-warp demo <depth_manifest.json> --out <dir> [--shift-x 1.0 --shift-y 0.0 --shift-z 0.0] [--pair-idx 0]`
       * Renders:
         1. **`warp_0_to_1.png`**: side-by-side `(0,0)` source | `(1,0)` warped | disocclusion mask (proves real parallax math!)
         2. **`warp_temporal_pair.png`**: keyframe `t-1` | warped `t-1 → t` | real `t` | consistency/disocclusion overlay (proves residual drops after warp!)
         3. **`warp_stats.json`**: unwarped vs warped L1/MAE photometric residual, valid %, disocclusion %, consistency %, wall time, peak VRAM.
  3. Reinstall editable `d2m` in `C:\d2m_cache\venv` so `d2m-warp.exe` is available.
* **VRAM / Runtime Budget:** Peak **`< 2,500 MB`** during depth; **`< 600 MB`** during warp demo.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\d2m-warp.exe" depth "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --out "C:\d2m_cache\depth\m2_slice_30s" --work-res 768
  ```

---

### Phase M2.P5 — Review Level, Full 5-Layer Verification & M3 Handoff Closeout

#### Sub-Phase M2.P5.1 — Execute Full 5-Layer Test Suite
* Run all tests in Section 4 (`L1`–`L5`), including all M0 + M1 regression tests.

#### Sub-Phase M2.P5.2 — Complete 3-Tier Review Level
* Execute Section 5 checklist, including **visual inspection** of `warp_0_to_1.png` and `warp_temporal_pair.png` (`read_file` on generated PNGs!).

#### Sub-Phase M2.P5.3 — Author `docs/archive/milestones/M2_REPORT.md`
* Record exact `depth_s`/frame, `peak_vram_mb` before & after unload, synthetic parallax error, real `t-1 → t` residual drop, disocclusion %, and exact frozen `depth_manifest.json` path for **M3**.

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit** | `pytest tests/unit/test_depth_model_logic.py -v` | Disparity→depth sign convention, scale clamping, `depth_manifest` round-trip, NaN/Inf rejection, CLI arg parsing | **100% pass** (plus all 45 M0+M1 tests green!) |
| **L2 — Math / Geom** | `pytest tests/math/test_rays_and_warp.py -v` | `unproject(project(X))` round-trip `< 1e-4`; identity warp `(R=I, T=0)` returns exact image/depth; **synthetic room `(0,0,0) → (1,0,0)` parallax test** verifies exact analytic shift & disocclusion mask behind an occluder | Reprojection err **`< 0.5 px`**, identity err **`< 1e-4`** |
| **L3 — CUDA & VRAM** | `VRAMTracker` in `d2m-warp depth` + `tests/cuda/test_depth_vram.py` | `Depth Anything V2` `fp16` runs on `RTX 4070`, **`peak_vram_mb < 2,500 MB`**, VRAM drops near `0` after `unload()` | Exit `0`, VRAM freed cleanly |
| **L4 — Real `.OSV` Integration** | `d2m-warp depth` + `d2m-warp demo` on `m1_slice_30s` (`104` front + `104` rear keyframes) | Produces all `208` depth `.npz` maps + `depth_manifest.json` + `warp_0_to_1.png` + `warp_temporal_pair.png` + `warp_stats.json`; **warped `t-1→t` reduces L1 residual vs unwarped `t-1`** | Exit `0`, coherent parallax visual |
| **L5 — Baseline Regression** | Log `depth_s` & `peak_vram_mb` + run full `pytest -v` + `scripts\check_env.ps1` | Zero regression in M0 (`gsplat 1.5.3` patched) or M1 (`osv-extract`) | All tests green, `OVERALL : PASS` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
All must exit **`0`**:
1. `& "C:\d2m_cache\venv\Scripts\d2m-warp.exe" depth "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --out "C:\d2m_cache\depth\m2_slice_30s" --work-res 768`
2. `& "C:\d2m_cache\venv\Scripts\d2m-warp.exe" demo "C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json" --out "C:\d2m_cache\depth\m2_slice_30s\demo" --shift-x 1.0`
3. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v` (all M0 + M1 + M2 tests green)
4. `scripts\check_env.ps1` (`OVERALL : PASS`)

### Tier 2 — Agent Self-Review & Architectural Audit Checklist
- [ ] **No deep-model training:** `Depth Anything V2` runs strictly in frozen `torch.inference_mode()` + `fp16`.
- [ ] **Zero VRAM leak:** Verified `unload()` + `release_cuda_cache()` drops VRAM back down cleanly after depth pass.
- [ ] **Do NOT break `torch 2.7.1+cu128` or `gsplat 1.5.3`:** Confirmed `pip install` of `transformers` did not downgrade/overwrite CUDA `torch`.
- [ ] **Correct depth sign convention:** Verified near objects have *smaller* `d_rel` and shift *faster* under `(0,0) → (1,0)` parallax than far objects!
- [ ] **Valid-circle fisheye masking:** Corners outside the circular fisheye image are excluded from unprojection & warping.
- [ ] **Honest visual check:** Generated `warp_0_to_1.png` and `warp_temporal_pair.png` inspected visually via `read_file`.

### Tier 3 — Human / Lead Approval Gate (Before Starting M3)
Present `docs/archive/milestones/M2_REPORT.md` + `warp_0_to_1.png` + `warp_temporal_pair.png` to the user and confirm:
1. Depth maps look sharp & geometrically consistent (near = small depth, far = large depth).
2. `(0,0) → (1,0)` parallax demo shows believable near-vs-far shift and clean disocclusion masks.
3. Peak VRAM stayed comfortably `< 2,500 MB` and freed cleanly.
4. Explicit green light to plan **M3 (IMU-Seeded Joint Pose & Dual-Fisheye Calibration Solver)**.

---

## 6. Agent Execution Instructions (How to Execute M2 Best)

1. **Execute strictly in phase order:** `M2.P1 → M2.P2 → M2.P3 → M2.P4 → M2.P5`.
2. **Always use `C:\d2m_cache\venv\Scripts\python.exe`** and route `HF_HOME=C:\d2m_cache\hf_cache`.
3. **Protect M0's CUDA stack:** When installing `transformers`, verify `torch==2.7.1+cu128` and `gsplat==1.5.3` remain untouched (`pip install --no-deps` only if pip tries to downgrade torch, otherwise confirm versions immediately after!).
4. **Watch the disparity vs depth sign!** `Depth Anything V2` outputs *relative inverse depth* (bigger value = closer!). Double-check visually on a real image before locking `scale.py`.
5. **Never write heavy depth `.npz` arrays into the git workspace.** Default outputs to `C:\d2m_cache\depth\...`.
6. **2-failure escalation rule:** If `transformers` download, CUDA VRAM budget, or warping geometry fails twice, **STOP**, report the exact error, and escalate.

---

## 7. Exit Gates (Pass / Fail Checklist)

- [ ] `Depth Anything V2` (`Small-hf`, `fp16`) installed cleanly without breaking `torch 2.7.1+cu128` / `gsplat 1.5.3`.
- [ ] Synthetic `(0,0,0) → (1,0,0)` parallax test passes with **`< 0.5 px` reprojection error**; identity warp err **`< 1e-4`**.
- [ ] Depth pass peaks **`< 2,500 MB` VRAM** and frees cleanly on `unload()`.
- [ ] All `208` depth maps (`104` front + `104` rear) + `depth_manifest.json` written for `m1_slice_30s`.
- [ ] `warp_0_to_1.png` and `warp_temporal_pair.png` generated, visually verified, and `t-1 → t` warp stats logged.
- [ ] All M0 + M1 + M2 tests pass (`pytest -v` green, `check_env.ps1` green).
- [ ] `docs/archive/milestones/M2_REPORT.md` written with handoff contract for M3.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| `pip install transformers` attempts to overwrite `torch 2.7.1+cu128` | Abort/pin `torch==2.7.1+cu128` explicitly and verify `torch.cuda.is_available() == True`. |
| Inverted depth sign (sky appears closer than ground/walls) | Fix `disparity → depth` inversion immediately before running batch extraction or warping. |
| Raw fisheye distortion makes `Depth Anything V2` unstable at extreme FOV edges | Test confidence/radius feathering or slightly smaller inner FOV mask (`fov_valid_deg=175–185°`) and document honestly in `M2_REPORT.md`. |
| HuggingFace download blocked or slow | Retry with `Small-hf` (`~99 MB`!) or document mirror/offline cache path cleanly. |
