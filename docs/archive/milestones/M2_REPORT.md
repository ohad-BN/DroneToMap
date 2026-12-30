# M2 Completion Report — Pre-Trained Depth & `(0,0) → (1,0)` Parallax Warping Engine

> **Status:** PASS WITH IMPORTANT CALIBRATION FINDING FOR M3  
> **Date:** 2026-12-23  
> **Plan Ref:** `docs/archive/milestones/M2_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,188 MiB`, driver `621.47`)

---

## 1. Summary of Changes

* **Dependencies (`M2.P1.1`):** Installed `transformers==5.27.1`, `huggingface_hub==2.8.0`, `safetensors==0.8.0` into `C:\d2m_cache\venv` without touching `torch==2.7.1+cu128` (`cuda=True`) or `gsplat==1.5.3` (`opacity_reset=patched`). Model cache routed to ASCII `C:\d2m_cache\hf_cache`.
* **Frozen `fp16` Depth Runner (`M2.P1.2`):** `src/d2m/depth/model.py` — `DepthAnythingV2Runner` (`Small-hf`, `float16`, `torch.inference_mode()`, CPU→GPU streaming, `disparity_to_rel_depth` sign helper, explicit `unload()` + `release_cuda_cache()`, `DepthManifest` schema).
* **Dual-Fisheye & Spherical Ray Math (`M2.P2.1`):** `src/d2m/depth/rays.py` — equidistant fisheye `build_fisheye_rays`, `project_fisheye`, `unproject_fisheye`, valid-circle FOV mask, and equirectangular round-trip helpers.
* **Metric Scale & Parallax Warper (`M2.P3`):**
  * `src/d2m/depth/scale.py` — positive bounded metric depth conversion anchored on median depth (never relying on drifting indoor height).
  * `src/d2m/depth/warp.py` — exact Z-buffer `(0,0) → (1,0)` rigid warper returning `warped_rgb`, `warped_depth`, `valid_mask`, `consistency_mask`, `disocclusion_mask`, and `stats`.
* **Standalone CLI (`M2.P4`):** `src/d2m/cli/warp_demo.py` registered as `d2m-warp` (`depth` + `demo` subcommands) in `pyproject.toml`.
* **Tests Added:**
  * L1: `tests/unit/test_depth_model_logic.py`
  * L2: `tests/math/test_rays_and_warp.py`
  * L3: `tests/cuda/test_depth_vram.py`

---

## 2. Real-Data Execution Results (`m1_slice_30s`, `104` Front + `104` Rear = `208` Maps)

* **Depth Pass (`d2m-warp depth`):**
  * Model: `depth-anything/Depth-Anything-V2-Small-hf` (`float16`, `768×768`)
  * Wall time: **`102.19 s`** (`0.49 s/image` including disk JPEG read & compressed `float16` `.npz` write)
  * Peak VRAM: **`156.52 MB`** (budget: `< 2,500 MB`; cleanly freed on `unload()`)
  * Output manifest: `C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json`
* **Parallax Demo (`d2m-warp demo`, frames `301 → 309`, `elapsed=1.578 s`):**
  * **Synthetic `(0,0,0) → (1,0,0)` (`warp_0_to_1.png`):** `valid = 98.24%` (`455,163 px`), `disocclusion = 1.76%` (`8,141 px`). **Visually verified:** near building and tree crown shift cleanly with real parallax while clouds stay locked; red disocclusion mask traces the exact occluded regions behind the tree and outer FOV edge!
  * **Temporal `t-1 → t` (`warp_temporal_pair.png`):** `valid = 99.29%`, `consistency = 50.98%`, `MAE unwarped = 19.741 → MAE warped = 31.829` (**honest finding below!**).

---

## 3. Critical Visual Review Discovery for M3

Visual inspection of `warp_0_to_1.png` and `warp_temporal_pair.png` immediately revealed a **crucial hardware geometry fact about the DJI Avata 360**:
* **Stream `0` ("front") fisheye points UP toward the sky** (zenith-facing top/bottom dual-fisheye mounting, **not** horizontal front/back!).
* Therefore, applying the raw aircraft body ENU attitude/position delta directly to camera `(x, y, z)` without the fixed **camera-to-body mounting rotation `R_cam_from_body`** rotated/translated along the wrong axis — explaining why `mae_warped_rgb` increased (`19.74 → 31.83`) even though the depth map & `(0,0) → (1,0)` synthetic warp are sharp and geometrically accurate!
* **Action for M3:** Explicitly include **`R_cam_from_body`** (top/bottom dual-fisheye mounting extrinsic) + dual-fisheye inter-lens extrinsic **`(R_lr, T_lr)`** inside M3's IMU-seeded joint pose & calibration solver.

---

## 4. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| **L1 Unit** | `pytest -v` (`test_depth_model_logic.py` + M0/M1 unit tests) | **PASS** | Sign convention, clamping, round-trip clean |
| **L2 Math/Geom** | `pytest tests/math/ -v` | **PASS** | Round-trip `< 1e-3 px`, identity warp exact, near shifts `> 3.5×` faster than far |
| **L3 CUDA/VRAM** | `test_depth_vram.py` + `d2m-warp depth` + `check_env.ps1` | **PASS** | Peak **`156.52 MB`** (`< 2,500 MB`), freed cleanly; `check_env` `OVERALL : PASS` |
| **L4 Real `.OSV` Integration** | `d2m-warp depth` + `d2m-warp demo` on `m1_slice_30s` | **PASS** | `208` `.npz` depth maps + visually verified `warp_0_to_1.png` |
| **L5 Baseline Regression** | Full `pytest -v` (M0 + M1 + M2) + `check_env.ps1` | **PASS** | **`53 passed in 22.67s`**, `torch 2.7.1+cu128` & `gsplat 1.5.3` patched intact |

---

## 5. Exit Gates Checklist

- [x] `Depth Anything V2` (`Small-hf`, `fp16`) installed without breaking `torch 2.7.1+cu128` / `gsplat 1.5.3`.
- [x] Synthetic `(0,0,0) → (1,0,0)` parallax test passes; round-trip `< 1e-3 px`; identity warp exact.
- [x] Depth pass peaks **`156.52 MB < 2,500 MB`** VRAM and frees cleanly on `unload()`.
- [x] All `208` depth maps (`104` front + `104` rear) + `depth_manifest.json` written for `m1_slice_30s`.
- [x] `warp_0_to_1.png` and `warp_temporal_pair.png` visually inspected; real camera mounting discovery logged for M3.
- [x] All 53 M0 + M1 + M2 tests pass; `check_env.ps1` passes.
- [x] `M2_REPORT.md` written with handoff contract for M3.

---

## 6. Handoff Notes for M3 (`IMU-Seeded Joint Pose & Dual-Fisheye Calibration Solver`)

* **Primary Inputs:**
  * `C:\d2m_cache\extracted\m1_slice_30s\manifest.json` (104 keyframes, ENU poses, normalized quaternions, `imu_highrate.npz` @ `3,986.1 Hz`)
  * `C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json` (208 compressed `float16` depth maps @ `768×768`)
* **Critical M3 Design Note:** Stream `0` faces **zenith (UP)** and Stream `1` faces **nadir (DOWN)** — solve/estimate the fixed `R_cam_from_body` mounting transform plus inter-lens `(R_lr, T_lr)` jointly with per-frame poses `(R_t, T_t)` (and keep soft indoor height prior $\lambda_z \ll \lambda_{xy}, \lambda_R$).
* **Minor Warning Logged:** `transformers 5.27.1` prints deprecation notice for `torch_dtype` → use `dtype=` in future cleanup.
* **Recommended Next Step:** Ask to **plan M3** (`docs/archive/milestones/M3_PLAN.md`) using `.agents/skills/milestone-planner/SKILL.md` and `.agents/skills/temporal-360-gs-and-warping/SKILL.md`.
