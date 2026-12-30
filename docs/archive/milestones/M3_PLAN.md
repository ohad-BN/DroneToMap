# M3 Plan — IMU-Seeded Joint Pose & Dual-Fisheye Calibration Solver

> **Status:** Approved / Ready for Execution  
> **Depends On:** M1 (`docs/archive/milestones/M1_REPORT.md` status: **PASS**), M2 (`docs/archive/milestones/M2_REPORT.md` status: **PASS**)  
> **Skills Loaded:** `milestone-planner`, `osv-ingestion-and-telemetry`, `temporal-360-gs-and-warping`  
> **Target VRAM Ceiling:** `< 4,000 MB` (hard project cap: `7,200 MB`)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/BASELINE_DIAGNOSIS.md`, `docs/archive/ARCHITECTURE_SPEC.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M1_REPORT.md`, `docs/archive/milestones/M2_REPORT.md`

### Verified Ground Truth from M1/M2 Visual & Data Inspection
* **Primary Inputs:**
  * `C:\d2m_cache\extracted\m1_slice_30s\manifest.json`: `104` keyframes (`frames 301..1199` approx, `10.0–40.0 s` of `DJI_20261125163318_0005_D.OSV`).
  * Sample ENU positions: `frame 301 -> [5.533, 2.346, 636.642]`, `frame 309 -> [5.946, 2.645, 636.667]`, `frame 345 -> [7.122, 3.463, 636.911]` — **MUST subtract `enu_origin_m` (keyframe 0) so local float32 coordinates stay near `(0, 0, 0)`** (avoiding `~636 m` precision loss!).
  * `imu_highrate.npz`: `1,135,822` normalized quaternions @ **`3,986.1 Hz`**.
  * `C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json`: `208` compressed `float16` depth maps (`768×768`) from `Depth-Anything-V2-Small-hf`.
* **CRITICAL Hardware Geometry Confirmed Visually:**
  * **Stream `0` ("front" / TOP lens)** points **STRAIGHT UP (zenith — sky, clouds, building tops, treetops)**.
  * **Stream `1` ("rear" / BOTTOM lens)** points **STRAIGHT DOWN (nadir — parking lot, cars, stairs, manhole cover, pavement, doors — rich static texture, zero sky!)**.
  * Outer black bezel surrounds the active fisheye circle → restrict features & photometric losses strictly inside **`r <= 0.94 * r_max`**.
  * M2's uncalibrated `t-1 → t` temporal warp increased MAE (`19.74 → 31.83`) specifically because `R_cam_from_body` (top/bottom mounting rotation) was not yet solved! Verifying `t-1 → t` warp MAE **drops** using solved `R_cam_from_body` is a **mandatory M3 mid-check gate**.
* **Venv & Dependency Gap:**
  * `C:\d2m_cache\venv\Scripts\python.exe` (`Python 3.12.10`, `torch 2.7.1+cu128`, `gsplat 1.5.3` patched, `transformers 5.27.1`).
  * `opencv-python-headless` is **not yet installed** in `C:\d2m_cache\venv` — install in `M3.P1.1` **without** touching `torch` or `gsplat`!
* **Legacy Baselines to Beat (Zero Regression Toward `e10`/`e14`!):**
  * `e6` (COLMAP incremental): `62–66 min` (160 frames), `0.13 m` closure, `27.56 dB`.
  * `e10` (naive telemetry): `22 min`, `1.90 m` closure, `-2.84 dB` (indoor height drift + no loop closure).
  * `e14` (GLOMAP + rig): `7.9 min`, `1.30 m` closure, **`0.4°` (~2 px)** orientation error → `-3.47 dB`.

---

## 1. Objective & Scope

Replace the slow 1–5 hour batch COLMAP incremental mapper with a **fast, sub-pixel accurate, IMU-seeded Joint Visual-Inertial-Depth Bundle Adjustment & Dual-Fisheye Calibration Solver** (`d2m-pose`):
1. Model both lenses as a **rigid dual-fisheye rig** (`DualFisheyeRig`) using a differentiable **Kannala-Brandt** fisheye camera model (`theta_d = theta * (1 + k1 * theta^2 + k2 * theta^4)`) with `so(3)` Rodrigues updates.
2. Extract **SIFT / RootSIFT** features inside the valid active circle (`r <= 0.94 * r_max`), prioritizing the **bottom nadir lens** (rich ground/pavement texture) supplemented by the **top zenith lens** (building facades), and match sequentially + across spatial loop-closure candidates using **distortion-free unit-sphere Essential-matrix RANSAC** (`v_j^T E v_i = 0`).
3. Automatically solve the fixed hand-eye mounting rotation **`R_cam_from_body`** for top & bottom lenses by aligning visual relative rotations against ~4 kHz IMU relative rotations (and cross-checking `R_bot ≈ R_flip_180 @ R_top`).
4. Triangulate multi-view feature tracks (cross-checked with M2 metric depth consistency) into sparse 3D landmarks.
5. Run **two-stage Huber-robustified PyTorch/CUDA Bundle Adjustment** minimizing pixel reprojection error + IMU rotation prior ($\lambda_R$) + horizontal ENU prior ($\lambda_{xy}$) + **soft indoor height prior ($\lambda_z \ll \lambda_{xy}, \lambda_R$)** + subtle lens-intrinsics regularization, unlocking shared `(f, cx, cy, k1, k2)` and inter-lens `(R_lr, T_lr)` in Stage B.
6. Verify **`mean_reproj_px < 1.0`**, **`rot_consistency_deg < 0.2°`**, and **warped `t-1 → t` MAE drops below unwarped MAE**!

### Out of Scope (deferred to later milestones)
* 3D Gaussian Splatting training & temporal densification (**M4**).
* Blindspot repair / off-path `Difix3D+` (**M5**).
* Foveated CUDA rendering (**M6**), Backend (**M7**), Frontend (**M8**).
* **COLMAP incremental/global mapper** (explicitly forbidden!).
* Deep-network feature matching training (keep classical SIFT/RootSIFT — zero model training!).

---

## 2. Interface Contracts & Artifacts

| Artifact / CLI | Producer | Consumer | Path / Schema |
|---|---|---|---|
| `src/d2m/pose/schema.py` | M3.P1.2 | M4, M7, M8 | Frozen Pydantic v2 `PoseRigManifest` (`poses.json`, `allow_nan=False`, stores `enu_origin_m`!) |
| `src/d2m/pose/rig.py` | M3.P1.3 | M3, M4 | Differentiable PyTorch `DualFisheyeRig` (Kannala-Brandt, `so(3)` exp map, `r <= 0.94 * r_max`) |
| `src/d2m/pose/features.py` | M3.P2 | M3.P3, M3.P4 | RootSIFT extraction, sequential + loop matching, unit-sphere Essential RANSAC, multi-view tracks |
| `src/d2m/pose/handeye.py` | M3.P3 | M3.P4, M4 | Auto `R_cam_from_body` solver + track triangulation + M2 temporal warp mid-check |
| `src/d2m/pose/ba.py` | M3.P4 | M3.P5 | Two-stage Huber-robustified PyTorch/CUDA Joint Bundle Adjustment |
| `d2m-pose solve` CLI | M3.P5 | Users, M4, M7 | Writes `poses.json`, `cameras.npz`, `sparse_points.npz`, `pose_diagnostics.png`, `pose_benchmark.json` |
| `poses.json` | M3.P5 | **M4, M7, M8** | Centered local SE(3) poses `(R_world_to_body, t_body_world)` + `enu_origin_m` + calibrated dual-fisheye rig + residual stats |
| `cameras.npz` | M3.P5 | M4 (`gsplat`) | Per-frame, per-lens world-to-camera `4×4` matrices + Kannala-Brandt intrinsics `(f, cx, cy, k1, k2)` |
| `sparse_points.npz` | M3.P5 | M4 init | Filtered triangulated 3D landmarks `(xyz [N,3], rgb [N,3], reproj_err [N], obs_count [N])` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M3.P1 — Dependencies, `PoseRigManifest` Schema & Differentiable Dual-Fisheye Rig

#### Sub-Phase M3.P1.1 — Safe `opencv-python-headless` Install & Entrypoint Hook
* **Agenda:**
  1. Install `opencv-python-headless` into `C:\d2m_cache\venv` (immediately verify `torch==2.7.1+cu128` (`cuda=True`), `gsplat==1.5.3` (`patched`), and `transformers==5.27.1` remain untouched!).
  2. `[MODIFY]` `pyproject.toml` — add optional `[pose]` extra (`opencv-python-headless`) and `[project.scripts]` entry `d2m-pose = "d2m.cli.pose_solve:main"`.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 60 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -c "import cv2, torch, gsplat; print('cv2:', cv2.__version__, 'torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gsplat:', gsplat.__version__)"
  ```

#### Sub-Phase M3.P1.2 — `PoseRigManifest` Pydantic Schema
* **Agenda:**
  1. `[NEW]` `src/d2m/pose/schema.py` — strict finite-float Pydantic v2 models (`allow_nan=False`):
     * `LensIntrinsics(lens_id, role, width, height, fov_valid_frac, f, cx, cy, k1, k2)` (`role`: `"top_zenith"` | `"bottom_nadir"`)
     * `LensExtrinsic(lens_id, R_cam_from_body_3x3, t_cam_in_body_m)`
     * `PoseEntry(frame_idx, t_s, local_pos_m, att_wxyz, reproj_error_px, obs_count)`
     * `LoopClosureEdge(frame_i, frame_j, inliers, rot_err_deg)`
     * `PoseSolveStats(mean_reproj_px, p95_reproj_px, rot_consistency_deg, path_closure_horiz_m, path_closure_vert_m, landmark_count, track_count, loop_closures, elapsed_s, peak_vram_mb, warp_mae_before, warp_mae_after)`
     * `PoseRigManifest(schema_version="1.0", source_manifest, enu_origin_m, top_lens, bottom_lens, top_extrinsic, bottom_extrinsic, poses, loop_edges, stats)`
     * `load_pose_manifest(path)`, `save_pose_manifest(manifest, path)`.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_pose_schema.py -v
  ```

#### Sub-Phase M3.P1.3 — Differentiable PyTorch `DualFisheyeRig` (`so(3)` + Kannala-Brandt)
* **Agenda:**
  1. `[NEW]` `src/d2m/pose/rig.py`:
     * `so3_exp(omega [..., 3]) -> R [..., 3, 3]` and `so3_log(R [..., 3, 3]) -> omega [..., 3]` (numerically stable Taylor expansion near $\theta = 0$!).
     * Kannala-Brandt fisheye model:
       * `project_kb(pts_cam [..., 3], f, cx, cy, k1, k2)` → `(uv, radial, valid)` where `theta_d = theta * (1 + k1*theta^2 + k2*theta^4)`.
       * `unproject_kb(uv [..., 2], f, cx, cy, k1, k2, n_iters=6)` → unit bearing vectors `v [..., 3]` (Newton-Raphson inverse for `theta` from `theta_d`, accurate `< 1e-6`).
     * `active_circle_mask(w, h, valid_frac=0.94)` excluding outer black bezel pixels.
     * `DualFisheyeRig` helper composing world-to-camera transform from body pose `(R_bw, t_bw)` + lens extrinsic `(R_cb, t_cb)` and computing initial top (zenith `+Z_body`) / bottom (nadir `-Z_body`) reference frames.
* **VRAM / Runtime Budget:** `< 50 MB` VRAM.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_rig_and_ba.py -k kb -v
  ```

---

### Phase M3.P2 — Spherical Bearing-Vector Features, Matching & Loop-Closure Graph

#### Sub-Phase M3.P2.1 — RootSIFT Extraction & Unit-Sphere Essential RANSAC
* **Agenda:**
  1. `[NEW]` `src/d2m/pose/features.py`:
     * Extracts **SIFT + RootSIFT** (L1-normalize, sqrt) keypoints strictly inside `active_circle_mask(w, h, 0.94)` (optionally suppressing sky/cloud regions on the top lens or simply weighting bottom nadir lens features naturally via its rich static texture).
     * Sequential matching (`t` against `t+1, t+2, t+3`) using BFMatcher + Lowe ratio (`0.75`) + mutual cross-check.
     * Converts matched `(u, v)` pixels to **unit bearing vectors** $\vec{v}_i, \vec{v}_j$ using `unproject_kb` (distortion-free on the unit sphere!).
     * Runs **Essential-matrix RANSAC** (e.g., `cv2.findEssentialMat` on normalized tangent/perspective-projected bearing subset or direct Sampson error on $\vec{v}_j^T E \vec{v}_i = 0$) to reject moving-object/cloud outliers and recover clean relative camera rotation $R_{C_i \to C_j}^{\text{vis}}$.
* **VRAM / Runtime Budget:** `0 MB` VRAM (CPU OpenCV), `< 30–60 s` for `104` keyframes @ `768×768`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_pose_features.py -v
  ```

#### Sub-Phase M3.P2.2 — Spatial Loop-Closure Detection & Multi-View Track Builder
* **Agenda:**
  1. Extend `src/d2m/pose/features.py`:
     * Finds candidate loop pairs `(i, j)` where `|t_j - t_i| >= min_loop_gap_s` (default `5.0 s`) AND horizontal ENU distance `<= loop_radius_m` (default `5.0 m`).
     * Verifies candidates using bearing-vector Essential RANSAC (`inliers >= min_loop_inliers`, default `30`).
     * Merges all verified pairwise matches (bottom lens + top lens + loop edges) via **Union-Find** into consistent multi-view feature tracks `track_id -> [(kf_idx, lens_id, u, v)]` (keeping tracks with `len >= 2`, dropping inconsistent duplicate `(kf_idx, lens_id)` collisions inside a track).
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 15 s`.

---

### Phase M3.P3 — Automatic Hand-Eye Mounting (`R_cam_from_body`) & Initial Triangulation

#### Sub-Phase M3.P3.1 — Hand-Eye Rotation Solver (`R_cam_from_body`)
* **Agenda:**
  1. `[NEW]` `src/d2m/pose/handeye.py`:
     * Given pairs of visual relative rotations $R_{C_t \to C_{t+1}}^{\text{vis}}$ (from M3.P2.1) and IMU relative rotations $R_{B_t \to B_{t+1}}^{\text{imu}}$ (from M1's normalized `att_wxyz` or integrated ~4 kHz `imu_highrate.npz`):
     * Solves the classic hand-eye equation $R_{CB} \cdot R_B^{\text{rel}} = R_C^{\text{rel}} \cdot R_{CB}$ via **rotation-axis Kabsch/SVD** (`R_CB` maps axis $\omega_B \mapsto \omega_C$!) with RANSAC outlier rejection + SO(3) refinement.
     * Solves independently for **bottom (nadir)** and **top (zenith)** lenses; logs the angular discrepancy between `R_bot` and `R_flip_180 @ R_top` (sanity check!).
     * Stores `enu_origin_m` (keyframe 0 ENU position) and outputs initial world-to-camera poses centered near `(0, 0, 0)`.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_handeye.py -v
  ```

#### Sub-Phase M3.P3.2 — Midpoint Triangulation + M2 Temporal Warp Mid-Check Gate
* **Agenda:**
  1. Extend `src/d2m/pose/handeye.py` with vectorized **multi-view ray-midpoint triangulation** producing initial 3D landmarks `(xyz, reproj_err, obs_count)`, culling landmarks with negative/huge depth (`< 0.2 m` or `> 120 m`) or `reproj_err > 10 px`.
  2. **MANDATORY MID-CHECK:** Add helper `verify_temporal_warp_mae_drop(...)` running M2's `warp_frame` on consecutive frames using the solved `R_cam_from_body` (bottom nadir lens!) and verifying **warped MAE < unwarped MAE** — proving directly that the M2 `19.74 → 31.83` mounting-axis mismatch is **SOLVED**!
* **VRAM / Runtime Budget:** `< 250 MB` VRAM, `< 5 s`.

---

### Phase M3.P4 — Joint Visual-Inertial-Depth Bundle Adjustment (PyTorch / CUDA)

#### Sub-Phase M3.P4.1 — Huber-Robustified Joint BA Objective
* **Agenda:**
  1. `[NEW]` `src/d2m/pose/ba.py`:
     * Parameterizes poses in local centered ENU frame via `(delta_omega_i [3], t_body_i [3])` around IMU initial poses, 3D landmarks `X_j [3]`, rig extrinsics `(delta_omega_top, delta_omega_bot, t_lr_offset)`, and shared lens intrinsics `(f, cx, cy, k1, k2)`.
     * **Loss function:**
       $$\mathcal{L} = \underbrace{\text{Huber}_\delta\big(\pi_{KB}(X_j) - u_{ij}\big)}_{\text{dual-fisheye reproj}} + \lambda_R \|\text{so3\_log}(R_i R_{i,\text{imu}}^T)\|^2 + \lambda_{xy} \|t_i^{xy} - t_{i,\text{imu}}^{xy}\|^2 + \lambda_z \|t_i^z - t_{i,\text{imu}}^z\|^2 + \lambda_{\text{reg}} \mathcal{L}_{\text{intrinsics}}$$
       with **strictly soft height prior ($\lambda_z \ll \lambda_{xy}, \lambda_R$)** so indoor height drift (`1.3–1.4 m`) corrects smoothly under visual + loop-closure constraints!
     * Uses `float64` (or careful `float32` centered near origin) with `VRAMTracker(limit_mb=4000.0)` and explicit `release_cuda_cache()`.

#### Sub-Phase M3.P4.2 — Two-Stage Optimization, Outlier Filtering & Metrics
* **Agenda:**
  1. **Stage A (Rigid Rig Polish):** Fix lens intrinsics `(f, cx, cy, k1, k2)` & `t_lr = 0`; optimize poses + 3D landmarks + `R_cb` (Adam warmup → L-BFGS / fine Adam).
  2. **Outlier Pruning:** Drop observations with reprojection error `> 3.0 px` and landmarks with `< 2` surviving observations.
  3. **Stage B (Full Rig Calibration Polish):** Unlock shared `(f, cx, cy, k1, k2)` and small inter-lens `(delta_R_lr, T_lr)` with gentle regularization; polish until convergence.
  4. Compute & return exact diagnostics: `mean_reproj_px`, `p95_reproj_px`, `rot_consistency_deg` (relative IMU vs BA rotation delta p50/p95), `path_closure_horiz_m`, `path_closure_vert_m`, `landmark_count`, `peak_vram_mb`.
* **VRAM / Runtime Budget:** **`< 4,000 MB` peak VRAM** (expected `< 1,000 MB` on 104 keyframes!).
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_rig_and_ba.py tests\cuda\test_ba_cuda_vram.py -v
  ```

---

### Phase M3.P5 — Standalone `d2m-pose` CLI, Diagnostics & Real `m1_slice_30s` Run

#### Sub-Phase M3.P5.1 — CLI Entrypoint, Exporters & Diagnostic Plots
* **Agenda:**
  1. `[NEW]` `src/d2m/cli/pose_solve.py`:
     * `d2m-pose solve <manifest.json> --depth <depth_manifest.json> --out <dir> [--work-res 768] [--loop-radius 5.0] [--soft-height-weight 0.05] [--device cuda:0]`
     * Writes:
       * `poses.json` (`PoseRigManifest`)
       * `cameras.npz` (`w2c_top [N,4,4]`, `w2c_bot [N,4,4]`, `frame_idx [N]`, `enu_origin_m [3]`, intrinsics arrays)
       * `sparse_points.npz` (`xyz [M,3]`, `rgb [M,3]`, `reproj_err [M]`, `obs_count [M]`)
       * `pose_diagnostics.png` (optional matplotlib: raw IMU vs refined ENU trajectory XY, height profile before/after BA, reprojection error histogram, **before/after temporal warp comparison!**)
       * `pose_benchmark.json` (`BenchmarkRecord` compatible with `d2m.bench.compare`).
  2. Reinstall editable `d2m` inside `C:\d2m_cache\venv` so `C:\d2m_cache\venv\Scripts\d2m-pose.exe` works standalone.
* **VRAM / Runtime Budget:** `< 4,000 MB` peak VRAM, target **`< 1–3 min`** total on `m1_slice_30s` (`104` keyframes!).

---

### Phase M3.P6 — Review Level, Full 5-Layer Verification & M4 Handoff Closeout

#### Sub-Phase M3.P6.1 — Execute Full 5-Layer Test Suite
* Run all commands in Section 4 (`L1`–`L5`), including real `d2m-pose solve` on `m1_slice_30s` and `d2m.bench.compare` against `e6`.

#### Sub-Phase M3.P6.2 — Complete 3-Tier Review Level
* Execute every checklist item in Section 5, including **visual inspection** of `pose_diagnostics.png` (and temporal warp alignment image!) via `read_file`.

#### Sub-Phase M3.P6.3 — Author `docs/archive/milestones/M3_REPORT.md`
* Document solved `R_cam_from_body` (top & bottom), calibrated `(f, cx, cy, k1, k2)`, `mean_reproj_px`, `rot_consistency_deg`, `warp_mae_before → warp_mae_after`, `peak_vram_mb`, elapsed wall time vs COLMAP `62–66 min`, and frozen `poses.json` / `cameras.npz` / `sparse_points.npz` paths for **M4**.

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit** | `pytest tests/unit/test_pose_schema.py tests/unit/test_pose_features.py tests/unit/test_handeye.py -v` | `PoseRigManifest` finite JSON hygiene, active circle mask (`0.94`), Union-Find track builder dedup, hand-eye Kabsch synthetic recovery | **100% pass** (plus all 53 M0–M2 tests green!) |
| **L2 — Math / Geom** | `pytest tests/math/test_rig_and_ba.py -v` | Kannala-Brandt `unproject_kb(project_kb(X))` round-trip **`< 1e-3 px`**; `so3_exp`/`so3_log` identity & near-zero stability; autograd vs finite-diff Jacobian; **synthetic perturbation recovery** (`±2°` rot, `±0.2 m` trans, `±1.5°` inter-lens offset) | Recovers **`< 0.1°` rot / `< 0.02 m` trans** |
| **L3 — CUDA & VRAM** | `pytest tests/cuda/test_ba_cuda_vram.py -v` | Joint BA runs on `RTX 4070` with finite gradients, **`peak_vram_mb < 4,000 MB`**, VRAM released cleanly after solve | Exit `0`, `< 4,000 MB` |
| **L4 — Real `.OSV` Integration** | `d2m-pose solve` on `m1_slice_30s` (`104` keyframes) + `tests/integration/test_pose_real.py` | Valid `poses.json`, `cameras.npz`, `sparse_points.npz`; **`mean_reproj_px < 1.0`**; **`rot_consistency_deg < 0.2°`**; solved `R_cam_from_body` makes **temporal warp MAE DROP below unwarped MAE**! | Exit `0`, gates met |
| **L5 — Baseline Regression** | `d2m.bench.compare` `pose_benchmark.json` vs `e6` + full `pytest -v` + `check_env.ps1` | Pose solve dramatically faster than legacy `e6` (`62–66 min` COLMAP) with zero regression on M0–M2 | All tests green, `OVERALL : PASS` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
All must exit **`0`**:
1. `& "C:\d2m_cache\venv\Scripts\d2m-pose.exe" solve "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --depth "C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json" --out "C:\d2m_cache\poses\m3_slice_30s" --work-res 768`
2. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v` (all M0 + M1 + M2 + M3 tests green)
3. `& "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.compare "C:\d2m_cache\poses\m3_slice_30s\pose_benchmark.json" --baseline e6 --markdown`
4. `scripts\check_env.ps1` (`OVERALL : PASS`)

### Tier 2 — Agent Self-Review & Architectural Audit Checklist
- [ ] **Zero COLMAP usage** anywhere in `src/d2m/`.
- [ ] **ENU origin centered** around keyframe 0 (`enu_origin_m` preserved in `poses.json` for exact restoration).
- [ ] **Soft indoor height prior verified** ($\lambda_z \ll \lambda_{xy}, \lambda_R$).
- [ ] **Top (zenith) / bottom (nadir) dual-fisheye mounting solved & cross-checked** (`R_bot ≈ R_flip_180 @ R_top`).
- [ ] **Active circle mask (`r <= 0.94 * r_max`)** prevents black-bezel keypoints/edges from corrupting BA.
- [ ] **M2 warp mid-check passed:** `warp_mae_after < warp_mae_before` (proves real geometric alignment!).
- [ ] **No `torch`/`gsplat` downgrade** after installing `opencv-python-headless`.
- [ ] **Sub-pixel pose quality:** `mean_reproj_px < 1.0`, `rot_consistency_deg < 0.2°` (beating `e14`'s `0.4°`).

### Tier 3 — Human / Lead Approval Gate (Before Starting M4)
Present `docs/archive/milestones/M3_REPORT.md` + `pose_diagnostics.png` to the user and confirm:
1. Trajectory XY & height profile look smooth and physically believable.
2. Solved `R_cam_from_body` matches the top/bottom camera orientation visually (warped `t-1 → t` aligns!).
3. Reprojection error (`< 1.0 px`), rotation consistency (`< 0.2°`), and wall time decisively beat legacy COLMAP (`62–66 min`) and `e10`/`e14`.
4. Explicit green light to plan **M4 (Native Dual-Fisheye / Spherical Temporal 3DGS Engine on CUDA / `gsplat`)**.

---

## 6. Agent Execution Instructions (How to Execute M3 Best)

1. **Execute strictly in phase order:** `M3.P1 → M3.P2 → M3.P3 → M3.P4 → M3.P5 → M3.P6`.
2. **Always use `C:\d2m_cache\venv\Scripts\python.exe`** and route all outputs to `C:\d2m_cache\poses\...` (never clutter the git workspace).
3. **Protect M0/M2 packages:** Immediately confirm `torch 2.7.1+cu128`, `gsplat 1.5.3` (`patched`), and `transformers 5.27.1` stay intact after installing `opencv-python-headless`.
4. **Center coordinates immediately!** `up_m` on `0005_D.OSV` is `~636.6 m`; subtract `enu_origin_m` before creating PyTorch tensors so float32 math has full sub-millimeter precision.
5. **Leverage the bottom (nadir) lens first** for feature tracking & hand-eye rotation (rich static parking-lot texture, zero moving clouds/sky!).
6. **STOP AND ESCALATE (do NOT push into M4!)** if:
   * `mean_reproj_px > 1.5 px` or `rot_consistency_deg > 0.3°` after Stage B BA, OR
   * temporal warp MAE fails to improve after solving `R_cam_from_body`, OR
   * the same verification step fails twice.

---

## 7. Exit Gates (Pass / Fail Checklist)

- [ ] `opencv-python-headless` installed cleanly without touching `torch`/`gsplat`/`transformers`.
- [ ] Synthetic perturbation recovery test passes (**`< 0.1°` rot / `< 0.02 m` trans**); Kannala-Brandt round-trip **`< 1e-3 px`**.
- [ ] Real `R_cam_from_body` solved automatically; top/bottom cross-check logged; **temporal warp MAE drops below unwarped MAE**.
- [ ] Real `m1_slice_30s` (`104` keyframes): **`mean_reproj_px < 1.0`**, **`rot_consistency_deg < 0.2°`**, **`peak_vram_mb < 4,000 MB`**, runtime dramatically faster than COLMAP.
- [ ] `poses.json`, `cameras.npz`, `sparse_points.npz`, `pose_diagnostics.png`, and `pose_benchmark.json` written and valid.
- [ ] All M0–M3 tests pass (`pytest -v` green, `check_env.ps1` green).
- [ ] 3-Tier Review Level complete; `docs/archive/milestones/M3_REPORT.md` written with handoff contract for M4.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| Top lens (`0`) has too few static features (mostly sky/clouds) | Lean on bottom nadir lens (`1`) for primary tracking/hand-eye and use top lens only for high-confidence building-facade tracks. |
| Hand-eye `R_cam_from_body` has ambiguous rotation if drone flew purely straight (no yaw/roll excitation) | Inspect `m1_slice_30s` yaw excitation (already saw `att` rotate from `0.439` to `0.516` in frames `301→345`!); widen window or seed from known zenith/nadir prior + optimize directly in Stage A BA. |
| `0005_D.OSV` `30 s` slice is an open line (`start_end_horiz=17.55 m` on full flight — zero loop closures inside 30 s) | Handle `loop_closures = 0` gracefully on non-looping slices; verify loop-closure code on synthetic round-trip test in L1/L2 and document honestly in `M3_REPORT.md`. |
| Joint BA diverges when unlocking `k1, k2` too early | Keep Stage A intrinsics fixed and add gentle L2 regularization on `k1, k2` + `T_lr` in Stage B. |
