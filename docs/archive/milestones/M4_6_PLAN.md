# M4.6 Plan — Noise-Free Depth-Consensus Physics, Object OBB Hitboxes & Strictly Occluded Precision Outlines

> **Status:** Completed (`PASS WITH CAVEATS` — see `docs/archive/milestones/M4_6_REPORT.md`)  
> **Depends On:** M4.5 (`V4_STRESS_TEST_REVIEW.md`, verified green at `c46752a` on `features`)  
> **Branch:** `features` (merge-safe with `unified-engine`)  
> **Target VRAM Ceiling:** `< 1,800 MB` (Stage 1 geometry consensus) / `< 2,500 MB` (optional Stage 3 OWLv2 semantic labeling, sequential unload — hard project cap: `7,200 MB`)

---

## 1. Objective & Scope

### User Problem Statement
After live-testing V4 (`M4.1`–`M4.5`), two core flaws were identified in physics mapping and hitbox visualization:
1. **Noisy Hitboxes & Floating Mid-Air Polygons:** `src/d2m/collision/voxel_grid.py` (`build_collision_grid`) currently voxelizes raw 3DGS Gaussian centers (`opacity > 0.50`, `scale_max < 1.0`, cluster size `>= 50`, dilation `1`). Semi-transparent floaters, shiny-floor mirrors, and noisy grazing-angle Gaussians survive directly into `collision_grid.bin`, generating random mid-air polygons and inaccurate walls.
2. **Confusing X-Ray See-Through Visualization:** The current Fresnel X-Ray translucent fill in `frontend/src/viewer/hitboxShaders.ts` lets background object/wall hitboxes bleed through foreground walls and objects. The user requires **crisp, strictly occluded precision outlines only** — if Object B is behind Object A or a wall, Object B's hitbox outline MUST NOT show through.

### In Scope
- **Pipeline Stage 1 (Geometry — Noise-Free Occupancy):** New `src/d2m/collision/depth_consensus.py` implementing multi-view depth-spread + grazing-angle consensus via `gsplat` (adapted cleanly from the proven recipe in `src/d2m/gs/floor_plan.py`), explicitly **giving up / discarding** uncertain regions instead of guessing geometry. Includes a pure-CPU fallback (Statistical Outlier Removal + ray carving) for macOS / CPU-only / Spirula compatibility.
- **Pipeline Stage 2 (Structure & Objects — Planar Walls + OBB Hitboxes):** New `src/d2m/collision/object_extractor.py` separating flat structural planes (floor, ceiling, walls) via iterative RANSAC and extracting discrete non-planar interior objects as tight 2.5D Oriented Bounding Boxes (`hitboxes.json`, `type: "obb"`, `kind: "obstacle"`). Uses only already-installed `numpy`, `scipy`, and `cv2`.
- **Pipeline Stage 3 (Optional Local AI Semantic Labeling):** New `src/d2m/collision/semantic_labeler.py` opt-in via `--semantic-ai`, using local open-source **OWLv2** (`google/owlv2-base-patch16-ensemble` via already-installed `transformers` + `torch`) to project 2D detections from `frames_index.json` keyframes onto extracted 3D OBBs for semantic labels (`chair`, `table`, `desk`, `sofa`, `pillar`, `door`, `cabinet`, `car`, etc.).
- **CLI Integration (No 3DGS Re-Train Required):** Extend `src/d2m/collision/cli.py` with `--mode consensus|legacy`, `--extract-objects`, and `--semantic-ai` flags so existing rendered scenes can be upgraded in seconds without re-running 3DGS training.
- **Frontend Strictly Occluded Outlines (Zero X-Ray Default):** Refactor `frontend/src/viewer/hitboxShaders.ts`, `frontend/src/viewer/simOverlay3d.ts`, `frontend/src/components/HitboxLegend.tsx`, and `frontend/src/pages/ViewerPage.tsx` to use **Two-Pass Hardware Depth-Prepass Occlusion** with default render style `"outline"` (`"outline" | "solid"`), removing the confusing X-Ray default and fixing unrotated OBB occluders in `updateOccluders()`.

### Out of Scope (Deferred / Untouched)
- Full 3DGS / Spirula Studio trainer changes or re-training pipelines.
- Replacing the core physics solver (`collisionWorld.ts` / `flightPhysics.ts`).
- Cloud VLM / paid external API integrations.
- Live WebGL rendering of arbitrary non-convex triangle meshes per object (tight 2.5D OBBs provide clean, crisp architectural outlines and exact collision alignment).
- Any edits to `unified-engine`-owned files (see Section 5).

---

## 2. Research & Architecture Trade-off Analysis

### Why NOT Cloud OpenAI Vision APIs (e.g., GPT-4o)?
| Criterion | Cloud OpenAI API (GPT-4o) | Local Open-Source AI (OWLv2 / SAM 2) | Multi-View Depth-Spread Consensus + RANSAC |
|---|---|---|---|
| **Metric 3D Accuracy** | Poor — returns 2D text/approximate boxes with no metric depth or 3D rotation | High for 2D masks/boxes; still needs 3D depth to lift into OBBs | **Exact** — directly measures 3DGS rendered depth `E[z]` and variance `std(z)` |
| **Gaussian Noise Rejection** | Blind — cannot tell if a region has high depth variance or grazing-angle splats | Blind to Gaussian uncertainty unless paired with depth spread | **Native** — explicitly discards `spread > 0.08 m`, `alpha < 0.85`, grazing `|n·v|` |
| **VRAM / Hardware** | Cloud (0 local VRAM) | `< 2.5 GB` VRAM (OWLv2, already installed via `transformers`) | `< 1.8 GB` VRAM (GPU `gsplat`) or CPU fallback (`scipy`) |
| **Cost & Offline Support** | Paid per frame, requires API key, breaks offline/local-first | **Free, local, offline-capable** | **Free, local, offline-capable** |
| **Cross-OS / Engine-Agnostic** | HTTP | PyTorch CPU/CUDA/MPS | CUDA `gsplat` + pure-CPU `scipy` fallback for Spirula/macOS |

### Verdict: 3-Stage Hybrid Pipeline + Two-Pass Depth-Prepass Outlines
- **Stage 1 (Geometry):** Multi-View Depth-Spread + Grazing-Angle Consensus eliminates mid-air floaters by only accepting voxels seen consistently (`>= 3` camera stops) with sharp depth (`spread <= 0.08 m`), high opacity (`alpha >= 0.85`), and non-grazing incidence angle (`|dot(n, v)| >= cos(68°) ≈ 0.37`), while carving free space along every confirmed camera ray. **When angles or Gaussian depth get noisy, it deliberately gives up and leaves the voxel empty.**
- **Stage 2 (Structure & Objects):** Pure geometric RANSAC strips dominant flat structural planes (floor, ceiling, flat walls), then `scipy.ndimage.label` clusters remaining interior solid geometry and fits tight 2.5D OBBs via `cv2.minAreaRect` + robust Z percentiles (`p5..p95`). Zero new dependencies.
- **Stage 3 (Optional Semantic AI):** When `--semantic-ai` is passed, local open-source **OWLv2** (`google/owlv2-base-patch16-ensemble`) labels the extracted 3D OBBs from `frames_index.json` keyframes, then unloads immediately.
- **Stage 4 (Viewer — Zero X-Ray):** Two-Pass Hardware Depth-Prepass renders the clean wall mesh + rotated OBBs depth-only (`colorWrite: false, depthWrite: true`) at `renderOrder = 0` with positive `polygonOffset`, then renders crisp `THREE.EdgesGeometry` crease lines (`depthTest: true, depthWrite: false`) at `renderOrder = 2`. Background objects/walls behind foreground geometry are **100% occluded by the GPU Z-buffer**.

---

## 3. Environment & Dependency Check (Verified)
Already installed in `C:\d2m_cache\venv\Scripts\python.exe`:
- `numpy`: **Yes**
- `scipy`: **Yes**
- `cv2`: **Yes**
- `torch`: **Yes**
- `gsplat`: **Yes**
- `transformers`: **Yes**
- `PIL`: **Yes**
- `sklearn` / `open3d` / `trimesh` / `sam2` / `ultralytics`: **No** (none required for Phases 4.6.1–4.6.4; zero new heavy installs!).

---

## 4. Interface Contracts & Artifacts
| Artifact / Interface | Producer | Consumer | Path / Schema |
|---|---|---|---|
| Noise-free `collision_grid.bin` + `collision_meta.json` | `depth_consensus.py` (via `d2m-collision build`) | Viewer (`collisionWorld.ts`), `voxelMesher.ts` | Existing `zlib_packbits_xmajor_msb` + additive `stats.mode`, `stats.discarded_noise_pct`, `stats.planes_found`, `stats.objects_extracted` |
| Object & obstacle OBBs `hitboxes.json` | `object_extractor.py` + optional `semantic_labeler.py` | Viewer (`collisionWorld.ts`, `simOverlay3d.ts`, `HologramOverview3D.tsx`) | Existing `HitboxesFile` v1.0 (`type: "obb"`, `kind: "obstacle"`, `center`, `size`, `quat_wxyz`, `label`) |
| `HitboxRenderStyle` | `frontend/src/viewer/hitboxShaders.ts` | `simOverlay3d.ts`, `HitboxLegend.tsx`, `ViewerPage.tsx` | `"outline" \| "solid"` (default `"outline"`, replacing `"xray"`) |

---

## 5. Merge-Safety & Cross-OS Isolation Table
| Directory / File Group | Status in M4.6 | Owner / Conflict Risk |
|---|---|---|
| `src/d2m/collision/` (new modules + `cli.py`) | **Modified / Added** | Ohad (`features`) — zero conflict with `unified-engine` |
| `frontend/src/viewer/hitboxShaders.ts`, `simOverlay3d.ts` | **Modified** | Ohad (`features`) — browser-native WebGL2/Three.js |
| `frontend/src/components/HitboxLegend.tsx`, `pages/ViewerPage.tsx` | **Modified** | Ohad (`features`) — UI only |
| `native/` | **Untouched** | Einav (`unified-engine`) |
| `src/d2m/gs/` (`floor_plan.py`, `trainer.py`, `native_engine.py`) | **Untouched** | Einav (`unified-engine`) — recipe reused cleanly in `src/d2m/collision/` |
| `src/d2m/foveated/` | **Untouched** | Einav (`unified-engine`) |
| `src/d2m/api/worker.py`, `src/d2m/api/tiers.py` | **Untouched** | Einav (`unified-engine`) |
| `scripts/`, `start.bat` | **Untouched** | Einav (`unified-engine`) |

---

## 6. Phases, Sub-Phases & Execution Agenda

### Phase M4.6.P1 — Noise-Free Multi-View Depth-Spread & Grazing-Angle Consensus (`src/d2m/collision/depth_consensus.py`)
#### Sub-Phase M4.6.P1.1 — GPU Multi-View Depth-Spread Consensus Engine
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/depth_consensus.py`:
     - `ConsensusConfig` dataclass: `voxel_m=0.20`, `stop_spacing_m=0.50`, `face_px=256`, `reach_m=8.0`, `min_alpha=0.85`, `max_spread_m=0.08`, `open_spread_m=0.35`, `max_incidence_deg=68.0`, `min_views=3`, `min_group=40`, `tube_radius_m=0.55`, `margin_m=10.0`.
     - Render 6-face cubemaps (4 horizontal + down + up) along subsampled `path.json` stops using `gsplat.rasterization` (reusing the `E[z]` / `E[z^2]` formula proven in `src/d2m/gs/floor_plan.py`, zero edits to `src/d2m/gs/`).
     - Compute per-pixel `spread = sqrt(max(E[z^2] - E[z]^2, 0))` and surface normal `n` via cross product of central depth gradients (`du`, `dv`) in camera space.
     - **Give-up / noise-discard gate:** drop any pixel where `alpha < min_alpha`, `spread > max_spread_m`, `dist > reach_m`, or grazing angle `|dot(n, view_dir)| < cos(radians(max_incidence_deg))` (`≈ 0.37`). Log `% discarded` diagnostics.
     - Carve free space along confirmed rays (`spread < open_spread_m`) to erase mid-air floaters between camera and surface.
     - Require `>= min_views` agreeing camera stops per solid voxel; apply `scipy.ndimage.binary_opening` (1 pass, removes stray spikes) + connected-component pruning (`min_group`) + guaranteed-free `tube_mask` around `path.json`.
  2. Export `build_consensus_collision_grid(...) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]` matching the return contract of `build_collision_grid`.
- **VRAM / Runtime Budget:** `< 1,800 MB` VRAM peak; `< 8 s` on a typical 60–120 stop indoor/outdoor scene on RTX 4070.
- **Verification Command:** `pytest tests/unit/test_depth_consensus.py`

#### Sub-Phase M4.6.P1.2 — Pure-CPU Cross-OS / Spirula Fallback
- **Agenda:**
  1. In `src/d2m/collision/depth_consensus.py`, implement `build_cpu_sor_collision_grid(...)`:
     - When CUDA / `gsplat` is unavailable (or `--cpu-only`), filter PLY points using `scipy.spatial.cKDTree` Statistical Outlier Removal (`k=16`, keep `mean_dist <= mu + 1.5 * sigma`), strict `min_opacity=0.65`, `max_scale_m=0.60`, ray-carving free space from `path.json` stops to nearest solid hits, `binary_opening`, and `drop_small_groups`.
  2. Unit tests `tests/unit/test_depth_consensus.py` testing: (a) synthetic noisy floating cloud is carved away, (b) grazing-angle surface pixels are rejected by `max_incidence_deg`, (c) high depth-spread pixels are discarded, (d) multi-view consensus keeps only `>= 3` view hits, (e) CPU SOR fallback removes isolated floaters deterministically.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 5 s` CPU for 100k points.
- **Verification Command:** `pytest tests/unit/test_depth_consensus.py`

---

### Phase M4.6.P2 — RANSAC Planar Wall Separation & Object OBB Extraction (`src/d2m/collision/object_extractor.py`)
#### Sub-Phase M4.6.P2.1 — Iterative Structural Plane Fitting (Floor / Ceiling / Walls)
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/object_extractor.py`:
     - `extract_structural_planes(voxel_pts_enu, *, max_planes=12, dist_thresh_m=0.18, min_inliers=120, n_iters=250, seed=42)` using pure `numpy` vectorized RANSAC.
     - Classify each plane by normal alignment with ENU `+Z`: `|nz| > 0.85` → `floor`/`ceiling`; `|nz| < 0.25` → vertical `wall`; return `(planes, residual_non_planar_mask)`.
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 1.5 s` CPU.
- **Verification Command:** `pytest tests/unit/test_object_extractor.py`

#### Sub-Phase M4.6.P2.2 — Discrete Object Clustering & Tight 2.5D OBB Fitting
- **Agenda:**
  1. In `src/d2m/collision/object_extractor.py`, implement `extract_object_obbs(grid, origin, voxel_m, residual_mask, *, min_voxels=15, min_height_m=0.25, max_footprint_m=12.0, min_volume_m3=0.04) -> list[HitboxItem]`:
     - Cluster non-planar residual solid voxels via `scipy.ndimage.label` (26-connectivity).
     - Reject specks/noise below `min_voxels`, `min_height_m`, or `min_volume_m3`, and huge merged walls exceeding `max_footprint_m`.
     - Fit tight yaw-rotated 2.5D rectangle in ENU XY using `cv2.minAreaRect` + robust Z extent (`p5..p95` percentile to strip stray vertical noise).
     - Convert yaw angle to unit-normalized `quat_wxyz = [cos(yaw/2), 0, 0, sin(yaw/2)]` (strictly validated by `HitboxItem`).
     - Merge/export via existing `write_hitboxes()` to `hitboxes.json` (preserving any user-authored `nofly` / manual boxes if present with `"manual_"` prefix).
  2. `[NEW]` `tests/unit/test_object_extractor.py` testing: synthetic room (floor + 4 walls + rotated chair/table boxes) separates planes cleanly, recovers OBB center/size/yaw within tolerance (`< 0.25 m`, `< 8°`), discards 1–5 voxel noise specks, and produces valid unit quaternions (`|q| = 1.0 ± 1e-6`).
- **VRAM / Runtime Budget:** `0 MB` VRAM; `< 1.0 s` CPU.
- **Verification Command:** `pytest tests/unit/test_object_extractor.py`

---

### Phase M4.6.P3 — Optional Local Open-Source AI Semantic Labeling & CLI Wiring
#### Sub-Phase M4.6.P3.1 — Local OWLv2 Semantic OBB Labeler (`src/d2m/collision/semantic_labeler.py`)
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/semantic_labeler.py`:
     - Default vocabulary: `["chair", "table", "desk", "sofa", "couch", "pillar", "column", "door", "cabinet", "shelf", "bed", "car", "tree", "box", "monitor", "trash can"]`.
     - Loads `google/owlv2-base-patch16-ensemble` lazily via `transformers` (`AutoProcessor`, `AutoModelForZeroShotObjectDetection`) in `fp16` on CUDA (or CPU fallback), runs on evenly sampled keyframes from `frames_index.json` (max 16 frames), projects each extracted OBB's 8 corners into camera pixels using `path.json` extrinsics/intrinsics, votes semantic labels by 2D IoU (`>= 0.25`) + detection score (`>= 0.20`), updates `HitboxItem.label`, and immediately unloads model + calls `torch.cuda.empty_cache()`.
     - Graceful fallback: if `frames_index.json` is absent or model load fails offline, keeps geometric labels (`"Obstacle 1"`, etc.) without crashing.
  2. `[NEW]` `tests/unit/test_semantic_labeler.py` using mocked detector outputs to verify 3D-to-2D OBB projection, IoU voting, label assignment, and clean unload behavior on CPU.
- **VRAM / Runtime Budget:** `< 2,500 MB` VRAM peak (sequential, never co-resident with `gsplat`); `~6–12 s` for 16 keyframes.
- **Verification Command:** `pytest tests/unit/test_semantic_labeler.py`

#### Sub-Phase M4.6.P3.2 — Extend `d2m-collision build` CLI
- **Agenda:**
  1. `[MODIFY]` `src/d2m/collision/cli.py`:
     - Add flags to `build`:
       - `--mode {consensus,legacy}` (default: `consensus`)
       - `--extract-objects` (flag: run RANSAC plane separation + OBB extraction and write `hitboxes.json`)
       - `--semantic-ai` (flag: run optional local OWLv2 semantic labeling on extracted OBBs)
       - `--cpu-only` (flag: force CPU SOR + ray-carving fallback)
       - `--max-spread` (default `0.08`), `--max-incidence-deg` (default `68.0`), `--min-views` (default `3`)
     - Update `scene_bundle.json` with `hitboxes_json: "hitboxes.json"` when `--extract-objects` runs and `scene_bundle.json` exists.
     - Works directly on existing rendered runs (`splat.ply` + `path.json`) — **no 3DGS re-training required**.
- **VRAM / Runtime Budget:** `< 2,500 MB` max across sequential stages.
- **Verification Command:** `pytest tests/unit/test_depth_consensus.py tests/unit/test_object_extractor.py tests/unit/test_semantic_labeler.py`

---

### Phase M4.6.P4 — Frontend Strictly Occluded Precision Outlines (Zero X-Ray)
#### Sub-Phase M4.6.P4.1 — Shader & Style Simplification (`hitboxShaders.ts` & `HitboxLegend.tsx`)
- **Agenda:**
  1. `[MODIFY]` `frontend/src/viewer/hitboxShaders.ts`:
     - Change `HitboxRenderStyle` to `"outline" | "solid"` (default `"outline"`, removing confusing translucent `"xray"` default).
     - Add `createDepthPrepassMaterial()`: `new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 1.5 })`.
     - Add `createOccludedOutlineMaterial(kind, opacity)`: `THREE.LineBasicMaterial` with `depthTest: true, depthWrite: false, transparent: true, opacity`.
  2. `[MODIFY]` `frontend/src/components/HitboxLegend.tsx`:
     - Update style selector buttons to **`Outline`** (default, strictly occluded) and **`Solid`** (debug).
     - Add concise tooltip explaining hidden-line occlusion ("Only visible front outlines — hidden objects stay occluded").
- **Verification Command:** `npm --prefix frontend test -- hitboxShaders HitboxLegend`

#### Sub-Phase M4.6.P4.2 — Two-Pass Depth-Prepass Occlusion in `SimOverlay3D`
- **Agenda:**
  1. `[MODIFY]` `frontend/src/viewer/simOverlay3d.ts`:
     - Replace translucent X-Ray rendering inside `setHitboxGeometry()` with strict Two-Pass Occlusion:
       - **Pass 1 (`renderOrder = 0`):** Clean greedy wall/floor/ceiling meshes + properly rotated OBB meshes rendered depth-only with `createDepthPrepassMaterial()` (`colorWrite: false, depthWrite: true, polygonOffset: +1.5/+1.5`).
       - **Pass 2 (`renderOrder = 2`):** Crisp `THREE.EdgesGeometry` crease lines (`35°` threshold for voxel walls to remove internal diagonal/coplanar noise, `25°` threshold for OBBs) rendered with `createOccludedOutlineMaterial()` (`depthTest: true, depthWrite: false`).
       - Keep optional solid debug fill (`style === "solid"`) behind edges at `renderOrder = 1`, hidden completely when `style === "outline"`.
     - Respect layer visibility toggles (`walls`, `floorCeil`, `boxes`) on **both** depth-prepass meshes and outline segments consistently.
     - **Fix existing bug in `updateOccluders()`:** Apply `quat_wxyz` ENU→Three.js rotation `(x, z, -y, w)` to explicit OBB occluders (currently unrotated AABB!).
     - Ensure `hitboxDepthPrepass` meshes participate in depth occlusion even beyond the legacy 18 m voxel cube radius, preventing far background outlines from bleeding through foreground walls.
  2. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`:
     - Change default hitbox style state from `"xray"` to `"outline"`.
- **Verification Command:** `npm --prefix frontend run typecheck` and `npm --prefix frontend test` and `npm --prefix frontend run build`

---

### Phase M4.6.P5 — Integration, Stress Testing & Closeout Report
#### Sub-Phase M4.6.P5.1 — Real-Scene Run, VRAM Audit & Merge-Safety Check
- **Agenda:**
  1. Run `d2m-collision build <existing_run_dir> --mode consensus --extract-objects` on an existing run directory (and test `--cpu-only` fallback on a synthetic/real run) to measure:
     - Reduction in floating/isolated solid voxels vs legacy raw-PLY builder.
     - `% discarded` noisy/grazing pixels.
     - Count & sanity of extracted structural planes + OBB hitboxes.
     - Peak GPU VRAM (`torch.cuda.max_memory_allocated() / 1e6`).
  2. Run full frontend test suite + `typecheck` + `build` and backend `pytest tests/api tests/unit`.
  3. Verify `git merge-tree --write-tree features origin/unified-engine` exits `0` with zero engine-owned files touched.
  4. Write `docs/archive/milestones/M4_6_REPORT.md` (Template B) with exact measured outputs.

---

## 7. 5-Layer Test Plan
| Layer | Test File / Command | Expected Result |
|---|---|---|
| **L1 Unit** | `pytest tests/unit/test_depth_consensus.py tests/unit/test_object_extractor.py tests/unit/test_semantic_labeler.py` + `npm --prefix frontend test` | 100% pass, deterministic, CPU-runnable |
| **L2 Math/Geom** | Grazing-angle cosine threshold (`|n·v| < cos(68°)`), unit quaternion norm (`|q| = 1.0 ± 1e-6`), ENU↔Three.js OBB rotation parity, RANSAC plane distance tolerance (`< 0.18 m`), Z-prepass `renderOrder` ordering (`0 < 1 < 2`) | Zero NaN/Inf, numeric tolerances met |
| **L3 CUDA/VRAM** | Log `torch.cuda.max_memory_allocated() / 1e6` during GPU consensus and optional OWLv2 pass | Stage 1 `< 1,800 MB`, Stage 3 `< 2,500 MB`, strictly `< 7,200 MB` |
| **L4 Real-Scene Integration** | `d2m-collision build <run_dir> --mode consensus --extract-objects` on existing run with `splat.ply` + `path.json` | Clean `collision_grid.bin`, valid `hitboxes.json`, measurable floater reduction |
| **L5 Baseline Regression** | Compare legacy `build_collision_grid` vs `build_consensus_collision_grid` (`solid_voxels`, `path_blocked_pct`, `ray_hit_pct`, `hitboxes` count) + `pytest tests/api` + `git merge-tree` | Dramatic drop in floating noise, `tests/api` green, merge-tree clean |

---

## 8. Exit Gates (Pass/Fail)
- [ ] **No-Noise Geometry:** Consensus mode discards high-spread (`> 0.08 m`), low-alpha (`< 0.85`), and grazing-angle (`> 68°`) pixels and carves confirmed rays; floating mid-air voxel clusters eliminated on synthetic & real scenes.
- [ ] **Cross-OS Fallback:** `--cpu-only` SOR + ray-carving fallback passes deterministically without CUDA or `gsplat`.
- [ ] **Clean Object Hitboxes:** `--extract-objects` separates flat planes (floor/ceiling/walls) via RANSAC and writes tight, unit-quaternion OBBs to `hitboxes.json`.
- [ ] **Optional Local AI:** `--semantic-ai` runs local OWLv2 sequentially (`< 2,500 MB` VRAM), gracefully falls back if offline/missing frames, and unloads immediately.
- [ ] **Strictly Occluded Outlines (Zero X-Ray):** Default viewer style is `"outline"`; Two-Pass Depth-Prepass hides outlines behind foreground walls and rotated OBBs; `SimOverlay3D.updateOccluders()` applies `quat_wxyz`.
- [ ] **Existing Runs Compatible:** Works via `d2m-collision build` without re-training 3DGS.
- [ ] **Merge-Safety:** Zero edits to `unified-engine`-owned paths; `git merge-tree --write-tree features origin/unified-engine` exits `0`.
- [ ] **Full Verification Green:** All backend & frontend tests, typecheck, and production build pass; `M4_6_REPORT.md` records measured numbers.

---

## 9. Risks & Re-Plan Triggers
- **If** `gsplat` depth-spread rendering produces sparse indoor coverage (e.g., too aggressive `max_spread_m=0.08` or `min_views=3` leaves walls full of holes) → tune thresholds or relax `max_incidence_deg` to `72°` / `max_spread_m` to `0.10 m` and verify against real scene rays.
- **If** indoor rooms lack `frames_index.json` or camera intrinsics don't align cleanly for OWLv2 projection → keep geometric OBB extraction default and mark `--semantic-ai` strictly experimental/opt-in.
- **If** peak VRAM in Stage 1 or Stage 3 exceeds `7,200 MB` → lower `face_px` (`256 → 192`), reduce keyframe batch size to 1, or stop and re-plan.
- **If** two-pass `EdgesGeometry` on large scenes causes z-fighting on oblique angles → adjust `polygonOffsetFactor`/`Units` (`+1.5/+1.5` on depth prepass vs line rendering) or raise crease angle threshold (`35° → 40°`).
- **If** `updateOccluders()` legacy voxel cubes conflict with the new greedy mesh depth prepass → disable duplicate nearby voxel cubes when full-scene greedy mesh depth prepass is active.
