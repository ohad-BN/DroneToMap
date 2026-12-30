# M4.7 Plan — Robust TSDF + ESDF Physics Proxy & Smooth Surface Collision Mesh

> **Status:** Completed (`PASS` — see `docs/archive/milestones/M4_7_REPORT.md`)  
> **Depends On:** M4.6 (`M4_6_REPORT.md` status: `PASS WITH CAVEATS`, pushed at `94985f3` on `features`)  
> **Branch:** `features` (merge-safe with `unified-engine`)  
> **Target VRAM Ceiling:** `< 2,000 MB` (GPU TSDF fusion on RTX 4070; hard project cap: `7,200 MB`)

---

## 1. Objective & Scope

### Problem Being Solved
Live testing of M4.6 showed a major improvement in visual clarity and noise reduction, **except in indoor hallways**, where `object_extractor.py` still wrapped hollow L-shaped corners and doorway walls into giant solid bounding boxes sitting across empty flight corridors:
- `prof_demo_0006_0_340`: `21` boxes → `10` with `< 15%` fill; **`4` swallow `path.json`** (e.g., `obj_001`: `5.4 × 9.0 × 7.6 m`, **`fill = 3.2%`**, **`26` path points inside**).
- `spirula_0006_120s`: `21` boxes → `9` with `< 15%` fill; **`4` swallow `path.json`** (e.g., `obj_002`: `8.1 × 6.0 × 5.2 m`, **`fill = 1.4%`**, **`8` path points inside**).

Additionally, binary voxel grids (`collision_grid.bin`) step orthogonally along voxel faces and cannot provide continuous distance-to-wall gradients for smooth hallway sliding collisions.

### Goal
Replace binary voxel/OBB guesswork with the **industry-standard robotics physicality stack (Voxblox / NVBlox / Splat-Nav style)** — **without re-training 3DGS**:
1. **TSDF (Truncated Signed Distance Field):** Multi-view depth-spread + grazing-angle fusion where camera rays strongly push hallway corridors **positive (guaranteed free air)**, canceling out floaters and carving clean zero-level surfaces (`TSDF = 0`).
2. **ESDF (Euclidean Signed Distance Field):** Computed directly from the TSDF zero-crossing (`scipy.ndimage.distance_transform_edt`), enabling **smooth trilinear distance queries + continuous push-out normals** inside `CollisionWorld.resolveSphere()`.
3. **Clean Proxy Surface Mesh (`tsdf_mesh.bin`):** Extracted directly at `TSDF = 0` via pure-NumPy/SciPy **Surface Nets** (zero new heavy dependencies, cross-OS, fewer sliver triangles than raw Marching Cubes) and rendered with our M4.6 **Two-Pass Hardware Depth-Prepass Occluded Outlines** (`ZERO` X-Ray bleed, `ZERO` giant hallway boxes).
4. **Hardened Object OBB Extraction:** `hitboxes.json` only accepts genuinely solid, discrete obstacles (strict path-clearance, free-ray purity, and solidity gates) and preserves manual/`nofly` boxes.

### In Scope
- `[NEW]` `src/d2m/collision/tsdf_esdf.py` — GPU TSDF fusion (reusing M4.6 `gsplat` depth-spread + grazing-angle logic), pure-CPU fallback, `scipy` ESDF computation, `int8` quantized `D2ME` / `zlib` codec, pure-NumPy **Surface Nets** mesh extractor + `D2MM` binary codec, and mesh decimation/island pruning.
- `[MODIFY]` `src/d2m/collision/object_extractor.py` — Hard physical gates on auto-extracted OBBs (`path_clearance`, `free_ray_fraction < 0.05`, `solidity >= 0.28`, `max_dim <= 3.5 m`).
- `[MODIFY]` `src/d2m/collision/cli.py` — Add `--mode tsdf` (defaulting to `tsdf` with `consensus`/`legacy` retained), writing `tsdf_mesh.bin`, `esdf_grid.bin`, `esdf_meta.json`, backward-compatible `collision_grid.bin`, and clean `hitboxes.json`.
- `[MODIFY]` `src/d2m/api/routes_viewer.py` & `src/d2m/api/schemas.py` — Additive read-only endpoints `GET /api/viewer/{job_id}/esdf`, `GET /api/viewer/{job_id}/esdf/meta`, and `GET /api/viewer/{job_id}/tsdf-mesh`.
- `[MODIFY]` `frontend/src/viewer/collisionWorld.ts` — Optional ESDF trilinear distance + gradient-normal collision resolver (seamless fallback to `collision_grid.bin` when ESDF is absent).
- `[MODIFY]` `frontend/src/viewer/simOverlay3d.ts` & `frontend/src/pages/ViewerPage.tsx` — Load `tsdf_mesh.bin` when available for Two-Pass Depth-Prepass occluded surface outlines (seamless fallback to greedy voxel mesh).

### Out of Scope
- Re-training 3DGS / upgrading trainer to 2DGS or PGSR (separate trainer effort on `unified-engine`).
- Installing heavy external C++ libraries (`open3d`, `trimesh`, `skimage`, `mcubes`). Verified `scipy`, `numpy`, `torch`, `gsplat`, `cv2` are already installed.
- Any edits to `unified-engine`-owned files (Section 4).

---

## 2. Interface Contracts & Binary Codecs

| Artifact | Format / Codec | Producer | Consumer | Notes |
|---|---|---|---|---|
| `esdf_grid.bin` + `esdf_meta.json` | `zlib`-compressed `int8` x-major array mapped to `[-trunc_m, +max_dist_m]` (e.g., `[-0.8 m, +2.4 m]` → `~0.0125 m` resolution) | `tsdf_esdf.py` | `routes_viewer.py`, `collisionWorld.ts` | Browser decodes with existing `DecompressionStream("deflate")` |
| `tsdf_mesh.bin` | `D2MM` binary header (`magic="D2MM"`, `u32 version=1`, `u32 n_verts`, `u32 n_tris`) + `float32[n_verts*3]` positions (ENU) + `float32[n_verts*3]` normals (ENU) + `uint32[n_tris*3]` indices, `zlib`-compressed | `tsdf_esdf.py` | `routes_viewer.py`, `simOverlay3d.ts`, `HologramOverview3D.tsx` | Zero JSON overhead; direct `THREE.BufferGeometry` upload |
| `collision_grid.bin` + `collision_meta.json` | Existing `zlib_packbits_xmajor_msb` | Derived from `tsdf <= 0` (`weight >= min_weight`) | `SceneMinimap`, legacy `CollisionWorld` | 100% backward compatible |
| `hitboxes.json` | Existing `HitboxesFile` v1.0 | Hardened `object_extractor.py` | `CollisionWorld`, `SimOverlay3D` | Zero hollow hallway-spanning boxes |

### REST Endpoints (Additive, Read-Only)
- `GET /api/viewer/{job_id}/esdf/meta` → JSON `esdf_meta.json` (404 if absent)
- `GET /api/viewer/{job_id}/esdf` → `application/octet-stream` `esdf_grid.bin` (404 if absent)
- `GET /api/viewer/{job_id}/tsdf-mesh` → `application/octet-stream` `tsdf_mesh.bin` (404 if absent)

---

## 3. Technical Design — Why TSDF + ESDF Solves Hallways Robustly

### A. Truncated Signed Distance Field (TSDF) Fusion
For each subsampled camera stop along `path.json` (6-face cubemap rendered via `gsplat`):
1. Compute expected depth $d = E[z]$, depth spread $\sigma = \sqrt{\max(E[z^2] - E[z]^2, 0)}$, and surface normal incidence $|\mathbf{n} \cdot \mathbf{v}|$.
2. **Noise Gate (Give-Up Policy):** Discard pixels with `alpha < min_alpha`, `spread > max_spread_m`, or grazing angle `|n·v| < cos(max_incidence_deg)`.
   - Adaptive per-engine tuning: default `max_spread_m=0.10`, `max_incidence_deg=72°` (robust for both D2M and fuzzier Spirula runs without discarding 99% of walls).
3. **Weighted Ray Integration (Voxblox rule):**
   For every voxel $\mathbf{v}$ along a confirmed ray with depth $d$ within $[\text{near}, d + \tau]$ ($\tau = \text{trunc\_m} = 3 \times \text{voxel\_m}$):
   $$\text{sdf} = d - z_{\mathbf{v}}, \quad \text{tsdf} = \text{clip}(\text{sdf} / \tau, -1, 1)$$
   $$w_{\text{new}} = w + w_{\text{obs}}, \quad T_{\text{new}} = \frac{w \cdot T + w_{\text{obs}} \cdot \text{tsdf}}{w_{\text{new}}}$$
   - **Hallway Guarantee:** Every voxel in front of the wall ($z_{\mathbf{v}} < d - \tau$) receives **`tsdf = +1.0` (free air)** with high weight! Any single-view floater in the middle of the hallway gets overwhelmed by positive free-space observations from surrounding stops and **vanishes mathematically**.
   - **Flight Corridor Prior:** Voxels inside the swept flight tube (`radius = 0.45 m`) are locked positive (`+1.0`) so the drone can never spawn trapped inside a wall.
4. **Weight Confidence Threshold:** Only voxels with `weight >= min_weight` (e.g., `2.0` distinct observation weight) are considered observed; unknown space stays non-colliding unless explicitly sealed at floor/wall boundaries.

### B. Euclidean Signed Distance Field (ESDF)
From the finalized TSDF surface mask `occupied = (tsdf <= 0) & (weight >= min_weight)`:
- Compute exterior distance `d_out = distance_transform_edt(~occupied, sampling=voxel_m)`
- Compute interior distance `d_in = distance_transform_edt(occupied, sampling=voxel_m)`
- Combine: `esdf = d_out - d_in`, clamped to `[-0.8 m, +2.4 m]` and quantized to `int8`.
- **Trilinear Runtime Query (TypeScript):** For drone center $\mathbf{p}$ and radius $r$:
  - Evaluate `dist = sampleEsdfTrilinear(p)` in **O(1)** (8 array lookups — faster than looping over 27+ nearby voxels!).
  - If `dist < r`, compute continuous central-difference gradient normal $\mathbf{n} = \nabla \text{esdf}(\mathbf{p}) / \|\nabla \text{esdf}(\mathbf{p})\|$ and push out by `(r - dist) * n`, projecting closing velocity onto the tangent plane for **buttery smooth hallway sliding**.

### C. Pure-NumPy Surface Nets Mesh Extraction (`TSDF = 0`)
- Scan every `2×2×2` voxel cell where observed TSDF values change sign (at least one `< 0` and one `> 0`).
- Place 1 vertex per sign-change cell at the averaged zero-crossing position along its sign-changing edges (smooth angled walls, zero blocky stairs!).
- Emit 1 quad (2 triangles) per sign-changing grid edge shared by 4 sign-change cells, oriented along the positive TSDF gradient.
- Compute smooth vertex normals directly from the TSDF/ESDF gradient (normalized).
- Prune disconnected mesh islands smaller than `min_island_tris = 40` (kills any tiny leftover floating crumbs!).
- **Zero new Python dependencies** — 100% pure vectorized `numpy` + `scipy`.

### D. Hardened OBB Object Extraction (Zero Fake Hallway Boxes)
Every auto-extracted candidate OBB in `object_extractor.py` must pass **ALL 4 gates**:
1. **Path Clearance:** Minimum distance from any `path.json` sample to the candidate OBB must be `>= 0.35 m` (strictly prevents boxes swallowing the flight corridor).
2. **Free-Space Purity:** `< 5%` of interior voxels sampled inside the OBB may have `esdf > +voxel_m` (or `free_counts > 0` in consensus mode). Hollow L-shaped hallway corners fail immediately!
3. **Solidity / Fill Ratio:** `solid_voxels_in_obb / obb_voxel_volume >= 0.28` (rejects `1.4%`–`9.6%` empty-air shells!).
4. **Physical Size Sanity:** `max(size_x, size_y) <= 3.5 m` and `size_z <= 3.5 m` (structural walls/buildings belong to the TSDF mesh, not floating obstacle boxes).

---

## 4. Merge-Safety & Cross-OS Isolation
| Path | Status | Conflict Risk |
|---|---|---|
| `src/d2m/collision/tsdf_esdf.py` | **[NEW]** | None (`features` only) |
| `src/d2m/collision/object_extractor.py`, `cli.py` | **[MODIFY]** | None (`features` only) |
| `src/d2m/api/routes_viewer.py`, `schemas.py` | **[MODIFY]** | Additive read-only endpoints only |
| `frontend/src/viewer/collisionWorld.ts`, `simOverlay3d.ts`, `pages/ViewerPage.tsx` | **[MODIFY]** | Browser-native WebGL2/TS, cross-OS |
| `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, `src/d2m/api/worker.py`, `scripts/`, `start.bat` | **UNTOUCHED** | Zero conflict with `unified-engine` |

---

## 5. Phases, Sub-Phases & Execution Agenda

### Phase M4.7.P1 — TSDF Fusion, ESDF Computation & Surface Nets Codec
#### Sub-Phase M4.7.P1.1 — Core Volumetric Engine (`src/d2m/collision/tsdf_esdf.py`)
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/tsdf_esdf.py`:
     - `TsdfConfig` dataclass (`voxel_m=0.20`, `trunc_m=0.60`, `stop_spacing_m=0.50`, `face_px=256`, `reach_m=8.0`, `min_alpha=0.80`, `max_spread_m=0.10`, `max_incidence_deg=72.0`, `min_weight=2.0`, `esdf_min_m=-0.8`, `esdf_max_m=2.4`, `min_island_tris=40`, `tube_radius_m=0.45`, `margin_m=10.0`).
     - `integrate_depth_rays_into_tsdf(...)` — vectorized NumPy/PyTorch ray integration along confirmed rays (directly unit-testable on synthetic depth maps!).
     - `build_tsdf_from_ply_gpu(...)` — reuses `GPUSceneBuffer.from_ply` + 6-face `gsplat` depth/spread/incidence rendering from `depth_consensus.py`; explicit `torch.cuda.init()` + `set_device` + `finally:` cleanup.
     - `build_tsdf_cpu_fallback(...)` — pure-CPU cross-OS fallback (builds SDF from SOR-filtered points + ray-carved hallway corridor).
     - `compute_esdf(tsdf, weights, voxel_m, *, min_weight, esdf_min_m, esdf_max_m) -> np.ndarray`.
     - `encode_esdf_grid` / `decode_esdf_grid` (`int8` quantized + `zlib`).
     - `extract_surface_nets_mesh(tsdf, weights, origin, voxel_m, *, min_weight, min_island_tris) -> tuple[np.ndarray, np.ndarray, np.ndarray]` (positions, unit normals, triangle indices).
     - `encode_tsdf_mesh` / `decode_tsdf_mesh` (`D2MM` binary + `zlib`).
- **VRAM / Runtime Budget:** `< 2,000 MB` VRAM peak; `15–40 s` per scene.
- **Verification Command:** `pytest tests/unit/test_tsdf_esdf.py`

### Phase M4.7.P2 — Hardened OBB Object Extraction & CLI Integration
#### Sub-Phase M4.7.P2.1 — Hallway-Safe Physical Gates (`object_extractor.py`)
- **Agenda:**
  1. `[MODIFY]` `src/d2m/collision/object_extractor.py`:
     - Add optional `path_xyz: np.ndarray | None = None`, `esdf: np.ndarray | None = None`, `min_solidity: float = 0.28`, `max_object_dim_m: float = 3.5`, `max_free_fraction: float = 0.05`, `path_clearance_m: float = 0.35` to `extract_object_obbs(...)`.
     - Reject any candidate OBB failing path clearance, free-space purity, solidity, or max dimension.
     - Record rejection counts (`rejected_path`, `rejected_hollow`, `rejected_free_space`, `rejected_size`) in returned `summary` dict for honest diagnostics!
  2. `[MODIFY]` `src/d2m/collision/cli.py`:
     - Add `--mode tsdf` (in `choices=["tsdf", "consensus", "legacy"]`, default `"tsdf"`).
     - Write `esdf_grid.bin`, `esdf_meta.json`, `tsdf_mesh.bin`, backward-compatible `collision_grid.bin`, and hardened `hitboxes.json`.
- **Verification Command:** `pytest tests/unit/test_object_extractor.py tests/unit/test_tsdf_esdf.py`

### Phase M4.7.P3 — Read-Only Viewer API Endpoints
#### Sub-Phase M4.7.P3.1 — Serve ESDF & Surface Nets Mesh (`routes_viewer.py` & `schemas.py`)
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/schemas.py` — add `EsdfMetaResponse`.
  2. `[MODIFY]` `src/d2m/api/routes_viewer.py` — add `GET /api/viewer/{job_id}/esdf/meta`, `GET /api/viewer/{job_id}/esdf`, and `GET /api/viewer/{job_id}/tsdf-mesh` (clean 404 when absent, exact same security checks as `/collision` and `/hologram-points`).
  3. `[NEW]` `tests/api/test_tsdf_esdf_api.py` — round-trip API tests (200 with valid bytes/meta, 404 when missing, invalid job id rejected).
- **Verification Command:** `pytest tests/api/test_tsdf_esdf_api.py tests/api -q`

### Phase M4.7.P4 — Frontend Smooth ESDF Physics & TSDF Surface Outlines
#### Sub-Phase M4.7.P4.1 — ESDF Trilinear Physics Resolver (`collisionWorld.ts`)
- **Agenda:**
  1. `[MODIFY]` `frontend/src/api/types.ts` & `frontend/src/api/client.ts` — add `EsdfMeta`, `fetchEsdfMeta`, `fetchEsdfGrid`, `fetchTsdfMesh`.
  2. `[MODIFY]` `frontend/src/viewer/collisionWorld.ts`:
     - Add `attachEsdf(esdfBytes, meta)` decoding `zlib` `int8` grid into `Float32Array` world-meter distances.
     - Add `sampleEsdfDistance(p: Vec3): number` (trilinear interpolation, returns `NaN` outside bounds) and `sampleEsdfGradient(p: Vec3): Vec3` (normalized central difference).
     - In `resolveSphere(...)`: when ESDF is attached, resolve smooth wall/floor contacts using ESDF distance + gradient normal **first** (falls back seamlessly to voxel grid if ESDF is absent or out of bounds), keeping explicit `hitboxes.json` OBBs active.
  3. `[NEW]` `frontend/src/viewer/__tests__/esdfCollision.test.ts` — verify trilinear accuracy on synthetic plane/hallway, smooth wall sliding along 45° angled wall, zero NaN/Inf, and seamless fallback without ESDF.

#### Sub-Phase M4.7.P4.2 — `D2MM` Surface Nets Loader & Occluded Outlines (`simOverlay3d.ts` & `ViewerPage.tsx`)
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/tsdfMeshLoader.ts` — decode `D2MM` binary buffer (after `inflateZlibBytes`) into `{ positions, normals, indices, vertexCount, triCount }`.
  2. `[MODIFY]` `frontend/src/viewer/simOverlay3d.ts` — add `setTsdfSurfaceMesh(mesh, boxes)` using our M4.6 **Two-Pass Hardware Depth-Prepass Occluded Outlines** (`renderOrder = 0` depth-only, `renderOrder = 1` optional solid debug fill, `renderOrder = 2` crisp `EdgesGeometry(geo, 30)` outlines).
  3. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx` — fetch ESDF + `tsdf_mesh.bin` in parallel alongside collision grid (graceful silent fallback on 404 for older runs); attach ESDF to `CollisionWorld` and pass `tsdfMesh` to `SimOverlay3D`.
- **Verification Command:** `npm --prefix frontend run typecheck` + `npm --prefix frontend test` + `npm --prefix frontend run build`

### Phase M4.7.P5 — Stress Testing, Real-Scene Verification & Closeout Report
#### Sub-Phase M4.7.P5.1 — Quantitative Benchmark Across All 5 Cached Runs
- **Agenda:**
  1. Run `d2m-collision build <run_dir> --mode tsdf --extract-objects` on all 5 cached runs (`pr2_0006_120_240_47k_3m`, `_1024`, `prof_demo_0006_0_340`, `spirula_0006_120s`, `spirula_0006_full`) and measure:
     - **Hallway purity metric (CRITICAL):** `path_intersecting_boxes` MUST be **`0`**, `hollow_boxes (< 28% fill)` MUST be **`0`**!
     - `esdf_size_kb`, `tsdf_mesh_tris`, `tsdf_mesh_size_kb`, `peak_vram_mb` (`< 7,200 MB`), `ray_hit_pct`.
  2. Run synthetic **Hallway Stress Test** (3 m wide × 20 m long corridor with L-turn, ceiling, floor, 1 solid pillar, and 15 injected mid-air floater blobs):
     - Confirm **0 floating triangles inside corridor**, **0 path-blocking boxes**, **pillar preserved**, and **45° drone slide test passes smoothly**.
  3. Run `git merge-tree --write-tree features origin/unified-engine` (must exit `0`).
  4. Write `docs/archive/milestones/M4_7_REPORT.md` (Template B) with exact measured tables.

---

## 6. 5-Layer Testing Strategy

| Layer | Test Suite / Check | Pass Requirement |
|---|---|---|
| **L1 Unit (Python + TS)** | `test_tsdf_esdf.py`, `test_object_extractor.py`, `test_tsdf_esdf_api.py`, `esdfCollision.test.ts`, full Vitest | 100% pass, deterministic on CPU |
| **L2 Math & Geometric Invariants** | TSDF sign (`+` free, `0` surface, `-` inside), ESDF gradient unit norm (`1.0 ± 1e-4`), trilinear interpolation error `< 0.02 m`, `D2MM` encode/decode bit-exactness, `int8` quantization error `<= (max-min)/254`, OBB gates (`fill >= 0.28`, `path_dist >= 0.35 m`) | Zero NaN/Inf; all numeric tolerances met |
| **L3 CUDA & 8 GB VRAM** | RTX 4070 peak VRAM log on all 5 real cached scenes | Peak **`< 2,000 MB`** (`<< 7,200 MB` cap), zero leaks |
| **L4 Synthetic Hallway + Real-Scene Integration** | L-shaped hallway with 15 mid-air floaters + all 5 real cached runs (including both D2M and Spirula) | **`0` hallway-intersecting boxes**, **`0` hollow `<28%` fill boxes**, smooth drone sliding |
| **L5 Regression & Merge-Safety** | Compare M4.6 vs M4.7 on `prof_demo_0006_0_340` & `spirula_0006_120s` + `pytest tests/api` + `git merge-tree` | `path_intersecting: 4 -> 0`, `low_fill: 10 -> 0` and `9 -> 0`, `merge-tree exit 0` |

---

## 7. Exit Gates (Pass/Fail)
- [ ] **Zero Hallway Phantom Boxes:** `path_intersecting_boxes == 0` and `low_fill_boxes == 0` on ALL 5 cached runs.
- [ ] **Smooth TSDF/ESDF Physics:** ESDF trilinear resolver produces continuous push-out normals and smooth sliding in `esdfCollision.test.ts` and synthetic L-hallway test.
- [ ] **Clean Surface Proxy Mesh:** Pure-NumPy Surface Nets produces finite, outward-oriented `D2MM` `tsdf_mesh.bin` with disconnected islands pruned (`< 40` tris dropped).
- [ ] **Zero X-Ray Regressions:** Viewer renders `tsdf_mesh.bin` through M4.6 Two-Pass Hardware Depth-Prepass occluded outlines (default `"outline"`).
- [ ] **Backward Compatible:** Older runs without `esdf_grid.bin` / `tsdf_mesh.bin` silently fall back to `collision_grid.bin` + greedy voxel mesh.
- [ ] **VRAM & Cross-OS Safe:** Peak VRAM `< 2,000 MB` (`<< 7,200 MB`); zero new heavy Python dependencies; CPU fallback passes on CPU-only machines.
- [ ] **Merge-Safety:** Zero edits to `unified-engine`-owned paths; `git merge-tree --write-tree features origin/unified-engine` exits `0`.

---

## 8. Risks & Re-Plan Triggers
- **If** `tsdf_mesh.bin` on large scenes exceeds `300k` triangles (slow WebGL upload or noisy outlines) → raise `voxel_m` adaptively (`0.20 -> 0.25 -> 0.30 m`) or increase `min_island_tris` (`40 -> 100`) and cap cell budget.
- **If** Spirula runs still discard too many valid wall pixels under default `max_spread_m=0.10` / `max_incidence_deg=72°` → auto-detect sparse hit rate (`< 25%`) and retry once with relaxed `max_spread_m=0.14`, `max_incidence_deg=76°` while keeping strict hallway free-ray carving!
- **If** Surface Nets creates occasional double-sided interior/exterior thin sheets in thin walls (`< 1.5 voxels` thick) → enforce minimum `1-voxel` wall thickness behind confirmed hit (`trunc_m = 2.5 * voxel_m`) so zero-crossing is always clean and well-conditioned.
- **If** peak VRAM exceeds `7,200 MB` or any test suite fails twice → stop and re-plan immediately.
