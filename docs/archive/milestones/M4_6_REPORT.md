# M4.6 Completion Report — Noise-Free Depth-Consensus Physics, Object OBB Hitboxes & Strictly Occluded Precision Outlines

> **Status:** PASS WITH CAVEATS  
> **Date:** 2026-12-30  
> **Plan Ref:** `docs/archive/milestones/M4_6_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB)`  
> **Branch:** `features` (merge-safe with `origin/unified-engine`)

## 1. Summary of Changes

### Backend — `src/d2m/collision/` (Additive, Zero `unified-engine` Conflicts)
- `[NEW]` `src/d2m/collision/depth_consensus.py`
  - `ConsensusConfig` dataclass & `build_consensus_collision_grid(...)` GPU multi-view depth-spread + grazing-angle consensus builder using `gsplat.rasterization` (`E[z]`, `E[z^2]`, `spread = sqrt(E[z^2] - E[z]^2)`, central-difference depth normals, `|dot(n, v)| >= cos(68°)`).
  - Explicitly discards noisy/low-alpha/grazing pixels (`discarded_noise_pct`), carves free space along confirmed rays (`max +1` per voxel per stop), enforces multi-view consensus (`>= 3` stops), removes isolated stray spikes (`_strip_stray_spikes` preserving 1-voxel-thick flat walls), prunes small clusters, closes floor/ceiling holes, and carves the flight tube.
  - Pure-CPU cross-OS fallback `build_cpu_sor_collision_grid(...)` using `scipy.spatial.cKDTree` Statistical Outlier Removal (`k=16`, `std_ratio=1.5`) + ray carving when CUDA/`gsplat` is unavailable or `--cpu-only` is passed.
  - Fixed Windows PyTorch 2.7.1+cu128 context initialization order by calling `torch.cuda.init()` and `torch.cuda.set_device(dev)` before `torch.cuda.reset_peak_memory_stats(dev)`.
- `[NEW]` `src/d2m/collision/object_extractor.py`
  - Deterministic vectorized NumPy RANSAC structural plane separator (`extract_structural_planes`) using geometric Z-band constraints (at most 1 floor in lower 25% Z span and 1 ceiling in upper 25% Z span) so mid-height wall/furniture slices are never misclassified as extra floors/ceilings.
  - 26-connected residual clustering (`scipy.ndimage.label`) + tight yaw-rotated 2.5D OBB fitting (`cv2.minAreaRect` + `p5..p95` Z percentiles + unit-normalized `quat_wxyz`).
  - `merge_with_existing_hitboxes(...)` preserves manual/`nofly` hitboxes while refreshing auto-extracted `obj_*` boxes.
- `[NEW]` `src/d2m/collision/semantic_labeler.py`
  - Optional local open-source **OWLv2** (`google/owlv2-base-patch16-ensemble`) semantic labeler (`label_obbs_with_owlv2`) supporting real `FrameEntry` (`rel_equirect`/`rel_front`, `pos`, `quat_wxyz`) and generic keys, 3D→2D OBB corner projection, IoU×score multi-frame voting, graceful skip when keyframes/weights are absent, and immediate `del` + `gc.collect()` + `torch.cuda.empty_cache()` cleanup.
- `[MODIFY]` `src/d2m/collision/cli.py`
  - Extended `d2m-collision build` with `--mode {consensus,legacy}` (default: `consensus`), `--extract-objects`, `--semantic-ai`, `--cpu-only`, `--max-spread`, `--max-incidence-deg`, and `--min-views`.
  - Updates `scene_bundle.json` with `hitboxes_json: "hitboxes.json"` when `--extract-objects` runs and a bundle exists. Works directly on existing runs with **no 3DGS re-training required**.

### Frontend — Strictly Occluded Precision Outlines (Zero X-Ray Default)
- `[MODIFY]` `frontend/src/viewer/hitboxShaders.ts`
  - Updated `HitboxRenderStyle` to `"outline" | "solid" | "xray"` (default `"outline"`; `"xray"` retained internally for `HologramOverview3D.tsx`).
  - Added `createDepthPrepassMaterial()` (`colorWrite: false`, `depthWrite: true`, `depthTest: true`, `DoubleSide`, `polygonOffset: +1.5/+1.5`) and `createOccludedOutlineMaterial()` (`depthTest: true`, `depthWrite: false`).
- `[MODIFY]` `frontend/src/viewer/simOverlay3d.ts`
  - Implemented Two-Pass Hardware Depth-Prepass Occlusion in `setHitboxGeometry()`: Pass 1 (`renderOrder = 0`) depth-only meshes inside each semantic layer group, Pass 2 (`renderOrder = 1`) optional `"solid"` debug fill (hidden in `"outline"` mode), Pass 3 (`renderOrder = 2`) crisp `EdgesGeometry` crease lines (`35°` walls, `30°` floor/ceil, `25°` OBBs).
  - Disabled duplicate `1.02×` nearby voxel occluder cubes (`voxelMesh.visible = false`) while full-scene clean greedy hitbox depth prepass is active.
  - Fixed unrotated OBB occluder bug in `updateOccluders()` by applying ENU→Three.js `quat_wxyz` `(x, z, -y, w)` rotation.
- `[MODIFY]` `frontend/src/components/HitboxLegend.tsx` & `frontend/src/pages/ViewerPage.tsx`
  - Default style changed from `"xray"` to `"outline"`. Style switcher now offers **`Outline`** (strictly occluded) and **`Solid`** (debug); `"X-Ray"` button removed from `HitboxLegend`.

### Tests Added / Updated
- `[NEW]` `tests/unit/test_depth_consensus.py` (5 tests)
- `[NEW]` `tests/unit/test_object_extractor.py` (2 tests)
- `[NEW]` `tests/unit/test_semantic_labeler.py` (3 tests)
- `[MODIFY]` `frontend/src/viewer/__tests__/hitboxShaders.test.ts`
- `[MODIFY]` `frontend/src/components/__tests__/HitboxLegend.test.tsx`

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| **L1 Unit (Backend)** | `pytest tests/unit/test_depth_consensus.py tests/unit/test_object_extractor.py tests/unit/test_semantic_labeler.py tests/api -q` | **PASS** | `60 passed in 22.47s` (plus `5 passed in 2.40s` after CUDA init fix) |
| **L1 Unit & Build (Frontend)** | `npm --prefix frontend run typecheck` + `test` + `build` | **PASS** | `tsc`: 0 errors; Vitest: `36/36` files, `123/123` tests; `vite build`: `2056` modules in `5.31s` |
| **L2 Math/Geom** | Grazing-angle cosine (`cos(68°)`), unit quat norms (`|q| = 1.0 ± 1e-5`), ENU→Three.js OBB rotation, synthetic room plane separation + 30° OBB center `< 0.25 m`, `depthPrepass` `polygonOffset > 0` | **PASS** | All invariants passed deterministically |
| **L3 CUDA/VRAM** | Real GPU consensus run on RTX 4070 Laptop (`pr2_0006_120_240_47k_3m`, 168 stops) | **PASS** | Peak **`1,234.9 MB`** (`< 1,800 MB` target, `<< 7,200 MB` cap) |
| **L4 Real-Scene Integration** | `d2m-collision build` (non-destructive scratch output) on `C:\d2m_cache\runs\pr2_0006_120_240_47k_3m` | **PASS** | Completed cleanly for `legacy`, `consensus_cpu_sor`, and `consensus_gpu` |
| **L5 Baseline Regression & Merge-Safety** | A/B comparison below + `git merge-tree --write-tree features origin/unified-engine` | **PASS** | `-87.6%` noisy solid voxels (GPU), `-81.1%` `.bin` size; `merge-tree` `exit 0` (`79411959...`) |

### Real-Scene A/B Comparison (`pr2_0006_120_240_47k_3m`, read-only source)

| Mode | Time | Solid Voxels | `.bin` Size | Discarded Noise | `path_blocked` | `ray_hit` | `floor_hit` | `planes_found` | `objects_extracted` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Legacy (raw PLY)** | `10.94s` | `813,983` | `149.9 KB` | — | `0.53%` | `99.48%` | — | — | — | `0.0 MB` |
| **CPU SOR Consensus** | `13.67s` | `260,110` (`-68.0%`) | `115.2 KB` | `56.64%` | `0.00%` | `96.88%` | — | `0` | `13` | `0.0 MB` |
| **GPU Depth-Spread Consensus** | `16.15s` | `100,693` (`-87.6%`) | **`28.3 KB`** (`-81.1%`) | **`86.09%`** | `2.65%` | **`73.70%`** | **`93.75%`** | `0` | `2` | **`1,234.9 MB`** |

*(Additional GPU consensus diagnostics: `stops_rendered=168`, `ray_hit_median_m=2.3`, `ceiling_hit_pct=45.83%`, `floor_filled=86,630`, `ceiling_filled=0`.)*

---

## 3. Exit Gates Checklist
- [x] **No-Noise Geometry:** Consensus discards low-alpha (`< 0.85`), high-spread (`> 0.08 m`), and grazing-angle (`> 68°`) pixels (`86.09%` discarded on real scene) and carves confirmed rays (`-87.6%` solid voxels vs legacy).
- [x] **Cross-OS Fallback:** `--cpu-only` SOR + ray-carving fallback passes deterministically without CUDA or `gsplat` (`-68.0%` solid voxels, `0.0%` path blocked).
- [x] **Clean Object Hitboxes:** `--extract-objects` extracts valid unit-quaternion OBBs (`hitboxes.json`) and passes synthetic room plane separation (floor + ceiling + 4 walls + 2 rotated objects, specks dropped).
- [x] **Optional Local AI:** `--semantic-ai` (`OWLv2`) implemented with sequential VRAM unload & CPU-mocked unit tests; live weight download/inference not executed in this offline smoke pass.
- [x] **Strictly Occluded Outlines (Zero X-Ray):** Default viewer style is `"outline"` with Two-Pass Hardware Depth-Prepass (`renderOrder 0 -> 1 -> 2`), `"X-Ray"` removed from `HitboxLegend`, `updateOccluders()` OBB rotation bug fixed.
- [x] **Existing Runs Compatible:** Upgraded existing `pr2_0006_120_240_47k_3m` via `d2m-collision build` without 3DGS re-training.
- [x] **Merge-Safety:** Zero edits to `native/`, `src/d2m/gs/`, `src/d2m/foveated/`, `src/d2m/api/worker.py`, `src/d2m/api/tiers.py`, `scripts/`, or `start.bat`; `git merge-tree --write-tree features origin/unified-engine` exited `0`.
- [x] **Full Verification Green:** Backend `60/60`, frontend `typecheck` 0 errors, `123/123` Vitest, production build green.

---

## 4. Deviations, Bugs Found & Known Limitations
1. **Windows PyTorch 2.7.1 CUDA Init Bug (Fixed):** Calling `torch.cuda.reset_peak_memory_stats(dev)` before initializing a CUDA context raised `RuntimeError: Invalid device argument`. Fixed by calling `torch.cuda.init()` and `torch.cuda.set_device(dev)` first.
2. **RANSAC Horizontal Slice Misclassification (Fixed):** In the synthetic room test, horizontal slices through walls + solid boxes outnumbered vertical walls and were classified as extra floors/ceilings. Fixed by enforcing geometric Z-band bounds (`floor` in bottom 25% Z span, `ceiling` in top 25% Z span, max 1 each) and lowering default `plane_dist_m` from `0.18` to `0.14`.
3. **Real-Scene Caveat — `planes_found=0` on Large Outdoor/Multi-Area Scene:** On `pr2_0006_120_240_47k_3m` (`48 m × 74 m × 35 m` bounding volume), global 3-point RANSAC with `n_iters=250` and `plane_dist_m=0.14` found `0` dominant structural planes (and `close_floor_and_ceiling` filled `86,630` of `100,693` solid voxels into one connected sheet, leaving only `2` large residual clusters). Follow-up tuning candidate: run RANSAC *before* `close_floor_and_ceiling` (or pass raw consensus hits to `extract_structural_planes`), use region-growing/local-normal RANSAC, and slightly increase `plane_dist_m` on large outdoor runs.
4. **Live OWLv2 Weights Not Downloaded:** `semantic_labeler.py` is unit-tested on CPU with mocked detections and skips cleanly when offline/missing weights; first real `--semantic-ai` run will download `google/owlv2-base-patch16-ensemble` into the local Hugging Face cache.
5. **Visual WebGL Confirmation Pending User Browser Check:** Unit tests verify depth-prepass material flags, `polygonOffset`, and style defaults; visually confirm hidden-line occlusion in the browser on an updated scene (`d2m-collision build <your_run_dir> --mode consensus --extract-objects`).

---

## 5. Handoff Notes
- **Upgrade any existing cached run without re-training 3DGS:**
  ```powershell
  C:\d2m_cache\venv\Scripts\python.exe -m d2m.collision.cli build <run_dir> --mode consensus --extract-objects
  ```
  Add `--semantic-ai` for optional local OWLv2 object labeling, or `--cpu-only` on machines without CUDA/`gsplat`.
- **Untouched branch state:** Nothing committed or pushed yet per workspace policy.
