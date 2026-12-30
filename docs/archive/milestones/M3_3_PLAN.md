# M3.3 Plan — Real Building Hitboxes & Voxel Collision Engine

> **Status:** `Completed (PASS — M3_3_REPORT.md)`  
> **Depends On:** `M3.1` (`77f9845`, `M3_1_REPORT.md` status: `PASS`), `M3.2` (`53a63b1`, `M3_2_REPORT.md` status: `PASS`)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Playbook:** [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md)  
> **Branch:** `devohad`  
> **Target VRAM Ceiling:** **`0 MB` VRAM** *(Offline CPU voxel builder `< 15 s`; browser `CollisionWorld` `< 0.5 ms/frame`)*  
> **Testing Discipline:** Fast-first (`pytest` unit/math/API + `vitest` + real outdoor `m2_5_0006_120s` & indoor `v2_indoor_0006_150_210` builds).

---

## 1. Objective & Scope

Give the `V3` Flight Simulator **real physical collisions** against buildings, walls, floors, and ceilings — built automatically from `splat.ply` + `path.json` (cleanly adapted from our legacy `drone360/collision.py` algorithm) plus optional explicit **AABB/OBB building hitboxes (`hitboxes.json`)** — and wire them into `FlightPhysicsEngine` (`M3.2`) for solid stop/slide physics, `N`-mode obstacle braking assist, 6-direction proximity raycasts, Xbox haptic rumble, and a toggleable 3D debug wireframe overlay.

- **In Scope (`M3.3`):**
  1. **Clean-Room Voxel Collision Package (`M3.3.P1`):** `[NEW]` `src/d2m/collision/{__init__,voxel_grid,hitboxes,cli}.py` + `d2m-collision` CLI (`pyproject.toml`):
     - Read `splat.ply` centers (`x,y,z`), `opacity` (`sigmoid(opacity_logit)`), and `scale_max` (`exp(max(scale_0..2))`) inside scene bounds (`path.json` bbox + margin).
     - Voxelize (`0.20 m` default, auto-scaled if bbox > `max_cells`), drop small floater clusters (26-neighbor connected components), close floor & indoor ceiling holes, dilate by 1 voxel, and carve a guaranteed-free flight-path tube (`tube_radius_m = 0.55 m`).
     - Compute self-check metrics (`path_blocked_pct`, `ray_hit_pct`, `ceiling_hit_pct`, `floor_hit_pct`).
     - Export `collision_meta.json` + `collision_grid.bin` (zlib-compressed bitset, `np.packbits` x-major) and update `scene_bundle.json` automatically!
  2. **Explicit `hitboxes.json` & FastAPI Endpoints (`M3.3.P2`):**
     - Define `hitboxes.json` schema (`aabb` & `obb` obstacles/buildings/no-fly zones).
     - Add `GET /api/viewer/{job_id}/collision/meta`, `GET /api/viewer/{job_id}/collision/grid`, `GET /api/viewer/{job_id}/hitboxes`, and `PUT /api/viewer/{job_id}/hitboxes` in `src/d2m/api/routes_viewer.py` (with `StrictJSONResponse`, Pydantic validation, and path-traversal safety).
     - Mirror collision types & fetchers in `frontend/src/api/{types,client}.ts`.
  3. **Frontend `CollisionWorld` (`M3.3.P3`):**
     - `[NEW]` `frontend/src/viewer/collisionWorld.ts`: inflate `collision_grid.bin` via browser `DecompressionStream("deflate")` (with lightweight fallback), merge with `hitboxes.json` AABB/OBB boxes, and implement:
       - `resolveSphere(prevPos, nextPos, vel, radiusM)` — swept substepped sphere-vs-voxel + sphere-vs-AABB/OBB resolution with smooth **wall-sliding** (`dot(v_out, n) >= 0`).
       - `raycast(origin, dir, maxDistM)` & `probeSixDirections(pos, yaw)` (front/back/left/right/up/down distances for `M3.4` DJI radar & `N`-mode braking).
  4. **Simulator Wiring, Haptics & Debug Wireframe (`M3.3.P4`):**
     - Load `CollisionWorld` when entering Simulator mode in `ViewerPage.tsx`, pass `resolveSphere` into `simEngineRef.current.step(...)`, trigger `inputMgrRef.current.rumble(...)` on impact, and add toggleable **Hitbox / Voxel Debug Wireframe** overlay (`RouteOverlayCanvas.tsx` / `SimControlsDrawer.tsx`).
- **Out of Scope (deferred to later milestones):**
  - DJI 360° radar arc UI & virtual course gates (`M3.4`).
  - Real 360° Street-View inspector (`M3.5`).
  - Any `spirula-studio` code or model re-training.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| **`collision_meta.json`** | `d2m-collision build` | `routes_viewer.py`, `CollisionWorld` | `{ schema_version: "1.0", origin: [ox,oy,oz], voxel_m, dims: [nx,ny,nz], encoding: "zlib_packbits_xmajor", stats }` |
| **`collision_grid.bin`** | `d2m-collision build` | `GET /collision/grid`, `CollisionWorld` | `zlib.compress(np.packbits(grid.ravel()).tobytes(), 9)` |
| **`hitboxes.json`** | Optional user / `PUT /hitboxes` | `CollisionWorld`, debug wireframe | `{ schema_version: "1.0", boxes: [{ id, label, type: "aabb" \| "obb", center, size, quat_wxyz?, kind }] }` |
| **`CollisionWorld`** | `collisionWorld.ts` | `ViewerPage.tsx`, `flightPhysics.ts`, `M3.4` | `resolveSphere(...)`, `raycast(...)`, `probeSixDirections(...)`, `getDebugBoxes(...)` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M3.3.P1` — Clean-Room Voxel Collision Package (`src/d2m/collision/`)

#### Sub-Phase `M3.3.P1.1` — `voxel_grid.py` & `hitboxes.py`
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/__init__.py`
  2. `[NEW]` `src/d2m/collision/voxel_grid.py`:
     - `load_ply_collision_points(ply_path)` — fast binary/ASCII PLY reader extracting `xyz`, `opacity` (`sigmoid(opacity_logit)`), and `scale_max` (`exp(max(scale_0, scale_1, scale_2))`).
     - `build_collision_grid(xyz, opacity, scale_max, path_xyz, ...)` — solid voxelization, 26-neighbor floater pruning (`min_group=50`), floor & indoor ceiling hole closing, 1-voxel dilation, flown-path tube carving (`tube_radius=0.55 m`), and 18-ray quality metrics (`path_blocked_pct`, `ray_hit_pct`, `ceiling_hit_pct`, `floor_hit_pct`).
     - `encode_collision_grid(grid, origin, voxel_m)` & `decode_collision_grid(data, meta)` (exact `packbits` + `zlib` round-trip).
  3. `[NEW]` `src/d2m/collision/hitboxes.py`: Pydantic v2 `HitboxItem` (`aabb` / `obb`, finite floats, unit `quat_wxyz`) & `HitboxesFile` models + atomic JSON read/write.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests\unit\test_m3_3_collision.py tests\math\test_m3_3_collision_invariants.py -q`

#### Sub-Phase `M3.3.P1.2` — `d2m-collision` CLI & Real Anchor Builds
- **Agenda:**
  1. `[NEW]` `src/d2m/collision/cli.py` + `[MODIFY]` `pyproject.toml` (`d2m-collision = "d2m.cli.collision:main"` or `"d2m.collision.cli:main"`):
     - `d2m-collision build <run_dir> [--voxel 0.20] [--tube-radius 0.55] [--min-opacity 0.5]` — writes `collision_meta.json` + `collision_grid.bin` and updates `scene_bundle.json` (if present).
  2. Run `python -m d2m.collision.cli build` on both **`m2_5_0006_120s`** (outdoor) and **`v2_indoor_0006_150_210`** (indoor) and record `path_blocked_pct` & `ray_hit_pct`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\python.exe -m d2m.collision.cli build "C:\d2m_cache\runs\v2_indoor_0006_150_210"`

---

### Phase `M3.3.P2` — Backend Collision Endpoints & Frontend Client

#### Sub-Phase `M3.3.P2.1` — FastAPI Routes (`schemas.py`, `routes_viewer.py`) & TS Client
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/schemas.py`: add `HitboxItem`, `HitboxesPayload`, `CollisionMetaResponse`.
  2. `[MODIFY]` `src/d2m/api/routes_viewer.py`:
     - `GET /api/viewer/{job_id}/collision/meta` (`StrictJSONResponse`)
     - `GET /api/viewer/{job_id}/collision/grid` (`application/octet-stream` raw `collision_grid.bin`)
     - `GET /api/viewer/{job_id}/hitboxes` & `PUT /api/viewer/{job_id}/hitboxes` (atomic save + updates `scene_bundle.json` if present)
  3. `[MODIFY]` `frontend/src/api/{types,client}.ts`: add `CollisionMeta`, `HitboxItem`, `HitboxesFile`, `getViewerCollisionMeta`, `getViewerCollisionGrid`, `getViewerHitboxes`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests\api\test_m3_3_collision_api.py -q`

---

### Phase `M3.3.P3` — Frontend `CollisionWorld` (`collisionWorld.ts`)

#### Sub-Phase `M3.3.P3.1` — Zlib Bitset Decoder, Sphere-Slide & 6-Dir Raycast
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/collisionWorld.ts`:
     - `decodeCollisionGrid(compressedBytes, meta)` using `DecompressionStream("deflate")` (with pure-TS RFC 1950/1951 fallback or `inflateRaw` compatibility for Node/Vitest `jsdom`!).
     - `CollisionWorld` class:
       - `isVoxelSolid(i, j, k)` & `isPointSolid(pos)`
       - `resolveSphere(prevPos, nextPos, vel, radiusM)` — swept substepping (`step <= voxel_m * 0.5`), pushes sphere out of colliding voxels + `hitboxes.json` AABB/OBB boxes, and projects velocity onto contact tangent (`dot(v_out, n) >= 0`).
       - `raycast(origin, dir, maxDistM)` (3D DDA / step raycast against voxels + boxes).
       - `probeSixDirections(pos, yaw)` → `{ front, back, left, right, up, down, minDist }`.
       - `sampleNearbyWireframeBoxes(center, radiusM, maxBoxes)` for lightweight debug wireframe rendering.
- **Verification Command:** `npm --prefix frontend test -- collisionWorld`

---

### Phase `M3.3.P4` — Simulator Wiring, Haptics & Debug Wireframe Overlay

#### Sub-Phase `M3.3.P4.1` — `ViewerPage.tsx`, `SimControlsDrawer.tsx` & Wireframe Overlay
- **Agenda:**
  1. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`:
     - Fetch collision meta/grid + hitboxes asynchronously when entering `Simulator` mode (non-blocking if absent).
     - Pass `collisionWorldRef.current?.resolveSphere(...)` into `simEngineRef.current.step(...)` and call `inputMgrRef.current.rumble(0.6, 100)` when `nextSt.lastHit` transitions to `true`.
     - Add `showHitboxes` state (toggled by `RB`/View button or `SimControlsDrawer` switch) + flash subtle collision alert border on hit.
  2. `[MODIFY]` `frontend/src/components/SimControlsDrawer.tsx`: add Collision Status badge (`Loaded: X voxels / Y hitboxes` or `None`) + `Show Hitboxes / Voxels` toggle.
  3. `[MODIFY]` `frontend/src/components/RouteOverlayCanvas.tsx`: optional `debugBoxes` prop projecting nearby solid voxel cells & explicit `hitboxes.json` boxes as crisp wireframe rectangles/edges.
- **Verification Command:** `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build`

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `pytest tests/unit/test_m3_3_collision.py tests/api/test_m3_3_collision_api.py -q` & `vitest collisionWorld` | Voxelization, floater removal, hole fill, tube carve, `hitboxes.json` validation, API `404`/traversal checks, TS bitset decode & AABB/OBB hit |
| **L2 — Math / Geom** | `pytest tests/math/test_m3_3_collision_invariants.py -q` & `collisionWorld.test.ts` | `packbits`+`zlib` `(i,j,k)` index parity Python↔TS; `resolveSphere` guarantees non-penetration & `dot(v_out, n) >= 0`; swept step prevents tunneling |
| **L3 — Perf / VRAM** | Build timer + `collisionWorld` 1,000-query timing | Offline build `0 MB` VRAM, `< 15 s`; TS `resolveSphere` + 6-dir probe `< 0.5 ms/frame` |
| **L4 — Real Data** | `d2m-collision build` on `m2_5_0006_120s` (outdoor) & `v2_indoor_0006_150_210` (indoor) | Both build cleanly, low `path_blocked_pct`, high indoor `ray_hit_pct`, `scene_bundle.json` updated |
| **L5 — Regression** | Full `pytest -q` + `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build` | All `212+` pytest and `26+` vitest pass with `0` errors |

---

## 5. Quantitative Exit Gates & Closeout

`M3.3` is complete **only** when:
- [x] `src/d2m/collision/` + `d2m-collision build` + `/collision/*` & `/hitboxes` API + `collisionWorld.ts` + `ViewerPage` wiring & debug wireframe are implemented cleanly.
- [x] Both `m2_5_0006_120s` and `v2_indoor_0006_150_210` have built & validated `collision_meta.json` + `collision_grid.bin`.
- [x] All `L1`–`L5` tests pass (`218` pytest, `29/29` vitest, `tsc --noEmit` `0` err, `vite build` `2.35 s`).
- [x] `docs/archive/milestones/M3_3_REPORT.md` is written with measured build timings, `path_blocked_pct` / `ray_hit_pct` stats, and handoff notes for `M3.4`.
