# M3.3 Report — Real Building Hitboxes & Voxel Collision Engine

> **Status:** **`PASS`**  
> **Branch:** `devohad`  
> **Plan:** [M3_3_PLAN.md](M3_3_PLAN.md)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **VRAM:** **`0 MB`** *(Offline CPU voxel builder; browser `CollisionWorld` `< 0.5 ms/frame`)*

---

## 1. Summary of Delivered Artifacts

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **Clean-Room Voxel Collision Package** | `src/d2m/collision/{__init__,voxel_grid,hitboxes,cli}.py` | Fast PLY reader, opaque/compact Gaussian filter, 26-neighbor floater pruning, floor & indoor ceiling hole closing, 1-voxel dilation, flown-path tube carving, `zlib_packbits_xmajor_msb` codec, `HitboxItem`/`HitboxesFile` (`aabb` & `obb`), `d2m-collision` CLI (`pyproject.toml`) |
| **Backend Collision & Hitbox API** | `src/d2m/api/schemas.py`, `src/d2m/api/routes_viewer.py` | `GET /api/viewer/{id}/collision/meta`, `GET /api/viewer/{id}/collision/grid`, `GET/PUT /api/viewer/{id}/hitboxes` |
| **Frontend `CollisionWorld` & Client** | `frontend/src/viewer/collisionWorld.ts`, `frontend/src/api/{types,client}.ts` | `DecompressionStream("deflate")` + MSB x-major unpack, swept `resolveSphere` with wall-sliding, `raycast` & `probeSixDirections`, `sampleNearbyWireframeBoxes` |
| **Simulator Wiring & Debug Wireframe** | `frontend/src/pages/ViewerPage.tsx`, `SimControlsDrawer.tsx`, `RouteOverlayCanvas.tsx` | Wired `resolveSphere` into `FlightPhysicsEngine.step`, Xbox `rumble` + rose flash on impact, toggleable 3D voxel/hitbox debug wireframe overlay |
| **Tests (`L1`–`L5`)** | `tests/{unit,math}/test_m3_3_collision*.py`, `tests/api/test_m3_3_collision_api.py`, `frontend/src/viewer/__tests__/collisionWorld.test.ts` | Bitset parity, tube carving, AABB/OBB sliding & raycast, API round-trip & security |

---

## 2. 5-Layer Verification Evidence

| Layer | Command / Check | Measured Result |
| :--- | :--- | :--- |
| **L1 — Unit & API** | `pytest tests/unit/test_m3_3_collision.py tests/api/test_m3_3_collision_api.py -q` & `vitest collisionWorld` | **PASS** (`5` Python + `3` TS tests) |
| **L2 — Math / Geom** | `pytest tests/math/test_m3_3_collision_invariants.py -q` & `collisionWorld.test.ts` | **PASS** (MSB x-major `packbits` parity Python↔TS, guaranteed-free flight tube, non-penetration & `dot(v_out, n) >= 0` slide) |
| **L3 — Perf / VRAM** | Real build timings + `0 MB` VRAM | Indoor `0.57 s`, Outdoor `1.40M GS` `3.07 s`; `18.8 KB` / `122.1 KB` compressed `.bin` |
| **L4 — Real Anchors** | `python -m d2m.collision.cli build` on both real scenes | **`v2_indoor_0006_150_210`:** `dims=[136, 207, 65]`, `120,131` solid, `18.8 KB`, `path_blocked=8.74%`, **`ray_hit=98.32%`**<br>**`m2_5_0006_120s`:** `dims=[276, 418, 153]`, `490,310` solid, `122.1 KB`, **`path_blocked=0.0%`**, `ray_hit=53.52%` |
| **L5 — Full Regression** | `npm --prefix frontend run typecheck; test; build` + `pytest -q` | Frontend: `0` TS err, **`29/29`** Vitest (`3.88 s`), Vite build **`2.35 s`** · Backend: **`218 passed`** (`45.24 s`) |

---

## 3. Handoff for `M3.4` (Virtual Course, Skill Drills & DJI HUD)
- `CollisionWorld.probeSixDirections(pos, yaw)` is ready for `FlightHud.tsx` to render the **360° Obstacle Proximity Radar Arc** in `M3.4.P3`.
- `RouteOverlayCanvas.tsx` already projects 3D lines/boxes via `worldToCamera` + `clipSegmentToNearPlane` + `projectCameraPoint`, ready to add virtual checkpoint rings/gates in `M3.4.P2`.
