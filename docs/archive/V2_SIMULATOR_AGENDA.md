# DroneToMap `V2` Agenda — Flight Simulator, Collisions, 360° Footage Inspector & Engine-Agnostic Strategy

> **Audience:** AI coding/planning agents and developers working on branch `devohad` (referred to as `ohaddev` in notes).  
> **Language:** English (canonical technical specification).  
> **Status:** Phase 0 Indoor Test **COMPLETE** (`run-v2_indoor_0006_150_210`: `21.55 / 22.91 dB`, `SSIM 0.8013`, `1,651 MB` VRAM, `208.2 FPS @ 1080p`). **Engine Policy:** Staying **100% on `DroneToMap V2` (`d2m_v2`)** (`devenav` is NOT ready yet, and no `spirula-studio` export) — do NOT switch engines until Ohad explicitly instructs, while keeping the frozen Scene Bundle Contract (`quat_wxyz` body-to-ENU) intact.  
> **Authoritative Execution Roadmap:** [docs/archive/milestones/V3_ROADMAP.md](milestones/V3_ROADMAP.md) (`M3.1`–`M3.6`).  
> **Related Docs:** [PROJECT_BRIEF.md](PROJECT_BRIEF.md) · [ROADMAP.md](ROADMAP.md) · [ARCHITECTURE_SPEC.md](ARCHITECTURE_SPEC.md) · [V2_BENCHMARK_REPORT.md](../V2_BENCHMARK_REPORT.md)

---

## 1. Context & Current Project State

### 1.1 Branch & Parallel Work
- **This branch (`devohad`):** Completed `V1` (`M0`–`M11`) and `V2` (`M2.1`–`M2.5` with `nvdec`, dense Rig-BA, `MCMCStrategy`, ENU cubemap skybox, 3D bilagrid, loop-safe `neighbor_dedup` chunking, and clean-room `d2m_cuda_ops`). Frontend is React 18 + TypeScript + Vite (`frontend/`), backend is FastAPI (`src/d2m/api/`).
- **Einav's branch (`devenav`):** Working in parallel to match **`spirula-studio`** quality and training speed by rewriting hot paths in C/C++ and adapting reconstruction algorithms.
- **Professor's Feedback:**
  1. **Outdoor environment:** Already **very good** on our current pipeline (and can be pushed even further using Spirula-level reconstruction).
  2. **Indoor environment:** The **only** indoor attempt so far did **not** produce a good result. Needs **one controlled validation run** on `V2` to measure real indoor viability before investing more tuning time.
  3. **Product expansion:** Evolve from a passive 6DOF environment viewer into an **interactive Drone Flight Simulator** with game-like features, real collisions, and on-demand inspection of the original 360° captured footage.

### 1.2 Core Architectural Principle: Engine-Agnostic Feature Layer
**All new simulator features MUST be decoupled from the reconstruction engine.**

Whether the 3D scene comes from:
- **`DroneToMap V2`** (`gsplat` + `d2m_cuda_ops`),
- **`spirula-studio`** (exported `.ply`/`.splat` + camera poses as a fallback/high-quality baseline), or
- **Einav's `devenav` engine** (future drop-in replacement),

the **flight simulator, Xbox controller input, HUD, virtual course, collision/hitboxes, and 360° Street-View inspector** must consume a single frozen **Scene Bundle Contract** (Section 4). If we swap the reconstruction engine later, **100% of these features transfer unchanged**.

> [!IMPORTANT]
> **Clean-Room Rule:** Never copy or link `GPLv3` code from `../spirula-studio/` into `DroneToMap(360MoreBetter)`. Using `spirula-studio` externally to export a scene asset (`.ply` + poses) for testing or demos is fine; all code inside `DroneToMap(360MoreBetter)` must remain original.

---

## 2. Professor's Feature Requirements (V2 Scope)

### 2.1 Flight Simulator Mode (Beyond Passive Viewer)
Keep existing Studio dashboard and playback/free-fly viewer modes working, and add a dedicated **Flight Simulator** mode:
- Physics-driven drone motion: velocity, acceleration, drag/damping, hover stability, max speed limits, sprint/boost, and collision response (stop + slide along surface, optional soft bounce & warning feedback).
- Smooth camera modes: **FPV (Cockpit)**, **Chase**, and **Overview / Free-Fly** (reusing existing `ViewerPage.tsx` concepts).
- Reset-to-start / return-to-nearest-safe-path action (so users cannot get permanently stuck inside geometry).

### 2.2 Orientation & Controls — Clarification on **Yaw** (and Roll)
- **What exists today:** `frontend/src/viewer/cameraMath.ts` defines `FreeCameraState` with `{ pos: Vec3, yaw: number, pitch: number }` (ENU world coordinates: `+X` East, `+Y` North, `+Z` Up; pitch clamped to `[-85°, +85°]`). Yaw currently changes only via mouse drag.
- **What is missing & should be added:**
  1. **Active Yaw Control:** Dedicated continuous **yaw rate** input bound to keyboard (`Q`/`E` or `A`/`D` depending on mode) and Xbox controller stick (`Left Stick X` in standard Drone Mode 2).
  2. **Roll / Banking Attitude (Simulator Feel):** Extend simulator state to full **3-axis attitude (`yaw`, `pitch`, `roll`)** using quaternion-safe rotation math (keeping `det(R) === +1` in `cameraMath.ts` / backend `camera.py`). Keep `roll` optional (e.g., visual banking tilt in FPV/chase, level-locked in free-fly).
  3. **Input Normalization Layer:** One unified `FlightControlInput` struct `{ throttle, strafe, forward, yawRate, boost, brake }` fed by **Keyboard+Mouse** or **Gamepad**.

### 2.3 Gamepad / Controller Support (Xbox First)
- Use the browser **Gamepad API** (`navigator.getGamepads()`) inside the viewer `rAF` loop — zero extra backend dependencies.
- Features:
  - Hot-plug detection & connection badge in HUD.
  - Configurable **deadzone** (default `0.12`) and **expo curve** for smooth precision flight.
  - **Default Layout — Drone Mode 2** (with toggle for **Viewer / FPS Mode**):
    - `Left Stick Y`: Throttle (Ascend / Descend)
    - `Left Stick X`: **Yaw** (Rotate Left / Right)
    - `Right Stick Y`: Pitch (Forward / Backward)
    - `Right Stick X`: Roll / Strafe (Left / Right)
    - `RT / LT`: Speed / Boost multiplier (or fine slow-motion precision)
    - `A`: Toggle **Pause & Inspect 360° Real Footage** (Street-View mode)
    - `B`: Hover / Emergency Brake
    - `X`: Reset to nearest safe flight-path point
    - `Y`: Cycle Camera / Foveation mode
    - `LB / RB`: Toggle Virtual Route / Hitbox Debug Wireframe
  - Optional haptic rumble via `gamepad.vibrationActuator` on building collision or proximity alert.

### 2.4 Virtual Course / Route & Game-Style HUD
- **Virtual Route / Course:**
  - Extend `RouteOverlayCanvas.tsx` and `trajectory.ts` to render a **game-style virtual flight path** in 3D space: spline guide ribbon, **numbered checkpoint rings / gates**, start & finish markers, and next-gate highlight.
  - Support both auto-generated courses (sampled along the reconstructed drone `path.json`) and custom JSON course files (`course.json`).
  - Simple course state: active checkpoint index, distance to next gate, elapsed timer, and gate-pass detection.
- **Flight HUD Overlay:**
  - **Heading / Compass tape** (`yaw` in degrees, `0° = N`, `90° = E`).
  - **Artificial horizon** (pitch & roll indicator).
  - **Altitude** (ENU `z` in meters; relative height above ground/takeoff).
  - **Speed & Throttle** (`m/s` + bar).
  - **Collision / Proximity warning** indicator (distance to nearest solid obstacle).
  - **Mini-map** integration (toggleable, reusing `FlightMap3D.tsx`).
  - **Controller status**, **FPS**, and **Foveation mode** (`off / balanced / aggressive`) pill.

### 2.5 Real Building Hitboxes & Collision System
Provide real physical collision detection to stop/warn the simulator when hitting buildings, walls, ground, or obstacles:
- **Layer 1 — Automatic Voxel Occupancy Grid (Primary, Engine-Agnostic):**
  - Build a compact 3D voxel occupancy grid (default `0.20 m` voxel size) from opaque, small Gaussians inside `splat.ply` (excluding distant sky/hills and small isolated floaters).
  - **Reuse proven design** from `../drone360-gaussian-splatting/src/drone360/collision.py`:
    1. Filter Gaussians by `opacity > min_opacity` and `scale_max < max_scale`.
    2. Drop small disconnected floater components (26-neighbor flood fill).
    3. Close small holes in floor (and ceiling for indoor scenes).
    4. Dilate solid voxels by 1 cell to seal thin-wall pinholes.
    5. Carve out a safe tube around the known flown trajectory (`path.json`).
  - Compute self-check metrics: `path_blocked_pct` (low is good) and `ray_hit_pct` (high in closed indoor spaces).
  - Export as compressed bit array (`collision_grid.bin`) + metadata (`collision_meta.json`).
- **Layer 2 — Optional Explicit Hitboxes (`hitboxes.json`):**
  - Support manual/parametric **AABB / OBB bounding boxes** for key buildings, pillars, or no-fly zones where clean box geometry is preferred over voxels.
  - Both layers feed a unified `CollisionWorld` interface in the frontend (and optional server-side check) supporting:
    - Sphere-vs-world collision detection & slide response (`droneRadius ≈ 0.35 m`).
    - Raycast / proximity distance query for HUD warnings.
    - Toggleable **Debug Wireframe Overlay** showing solid voxels / hitboxes for verification.

### 2.6 Pause & Inspect Real 360° Footage ("Google Street View" Mode)
- At **any moment** while flying/viewing, the user can press a button (UI button, `V` key, or Xbox `A`) to:
  1. **Pause** the simulator at the exact current pose `(pos, yaw, pitch, roll)`.
  2. Query the **nearest captured real 360° frame** from `frames_index.json` (weighted by Euclidean position distance, optionally checking line-of-sight/facing angle).
  3. Open an interactive **360° Real Footage Inspector** overlay displaying the **actual drone photograph** (not the splat render!).
- Inspector capabilities:
  - **360° rotation** (mouse drag or Xbox right stick) to look in any direction (yaw/pitch) around the real capture.
  - **Zoom in / out** (mouse wheel or Xbox triggers — adjusts camera FOV smoothly, e.g. `25°–100°`).
  - **Frame stepping** (`Prev / Next` captured frame along the flight path, like clicking forward/back in Street View).
  - **Side-by-side / split or quick A/B toggle** comparing the real 360° frame against the 3DGS render.
  - **Resume Flight** button returning smoothly to the paused simulator pose (or optionally teleporting to the inspected frame's position).
- **Source format support:**
  - Support **equirectangular JPG/PNG** directly on a WebGL/Three.js inside-out sphere (`SphereGeometry` + `BackSide`).
  - Support **raw unstitched dual-fisheye** (`front/` + `rear/` frames from `osv-extract`) via a lightweight dual-fisheye projection shader or backend stitch-on-demand cached endpoint, so we do **not** require manual DJI Studio export!

---

## 3. Indoor Validation Gate & Engine Decision Tree

```mermaid
flowchart TD
    A["Phase 0: Run 1 controlled Indoor test on V2 (M2.5)"] --> B{"Indoor quality acceptable?"}
    B -- "Yes" --> C["Stay on DroneToMap V2 engine"]
    B -- "No" --> D["Use Spirula Studio externally to export high-quality scenes"]
    C --> E["Freeze Scene Bundle Contract"]
    D --> E
    E --> F["Build Simulator Features on devohad\n(Input, Yaw/Roll, Hitboxes, Route/HUD, 360 Inspector)"]
    G["Einav on devenav (C/algo rewrite)"] -. "If parity/win achieved" .-> H["Swap Reconstruction Engine Only\n(100% of simulator features transfer)"]
    F --> H
```

- **Phase 0 Rule:** Do **not** spend multiple days debugging indoor reconstruction before running a single clean baseline test with `V2 M2.5` (and comparing against `spirula-studio` on the exact same clip if needed).
- **Decoupling Guarantee:** Simulator features are built **above** the Scene Bundle Contract and never import `gsplat`, `d2m_cuda_ops`, or `spirula` internals into the frontend or simulator logic.

---

## 4. Frozen Scene Bundle Contract (Engine-Agnostic)

Every reconstruction engine (`DroneToMap V2`, `Spirula Export Adapter`, or future `devenav`) outputs (or maps to) a directory described by `scene_bundle.json`:

```json
{
  "bundle_version": "1.0",
  "scene_id": "campus_0006_120s",
  "engine": "d2m_v2 | spirula_export | devenav",
  "coordinate_frame": "ENU_right_handed_meters",
  "splat_path": "splat.ply",
  "skybox_path": "skybox.npz",
  "path_json": "path.json",
  "frames_index_json": "frames_index.json",
  "collision_meta_json": "collision_meta.json",
  "collision_grid_bin": "collision_grid.bin",
  "hitboxes_json": "hitboxes.json",
  "course_json": "course.json"
}
```

### Key File Contracts
1. **`path.json`** *(already exists)*: Ordered flight trajectory samples (`t_s`, `pos` ENU, orientation).
2. **`frames_index.json`** *(new)*: Array of real captured keyframes (~3/s, one entry per extracted keyframe):
   `{ frame_id, t_s, pos: [x,y,z], quat_wxyz: [w,x,y,z], format: "equirect" | "dual_fisheye", url_equirect?, url_front?, url_rear? }`
   - **`quat_wxyz` convention:** Matches `path.json` (`src/d2m/gs/export.py`) — **drone body-to-ENU** unit quaternion `[w, x, y, z]` (right-handed meters: `+X` East, `+Y` North, `+Z` Up). No `xyzw` reordering needed.
   - *(Optional future field: `rig_extrinsics` if a camera-to-body offset is needed for precise dual-fisheye stitching.)*
3. **`collision_meta.json` + `collision_grid.bin`** *(new)*: Grid origin `[ox, oy, oz]`, `voxel_size_m`, dims `[nx, ny, nz]`, compression (`zlib_bitset`), self-check metrics (`path_blocked_pct`, `ray_hit_pct`).
4. **`hitboxes.json`** *(optional)*: Explicit AABB/OBB obstacles `{ id, label, type: "aabb" | "obb", center, size, rot_quat? }`.
5. **`course.json`** *(optional)*: Virtual course checkpoints `{ id, pos, normal, radius_m, label }`.

---

## 5. Phased Execution Plan (For `devohad`)

| Phase | Scope | Primary Files / Modules | Exit Gate |
| :--- | :--- | :--- | :--- |
| **P0** | **Indoor Validation Run** | CLI run on indoor `.OSV` slice (`V2 M2.5`) + short report | Honest PSNR/SSIM/visual verdict → Pick `V2` or `Spirula` export as temp scene source |
| **P1** | **Scene Bundle Contract & Adapter** | `src/d2m/api/schemas.py`, `routes_viewer.py`, optional `scripts/import_spirula_bundle.py` | Both a `V2` run and a `Spirula`-exported `.ply` load cleanly in viewer |
| **P2** | **Flight Simulator Core + Yaw/Roll + Xbox Gamepad** | `frontend/src/viewer/cameraMath.ts`, `flightPhysics.ts`, `inputManager.ts`, `ViewerPage.tsx` | Smooth keyboard + Xbox Mode 2 flight (`yaw/pitch/roll`, deadzone, expo, hot-plug) |
| **P3** | **Building Hitboxes & Voxel Collisions** | `src/d2m/collision/` (adapted from `drone360/collision.py`), `GET /api/viewer/{id}/collision`, `frontend/src/viewer/collisionWorld.ts` | Solid walls block/slide drone; `path_blocked_pct` low; debug wireframe toggle works |
| **P4** | **Virtual Course / Route & Game HUD** | `frontend/src/components/FlightHud.tsx`, `RouteOverlayCanvas.tsx`, `course.json` | Checkpoints/rings render in 3D, HUD shows heading/horizon/alt/speed/warnings |
| **P5** | **Pause & Real 360° Footage Inspector** | `GET /api/viewer/{id}/frames`, `GET /api/viewer/{id}/frame/{id}/image`, `frontend/src/components/StreetViewModal.tsx` | Pause anywhere → opens nearest real 360° frame with pan/tilt/zoom + resume |
| **P6** | **Verification & Demo Polish** | Unit/math tests (`vitest` + `pytest`), E2E check on outdoor & indoor scenes | Existing `203+` pytest still green; smooth 60+ FPS demo flow with Xbox controller |

---

## 6. Guardrails & Verification Standards
- **Hardware & Environment:** Windows PowerShell 5.1 (no `&&`/`||`, no POSIX commands), RTX 4070 Laptop GPU (`8,188 MiB` VRAM, hard cap `< 7,200 MB`), ASCII cache dir `C:\d2m_cache`.
- **Coordinate Consistency:** Keep **right-handed ENU (`+X` East, `+Y` North, `+Z` Up)** across camera math, collision voxels, hitboxes, virtual course, and 360° frame poses (`det(R) === +1`, quaternion norm `≈ 1`).
- **No Regression:** Existing Studio pages (`Datasets`, `Jobs`, `JobDetail`), `V2` CLI benchmarks, and non-simulator viewer modes must remain intact.
- **Test Layers Required per Phase:** Unit tests (input deadzone/mapping, collision grid parsing, nearest-frame lookup), math tests (yaw/pitch/roll quaternion & `det(R) === +1`, sphere-vs-voxel/AABB response), API tests (collision & frame endpoints + path-traversal security), and manual/E2E verification with real outdoor + indoor bundles.
