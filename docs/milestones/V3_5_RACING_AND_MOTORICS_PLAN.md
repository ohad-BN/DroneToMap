# `V3.5` Plan — Fine Drone Motorics, Playback 360° Real View, GTA-Style Course Builder, Forza Racing Line & Virtual Rival Drone

> **Status:** `Draft — Ready for Approval`  
> **Depends On:** `V3` (`M3.1`–`M3.6`, `ae0c8ed`, all `PASS`)  
> **Engine Policy:** **100% on `DroneToMap V2` (`d2m_v2`)** — **zero re-training** of existing scenes!  
> **Branch:** `devohad`  
> **Pre-Made Test Target:** Existing indoor run **`run-v2_indoor_0006_150_210`** (`C:\d2m_cache\runs\v2_indoor_0006_150_210`, zero re-render!)

---

## 1. Summary of Requested Changes & Objectives

1. **High-Fidelity Quadcopter Motorics (`M3.7`):** Replace the simplified velocity-approach model in `flightPhysics.ts` with a researched **6DOF Rigid-Body + 4-Motor ESC/Rotor Dynamics** model (`200 Hz` internal sub-stepping) featuring:
   - First-order ESC/motor lag ($\tau_m = 0.030\text{ s}$) & quadratic thrust ($f_i = k_f \Omega_i^2$)
   - Rigid-body inertia tensor $J$, gyroscopic torque $\boldsymbol{\omega} \times (J\boldsymbol{\omega})$, and 4-rotor X-mixer allocation
   - Cascaded **PID Rate Controller** (for `M` Acro) + **Outer Angle Loop** (for `N` Normal & `S` Sport)
   - **Quadratic parasitic drag** + **rotor induced drag** + **Bramwell Ground Effect** ($h \le 4R_{\text{prop}}$)
   - **Fine micro-motorics** near hover (expo curve, micro-damping, crisp braking without twitchiness)
2. **360° Real View Everywhere (`Playback` & `Free Fly` + `Simulator`):**
   - Enable `KeyV` and a dedicated **`360° Real View`** button directly inside **`Playback`** (`PlaybackDock.tsx` / `FoveatedHud.tsx`) and **`Free Fly`** — not just Simulator mode.
   - In `Playback`, opening 360° Real View snaps to the **exact frame at current `tS`** (or nearest keyframe in `Free Fly`), supports A/B split vs. the paused 3DGS render, and resumes cleanly at `tS`.
3. **Clean Default Simulator Route (No Auto-Generated Gates):**
   - Entering `Simulator` mode **must NOT** auto-load `path_gates` or spawn virtual rings by default.
   - By default, **only the drone's original recorded flight path** (`path.json` yellow route line, controlled by `showRoute` / `L`) is shown. Virtual courses only appear when explicitly opened/built or played.
4. **GTA V-Style Course Builder + Forza Racing Line + Virtual Rival Drone (`M3.8`–`M3.9`):**
   - **Course Builder Mode:** Place pre-made virtual 3D assets directly in the scene (**Yellow Checkpoint Rings** like GTA V Air/Stunt Race Creator, **Start/Finish Arch**, optional **Boost Pad / Slalom Pylon**), nudge/rotate/undo/delete, and **Save Course** (`PUT /api/viewer/{id}/course`).
   - **Forza-Style Dynamic Racing Line:** Compute a smooth **Catmull-Rom / cubic Hermite spline** through placed yellow rings and render a **Forza-style curvature-colored ribbon + animated chevrons** (green = full throttle, amber = feather, red = tight turn/brake) guiding the pilot from ring to ring.
   - **Race / Play Mode + Virtual Rival Drone:** Press **Play Race** → `3-2-1-GO!` countdown, live split timer, **Virtual Ghost / Rival Drone** (3D projected drone + trail racing along the spline or your Personal Best lap!), and **Personal Best** persistence.
5. **Pre-Made Indoor Test Game (`M3.10`):**
   - Generate and save a pre-made, collision-checked **"Indoor Lab Ring Circuit"** (`course.json` + `ghost_lap`) directly inside `C:\d2m_cache\runs\v2_indoor_0006_150_210` using its existing `path.json` and `collision_grid.bin` — **zero re-training or re-rendering**.

---

## 2. Researched Quadcopter Motorics Blueprint (`M3.7`)

Grounded in standard UAV 6DOF flight-dynamics modeling (X-configuration quadcopter, right-handed **ENU**: `+X` East, `+Y` North, `+Z` Up):

### 2.1 Physical Parameters (DJI Avata-class ~410–450 g Cinewhoop / 3" FPV)
- Mass: $m = 0.45\text{ kg}$, Gravity: $g = 9.81\text{ m/s}^2$, Arm half-length: $L = 0.11\text{ m}$, Rotor radius: $R_{\text{prop}} = 0.065\text{ m}$
- Diagonal Inertia Tensor: $J = \text{diag}(0.0022,\; 0.0022,\; 0.0038)\text{ kg}\cdot\text{m}^2$
- Hover Rotor Speed: $\Omega_{\text{hover}} = \sqrt{\frac{mg}{4 k_f}}$ (normalized to `1.0` in dimensionless motor units so $f_i = \frac{mg}{4} u_i^2$, giving $\sim 2.2:1$ thrust-to-weight ratio at max throttle!)
- **First-Order ESC / Motor Lag:**
  $$\Omega_i[k+1] = \Omega_i[k] + \frac{\Delta t}{\tau_m}\left(\Omega_{i,\text{cmd}} - \Omega_i[k]\right), \quad \tau_m = 0.030\text{ s}$$
- **Bramwell Ground Effect** (active when height above floor/nearest downward ray $h \in (0.03, 4R_{\text{prop}})$ using `CollisionWorld.raycast(pos, [0,0,-1])` or `pos[2] - groundZ`):
  $$E(h) = \min\!\left(1.45,\; \frac{1}{1 - \left(\frac{R_{\text{prop}}}{4h}\right)^2}\right), \quad T_{\text{total}} = E(h)\sum_{i=1}^{4} f_i$$
- **Quadratic Parasitic Drag + Rotor Induced Drag:**
  $$\mathbf{F}_{\text{drag}} = -c_{d,\text{lin}} \mathbf{v} - c_{d,\text{quad}} |\mathbf{v}| \odot \mathbf{v}$$
  (tuned per flight mode: stronger horizontal rotor drag in `N` for crisp auto-brake, lighter aerodynamic drag in `S`/`M` for realistic momentum carry and cornering!).
- **6DOF Rigid-Body Integration (`200 Hz` internal substeps, $\Delta t_{\text{sub}} = 0.005\text{ s}$):**
  - Translational: $\dot{\mathbf{v}} = \mathbf{g}_{\text{ENU}} + \frac{1}{m} R(\mathbf{q}) \begin{bmatrix}0 \\ 0 \\ T_{\text{total}}\end{bmatrix} + \frac{1}{m}\mathbf{F}_{\text{drag}}$
  - Rotational: $\dot{\boldsymbol{\omega}} = J^{-1}\left(\boldsymbol{\tau}_{\text{ctrl}} - \boldsymbol{\omega} \times (J\boldsymbol{\omega})\right)$
  - Quaternion kinematics: $\dot{\mathbf{q}} = \frac{1}{2}\mathbf{q} \otimes [0, \omega_x, \omega_y, \omega_z]$

### 2.2 Cascaded Attitude & Fine-Motorics Controller
- **Inner Loop (200 Hz Rate PID on $\boldsymbol{\omega}_{\text{cmd}} - \boldsymbol{\omega}$):**
  - Anti-windup integral clamp + derivative-on-measurement (prevents derivative kick on sudden stick snaps!).
  - Produces body torques $\boldsymbol{\tau}_{\text{ctrl}} = [\tau_{\text{roll}}, \tau_{\text{pitch}}, \tau_{\text{yaw}}]$, mixed into 4 motor commands $u_{1..4} \in [0.05, 1.48]$.
- **Outer Loop (`N` & `S` Modes):**
  - Maps stick deflections to target tilt angles ($\pm 16^\circ$ in `N`, $\pm 32^\circ$ in `S`) and desired vertical velocity $v_{z,\text{cmd}}$ (altitude-hold PID when throttle stick is centered in `N`/`S`!).
  - **Fine Micro-Motorics:** Dual-stage expo + tiny velocity deadband near hover (`< 0.08 m/s`) so small stick nudges allow millimeter-accurate indoor maneuvering through yellow rings without drifting or oscillating.
- **Acro (`M`) Mode:**
  - Bypasses outer angle loop; sticks feed $\boldsymbol{\omega}_{\text{cmd}}$ directly with Betaflight-style RC Rate + Super Rate + Expo curve, and throttle controls collective motor RPM directly.

---

## 3. Phased Implementation Roadmap (`M3.7`–`M3.10`)

### `M3.7` — Researched 6DOF Quadcopter Motorics & Playback 360° Real View
* **Goal:** Upgrade `flightPhysics.ts` to full 200 Hz 4-motor 6DOF rigid-body dynamics + make 360° Real View accessible in `Playback` and `Free Fly` + remove auto-loaded course gates on Simulator entry.
* **Phases:**
  * **`M3.7.P1` — 4-Motor 6DOF Rigid-Body & Cascaded PID (`flightPhysics.ts`):**
    * `[MODIFY]` `frontend/src/viewer/flightPhysics.ts`:
      - Add internal `motorOmega: [number, number, number, number]`, `bodyOmega: Vec3`, `ratePidIntegral: Vec3`, `altHoldTargetZ: number | null`.
      - Run `200 Hz` fixed-step integration (`dtSub <= 0.005 s`), optional `groundZ` / downward `CollisionWorld` clearance for Ground Effect.
      - Keep `SimState` backward-compatible (`pos`, `vel`, `quatWxyz`, `yaw`, `pitch`, `roll`, `mode`, `rthActive`, `hoverBraking`, `speedMps`, `vertSpeedMps`, `distHomeM`, `throttlePct`, `lastHit`) plus optional `motorRpmsPct: [number, number, number, number]`.
      - Preserve `CollisionResolver` wall-slide & `RTH` / `Hover Brake` behavior.
  * **`M3.7.P2` — 360° Real View in `Playback` & `Free Fly`:**
    * `[MODIFY]` `frontend/src/components/PlaybackDock.tsx`: add a clean **`360° Photo`** button (`V`) right alongside `Route` and `3D Map` (shown when `hasFrames` is true).
    * `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`:
      - Fetch `getViewerBundle(jobId)` on load to know `has_frames`.
      - Allow `KeyV` in **all** modes (`playback`, `free`, `simulator`).
      - When triggered in `playback`, resolve the nearest frame to the drone's position at `tS` (and sync `initialYaw`/`initialPitch` from `trajectory.poseAt(tS, "fpv")`), pause playback, and resume cleanly at `tS` on close.
  * **`M3.7.P3` — Clean Default Simulator Route:**
    * `[MODIFY]` `frontend/src/pages/ViewerPage.tsx` & `frontend/src/components/SimControlsDrawer.tsx`:
      - Add `courseActive: boolean` defaulting to **`false`** on entering Simulator mode (`coursePreset` defaults to `"none"` / idle).
      - Only `showRoute` (the drone's original `path.json` trajectory) is shown by default!
      - Add explicit **"Open Course / Race"** and **"Course Builder"** buttons in `SimControlsDrawer.tsx`.
* **Tests (`M3.7`):**
  * Update `flightPhysics.test.ts`: verify motor lag response ($\tau_m = 0.03\text{ s}$), ground-effect lift boost near $z = 0.15\text{ m}$, quadratic drag terminal velocity, `N`/`S` altitude-hold stability, `M` acro flips without NaN, and `< 10 ms` per 200-step frame budget.
  * Add `PlaybackDock.test.tsx` assertion for `360° Photo` button + `ViewerPage` default `courseActive === false`.

---

### `M3.8` — GTA V-Style Course Builder & Saveable Custom Assets
* **Goal:** Build an intuitive in-scene **Course Builder** inside Simulator mode where the pilot flies around, places **Yellow Checkpoint Rings** (and Start/Finish / Boost / Pylon assets), adjusts them, and saves the course to `course.json`.
* **Phases:**
  * **`M3.8.P1` — Extended `course.json` Asset Schema (`src/d2m/course.py`, `schemas.py`, `types.ts`):**
    * Extend `CourseGate` / `CourseFile` with optional fields (100% backward-compatible with `M3.4`!):
      - `asset_type: "yellow_ring" | "start_arch" | "finish_arch" | "boost_ring" | "pylon"` (default `"yellow_ring"`)
      - `color: string` (default `"#facc15"` GTA-style bright yellow)
      - `best_time_s?: number | null`
      - `ghost_samples?: Array<{ t_s: number; pos: [number, number, number]; quat_wxyz: [number, number, number, number] }>`
    * Keep `PUT /api/viewer/{id}/course` validating and persisting `course.json` atomically.
  * **`M3.8.P2` — Builder State & 3D Placement Tool (`courseBuilder.ts` + `BuilderToolbar.tsx`):**
    * `[NEW]` `frontend/src/viewer/courseBuilder.ts`: pure immutable builder actions:
      - `placeAssetAtDrone(course, dronePos, droneYaw, assetType, offsetM = 2.0, radiusM = 1.4)` — places a yellow ring `2.0 m` ahead of the drone facing the pilot's heading (or directly at drone pos!).
      - `nudgeSelected(course, idx, deltaLocal)` / `rotateSelected(course, idx, dYaw)` / `resizeSelected(course, idx, dRadius)`
      - `deleteSelected(course, idx)` / `undo()` / `clearCourse()`
      - Auto-label `START` (first), `G1..Gn`, `FINISH` (last).
    * `[NEW]` `frontend/src/components/BuilderToolbar.tsx`: floating GTA-style bottom toolbar active in Builder Mode:
      - Asset palette (`Yellow Ring`, `Boost Ring`, `Pylon`)
      - `Place Ring (P)`, `Undo (Z)`, `Delete`, `Radius -/+`, `Rotate -/+`, `Clear`, **`Save Course`**, and **`Test / Play Race`**.
  * **`M3.8.P3` — Live Builder Preview in `RouteOverlayCanvas.tsx`:**
    * Render placed **GTA-style thick bright-yellow rings** (`#facc15` with dark outline + subtle glow), highlighted selected ring, and placement ghost reticle `2.0 m` in front of the drone before clicking `Place`!
* **Tests (`M3.8`):**
  * `courseBuilder.test.ts` (place, auto-label START/FINISH, undo, delete, rotate, resize) + `test_m3_4_course.py` extended for `asset_type`, `best_time_s`, and `ghost_samples`.

---

### `M3.9` — Forza-Style Dynamic Racing Line, Race Timer & Virtual Rival Drone
* **Goal:** Turn any saved/built yellow-ring course into a full **Forza-meets-FPV Racing Game** with a dynamic curvature-colored racing line, `3-2-1-GO!` race timer, and a **Virtual Rival / Ghost Drone** racing alongside you!
* **Phases:**
  * **`M3.9.P1` — Catmull-Rom Spline & Forza Curvature Line (`racingLine.ts`):**
    * `[NEW]` `frontend/src/viewer/racingLine.ts`:
      - Given ordered `CourseGate[]`, compute a smooth **centripetal Catmull-Rom spline** (`sampleRacingSpline(gates, samplesPerSeg = 16)`) passing cleanly through every ring center aligned with ring normals.
      - Compute local **curvature $\kappa$** at each sample → assign Forza color (`#22c55e` green straightaway, `#facc15` amber caution, `#ef4444` red tight corner) + target racing speed `targetSpeedMps`.
      - Compute spline arc-length parameterization so a **Virtual Rival Drone** can fly smoothly at realistic speed along the exact racing line!
  * **`M3.9.P2` — Forza Ribbon + Animated Chevrons (`RouteOverlayCanvas.tsx`):**
    * Render the Forza-style racing line slightly below the ring centerline (`-0.45 m` local offset, or centerline ribbon):
      - Perspective-clipped colored segments (green → amber → red)
      - Animated scrolling directional chevrons (`>>>`) flowing toward the next ring!
  * **`M3.9.P3` — Virtual Rival / Ghost Drone & Race Countdown (`raceManager.ts` + `FlightHud.tsx`):**
    * `[NEW]` `frontend/src/viewer/raceManager.ts`:
      - States: `"idle" | "countdown" | "racing" | "finished"` (`3... 2... 1... GO!` `2.4 s` countdown holding start position).
      - **Virtual Rival Drone:** if `course.ghost_samples` (a recorded Personal Best) exists, interpolates `ghost_samples` at `raceElapsedS`; otherwise flies an AI pace along `racingLine` at configurable difficulty (`Easy 4 m/s`, `Medium 7 m/s`, `Pro 10 m/s`!).
      - Projected in `RouteOverlayCanvas.tsx` as a sleek **cyan/magenta 3D Ghost Drone marker + fading motion trail** with live `YOU vs GHOST` split delta (`-0.42 s` / `+0.85 s`) in `FlightHud.tsx`!
      - On finish: compares `elapsedS` vs `best_time_s`; if faster, saves new `best_time_s` + recorded `ghost_samples` via `PUT /api/viewer/{id}/course`!
* **Tests (`M3.9`):**
  * `racingLine.test.ts` (spline passes through all ring centers, curvature coloring red on 90° turn vs green on straight, monotonic arc length).
  * `raceManager.test.ts` (countdown lock, ghost interpolation, finish detection, personal-best beat & ghost save trigger).

---

### `M3.10` — Pre-Made Indoor Test Race (`run-v2_indoor_0006_150_210`) & Full Verification
* **Goal:** Create a ready-to-play **"Indoor Lab Ring Circuit"** directly on `C:\d2m_cache\runs\v2_indoor_0006_150_210` (using its existing `path.json`, `splat.ply`, and `collision_grid.bin` — **zero re-training or re-rendering!**) and verify everything end-to-end.
* **Phases:**
  * **`M3.10.P1` — Generate Pre-Made Indoor Race (`course.json`):**
    * Write a small helper script / CLI command (`d2m-course seed-indoor` or Python one-liner in `src/d2m/course.py`) that samples 8 well-spaced **Yellow Rings** (`asset_type: "yellow_ring"`, `radius_m: 1.25`) along `C:\d2m_cache\runs\v2_indoor_0006_150_210\path.json`, verifies every ring center is collision-free against `collision_grid.bin`, generates a baseline AI ghost pace (`ghost_samples` at `3.8 m/s`), and saves `C:\d2m_cache\runs\v2_indoor_0006_150_210\course.json` + updates `scene_bundle.json`.
  * **`M3.10.P2` — Full L1–L5 Verification:**
    * Run `pytest -q` (all Python tests including updated `course.py` & `routes_viewer.py` tests).
    * Run `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, `npm --prefix frontend run build`.
    * Smoke-test `run-v2_indoor_0006_150_210` in the live Studio UI:
      1. `Playback`: verify `360° Photo` button & `V` key open the real dual-fisheye frame at `tS`.
      2. `Simulator` default: verify **no virtual gates** appear by default (only original `path.json` route).
      3. Load **Indoor Lab Ring Circuit** (or open **Builder** to place/move yellow rings) → see **Forza racing line**, press **Play Race** → `3-2-1-GO!`, race the **Virtual Ghost Drone**, and verify fine 6DOF motorics!

---

## 4. 5-Layer Testing Matrix

| Layer | Coverage | Command / Verification |
| :--- | :--- | :--- |
| **L1 — Unit** | `flightPhysics.test.ts` (motor lag, PID, drag, ground effect), `courseBuilder.test.ts`, `racingLine.test.ts`, `raceManager.test.ts`, `PlaybackDock.test.tsx`, `test_m3_4_course.py` | `npm --prefix frontend test` & `pytest tests/unit tests/api -q` |
| **L2 — Math / Geom** | 6DOF quaternion unit norm, energy/drag damping, Catmull-Rom spline $C^1$ continuity & curvature bounds, Forza color thresholds | `cameraMath.test.ts`, `racingLine.test.ts` |
| **L3 — Perf / VRAM** | `200 Hz` motorics physics `< 1.0 ms` per browser frame; spline + Forza chevrons `< 1.0 ms/frame`; **`0 MB` extra CUDA VRAM**; zero re-training | Browser `performance.now()` & `vite build` |
| **L4 — Real Indoor Anchor** | Pre-made `course.json` verified collision-free against `v2_indoor_0006_150_210\collision_grid.bin`; `Playback` `V` key opens real indoor dual-fisheye photo | Integration check on `C:\d2m_cache\runs\v2_indoor_0006_150_210` |
| **L5 — Regression** | All `225+` existing `pytest` and `35+` `vitest` tests remain green; `tsc --noEmit` & `vite build` `0` errors | Full suite run before closeout |
