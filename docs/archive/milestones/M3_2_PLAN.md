# M3.2 Plan — 6DOF Flight Physics, Full `Yaw`/`Pitch`/`Roll`, DJI `N`/`S`/`M` Modes & Xbox Gamepad

> **Status:** `Completed (PASS — M3_2_REPORT.md)`  
> **Depends On:** `M3.1` (`77f9845`, `M3_1_REPORT.md` status: `PASS`)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Playbook:** [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md)  
> **Branch:** `devohad`  
> **Target VRAM Ceiling:** **`0 MB` extra VRAM** *(Browser CPU/TypeScript simulator layer streaming `viewmat` over existing WebSocket CUDA renderer `< 1,500 MB`)*  
> **Testing Discipline:** Fast-first (`vitest` + `tsc --noEmit` + `vite build` + live Studio Viewer smoke on outdoor & indoor anchors).

---

## 1. Objective & Scope

Transform `ViewerPage.tsx` from a passive trajectory/free-fly viewer into an interactive **6DOF Drone Flight Simulator** inspired by **DJI Flight Simulator** and **DJI Virtual Flight** — adding continuous **yaw**, **pitch**, and **roll** attitude math, **`N` (Normal) / `S` (Sport) / `M` (Manual-Acro)** flight physics, **`LOS` (Line-of-Sight)** camera view, **Emergency Hover Brake** & **Return-to-Home (`RTH`)**, and plug-and-play **Xbox Gamepad API** support (`Mode 1 / Mode 2 / Mode 3`, deadzone, EXP curves, haptics) — while keeping all existing `Playback` and `Free Fly` modes 100% intact.

- **In Scope (`M3.2`):**
  1. **3-Axis Attitude & Quaternion Camera Math + `LOS` View (`M3.2.P1`):** Extend `frontend/src/viewer/cameraMath.ts` with quaternion-based `AttitudeState` (`pos`, `quatWxyz` / `yaw`, `pitch`, `roll`), `viewmatFromAttitude(...)` (`det(R) === +1`, zero gimbal lock in `M` mode), `chaseViewmatFromDrone(...)`, and `losViewmatFromHome(...)` (`LOS` camera standing at Home Point tracking the drone).
  2. **Fixed-Timestep Drone Physics Engine (`M3.2.P2`):** `[NEW]` `frontend/src/viewer/flightPhysics.ts` implementing DJI **`N` / `S` / `M`** flight modes, **Emergency Hover Brake**, **Return-to-Home (`RTH`)** autopilot spline, **Instant Reset** to Home / nearest safe `path.json` sample, and a clean plug-in **`CollisionResolver` hook** (wired to `M3.3` in the next milestone).
  3. **Unified `InputManager` (`M3.2.P3`):** `[NEW]` `frontend/src/viewer/inputManager.ts` normalizing **Keyboard+Mouse** and browser **Gamepad API** (`navigator.getGamepads()`): hot-plug detection, deadzone (`0.12`), DJI-style **EXP curves** & sensitivity, **`Mode 2` (default) / `Mode 1` / `Mode 3`** stick layouts, edge-triggered Xbox buttons (`A`/`B`/`X`/`Y`/`LB`/`RB`), and safe `vibrationActuator` haptic pulse helper.
  4. **Simulator UI & Controls Drawer (`M3.2.P4`):** Integrate `Simulator` mode alongside `Playback` and `Free Fly` in `frontend/src/pages/ViewerPage.tsx` + `[NEW]` `frontend/src/components/SimControlsDrawer.tsx` (Flight Mode `N/S/M`, Stick Mode `1/2/3`, Camera View `FPV/Chase/LOS`, Deadzone/EXP/Speed sliders, live Xbox stick-bar visualizer).
- **Out of Scope (deferred to later milestones):**
  - Voxel / hitbox collision geometry & building contact (`M3.3` — though `flightPhysics.ts` exposes the exact `CollisionResolver` interface now).
  - Virtual course rings/gates & DJI OSD/HUD overlay (`M3.4` — `M3.2` exposes clean `SimTelemetry` state for `M3.4` to consume).
  - Pause & 360° Real Footage Inspector (`M3.5` — `M3.2` wires the `inspect360` action hook cleanly).
  - Any backend CUDA or `spirula-studio` changes (`ViewerWsClient` already accepts `camera_mode: "free"` with arbitrary `4x4` `viewmat`!).

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| **`AttitudeState` & `viewmatFromAttitude`** | `cameraMath.ts` | `flightPhysics.ts`, `ViewerPage.tsx`, `M3.4` HUD | `pos: Vec3`, `quatWxyz: Quat4`, `yaw/pitch/roll` ENU helpers, `det(R) === +1` |
| **`FlightPhysicsEngine` & `SimState`** | `flightPhysics.ts` | `ViewerPage.tsx`, `M3.3`, `M3.4` | `step(input, dtS, resolver?)`, `FlightMode: "N" \| "S" \| "M"`, `SimCameraView: "fpv" \| "chase" \| "los"` |
| **`InputManager` & `FlightControlInput`** | `inputManager.ts` | `ViewerPage.tsx`, `SimControlsDrawer.tsx` | `{ throttle, strafe, forward, yawRate, boost, brake, actions }`, `StickMode: "mode1" \| "mode2" \| "mode3"` |
| **`SimControlsDrawer`** | `SimControlsDrawer.tsx` | `ViewerPage.tsx` | Collapsible simulator settings & live gamepad telemetry panel |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M3.2.P1` — 3-Axis Attitude, Quaternion Camera Math & `LOS` View

#### Sub-Phase `M3.2.P1.1` — Extend `cameraMath.ts` & `api/types.ts`
- **Agenda:**
  1. `[MODIFY]` `frontend/src/api/types.ts`: keep backend `CameraMode` (`"fpv" | "chase" | "overview" | "free"`) compatible with `ViewerRenderRequest`, and add frontend simulator types `FlightMode = "N" | "S" | "M"`, `StickMode = "mode1" | "mode2" | "mode3"`, `SimCameraView = "fpv" | "chase" | "los"`.
  2. `[MODIFY]` `frontend/src/viewer/cameraMath.ts`:
     - Add `Quat4 = [number, number, number, number]` (`w, x, y, z` body-to-ENU), `quatNormalize`, `quatMultiply`, `quatFromYawPitchRoll(yaw, pitch, roll)`, `yawPitchRollFromQuat(q)`, `quatRotateVec(q, v)`, and `quatApplyBodyRates(q, rollRate, pitchRate, yawRate, dtS)` (gimbal-lock-free integration for `M` mode!).
     - Add `viewmatFromPose(pos, quatWxyz)` building the OpenCV right-handed `[4, 4]` world-to-camera matrix (`+X` right, `+Y` down, `+Z` forward, `det(R) === +1`).
     - Add `chaseViewmat(dronePos, droneQuat, distM = 3.2, heightM = 1.0)` and `losViewmat(homePos, dronePos)` (with vertical-singularity fallback when drone is directly above Home Point).
- **Runtime Budget:** `< 0.05 ms` per call; zero NaN/Inf outputs.
- **Verification Command:** `npm --prefix frontend test -- cameraMath`

---

### Phase `M3.2.P2` — Fixed-Timestep Drone Physics Engine (`N` / `S` / `M`, `Hover Brake`, `RTH`)

#### Sub-Phase `M3.2.P2.1` — `frontend/src/viewer/flightPhysics.ts`
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/flightPhysics.ts`:
     - `SimState`: `{ pos, vel, quatWxyz, yaw, pitch, roll, mode: FlightMode, rthActive: boolean, hoverBraking: boolean, homePos: Vec3, homeQuat: Quat4, throttlePct: number, speedMps: number, vertSpeedMps: number, distHomeM: number }`.
     - Optional `CollisionResolver` callback type: `(prevPos: Vec3, nextPos: Vec3, vel: Vec3, radiusM: number) => { pos: Vec3; vel: Vec3; hit: boolean }`.
     - Fixed-timestep clamping (`dt` clamped to `[0, 0.05] s`, split into `<= 0.016 s` substeps):
       - **`N` (Normal):** Max horizontal speed `6 m/s`, vertical `3 m/s`; self-leveling pitch/roll proportional to stick; smooth auto-hover exponential velocity damping on stick release.
       - **`S` (Sport):** Max horizontal speed `14 m/s`, vertical `5 m/s`; sharper acceleration and visible banking roll tilt (`maxBank ~28°`), self-levels on release.
       - **`M` (Manual / Acro):** Body-frame angular rate integration (`quatApplyBodyRates`), zero auto-leveling, collective thrust along body `+Z` vs. gravity (`9.81 m/s²`) + air drag so true loops, dives, and rolls work cleanly.
     - **Safety Assists:**
       - `triggerHoverBrake()`: rapidly damps velocity to `0` and levels attitude.
       - `triggerRTH()`: ascends toward safe clearance (`max(pos.z, home.z + 2.5)`) and flies smoothly back to `homePos`, landing/hovering at Home; **automatically cancels** if user moves any flight stick (`> 0.15`).
       - `resetToHome()` / `resetToPoint(pos, quat)`: instant safe reset.
- **Runtime Budget:** `< 0.3 ms` per `rAF` tick.
- **Verification Command:** `npm --prefix frontend test -- flightPhysics`

---

### Phase `M3.2.P3` — Unified `InputManager` (Keyboard+Mouse + Xbox Gamepad API)

#### Sub-Phase `M3.2.P3.1` — `frontend/src/viewer/inputManager.ts`
- **Agenda:**
  1. `[NEW]` `frontend/src/viewer/inputManager.ts`:
     - Pure helper functions (easily unit-tested without browser hardware):
       - `applyDeadzoneAndExpo(raw, deadzone = 0.12, expo = 0.35)` — symmetric `[-1, 1] → [-1, 1]` curve preserving `0` inside deadzone and smooth fine control near center.
       - `mapSticks(axes, stickMode: StickMode)` supporting **`Mode 2`** (default: Left Y = Throttle, Left X = Yaw, Right Y = Pitch, Right X = Roll/Strafe), **`Mode 1`**, and **`Mode 3`**.
       - `pollGamepad(gamepadLike, prevButtons, config)` returning normalized `FlightControlInput` + rising-edge actions (`inspect360`, `hoverBrake`, `reset`, `rth` on hold, `cycleCamera`, `cycleMode`, `toggleCourse`, `toggleHitboxes`).
     - `InputManager` class managing keyboard state (`WASD`, `Q/E` continuous yaw, `R/F` or `Space/Ctrl` vertical, `Shift` boost, `B` brake, `H` RTH, `1/2/3` `N/S/M`), browser `gamepadconnected` / `gamepaddisconnected` listeners, and safe `rumble(intensity, durationMs)` via `vibrationActuator?.playEffect(...)`.
- **Runtime Budget:** `< 0.1 ms` per `rAF` poll.
- **Verification Command:** `npm --prefix frontend test -- inputManager`

---

### Phase `M3.2.P4` — `ViewerPage.tsx` Simulator Integration & `SimControlsDrawer.tsx`

#### Sub-Phase `M3.2.P4.1` — `SimControlsDrawer.tsx` & `ViewerPage.tsx` Wiring
- **Agenda:**
  1. `[NEW]` `frontend/src/components/SimControlsDrawer.tsx`: compact glassmorphic panel (collapsed by default or toggleable via `Tab` / HUD button) showing:
     - Flight Mode pills (`N` Normal / `S` Sport / `M` Acro)
     - Sim Camera View pills (`FPV` / `Chase` / `LOS`)
     - Stick Mode selector (`Mode 2` / `Mode 1` / `Mode 3`)
     - Sliders: Deadzone (`0.05–0.25`), EXP (`0.0–0.6`), Speed scale (`0.5×–2.0×`)
     - Quick buttons: **Hover Brake (`B`)**, **RTH (`H`)**, **Reset (`X`)**
     - Live Xbox controller status badge + 4-axis mini stick indicator.
  2. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`:
     - Add top-level mode toggle **`Playback | Free Fly | Simulator`** (preserving all existing `Playback` and `Free Fly` controls untouched).
     - In `Simulator` mode: run `InputManager` + `FlightPhysicsEngine` in the `rAF` loop, compute `viewmat` for `FPV` / `Chase` / `LOS`, and stream via `wsRef.current?.requestFrame({ camera_mode: "free", viewmat, ... })` whenever pose changes or settles.
     - Keep `F` (foveation), `G` (debug ring), `M` (3D map), `L` (route line), and `Snapshot` working identically in Simulator mode.
     - Wire clean placeholder callbacks for `inspect360` (`V` / Xbox `A` — toast until `M3.5`) and `toggleHitboxes` (`M3.3`).
- **Verification Command:** `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build`

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `npm --prefix frontend test` (`cameraMath.test.ts`, `flightPhysics.test.ts`, `inputManager.test.ts`) | Deadzone/EXP, Mode 1/2/3 stick mapping, edge-triggered Xbox buttons, `N` auto-hover decay, `S` speed cap, `M` angular rate persistence, `RTH` arrival & stick-cancel |
| **L2 — Math / Geom** | `cameraMath.test.ts` | `|‖q‖ - 1| < 1e-6`, `det(R) === +1` across all `yaw/pitch/roll` (including ±90° pitch in `M` mode), `losViewmat` finite directly above Home Point |
| **L3 — Perf / VRAM** | `flightPhysics` 1,000-step timing check + live CUDA Viewer VRAM | 1,000 physics steps `< 5 ms`; backend viewer VRAM unchanged (`< 1,500 MB`); `>= 60 FPS` sustained |
| **L4 — Live Integration** | Manual / headless smoke in Studio Viewer on `run-m2_5_0006_120s` (outdoor) & `run-v2_indoor_0006_150_210` (indoor) | Smooth `N`/`S`/`M` flight, `FPV`/`Chase`/`LOS` switching, `RTH`, and Xbox/keyboard controls without WebSocket errors |
| **L5 — Regression** | `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build` + `pytest tests/api/test_api_viewer_ws.py -q` | `0` TS/Vite errors; all existing frontend & backend viewer tests pass unchanged |

---

## 5. Quantitative Exit Gates & Closeout

`M3.2` is complete **only** when:
- [x] `cameraMath.ts`, `flightPhysics.ts`, `inputManager.ts`, `SimControlsDrawer.tsx`, and `ViewerPage.tsx` simulator integration are implemented cleanly.
- [x] All `L1`–`L5` tests pass (`vitest` `26/26`, `tsc --noEmit` `0` err, `vite build` `4.26 s`, `test_api_viewer_ws.py` `4/4`).
- [x] Existing `Playback` and `Free Fly` modes remain 100% regression-free.
- [x] `docs/archive/milestones/M3_2_REPORT.md` is written with measured test outputs, stick/mode docs, and handoff notes for `M3.3` & `M3.4`.

### Escalation Rules
Stop and escalate before hacking past any failure if:
- Any verification step fails **twice**.
- WebSocket frame streaming drops below `30 FPS` under continuous `rAF` simulator updates due to request queuing (verify `ViewerWsClient` backpressure handling first).
- Gimbal lock or `NaN` appears in `viewmat` during extreme `M`-mode maneuvers.
