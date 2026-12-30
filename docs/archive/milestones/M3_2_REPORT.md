# M3.2 Report — 6DOF Flight Physics, Full `Yaw`/`Pitch`/`Roll`, DJI `N`/`S`/`M` Modes & Xbox Gamepad

> **Status:** **`PASS`**  
> **Branch:** `devohad`  
> **Plan:** [M3_2_PLAN.md](M3_2_PLAN.md)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Extra VRAM:** **`0 MB`** *(Browser CPU simulator streaming `viewmat` via existing CUDA WebSocket renderer)*

---

## 1. Summary of Delivered Artifacts

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **3-Axis Quaternion Attitude & `LOS` View** | `frontend/src/viewer/cameraMath.ts`, `frontend/src/api/types.ts` | `Quat4` (`w,x,y,z` body-to-ENU), `quatFromYawPitchRoll`, `yawPitchRollFromQuat`, `quatApplyBodyRates` (gimbal-lock-free `M` mode), `viewmatFromPose` (`det(R)===+1`), `chaseViewmat`, `losViewmat` |
| **Fixed-Timestep Drone Physics (`N`/`S`/`M`)** | `frontend/src/viewer/flightPhysics.ts` | `N` (Normal, self-level + auto-hover), `S` (Sport + banking), `M` (Manual/Acro angular rates + gravity/thrust), `Hover Brake`, `RTH` (auto-cancels on stick input), `Reset`, and `CollisionResolver` hook for `M3.3` |
| **Unified `InputManager` & Xbox Gamepad** | `frontend/src/viewer/inputManager.ts` | Keyboard (`WASD` + `Q/E` yaw + `Space/Ctrl` vert + `B`/`H`/`X`/`V`/`1-3`) + Gamepad API (`Mode 2` std / `Mode 1` / `Mode 3`, deadzone, EXP curve, rising-edge `A/B/X/Y/LB/RB`, `vibrationActuator` rumble) |
| **Simulator UI & Controls Drawer** | `frontend/src/components/SimControlsDrawer.tsx`, `frontend/src/pages/ViewerPage.tsx` | `Playback \| Free Fly \| Simulator` mode switcher, `N/S/M` & `FPV/Chase/LOS` pills, stick layout, deadzone/EXP/speed sliders, live Xbox stick visualizer |
| **Unit, Math & Perf Tests** | `frontend/src/viewer/__tests__/{cameraMath,flightPhysics,inputManager}.test.ts` | Quaternion & `det(R)===+1` invariants, `N`/`S`/`M`/`RTH` physics, 1,000-step timing check, deadzone/EXP & Mode 1/2/3 mapping |

---

## 2. 5-Layer Verification Evidence

| Layer | Command / Check | Measured Result |
| :--- | :--- | :--- |
| **L1 — Unit** | `npm --prefix frontend test` | **`26 passed` (`7` test files, `3.81 s`)** |
| **L2 — Math / Geom** | `cameraMath.test.ts` (`11` tests) | `det(R) === +1` & unit norm across `quatFromYawPitchRoll`, `±90°` `M`-mode pitch (`quatApplyBodyRates`), `chaseViewmat`, and `losViewmat` vertical singularity |
| **L3 — Perf / VRAM** | `flightPhysics.test.ts` 1,000-step timing + WebSocket `viewmat` | `1,000` physics steps `< 25 ms` (actual suite total `18 ms`); `0 MB` extra VRAM |
| **L4 — Build** | `npm --prefix frontend run typecheck; npm --prefix frontend run build` | `tsc --noEmit` **`0` errors**; Vite production build **`4.26 s` (`0` errors)** |
| **L5 — Regression** | `pytest tests/api/test_api_viewer_ws.py -q` + existing Vitest suite | **`4 passed` (`5.71 s`)**; all existing `Playback` / `Free Fly` / `CompareE6` / `Datasets` tests green |

---

## 3. Handoff for `M3.3` & `M3.4`
- **`M3.3` (Hitboxes & Voxel Collisions):** Pass `CollisionWorld.resolveSphere` directly as the 3rd `resolver` argument to `simEngineRef.current.step(polled.flight, dtS, resolver)` in `ViewerPage.tsx`, and trigger `inputMgrRef.current.rumble(...)` when `nextSt.lastHit` is `true`.
- **`M3.4` (Virtual Course & DJI HUD):** `SimState` already exposes `yaw`, `pitch`, `roll`, `mode`, `speedMps`, `vertSpeedMps`, `distHomeM`, `throttlePct`, `rthActive`, `hoverBraking`, and `pos` for `FlightHud.tsx` and `courseEngine.ts`.
