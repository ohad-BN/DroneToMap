# M3.4 Plan — Virtual Course, Skill Drills & DJI-Style Flight HUD

> **Status:** `Completed (PASS — M3_4_REPORT.md)`  
> **Depends On:** `M3.2` (`53a63b1`, `M3_2_REPORT.md` status: `PASS`), `M3.3` (`2e9795b`, `M3_3_REPORT.md` status: `PASS`)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Playbook:** [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md)  
> **Branch:** `devohad`  
> **Target VRAM Ceiling:** **`0 MB` extra VRAM** *(Browser SVG/Canvas OSD & course logic `< 1.0 ms/frame`)*  
> **Testing Discipline:** Fast-first (`pytest` + `vitest` + `tsc --noEmit` + `vite build` + live outdoor & indoor Studio Viewer check).

---

## 1. Objective & Scope

Layer a game-style **Virtual Flight Course & Skill Drills** (3D checkpoint rings/gates, guide ribbon, lap/split timer, collision penalty tracking) and a crisp **DJI-Style Tactical Flight OSD/HUD** (mode badge `N/S/M`, heading compass tape, SVG artificial horizon, `H`/`H.S`/`V.S`/`D`, 360° obstacle proximity radar arc, battery/timer, and nearest-360°-frame indicator) onto the Simulator — without cluttering the viewport or overlapping existing `FoveatedHud` controls.

- **In Scope (`M3.4`):**
  1. **`course.json` Schema, Skill Drills & API (`M3.4.P1`):**
     - `[NEW]` `src/d2m/course.py` — Pydantic `CourseGate` & `CourseFile` schemas + 3 DJI-inspired preset generators from `path.json`:
       1. **`path_gates`:** evenly spaced checkpoint rings sampled along `path.json` (guaranteed collision-free).
       2. **`hover_box`:** precision hover zone centered near Home Point (hold inside radius for `N` s).
       3. **`slalom`:** alternating lateral precision gates along a safe corridor.
     - Add `GET /api/viewer/{job_id}/course` (auto-synthesizing `path_gates` when `course.json` is absent) & `PUT /api/viewer/{job_id}/course` in `src/d2m/api/routes_viewer.py` + `schemas.py` + TS client (`frontend/src/api/{types,client}.ts`).
  2. **`CourseEngine` & 3D Gate Projection (`M3.4.P2`):**
     - `[NEW]` `frontend/src/viewer/courseEngine.ts` — pure state machine tracking active gate index, signed plane-crossing detection (prevents reverse/skip cheating), hover-box dwell timer, distance/bearing to next gate, elapsed timer, collision penalty count, and completion summary.
     - `[MODIFY]` `frontend/src/components/RouteOverlayCanvas.tsx` — project 3D circular **checkpoint rings/gates** (depth-sorted, bright active next gate, dimmed future/completed gates, guide spline, and off-screen edge chevron pointer when facing away).
  3. **DJI-Style Tactical Flight OSD / HUD (`M3.4.P3`):**
     - `[NEW]` `frontend/src/components/FlightHud.tsx` — clean translucent OSD active in Simulator mode (toggleable):
       - **Top:** `N`/`S`/`M` badge, **Heading Compass Tape** (`yaw` `0°=N`, `90°=E` + next-gate pip), simulated battery/timer, course progress pill, Xbox controller pill.
       - **Center:** Subtle SVG **Artificial Horizon** (pitch ladder + roll bank bar) + minimalist crosshair + active gate distance.
       - **Bottom:** DJI OSD telemetry (`H` altitude ENU `z`, `H.S` horizontal speed, `V.S` vertical speed, `D` distance from Home), **360° Obstacle Proximity Radar Arc** driven by `CollisionWorld.probeSixDirections`, and `360° Inspect (V / A)` quick button.
  4. **Mini-Map & `ViewerPage` Integration (`M3.4.P4`):**
     - `[MODIFY]` `frontend/src/components/FlightMap3D.tsx` — optional `simPos` / `courseGates` props so the `M` overview map renders the live simulator drone position & gates.
     - `[MODIFY]` `frontend/src/pages/ViewerPage.tsx` & `SimControlsDrawer.tsx` — preset selector (`Path Gates | Hover Box | Slalom`), start/reset course button, HUD visibility toggle, and 6-dir radar probing in `rAF`.
- **Out of Scope (deferred to later milestones):**
  - Pause & Real 360° Street-View Modal (`M3.5` — `FlightHud` includes the `V / A` trigger button wired cleanly).
  - Online leaderboards or multi-drone networking.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| **`course.json` & `/course` API** | `src/d2m/course.py`, `routes_viewer.py` | `courseEngine.ts`, `ViewerPage.tsx` | `{ schema_version: "1.0", id, title, preset, gates: [{ id, pos, normal, radius_m, label }] }` |
| **`CourseEngine`** | `courseEngine.ts` | `ViewerPage.tsx`, `RouteOverlayCanvas.tsx`, `FlightHud.tsx` | `step(prevPos, nextPos, hit, dtS)` → `{ activeIdx, completed, elapsedS, penalties, nextGateDistM, nextGateBearingRad }` |
| **`FlightHud`** | `FlightHud.tsx` | `ViewerPage.tsx` | Renders DJI OSD, compass tape, artificial horizon, 360° radar arc, course status |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M3.4.P1` — `course.json` Schema, Preset Generators & Backend API
- `[NEW]` `src/d2m/course.py` (`CourseGate`, `CourseFile`, `generate_course_preset(path_json, preset="path_gates"|"hover_box"|"slalom")`).
- `[MODIFY]` `src/d2m/api/schemas.py`, `src/d2m/api/routes_viewer.py`: `GET /api/viewer/{job_id}/course?preset=path_gates` & `PUT /api/viewer/{job_id}/course`.
- `[MODIFY]` `frontend/src/api/{types,client}.ts`: `CoursePreset`, `CourseGate`, `CourseFile`, `getViewerCourse`, `putViewerCourse`.
- **Verification:** `C:\d2m_cache\venv\Scripts\pytest.exe tests\unit\test_m3_4_course.py tests\api\test_m3_4_course_api.py -q`

### Phase `M3.4.P2` — `CourseEngine` & 3D Checkpoint Rings (`RouteOverlayCanvas.tsx`)
- `[NEW]` `frontend/src/viewer/courseEngine.ts` (signed plane-crossing gate detection, hover-box dwell timer, collision penalty counter, course reset/start).
- `[MODIFY]` `frontend/src/components/RouteOverlayCanvas.tsx` (optional `courseGates` + `activeGateIdx` props: projects 3D rings with 16-segment clipped circles, active gate glow, and off-screen edge chevron).
- **Verification:** `npm --prefix frontend test -- courseEngine`

### Phase `M3.4.P3` — DJI-Style Tactical Flight HUD (`FlightHud.tsx`)
- `[NEW]` `frontend/src/components/FlightHud.tsx` (compass tape with `359°→0°` wrap, SVG artificial horizon, `N/S/M` badge, `H`/`H.S`/`V.S`/`D`, 360° obstacle proximity radar arc from `SixDirProbes`, course timer/gate counter, `360° Photo (V/A)` button).
- **Verification:** `npm --prefix frontend test -- FlightHud`

### Phase `M3.4.P4` — `FlightMap3D.tsx`, `SimControlsDrawer.tsx` & `ViewerPage.tsx` Wiring
- `[MODIFY]` `frontend/src/components/FlightMap3D.tsx` (optional `simPos` + `courseGates` rendering).
- `[MODIFY]` `frontend/src/components/SimControlsDrawer.tsx` & `frontend/src/pages/ViewerPage.tsx` (load course, step `CourseEngine` + `probeSixDirections` in `rAF`, preset switcher, HUD toggle).
- **Verification:** `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build`

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit & API** | `pytest tests/unit/test_m3_4_course.py tests/api/test_m3_4_course_api.py -q` & `vitest courseEngine FlightHud` | All 3 presets generate valid gates; gate pass/reject/dwell/penalty logic; API GET/PUT/404/security pass |
| **L2 — Math / Geom** | `courseEngine.test.ts` | Signed plane-crossing rejects backward flight & out-of-radius passes; compass wraps cleanly across `0°/360°` |
| **L3 — Perf / VRAM** | `CourseEngine` + `FlightHud` + `RouteOverlayCanvas` | `0 MB` extra VRAM; `< 1.0 ms/frame` overhead at `1080p` |
| **L4 — Real Data** | Auto-generate `path_gates` on `m2_5_0006_120s` & `v2_indoor_0006_150_210` | Valid collision-free gates generated for both real scenes |
| **L5 — Regression** | Full `pytest -q` + `npm --prefix frontend run typecheck; test; build` | All `218+` pytest and `29+` vitest pass with `0` errors |

---

## 5. Quantitative Exit Gates & Closeout
- [x] `course.py`, `/course` API, `courseEngine.ts`, 3D rings in `RouteOverlayCanvas.tsx`, `FlightHud.tsx`, `FlightMap3D.tsx`, and `ViewerPage.tsx` wiring complete.
- [x] All `L1`–`L5` checks passing (`221` pytest, `32/32` vitest, `tsc --noEmit` `0` err, `vite build` `2.38 s`).
- [x] `docs/archive/milestones/M3_4_REPORT.md` written with measured outputs and handoff notes for `M3.5`.
