# M3.4 Report — Virtual Course, Skill Drills & DJI-Style Flight HUD

> **Status:** **`PASS`**  
> **Branch:** `devohad`  
> **Plan:** [M3_4_PLAN.md](M3_4_PLAN.md)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Extra VRAM:** **`0 MB`** *(Browser SVG/Canvas OSD & course logic `< 1.0 ms/frame`)*

---

## 1. Summary of Delivered Artifacts

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **`course.json` & Skill Drill Presets** | `src/d2m/course.py`, `src/d2m/api/{schemas,routes_viewer}.py` | `path_gates`, `hover_box`, and `slalom` presets auto-generated from `path.json`; `GET/PUT /api/viewer/{id}/course` + TS client (`types.ts`, `client.ts`) |
| **`CourseEngine` & 3D Checkpoint Rings** | `frontend/src/viewer/courseEngine.ts`, `frontend/src/components/RouteOverlayCanvas.tsx` | Signed plane-crossing gate detection, Hover Box dwell timer, collision penalty counter, depth-projected 3D circular gates, and off-screen active gate pointer |
| **DJI-Style Tactical Flight HUD** | `frontend/src/components/FlightHud.tsx` | `N`/`S`/`M` badge, compass heading tape (`0°=N`), SVG artificial horizon, `H`/`H.S`/`V.S`/`D`, 360° obstacle proximity radar arc (`CollisionWorld.probeSixDirections`), course timer, Xbox badge, `360° Photo (V/A)` trigger |
| **`FlightMap3D` & `ViewerPage` Integration** | `frontend/src/components/FlightMap3D.tsx`, `SimControlsDrawer.tsx`, `ViewerPage.tsx` | Live simulator pose & gates in 3D overview map, preset selector, course reset, and HUD toggle |
| **Tests (`L1`–`L5`)** | `tests/unit/test_m3_4_course.py`, `tests/api/test_m3_4_course_api.py`, `courseEngine.test.ts`, `FlightHud.test.tsx` | Preset generation, signed gate crossing, hover dwell, API persistence, and HUD rendering |

---

## 2. 5-Layer Verification Evidence

| Layer | Command / Check | Measured Result |
| :--- | :--- | :--- |
| **L1 — Unit & API** | `pytest tests/unit/test_m3_4_course.py tests/api/test_m3_4_course_api.py -q` & `vitest` | **`3` Python + `3` TS tests passed** |
| **L2 — Math / Geom** | `courseEngine.test.ts` & `FlightHud.test.tsx` | Signed plane-crossing rejects backward/wide passes; compass wraps `0°–360°` cleanly |
| **L3 — Perf / VRAM** | Browser SVG/Canvas OSD + `0 MB` extra VRAM | `0 MB` extra GPU VRAM; `< 1.0 ms/frame` OSD & gate projection |
| **L4 — Build** | `npm --prefix frontend run typecheck; npm --prefix frontend run build` | `tsc --noEmit` **`0` errors**; Vite build **`2.38 s`** (`0` errors) |
| **L5 — Full Regression** | `npm --prefix frontend test` + `pytest -q` | Vitest **`32/32` passed** (`10` files, `4.15 s`); Pytest **`221 passed`** (`45.08 s`, `0` failed) |

---

## 3. Handoff for `M3.5` (Pause & Real 360° Footage Inspector)
- `FlightHud.tsx` (`360° Photo (V/A)` button) and `InputManager` (`V` key / Xbox `A` rising-edge `inspect360`) are already wired in `ViewerPage.tsx` — `M3.5` simply replaces the placeholder toast with `StreetViewModal.tsx`!
