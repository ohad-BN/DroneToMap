# M3.5 Plan — Pause & Real 360° Footage Inspector ("Google Street View" Mode)

> **Status:** `Completed (PASS — M3_5_REPORT.md)`  
> **Depends On:** `M3.1` (`77f9845`, `M3_1_REPORT.md` status: `PASS`), `M3.4` (`4afc8ea`, `M3_4_REPORT.md` status: `PASS`)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Playbook:** [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md)  
> **Branch:** `devohad`  
> **Target VRAM Ceiling:** **`0 MB` backend CUDA VRAM** *(Three.js WebGL2 texture `< 50 MB` GPU memory; frame open `< 250 ms`)*  
> **Testing Discipline:** Fast-first (`pytest` + `vitest` + `tsc --noEmit` + `vite build` + live verification on outdoor `m2_5_0006_120s` & indoor `v2_indoor_0006_150_210`).

---

## 1. Objective & Scope

Allow the pilot to **pause the simulator (or viewer) at any moment** (`V` key, HUD `360° Photo (V/A)` button, or Xbox `A` button) and immediately open the **nearest real captured 360° drone photograph** in an interactive "Google Street View" inspector — supporting **360° pan & tilt**, **FOV zoom (`25°–100°`)**, **keyframe stepping (`Prev / Next`)**, **A/B Split compare** against the current 3DGS render, and **Resume Flight / Teleport Here** — working **directly from raw unstitched dual-fisheye `.OSV` extractions** (zero DJI Studio!) as well as equirectangular images.

- **In Scope (`M3.5`):**
  1. **Backend Frame Lookup & Image-Serving Endpoints (`M3.5.P1`):**
     - `[NEW]` `src/d2m/api/routes_frames.py` (mounted in `src/d2m/api/app.py`):
       - `GET /api/viewer/{job_id}/frames` — returns `frames_index.json` entries (sanitized: **no** host `extracted_dir` or `source_manifest` leaked) + `rig_extrinsics`.
       - `GET /api/viewer/{job_id}/frames/nearest?x=&y=&z=&yaw=` — finds nearest captured frame (3D Euclidean distance, with `prev_frame_id` / `next_frame_id` and `distance_m`).
       - `GET /api/viewer/{job_id}/frames/{frame_id}/image?lens=equirect|front|rear` — resolves image strictly via `frames_index.json` allowlist + `resolve_safe_child` containment check (`src/d2m/api/security.py`), serves JPEG/PNG with `Cache-Control: public, max-age=3600` (optional on-demand `2048px` cached downscale if raw image > `2560px` for instant browser decode).
     - Mirror types & fetchers in `frontend/src/api/{types,client}.ts`.
  2. **Three.js 360° Pano & Raw Dual-Fisheye GLSL Viewer (`M3.5.P2`):**
     - `[NEW]` `frontend/src/viewer/pano360.ts`:
       - Supports **equirectangular** (`SphereGeometry` + `BackSide`) **and** **raw unstitched dual-fisheye** (`front` + `rear` textures + custom GLSL fragment shader using `rig_extrinsics` `top_lens`/`bottom_lens`/`top_extrinsic`/`bottom_extrinsic` Kannala-Brandt equidistant/poly fisheye projection + smooth equator blend!).
       - Aligns the 360° sphere in ENU using the frame's `quat_wxyz` (body-to-ENU) so opening Street View starts facing the **exact same real-world direction** as the paused 3DGS camera.
       - Pure camera math helpers (`clampPanoFov` `25°–100°`, `dragPanoLook`, `rayToDualFisheyeUv` testable in Vitest!).
  3. **Interactive Street-View Modal (`M3.5.P3`):**
     - `[NEW]` `frontend/src/components/StreetViewModal.tsx`:
       - Drag / Xbox right stick to rotate 360°, mouse wheel / triggers to zoom (`25°–100°` FOV).
       - `Prev / Next` (`← / →` keys) to step along captured keyframes like Google Street View.
       - **A/B Compare slider / toggle** comparing the real 360° capture against the paused 3DGS snapshot!
       - Metadata pill (`frame_id`, `t_s`, `distance_m` from paused drone position).
  4. **Simulator Pause, Resume & Teleport Integration (`M3.5.P4`):**
     - `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`:
       - Pressing `V`, Xbox `A`, or clicking `360° Photo (V/A)` pauses physics, captures the current 3DGS canvas dataURL for A/B compare, queries `/frames/nearest`, and opens `StreetViewModal`.
       - **Resume Flight (`Esc` / `V` / `A`):** returns to exact paused `(pos, yaw, pitch, roll, vel=0)`.
       - **Teleport Here:** moves simulator to the inspected keyframe's ENU `pos` in level hover.
- **Out of Scope:** Real-time video streaming, manual DJI Studio stitching, or modifying `m10_5_hero_0006_25s` extracted images.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| **`routes_frames.py`** | `src/d2m/api/routes_frames.py` | `client.ts`, `StreetViewModal.tsx` | `GET /frames`, `GET /frames/nearest`, `GET /frames/{id}/image?lens=...` |
| **`pano360.ts`** | `frontend/src/viewer/pano360.ts` | `StreetViewModal.tsx` | `Pano360Viewer` (Three.js equirect + dual-fisheye GLSL shader) + pure math helpers |
| **`StreetViewModal.tsx`** | `frontend/src/components/StreetViewModal.tsx` | `ViewerPage.tsx` | Interactive 360° modal with pan/tilt/zoom/step/A-B/Resume/Teleport |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M3.5.P1` — Backend Frame Lookup & Image-Serving Endpoints
- `[NEW]` `src/d2m/api/routes_frames.py` + mount in `src/d2m/api/app.py`.
- `[MODIFY]` `src/d2m/api/schemas.py` (`ViewerFrameEntry`, `ViewerFramesResponse`, `NearestFrameResponse`).
- `[MODIFY]` `frontend/src/api/{types,client}.ts` (`getViewerFrames`, `getNearestViewerFrame`, `viewerFrameImageUrl`).
- **Verification:** `C:\d2m_cache\venv\Scripts\pytest.exe tests\api\test_m3_5_frames_api.py -q`

### Phase `M3.5.P2` — Three.js 360° Pano & Dual-Fisheye GLSL Shader (`pano360.ts`)
- `[NEW]` `frontend/src/viewer/pano360.ts` (equirect + dual-fisheye GLSL shader, `quat_wxyz` ENU alignment, `clampPanoFov`, `rotatePanoLook`, `dispose()`).
- `[NEW]` `frontend/src/viewer/__tests__/pano360.test.ts`.
- **Verification:** `npm --prefix frontend test -- pano360`

### Phase `M3.5.P3` — Interactive `StreetViewModal.tsx`
- `[NEW]` `frontend/src/components/StreetViewModal.tsx` (Three.js canvas host, drag/wheel/keyboard `←/→`/`Esc` controls, A/B split slider vs. paused 3DGS snapshot, `Resume` & `Teleport Here` buttons).
- `[NEW]` `frontend/src/components/__tests__/StreetViewModal.test.tsx`.
- **Verification:** `npm --prefix frontend test -- StreetViewModal`

### Phase `M3.5.P4` — `ViewerPage.tsx` Pause / Resume / Teleport Wiring
- `[MODIFY]` `frontend/src/pages/ViewerPage.tsx` (wire `openStreetView()` to `V`, Xbox `A`, and `FlightHud` `onInspect360`, freeze physics while open, clean `Resume` & `Teleport Here`).
- **Verification:** `npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build`

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 — Unit & API** | `pytest tests/api/test_m3_5_frames_api.py -q` & `vitest pano360 StreetViewModal` | Nearest lookup, prev/next, 404 on missing frame, traversal 400/403, invalid `lens` 400, modal render & controls |
| **L2 — Math / Geom** | `pano360.test.ts` | FOV clamp `[25°, 100°]`, pitch clamp, ENU `quat_wxyz` ray transform stays unit-length & finite |
| **L3 — VRAM / Perf** | Texture `dispose()` on close + `0 MB` backend VRAM | Clean WebGL dispose; image serve `< 50 ms` |
| **L4 — Real Data** | Test `/frames/nearest` & `/image?lens=front` against `run-v2_indoor_0006_150_210` & `run-m2_5_0006_120s` | Returns real `103` / `376` frames & valid JPEG bytes |
| **L5 — Regression** | Full `pytest -q` + `npm --prefix frontend run typecheck; test; build` | All `221+` pytest and `32+` vitest pass with `0` errors |

---

## 5. Quantitative Exit Gates & Closeout
- [x] `routes_frames.py`, `pano360.ts`, `StreetViewModal.tsx`, and `ViewerPage.tsx` integration complete.
- [x] All `L1`–`L5` checks pass (`222` pytest, `35/35` vitest, `tsc --noEmit` `0` err, `vite build` `2.46 s`).
- [x] `docs/archive/milestones/M3_5_REPORT.md` written with measured outputs and handoff notes for `M3.6`.
