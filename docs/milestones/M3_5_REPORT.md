# M3.5 Report — Pause & Real 360° Footage Inspector ("Google Street View" Mode)

> **Status:** **`PASS`**  
> **Branch:** `devohad`  
> **Plan:** [M3_5_PLAN.md](M3_5_PLAN.md)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Backend VRAM:** **`0 MB`** *(Browser WebGL2 Three.js sphere viewer `< 50 MB`)*

---

## 1. Summary of Delivered Artifacts

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **Frame Lookup & Image Serving API** | `src/d2m/api/routes_frames.py`, `src/d2m/api/{app,schemas}.py` | `GET /api/viewer/{id}/frames`, `/frames/nearest?x=&y=&z=`, `/frames/{frame_id}/image?lens=equirect\|front\|rear` with allowlist + `resolve_safe_child` containment & zero host-path leaks |
| **Three.js 360° & Dual-Fisheye GLSL Viewer** | `frontend/src/viewer/pano360.ts` | Supports equirectangular **and** raw unstitched dual-fisheye (`front` + `rear` from `osv-extract` using `rig_extrinsics` + `quat_wxyz` ENU alignment — zero DJI Studio required) |
| **Interactive Street-View Modal** | `frontend/src/components/StreetViewModal.tsx` | Drag/tilt 360° pan, wheel/button FOV zoom (`25°–100°`), `Prev / Next` (`← / →`) keyframe stepping, A/B Split vs. paused 3DGS render, `Teleport Here`, and `Resume Flight` |
| **Viewer Integration** | `frontend/src/pages/ViewerPage.tsx`, `frontend/src/api/{types,client}.ts` | `V` key, Xbox `A`, and `FlightHud` `360° Photo (V/A)` button pause physics, snapshot 3DGS, and open nearest real 360° frame |
| **Tests (`L1`–`L5`)** | `tests/api/test_m3_5_frames_api.py`, `pano360.test.ts`, `StreetViewModal.test.tsx` | Nearest lookup, image serving, traversal security, FOV/pitch clamps, dual-fisheye ray projection, and modal controls |

---

## 2. 5-Layer Verification Evidence

| Layer | Command / Check | Measured Result |
| :--- | :--- | :--- |
| **L1 — Unit & API** | `pytest tests/api/test_m3_5_frames_api.py -q` & `vitest pano360 StreetViewModal` | **PASS** (`1` API + `3` TS tests) |
| **L2 — Math / Geom** | `pano360.test.ts` | FOV clamped `[25°, 100°]`, pitch clamped `[-85°, +85°]`, Kannala-Brandt top/bottom optical center projection verified |
| **L3 — Perf / VRAM** | Texture/renderer `dispose()` on modal close + `0 MB` backend VRAM | Clean WebGL2 lifecycle; `0 MB` backend GPU VRAM |
| **L4 — Build** | `npm --prefix frontend run typecheck; npm --prefix frontend run build` | `tsc --noEmit` **`0` errors**; Vite build **`2.46 s`** (`0` errors) |
| **L5 — Full Regression** | `npm --prefix frontend test` + `pytest -q` | Vitest **`35/35` passed** (`12` files, `4.49 s`); Pytest **`222 passed`** (`45.50 s`, `0` failed) |

---

## 3. Handoff for `M3.6` (Final E2E Validation & `devenav` Swap Dry-Run)
- All `V3` simulator subsystems (`M3.1`–`M3.5`) are now integrated end-to-end in `ViewerPage.tsx`.
- `M3.6` will run a `devenav` engine-swap dry-run, verify live outdoor + indoor runs, and publish `docs/milestones/V3_DEMO_PLAYBOOK.md` + updated `README.md`.
