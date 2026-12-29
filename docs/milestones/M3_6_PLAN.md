# M3.6 Plan — E2E Validation, Contract Swap Self-Test & Demo Playbook

> **Status:** `Completed (PASS — M3_6_REPORT.md)`  
> **Depends On:** `M3.1`–`M3.5` (all `PASS`)  
> **Engine Policy:** **Stay 100% on `DroneToMap V2` (`d2m_v2`)** — `devenav` is NOT ready yet; do NOT switch engines until Ohad explicitly instructs.  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)  
> **Playbook:** [MILESTONE_PLAYBOOK.md](../MILESTONE_PLAYBOOK.md)  
> **Branch:** `devohad`  
> **Target VRAM Ceiling:** **`< 1,500 MB`** viewer session *(Zero model re-training!)*

---

## 1. Objective & Scope

Lock down `V3` end-to-end stability across our **existing** outdoor (`run-m2_5_0006_120s`, `m10_5_hero_0006_25s`) and indoor (`run-v2_indoor_0006_150_210`) runs **without re-training any scene**, run an automated **contract self-test** verifying our `scene_bundle.json` layer works cleanly across engines (while staying 100% on `d2m_v2` since `devenav` is not ready), and publish the class demo playbook + updated `README.md`.

- **In Scope (`M3.6`):**
  1. **Real-Anchor API & Bundle E2E Verification (`M3.6.P1`):**
     - `[NEW]` `tests/integration/test_m3_6_v3_e2e_anchors.py` — test live FastAPI `TestClient` against the real backfilled `C:\d2m_cache\runs\m2_5_0006_120s` and `C:\d2m_cache\runs\v2_indoor_0006_150_210` runs (skipping gracefully if cache absent in CI):
       - `/bundle` (`d2m_v2`, `has_frames=True`, `has_collision=True`, `has_rig_extrinsics=True`)
       - `/collision/meta` & `/collision/grid` (decodes cleanly, `path_blocked_pct < 10%`)
       - `/course?preset=path_gates`, `hover_box`, `slalom`
       - `/frames/nearest` & `/frames/{id}/image?lens=front` / `rear` (returns valid JPEG bytes!)
  2. **Contract Portability Self-Test (`M3.6.P2`):**
     - `[NEW]` `tests/integration/test_m3_6_bundle_portability.py` — copy/link a synthetic alternate bundle (`splat.ply` + `path.json` + `frames_index.json`), run `d2m-collision build`, and verify `/bundle`, `/collision/*`, `/course`, `/frames/nearest`, and `/frames/{id}/image` all pass with **zero code edits** to `frontend/` or simulator modules. *(Note: `devenav` itself is NOT ready; production remains 100% on `d2m_v2`.)*
  3. **Demo Playbook & `README.md` Update (`M3.6.P3`):**
     - `[NEW]` `docs/milestones/V3_DEMO_PLAYBOOK.md` — 1-click launch guide (`scripts/launch_app.bat`), Xbox controller & keyboard cheat-sheet (`N`/`S`/`M`, `Mode 2`, `Hover Brake`, `RTH`, `360° Street View V/A`, `Hitboxes`, `Path Gates`), and outdoor + indoor showcase script for the professor.
     - `[MODIFY]` `README.md` — add `V3` Flight Simulator section linking `V3_ROADMAP.md` & `V3_DEMO_PLAYBOOK.md`.
- **Out of Scope:** Re-training any 3DGS model, modifying `m10_5_hero_0006_25s` splat weights, or editing `devenav`-owned training kernels.

---

## 2. Phases & Verification Commands

### Phase `M3.6.P1` — Real-Anchor E2E Integration Test (Zero Re-Train)
- `[NEW]` `tests/integration/test_m3_6_v3_e2e_anchors.py`
- **Verification:** `C:\d2m_cache\venv\Scripts\pytest.exe tests\integration\test_m3_6_v3_e2e_anchors.py -q`

### Phase `M3.6.P2` — Contract Portability Self-Test
- `[NEW]` `tests/integration/test_m3_6_bundle_portability.py`
- **Verification:** `C:\d2m_cache\venv\Scripts\pytest.exe tests\integration\test_m3_6_bundle_portability.py -q`

### Phase `M3.6.P3` — Demo Playbook, `README.md` & Full Final Regression
- `[NEW]` `docs/milestones/V3_DEMO_PLAYBOOK.md`, `[MODIFY]` `README.md`
- **Verification:** `C:\d2m_cache\venv\Scripts\pytest.exe -q; npm --prefix frontend run typecheck; npm --prefix frontend test; npm --prefix frontend run build`

---

## 3. Quantitative Exit Gates
- [x] `test_m3_6_v3_e2e_anchors.py` passes on both real outdoor (`m2_5_0006_120s`) and indoor (`v2_indoor_0006_150_210`) runs (zero re-training).
- [x] `test_m3_6_bundle_portability.py` passes (contract works end-to-end with zero frontend/simulator code edits; production stays 100% on `d2m_v2`).
- [x] Full `pytest -q` (`225 passed`) + frontend `typecheck` (`0` err), `vitest` (`35/35`), and `vite build` (`2.40 s`) pass with `0` errors.
- [x] `V3_DEMO_PLAYBOOK.md`, `README.md`, and `M3_6_REPORT.md` written cleanly.
