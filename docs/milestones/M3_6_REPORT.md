# M3.6 Report — E2E Validation, Contract Portability & `V3` Demo Playbook

> **Status:** **`PASS`**  
> **Branch:** `devohad`  
> **Engine Policy:** **100% on `DroneToMap V2` (`d2m_v2`)** *(zero re-training; `devenav` not ready — do not switch until explicitly instructed)*  
> **Plan:** [M3_6_PLAN.md](M3_6_PLAN.md)  
> **Master Roadmap:** [V3_ROADMAP.md](V3_ROADMAP.md)

---

## 1. Summary of Delivered Artifacts

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **Real-Anchor E2E Integration Tests** | `tests/integration/test_m3_6_v3_e2e_anchors.py` | Verifies `/bundle`, `/collision/meta`, `/collision/grid`, `/course` (`path_gates`, `hover_box`, `slalom`), `/frames/nearest`, and `/frames/{id}/image?lens=front` against real `m2_5_0006_120s` (`376` frames) and `v2_indoor_0006_150_210` (`103` frames) |
| **Bundle Portability Self-Test** | `tests/integration/test_m3_6_bundle_portability.py` | Verifies alternate bundle (`d2m_v1`) + `d2m-collision build` works end-to-end across all `V3` APIs with zero simulator/frontend code edits |
| **Demo Playbook & README** | `docs/milestones/V3_DEMO_PLAYBOOK.md`, `README.md` | One-click launch guide, Xbox Mode 2 & keyboard cheat-sheet, 3–4 min professor demo script, and updated `README.md` |

---

## 2. Final `V3` Verification Evidence

| Check | Command | Measured Result |
| :--- | :--- | :--- |
| **Full Python Suite (`L1`–`L5`)** | `C:\d2m_cache\venv\Scripts\pytest.exe -q` | **`225 passed`** in `45.62 s` (`0` failed) |
| **TypeScript Typecheck** | `npm --prefix frontend run typecheck` | **`0` errors** |
| **Frontend Unit & Component Suite** | `npm --prefix frontend test` | **`35/35` passed** (`12` test files, `4.75 s`) |
| **Frontend Production Build** | `npm --prefix frontend run build` | **`2.40 s`** (`0` errors) |
