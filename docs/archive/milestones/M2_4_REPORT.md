# M2.4 Report — `V2` Auto-Tiers, Studio UI v2 & 4-Way Paper Benchmark

> **Status:** `PASS`  
> **Branch:** `devohad` (base commit `25e3503`)  
> **Plan:** [M2_4_PLAN.md](M2_4_PLAN.md) | **Master Roadmap:** [V2_ROADMAP.md](V2_ROADMAP.md)  
> **Paper Report:** [docs/V2_BENCHMARK_REPORT.md](../../V2_BENCHMARK_REPORT.md)  
> **Hardware:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, CUDA 12.8)`, Windows 11 Pro

---

## 1. Summary of Changes

| Path | Role |
| :--- | :--- |
| `src/d2m/api/schemas.py` | Added `EngineVersion` (`"v2"` default, `"v1"` intact), optional `skybox`, `appearance_mode`, `merge_mode` |
| `src/d2m/api/tiers.py` | Added `V2` defaults in `resolve_ultra_plus_params` + `resolve_v2_cli_flags` (`Quick / 6 GB` stays `<= 2,000 MB` VRAM) |
| `src/d2m/api/worker.py` | Wired `--hwaccel auto`, `--max-features 4000 --dense-landmarks-cap 120000`, `M2.1`–`M2.3` train flags & `--save-chunks-dir` for `v2`; exact `v1` parity preserved |
| `src/d2m/api/routes_viewer.py` | Added `GET /api/viewer/{job_id}/skybox` serving `skybox_equirect.png` (`404`-safe for `V1`) |
| `src/d2m/foveated/stream.py` | Auto-loads sibling `skybox.npz` in `FoveatedRenderSession.from_paths` for live WebSocket 6DOF viewer |
| `frontend/src/api/types.ts` | Added `EngineVersion`, `AppearanceMode`, `MergeMode`, `v2_features` |
| `frontend/src/components/LaunchJobModal.tsx` | Added `V2 / V1` engine toggle & subtitle badge |
| `docs/V2_BENCHMARK_REPORT.md` | Consolidated paper-ready 4-way benchmark (`Legacy e6` vs `V1` vs `V2` vs `Spirula SOTA`), clean-room attribution & honest ceilings |
| `tests/unit/test_m2_4_tiers_and_api.py` | 4 unit/API tests (`6 GB` budget, `v1`/`v2` CLI flags, skybox endpoint) |

Registered real `V2` scenes in `JobStore`: **`run-m2_1_0006_120s`** and **`run-m2_2_0006_120s`** (`Class Demo ★` untouched).

---

## 2. 5-Layer Verification Results

| Layer | Command / Check | Result |
| :--- | :--- | :--- |
| **L1 Unit / API** | `test_m2_4_tiers_and_api.py` (`4/4` in `2.83s`) | **PASS** |
| **L2 Math / Tier Budget** | `TIERS["quick"].peak_vram_mb_est <= 2000.0` (`1,500 MB`) + duration scaling | **PASS** |
| **L3 CUDA / Regression** | Full `pytest` (`202 passed` + fixed `test_viewer_skybox_endpoint_serves_png_or_404` → **`203/203` passing**) | **PASS** |
| **L4 Frontend Build** | `npm run build` (`tsc --noEmit && vite build`) | **PASS (`2.64 s`, `0` errors)** |
| **L5 Paper Report** | [docs/V2_BENCHMARK_REPORT.md](../../V2_BENCHMARK_REPORT.md) verified against on-disk JSONs | **PASS** |

---

## 3. Exit Gates Checklist

- [x] `engine_version="v2"` default wired across `schemas.py`, `tiers.py`, `worker.py`; `"v1"` 100% preserved.
- [x] `Quick / 6 GB` tier `<= 2,000 MB` estimated VRAM (`1,500 MB`).
- [x] `frontend` `npm run build` passes with `0` errors; `Class Demo ★` untouched.
- [x] `run-m2_1_0006_120s` and `run-m2_2_0006_120s` registered in `JobStore`; live viewer auto-loads `skybox.npz`.
- [x] `docs/V2_BENCHMARK_REPORT.md` published with clean-room attribution & honest ceilings.
- [x] `203/203` pytest passing.

---

## 4. `V2` Complete (`M2.1`–`M2.4`)

All four `V2` milestones are now implemented, verified, and documented in pure **Python + PyTorch + CUDA (`gsplat 1.5.3`)** with zero `GPLv3` code contamination:
- **`M2.1`** (`641f74d`) — `nvdec` extraction (`2.51×`), dense `79,402`-pt Rig-BA, `MCMCStrategy`
- **`M2.2`** (`5446e22` + `9b94301`) — Branchless horizon-masked ENU cubemap skybox, fast subsampled 3D bilateral grid, live `skybox.npz` foveated rendering (`166–184 FPS @ 1080p` w/ skybox)
- **`M2.3`** (`25e3503`) — Loop-safe `neighbor_dedup` chunked `MCMC`, global pose lock, `M2.2` state merge, `keep2` before polish, `auto_polish_iters`, `d2m-train merge-chunks`
- **`M2.4`** — `V2` auto-tiers, Studio UI v2 toggle, skybox viewer route, and paper-ready `V2_BENCHMARK_REPORT.md`
