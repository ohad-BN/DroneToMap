# M2.4 Plan — `V2` Auto-Tiers (`6 GB`/`8 GB`), Studio UI v2 & 4-Way Paper Benchmark

> **Status:** `Draft — Awaiting Approval`  
> **Depends On:** `M2.1` (`641f74d`), `M2.2` (`5446e22` + `9b94301`), `M2.3` (`25e3503`)  
> **Master Roadmap:** [V2_ROADMAP.md](V2_ROADMAP.md)  
> **Skills Loaded:** `milestone-planner`, `foveated-cuda-and-benchmarking`  
> **Branch:** `devohad` (base commit `25e3503`)  
> **Target VRAM Ceiling:** **`<= 6,500 MB`** (`Quick` preset: **`<= 2,000 MB`** for `6 GB RTX` portability!)  
> **Testing Discipline:** Fast-first (`pytest` + `npm run build` + cold-start UI smoke + real artifact audit — **no blind 40-min retrains**).

---

## 1. Objective & Scope

Wire every verified **`V2`** upgrade (`nvdec`, dense `120k` Rig-BA seeding, `MCMCStrategy`, branchless horizon-masked **`DirectionalSkybox`**, fast **`BilateralGridAppearance`**, loop-safe **`neighbor_dedup`** chunked merge, and `skybox.npz` live rendering) into the **DroneToMap 360 Studio** backend & frontend, and produce the final **paper-ready 4-way benchmark report** comparing:

1. **`Legacy e6`** (`drone360-gaussian-splatting` garage reference)
2. **`V1` (`M10` / `M10.5`)** (including pinned `Class Demo ★` `m10_5_hero_0006_25s`)
3. **`V2` (`M2.1`–`M2.3`)** (100% original Python + PyTorch + CUDA `gsplat 1.5.3`)
4. **`Spirula Studio 2026.12.15`** (independent SOTA reference, `GPLv3`, zero code copied!)

- **In Scope (`M2.4`):**
  1. **Backend `V2` Engine Tiers & Worker Wiring (`M2.4.P1`):** Add `engine_version: Literal["v1", "v2"] = "v2"` (keeping `"v1"` 100% available for reproduction/A/B), wire `--hwaccel auto`, `--max-features 4000 --dense-landmarks-cap 120000`, `--strategy mcmc`, `--skybox`, `--appearance-mode bilagrid`, `--merge-mode neighbor_dedup`, `--auto-polish-iters`, and `--save-chunks-dir` into `tiers.py`, `schemas.py`, and `worker.py`. Verify `Quick / 6 GB` stays **`<= 2.0 GB` VRAM**!
  2. **Studio UI v2 & Skybox Viewer Support (`M2.4.P2`):**
     - Surface `V2` / `V1` engine selector, `Skybox`, `Bilateral Grid`, `MCMC`, and `neighbor_dedup` badges/controls in the Create Job panel & Job Summary HUD.
     - Register existing `M2.1` & `M2.2` runs (`m2_1_0006_120s`, `m2_2_0006_120s`) cleanly into `JobStore` so Ohad can fly & compare them side-by-side with `Class Demo ★` and `spirula_0006_120s` immediately!
     - Confirm `routes_viewer.py` serves `skybox.npz` / `skybox_equirect.png` and `launch_app.bat` starts cleanly.
  3. **Consolidated 4-Way Paper Report & Clean-Room Attribution (`M2.4.P3`):**
     - Author **`docs/V2_BENCHMARK_REPORT.md`** consolidating every verified metric (`M0`–`M11`, `M2.1`–`M2.3`, `Spirula SOTA`, `Legacy e6`), visual proof links, clean-room attribution table (academic papers + architectural inspiration vs zero `GPLv3` code), and honest Python+CUDA vs C++/Vulkan ceilings.
     - Update root `README.md` with `V2` quickstart, CLI flags, and attribution note.
  4. **Verification & Closeout (`M2.4.P4`–`M2.4.P5`):**
     - Full `pytest` suite (`205+` tests, `0` failed) + `frontend` TypeScript/Vite production build (`npm run build`, `0` errors).
     - Cold-start API/UI smoke check (confirm `Class Demo ★`, `M2.1`, `M2.2`, and `Spirula` scenes all list & load cleanly).
     - Write **`docs/archive/milestones/M2_4_REPORT.md`**.
- **Out of Scope:**
  - Any `GPLv3` code copied from `../spirula-studio/`.
  - Custom C++/Vulkan quantized training kernels.
  - Modifying pinned `Class Demo ★` (`m10_5_hero_0006_25s`).
  - Long full-flight retrains (only triggered later if Ohad explicitly requests one!).

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| `TierSpec` `V2` fields | `src/d2m/api/tiers.py` | `worker.py`, `routes_jobs.py`, UI | `strategy`, `skybox`, `appearance_mode`, `merge_mode`, `mcmc_noise_lr`, `mcmc_opacity_reg`, `mcmc_scale_reg`, `hwaccel` |
| `JobCreateRequest.engine_version` | `src/d2m/api/schemas.py` | `worker.py`, UI | `Literal["v1", "v2"] = "v2"` (backward compatible when omitted!) |
| Worker CLI command builder | `src/d2m/api/worker.py` | `osv-extract`, `d2m-pose`, `d2m-train` | Passes `V2` flags cleanly when `engine_version == "v2"`, preserves exact `V1` flags when `"v1"` |
| Skybox artifact endpoint | `src/d2m/api/routes_viewer.py` | UI / preview | Serves `skybox.npz` & `skybox_equirect.png` when present in job/run dir (404-safe for `V1` runs) |
| Paper benchmark report | `M2.4.P3` | Professor / final paper | `docs/V2_BENCHMARK_REPORT.md` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M2.4.P1` — `V2` Auto-Tiers (`6 GB`/`8 GB`) & Worker Wiring

#### Sub-Phase `M2.4.P1.1` — `tiers.py`, `schemas.py` & `worker.py`
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/schemas.py`:
     - Add optional `engine_version: Literal["v1", "v2"] = "v2"`, `skybox: bool | None = None`, `appearance_mode: Literal["none", "affine", "bilagrid"] | None = None`, `merge_mode: Literal["neighbor_dedup", "voronoi_global"] | None = None` to `JobCreateRequest` (all optional / defaulted so existing API clients stay 100% compatible).
  2. `[MODIFY]` `src/d2m/api/tiers.py`:
     - Add `V2` defaults inside `resolve_ultra_plus_params` (`merge_mode="neighbor_dedup"`, `auto_polish_iters=True`, `strategy="mcmc"`, `skybox=True`, `appearance_mode="bilagrid"`, `mcmc_noise_lr=50000.0`, `mcmc_opacity_reg=0.002`, `mcmc_scale_reg=0.002`).
     - Add a compact `V2` hardware spec helper `resolve_v2_cli_flags(tier_id, slice_duration_s, engine_version)` keeping `Quick / 6 GB` strictly **`<= 2,000 MB` VRAM** (`600k` GS, `768px`, `bilagrid 8x8x6` or `affine`, `skybox=True`).
     - Update `TIERS` ETA estimates honestly from measured `M2.1`/`M2.2` timings (`nvdec` `2.51×` faster extract!).
  3. `[MODIFY]` `src/d2m/api/worker.py`:
     - Wire `--hwaccel auto` into `osv-extract` stage.
     - Wire `--max-features 4000 --dense-landmarks-cap 120000` into `d2m-pose` stage (when `engine_version == "v2"`).
     - Wire `M2.1`–`M2.3` flags into `d2m-train` stage (when `engine_version == "v2"`), preserving exact `V1` flags when `engine_version == "v1"`.
     - Add `--save-chunks-dir` pointing to `<job_dir>/stages/chunks` for chunked `Ultra+` runs.
- **VRAM / Runtime Budget:** `Quick / 6 GB` `<= 2,000 MB` VRAM; `Standard` `<= 3,800 MB`; `Ultra+` `<= 5,500 MB`.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_4_tiers_and_api.py -q`

#### Sub-Phase `M2.4.P1.2` — Register `M2.1` & `M2.2` Runs + Skybox Viewer Route
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/routes_viewer.py`:
     - Expose optional `skybox_equirect.png` / `skybox.npz` artifact access (read-only, safely returning `404` for legacy `V1` runs without skybox).
  2. Register `run-m2_1_0006_120s` and `run-m2_2_0006_120s` in `JobStore` (non-destructive; never touches `Class Demo ★` or `spirula_0006_120s`).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_4_tiers_and_api.py -q`

---

### Phase `M2.4.P2` — Studio UI v2 Controls & Badges

#### Sub-Phase `M2.4.P2.1` — React/TypeScript Panel Updates & Production Build
- **Agenda:**
  1. `[MODIFY]` `frontend/src/` (inspect exact Job form + badge components first):
     - Add clean `Engine: V2 (MCMC + Skybox + Bilagrid)` / `V1 (Legacy Default)` toggle in New Job form.
     - Show `V2` badges (`MCMC`, `Skybox`, `Bilagrid`) and `skybox_equirect.png` thumbnail preview link in the Job/Run inspection card when present.
     - Keep `Class Demo ★` pinned card untouched and clearly labeled.
  2. Run `npm run build` in `frontend/` (`0` TS errors, `0` Vite build errors).
- **Verification Command:** `Push-Location "DroneToMap(360MoreBetter)\frontend"; npm run build; Pop-Location`

---

### Phase `M2.4.P3` — Paper-Ready 4-Way Benchmark Report & README

#### Sub-Phase `M2.4.P3.1` — `docs/V2_BENCHMARK_REPORT.md` & `README.md`
- **Agenda:**
  1. `[NEW]` `docs/V2_BENCHMARK_REPORT.md`:
     - Consolidated 4-way table: **`Legacy e6`** vs **`V1` (`M10` / `M10.5`)** vs **`V2` (`M2.1` / `M2.2` / `M2.3`)** vs **`Spirula Studio 2026.12.15` (SOTA ref)**.
     - Per-stage speedup chart (`osv-extract` `270 s → 108 s`, `Rig-BA` `25k → 79.4k` pts @ `0.31 px`, `1080p` foveated FPS `166–298 FPS` w/ skybox).
     - Honest comparison notes: indoor garage (`e6`) vs outdoor `0006`, Python+CUDA vs C++/Vulkan ceilings, clean-room attribution table (papers cited, zero `GPLv3` code).
     - Clickable links to every proof image (`eval_comparison.jpg`, `skybox_equirect.png`, `foveated_ab_comparison.jpg`).
  2. `[MODIFY]` `README.md`: update quickstart, `V2` CLI flags (`--hwaccel cuda`, `--strategy mcmc`, `--skybox`, `--appearance-mode bilagrid`, `merge-chunks`), and attribution section.

---

### Phase `M2.4.P4` — Fast End-to-End Verification & Closeout

#### Sub-Phase `M2.4.P4.1` — Full Automated Suite & Build Check
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_4_tiers_and_api.py`:
     - Verify `Quick`, `Standard`, `Ultra`, `Ultra+` emit exact `V2` CLI flags when `engine_version="v2"` and exact `V1` flags when `engine_version="v1"`.
     - Verify `Quick / 6 GB` estimated VRAM `<= 2,000 MB`.
     - Verify `resolve_ultra_plus_params` sets `neighbor_dedup`, `auto_polish_iters=True`, `skybox=True`, `appearance_mode="bilagrid"`.
     - Verify `routes_viewer` skybox endpoint serves files safely and returns `404` when absent.
  2. Run full `pytest -q` (`205+` passed, `0` failed) + `frontend` `npm run build` (`0` errors).
  3. Run fast API smoke check listing all completed scenes (`Class Demo ★`, `m2_1`, `m2_2`, `spirula_0006_120s`).

#### Sub-Phase `M2.4.P4.2` — Closeout Report (`M2_4_REPORT.md`)
- **Agenda:**
  1. `[NEW]` `docs/archive/milestones/M2_4_REPORT.md` (Template B) closing out **`V2`**.
  2. Update `docs/archive/milestones/V2_ROADMAP.md` & `docs/archive/ROADMAP.md` marking `M2.4` **`PASS`**.

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 Unit** | `tests/unit/test_m2_4_tiers_and_api.py` | All 4 tiers (`v1`/`v2`), schema defaults, `6 GB` budget guard, skybox route |
| **L2 Math/Geom** | `resolve_ultra_plus_params` duration scaling + `ETA` bounds | Valid monotone scaling across `20 s`, `120 s`, `360 s` |
| **L3 CUDA/VRAM** | Full `pytest` (includes `M2.1`–`M2.3` CUDA smokes) | `0` failed, all smokes `< 2,000 MB` |
| **L4 UI / API Build** | `frontend` `npm run build` + API scene-list smoke | `0` TS/Vite errors; `Class Demo ★`, `M2.1`, `M2.2`, `Spirula` listed |
| **L5 Paper Regression** | `docs/V2_BENCHMARK_REPORT.md` audit | All numbers match on-disk JSONs verbatim; clean-room attribution documented |

---

## 5. Exit Gates (Pass/Fail)

- [ ] `engine_version="v2"` default wires `nvdec`, dense Rig-BA, `MCMC`, `Skybox`, `Bilagrid`, `neighbor_dedup`, `auto_polish_iters`, and `--save-chunks-dir` cleanly; `"v1"` remains 100% intact.
- [ ] `Quick / 6 GB` tier stays strictly **`<= 2,000 MB` estimated VRAM**.
- [ ] `frontend` `npm run build` passes with `0` errors and displays `V2` controls/badges without touching `Class Demo ★`.
- [ ] `docs/V2_BENCHMARK_REPORT.md` & `README.md` published with exact measured numbers, proof links, honest ceilings, and zero `GPLv3` code contamination.
- [ ] Full `pytest` passes (`205+` tests, `0` failed).

---

## 6. Risks & Re-Plan Triggers

- **If** any existing `M10`/`M11` API unit test asserts exact `V1` CLI flag strings when `engine_version` is omitted → check those assertions first and either pass `engine_version="v1"` explicitly in legacy fixture tests or preserve backward-compat cleanly.
- **If** `npm run build` reports TypeScript schema mismatches → align `frontend/src/` types strictly with `schemas.py` before finishing.
- **If** the same verification step fails twice → **Stop and escalate to planning.**
