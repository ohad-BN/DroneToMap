# M4.8 Plan — Integrating `unified-engine` (Spirula + Native + Cross-OS + Browser WebGL) into `features` (V4 + M4.6 + M4.7)

> **Status:** Completed (`PASS` — see `docs/archive/milestones/M4_8_REPORT.md`)  
> **Branches Compared:** `features` (`94985f3` + uncommitted M4.7) vs `origin/unified-engine` (`930ad7c`, 17 new commits from `d0872ba`)  
> **Merge Base:** `de77266` (`feat(native): settle the splats in a longer, gentler polish`)  
> **Textual Merge Status:** `git merge-tree --write-tree features origin/unified-engine` → **`exit 0` (0 textual conflicts against committed `features`)**  
> **Target VRAM Ceiling:** `< 7,200 MB` on RTX 4070 Laptop 8 GB (and `0 MB` CUDA on macOS / Linux / AMD / Intel)

---

## 1. Objective & Scope

### What Einav Shipped on `origin/unified-engine` (`d0872ba..930ad7c`)
We fetched and verified all 17 commits on `origin/unified-engine`:
1. **Two-Engine Architecture (`d2m/spirula/` + `native/`):**
   - **DroneToMap Native Engine (`native`, faster):** C++/CUDA, NVIDIA only.
   - **Official Spirula Studio (`spirula`, highest quality):** External GPL-3.0 binary downloaded from official release with checksum verification; runs on **NVIDIA, AMD, Intel, and Apple Silicon (M1+)** via Vulkan/Metal.
   - **Four Spirula Quality Tiers (`src/d2m/spirula/levels.py`):**
     - `fast` (`1920px`, `medium/fast`, `3,750 steps`, `1M splats`, `~500s` on RTX 3050)
     - `standard` (`2560px`, `medium/balanced`, `7,500 steps`, `1M splats`, `~1,300s`)
     - `best` (`2560px`, `medium/quality`, `30,000 steps`, `2M splats`, `~6,000s`)
     - `maximum` (`3840px`, `high/quality`, `50,000 steps`, `3M splats`, `~24,000s`)
   - Preserves Spirula models unmodified (skips `defog` for `engine_version == "spirula"`).
2. **Cross-OS Support & CI (`.github/workflows/tests.yml`):**
   - `start.sh` (Linux), `start.command` (macOS Apple Silicon), `start.bat` (Windows).
   - `scripts/setup_env.sh` + `scripts/launch_app.sh` + `native/build.sh` + updated `scripts/setup_env.ps1`.
   - Automated CI matrix installing, testing, and starting on **Linux (x64 & ARM), macOS 15, and Windows**.
3. **Browser WebGL2 Rendering Without NVIDIA (`frontend/src/viewer/browserRenderer.ts`):**
   - Uses **`@sparkjsdev/spark` (`^2.5.0`)** and upgrades **`three` (`^0.172.0 → ^0.180.0`)** so non-NVIDIA computers draw scenes locally in the browser using the exact same `ViewerWsClient` callback interface and OpenCV `viewmat`.
   - Adds CPU-only point picking (`src/d2m/foveated/cpu_pick.py`) and `health.viewer: "server" | "browser"`.
4. **Website UI Updates:**
   - `EnginePicker.tsx` (DroneToMap vs Spirula + Fast/Standard/Best/Maximum + *"Filmed indoors"* checkbox).
   - `ComputerNotice.tsx` (upfront warning when hardware cannot train or is slow).
   - `LaunchJobModal.tsx` (auto-picks `native` on NVIDIA when built, else `spirula`, surfaces ETAs & warnings).
   - `FoveatedHud.tsx` (`browserDrawn` flag hides CUDA-only focus/reliability toggles), `StreetViewModal.tsx` (`renderView` prop for browser-mode side-by-side comparison).

### What We Built on `features` (`M4.1`–`M4.7`)
- **M4.1:** Crash & Object-Contact Counter (`crashTracker.ts`, `CrashBadge.tsx`, debounced penalties).
- **M4.2:** Whole-Scene Informational Minimap (`SceneMinimap.tsx`, `minimapModel.ts`, `sceneBounds.ts`, `/floor-plan/meta`).
- **M4.3:** Greedy-Meshed Polygonic Hitboxes (`voxelMesher.ts`, `hitboxShaders.ts`, `HitboxLegend.tsx`, `SimOverlay3D`).
- **M4.4:** 3D Interactable Hologram Dollhouse Overview (`hologram_points.py`, `HologramOverview3D.tsx`, `/hologram-points`).
- **M4.5:** Stress-test bug fixes (`d2m-collision hologram` CLI, diagonal wall hysteresis, spiral teleport escape).
- **M4.6 (committed at `94985f3`):** Noise-free multi-view depth-spread consensus (`depth_consensus.py`), RANSAC plane/OBB extraction (`object_extractor.py`), optional local OWLv2 labeler (`semantic_labeler.py`), and **Two-Pass Hardware Depth-Prepass Occluded Outlines** (`"outline" | "solid"`, X-Ray removed from UI).
- **M4.7 (currently UNCOMMITTED in working tree):** Weighted **TSDF + ESDF + Surface Nets (`D2MM`)** (`tsdf_esdf.py`, `tsdfMeshLoader.ts`), 4 hardened hallway-safe OBB gates (`path_hits=0`, `hollow=0` across all 5 cached runs), ESDF trilinear wall-sliding in `CollisionWorld`, and `/esdf/meta`, `/esdf`, `/tsdf-mesh` API routes.

### Goal of M4.8
Combine both branches cleanly into `features` **without breaking either side or introducing contradictions**, align the UI for both run modes and both viewer renderers (`server` CUDA vs `browser` Spark WebGL2), update `README.md` with complete **all-OS setup/operation instructions**, and refresh all project documentation (`docs/`).

### Out of Scope
- Modifying Spirula Studio itself or copying GPL-3.0 code (strict clean-room preserved).
- Changing `native/` CUDA kernels or training math.
- Re-training existing scenes (all existing runs continue to work directly and upgrade via `d2m-collision`).
- Pushing to `main` or opening a PR (stay strictly on `features` until live testing succeeds).

---

## 2. Conflict & Compatibility Analysis (Exact File-by-File Audit)

### A. Overlapping Files (Modified on Both Branches)
| File | Einav (`unified-engine`) | Ohad (`features` + M4.7) | Contradiction / Merge Strategy |
|---|---|---|---|
| `frontend/src/pages/ViewerPage.tsx` | Adds `inBrowser`, `loadedPart`, `BrowserFrameClient`, `renderView`, `browserDrawn` | Adds `CrashBadge`, `SceneMinimap`, `HologramOverview3D`, `HitboxLegend`, `tsdf_mesh.bin`, `esdf_grid.bin`, default `"outline"` | **Medium risk — semantic merge.** Keep ALL of Einav's `inBrowser`/`BrowserFrameClient`/`renderView`/`browserDrawn` hooks AND ALL of Ohad's V4 + M4.7 loading/overlay hooks. Never hide V4 browser-native features (`Hitboxes`, `Minimap`, `3D Hologram`, `CrashBadge`) when `inBrowser === true`. |
| `src/d2m/api/routes_viewer.py` | Imports `server_draws`, adds CPU `pick` fallback, maps `engine = {"v1": "d2m_v1", "native": "devenav", "spirula": "spirula"}` | Adds `/floor-plan/meta`, `/hologram-points`, `/esdf/meta`, `/esdf`, `/tsdf-mesh` | **Low risk — additive merge.** Verify all 5 new read-only endpoints work identically when `server_draws() == False` (pure file reads, zero CUDA). |
| `src/d2m/api/schemas.py` | Adds `spirula_quality`, `viewer` on `HealthResponse`, `EnginesInfo` | Adds `FloorPlanMetaResponse`, `EsdfMetaResponse` | **Low risk — additive merge.** Optionally add `has_esdf`, `has_tsdf_mesh`, `has_hologram_points` to `ViewerBundleResponse` to avoid harmless 404 console noise on older scenes. |
| `frontend/src/api/types.ts` | Adds `spirula`, `SpirulaQuality`, `EnginesInfo`, `HealthResponse.viewer` | Adds `FloorPlanMeta`, `EsdfMeta` | **Low risk — additive merge.** Keep both type groups cleanly. |
| `frontend/src/viewer/__tests__/flightPhysics.test.ts` | Makes 200 Hz perf test take `Math.min(...5 tries)` | Adds M4.1 contact tests | **Low risk — combine both.** Keep the 5-try median/min guard so CI stays flake-free. |

### B. Non-Overlapping Subtle Runtime & Architecture Risks Found
1. **`three` Version Jump (`^0.172.0 → ^0.180.0`) + `@sparkjsdev/spark`:**
   - Einav upgraded `three` and `@types/three` to `^0.180.0`.
   - Our `hitboxShaders.ts`, `simOverlay3d.ts`, `HologramOverview3D.tsx`, and `tsdfMeshLoader.ts` must be typechecked, unit-tested, built, and visually smoke-tested on Three.js `0.180.0` (especially `EdgesGeometry`, `ShaderMaterial`, `polygonOffset`, and `InstancedMesh`).
2. **`src/d2m/api/worker.py` Extras Pipeline on Non-NVIDIA & Spirula:**
   - Currently `_add_extras()` calls `d2m-collision build <scene>` **without** `--extract-objects` and **never** calls `d2m-collision hologram <scene>`.
   - Because our M4.7 `d2m-collision build` defaults to `--mode tsdf` (with automatic pure-CPU fallback when CUDA/`gsplat` is unavailable!), updating `_build_collision_grid()` in `worker.py` to pass `--extract-objects` and also run `d2m-collision hologram <scene>` gives **ALL OS users** (Windows, Linux, macOS, NVIDIA, AMD, Intel) smooth TSDF+ESDF physics, hallway-safe OBBs, `tsdf_mesh.bin` occluded outlines, and instant 3D Hologram Overview points automatically — without ever modifying Spirula's `splat.ply`!
3. **Browser-Mode WebGL2 Context Limit:**
   - In browser-drawn mode (`?render=browser` or non-NVIDIA), `BrowserScene` (`SparkRenderer`), `SimOverlay3D`, and (when open) `HologramOverview3D` / `StreetViewModal` each create a `WebGLRenderer`.
   - Verify `HologramOverview3D` and `StreetViewModal` are strictly **unmounted and `.dispose()`d when closed** so laptops/Safari never hit max WebGL context limits (`~8–16` contexts).
4. **Cross-OS `d2m-collision` Import Safety:**
   - On Linux/macOS/Windows without NVIDIA, `gsplat` may not be installed (`setup_env.sh` installs CPU/MPS PyTorch without `gsplat`).
   - Verify `tsdf_esdf.py`, `depth_consensus.py`, `object_extractor.py`, `hologram_points.py`, and `cli.py` **never** import `gsplat` or `d2m.foveated.scene` at module top level — only inside the `if can_use_gpu:` branch! (Already true in M4.6/M4.7, will be enforced by a dedicated CPU-only test!)
5. **`LaunchJobModal.tsx` Minor ETA Bug on Spirula:**
   - In Einav's `LaunchJobModal.tsx`, `activeEtaS` falls back to the Python tier ETA formula when `isSpirula` is true instead of `spirulaEta(spirulaQuality)`. Fix cleanly so the bottom submit button ETA matches the selected `EnginePicker` card (`Fast` / `Standard` / `Best` / `Maximum`).
6. **`ViewerPage.tsx` HUD Overlap Check:**
   - Verify `CrashBadge`, `SceneMinimap`, `HitboxLegend`, `FoveatedHud` (with Einav's new `browserDrawn` note), and `loadedPart` browser loading overlay do not collide visually or block clicks at `1280×720` and `1920×1080`.
7. **`gitattributes` / `tsconfig.tsbuildinfo`:**
   - Einav modified `.gitattributes` and tracked `frontend/tsconfig.tsbuildinfo`. Accept cleanly during merge so future diffs stay minimal (or note in review if `tsbuildinfo` should be untracked later).

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M4.8.P1 — Snapshot M4.7 & Merge `origin/unified-engine` Safely
#### Sub-Phase M4.8.P1.1 — Commit Pending M4.7 Work on `features`
- **Agenda:**
  1. Stage and commit the verified M4.7 working tree on `features` (so zero uncommitted work can be lost during merge; message: `feat(m4.7): TSDF+ESDF physics proxy, Surface Nets mesh & hallway-safe OBB gates`).
  2. Create a safety backup tag/branch pointer (e.g., local branch `backup/features-pre-merge` at M4.7 HEAD — easy rollback, never pushed).
- **Verification:** `git status -sb` clean on `features`.

#### Sub-Phase M4.8.P1.2 — Merge `origin/unified-engine` into `features`
- **Agenda:**
  1. Run `git merge --no-ff origin/unified-engine` into `features`.
  2. Carefully resolve any semantic overlap in `ViewerPage.tsx`, `routes_viewer.py`, `schemas.py`, `types.ts`, and `flightPhysics.test.ts` per Section 2A (preserving **100%** of Einav's cross-OS/Spirula/browser-rendering work and **100%** of Ohad's V4 + M4.6 + M4.7 work).
  3. Run `npm --prefix frontend install` to sync `@sparkjsdev/spark ^2.5.0` and `three ^0.180.0` + updated lockfile.
- **Verification:** `git diff --check` clean; zero conflict markers anywhere.

---

### Phase M4.8.P2 — Cross-OS Pipeline Wiring & Backend Synergy
#### Sub-Phase M4.8.P2.1 — Upgrade `worker.py` Extras & Optional Bundle Flags
- **Agenda:**
  1. `[MODIFY]` `src/d2m/api/worker.py`:
     - In `_build_collision_grid()`: pass `["build", str(scene), "--extract-objects"]` (which defaults to `--mode tsdf` on GPU and automatically falls back to pure-CPU `tsdf_cpu_fallback` on macOS/Linux/AMD/Intel — never modifying `splat.ply`!).
     - Add a non-fatal step `d2m-collision hologram <scene>` immediately after collision build so `hologram_points.bin` is generated automatically on **every OS** (pure CPU, ~1 s).
     - Keep `if not server_draws():` log accurate: state clearly that reliability map, floor plan, re-flight plan, and video are skipped without NVIDIA, **while TSDF/ESDF collision physics, hallway-safe hitboxes, and 3D Hologram points ARE built on CPU**.
  2. `[MODIFY]` `src/d2m/api/schemas.py` & `src/d2m/api/routes_viewer.py`:
     - Add optional booleans `has_esdf: bool = False`, `has_tsdf_mesh: bool = False`, `has_hologram_points: bool = False` to `ViewerBundleResponse` (populated in `resolve_job_bundle()`) so `ViewerPage.tsx` only fetches artifacts that exist (zero harmless 404 console errors).
  3. `[MODIFY]` `src/d2m/collision/cli.py` & `src/d2m/collision/tsdf_esdf.py`:
     - Confirm clean CPU-only execution when `gsplat` is not importable (`--cpu-only` or simulated missing `gsplat`).
     - Update `scene_bundle.json` / compatibility notes if `engine == "spirula"` (bundle stays valid `"1.0"`).
- **Verification:** `pytest tests/unit/test_tsdf_esdf.py tests/unit/test_depth_consensus.py tests/unit/test_object_extractor.py tests/unit/test_spirula.py tests/unit/test_cpu_pick.py tests/api -q`

---

### Phase M4.8.P3 — UI Integration & Option Alignment (Both Engines + Both Viewers)
#### Sub-Phase M4.8.P3.1 — Engine Selection & Launch Modal Polish
- **Agenda:**
  1. `[MODIFY]` `frontend/src/components/LaunchJobModal.tsx` & `frontend/src/components/EnginePicker.tsx`:
     - Fix `activeEtaS` when `isSpirula === true` so the submit-button ETA matches `spirulaEta(spirulaQuality)` instead of the Python tier formula.
     - Add a concise 1-line **post-training extras note** in `LaunchJobModal.tsx` / `EnginePicker.tsx` reflecting the real OS capability:
       - **NVIDIA (`server`):** *"Includes TSDF/ESDF smooth collisions, occluded outlines, 3D hologram, floor plan, reliability map & fly-through video."*
       - **Non-NVIDIA (`browser` — Mac / Linux / AMD / Intel):** *"Includes CPU TSDF/ESDF collisions, occluded outlines & 3D hologram. Scenes draw locally in WebGL2 (reliability map, floor plan & video require NVIDIA)."*
     - Keep clear two-mode labels: **Fast (DroneToMap C++/CUDA)** vs **High Quality (Spirula Studio: Fast / Standard / Best / Maximum)** + *"Filmed indoors"* toggle.
     - Ensure `ComputerNotice.tsx` stays accurate: finished scenes can always be viewed & flown with Minimap, Crash Counter, Occluded Hitboxes, and 3D Hologram (on Apple Silicon, Linux, Windows).

#### Sub-Phase M4.8.P3.2 — Viewer HUD, Badges & Browser-Mode Parity
- **Agenda:**
  1. `[MODIFY]` `frontend/src/pages/ViewerPage.tsx`:
     - Wire bundle flags (`has_esdf`, `has_tsdf_mesh`, `has_hologram_points`) to eliminate spurious 404 fetches on older runs.
     - Display compact, non-overlapping status badges showing **Engine** (`Native` / `Spirula` / `Python V2`), **Renderer** (`CUDA` / `WebGL2`), and **Physics** (`ESDF · TSDF` / `Voxel` / `Boxes`).
     - Ensure **V4 browser-native features** (`CrashBadge`, `SceneMinimap`, `HitboxLegend` with `Outline` / `Solid`, `HologramOverview3D`) stay **100% enabled** when `inBrowser === true` (`?render=browser` or non-NVIDIA).
     - Confirm `StreetViewModal` keeps Einav's `renderView` prop AND disposes its WebGL context cleanly on close.
     - Confirm `HologramOverview3D` stays unmounted when closed (prevents hitting WebGL2 context cap alongside Spark + `SimOverlay3D`).
     - Fix any visual overlap between `loadedPart` loading overlay, `FoveatedHud`, `CrashBadge`, `SceneMinimap`, and `HitboxLegend` at `1280×720`.
  2. `[MODIFY]` `frontend/src/pages/JobDetailPage.tsx` (light touch):
     - Show engine (`Native` / `Spirula` + quality level) and physics artifact availability (`ESDF`, `TSDF Mesh`, `Hologram`, `Hitboxes`) in the job artifacts/summary card if already surfaced cleanly.
  3. `[MODIFY]` `frontend/src/components/__tests__/EnginePicker.test.tsx` (keep green + verify extras note) and add a small test asserting `ViewerBundleResponse` optional fields in `tests/api/test_tsdf_esdf_api.py`.
- **Verification:** `npm --prefix frontend run typecheck` + `npm --prefix frontend test` + `npm --prefix frontend run build`

---

### Phase M4.8.P4 — Comprehensive `README.md` & Documentation Update (All OS Users)
#### Sub-Phase M4.8.P4.1 — Rewrite / Expand `README.md`
Must keep Einav's clear tone & tables and expand them with complete all-OS + V4/M4.7 guidance:
1. **Overview & Feature List:** Both engines (**DroneToMap C++/CUDA — Fast** vs **Spirula Studio — Highest Quality** with 4 tiers), **Browser WebGL2 viewing (Spark)**, plus all **V4 simulator upgrades** (Crash & Contact Counter, Whole-Scene Minimap, 3D Hologram Dollhouse with Z-cutaway, **TSDF + ESDF smooth wall-sliding physics**, **strictly occluded Surface Nets outlines with zero X-Ray**, hallway-safe OBBs).
2. **All-OS Compatibility Matrix (Updated):** Exact table covering **Windows 10/11 (NVIDIA vs AMD/Intel)**, **Linux Ubuntu 24.04 (NVIDIA vs AMD/Intel vs ARM)**, and **macOS Apple Silicon M1+ (macOS 13+)** — showing **what works on every OS** (`Spirula`, `WebGL2`, `Minimap`, `Crash Counter`, `3D Hologram`, `TSDF/ESDF CPU physics`, `Occluded Hitboxes`) vs **NVIDIA-only** (`C++/CUDA fast engine`, `CUDA live viewer`, `defog`, `reliability map`, `floor plan PNG`, `re-flight plan`, `fly-through video`, optional GPU `OWLv2 --semantic-ai`).
3. **Step-by-Step Setup & Launch Instructions for Every OS:**
   - **Windows:** `winget` prerequisites (Python 3.12, Node.js LTS, ffmpeg), double-click `start.bat`, optional `native\build.ps1` (CUDA 12.8 + CMake + VS 2022 Build Tools + Ninja), updating Vulkan/NVIDIA drivers.
   - **macOS (Apple Silicon M1+):** Install Homebrew, double-click `start.command` (or `bash start.sh` in terminal if Gatekeeper blocks it, plus `chmod +x start.sh start.command` note), Metal/Vulkan notes, confirming Intel Mac limitation honestly.
   - **Linux (Ubuntu 24.04 x64 / ARM):** `./start.sh`, required system libraries & ffmpeg/Node/Python, optional `native/build.sh` (NVIDIA + CUDA 12.8), `D2M_SPIRULA_DEVICE` GPU picker tip.
   - **Non-NVIDIA / Browser-Mode Testing Flag:** `?render=browser` URL param & `CUDA_VISIBLE_DEVICES=-1`.
   - **ASCII-only path warning** and `D2M_DATA_DIR` / `D2M_CACHE_DIR` env vars.
4. **How to Operate (UI + CLI):**
   - Creating a job in the web UI (picking **Fast / DroneToMap** vs **High Quality / Spirula: Fast, Standard, Best, Maximum**, *"Filmed indoors"* checkbox).
   - **Upgrading existing scenes with NO 3DGS re-training:**
     ```text
     d2m-collision build <run_dir> --mode tsdf --extract-objects   # add --cpu-only without NVIDIA, --semantic-ai for OWLv2 labels
     d2m-collision hologram <run_dir>                              # generates instant D2MP 3D Hologram points
     ```
     Show exact venv paths for both Windows (`C:\d2m_cache\venv\Scripts\...`) and macOS/Linux (`~/d2m_cache/venv/bin/...`).
   - Full **Simulator Controls** (keys, controller, Crash Counter, Minimap expand/North-Up/click-to-teleport, 3D Hologram cutaway/Auto-Peel/Click-to-Fly, Hitboxes `Outline`/`Solid`, `V` 360° Inspector).
5. **Troubleshooting (All OSes):** Gatekeeper on macOS, missing Vulkan 1.2 driver, port `5173`/`8000` already in use, slow Intel/AMD integrated graphics, restarting backend after updating code.

#### Sub-Phase M4.8.P4.2 — Update `docs/` Suite & OpenAPI Schema
- `[MODIFY]` `docs/ARCHITECTURE.md` — add `tsdf_esdf.py`, `depth_consensus.py`, `object_extractor.py`, `semantic_labeler.py`, `hologram_points.py`, `SceneMinimap`, `HologramOverview3D`, `CrashTracker`, `D2MM`/`D2MP` binary codecs, and ESDF decision row to the architecture diagram & table.
- `[MODIFY]` `docs/CLI.md` — document all `d2m-collision build` flags (`--mode tsdf|consensus|legacy`, `--extract-objects`, `--semantic-ai`, `--cpu-only`, `--max-spread`, `--max-incidence-deg`, `--min-views`) and `d2m-collision hologram`.
- `[MODIFY]` `docs/TESTING.md` — add M4.1–M4.7 unit/API/Vitest suites, `test_tsdf_esdf`, `esdfCollision`, and dual-renderer (`server` + `?render=browser`) manual verification checklist.
- `[MODIFY]` `docs/README.md` — link `V4_FEATURES_ROADMAP.md`, `V4_STRESS_TEST_REVIEW.md`, `M4_6_REPORT.md`, `M4_7_REPORT.md`, and `M4_8_UNIFIED_ENGINE_INTEGRATION_PLAN.md`.
- `[REGENERATE]` `docs/api/openapi.json` from FastAPI `app.openapi()` so all new viewer endpoints (`/floor-plan/meta`, `/hologram-points`, `/esdf/meta`, `/esdf`, `/tsdf-mesh`, `/health`, `/tiers`) match the live code.

---

### Phase M4.8.P5 — Full Verification Matrix & Report (`M4_8_REPORT.md`)
1. **Backend tests (normal + simulated non-NVIDIA):**
   - `C:\d2m_cache\venv\Scripts\python.exe -m pytest -q` (includes Einav's `test_spirula.py`, `test_cpu_pick.py`, `test_m2_4_tiers_and_api.py` + Ohad's `test_tsdf_esdf.py`, `test_depth_consensus.py`, `test_object_extractor.py`, `test_semantic_labeler.py`, `test_hologram_points.py`, and all `tests/api`).
   - Simulated non-NVIDIA check: run `d2m-collision build <tmp_dir> --mode tsdf --extract-objects --cpu-only` + `d2m-collision hologram <tmp_dir>` and verify exit `0`.
2. **Frontend checks (against upgraded `three ^0.180.0` + `@sparkjsdev/spark ^2.5.0`):**
   - `npm --prefix frontend run typecheck`
   - `npm --prefix frontend test`
   - `npm --prefix frontend run build`
3. **Dual-Renderer Live Smoke Checklist (for user after implementation):**
   - **CUDA Server Mode** (`http://127.0.0.1:5173/viewer/<id>`): verify live rendering, `ESDF · TSDF` badge, occluded `Outline` hitboxes (zero hallway phantom boxes), `CrashBadge`, `SceneMinimap`, `HologramOverview3D`, `StreetViewModal`, and `LaunchJobModal` showing both **DroneToMap C++** and **Spirula (Fast / Standard / Best / Maximum)**.
   - **Browser WebGL2 Mode** (`http://127.0.0.1:5173/viewer/<id>?render=browser` — simulates macOS / Linux / AMD / Intel): verify Spark renders scene cleanly, `SimOverlay3D` aligns 1:1 with Spark camera, **all V4 controls still work**, `StreetViewModal` side-by-side works, and closing `HologramOverview3D` releases its WebGL context.
4. **Update `.github/workflows/tests.yml`** (optional 1-line check): note whether `features` should be tested on push (keep changes minimal — PR checks already cover it).
5. **Write `docs/archive/milestones/M4_8_REPORT.md`** (Template B) with exact executed outputs.
6. **Do NOT push** until the user approves after reviewing/testing (unless requested).

---

## 4. 5-Layer Test Plan
| Layer | Check / Command | Pass Requirement |
|---|---|---|
| **L1 Unit & API** | Full `pytest` + full `npm --prefix frontend test` (on `three 0.180`) | 100% pass (both Einav's and Ohad's suites) |
| **L2 Math/Geom** | `applyViewmat` parity with `SimOverlay3D.syncCameraFromViewmat`, ESDF trilinear + 45° slide, `D2MM` & `D2MP` round-trip, `openapi.json` valid | Zero NaN/Inf, camera locked 1:1 in both CUDA and Spark modes |
| **L3 CUDA/VRAM & CPU Fallback** | GPU TSDF on RTX 4070 (`< 2,000 MB`, `<< 7,200 MB`) + `--cpu-only` TSDF & `hologram` + `CUDA_VISIBLE_DEVICES=-1` API smoke | Zero OOMs, zero top-level CUDA/`gsplat` imports on CPU path |
| **L4 Dual-Engine / Dual-Viewer Smoke** | Open both a `native`/Python scene AND a `spirula` scene (`spirula_0006_120s`, `spirula_0006_full`) in both CUDA and `?render=browser` modes | Zero hallway boxes, clean occluded outlines, WebGL context count safe |
| **L5 Docs & Merge-Safety** | `openapi.json` regenerated, `README.md` all-OS matrix accurate, `git status` clean after merge commit | All links valid, zero conflict markers, zero silent regressions |

---

## 5. Exit Gates (Pass/Fail)
- [ ] M4.7 safely committed before merging `origin/unified-engine` into `features`.
- [ ] Merge completes cleanly with zero lost code from either Einav (`unified-engine`) or Ohad (`features` + M4.6 + M4.7).
- [ ] `npm install` (`three ^0.180.0` + `@sparkjsdev/spark`), `typecheck`, `vitest`, and `vite build` all pass.
- [ ] Full Python `pytest` (including Spirula, CPU pick, TSDF/ESDF, consensus, OBBs, hologram, and API tests) passes.
- [ ] `worker.py` builds hardened TSDF/ESDF + `hitboxes.json` + `hologram_points.bin` on **all OSes** without modifying Spirula's `splat.ply`.
- [ ] `LaunchJobModal` ETA bug on Spirula fixed + OS-accurate post-training extras note added + V4 badges/controls remain enabled in `?render=browser` mode.
- [ ] `README.md` updated with complete Windows / macOS / Linux setup, operation, CLI upgrade, compatibility matrix, and troubleshooting.
- [ ] `docs/ARCHITECTURE.md`, `docs/CLI.md`, `docs/TESTING.md`, `docs/README.md`, and `docs/api/openapi.json` updated.
- [ ] `docs/archive/milestones/M4_8_REPORT.md` written with verified test outputs.

---

## 6. Risks & Re-Plan Triggers
- **If** `three ^0.180.0` breaks any shader, `EdgesGeometry`, or `OrbitControls`/`WebGLRenderer` usage in `hitboxShaders.ts`, `simOverlay3d.ts`, or `HologramOverview3D.tsx` → fix strictly at the Three.js API boundary (or report breaking change before downgrading `three`, since Spark requires `0.180`).
- **If** `browserRenderer.ts` (`SparkRenderer`) + `SimOverlay3D` causes excessive WebGL memory or lost-context warnings on 8 GB laptops → enforce lazy unmount/dispose and consider throttling `SimOverlay3D` DPR or pausing `BrowserScene` while `HologramOverview3D` is open.
- **If** `worker.py` CPU TSDF fallback takes too long on very large scenes on low-end laptops → add a conservative cell-budget cap (`max_cells=1.5e7` on CPU fallback) or log progress clearly.
- **If** any test suite fails twice after the merge → stop and re-plan immediately rather than patching blindly.
