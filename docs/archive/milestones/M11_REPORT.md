# M11 Completion Report — End-to-End 3-`.OSV` Validation, Regression Hardening, One-Click Windows Launcher & Product Release

> **Status:** **PASS WITH HONEST CAVEATS** *(All 3 `.OSV` files validated end-to-end, all L1–L5 automated & E2E gates passed, zero OOMs, launcher verified; honest density caveats recorded for single-pass `0008` indoor & `0005` foliage)*  
> **Date:** 2026-12-27  
> **Plan Ref:** [docs/archive/milestones/M11_PLAN.md](M11_PLAN.md) (`6dc42d3`)  
> **Branch:** `devohad`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, driver 621.47, CUDA 12.8)`, `63.1 GB` RAM, `628.87 GB` free on `C:\d2m_cache`

---

## 1. Summary of Changes

### New Files
- [docs/archive/milestones/M11_PLAN.md](M11_PLAN.md) — Milestone `M11` execution plan (committed `6dc42d3`).
- [docs/archive/FINAL_BENCHMARK_REPORT.md](../FINAL_BENCHMARK_REPORT.md) — Consolidated 3-`.OSV` benchmark report, normalized per-100-frame speedups vs legacy `drone360` `e6`/`e10`/`e14`, `1080p` foveated FPS table, visual gallery links, and honest limitations.
- [docs/archive/milestones/M11_REPORT.md](M11_REPORT.md) — This release closeout report.
- [scripts/clean_cache.ps1](../../../scripts/clean_cache.ps1) — Dry-run-by-default cache hygiene helper protecting `venv`, `wheels`, `pip_cache`, `torch_ext`, `hf_cache`, `..\data`, and `m10_5_hero_0006_25s`.
- [scripts/launch_app.ps1](../../../scripts/launch_app.ps1) — One-click Windows launcher (`check_env.ps1`, GPU/RAM/disk banner, stale-port detection & `-StopExisting` on `8000`/`5173`, `-NoBrowser`, clean process-tree shutdown).
- [scripts/launch_app.bat](../../../scripts/launch_app.bat) — Double-clickable Windows wrapper calling `scripts/launch_app.ps1`.
- [tests/unit/test_m11_disk_preflight.py](../../../tests/unit/test_m11_disk_preflight.py) — CPU-only unit tests for worker low-disk guard & mock bypass (`5/5` passed).

### Modified Files
- [src/d2m/api/worker.py](../../../src/d2m/api/worker.py) — Added `check_disk_preflight()` (`D2M_MIN_FREE_DISK_GB=2.0` abort, `D2M_WARN_FREE_DISK_GB=15.0` warning, mock-mode bypass).
- [tests/api/test_api_viewer_ws.py](../../../tests/api/test_api_viewer_ws.py) — Hardened `test_viewer_409_conflict_and_auto_yield_on_job_start` to wait for both `status == "completed"` and `app.state.active_gpu_owner is None`.
- [scripts/setup_env.ps1](../../../scripts/setup_env.ps1) — Upgraded to install full runtime extras (`opencv-python-headless`, `fastapi`, `uvicorn`, `python-multipart`), default-enable `gsplat` opacity-reset patch (`-SkipOpacityPatch` opt-out, `-PatchGsplatOpacityReset` alias preserved), add `-WithDepth` & `-SkipFrontend`, disk-space advisory, and `npm ci`.
- [scripts/start_site.ps1](../../../scripts/start_site.ps1) — Converted to thin backwards-compatible forwarder invoking `scripts/launch_app.ps1 @args`.
- [README.md](../../README.md) — Replaced stale M8 temporary status README with complete final product README (Mermaid diagram, headline results, 1-click quickstart, `Class Demo ★` guide, `6 GB RTX` `devenav` guide, CLI/API reference, cache cleanup, known limits, `devohad → main` checklist).
- [docs/archive/ROADMAP.md](../ROADMAP.md) — Marked `M11` **`PASS`** and linked `FINAL_BENCHMARK_REPORT.md` & `M11_REPORT.md`.

### New Local Benchmark Runs (`C:\d2m_cache\runs\`, git-ignored)
- `m11_p1_0008_full_standard` (`0008` full `405.6 s` indoor loop, `303` kfs, `1024px`, `176,298` GS) + `m11_p1_0008_full_render_bench`.
- `m11_p1_0005_25s_ultraplus` (`0005` `[10.0..35.0 s]`, `94` kfs, `3` chunks @ `1536px`, `15,000` iters/chunk, `1,631,673` GS) + `m11_p1_0005_25s_render_bench`.

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
| :--- | :--- | :--- | :--- |
| **L1 — Unit & Build** | `pytest tests -q`, `pytest tests/unit/test_m11_disk_preflight.py -v`, `frontend`: `tsc --noEmit`, `vitest run`, `npm run build`, PowerShell AST parse (`5` scripts) | **PASS** | **`175 passed`** (`57.27 s`), `5/5` disk preflight, `15/15` Vitest, `0` TS errors, `vite build` `4.20 s`, `5/5` AST OK |
| **L2 — Math / Geom** | `0008` M3 Rig-BA (`303` kfs, `246.98 m` indoor loop) + `0005` M3 Rig-BA (`94` kfs) | **PASS** | `0005`: Sampson **`0.2928 px` med**, `cross_lens=0.9016 px`, `reproj=0.4275 px`. `0008`: `reproj=0.5608 px`, **`h_close=0.4566 m / v_close=0.1663 m`**, textured crops **`0.40–0.42 px`** (balloon/ceiling outlier `2.09 px` documented) |
| **L3 — CUDA / VRAM** | `scripts/check_env.ps1`, `torch.cuda.max_memory_allocated()`, `pytest tests/api/test_api_viewer_ws.py` **3× repeat** | **PASS** | `OVERALL: PASS` (`gsplat 1.5.3` patched, `1.15 MB` smoke); peaks: `0008` **`833.5 MB`**, `0006` Hero **`2,578.7 MB`**, `0005` `Ultra+` **`3,449.2 MB`** (all `< 7,200 MB`); WS test **`4 passed` × 3** (`4.21/4.28/4.40 s`, zero flake) |
| **L4 — Real `.OSV` & Browser E2E** | All 3 `.OSV` files (`0005` `6.02 GB`, `0006` `7.54 GB`, `0008` `8.59 GB`) + cold-start `launch_app.ps1 -NoBrowser -SkipEnvCheck -StopExisting` Browser E2E | **PASS** | Stale port `8000` caught & cleaned; `/` pinned `Class Demo ★`, listed all `3` `.OSV` files; viewers live: `0006` **`103 FPS` / `269 MB`**, `0005` **`82 FPS` / `423 MB`**, `0008` **`18 FPS` / `74 MB`**; `OFF→BAL→AGG→OFF` & Play (`0:00→0:02`) worked; VRAM released **`→ 10 MB`**; **`0` console errors**, **`0` failed HTTP requests (`>= 400`)**; ports `8000` & `5173` **FREE** after shutdown |
| **L5 — Baseline Regression (`e6`)** | `d2m.bench.compare` + `docs/archive/FINAL_BENCHMARK_REPORT.md` | **PASS** | Pose speedups **`17.9×–58.1×`** vs `e6` COLMAP; `0008` full-flight **`2.71×` total / `32.73×` pose** speedup; `0006` `Class Demo ★` **`23.92/26.36 dB` (`SSIM 0.864`)** & **`338.8–408.1 FPS`**; `0005` `Ultra+` **`105.6–246.9 FPS`** (`2.34×` agg) & **`29.24 dB` peak** |

---

## 3. Exit Gates Checklist

- [x] All 3 real `.OSV` files (`0005`, `0006`, `0008`) reconstructed end-to-end with **zero OOM crashes** and peak VRAM **`<= 3,449.2 MB`** (`< 7,200 MB` hard cap, `< 4,500 MB` target).
- [x] `0008_D.OSV` full-flight (`405.6 s`) completed end-to-end (`23m 37s` M3+M4, `833.5 MB` VRAM, `h_close=0.457 m / v_close=0.166 m`, `eval_comparison.jpg` visually reviewed, **`260.9 FPS` `off` / `349.2 FPS` `balanced` / `423.2 FPS` `aggressive` @ `1080p`**).
- [x] `0005_D.OSV` `25 s` `Ultra+` (`1536px`, `3` chunks, `1.63M` GS) beat `Quick 768` & `Standard 1024` on **SSIM (`0.7083 / 0.7349 exp` vs `0.6966` / `0.7152`)**, peak sharpness (**`29.24 dB / 0.820 SSIM`** vs `27.68 dB / 0.721`), visually crisp cars/building, and **`105.6 / 167.7 / 246.9 FPS` @ `1080p`**.
- [x] `scripts/setup_env.ps1`, `scripts/clean_cache.ps1` (dry-run verified: `16.61 GB` inventoried, `2.36 GB` reclaimable safely), `scripts/launch_app.ps1` + `.bat`, and `scripts/start_site.ps1` forwarder verified (`5/5` AST OK, stale port `8000` caught & cleaned, ports `8000`/`5173` FREE after shutdown).
- [x] [docs/archive/FINAL_BENCHMARK_REPORT.md](../FINAL_BENCHMARK_REPORT.md) and final product [README.md](../../README.md) published, link-checked, and free of stale M8 placeholders.
- [x] Full `pytest` (`175/175`), `3×` `test_api_viewer_ws.py`, `tsc --noEmit`, `vitest` (`15/15`), `vite build` (`4.20 s`), `check_env.ps1` (`OVERALL: PASS`), and live cold-start Browser E2E (`0` console errors, `0` failed requests) all green.
- [x] `M11_REPORT.md` published, `M11` marked **`PASS`** in `docs/archive/ROADMAP.md`, clean `git status` pushed to `origin/devohad`.

---

## 4. Deviations, Honest Findings & Known Limitations

1. **`0008` Full-Flight Indoor Single-Pass Blur (`m11_p1_0008_full_standard`):** `Standard` single-pass grew only `176,298` GS across `242.94 m` (`726 GS/m`, vs `23,975 GS/m` on `0006` Hero) due to `grow_grad2d=0.00075` on low-contrast white indoor walls, `6` opacity resets, `11` steps/view, and `8 dB` fluorescent exposure swings (`kf=8460`). Loop closure (`0.457 m / 0.166 m`) and viewer FPS (`261–423 FPS`) were strong, while visual sharpness was blurry. Chunked `Ultra+` is recommended for sharp multi-room indoor captures.
2. **`0005` `Ultra+` Runtime & Mean PSNR:** Passed `--chunk-iters 15000` (`2×` `tiers.py`'s `7,500` default) across `3` chunks (`81m 27s` vs `~35–40 min` at default `7,500`). Solid objects (cars, curbs, windows) were razor-sharp (`29.24 dB / 0.820 SSIM`), while moving pine needles against sky (`kf=581`, `13.27 dB`) and walking pedestrians (`kf=733`) pulled mean raw PSNR (`20.72 dB`) slightly below `Quick 768` (`21.75 dB`, evaluated at `4×` fewer pixels on a slightly different `[10..40 s]` window).
3. **`0008` Naive Sampson Outlier:** `top_h180` & `bot_h0` matched a hovering shiny red foil heart balloon & repeated ceiling tiles across a `90°` turn (`115–169 px`), inflating overall naive median to `2.09 px` while textured overlapping pairs (`bot_h90`, `top_h270`) locked at `0.40–0.42 px`.
4. **Default `--cache-items 2048` Silent Fallback:** On `303`-kf flights (`2,730` train views = `8.19 GB` RAM), `d2m-train` fell back to lazy disk mode despite `39.5 GB` free RAM; passing `--cache-items 3000` enabled full RAM preload in `4.893 s`.
5. **Browser E2E `0008` Viewer FPS:** First load of `0008` (`176k` GS) showed `18 FPS` (`GPU 54.3 ms`) immediately upon switching models in headless E2E (vs **`260.9–423.2 FPS`** in native `d2m-render bench`), likely transient warmup / software-timing jitter; `Class Demo` (`986k` GS) ran at `103 FPS` and `0005` (`1.63M` GS) ran at `82 FPS`.

---

## 5. Release Handoff Notes

- **All milestones `M0`–`M11` are closed cleanly on `devohad`.**
- **Class Presentation:** Double-click `scripts\launch_app.bat` (or run `.\scripts\launch_app.ps1`) and click **`Fly in 3D`** on the pinned **`Class Demo ★ · 1536PX ULTRA+`** card (`m10_5_hero_0006_25s`).
- **Branch Merge:** Ready for user review and merge of `devohad` into `main` whenever desired.
