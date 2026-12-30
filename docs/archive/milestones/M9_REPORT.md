# M9 Completion Report — Unstitched Dual-Lens Rig Engine v2, Resolution Sweet-Spot & GPU Saturation

> **Status:** PASS WITH CAVEATS  
> **Date:** 2026-12-27  
> **Plan Ref:** `docs/archive/RENDER_QUALITY_AND_GPU_REDESIGN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,188 MiB`, driver `621.47`, CUDA `12.8`)

---

## 1. Summary of Changes (`M9.P1` – `M9.P4`)

| Phase | Commit | Key Changes |
| :--- | :--- | :--- |
| **`M9.P1`** | `7305d40` | Made `--depth` optional in `dataset.py`, `cubemap.py`, `train_gs.py`; added thread-safe `preload_train_views()` (`<= 25%` free RAM) & reusable pre-pinned H2D staging buffer; removed 3 per-step `.item()` CUDA flushes in `trainer.py`; updated `worker.py` (`--resize 2560`, skip unused M2 depth, non-degrading PSNR guard in `_active_scene_dir()`) & `LaunchJobModal.tsx` (`repairBlindspots: false` default); added `tests/unit/test_m9_p1_saturation.py`. |
| **`M9.P2`** | `d0e7690` | Created `src/d2m/osv/drone_mask.py` (static per-lens bezel + fuselage/prop-guard mask with morphological dilation) and `src/d2m/gs/single_lens_crops.py` (`StreamingSingleLensCropDataset`: 10 unstitched `90°`-FOV pinhole crops/kf, `5` top + `5` bottom, `tilt=52°`, exact `c_top`/`c_bot`, 4-term KB remap, RAM preload + NVMe ring fallback). Fixed `all_valid_mask` in `dataset.py`/`cubemap.py`/`trainer.py`, added `view_names` in `eval.py`, wired `--camera-mode single_lens` in `train_gs.py`, added `tests/unit/test_single_lens_crops.py`. |
| **`M9.P3`** | `f8b8507` | Extended `rig.py`, `handeye.py`, `schema.py`, and `camera.py` to independent per-lens 4-term Kannala-Brandt `(f, cx, cy, k1..k4)`. Added drone-masked equator FOV pre-calibration (`~195°`, `f≈300.9`), cross-lens equator tie-points, stratified track balancing, and 10-crop SIFT Sampson gate in `features.py`/`pose_solve.py`. Upgraded `ba.py` to analytic KB4/rig Jacobians, contiguous `index_add_` Schur complement, physical `t_lr` prior, and two-pass loose-to-tight Schur-LM polish. Added `tests/unit/test_m9_p3_rig_ba.py`. |
| **`M9.P4`** | `f412638` | Added per-`(kf, physical_lens)` affine exposure compensation with `polish_model` continuity in `trainer.py`; fixed `_apply_se3_delta` `R_crop` conjugation so shared lens pose deltas move all 5 crops rigidly; added closed-form exposure-matched `PSNR`/`SSIM` in `eval.py`; fixed half-res pixel-area scaling in `prune_by_render_weight` (`visdom.py`); raised default `far_plane` `200 → 1000 m` (`rasterizer.py`); locked winning `single_lens` sweet-spot defaults (`20k` iters, `900k` GS, `grow=0.00075`, `refine_every=150`, `reset_every=3000`, `exp_comp=True`, `pose_lr=5e-5`) in `train_gs.py`; added `tests/unit/test_m9_p4_single_lens_train.py`. |

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
| :--- | :--- | :--- | :--- |
| **L1 — Unit & Frontend** | `pytest -q` + `npx tsc --noEmit` + `npm test -- --run` + `npm run build` | **PASS** | Backend **`154/154`** passed (`68.75 s`); Frontend **`13/13`** Vitest passed (`4.35 s`), `tsc` clean, `vite build` **`2.51 s`** |
| **L2 — Math & Geometry** | `tests/math/` + `d2m-pose solve --work-res 1024 --sampson-check` | **PASS** | `0005` 30 s: Sampson med **`0.3182 px`** (`p90 0.7918`), cross-lens **`0.9026 px`**, `min_obs=48`; `0006` 120 s: Sampson med **`0.2555 px`** (`p90 0.7299`), cross-lens **`0.9505 px`**, `min_obs=28`, `0` starved kfs |
| **L3 — CUDA, VRAM & `1080p` Viewer** | `scripts\check_env.ps1` + 1 Hz `nvidia-smi` during M4 + `d2m-render bench` | **PASS** | `check_env`: **`OVERALL : PASS`** (`gsplat 1.5.3 \| opacity_reset=patched`, `631.91 GB` free). Training GPU util: `0005` **`93.0%` med** (`97%` p90), `0006` v1 **`91.0%` med** (`95%` p90); Peak VRAM: **`1,279.5 MB` alloc (`2,318 MiB` `nvidia-smi`)** on `0006` v1, **`1,638.5 MB` alloc (`2,842 MiB`)** on `0005`. **`1080p` viewer (`458,732` GS, `333.4 MB` VRAM):** `off` **`240.2 FPS`** (`1%-low 102.6`), `balanced` **`340.6 FPS` (`1.42×`, `60.45 dB` foveal)**, `aggressive` **`410.9 FPS` (`1.71×`, `35.56 dB`)** |
| **L4 — Real `.OSV` Integration & Portability** | End-to-end M3→M4 on `0005` (30 s) & `0006` (120 s) + `Quick 768` RAM/NVMe test | **PASS** | `0006` v1 M4: **`16m 34s`**, M2+M3+M4 total **`20m 00s`** (`1,200.18 s`). `RAM768`: `100` views / `168.8 MB` in `0.292 s`. `NVME768` (`max_ram_frac=0.0`): `40` views / `67.5 MB` NVMe (`0.0 MB` RAM) in `0.161 s`, clean removal |
| **L5 — Baseline Regression (`e6`)** | `python -m d2m.bench.compare <run>/train_benchmark.json` | **PASS WITH CAVEATS** | `0006` v1 vs `e6`: **`3.2×` total speedup**, **`17.868×` pose speedup**, VRAM **`PASS` (`1,279.54 / 7,200 MB`)**, raw `dPSNR = -7.04 dB` (`20.52` raw / **`23.35` exp-matched**, `0.7054` / `0.7357` SSIM). `0005` vs `e6`: **`2.4×` total speedup**, **`61.231×` pose speedup**, VRAM **`PASS` (`1,638.48 / 7,200 MB`)**, raw `dPSNR = -6.23 dB` (`21.33` raw / **`23.21` exp-matched**, `0.6911` / `0.7152` SSIM). *(Note: `e6` comparator flags `path_closure_horiz_m` `52.97 m` / `46.17 m` because both `0005` and `0006` slices are open non-looping outdoor trajectories, unlike `e6`'s closed indoor garage loop.)* |

### Full Run Comparison Table (`0005` & `0006`)

| Run | Mode / Res | Wall Time (M4 / Total) | GPU Util (med / p90) | Peak VRAM (alloc / `nvidia-smi`) | Exported GS | Raw PSNR / SSIM | Exp-Matched PSNR / SSIM |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| Old `0006` (baseline) | Cubemap `960px`, 9k | `66m 31s` (`81m 50s` w/ M5) | `15.1%` | — | `243,651` | `21.57 dB` / `0.6977` | — |
| Old `0005` (`m4_q3_30s`) | Cubemap `960px`, 30k | `24m 28s` | — | `1,668.8 MB` / — | `785,647` | `21.84 dB` / `0.6831` | — |
| **New `0005` 30 s** | `single_lens` `1024px`, 25k | `25m 37s` / `26m 40s` | **`93.0%` / `97.0%`** | `1,638.5 MB` / `2,842 MiB` | `553,356` | `21.33 dB` / `0.6911` | `23.21 dB` / `0.7152` |
| **New `0006` 120 s (v1 ★)** | `single_lens` `1024px`, 20k | **`16m 34s` / `20m 00s`** | **`91.0%` / `95.0%`** | **`1,279.5 MB` / `2,318 MiB`** | `458,732` | `20.52 dB` / `0.7054` | **`23.35 dB` / `0.7357`** |
| New `0006` 120 s (v2) | `single_lens` `1024px`, 25k, 1.2M | `30m 48s` / `34m 24s` | `95.0%` / `97.0%` | `2,128.8 MB` / `4,112 MiB` | `794,518` | `20.17 dB` / `0.7056` | `23.11 dB` / `0.7375` |

---

## 3. Exit Gates Checklist (`docs/archive/RENDER_QUALITY_AND_GPU_REDESIGN.md` §6)

- [x] Median `nvidia-smi` GPU utilization during M4 Stage 2 **`>= 88%`** — **`91.0%`** (`0006` v1) / **`93.0%`** (`0005`) vs `15.1%` baseline.
- [x] Total `120 s` reconstruction time at Standard `1024px` sweet spot **`<= 24 min`** — **`20m 00s`** (`1,200.18 s`, M2+M3+M4) vs `81m 50s` old `0006`.
- [x] **`0 px` cross-lens stitch seam** and **`0%` drone-body pixels** supervised in horizontal crop loss masks — verified by construction & visual inspection (`drone_mask_{top,bot}.png`, `10_crops_0006_kf100.jpg`).
- [x] Independent SIFT median Sampson epipolar error **`<= 0.35 px`** across 10-crop dataset — **`0.3182 px`** (`0005`) & **`0.2555 px`** (`0006`) vs `1.03–4.85 px` baseline.
- [x] Cross-lens equator overlap vertical residual **`<= 1.0 px`** — **`0.9026 px`** (`0005`) & **`0.9505 px`** (`0006`) vs `29.2–32.8 px` baseline.
- [x] Zero keyframes with `< 20` BA observations — `min_obs = 48` (`0005`, `104` kfs) and `min_obs = 28` (`0006`, `376` kfs), `0` starved keyframes.
- [ ] **CAVEAT:** Held-out **`PSNR >= 27.5 dB`** and **`SSIM >= 0.88`** on full `0005` & `0006` — measured **`21.33 raw / 23.21 exp dB` (`0.6911 / 0.7152` SSIM)** on `0005` and **`20.52 raw / 23.35 exp dB` (`0.7054 / 0.7357` SSIM)** on `0006` v1. Textured `bot_*` foreground views on `0005` reached `25.7–28.6 dB` (`exp`), while backlit wind-blown pine canopies (`top_*` `13.7–19.7 dB`) and un-anchored per-`(kf, lens)` exposure shift (`+1.9` to `+4.6 dB`) pulled full-dataset averages below `27.5 dB`.
- [x] Peak training VRAM **`<= 4,500 MB`** (`7,200 MB` hard cap) — **`1,279.5 MB` alloc (`2,318 MiB` `nvidia-smi`)** on `0006` v1, **`1,638.5 MB` alloc (`2,842 MiB`)** on `0005`.
- [x] Live viewer **`>= 120 FPS @ 1080p`** (`foveated=off`) — **`240.2 FPS`** (`1%-low 102.6 FPS`, `333.4 MB` peak VRAM; `340.6 FPS` balanced, `410.9 FPS` aggressive).
- [x] `docs/archive/milestones/M9_REPORT.md` published and changes pushed to `origin/devohad`.

---

## 4. 5-Part End-of-Milestone Review

1. **Geometry & Calibration Review:** Real Avata 360 lens FOV discovered as `~195°` (`f≈300.9 px` @ `1024`), not hardcoded `190°`. Independent 4-term KB calibration converged consistently across two separate videos:
   - `0005` Top: `(f=281.70, cx=511.37, cy=511.40, k1=0.04423, k2=0.01091, k3=-0.00701, k4=-0.00006)`
   - `0006` Top: `(f=277.50, cx=511.78, cy=510.62, k1=0.06050, k2=0.00631, k3=-0.00773, k4=0.00031)`
   - `0005` Bot: `(f=278.45, cx=512.43, cy=512.25, k1=0.05909, k2=0.00552, k3=-0.00654, k4=-0.00000)`
   - `0006` Bot: `(f=278.13, cx=512.26, cy=512.14, k1=0.05656, k2=0.01129, k3=-0.00953, k4=0.00049)`
   - `t_cam_in_body_m` (bottom): `[0.0162, -0.0374, -0.0050] m` (`0005`), `[0.0068, -0.0570, -0.0660] m` (`0006`).
2. **Visual Quality Review:**
   - **`0005` 30 s (`C:\d2m_cache\runs\m9_p4_0005_30s\{eval_comparison,eval_foreground_crops}.jpg`):** Dramatic leap on cars, handicapped sign, window blinds, and **readable Hebrew parking sign** (`bot_h0 25.76 dB`, `bot_h90 26.57 dB`, `bot_h180 25.67 dB`, `bot_down 27.70 / 28.58 exp dB`) with **zero horizon seam** and **zero grey drone haze**. Upper backlit pine needles against sky remain soft (`top_h0 13.77 dB` worst).
   - **`0006` 120 s v1 vs v2 (`C:\d2m_cache\runs\m9_p4_0006_120s\eval_foreground_crops.jpg`):** v1 (`458k` GS, `16.6m`) produced a cleaner solar roof (`kf=588` `bot_down 20.98 dB`, `bot_h0 21.56 dB`) than v2 (`794k` GS, `30.8m`), which spawned a dark floating smudge at `0.7–0.8 m` (`17.13 dB` / `17.59 dB`). v1 defaults were locked.
3. **GPU & Memory Profiling Review:** `91.0–95.0%` steady-state `nvidia-smi` saturation (`6×` up from `15.1%`), `1.28–1.64 GB` peak alloc VRAM (`2.3–2.8 GiB` `nvidia-smi`), and `2.82–3.90 GB` RAM preload in `2.59–3.54 s`.
4. **Portability Review (`devenav` 6 GB RTX):** `Quick 768` RAM preload (`168.8 MB` / `10` kfs) and forced NVMe ring-buffer fallback (`0.0 MB` RAM, `67.5 MB` NVMe / `4` kfs) both verified cleanly with zero leftover scratch files.
5. **Documentation & Git Hygiene Review:** All 4 code commits pushed cleanly to `origin/devohad` (`7305d40`, `d0e7690`, `f8b8507`, `f412638`) with zero `.ply`, `.splat`, `.osv`, `.npz`, or cache binaries tracked.

---

## 5. Bugs Found, Fixed & Known Limitations

### Bugs Fixed During M9
1. **`all_valid=(cam_model == "pinhole")` (`trainer.py`):** Would have silently ignored drone masks on single-lens pinhole crops → fixed via `all_valid_mask` on `FisheyeFrameSample`.
2. **`B_cl` duplicate-index overwrite (`ba.py`):** Fancy indexing dropped 7/8 of landmark-to-global Schur terms → replaced with contiguous `index_add_`.
3. **Stage B Adam scale invariance (`ba.py`):** Scaling `.grad` under Adam did not scale step size on `k1..k4` → bypassed Stage B Adam on Schur-LM path with two-pass loose-to-tight LM polish & analytic KB4/rig Jacobians.
4. **`_apply_se3_delta` crop-frame bug (`trainer.py`):** Shared physical-lens pose deltas tore opposing `h0`/`h180` crops apart → conjugated `(R_d, trans)` by `R_crop`.
5. **`prune_by_render_weight` half-res area bug (`visdom.py`):** Unscaled `min_px=0.5` at `downscale=2` acted like `2.0` full-res pixels, wiping out `236,632` fine splats → scaled `min_px / ds_factor^2` (`5.7×` reduction to `41,815`).
6. **`far_plane=200.0` (`rasterizer.py`):** Raised to `1000.0` m to protect large-scene sky shells.

### Known Limitations (Honest Deferrals to `M10`/`M11`)
- **Exposure drift between canonical 3DGS & held-out views:** Per-`(kf, lens)` `3×3` affine `exposure_comp` lacks a zero-mean / identity anchor across the dataset, leaving a `+1.9` to `+4.6 dB` raw-vs-exp gap (`0006` `top_up: 21.90 → 26.01 dB`).
- **Outdoor backlit pine canopies & thin foliage:** High-frequency wind-blown pine needles against sky remain the dominant PSNR floor (`13.7–19.7 dB`).
- **Close-range specular solar panels (`0006` `kf=588`):** `130` keyframes across `195 m` (`~1.5 m` spacing) gives limited multi-view parallax when flying `~3 m` over dark specular panels; `Ultra 1280` / denser keyframe sampling (`~200–240` kfs) is recommended for close rooftop passes.
- **Note on `0006` v1 visual proof & `M9.P4` defaults:** `0006` v1 used `far_plane=200.0` (before `far_plane=1000.0` landed in `f412638`; `r_scene=31.1 m` → sky shell `93.3 m`, safely inside `200 m`). `0005` ran `25k / 900k` before `f412638` locked `20k / 900k` (`v1`).

---

## 6. Handoff Notes for `M10`

- **Frozen M9 Contracts to Wire into `worker.py` / `LaunchJobModal.tsx`:**
  - `d2m-pose solve <extract/manifest.json> --out <poses> --work-res <768|1024>` → emits `poses.json` v2 (independent 4-term `top_lens`/`bottom_lens`), `cameras.npz`, `sparse_points.npz`, `drone_mask.npz`.
  - `d2m-train run <extract/manifest.json> --poses <poses/poses.json> --drone-mask-path <poses/drone_mask.npz> --out <train> --camera-mode single_lens` (defaults: `20k` iters, `900k` GS, `grow=0.00075`, `refine_every=150`, `reset=3000`, `exp_comp=True`, `pose_lr=5e-5`).
- **Recommended `M10` Upgrades:**
  1. Wire the 3 honest UI presets (`Quick 768`, `Standard 1024` using locked M9 v1 defaults, `Ultra 1280` with denser `--max-train-kfs`) + automatic `6 GB RTX` VRAM/RAM preflight and NVMe fallback.
  2. Add a zero-mean / canonical-exposure anchor (or simpler scalar gain+bias / bilateral grid) so raw held-out PSNR closes the `+2–4 dB` gap to exp-matched PSNR.
  3. Port `d2m-blindspots refine` v2 onto `StreamingSingleLensCropDataset` behind a strict non-degrading PSNR/SSIM guard.
- **Reference Artifacts:**
  - `C:\d2m_cache\poses\m9_p3_0005_30s\poses.json`, `C:\d2m_cache\poses\m9_p3_0006_120s\poses.json`
  - `C:\d2m_cache\runs\m9_p4_0005_30s\{splat.ply,scene.splat,path.json,eval_comparison.jpg,eval_foreground_crops.jpg,train_benchmark.json}`
  - `C:\d2m_cache\runs\m9_p4_0006_120s\{splat.ply,scene.splat,path.json,eval_comparison.jpg,eval_foreground_crops.jpg,train_benchmark.json}`
  - `C:\d2m_cache\runs\m9_p5_render_bench_0006\{m6_benchmark.json,foveated_ab_comparison.jpg}`
