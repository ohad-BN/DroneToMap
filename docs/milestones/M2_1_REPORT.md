# M2.1 Report — Fast GPU Ingest (`nvdec`), Dense Rig-BA Seeding & `MCMCStrategy` Core

> **Status:** `PASS WITH HONEST CAVEATS`  
> **Branch:** `devohad` (base commit `555b583`, local uncommitted `M2.1` changes)  
> **Master Roadmap:** [V2_ROADMAP.md](V2_ROADMAP.md) | **Plan:** [M2_1_PLAN.md](M2_1_PLAN.md)  
> **Hardware:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, driver 621.47, CUDA 12.8)`, `63.1 GB` RAM, Windows 11 PowerShell 5.1  
> **Hard VRAM Cap:** `7,200 MB` (observed peak: **`3,479.55 MB`** — `48.3%` of cap!)

---

## 1. Executive Summary

`M2.1` delivers the first **100% original Python + PyTorch + CUDA (`gsplat 1.5.3`)** `V2` upgrade milestone (zero `GPLv3` code copied from `spirula-studio`):

1. **`nvdec` Hardware-Accelerated `.OSV` Extraction (`M2.1.P1`):** `-hwaccel cuda` with automatic single CPU fallback and parallel dual-stream extraction cut `0006` `0–120 s` extract time from **`270.2 s → 107.64 s` (`2.51×` faster)**.
2. **Dense Post-BA Colored Seed Cloud (`M2.1.P2`):** Decoupled post-BA triangulation with `min_parallax_deg=1.5°`, `max_reproj_px=2.5`, `max_depth_m=200.0`, and `cKDTree(..., workers=-1)` raised `0006` `0–120 s` landmarks from **`25,034 → 79,402` (`3.17×` denser)** at **`0.3115 px` median Sampson** (`924.47 MB` VRAM, `234.25 s`).
3. **First-Class `MCMCStrategy` & Fast Schedule (`M2.1.P3`):** Added `TrackedMCMCStrategy`, decoupled MCMC from `with_ut`, added `mcmc_opacity_reg` / `mcmc_scale_reg` / `noise_lr` scale-invariance, `rate_boost` / `schedule_scale`, and an automatic fused `Adam` guard when `strategy == "mcmc"`.
4. **Real `0006` `0–120 s` Improvement (`M2.1.P4.2`):** **`22.21 dB raw / 24.15 dB exp`**, **`SSIM 0.7436 raw / 0.7521 exp`**, **`27m 27s` total (`extract + pose + train`)** — **`+0.76 dB raw / +0.63 dB exp / +0.021 SSIM`** and **`9m 12s` faster** than `V1` `m10_p5_ultra_0006_120s`, at **`3,479.55 MB` peak VRAM** and **`178.7 / 247.1 / 297.9 FPS @ 1080p`**!

---

## 2. Modified & Added Files

| Path | Role |
| :--- | :--- |
| `src/d2m/osv/demux.py` | Cached `probe_ffmpeg_cuda_hwaccel`, `-hwaccel cuda` before `-i`, single CPU retry, `parallel_streams=True` (`ThreadPoolExecutor(max_workers=2)`) |
| `src/d2m/cli/osv_extract.py` | Added `--hwaccel {auto,cuda,none}` (default `auto`) and `--parallel-streams/--no-parallel-streams` |
| `src/d2m/pose/handeye.py` | Added `min_parallax_deg` ray-pair angle filter to `triangulate_tracks_midpoint` |
| `src/d2m/cli/pose_solve.py` | Raised defaults `--max-features` `3000 → 4000`, `--dense-landmarks-cap` `30000 → 120000`; post-BA filter `max_depth_m=200.0`, `max_reproj_px=2.5`, `min_parallax_deg=1.5` |
| `src/d2m/gs/init_points.py` | `cKDTree(..., workers=-1)` + timing/median-scale logging for `>= 10k` landmarks |
| `src/d2m/gs/trainer.py` | `TrainConfig` MCMC & fast-schedule fields, `TrackedMCMCStrategy`, `compute_rate_boost_multiplier`, decoupled MCMC from `with_ut`, scale-invariant `noise_lr`, fused `Adam` guard for `mcmc` |
| `src/d2m/cli/train_gs.py` | Exposed `--strategy`, `--mcmc-noise-lr`, `--mcmc-opacity-reg`, `--mcmc-scale-reg`, `--rate-boost`, `--rate-boost-steps`, `--schedule-scale`; logged into `train_summary.json` |
| `tests/unit/test_m2_1_hwdecode.py` | 4 unit tests for CUDA decode cmd, fallback & parity |
| `tests/unit/test_m2_1_dense_seed.py` | 3 unit/math tests for parallax filter & `150k` landmark init speed |
| `tests/unit/test_m2_1_mcmc_and_schedule.py` | Unit, math & CUDA `MCMCStrategy` smoke tests |

---

## 3. 5-Layer Verification Results

| Layer | Suite / Command | Result |
| :--- | :--- | :--- |
| **L1 Unit** | `test_m2_1_hwdecode.py` (`4/4`), `test_m2_1_dense_seed.py` (`3/3`), `test_m2_1_mcmc_and_schedule.py` | **PASS** |
| **L2 Math/Geom** | `rate_boost` curve (`1`/`b`/`b²`), `noise_lr` invariance, `schedule_scale` floor, parallax filter | **PASS** |
| **L3 CUDA/VRAM** | Full `pytest` suite (`185 passed in 76.89s`, `0` failed, `0` skipped) + real `MCMC` `15k` peak **`3,479.55 MB`** | **PASS** |
| **L4 Real `.OSV` (`0006` `0–120 s`)** | `osv-extract` (`107.64 s`) → `d2m-pose` (`234.25 s`, `79,402` pts) → `d2m-train` (`1,305.3 s` incl. prune/polish/eval) | **PASS w/ caveats** |
| **L5 Baseline & Visual** | `d2m-render bench` (`178.7/247.1/297.9 FPS @ 1080p`, `516.13 MB` VRAM) + high-res inspection of `eval_comparison.jpg` & `foveated_ab_comparison.jpg` | **PASS w/ caveats** |

---

## 4. Four-Way Comparison Table (`DJI_20261125163926_0006_D.OSV`, RTX 4070 8 GB)

| Metric | `Legacy e6` *(Garage 142 s ref)* | `V1` `m10_p5_ultra_0006_120s` | **`V2 M2.1` `m2_1_0006_120s`** *(this run)* | `Spirula Studio 2026.12.15` *(SOTA ref)* |
| :--- | :--- | ---: | ---: | ---: |
| **Extract** | Manual Studio | `270.2 s` | **`107.64 s`** (`2.51×` faster) | `51.5 s` (`180.8 FPS`) |
| **Pose / SfM** | `62–66 min` (`160 f`) | `214.9 s` (`25,034` pts) | **`234.25 s`** (`79,402` pts, `0.3115 px` Sampson) | `68.1 s` (`160,286` pts, `1.42 px`) |
| **Train (`opt_s` + polish)** | `~30k` static | `28m 34s` (`25k`, `1024px`) | **`20m 29s`** (`15k` `MCMC` + `1.5k` polish, `1024px`) | `11m 57s` (`15k`, `skybox`, `ppisp`) |
| **Total Time (`ext+pose+tr`)** | `62–66+ min` | `36m 39s` | **`27m 27s`** (**`9m 12s` faster!**) | `13m 56s` |
| **Peak Train VRAM** | — | — | **`3,479.55 MB`** (`48%` of cap) | — |
| **Final GS** | — | `759,107` | **`747,249`** (`1.5M` pre-prune) | `2,000,000` |
| **Held-Out PSNR (raw / exp)** | `27.56 dB` *(on-path)* | `21.45 / 23.52 dB` | **`22.21 / 24.15 dB`** (`max 30.09 / 34.14`) | Train tail `23.7–25.2 dB` |
| **Held-Out SSIM (raw / exp)** | `0.909` *(on-path)* | `0.7229 / 0.7410` | **`0.7436 / 0.7521`** (`+0.021`) | `0.922–0.954` |
| **`1080p` Foveated FPS (off/bal/agg)** | — | `209 / 271 / 307` | **`178.7 / 247.1 (1.38×, 52.5 dB) / 297.9 (1.67×)`** | `210.2 / 257.4 / 307.1` *(our renderer)* |
| **Render VRAM** | — | `525 MB` | **`516.13 MB`** | `1,381.6 MB` |

*(Pinned `Class Demo ★` `m10_5_hero_0006_25s` was untouched.)*

### Run Configuration (`m2_1_0006_120s`)
- `osv-extract --resize 3840 --hwaccel cuda --no-parallel-streams` (`376` kfs / `3,597` raw, `9` vetoed)
- `d2m-pose solve --work-res 1024 --max-features 4000 --dense-landmarks-cap 120000` (`36` loops, `1,207` cross-lens ties, `271,769` tracks, `rot_consist=0.297°`, `reproj=0.4652 px`)
- `d2m-train run --camera-mode single_lens --strategy mcmc --work-res 1024 --iters 15000 --max-gaussians 1500000 --mcmc-noise-lr 50000 --mcmc-opacity-reg 0.002 --mcmc-scale-reg 0.002 --refine-start-iter 500 --refine-every 100 --rate-boost 1.0 --schedule-scale 1.0 --importance-sampling --exposure-comp` (`nvme_ring` `10.14 GB` cached in `11.22 s`, `3-NN` init `81,402` GS in `0.36 s`, `0` opacity resets, `8,744,219` relocations, `1,418,598` added)

---

## 5. Visual Inspection (`read_file`, `MediaResolution="high"`)

- [eval_comparison.jpg](file:///C:/d2m_cache/runs/m2_1_0006_120s/eval_comparison.jpg) (`380` held-out views):
  - **BEST** (`kf=137 top_up`, `30.09 raw / 34.14 exp dB`, `SSIM 0.988`): clean sky crop (high score reflects easy uniform sky — confirming why `M2.2`'s differentiable skybox is needed).
  - **MEDIAN** (`kf=137 bot_h0`, `22.01 raw / 23.67 exp dB`, `SSIM 0.735`): crisp red building walls, solar roof structures, AC units, metal staircases, and white walkways; minor haze near the left tree canopy.
  - **WORST** (`kf=2795 top_up`, `14.80 raw / 15.95 exp dB`, `SSIM 0.403`): blurred fine pine needles and backlit palm fronds against bright sky.
- [foveated_ab_comparison.jpg](file:///C:/d2m_cache/runs/m2_1_0006_120s_render_bench/foveated_ab_comparison.jpg):
  - **Sharp, level-horizon campus view** — crisp straight pine trunks, parked white cars, metal handrails, lit office windows, clean grass, **zero seam lines**. Noticeably cleaner than `m12_full_0006_hero_1536`, and still slightly softer on fine foliage edges than `spirula_0006_120s`.

---

## 6. Exit Gates & Honest Caveats

| Exit Gate | Target | Measured | Status |
| :--- | :--- | :--- | :--- |
| `osv-extract --hwaccel cuda` | `<= 110 s` | **`107.64 s`** (`2.51×` faster) | **PASS** |
| Dense colored landmarks | `>= 90,000` | **`79,402`** (`3.17×` `V1`, `0.3115 px` Sampson) | **PARTIAL (`-10.6k`)** |
| Total time (`ext+pose+train`) | `<= 26 min` | **`27m 27s`** (`9m 12s` faster than `V1`) | **PARTIAL (`+1m 27s`)** |
| Peak train VRAM | `< 6,800 MB` | **`3,479.55 MB`** | **PASS** |
| Held-out quality vs `m10` | `>= +1.2 dB exp / +0.05 SSIM` | **`+0.63 dB exp / +0.76 dB raw / +0.021 SSIM`** | **PARTIAL (needs `M2.2`)** |
| `1080p` foveated FPS | `>= 120 off / >= 180 bal` | **`178.7 off / 247.1 bal (52.5 dB)`** | **PASS** |
| Full `pytest` suite | `>= 185`, `0` failed | **`185 passed in 76.89s`** | **PASS** |
| `Class Demo ★` untouched | Intact | Intact | **PASS** |

### Key Findings & Caveats for `M2.2`
1. **Aggressive `MCMC` over-relocation finding:** Initial test with `--rate-boost 2.0` (`opacities LR × 4`) + `--mcmc-opacity-reg 0.01` + `--schedule-scale 0.5` killed Gaussians repeatedly (`11.7M` relocations by step 4k, `psnr=10.8 dB`). Switching to `--mcmc-opacity-reg 0.002 --mcmc-scale-reg 0.002 --mcmc-noise-lr 50000 --rate-boost 1.0 --schedule-scale 1.0` converged cleanly to `22.21 / 24.15 dB` with `0` opacity resets.
2. **Why `M2.1` is halfway to the `V2` target:** `M2.1` intentionally does **not** yet include **`M2.2`'s 3D Bilateral Grid** (spatial exposure/WB across shadows vs sunlit walls) or **Differentiable Directional Skybox** (`top_up` sky crops still consume GS capacity and cause the worst backlit foliage error). In addition, `Q4 Prune` trimmed `1.50M → 747k` GS (`~50%`), leaving headroom for higher retained detail once `M2.2` separates sky from geometry.
3. **Dense landmarks (`79,402` vs `90k`):** The `1.5°` parallax + `2.5 px` reprojection filter traded raw count for cleaner geometry (`0.3115 px` Sampson). Raising `--max-features` further or using `M2.2`'s skybox will address the remaining gap.

---

## 7. Handoff to `M2.2`

Next milestone: **`M2.2` — Spatial 3D Bilateral Grid (`16×16×8`) & Differentiable Directional Skybox** (`src/d2m/gs/bilagrid.py`, `src/d2m/gs/skybox.py`).
- **Expected leap:** eliminate wasted sky Gaussians, fix indoor↔outdoor / backlit sky contrast, and push `0006` `0–120 s` toward **`25.0–26.5 dB exp`** and **`SSIM >= 0.85`**.
- **Reminder:** Windows AC sleep timeout was set to `0` (`Never`) during the overnight run; run `powercfg /change standby-timeout-ac 5` if you want the 5-minute AC sleep timeout restored.
