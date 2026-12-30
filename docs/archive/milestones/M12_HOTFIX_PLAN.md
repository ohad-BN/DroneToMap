# Milestone `M12` Hotfix Plan — Chunked `Ultra+` Multi-Pass Merge, Pose-Frame Lock & Polish Scaling

> **Status:** `DRAFT — Awaiting Approval`  
> **Branch:** `devohad` (base commit `555b583`)  
> **Trigger:** Overnight full-flight run `m12_full_0006_hero_1536` (`DJI_20261125163926_0006_D.OSV`, `356.7 s`, `649` kfs, `16` chunks @ `1536px`) trained sharp per-chunk (`21.60–27.87 dB`, median **`23.84 dB`**) but collapsed to **`15.80 dB` immediately after Voronoi merge** and ended at **`18.42 dB raw / 19.46 dB exp` (`SSIM 0.7615`)** — **`-5.50 dB` raw / `-6.90 dB` exp** below pinned `Class Demo ★` (`m10_5_hero_0006_25s`: `2` chunks, `23.92 / 26.36 dB`, `SSIM 0.8636`).  
> **Hard Constraints:** Peak VRAM **`<= 7,200 MB`**, PowerShell 5.1, `C:\d2m_cache` ASCII path, **`m10_5_hero_0006_25s` untouched**, never trust PSNR alone (visual inspection via `read_file` mandatory).

---

## 1. Confirmed Root Causes (Verified from Code & Run Logs)

| # | Root Cause | File & Location | Measured Evidence |
| :-: | :--- | :--- | :--- |
| **1** | **Unconstrained global 3D Voronoi stealing on looping/revisited flights** | `src/d2m/gs/chunked.py` (`merge_chunk_models`) | `12,890,702` → **`3,497,686` GS (`72.9%` deleted)**; chunks 2–5 starved to **`70k–121k` GS** out of `~820k` each when later passes revisited the same campus with `4.09 m` closure drift and indoor→outdoor exposure jumps. |
| **2** | **Independent per-chunk `pose_refine_lr = 5e-5` discards refined poses** | `src/d2m/gs/chunked.py` (`ChunkedSingleLensTrainer.train`) + `src/d2m/gs/trainer.py` | Each chunk independently shifted overlapping camera poses and trained Gaussians in its own drifted frame, then threw away the SE(3) deltas before merging back into the unshifted global frame. |
| **3** | **Fixed `post_polish_iters = 1000` with frozen exposure (`exp_opt=None`)** | `src/d2m/gs/chunked.py` + `src/d2m/gs/trainer.py` (`polish_model`) | `1,000` steps across `5,840` train views = **`0.17` steps/view** (`8×` less than `Class Demo ★`'s `1.39` steps/view). Post-merge `Q4 Polish` started at **`15.80 dB`** with frozen averaged exposure matrices and uniform sky-heavy sampling. |
| **4** | **Un-polished `keep2` pruning after polish** | `src/d2m/gs/chunked.py` (lines 531–536) | Silently dropped **`653,909` GS** (`3.50M → 2.84M`) *after* polish with zero recovery steps. |
| **5** | **No chunk checkpointing or merge-drop safety telemetry** | `src/d2m/gs/chunked.py` + `src/d2m/cli/train_gs.py` | No way to re-test merge algorithms without re-running `3.2 h` of chunk training; no pre/post-merge PSNR delta check. |

*(Secondary scene factor: `m12` full-flight Rig-BA had `Sampson=0.5746 px` / `cross_lens=1.38 px` vs `m9_p3_0006_120s`'s `0.2555 px` / `0.95 px` due to `356.7 s` indoor→outdoor span. Existing `extracted` `1.93 GB` and `poses` `3.1 MB` remain saved at `C:\d2m_cache\{extracted,poses}\m12_full_0006_hero_1536`.)*

---

## 2. Architecture & Phase Breakdown

### Phase H1 — Diagnostics, Safety Guards & `--save-chunks`
**Goal:** Never waste another `3+ h` run blind; make merge iterations take **`~20 seconds`**.

- **H1.1 (`src/d2m/gs/chunked.py`):**
  - Record per-chunk `input_gs`, `kept_gs`, `kept_frac`, and `sky_dropped_gs` inside `merge_stats`. Emit explicit `[WARN]` whenever any chunk keeps `< 30%` of its Gaussians.
  - Add quick pre-polish evaluation probe (`merge_psnr_before_polish_db`) on a fixed subset of `20` stratified train views right after merge (and after polish) so any merge shock (`> 2.0 dB` drop) is logged immediately.
  - Add optional `save_chunks_dir: Path | None = None`: saves each post-prune chunk `.ply` (or compact `.pt`) + `chunks_manifest.json` (`core_centers_w`, `exposure_state`, chunk metadata) before merging.
- **H1.2 (`src/d2m/cli/train_gs.py`):**
  - Add `--save-chunks-dir` flag and standalone `d2m-train merge-chunks <dir> --out <out>` subcommand (optional fast re-merge tool) or script helper for offline merge ablations.
  - Detect high-revisit / long-loop inputs (`revisit_ratio > 0.15` or `chunks > 6`) and log advisory.

### Phase H2 — Core Bug Fixes (`chunked.py` & `trainer.py`)
**Goal:** Eliminate merge collapse on looping flights while preserving `Class Demo ★` quality on 2-chunk straight clips.

- **H2.1 — Lock Shared Global Pose Frame (`chunked.py`):**
  - In `ChunkedSingleLensTrainer.train`, default `c_cfg.pose_refine_lr = 0.0` (controlled by new flag `allow_chunk_pose_refine: bool = False`) so all chunks optimize Gaussians in the **exact same global Rig-BA frame**.
  - Add optional `--chunk-pose-refine` opt-in strictly for single-chunk/non-overlapping debug comparisons.
- **H2.2 — Loop-Aware Merge Strategy (`chunked.py`):**
  - Add `merge_mode: Literal["voronoi_global", "neighbor_dedup"] = "neighbor_dedup"` (keeping `voronoi_global` as explicit legacy option for A/B tests).
  - **`neighbor_dedup` algorithm (fast CPU batched, `< 200 MB` RAM):**
    1. Keep **100%** of each chunk's Gaussians that are NOT in a spatial overlap zone with another chunk.
    2. For **temporally adjacent chunks** (`|chunk_a - chunk_b| == 1`), apply exact **nearest-core Voronoi ownership** (preserves zero-seam behavior that made `Class Demo ★` sharp!).
    3. For **temporally distant / revisited overlaps** (`|chunk_a - chunk_b| >= 2` within spatial proximity), **do NOT let a later drifted chunk steal an entire earlier chunk's geometry** — keep the chunk with **better local camera-to-point distance × training view support** (or higher opacity-weighted score inside a coarse voxel grid, e.g. `voxel_size=0.05–0.10 m`), capping per-chunk loss at a soft floor and respecting `max_total_gaussians`.
  - Keep distant sky shells (`> sky_dedup_dist_m`) strictly from chunk `0` (unchanged).
- **H2.3 — Adaptive Polish Scaling, Exposure Fine-Tuning & Pruning Order (`chunked.py` + `trainer.py`):**
  - Move `keep2` (gentle opacity/anisotropy filter) **BEFORE** `polish_model` so polish heals any gaps created by pruning (zero post-polish unhealed holes!).
  - Auto-scale `polish_iters` when `auto_polish_iters=True` (default for chunked runs):
    `eff_polish = max(post_polish_iters, min(8_000, int(1.0 * len(dataset.train_views))))`  
    *(Examples: `720` views → `1,000` iters unchanged; `5,840` views → **`5,840` iters**, ~`11 min`!)*
  - In `polish_model`, optionally allow **lightweight exposure fine-tuning** (`polish_exposure_lr = 5e-4` with existing zero-mean anchor weight `0.05` + off-diagonal penalty `1.0`) when `exposure_state is not None` and `num_chunks > 1`, reconciling chunk-boundary brightness differences.
  - Reuse `importance_sampling` probabilities inside `polish_model` so polish focuses on textured campus/indoor geometry instead of empty sky.

### Phase H3 — Tier Defaults & API Wiring (Minimal, Non-Breaking)
- **`src/d2m/api/tiers.py` & `src/d2m/api/worker.py`:**
  - Keep `Ultra+ Hero` (`<= 35 s`) defaults untouched (`1536px`, `7,500` iters/chunk, `2` chunks).
  - For `Ultra+ Long` (`> 35 s`), wire `--merge-mode neighbor_dedup` and `--auto-polish-iters` (plus cap recommendations for looping flights with advisory to use `Standard` single-pass or slice outdoor/indoor separately when `chunks > 10`).

---

## 3. 5-Layer Testing Strategy

| Layer | Test / Artifact | Pass Criteria |
| :--- | :--- | :--- |
| **L1 — Unit** | New `tests/unit/test_m12_chunked_hotfix.py` | `neighbor_dedup` retains **`>= 50%` per-chunk GS** on a synthetic 6-chunk looping trajectory (no chunk starved `< 30%`); `pose_refine_lr == 0.0` verified in chunk config; `auto_polish_iters` scales linearly and respects `[post_polish_iters, 8000]`; `keep2` runs **before** polish; `--save-chunks-dir` writes manifest + chunks. |
| **L2 — Math / Geom** | Synthetic 2-chunk straight-line parity + SE(3) frame test | `neighbor_dedup` matches `voronoi_global` identically on 2 non-revisiting chunks (`0` seam regression); all chunks share identical camera matrices (`max |ΔT| == 0`). |
| **L3 — CUDA / VRAM** | 2-chunk & 4-chunk CUDA smoke test (`test_m12_chunked_hotfix.py` + `test_m10_5_chunked_gs.py`) | Zero NaNs, peak VRAM **`< 7,200 MB`**, `merge_psnr_after_polish >= merge_psnr_before_polish`. |
| **L4 — Real `.OSV` Validation** | Reuse saved `C:\d2m_cache\{extracted,poses}\m12_full_0006_hero_1536` | **(a) Fast single-pass baseline (`~30–35 min`):** `Standard 1024px` (`--cache-items 3600` or `--max-train-kfs 360`) on full `0006` — establishes clean zero-merge target.<br>**(b) Chunked hotfix test (`~45 min` 4-chunk looping slice OR `~2.2 h` `Ultra+ Long 1280px`):** `--save-chunks-dir`, `--merge-mode neighbor_dedup`, `--auto-polish-iters`. Visual check via `read_file(MediaResolution="high")` on `eval_comparison.jpg` + chunk seams! |
| **L5 — Regression vs `Class Demo ★` & `e6`** | `d2m-render bench` + `d2m.bench.compare` | Non-looping 2-chunk `0006` `25 s` stays **`>= 23.5 dB raw / >= 0.85 SSIM`**; full-`0006` chunked hotfix beats `m12_full_0006_hero_1536` (**`18.42 dB`**) by **`>= +3.0 dB`** (target `>= 21.5 dB raw / >= 22.5 dB exp`) with zero starved chunks (`min kept_frac >= 0.35`). |

---

## 4. Quantitative Exit Gates

- [ ] Full `pytest` passes (`>= 180` tests, `0` failed, `0` regressions on `M10.5` tests).
- [ ] On a **looping multi-chunk** synthetic test: `min(per_chunk_kept_frac) >= 0.45` (vs `0.086` failure in `m12_full_0006_hero_1536`).
- [ ] On real **full `0006`**:
  - Post-merge drop before polish logged cleanly (`< 3.0 dB` vs `-8.0 dB` previously).
  - Final held-out PSNR improves **`>= +3.0 dB`** over `m12_full_0006_hero_1536` (`18.42 dB raw / 19.46 dB exp`).
  - Visually verified **sharper buildings, cars, and solar roofs** (no cloudy double-walls in `eval_comparison.jpg`).
  - Peak VRAM **`<= 7,200 MB`**.
- [ ] Pinned `Class Demo ★` (`m10_5_hero_0006_25s`) remains untouched.
- [ ] Closeout report written to `docs/archive/milestones/M12_HOTFIX_REPORT.md` with honest deltas.

---

## 5. Re-Plan Triggers & Risks

- **Stop & re-plan** if `neighbor_dedup` still drops `> 4.0 dB` right after merge on saved chunks → inspect `m12` Rig-BA indoor→outdoor drift (`4.09 m` closure) and **split `0006` into separate outdoor vs indoor segments** before merging (or default `> 35 s` looping flights to single-pass `Standard/Ultra`).
- **Stop & re-plan** if peak VRAM exceeds `7,200 MB` during `polish_model` with `>= 3.0M` GS + exposure optimizer → cap `max_total_gaussians` or accumulate exposure updates in `float32` CPU/chunked buffers.
- **Stop & re-plan** if the same test fails twice.

---

## 6. Execution Order & Effort Estimate

| Step | Work | Est. Time |
| :-: | :--- | ---: |
| **1** | Phase H1 (`--save-chunks-dir`, merge telemetry, pre/post-merge probe) | `~15 min` |
| **2** | Phase H2 (`pose_refine_lr=0` lock, `neighbor_dedup`, `keep2` before polish, adaptive `polish_iters` + exposure polish) + Phase H3 (`tiers.py`/CLI wiring) | `~35 min` |
| **3** | Phase H3 tests (`test_m12_chunked_hotfix.py` + full `pytest`) | `~10 min` |
| **4** | Phase H4.1: Clean full-`0006` single-pass `Standard` baseline (reusing existing `extract`/`poses`) | `~30 min` |
| **5** | Phase H4.2: Chunked hotfix validation (`--save-chunks-dir`, visual `eval_comparison.jpg`, `d2m-render bench`) | `~45 min–2 h` |
| **6** | Phase H5: `M12_HOTFIX_REPORT.md` + commit to `devohad` | `~10 min` |
