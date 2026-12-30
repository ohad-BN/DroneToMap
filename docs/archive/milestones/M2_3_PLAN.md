# M2.3 Plan — Loop-Safe Multi-Pass Chunked `MCMC` & Full-Flight Scale

> **Status:** `Draft — Awaiting Approval`  
> **Depends On:** `M2.2` ([M2_2_REPORT.md](M2_2_REPORT.md) `PASS w/ caveats`, committed `5446e22` + fast hotfix `9b94301` on `devohad`)  
> **Subsumes:** [M12_HOTFIX_PLAN.md](M12_HOTFIX_PLAN.md)  
> **Master Roadmap:** [V2_ROADMAP.md](V2_ROADMAP.md)  
> **Skills Loaded:** `milestone-planner`, `temporal-360-gs-and-warping`, `foveated-cuda-and-benchmarking`  
> **Branch:** `devohad` (base commit `9b94301`)  
> **Target VRAM Ceiling:** **`<= 6,500 MB`** (hard project cap: **`7,200 MB`**)  
> **Testing Discipline:** **Fast-first (no blind 40-min / 3-hour runs!)** — every change is verified in `< 60 s` (unit + synthetic looping 4-chunk CUDA smoke + offline `merge-chunks` re-test) **before** any real full-flight run.

---

## 1. Objective & Scope

Make `V2` **chunked `MCMC + Skybox + Bilagrid`** safe on long, looping, indoor↔outdoor flights (`0006` `356.7 s` & `0008` `405.6 s`), fixing all **5 confirmed root causes** of the overnight `m12_full_0006_hero_1536` Voronoi collapse (`12.89M → 3.50M` GS, chunks 2–5 starved to `70k–121k`, `23.84 → 15.80 → 18.42 dB`):

- **In Scope (`M2.3`):**
  1. **Diagnostics, Checkpointing & Fast Offline Re-Merge (`M2.3.P1`):** Per-chunk `input_gs`/`kept_gs`/`kept_frac` telemetry (`[WARN]` if `< 0.30`), 20-view pre/post-polish PSNR probe, `--save-chunks-dir` checkpointing, and standalone **`d2m-train merge-chunks`** subcommand so merge ablations take **`~15 s`** instead of `3.2 hours`.
  2. **Loop-Safe Merge, Pose-Frame Lock & `M2.2` State Merging (`M2.3.P2`):**
     - Lock global shared Rig-BA frame across chunks (`allow_chunk_pose_refine=False` → `pose_refine_lr=0.0` inside chunks).
     - Add **`neighbor_dedup`** merge mode (exact Voronoi only between temporally adjacent chunks `|a - b| == 1`; coarse voxel dedup `voxel_size=0.08 m` for revisited non-adjacent passes `|a - b| >= 2` so no looping chunk is starved!).
     - Merge per-chunk **`skybox_state`** (averaged RGB faces → logits) and **`bilagrid_state`** (overlapping key average, mirroring `_merge_exposure_states`) so chunked `M2.2` polish never drops to black sky!
  3. **Polish Ordering, Adaptive Scaling & Fast Verification (`M2.3.P3`–`M2.3.P4`):**
     - Move `keep2` (opacity/anisotropy cleanup) **BEFORE** `polish_model` so polish heals any holes created by pruning.
     - Add `auto_polish_iters` (`max(post_polish_iters, min(8000, len(train_views)))`), optional light exposure fine-tuning during multi-chunk polish, and `importance_sampling` reuse inside `polish_model`.
     - Add CLI flags `--merge-mode`, `--save-chunks-dir`, `--auto-polish-iters`, `--chunk-pose-refine`, `--voxel-dedup-m`.
     - Verify with **L1–L3 fast suite (`< 60 s`)** first; then a **user-approved short real slice** before any full `0006` / `0008` run!
- **Out of Scope (deferred to `M2.4`):**
  - `6 GB` / `8 GB` auto-tier presets in `src/d2m/api/tiers.py`, React Studio UI v2 wiring, and final 4-way paper report (`Legacy e6` vs `V1` vs `V2` vs `Spirula SOTA`) → **`M2.4`**.

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Schema |
| :--- | :--- | :--- | :--- |
| `merge_chunk_models(..., merge_mode, voxel_dedup_m)` | `src/d2m/gs/chunked.py` | `ChunkedSingleLensTrainer`, `d2m-train merge-chunks` | `merge_mode: Literal["voronoi_global", "neighbor_dedup"] = "neighbor_dedup"`; returns `(GaussianModel, merge_stats)` with `per_chunk_input`, `per_chunk_kept`, `per_chunk_kept_frac`, `voxel_dedup_dropped_gs` |
| `_merge_skybox_states` / `_merge_bilagrid_states` | `src/d2m/gs/chunked.py` | `polish_model`, `evaluate_heldout`, `export` | Exact CPU average of per-chunk `skybox_state` (prob-space) & `bilagrid_state` (`key_to_idx` union) |
| Chunk checkpoint bundle (`--save-chunks-dir`) | `ChunkedSingleLensTrainer.train` | `d2m-train merge-chunks` | `<dir>/chunk_XX.pt` (model + `exposure_state` + `skybox_state` + `bilagrid_state`) + `<dir>/chunks_manifest.json` (`core_centers_w`, metadata) |
| New CLI flags & subcommand | `src/d2m/cli/train_gs.py` | CLI / `M2.4` worker | `run`: `--merge-mode`, `--voxel-dedup-m`, `--save-chunks-dir`, `--auto-polish-iters`, `--chunk-pose-refine`; subcommand: `d2m-train merge-chunks <dir> --out <out>` |
| Pre/post-polish probe | `ChunkedSingleLensTrainer` | `train_summary.json` | `merge_stats.merge_psnr_before_polish_db`, `merge_stats.merge_psnr_after_polish_db` (`20` stratified train views, `< 3 s`!) |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase `M2.3.P1` — Merge Diagnostics, Chunk Checkpointing & Fast Offline Re-Merge

#### Sub-Phase `M2.3.P1.1` — Telemetry, 20-View Merge Probe & `--save-chunks-dir`
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/chunked.py`:
     - Add `per_chunk_input`, `per_chunk_kept`, `per_chunk_kept_frac`, and `voxel_dedup_dropped_gs` to `merge_stats`.
     - Emit explicit `[WARN] Chunk X kept only Y%` whenever `kept_frac < 0.30`.
     - Add lightweight `_probe_psnr(model, dataset, skybox, max_views=20) -> float`: evaluates `<= 20` evenly spaced train views in `torch.no_grad()` (`< 2 s` on RTX 4070) right after merge (`merge_psnr_before_polish_db`) and after polish (`merge_psnr_after_polish_db`).
     - Add `save_chunks_dir: str | Path | None = None`: saves each post-prune chunk bundle (`chunk_XX.pt`) + `chunks_manifest.json` immediately after training that chunk (so crashes never lose completed chunks!).
- **VRAM / Runtime Budget:** CPU disk write `< 0.5 s`/chunk; probe `< 3 s`; `0 MB` extra persistent VRAM.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_3_chunked.py -k telemetry -q`

#### Sub-Phase `M2.3.P1.2` — Standalone `d2m-train merge-chunks` Subcommand
- **Agenda:**
  1. `[MODIFY]` `src/d2m/cli/train_gs.py`:
     - Add subcommand `merge-chunks <chunks_dir> --out <out> [--merge-mode ...] [--voxel-dedup-m ...] [--max-gaussians ...] [--polish-iters ...] [--manifest ... --poses ...]`.
     - Loads saved `chunk_XX.pt` + `chunks_manifest.json`, runs `merge_chunk_models` (pure CPU, **`~10–20 s`**!), optionally runs polish + eval + export.
     - Add `--merge-mode`, `--voxel-dedup-m`, `--save-chunks-dir`, `--auto-polish-iters / --no-auto-polish-iters`, `--chunk-pose-refine` to `d2m-train run`.
- **VRAM / Runtime Budget:** Pure CPU merge `< 20 s`, `< 500 MB` RAM.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\d2m-train.exe merge-chunks --help`

---

### Phase `M2.3.P2` — Loop-Safe `neighbor_dedup`, Pose Lock & `M2.2` State Merging

#### Sub-Phase `M2.3.P2.1` — Shared Pose-Frame Lock & `neighbor_dedup` Merge
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/chunked.py`:
     - In `ChunkedSingleLensTrainer.__init__`: add `merge_mode: str = "neighbor_dedup"`, `voxel_dedup_m: float = 0.08`, `allow_chunk_pose_refine: bool = False`, `auto_polish_iters: bool = True`.
     - In `ChunkedSingleLensTrainer.train`: set `c_cfg.pose_refine_lr = 0.0` unless `self.allow_chunk_pose_refine` is `True` (keeps all chunks in the **exact same global Rig-BA frame**!).
     - In `merge_chunk_models`:
       - When `merge_mode == "voronoi_global"`: keep legacy exact behavior for A/B comparison & 2-chunk parity tests.
       - When `merge_mode == "neighbor_dedup"`:
         1. Distant sky shells (`> sky_dedup_dist_m`) kept strictly from chunk `0` (unchanged).
         2. For each chunk `c`, run batched nearest-core distance check against **temporally adjacent chunks (`c-1`, `c`, `c+1`) ONLY** — preserves exact zero-seam Voronoi ownership between neighbors (identical to `voronoi_global` on 2-chunk `Class Demo ★`!).
         3. For **revisited non-adjacent overlaps** (`|a - b| >= 2`): do **NOT** steal whole chunks via global `cdist`; after concatenating neighbor-owned chunks, run a fast CPU **integer-voxel hash deduplication** (`voxel = floor(xyz / voxel_dedup_m)`) where duplicate Gaussians in the same voxel from *different* non-adjacent chunks keep the higher `opacity * mean_scale` score (capped cleanly so `min(per_chunk_kept_frac)` stays healthy even on tight loops!).
         4. If total merged count exceeds `max_total_gaussians`, trim lowest `opacity * mean_scale` score globally.
- **VRAM / Runtime Budget:** Pure CPU batched (`batch_sz=131_072`), `< 300 MB` RAM overhead, **`< 15 s`** for `3.5M` GS.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_3_chunked.py -k "neighbor_dedup or pose_lock" -q`

#### Sub-Phase `M2.3.P2.2` — Merge `skybox_state` & `bilagrid_state` Across Chunks
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/chunked.py`:
     - Add `_merge_skybox_states(states)`: converts each chunk's `logits` → `sigmoid` RGB, averages, converts back to clamped logit-RGB (`[6, 3, res, res]`).
     - Add `_merge_bilagrid_states(states)`: averages overlapping `(kf, cid)` grids across chunks (mirroring `_merge_exposure_states`, `< 100 MB` CPU RAM).
     - Pass merged `skybox_state` and `bilagrid_state` into `polish_model(...)` and attach both to the returned `TrainResult` (so `evaluate_heldout` and `export` in `train_gs.py` save `skybox.npz` + `skybox_equirect.png` automatically!).
- **VRAM / Runtime Budget:** `< 1 MB` (`skybox`), `~60–180 MB` (`bilagrid`, CPU during merge).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_3_chunked.py -k state_merge -q`

---

### Phase `M2.3.P3` — `keep2` Before Polish & Adaptive Polish Scaling

#### Sub-Phase `M2.3.P3.1` — Heal-After-Prune Order & Scaled Polish
- **Agenda:**
  1. `[MODIFY]` `src/d2m/gs/chunked.py`:
     - Move `keep2 = (opa >= self.prune_min_opacity) & (aniso <= self.prune_max_anisotropy)` **BEFORE** `polish_model(...)` (eliminates the un-healed `653,909` GS drop after polish!).
     - Compute `eff_polish = max(self.post_polish_iters, min(8000, int(1.0 * len(dataset.train_views))))` when `self.auto_polish_iters` is `True`.
  2. `[MODIFY]` `src/d2m/gs/trainer.py` (`polish_model`):
     - Accept optional `importance_sampling: bool = False` (reuses `compute_view_sampling_weights` so polish targets textured walls/cars/foliage instead of empty sky).
     - Verify frozen `skybox` & frozen `bilagrid` remain active with `horizon_mask=True`.
- **VRAM / Runtime Budget:** `< 6,500 MB` peak VRAM; zero unhealed post-polish holes.
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe tests/unit/test_m2_3_chunked.py -k polish -q`

---

### Phase `M2.3.P4` — Fast-First 5-Layer Verification (NO Blind 3-Hour Run!)

#### Sub-Phase `M2.3.P4.1` — L1–L3 Automated Fast Suite (`< 60 s`)
- **Agenda:**
  1. `[NEW]` `tests/unit/test_m2_3_chunked.py`:
     - **L1/L2 `neighbor_dedup` looping test:** 6-chunk synthetic figure-8 / loop trajectory where chunks 4–5 revisit chunks 0–1 with `±2 m` simulated drift → assert `voronoi_global` starves early chunks while **`neighbor_dedup` keeps `min(kept_frac) >= 0.45`**.
     - **L2 2-chunk straight-line parity:** verify `neighbor_dedup` matches `voronoi_global` **bit-for-bit** on 2 non-revisiting chunks (preserves `Class Demo ★`!).
     - **L1 pose-lock test:** assert `c_cfg.pose_refine_lr == 0.0` by default and `> 0.0` only with `allow_chunk_pose_refine=True`.
     - **L1 state-merge tests:** verify `_merge_skybox_states` and `_merge_bilagrid_states` round-trip shapes/averages accurately.
     - **L1 checkpoint/re-merge test:** verify `--save-chunks-dir` writes `chunks_manifest.json` + `chunk_XX.pt`, and `merge-chunks` loads and produces identical GS counts.
     - **L1/L3 polish-order + CUDA smoke:** 2-chunk synthetic `MCMC + Skybox + Bilagrid` CUDA test verifying `keep2` runs **before** polish, `merge_psnr_before_polish_db` & `merge_psnr_after_polish_db` are logged, and peak VRAM `< 2,000 MB`.
  2. Run full `pytest` suite (`200+` tests, `0` failed).
- **Verification Command:** `C:\d2m_cache\venv\Scripts\pytest.exe -q`

#### Sub-Phase `M2.3.P4.2` — Fast Real-Data Gate (User-Approved Before Any Full-Flight Run)
- **Agenda:**
  1. **Step A (Fast real check, `~5–8 min`, NOT `3.5 h`!):** Run a **2–4 chunk looping slice** (or `25 s` `0006` Hero parity check) reusing existing `C:\d2m_cache\{extracted,poses}\m12_full_0006_hero_1536` with `--save-chunks-dir`, `--strategy mcmc`, `--skybox`, `--appearance-mode bilagrid`, `--merge-mode neighbor_dedup`, `--auto-polish-iters`.
     - Check: `min(kept_frac) >= 0.35`, `merge_psnr_after_polish >= merge_psnr_before_polish`, step speed (`ms/iter`) healthy, clean visual `eval_comparison.jpg` + `skybox_equirect.png`!
  2. **Step B (ONLY after Step A passes & user says go):** Full `0006` (`356.7 s`) and `0008` (`405.6 s`) with `--save-chunks-dir` so chunks are saved safely for instant offline re-merging.
  3. Benchmark via `d2m-render bench` (`1080p`, with `skybox.npz` loaded!) + high-res `read_file` visual inspection.

---

### Phase `M2.3.P5` — Closeout Report & Handoff to `M2.4`
- **Agenda:**
  1. `[NEW]` `docs/archive/milestones/M2_3_REPORT.md` (Template B) with verified L1–L5 numbers, honest deltas vs `m12_full_0006_hero_1536` (`18.42 dB`), and visual proof links.
  2. Update `M2.3` status in `docs/archive/milestones/V2_ROADMAP.md` and `docs/archive/ROADMAP.md`.

---

## 4. 5-Layer Test Plan

| Layer | Test File / Command | Expected Result |
| :--- | :--- | :--- |
| **L1 Unit** | `tests/unit/test_m2_3_chunked.py` | Pose lock, `auto_polish_iters`, state merge, checkpoint manifest, `merge-chunks` CLI |
| **L2 Math/Geom** | 6-chunk loop `neighbor_dedup` vs `voronoi_global` + 2-chunk straight parity | `min(kept_frac) >= 0.45` on loop; bit-for-bit parity on 2-chunk straight |
| **L3 CUDA/VRAM** | 2-chunk `MCMC + Skybox + Bilagrid` smoke + `keep2` before polish | Peak **`< 2,000 MB`** (smoke) / **`< 6,500 MB`** (real), zero black-sky regression |
| **L4 Fast Real Slice** | Short looping `0006` slice (`~5–8 min`, saved chunks) | Clean exit `0`, `min(kept_frac) >= 0.35`, `ms/iter` healthy, visual check green |
| **L5 Full-Flight Regression** | Full `0006` (only after Step A + user approval) vs `m12_full_0006_hero_1536` (`18.42 dB`) | **`>= +3.0 dB`**, post-merge drop `< 3.0 dB`, `Class Demo ★` untouched |

---

## 5. Exit Gates (Pass/Fail)

- [ ] Full `pytest` passes (`200+` tests, `0` failed, zero regressions on `M10.5` chunk tests).
- [ ] Looping 6-chunk synthetic test: `min(per_chunk_kept_frac) >= 0.45` (vs `0.086` in `m12`).
- [ ] 2-chunk straight parity test: `neighbor_dedup` matches `voronoi_global` identically.
- [ ] `merge-chunks` offline re-merge works cleanly in **`< 20 s` CPU**.
- [ ] Merged `skybox_state` & `bilagrid_state` preserved through `polish_model`, `eval`, and `export`.
- [ ] `keep2` executes strictly **before** `polish_model`; `merge_psnr_before_polish_db` & `merge_psnr_after_polish_db` logged.
- [ ] Fast real slice visually verified before launching any full-flight run; `Class Demo ★` untouched.
- [ ] Full `0006` (when approved) beats `m12_full_0006_hero_1536` (`18.42 dB raw / 19.46 dB exp`) by **`>= +3.0 dB`** with peak VRAM **`<= 6,500 MB`**.

---

## 6. Risks & Re-Plan Triggers

- **If** `voxel_dedup_m=0.08` over-merges fine foliage on dense revisited loops → expose & test `0.04 m` vs `0.08 m` offline via `d2m-train merge-chunks` in **`~15 s`** (zero retraining!).
- **If** `merge_psnr_before_polish_db` drops `> 4.0 dB` even with `neighbor_dedup` + `pose_refine_lr=0` → inspect `m12` Rig-BA indoor→outdoor drift (`4.09 m` closure) and split outdoor vs indoor segments before merging.
- **If** peak VRAM exceeds **`6,500 MB`** during multi-chunk `polish_model` → step down `max_total_gaussians` or cap polish batching cleanly.
- **If** any verification fails twice → **Stop and escalate to planning.**
