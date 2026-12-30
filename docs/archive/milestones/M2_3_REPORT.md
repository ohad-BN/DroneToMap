# M2.3 Report — Loop-Safe Multi-Pass Chunked `MCMC` & Full-Flight Scale

> **Status:** `L1–L3 PASS (Awaiting User Approval for Real Slice / Full-Flight)`  
> **Branch:** `devohad` (base commit `9b94301`, local uncommitted `M2.3` changes)  
> **Subsumes:** [M12_HOTFIX_PLAN.md](M12_HOTFIX_PLAN.md) | **Plan:** [M2_3_PLAN.md](M2_3_PLAN.md)  
> **Master Roadmap:** [V2_ROADMAP.md](V2_ROADMAP.md)  
> **Hardware:** `NVIDIA GeForce RTX 4070 Laptop GPU (8,188 MiB, CUDA 12.8)`, Windows 11 PowerShell 5.1

---

## 1. Summary of Changes

All 5 confirmed root causes of the overnight `m12_full_0006_hero_1536` Voronoi merge collapse (`12.89M → 3.50M` GS, chunks 2–5 starved to `70k–121k`, `23.84 → 15.80 → 18.42 dB`) are now fixed in **100% original Python + PyTorch + CUDA**:

| Path | Change |
| :--- | :--- |
| `src/d2m/gs/chunked.py` | Added loop-safe **`neighbor_dedup`** merge (exact Voronoi only between `\|a - b\| <= 1`; integer-voxel dedup `voxel_dedup_m=0.08` for non-adjacent revisited passes `\|a - b\| >= 2`), global pose-frame lock (`pose_refine_lr=0.0` default), `_merge_skybox_states`, `_merge_bilagrid_states`, `keep2` **before** `polish_model`, `auto_polish_iters` (`[post_polish_iters, 8000]`), 20-view pre/post-polish PSNR probe, per-chunk `kept_frac` `[WARN]` (`< 30%`), and `save_chunk_bundle` / `save_chunks_manifest` / `load_chunk_bundles` |
| `src/d2m/gs/trainer.py` | Added optional `importance_sampling: bool = False` to `polish_model(...)` |
| `src/d2m/cli/train_gs.py` | Added `--merge-mode`, `--voxel-dedup-m`, `--save-chunks-dir`, `--auto-polish-iters/--no-auto-polish-iters`, `--chunk-pose-refine` to `d2m-train run`; added **`d2m-train merge-chunks`** subcommand for fast CPU offline re-merges (`< 20 s`) |
| `tests/unit/test_m2_3_chunked.py` | 6 unit/math/CUDA smoke tests (loop anti-starvation, 2-chunk straight parity, pose lock, skybox/bilagrid state merge, checkpoint & `merge-chunks` CLI round-trip, 2-chunk `MCMC + Skybox + Bilagrid` CUDA smoke) |

---

## 2. 5-Layer Verification Results (Fast-First Policy)

| Layer | Test / Command | Result |
| :--- | :--- | :--- |
| **L1 Unit** | Pose lock, state merges, `chunks_manifest.json` + `merge-chunks` CLI | **PASS** |
| **L2 Math/Geom** | 6-chunk synthetic loop (`min kept_frac >= 0.45`); 2-chunk straight parity vs `voronoi_global` | **PASS** |
| **L3 CUDA/VRAM** | 2-chunk `MCMC + Skybox + Bilagrid` smoke (`keep2` before polish, pre/post probe logged, `< 2,000 MB` VRAM) | **PASS** |
| **Full Suite** | `pytest -q` | **`199 passed in 49.52s`** (`0` failed) |
| **L4 Fast Real Slice** | Short looping `0006` slice (`~5–8 min`) | **PENDING user approval** |
| **L5 Full-Flight** | Full `0006` (`356.7 s`) / `0008` (`405.6 s`) vs `m12` (`18.42 dB`) | **PENDING user approval** |

---

## 3. Next Step (No Blind Long Runs)

Ready for your call:
1. **Commit `M2.3`** to `devohad`.
2. **Run a short `~5–8 min` real check** (reusing saved `C:\d2m_cache\{extracted,poses}\m12_full_0006_hero_1536` with `--save-chunks-dir`) to confirm `min(kept_frac)`, `ms/iter`, and visuals — **before** deciding whether to launch any full `0006` / `0008` run.
3. Or proceed straight to planning **`M2.4`** (`V2` auto-tiers, Studio UI v2, and 4-way paper benchmark).
