# M0 Completion Report — Workspace, CUDA Environment & Benchmark Harness

> **Status:** PASS (Ready for Tier-3 Human Sign-Off to Unlock M1)  
> **Date:** 2026-12-23  
> **Plan Ref:** `docs/archive/milestones/M0_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,188 MiB`, driver `621.47`)

---

## 1. Summary of Changes

### Packaging, Config & VRAM Safety (`M0.P1`)
* `pyproject.toml` — `d2m` `src/` layout (`requires-python = ">=3.10,<3.13"`), pytest markers (`unit`, `math`, `cuda`, `integration`).
* `.gitignore` — excludes caches, venvs, raw `.OSV`/`.mp4`/`.DAT`/`.enc`, 3D outputs, and frontend build artifacts.
* `src/d2m/` — package stubs (`__init__.py`, `cli`, `osv`, `depth`, `pose`, `gs`, `blindspots`, `foveated`, `api`, `bench`).
* `src/d2m/config.py` — `D2MConfig`, ASCII path checker (`is_ascii_path`), `check_free_disk_gb`, `ensure_cache_dirs` defaulting to `C:\d2m_cache`.
* `src/d2m/vram.py` — `HARD_VRAM_LIMIT_MB = 7200.0`, CPU-safe `vram_snapshot()`, `VRAMTracker` context manager with budget enforcement, `release_cuda_cache()`.

### Windows CUDA 12.8 Environment & `gsplat` Audit (`M0.P2`)
* `scripts/setup_env.ps1` — idempotent PowerShell 5.1 setup creating ASCII-safe venv (`C:\d2m_cache\venv`), isolating `TMP`/`TEMP`/`PIP_CACHE_DIR`/`TORCH_EXTENSIONS_DIR`, installing `torch==2.7.1+cu128`, prebuilt `gsplat-1.5.3+pt27cu128-cp312-cp312-win_amd64.whl` from `nagadomi/gsplat-windows-builds`, core/dev deps, editable `d2m`, and `-PatchGsplatOpacityReset`.
* `src/d2m/check_env.py` & `scripts/check_env.ps1` — full environment checker, `gsplat` opacity-reset bug audit, synthetic 100-Gaussian forward/backward CUDA smoke test, and JSON report writer (`C:\d2m_cache\env_report.json`).

### Benchmark Schema, Fixtures & Comparator (`M0.P3`)
* `src/d2m/bench/schema.py` — strict Pydantic v2 `BenchmarkRecord` schema (finite non-negative validators, `allow_nan=False` JSON serialization).
* `src/d2m/bench/fixtures/e6_reference.json` — legacy `drone360` `e6` baseline (`160` frames, `3840.0 s` SfM midpoint, `27.56 dB`, `0.909`, `0.274`, `19.0 dB` off-path, `0.13 m` / `0.03 m` closure).
* `src/d2m/bench/fixtures/legacy_warnings.json` — `e10` / `e14` failure-regime references and warning thresholds.
* `src/d2m/bench/compare.py` — CLI delta comparator (`--baseline e6`, `--json-out`, `--markdown`).

### Real `.OSV` Inventory & Slice Spec (`M0.P4`)
* `src/d2m/bench/probe_osv.py` — automated `ffprobe` inventory tool classifying streams and skipping macOS `._*` sidecar files.
* `src/d2m/bench/fixtures/slice_spec.json` — locked `quick_15s` (`10.0–25.0 s`) and `standard_30s` (`10.0–40.0 s`) slices on `DJI_20261125163318_0005_D.OSV`.

### Tests Created
* L1 Unit: `tests/unit/test_config.py`, `tests/unit/test_vram.py`, `tests/unit/test_benchmark_schema.py`, `tests/unit/test_compare.py`, `tests/unit/test_probe_osv.py`
* L2 Math: `tests/math/test_rotation_conventions.py`
* L3 CUDA/VRAM: `tests/cuda/test_gsplat_smoke.py`
* L4 Integration: `tests/integration/test_osv_probe_real.py`

---

## 2. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| **L1 Unit** | `pytest -v` (19 unit tests) | **PASS** | 19/19 passed |
| **L2 Math/Geom** | `pytest tests/math/ -v` | **PASS** | ENU `det(R)=+1`, unit quaternion norm & orthogonality `< 1e-6` |
| **L3 CUDA/VRAM** | `scripts\check_env.ps1` + `tests/cuda/test_gsplat_smoke.py` | **PASS** | `torch 2.7.1+cu128`, `gsplat 1.5.3` (`patched`), `peak_vram_mb = 1.15 / 1500.0`, 9/9 env checks PASS |
| **L4 Real `.OSV` Integration** | `d2m.bench.probe_osv --data-dir "..\data"` + `tests/integration/test_osv_probe_real.py` | **PASS** | 3/3 real `.OSV` files clean, `consistent_layout=True`, 0 anomalies |
| **L5 Baseline Regression (`e6`)** | `d2m.bench.compare e6_reference.json --baseline e6 --markdown` | **PASS** | Exit `0`, speedup `1.000x`, all deltas `+0.000`, VRAM `PASS` |

**Full suite run:** `29 passed in 5.31s` (0 failures, 0 warnings).  
**Tier-1 Gate exit codes:** `G1=0 G2=0 G3=0 G4=0`.

---

## 3. Real `.OSV` Inventory Summary (`C:\d2m_cache\osv_inventory.json`)

| File | Size (MB) | Duration (s) | Fisheye Streams | `djmd` (`CAM meta`) | `dbgi` | `camd` | Anomalies |
|---|---|---|---|---|---|---|---|
| `DJI_20261125163318_0005_D.OSV` | `6024.71` | `283.9837` | `[0, 1]` | `[2, 3]` | `[4, 5]` | `[6]` | none |
| `DJI_20261125163926_0006_D.OSV` | `7542.24` | `356.723` | `[0, 1]` | `[2, 3]` | `[4, 5]` | `[6]` | none |
| `DJI_20261207143158_0008_D.OSV` | `8585.24` | `405.6052` | `[0, 1]` | `[2, 3]` | `[4, 5]` | `[6]` | none |

---

## 4. 3-Tier Review Level Conclusions & Actions Taken

### Tier 1 — Automated Gates
* All 4 automated gate commands exited `0` (`check_env.ps1`, `pytest -v`, `probe_osv`, `bench.compare`).

### Tier 2 — Self-Review & Guardrail Audit
* [x] **No legacy creep:** Zero references to DJI Studio export, 8-crop pinhole splitting, or COLMAP in `src/d2m/` or `scripts/`.
* [x] **No `.DAT` decryption:** Zero attempts to open/decrypt `*.enc` files.
* [x] **Path safety:** Zero hardcoded Hebrew paths in `src/d2m/` or `scripts/`; cache/venv strictly under `C:\d2m_cache`.
* [x] **PowerShell 5.1 compliance:** Zero `&&`/`||` chaining or POSIX commands in `.ps1` scripts.
* [x] **VRAM discipline:** `HARD_VRAM_LIMIT_MB = 7200.0` enforced; `env_report.json` & CUDA smoke peak at `1.15 MB`.
* [x] **JSON hygiene:** Finite-float validators & `allow_nan=False` enforced.
* [x] **Opacity-reset guard:** Caught live bug in `gsplat 1.5.3` and patched via `scripts\setup_env.ps1 -PatchGsplatOpacityReset`.
* [x] **Evidence integrity:** Every metric above is copied directly from real tool output.

### Issues Caught & Fixed During M0
1. **PowerShell 5.1 stderr quirk (`setup_env.ps1`):** `$ErrorActionPreference = "Stop"` terminated on optional `import torch` probe stderr → fixed with `Invoke-PyProbe` helper.
2. **Legacy `gsplat 1.5.3` opacity-reset bug (`strategy/default.py`):** `0 & step > 0` caught by `check_env.py` → patched cleanly to `and` and re-verified (`opacity_reset=patched`).
3. **macOS AppleDouble sidecar files in `data/` (`._DJI_*.OSV`):** Caught by `test_probe_all_real_osv_files` → filtered `p.name.startswith("._")` in `probe_osv.py`.
4. **Host `torch` vs mocked test (`test_vram.py`):** Fixed `test_vram_tracker_enforce_triggers_on_exit` by monkeypatching `_import_torch` to `None`.

---

## 5. Exit Gates Checklist

- [x] Clean package skeleton under `src/d2m/`, `tests/`, `scripts/`, `pyproject.toml`, `.gitignore`.
- [x] ASCII venv (`C:\d2m_cache\venv`) installed cleanly without modifying system PATH/registry.
- [x] `check_env.ps1` exits `0`, confirming `NVIDIA GeForce RTX 4070 Laptop GPU`, CUDA 12.8, PyTorch `2.7.1+cu128`, FFmpeg/ffprobe, and `C:\d2m_cache` writability (`645.39 GB` free).
- [x] `gsplat` CUDA forward + backward micro-test passes with finite gradients and `peak_vram_mb = 1.15 < 1,500 MB`.
- [x] `gsplat` opacity-reset bug audited and patched (`opacity_reset=patched`).
- [x] All 5 test layers (`L1`–`L5`) executed and passing (`29/29` pytest + comparator exit `0`).
- [x] All 3 real `.OSV` files probed; `osv_inventory.json` and `slice_spec.json` frozen.
- [x] `d2m.bench.compare` verified on `e6_reference.json` + mock `e10`/`e14`/VRAM regression tests.
- [x] 3-Tier Review Level complete; `M0_REPORT.md` written.

---

## 6. Handoff Notes for M1 (`osv-extract` — Standalone DJI Studio Bypass)

### Frozen Environment & Contracts
* **Venv Python:** `C:\d2m_cache\venv\Scripts\python.exe` (`Python 3.12.10`, `torch 2.7.1+cu128`, `gsplat 1.5.3` patched)
* **Cache Root:** `C:\d2m_cache` (`D2M_CACHE_DIR`, `645.39 GB` free)
* **OSV Inventory:** `C:\d2m_cache\osv_inventory.json`
* **Env Report:** `C:\d2m_cache\env_report.json`
* **Shared Test Slices:** `src/d2m/bench/fixtures/slice_spec.json` (`quick_15s`: `10–25 s`, `standard_30s`: `10–40 s` on `DJI_20261125163318_0005_D.OSV`)

### Critical Technical Notes for M1 Planning Agent
1. **Two `djmd` (`CAM meta`) streams (`[2, 3]`):** Inspect whether streams `2` and `3` are identical duplicates or per-lens metadata (front vs rear) before selecting/joining them.
2. **Inspect `camd` stream (`[6]`, `6` packets):** Check if this holds factory per-unit dual-fisheye lens calibration parameters (as in `OSVplat`) — huge win for M3!
3. **Skip macOS `._*` sidecar files** whenever scanning `data/` for `.OSV` inputs.
4. **Known schema:** Reuse field map from `../drone360-gaussian-splatting/src/drone360/telemetry.py` (`3.1.1`, `3.1.2`, `3.2.3.1`, `3.2.11.1`, `3.4.14.2.1-3`, `3.4.14.3.1-3`, `3.4.14.4.1-4`, `3.3.2.1.3.1-4`).
5. **Recommended Next Command:** Ask to **plan M1** (`docs/archive/milestones/M1_PLAN.md`) using `.agents/skills/milestone-planner/SKILL.md` and `.agents/skills/osv-ingestion-and-telemetry/SKILL.md`.
