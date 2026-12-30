# M0 Plan — Workspace, CUDA Environment & Benchmark Harness

> **Status:** Approved / Ready for Execution  
> **Depends On:** None (starting milestone)  
> **Skills Loaded:** `milestone-planner`, `foveated-cuda-and-benchmarking`  
> **Target VRAM Ceiling:** `< 1,500 MB` (hard project cap: `7,200 MB`)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/BASELINE_DIAGNOSIS.md`, `docs/archive/MILESTONE_PLAYBOOK.md`

### Verified Host Baseline (Ground Truth)
| Property | Verified Value |
|---|---|
| OS / Shell | Windows, **PowerShell 5.1** (no `&&`/`||`, no POSIX `grep`/`head`/`rm -rf`) |
| Workspace Path Hazard | `C:\Users\ohadb\Desktop\ALL\School\קורסים\מונחה עצמים\DroneToMap\DroneToMap(360MoreBetter)` — contains Hebrew characters (`קורסים\מונחה עצמים`) and parentheses |
| GPU | `NVIDIA GeForce RTX 4070 Laptop GPU`, **`8,188 MiB`** (~8 GB VRAM), driver **`621.47`** |
| Python (default) | `Python 3.12.10` (`C:\Users\ohadb\.pyenv\pyenv-win\shims\python.bat`) |
| Python (`py` launcher) | `Python 3.13 (64-bit)` |
| CUDA Toolkit (`nvcc`) | **CUDA v12.8** (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe`) |
| FFmpeg / ffprobe | `C:\ffmpeg\bin\ffmpeg.exe`, `C:\ffmpeg\bin\ffprobe.exe` |
| Node / npm | `C:\Program Files\nodejs\node.exe`, `C:\Program Files\nodejs\npm.ps1` |
| Git | `C:\Program Files\Git\cmd\git.exe` |
| Legacy `../drone360-gaussian-splatting/env` | **Does not exist (`False`)** — create a fresh ASCII-path venv |

### Verified `.OSV` Stream Layout (`../data/DJI_20261125163318_0005_D.OSV`)
Probed via `ffprobe` (`6,317,367,766 bytes`, `283.9837 s`, `8,511 frames @ 30000/1001 fps`):
* **Stream `0`:** `hevc` (`hvc1`), **`3840×3840`** raw square fisheye (`VideoHandler`, `8,511` frames)
* **Stream `1`:** `hevc` (`hvc1`), **`3840×3840`** raw square fisheye (`VideoHandler`, `8,511` frames)
* **Streams `2` & `3`:** `data` (`djmd`), `8,511` packets each (`CAM meta` — unencrypted protobuf telemetry)
* **Streams `4` & `5`:** `data` (`dbgi`), `8,511` packets each (`CAM dbgi`)
* **Stream `6`:** `data` (`camd`), `6` packets (`CAM camd` — candidate camera/lens calibration block to inspect in M1)
* **Stream `7`:** `mjpeg`, `960×540` thumbnail

### Inventory of All 3 Raw `.OSV` Flights (`../data/`)
| File | Size |
|---|---|
| `DJI_20261125163318_0005_D.OSV` | `6,024.7 MB` (~6.02 GB) |
| `DJI_20261125163926_0006_D.OSV` | `7,542.2 MB` (~7.54 GB) |
| `DJI_20261207143158_0008_D.OSV` | `8,585.2 MB` (~8.59 GB) |

---

## 1. Objective & Scope

* **In Scope:**
  * Clean `DroneToMap(360MoreBetter)` repository skeleton (`src/d2m/...`, `tests/...`, `scripts/...`, `pyproject.toml`, `.gitignore`).
  * ASCII-safe cache/venv/build routing (`D2M_CACHE_DIR`, default `C:\d2m_cache`; venv `C:\d2m_cache\venv`) and disk-space preflight helper.
  * Reproducible Windows CUDA 12.8 + PyTorch + `gsplat` + FFmpeg + `pytest` environment setup and automated verification (`scripts/setup_env.ps1`, `scripts/check_env.ps1`, `src/d2m/check_env.py`).
  * `gsplat` opacity-reset bug audit (`&` vs `and` precedence bug from `drone360`) and synthetic CUDA forward+backward micro-test.
  * Canonical `benchmark.json` Pydantic schema, `e6` reference baseline fixture (plus `e10`/`e14` regression warning references), and CLI delta comparator (`src/d2m/bench/compare.py`).
  * Automated `ffprobe` inventory across all 3 real `.OSV` files (`src/d2m/bench/probe_osv.py`) + locked deterministic 15 s / 30 s test-slice fixture (`slice_spec.json`).
  * Full **5-Layer Test Execution**, **3-Tier Review Level**, and **`docs/archive/milestones/M0_REPORT.md`** handoff report.
* **Out of Scope (deferred to later milestones):**
  * Raw `.OSV` dual-fisheye frame extraction, protobuf telemetry decoding, Gyro Veto, adaptive keyframing (**M1**).
  * `Depth Anything V2` inference and `(0,0) → (1,0)` parallax warping (**M2**).
  * IMU-seeded joint pose & dual-fisheye calibration solver (**M3**).
  * Temporal 3DGS training engine (**M4**), blindspot repair (**M5**), foveated renderer (**M6**).
  * FastAPI backend (**M7**) and React/TypeScript frontend (**M8**).

---

## 2. Interface Contracts & Artifacts

| Artifact / Interface | Producer | Consumer | Path / Env Var / Schema |
|---|---|---|---|
| `D2M_CACHE_DIR` | M0 (`config.py` / env) | M1–M9 | Default `C:\d2m_cache` (must be pure ASCII, writable) |
| `D2M_VENV_DIR` | M0 (`setup_env.ps1`) | M1–M9 | Default `C:\d2m_cache\venv` |
| `D2M_DATA_DIR` | M0 (`config.py` / env) | M1–M9 | Auto-resolves `../data` relative to `DroneToMap(360MoreBetter)` |
| `env_report.json` | M0 (`d2m.check_env`) | M0 gate / M7 health | `<D2M_CACHE_DIR>\env_report.json` (GPU, driver, CUDA, torch, `gsplat`, opacity-reset status, ffmpeg, free disk GB) |
| `benchmark.json` schema | M0 (`d2m.bench.schema`) | M1–M9, M7 API, M8 UI | Pydantic v2 `BenchmarkRecord` (rejects `NaN`/`Infinity`) |
| `e6_reference.json` | M0 fixture | M0–M9 comparator | `src/d2m/bench/fixtures/e6_reference.json` (`drone360` `e6` + `e10`/`e14` regression refs) |
| `osv_inventory.json` | M0 (`d2m.bench.probe_osv`) | M1, M9 | `<D2M_CACHE_DIR>\osv_inventory.json` (stream indices, codecs, frame counts, fps, duration, bytes for all 3 `.OSV` files) |
| `slice_spec.json` | M0 fixture | M1–M8 integration tests | `src/d2m/bench/fixtures/slice_spec.json` (deterministic 15 s and 30 s slice windows) |
| `M0_REPORT.md` | M0 closeout | M1 planning agent | `docs/archive/milestones/M0_REPORT.md` |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M0.P1 — Repository Skeleton, Packaging & Path/VRAM Core Utilities

#### Sub-Phase M0.P1.1 — Package Layout & Build Config
* **Agenda:**
  1. `[NEW]` `pyproject.toml` — package `d2m` (`src/` layout), `requires-python = ">=3.10,<3.13"`, core deps (`numpy`, `scipy`, `pydantic>=2.0`, `pillow`), optional extras (`dev`: `pytest`, `httpx`; `gpu`: note torch/gsplat installed via `setup_env.ps1`), `[tool.pytest.ini_options]` configuring `testpaths = ["tests"]` and markers (`unit`, `math`, `cuda`, `integration`).
  2. `[NEW]` `.gitignore` — ignore caches, `.ply`/`.d3sh`/`.spz`, `*.OSV`, `*.mp4`, `runs/`, `__pycache__/`, `.pytest_cache/`, `node_modules/`, `dist/`.
  3. `[NEW]` `src/d2m/__init__.py` — version constant (`__version__ = "0.1.0"`).
  4. `[NEW]` Stub subpackage `__init__.py` files under `src/d2m/{cli,osv,depth,pose,gs,blindspots,foveated,api,bench}/` and `tests/{unit,math,cuda,integration}/` (each with a concise 1-line module docstring identifying its owning milestone).
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 5 s`.
* **Verification Command:**
  ```powershell
  Get-ChildItem -Recurse -Path "src\d2m" -Filter "__init__.py" | Select-Object -ExpandProperty FullName
  ```

#### Sub-Phase M0.P1.2 — Config, ASCII Cache Safety, Disk Preflight & VRAM Helpers
* **Agenda:**
  1. `[NEW]` `src/d2m/config.py` — defines `D2MConfig` dataclass/model resolving:
     * `project_root` (parent of `src/d2m`)
     * `data_dir` (`os.getenv("D2M_DATA_DIR")` or `<project_root>/../data`)
     * `cache_dir` (`os.getenv("D2M_CACHE_DIR")` or `C:\d2m_cache`)
     * `is_ascii_path(path: Path) -> bool` helper (warns/raises clearly when native tool cache paths contain non-ASCII chars or spaces/parens if `strict=True`)
     * `check_free_disk_gb(path: Path, min_gb: float = 20.0) -> dict` using `shutil.disk_usage`
     * `ensure_cache_dirs()` creating `<cache_dir>/{tmp,extracted,depth,runs,reports}` safely.
  2. `[NEW]` `src/d2m/vram.py` — provides:
     * `HARD_VRAM_LIMIT_MB = 7200.0`
     * `vram_snapshot() -> dict` (safe on CPU-only machines: returns `cuda_available=False` rather than crashing)
     * `VRAMTracker` context manager calling `torch.cuda.reset_peak_memory_stats()` on enter and capturing `peak_allocated_mb`, `peak_reserved_mb`, `delta_allocated_mb`, plus optional `assert_under_budget(limit_mb=7200.0)`
     * `release_cuda_cache()` helper calling `gc.collect()` + `torch.cuda.empty_cache()`.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_config.py -v
  ```
  *(Note: run after `M0.P2.1` creates the venv, or briefly sanity-check syntax with host Python 3.12 first.)*

---

### Phase M0.P2 — Windows CUDA 12.8, PyTorch & `gsplat` Environment Setup

#### Sub-Phase M0.P2.1 — Reproducible ASCII-Path Venv & Dependency Script
* **Agenda:**
  1. `[NEW]` `scripts/setup_env.ps1`:
     * Accepts `-CacheDir` (default `C:\d2m_cache`), `-VenvDir` (default `C:\d2m_cache\venv`), `-PythonExe` (auto-discovers Python `3.10–3.12`, preferring `3.12.10` or `3.10` — **NOT** `3.13` unless verified `gsplat` wheel supports it!).
     * Verifies `-VenvDir` and `-CacheDir` are pure ASCII paths.
     * Creates venv without modifying system `PATH`, registry, or global packages; sets `TMP`/`TEMP`/`TORCH_EXTENSIONS_DIR`/`PIP_CACHE_DIR` inside `-CacheDir` for build safety.
     * Upgrades `pip`/`wheel`/`setuptools`.
     * Installs PyTorch with CUDA 12.8 (`cu128` index: `https://download.pytorch.org/whl/cu128`) and verifies `torch.cuda.is_available()`.
     * Installs `gsplat`: checks available prebuilt Windows wheel matching `(python_version, torch_version, cuda_version)` — e.g. `gsplat` / `gsplat-windows-builds` release compatible with `cu128`; **if no matching wheel exists for Python 3.12 + PyTorch cu128**, checks Python 3.10/3.11 or stops and escalates instead of silently compiling for 30 min or failing blindly.
     * Installs `numpy`, `scipy`, `pydantic>=2.0`, `pillow`, `pytest`, `pytest-cov`, and editable package `pip install -e .`.
     * Never writes secrets or modifies global environment variables.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `~3–10 min` first run (downloads PyTorch CUDA wheel).
* **Verification Command:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
  ```

#### Sub-Phase M0.P2.2 — `gsplat` Opacity-Reset Audit & CUDA Kernel Micro-Test
* **Agenda:**
  1. `[NEW]` `src/d2m/check_env.py`:
     * Probes: Python version, OS, `nvidia-smi` GPU name/VRAM/driver, CUDA version (`torch.version.cuda`, `nvcc --version`), `ffmpeg`/`ffprobe` availability & version, `D2M_CACHE_DIR` ASCII check + writability, free disk space GB (`>= 20 GB` warning threshold).
     * **Opacity-Reset Audit (`check_gsplat_opacity_reset()`):** inspects installed `gsplat` version and locates `strategy/default.py` (if present); scans for the legacy `drone360` bug pattern `self.reset_every == 0 & step > 0` (`&` binding tighter than `>`). Reports status as `ok`, `patched`, `bug_present`, or `not_applicable` (newer API refactor). If `bug_present`, fails check with explicit remediation instructions (never silently mutates packages without logging!).
     * **Synthetic CUDA Micro-Test (`run_gsplat_smoke_test()`):** creates `100` random 3D Gaussians (positions, quaternions, log-scales, opacities, SH0 colors) on `cuda:0`, runs `gsplat.rasterization` **forward pass**, computes simple L2 loss vs zeros, runs **backward pass**, asserts gradients are finite (no `NaN`/`Inf`), logs `peak_vram_mb`, asserts `< 1,500 MB`, and releases CUDA cache.
     * Writes machine-readable `--json <path>` (`env_report.json`) and prints concise human/agent-readable pass/fail table. Exits `0` only if all required checks pass.
* **VRAM / Runtime Budget:** `< 1,500 MB` peak VRAM, `< 15 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.check_env --json "C:\d2m_cache\env_report.json"
  ```

#### Sub-Phase M0.P2.3 — Wrapper Script `scripts/check_env.ps1`
* **Agenda:**
  1. `[NEW]` `scripts/check_env.ps1` — PowerShell 5.1 wrapper accepting `-VenvDir`, `-CacheDir`, `-JsonOut`, running `d2m.check_env` with `$LASTEXITCODE` propagation (exits non-zero on failure).
* **VRAM / Runtime Budget:** `< 1,500 MB` peak VRAM, `< 15 s`.
* **Verification Command:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1
  ```

---

### Phase M0.P3 — Benchmark Schema, `e6` Baseline Fixture & Comparator CLI

#### Sub-Phase M0.P3.1 — Pydantic `benchmark.json` Schema & Legacy Fixtures
* **Agenda:**
  1. `[NEW]` `src/d2m/bench/schema.py`:
     * Pydantic v2 models with strict finite-float validation (rejects `NaN`, `+Inf`, `-Inf` so JSON never breaks FastAPI/frontend):
       * `StageTimes(demux_s, depth_s, pose_s, opt_s, blindspots_s, export_s, total_s)`
       * `QualityMetrics(psnr_onpath_db, ssim_onpath, lpips_onpath, psnr_offpath_1_4m_db)`
       * `TrajectoryMetrics(path_closure_horiz_m, path_closure_vert_m, rot_consistency_deg, reproj_error_px)`
       * `RenderMetrics(fps_median, fps_p1, frame_time_ms_median, foveated_enabled, foveal_psnr_db)`
       * `BenchmarkRecord(schema_version="1.0", run_id, dataset, frame_count, slice_start_s, slice_end_s, stage_times, quality, trajectory, render, gaussian_count, export_size_mb, peak_vram_mb, notes)`
     * Helper functions: `load_benchmark(path)`, `save_benchmark(record, path)`.
  2. `[NEW]` `src/d2m/bench/fixtures/e6_reference.json` — verified `drone360` `e6` garage reference numbers:
     * `pose_s` / SfM range documented as `3720–3960 s` (62–66 min; store `3840.0` midpoint in `pose_s` with explicit note), `frame_count: 160` (1,280 crops), `psnr_onpath_db: 27.56`, `ssim_onpath: 0.909`, `lpips_onpath: 0.274`, `psnr_offpath_1_4m_db: 19.0`, `path_closure_horiz_m: 0.13`, `path_closure_vert_m: 0.03`.
     * Also include reference warning thresholds (`e10_psnr_onpath_db: 24.72`, `e10_closure_m: 1.90`, `e14_psnr_onpath_db: 24.09`, `e14_closure_m: 1.30`) in `src/d2m/bench/fixtures/legacy_warnings.json` so `compare.py` flags regressions toward failed legacy experiments!
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_benchmark_schema.py -v
  ```

#### Sub-Phase M0.P3.2 — CLI Delta Comparator (`d2m.bench.compare`)
* **Agenda:**
  1. `[NEW]` `src/d2m/bench/compare.py`:
     * CLI: `python -m d2m.bench.compare <candidate.json> [--baseline <path|e6>] [--json-out <path>] [--markdown]`
     * Computes: speedup factors (`total` & `pose`), `ΔPSNR` (on-path & off-path), `ΔSSIM`, `ΔLPIPS`, `Δclosure_m`, `vram_pass` (`peak_vram_mb < 7200.0`), and emits explicit warning flags if candidate approaches `e10` (`-2.84 dB` / `1.90 m` drift) or `e14` (`-3.47 dB` / `1.30 m` drift) regimes.
     * Supports comparing `e6_reference.json` against itself (identity sanity check: all deltas `0.0`, speedup `1.0×`).
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.compare src\d2m\bench\fixtures\e6_reference.json --baseline e6 --markdown
  ```

---

### Phase M0.P4 — Real `.OSV` Inventory Probe & Deterministic Test-Slice Spec

#### Sub-Phase M0.P4.1 — Automated `ffprobe` Inventory Tool
* **Agenda:**
  1. `[NEW]` `src/d2m/bench/probe_osv.py`:
     * CLI: `python -m d2m.bench.probe_osv --data-dir <dir> --out <osv_inventory.json>`
     * Runs `ffprobe -v error -print_format json -show_format -show_streams <file>` on every `*.OSV` file in `data_dir` (handles Unicode/Hebrew paths cleanly via `subprocess.run(..., encoding="utf-8", errors="replace")`).
     * Parses and classifies streams:
       * `video_fisheye_indices` (expects 2× `hevc` `3840×3840` streams)
       * `cam_meta_indices` (`codec_tag_string == "djmd"`, tag `handler_name == "CAM meta"`)
       * `cam_dbgi_indices` (`dbgi`)
       * `cam_camd_indices` (`camd` — note packet count for M1 calibration inspection!)
       * `thumbnail_indices` (`mjpeg`)
     * Asserts consistency across all `.OSV` files and flags anomalies (e.g., missing second fisheye stream or mismatched frame counts).
     * Writes `osv_inventory.json` and prints a concise markdown summary table.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 10 s` for all 3 files.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.probe_osv --data-dir "..\data" --out "C:\d2m_cache\osv_inventory.json"
  ```

#### Sub-Phase M0.P4.2 — Deterministic 15 s & 30 s Test-Slice Specification
* **Agenda:**
  1. `[NEW]` `src/d2m/bench/fixtures/slice_spec.json` — defines the exact shared integration slices consumed by M1–M8:
     * `quick_15s`: `DJI_20261125163318_0005_D.OSV`, `start_s = 10.0`, `end_s = 25.0` (skips initial takeoff/setup seconds; ~450 raw frames @ 29.97 fps)
     * `standard_30s`: `DJI_20261125163318_0005_D.OSV`, `start_s = 10.0`, `end_s = 40.0` (~900 raw frames @ 29.97 fps)
     * *(Confirm duration > 40 s for `0005_D.OSV` — already verified `283.98 s`!)*
     * Document exact rationale: fast enough for rapid iteration on RTX 4070 while long enough to include real drone translation, rotation, and parallax.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_probe_osv.py -v
  ```

---

### Phase M0.P5 — Review Level, Full 5-Layer Verification & Closeout

#### Sub-Phase M0.P5.1 — Execute Full 5-Layer Test Suite
* **Agenda:** Run all commands listed in Section 4 (`L1`–`L5`) and capture exact console summaries and `peak_vram_mb`.

#### Sub-Phase M0.P5.2 — Complete 3-Tier Review Level
* **Agenda:** Execute every checklist item in Section 5 below before drafting the report.

#### Sub-Phase M0.P5.3 — Author `docs/archive/milestones/M0_REPORT.md`
* **Agenda:** Write `docs/archive/milestones/M0_REPORT.md` using `docs/archive/MILESTONE_PLAYBOOK.md` Template B with:
  * Exact `env_report.json` values (GPU, driver, Python, PyTorch, CUDA, `gsplat` version + opacity-reset status, FFmpeg version, free disk GB).
  * Complete stream table for **all 3 `.OSV` files** from `osv_inventory.json`.
  * Actual L1–L5 test results + `peak_vram_mb`.
  * Frozen contract paths and explicit first-step handoff instructions for **M1 (`osv-extract`)** — specifically highlighting stream `6` (`camd`, 6 packets) and duplicate `djmd` streams (`2` & `3`) for M1 investigation!

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit** | `pytest tests/unit/ -m unit -v` (`test_config.py`, `test_benchmark_schema.py`, `test_compare.py`, `test_probe_osv.py`) | ASCII path checker, disk preflight helper, `BenchmarkRecord` rejects `NaN`/`Inf`, comparator math & `e10`/`e14` warning flags, `ffprobe` JSON parser on mocked fixture | **100% pass**, runs CPU-only in `< 5 s` |
| **L2 — Math / Geom** | `pytest tests/math/test_rotation_conventions.py -v` | Downstream convention smoke test: right-handed NEU→ENU permutation/rotation matrix (`det(R) == +1`, no axis mirror) and unit quaternion norm helper | Error `< 1e-6` |
| **L3 — CUDA & VRAM** | `pytest tests/cuda/test_gsplat_smoke.py -m cuda -v` + `scripts\check_env.ps1` | `RTX 4070` detected, `gsplat` forward+backward finite gradients, opacity-reset bug absent/patched, VRAM released after test | Exit `0`, **`peak_vram_mb < 1,500 MB`** |
| **L4 — Real `.OSV` Integration** | `pytest tests/integration/test_osv_probe_real.py -m integration -v` | Runs `probe_osv` against all **3 real `.OSV` files** in `../data/` (`6.02–8.59 GB`); verifies dual `3840×3840` HEVC + `djmd` `CAM meta` + `camd` present & consistent | All 3 files parsed cleanly; `osv_inventory.json` saved |
| **L5 — Baseline Regression** | `python -m d2m.bench.compare src\d2m\bench\fixtures\e6_reference.json --baseline e6 --markdown` | Verifies comparator handles the `e6` reference cleanly (deltas `0.0`, speedup `1.0×`), plus synthetic `e10`/`e14`-like record triggers expected regression warnings | Exit `0`, warnings fire on bad pose/PSNR mock |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

Before `M0` can be marked `PASS`, complete all three review tiers in order:

### Tier 1 — Automated Gate Check
All four commands must return exit code **`0`** with no skipped required checks:
1. `powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1`
2. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v`
3. `& "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.probe_osv --data-dir "..\data" --out "C:\d2m_cache\osv_inventory.json"`
4. `& "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.bench.compare src\d2m\bench\fixtures\e6_reference.json --baseline e6 --markdown`

### Tier 2 — Agent Self-Review & Architectural Audit Checklist
- [ ] **No legacy creep:** Zero references to DJI Studio export, 8-crop pinhole splitting, or COLMAP incremental SfM inside `src/d2m/`.
- [ ] **No `.DAT` decryption:** No code attempts to open or decrypt `*.enc` flight logs.
- [ ] **Path safety:** Zero hardcoded Hebrew workspace paths in scripts/code; all caches/venv/temp files default to `C:\d2m_cache` (`D2M_CACHE_DIR`).
- [ ] **PowerShell 5.1 compliance:** Every `.ps1` script uses `;` and `$LASTEXITCODE` checks (no `&&`/`||`, no POSIX commands).
- [ ] **VRAM discipline:** `src/d2m/vram.py` enforces `HARD_VRAM_LIMIT_MB = 7200.0` and fails safe on CPU-only machines.
- [ ] **JSON hygiene:** `benchmark.json` schema strictly forbids `NaN`/`Infinity`.
- [ ] **Opacity-reset guard:** `gsplat` version & `strategy/default.py` audit result explicitly logged in `env_report.json` and `M0_REPORT.md`.
- [ ] **Evidence integrity:** Every metric in `M0_REPORT.md` is copied directly from real executed tool outputs (zero fabricated/estimated numbers).

### Tier 3 — Human / Lead Approval Gate (Before Starting M1)
Present `docs/archive/milestones/M0_REPORT.md` to the user and confirm:
1. Exact Python / PyTorch / CUDA / `gsplat` versions installed inside `C:\d2m_cache\venv`.
2. Stream layout discovered across all 3 `.OSV` files (highlighting any differences between `0005`, `0006`, and `0008`).
3. Free disk space on `C:\` is acceptable before M1 extracts keyframes.
4. Explicit green light to plan **M1 (`osv-extract` — Standalone DJI Studio Bypass)**.

---

## 6. Agent Execution Instructions (How to Execute M0 Best)

1. **Execute strictly in phase order:** `M0.P1 → M0.P2 → M0.P3 → M0.P4 → M0.P5`. Do not jump to M1 code even if you see easy protobuf helpers.
2. **Use `update_steps` / `update_focus`** to track Sub-Phases visibly, and run each Sub-Phase's verification command before advancing.
3. **Shell rules (Windows PowerShell 5.1):**
   * Never use `&&` or `||`; chain with `;` and check `$LASTEXITCODE`.
   * Quote every path containing spaces, parentheses, or Hebrew characters (`"..\data\DJI_20261125163318_0005_D.OSV"`).
   * Always pass `-ExecutionPolicy Bypass` when running `.ps1` scripts.
4. **Python / `gsplat` wheel rule:**
   * Check prebuilt Windows `gsplat` wheel compatibility **before** running a slow install. Do **not** blindly use Python 3.13 (`py` default) unless a wheel explicitly supports it; prefer Python `3.12.10` (installed) or `3.10`/`3.11` if required by the wheel.
   * Keep `TMP`, `TEMP`, `TORCH_EXTENSIONS_DIR`, and `PIP_CACHE_DIR` inside `C:\d2m_cache`.
5. **Non-destructive rule:** Do **not** modify anything inside `../drone360-gaussian-splatting/` or `../data/`. Treat both strictly as read-only ground truth.
6. **Zero-fabrication rule:** Never guess version numbers, free disk space, test counts, or `peak_vram_mb`. Run the tool, read the output, record the exact value.
7. **2-failure escalation rule:** If the same installation/verification step (e.g., `gsplat` wheel resolution or CUDA smoke test) fails **twice**, **STOP**, document the exact error message, and hand back / ask the user rather than trying random workarounds.

---

## 7. Exit Gates (Pass / Fail Checklist)

- [ ] Clean package skeleton exists under `DroneToMap(360MoreBetter)/src/d2m/`, `tests/`, `scripts/`, `pyproject.toml`, `.gitignore`.
- [ ] ASCII venv (`C:\d2m_cache\venv`) exists and installs cleanly without modifying system PATH/registry.
- [ ] `check_env` exits `0`, confirming `NVIDIA GeForce RTX 4070 Laptop GPU`, CUDA 12.8, PyTorch CUDA, FFmpeg/ffprobe, and `D2M_CACHE_DIR` writability.
- [ ] `gsplat` CUDA forward + backward micro-test passes with finite gradients and **`peak_vram_mb < 1,500 MB`**.
- [ ] `gsplat` opacity-reset bug audit result logged (`ok`, `patched`, or `not_applicable` — never silently ignored `bug_present`).
- [ ] All 5 test layers (`L1`–`L5`) executed and passing.
- [ ] All 3 real `.OSV` files (`0005`, `0006`, `0008`) probed; `osv_inventory.json` and `slice_spec.json` frozen.
- [ ] `d2m.bench.compare` verified on `e6_reference.json` + mock regression check.
- [ ] 3-Tier Review Level completed; `docs/archive/milestones/M0_REPORT.md` written with full handoff notes for M1.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| No prebuilt Windows `gsplat` wheel exists for Python `3.12` + PyTorch `cu128` | **Stop and re-plan:** verify compatible Python `3.10`/`3.11` or `cu124`/`cu126` wheel matrix (or `gsplat-windows-builds` release) before compiling from source. |
| `nvcc` / MSVC Build Tools mismatch blocks CUDA extension compilation | **Stop and re-plan:** switch to a verified prebuilt wheel matching the installed PyTorch + CUDA ABI. |
| One of `0006_D.OSV` or `0008_D.OSV` has a different stream layout than `0005_D.OSV` | **Document carefully** in `osv_inventory.json` & `M0_REPORT.md`; update M1 spec to handle variable stream indices dynamically. |
| Free disk space on `C:\` is `< 25 GB` | **Stop and alert user:** recommend setting `D2M_CACHE_DIR` to a drive with more free space (remember 3 raw `.OSV` files total `~22 GB`). |
| Hebrew characters or parentheses break `editable` install or `pytest` discovery | **Stop and check:** run `pytest` with `PYTHONPATH` or configure ASCII cache/temp cleanly; escalate if still failing after 2 tries. |
