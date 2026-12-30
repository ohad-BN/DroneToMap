# M1 Plan — Standalone DJI Studio Bypass Program (`osv-extract`)

> **Status:** Approved / Ready for Execution  
> **Depends On:** M0 (`docs/archive/milestones/M0_REPORT.md` status: **PASS**)  
> **Skills Loaded:** `milestone-planner`, `osv-ingestion-and-telemetry`  
> **Target VRAM Ceiling:** `~0 MB` (CPU / FFmpeg streaming; hard project cap: `7,200 MB`)  
> **Target Docs:** `docs/archive/PROJECT_BRIEF.md`, `docs/archive/ROADMAP.md`, `docs/archive/BASELINE_DIAGNOSIS.md`, `docs/archive/MILESTONE_PLAYBOOK.md`, `docs/archive/milestones/M0_REPORT.md`

### Verified Handoff Inputs from M0
* **Venv Python:** `C:\d2m_cache\venv\Scripts\python.exe` (`Python 3.12.10`, `torch 2.7.1+cu128`, `gsplat 1.5.3` patched)
* **Cache Root:** `C:\d2m_cache` (`D2M_CACHE_DIR`, `645.39 GB` free)
* **OSV Inventory (`C:\d2m_cache\osv_inventory.json`):** `consistent_layout = True` across all 3 real files:
  * `DJI_20261125163318_0005_D.OSV` (`6,024.71 MB`, `283.9837 s`) — Fisheye `[0, 1]`, `djmd` `[2, 3]`, `dbgi` `[4, 5]`, `camd` `[6]`, `mjpeg` `[7]`
  * `DJI_20261125163926_0006_D.OSV` (`7,542.24 MB`, `356.723 s`) — identical stream layout
  * `DJI_20261207143158_0008_D.OSV` (`8,585.24 MB`, `405.6052 s`) — identical stream layout
* **Locked Test Slices (`src/d2m/bench/fixtures/slice_spec.json`):**
  * `quick_15s`: `DJI_20261125163318_0005_D.OSV`, `start_s=10.0`, `end_s=25.0` (~450 raw frames @ `29.97 fps`)
  * `standard_30s`: `DJI_20261125163318_0005_D.OSV`, `start_s=10.0`, `end_s=40.0` (~899 raw frames @ `29.97 fps`)
* **Legacy Reference Parser (`../drone360-gaussian-splatting/src/drone360/telemetry.py`):**
  * Uses `ffmpeg -map 0:<idx> -c copy -f data` + `ffprobe -show_entries packet=size` to split protobuf packets cleanly.
  * **Important legacy bug/gap to fix in M1:** Legacy parser used `first.setdefault(p, v)`, which **dropped all repeated high-rate IMU quaternions** in `3.3.2.1.3.1-4`! M1 must collect **every** sample per frame (~134 quaternions/frame ≈ 4 kHz).

---

## 1. Objective & Scope

Build a **small, fast, standalone program (`osv-extract` CLI + `d2m.osv` Python library)** that **completely bypasses DJI Studio**:
1. Reads raw DJI `.OSV` files directly (single or multi-part flight sequences).
2. Demuxes **front (`0`) and rear (`1`) raw `3840×3840` HEVC fisheye streams** without stitching or DJI Studio export.
3. Decodes the unencrypted **`djmd` (`CAM meta`) protobuf telemetry** including **all ~134 high-rate camera orientation quaternions per frame (~4 kHz IMU)**.
4. Investigates and documents the two open M0 stream questions:
   * Are `djmd` streams `[2]` and `[3]` identical copies or per-lens metadata?
   * Does `camd` stream `[6]` (`6` packets) contain factory per-unit dual-fisheye lens calibration data?
5. Converts telemetry coordinates safely from **NEU → right-handed ENU** (`det(R) == +1`, no height mirroring) and flags **indoor height drift** (`1.3–1.4 m` downward step hazard).
6. Applies **Gyro Veto** (rejecting motion-blurred frames using ~4 kHz angular velocity $\omega$) and **adaptive baseline/angle keyframing** (instead of blind fixed `--every S`).
7. Outputs a frozen, Pydantic-validated **`manifest.json`**, `telemetry.csv`, `imu_highrate.npz`, raw `front/` + `rear/` keyframes, diagnostic plots, and `inspection_report.md`.

### Out of Scope (deferred to later milestones)
* Monocular depth inference (`Depth Anything V2`) & `(0,0) → (1,0)` warping (**M2**).
* Joint pose refinement & dual-fisheye extrinsic optimization (**M3**).
* 3DGS training / rendering (**M4–M6**).
* FastAPI backend (**M7**) and React frontend (**M8**).
* Attempting to decrypt `.DAT` / `*.enc` flight logs (**explicitly forbidden**).

---

## 2. Interface Contracts & Artifacts

| Artifact / CLI | Producer | Consumer | Path / Schema |
|---|---|---|---|
| `osv-extract inspect <input.OSV>` | M1 CLI | Users, M7 `/api/osv/inspect` | Prints & optionally writes JSON summary (streams, fps, duration, GPS flag, IMU rate, `camd` summary, height-drift notice) |
| `osv-extract extract <input.OSV...> --out <dir> [opts]` | M1 CLI | M2, M3, M4, M7 worker | Writes all artifacts below; supports multi-file `.OSV` sequence joining |
| `<out>/front/frame_XXXXXX.jpg\|png` | M1 demux | M2, M3, M4 | Raw unstitched front fisheye keyframes (default high-quality JPG or lossless PNG) |
| `<out>/rear/frame_XXXXXX.jpg\|png` | M1 demux | M2, M3, M4 | Raw unstitched rear fisheye keyframes |
| `<out>/telemetry.csv` | M1 parser | M2, M3, M8 charts | Per-frame `frame, t_us, t_s, iso, alt_abs, east_m, north_m, up_m, vel_e, vel_n, vel_u, att_w, att_x, att_y, att_z, omega_max_deg_s, omega_mean_deg_s, gps_present, vetoed, keyframe_selected` |
| `<out>/imu_highrate.npz` | M1 parser | M3 IMU pre-integration | `frame_idx [N]`, `t_us [M]`, `quats_wxyz [M, 4]`, `omega_rad_s [M, 3]`, `samples_per_frame [N]`, `est_rate_hz` |
| `<out>/camd_probe.json` | M1 `camd` inspector | M3 calibration | Raw packet sizes, printable/protobuf/text structure findings from stream `6` (never guesses unverified numbers) |
| `<out>/manifest.json` | M1 manifest | **M2, M3, M4, M7, M8** | **Frozen Pydantic v2 `OSVManifest`** (source files, ENU metadata, height-drift warning, stream indices, camera calibration block if verified, per-keyframe front/rear paths + poses + gyro score + veto/selected flags) |
| `<out>/inspection_report.md` & `<out>/plots/*.png` | M1 report | Users, M8 diagnostics | Path XY plot, vertical height profile, angular velocity $\omega$ histogram with Gyro Veto threshold line |

---

## 3. Phases, Sub-Phases & Execution Agenda

### Phase M1.P1 — Stream Deep-Dive (`djmd` `[2,3]` & `camd` `[6]`) + Data Schemas

#### Sub-Phase M1.P1.1 — Inspect Duplicate `djmd` Streams & `camd` Calibration Track
* **Agenda:**
  1. `[NEW]` `src/d2m/osv/inspect_tracks.py` — small read-only diagnostic script that extracts packets from:
     * `djmd` stream `2` vs stream `3` on `0005_D.OSV` (first 30 packets): compares byte hashes & decoded field keys to determine whether `[2]` and `[3]` are identical duplicates or front/rear camera metadata.
     * `camd` stream `6` (`6` packets): saves packet sizes, hex preview, printable ASCII check, and attempts schema-less protobuf walking — documents whether factory dual-fisheye lens intrinsics/extrinsics appear here.
  2. Write findings JSON to `C:\d2m_cache\tmp\m1_track_probe.json` and embed exact findings into `M1_REPORT.md` (and `src/d2m/osv/metadata.py` docstring).
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 10 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m d2m.osv.inspect_tracks "..\data\DJI_20261125163318_0005_D.OSV" --out "C:\d2m_cache\tmp\m1_track_probe.json"
  ```

#### Sub-Phase M1.P1.2 — Frozen Pydantic `OSVManifest` Schema
* **Agenda:**
  1. `[NEW]` `src/d2m/osv/schema.py` — Pydantic v2 models with strict finite-float validation (`allow_nan=False` serialization):
     * `SourceFileInfo`, `StreamMap`, `CoordinateFrameMeta` (`"ENU"`, right-handed, `neu_to_enu_applied=True`), `HeightDriftNotice`, `CameraCalibrationInfo` (nullable fields when unverified), `KeyframeEntry` (`frame_idx`, `t_us`, `t_s`, `front_path`, `rear_path`, `enu_pos_m`, `att_wxyz`, `iso`, `omega_max_deg_s`, `omega_mean_deg_s`, `vetoed`, `veto_reason`, `selected`), `OSVManifest` (`schema_version="1.0"`).
  2. Add `load_manifest(path)` and `save_manifest(manifest, path)` helpers.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_osv_schema.py -v
  ```

---

### Phase M1.P2 — Schema-Less Protobuf Parser, High-Rate ~4 kHz IMU & NEU→ENU

#### Sub-Phase M1.P2.1 — Full-Fidelity Protobuf Decoder (`djmd`)
* **Agenda:**
  1. `[NEW]` `src/d2m/osv/protobuf_reader.py` — clean, standalone schema-less protobuf varint + wire-type (`0`, `1`, `2`, `5`) walker with depth guard (`depth < 8`) and corruption safety.
  2. `[NEW]` `src/d2m/osv/telemetry.py`:
     * Dynamically locates `djmd` (`CAM meta`) stream index (reusing `d2m.bench.probe_osv.probe_osv_file`; selects primary stream based on M1.P1.1 finding).
     * Extracts raw packet stream via `ffmpeg -map 0:<idx> -c copy -f data` + exact packet boundaries via `ffprobe -show_entries packet=size`.
     * Decodes **scalar per-frame fields**: `3.1.1` (frame), `3.1.2` (`t_us`), `3.2.3.1` (ISO), `3.2.11.1` (`alt_abs`), `3.4.14.2.1-3` (local pos), `3.4.14.3.1-3` (velocity), `3.4.14.4.1-4` (aircraft attitude quat `w,x,y,z`).
     * Decodes **ALL repeated high-rate camera orientation quaternions per frame** from `3.3.2.1.3.1-4` (grouped cleanly in groups of 4: `(w, x, y, z)` per sample, NOT just the first sample!). Handles schema variants gracefully (logs `0` samples instead of crashing if absent).
     * Normalizes all quaternions and records norm error diagnostics.
     * Supports **multi-file `.OSV` joining** (`extract_telemetry_multi`) matching continuous timeline & frame numbering (like legacy `telemetry.py`).
     * Cleans up temporary `cam_meta.bin` immediately after parsing.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 15 s` per 6 GB `.OSV`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_osv_telemetry.py -v
  ```

#### Sub-Phase M1.P2.2 — NEU → Right-Handed ENU Conversion & Height-Drift Diagnostics
* **Agenda:**
  1. `[NEW]` `src/d2m/osv/coords.py`:
     * Explicit `neu_to_enu_vec(x_north, y_east, z_neg_alt) -> (east, north, up)` mapping (`east = y_east`, `north = x_north`, `up = -z_neg_alt` — matching `drone360/telemetry.py` line `z = -altitude`).
     * Explicit `check_right_handed(basis_3x3)` verifying `det == +1.0`.
     * `detect_height_drift(t_s, up_m, east_m, north_m)` returning a `HeightDriftNotice` (horizontal start→end distance, vertical start→end closure, max discrete step velocity, `likely_indoor_drift: bool`).
     * `compute_angular_velocity(quats_wxyz, dt_s) -> (omega_rad_s, omega_deg_s_norm)` using quaternion delta $q_{\Delta} = q_{k+1} \otimes q_k^{-1}$ with shortest-arc hemisphere sign enforcement (`w >= 0`!).
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 2 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\math\test_osv_coords_and_imu.py -v
  ```

---

### Phase M1.P3 — Gyro Veto Blur Rejection & Adaptive Keyframe Selector

#### Sub-Phase M1.P3.1 — Gyro Veto Scorer
* **Agenda:**
  1. `[NEW]` `src/d2m/osv/keyframing.py`:
     * Computes per-frame angular velocity stats (`omega_max_deg_s`, `omega_mean_deg_s`, `omega_p95_deg_s`) from high-rate IMU samples (`imu_highrate.npz`).
     * Marks `vetoed = True` (`veto_reason = "gyro_blur"`) when `omega_p95_deg_s > gyro_thresh_deg_s` (configurable default, e.g. `120.0 deg/s` — tuned & reported empirically on the real 30 s slice!).
     * Never silently drops 100% of frames: adds safety cap / warning if veto rate exceeds `50%`.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 1 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_keyframing.py -k gyro -v
  ```

#### Sub-Phase M1.P3.2 — Adaptive Baseline / Angle Keyframe Selector
* **Agenda:**
  1. Extend `src/d2m/osv/keyframing.py` with `select_keyframes(...)`:
     * Always selects the first non-vetoed frame inside `[start_s, end_s]`.
     * Selects the next non-vetoed frame once **either**:
       * Horizontal/3D displacement from last keyframe `>= min_baseline_m` (default `0.5 m`), **OR**
       * Relative rotation angle from last keyframe `>= min_angle_deg` (default `15.0 deg`), **OR**
       * Elapsed time `>= max_gap_s` (default `2.0 s`, safety fallback when stationary or indoors with weak position signal).
     * Records exact `selected` indices and emits summary stats (`raw_frames`, `vetoed_count`, `veto_pct`, `selected_keyframes`, `effective_fps`).
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 1 s`.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_keyframing.py -v
  ```

---

### Phase M1.P4 — Direct Dual-Fisheye HEVC Demuxer (No Stitching!)

#### Sub-Phase M1.P4.1 — FFmpeg Dual-Stream Selective Keyframe Extractor
* **Agenda:**
  1. `[NEW]` `src/d2m/osv/demux.py`:
     * Accepts input `.OSV` path(s), `stream_idx_front`, `stream_idx_rear`, `[start_s, end_s]`, list of selected frame indices, `image_format` (`jpg` qscale 2 or lossless `png`), optional `scale` (e.g., `1920` for fast tests or `None` for native `3840×3840`).
     * Extracts **only selected keyframes** directly to `<out>/front/frame_XXXXXX.<ext>` and `<out>/rear/frame_XXXXXX.<ext>` using FFmpeg `select` filter (or sequential stream decode for exact frame-index sync — **prefer exact frame-index `select='eq(n,i)+...'` or chunked decode** so frame indices match `djmd` telemetry 1:1 with zero seek drift!).
     * Handles macOS `._*` sidecars safely (skips them with warning) and verifies output disk space (`check_free_disk_gb`) before extracting.
     * Supports Windows Unicode/Hebrew input paths cleanly (never builds unquoted shell strings; uses `subprocess.run(list_of_args)`).
     * Never writes stitched equirectangular frames.
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 30–60 s` for a 30 s slice (exact time logged into `benchmark.json`).
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\python.exe" -m pytest tests\unit\test_demux.py -v
  ```

---

### Phase M1.P5 — Standalone `osv-extract` CLI, Plots, Inspection Report & Integration

#### Sub-Phase M1.P5.1 — CLI Entrypoint (`osv-extract`) & `pyproject.toml` Script Hook
* **Agenda:**
  1. `[MODIFY]` `pyproject.toml` — add `[project.scripts]`:
     `osv-extract = "d2m.cli.osv_extract:main"`
     and add `matplotlib` (optional or core for diagnostic plots — note check if already needed or use lightweight `matplotlib`).
  2. `[NEW]` `src/d2m/cli/osv_extract.py`:
     * `osv-extract inspect <input.OSV...> [--json-out <path>]`
     * `osv-extract extract <input.OSV...> --out <dir> [--start S --end S] [--gyro-thresh DEG_S] [--min-baseline M --min-angle DEG --max-gap S] [--format jpg|png] [--resize PX] [--no-plots]`
     * Writes `manifest.json`, `telemetry.csv`, `imu_highrate.npz`, `front/`, `rear/`, `inspection_report.md`, and optional `plots/{path_xy,height_profile,gyro_histogram}.png`.
     * Prints concise summary with wall time (`demux_s`) and peak VRAM (`0.0 MB`).
  3. Re-run editable install (`pip install --no-build-isolation --no-deps -e .`) inside `C:\d2m_cache\venv` so `C:\d2m_cache\venv\Scripts\osv-extract.exe` works standalone!
* **VRAM / Runtime Budget:** `0 MB` VRAM.
* **Verification Command:**
  ```powershell
  & "C:\d2m_cache\venv\Scripts\osv-extract.exe" inspect "..\data\DJI_20261125163318_0005_D.OSV"
  ```

#### Sub-Phase M1.P5.2 — Diagnostic Plots & `inspection_report.md` Generator
* **Agenda:**
  1. `[NEW]` `src/d2m/osv/report.py` — generates `inspection_report.md` + 3 clean PNG diagnostic plots (using `matplotlib` Agg backend; skips gracefully if `--no-plots` passed).
* **VRAM / Runtime Budget:** `0 MB` VRAM, `< 3 s`.

---

### Phase M1.P6 — Review Level, Full 5-Layer Verification & M2 Handoff Closeout

#### Sub-Phase M1.P6.1 — Execute Full 5-Layer Test Suite
* Run all L1–L5 checks defined in Section 4 (including `osv-extract extract` on `standard_30s` slice `10.0–40.0 s` of `DJI_20261125163318_0005_D.OSV` AND comparison against legacy `../drone360-gaussian-splatting/src/drone360/telemetry.py`!).

#### Sub-Phase M1.P6.2 — Complete 3-Tier Review Level
* Audit every item in Section 5 below (including visual sanity check of extracted raw front & rear fisheye frames to prove zero stitching!).

#### Sub-Phase M1.P6.3 — Author `docs/archive/milestones/M1_REPORT.md`
* Use `docs/archive/MILESTONE_PLAYBOOK.md` Template B with exact measured numbers: `djmd` `[2]` vs `[3]` verdict, `camd` `[6]` verdict, observed IMU sample rate `[Hz]`, Gyro Veto counts, extracted keyframe counts, wall time, sync accuracy vs legacy `telemetry.py`, and frozen `manifest.json` path for **M2**.

---

## 4. 5-Layer Testing Strategy

| Layer | Test File / Command | What It Verifies | Pass Requirement |
|---|---|---|---|
| **L1 — Unit** | `pytest tests/unit/ -m unit -v` (`test_osv_schema.py`, `test_osv_telemetry.py`, `test_keyframing.py`, `test_demux.py`) | Protobuf varint/repeated-field walker, `OSVManifest` strict finite JSON, Gyro Veto & safety cap, adaptive keyframing triggers, FFmpeg command builder (ASCII/Unicode-safe, skips `._*`) | **100% pass** (plus all 29 M0 tests remain green!) |
| **L2 — Math / Geom** | `pytest tests/math/test_osv_coords_and_imu.py -v` | NEU→ENU `det(R)==+1`, no axis mirroring, quaternion shortest-arc angular velocity (`q` vs `-q` yields identical `ω`), constant-rate synthetic rotation recovers exact `deg/s` | Error `< 1e-4 deg/s`, `|‖q‖ - 1| < 1e-5` |
| **L3 — CUDA & VRAM** | `VRAMTracker` around `osv-extract` + `tests/cuda/` regression | Confirms M1 uses `~0 MB` VRAM (pure CPU/FFmpeg), leaves GPU completely free for M2; M0 CUDA smoke still passes | `peak_vram_mb < 1,500 MB` (M1 itself `~0 MB`) |
| **L4 — Real `.OSV` Integration** | `osv-extract extract "..\data\DJI_20261125163318_0005_D.OSV" --out "C:\d2m_cache\extracted\m1_slice_30s" --start 10 --end 40` + `tests/integration/test_osv_extract_real.py` | End-to-end extraction on locked `standard_30s` slice: matching `front/` & `rear/` keyframe counts, valid `3840×3840` raw fisheye (or resized), `imu_highrate.npz` populated, `manifest.json` validates, timestamp delta `~33.37 ms` | Exit `0`, zero DJI Studio involvement, `|sync_err| < 1 frame` |
| **L5 — Baseline Regression** | Compare M1 `telemetry.csv` ENU positions vs legacy `drone360/telemetry.py` on `0005_D.OSV` + record `demux_s` in `benchmark.json` | Horizontal positions match legacy parser within float tolerance; M1 **adds** high-rate ~4 kHz IMU quats + Gyro Veto + dual-fisheye output | Max horiz pos diff `< 1e-3 m` |

---

## 5. Review Level (Mandatory End-of-Milestone Audit Gate)

### Tier 1 — Automated Gate Check
All must exit **`0`**:
1. `& "C:\d2m_cache\venv\Scripts\osv-extract.exe" inspect "..\data\DJI_20261125163318_0005_D.OSV"`
2. `& "C:\d2m_cache\venv\Scripts\osv-extract.exe" extract "..\data\DJI_20261125163318_0005_D.OSV" --out "C:\d2m_cache\extracted\m1_slice_30s" --start 10 --end 40`
3. `& "C:\d2m_cache\venv\Scripts\python.exe" -m pytest -v` (all M0 + M1 tests green)
4. `scripts\check_env.ps1` (still `OVERALL : PASS`)

### Tier 2 — Agent Self-Review & Architectural Audit Checklist
- [ ] **Zero DJI Studio dependency:** Entire extraction runs directly on raw `.OSV`.
- [ ] **Zero `.DAT` / `*.enc` access:** Only reads unencrypted `.OSV` `djmd`/`camd`/video streams.
- [ ] **No 8-crop pinhole splitting or equirectangular stitching:** Extracted `front/` and `rear/` images are native raw square fisheye.
- [ ] **High-rate IMU preserved:** Verified `imu_highrate.npz` captures **all** repeated `3.3.2.1.3.1-4` quaternions per frame (not just 1st sample like legacy `telemetry.py`!).
- [ ] **ENU right-handedness & height drift:** Verified `det == +1` and `HeightDriftNotice` populated cleanly.
- [ ] **macOS `._*` sidecar safety:** Skipped safely in multi-file/dir inputs.
- [ ] **Memory safety:** Peak RAM stays bounded; temp `cam_meta.bin` cleaned up; extracted outputs live in `C:\d2m_cache\extracted\`.
- [ ] **Honest reporting:** Every metric & `camd`/`djmd` finding in `M1_REPORT.md` comes directly from real tool output.

### Tier 3 — Human / Lead Approval Gate (Before Starting M2)
Present `docs/archive/milestones/M1_REPORT.md` + sample `front/` & `rear/` extracted frames + diagnostic plots to the user and confirm:
1. Findings for `djmd` streams `[2]` vs `[3]` and `camd` stream `[6]` (especially whether factory calibration data was found!).
2. Observed high-rate IMU frequency `[Hz]` and Gyro Veto threshold/rejection rate on `standard_30s`.
3. Extracted `front/` & `rear/` frames look crisp, unstitched, and properly synced.
4. Explicit green light to plan **M2 (`Depth Anything V2` `fp16` + `(0,0) → (1,0)` Parallax Warping Engine)**.

---

## 6. Agent Execution Instructions (How to Execute M1 Best)

1. **Execute strictly in phase order:** `M1.P1 → M1.P2 → M1.P3 → M1.P4 → M1.P5 → M1.P6`. Do not start M2 depth/warping code inside M1.
2. **Always use the M0 venv:** `& "C:\d2m_cache\venv\Scripts\python.exe"` (never accidentally mix host Python 3.12 or 3.13).
3. **PowerShell 5.1 rules:** Use `;` and check `$LASTEXITCODE` (no `&&`/`||`); quote paths containing spaces/parens/Hebrew chars.
4. **Never write raw extracted frames into the workspace folder!** Default test outputs to `C:\d2m_cache\extracted\...` (ASCII path, `645 GB` free).
5. **Read-only rule:** Never modify `../drone360-gaussian-splatting/` or `../data/`.
6. **Exact frame sync rule:** Use frame-index selection (`eq(n, ...)`) rather than approximate `-ss` seeking alone when pairing HEVC frames with `djmd` telemetry packets — verify frame indices align 1:1 with `telemetry.csv`!
7. **2-failure escalation rule:** If `djmd`/`camd` parsing or FFmpeg dual-stream slicing fails twice, **STOP**, report the exact error/packet hex, and escalate instead of guessing.

---

## 7. Exit Gates (Pass / Fail Checklist)

- [ ] `djmd` `[2]` vs `[3]` and `camd` `[6]` investigated and documented accurately.
- [ ] `osv-extract.exe` installed in `C:\d2m_cache\venv\Scripts\` and runs standalone (`inspect` + `extract`).
- [ ] `standard_30s` slice (`10–40 s` of `0005_D.OSV`) extracted cleanly with matching `front/`, `rear/`, `telemetry.csv`, `imu_highrate.npz`, `manifest.json`, and `inspection_report.md`.
- [ ] High-rate IMU quaternions verified (`|‖q‖ - 1| < 1e-5`, all repeated samples retained per frame).
- [ ] Frame-to-telemetry sync drift `< 1 frame interval`.
- [ ] Horizontal telemetry positions match legacy `drone360/telemetry.py` within `< 1e-3 m`.
- [ ] All M0 + M1 tests pass (`pytest -v` green, `check_env.ps1` green).
- [ ] 3-Tier Review Level complete; `docs/archive/milestones/M1_REPORT.md` written with handoff contract for M2.

---

## 8. Risks & Re-Plan Triggers

| Trigger | Action |
|---|---|
| `3.3.2.1.3.1-4` is absent or laid out differently in `0005_D.OSV` vs legacy garage flight | **Stop and inspect** decoded field tree on packets `0..5` before writing Gyro Veto; update field map honestly. |
| `djmd` stream `2` and `3` carry *different* data (e.g., per-lens offsets) | **Document both** and expose both in `manifest.json` before finalizing M1.P2.1. |
| FFmpeg `select='eq(n,...)'` hits Windows command-line length limits for many keyframes | Switch cleanly to `-filter_complex_script` file inside `C:\d2m_cache\tmp\` (or sequential Python pipe decode). |
| Gyro Veto rejects `> 50%` of frames on default threshold | Auto-warn and calibrate threshold from the empirical angular velocity histogram on `standard_30s`. |
