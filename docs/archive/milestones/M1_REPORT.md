# M1 Completion Report — Standalone DJI Studio Bypass Program (`osv-extract`)

> **Status:** PASS (Ready for Tier-3 Human Sign-Off to Unlock M2)  
> **Date:** 2026-12-23  
> **Plan Ref:** `docs/archive/milestones/M1_PLAN.md`  
> **GPU Tested:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,188 MiB`, driver `621.47`)

---

## 1. Summary of Changes

* **Track Inspector & Protobuf Reader (`M1.P1`):**
  * `src/d2m/osv/protobuf_reader.py` — schema-less protobuf wire walker preserving **all repeated fields**.
  * `src/d2m/osv/inspect_tracks.py` — diagnostic inspector for `djmd` (`[2, 3]`) and `camd` (`[6]`).
  * `src/d2m/osv/schema.py` — frozen Pydantic v2 `OSVManifest` schema (finite validators, `allow_nan=False`).
* **Full-Rate Telemetry, High-Rate IMU & ENU Math (`M1.P2`):**
  * `src/d2m/osv/coords.py` — right-handed `NEU → ENU` conversion, `check_right_handed`, quaternion normalization, shortest-arc `compute_angular_velocity`, `detect_height_drift`.
  * `src/d2m/osv/telemetry.py` — full `djmd` decoder retaining **all ~133–134 IMU quaternions/frame (`3,986.1 Hz`)**, multi-file `.OSV` joining (`extract_telemetry_multi`), `telemetry.csv` & `imu_highrate.npz` writers, automatic temp cleanup.
* **Gyro Veto & Adaptive Keyframing (`M1.P3`):**
  * `src/d2m/osv/keyframing.py` — `score_gyro_veto` (with `> 50%` warning + safety fallback) and `select_keyframes` (baseline displacement, rotation angle, and `max_gap_s` triggers).
* **Direct Dual-Fisheye HEVC Demuxer (`M1.P4`):**
  * `src/d2m/osv/demux.py` — FFmpeg `-filter_script:v` + `-vsync 0` selective extractor reading front (`0`) and rear (`1`) `3840×3840` fisheye streams directly (zero stitching, skips `._*` sidecars, disk-space preflight, exact 1-based frame renaming).
* **Standalone CLI & Diagnostic Reporting (`M1.P5`):**
  * `pyproject.toml` — registered `osv-extract = "d2m.cli.osv_extract:main"`.
  * `src/d2m/cli/osv_extract.py` — standalone `osv-extract.exe` (`inspect` + `extract`, single/multi-file).
  * `src/d2m/osv/report.py` — `inspection_report.md` & optional `matplotlib` plots (`path_xy.png`, `height_profile.png`, `gyro_histogram.png`).
* **Tests Added:**
  * `tests/unit/test_osv_schema.py`, `tests/unit/test_osv_telemetry.py`, `tests/unit/test_keyframing.py`, `tests/unit/test_demux.py`
  * `tests/math/test_osv_coords_and_imu.py`
  * `tests/integration/test_osv_extract_real.py`

---

## 2. Key Real-Data Discoveries (`DJI_20261125163318_0005_D.OSV`)

* **`djmd` streams `[2]` and `[3]`:** Identical packet sizes (`[10845, 3447, 3423, 3425, 3447]`) and identical field sets (`only in 2: []`, `only in 3: []`), **byte-different on `30/30` sampled packets** (likely front vs rear camera metadata). Both contain **`133–134` IMU quaternions/frame (`3,986.1 Hz`)**.
* **`camd` stream `[6]` (`6` packets, ~`59 MB`):** Packet `0` starts with an embedded MP4 header (`ftypisom...dvtm_AVATA360.proto..02.01.20`); packets `1–5` contain repeating `"DJI FCA188-..."` protobuf records (~`1.86 M` fields/chunk). Flagged for M3 calibration parsing (`camd_present_unparsed`).
* **Real extraction (`standard_30s`, `10.0–40.0 s` of `0005_D.OSV`):**
  * Output dir: `C:\d2m_cache\extracted\m1_slice_30s`
  * Raw frames in window: **`899`**
  * Gyro Vetoed (`120.0 deg/s`): **`5`** (`0.56%`; full flight: `37 / 8510 = 0.43%`)
  * Selected keyframes: **`104`** (`3.471 fps` effective — triggers: `initial=1, baseline=91, angle=12, max_gap=0`)
  * High-rate IMU samples archived: **`1,135,822` quaternions @ `3,986.1 Hz`** (`|‖q‖ - 1| < 1e-5`)
  * Wall time: **`272.13 s`** | Peak VRAM: **`0.0 MB`**

---

## 3. 5-Layer Verification Evidence

| Layer | Command Run | Result | Key Measurement |
|---|---|---|---|
| **L1 Unit** | `pytest -v` (M0 + M1 unit tests) | **PASS** | All unit tests green |
| **L2 Math/Geom** | `pytest tests/math/ -v` | **PASS** | NEU→ENU `det=+1`, shortest-arc $\omega$ err `< 1e-4 deg/s` |
| **L3 CUDA/VRAM** | `scripts\check_env.ps1` + `tests/cuda/` | **PASS** | M1 uses **`0.0 MB` VRAM**; env `OVERALL : PASS`, smoke `1.15 / 1500.0 MB` |
| **L4 Real `.OSV` Integration** | `osv-extract.exe extract ...` + `test_osv_extract_real.py` | **PASS** | `104` front + `104` rear square raw fisheye JPGs, `imu_highrate.npz` valid, `dt ≈ 33.37 ms` |
| **L5 Baseline Regression** | M1 `telemetry.csv` vs legacy `djmd[2]` positions (`199` frames) | **PASS** | **`max_horiz_diff_m = 0.000000000`** |

**Full suite:** **`45 passed in 8.74s`** (0 failures, 0 warnings).  
**Exit codes:** `G1=0 G2=0 G3=0`.

---

## 4. Exit Gates Checklist

- [x] `djmd [2,3]` and `camd [6]` investigated and documented accurately.
- [x] `osv-extract.exe` installed in `C:\d2m_cache\venv\Scripts\` and runs standalone (`inspect` + `extract`).
- [x] `standard_30s` slice extracted cleanly with matching `front/`, `rear/`, `telemetry.csv`, `imu_highrate.npz`, `manifest.json`, and `inspection_report.md`.
- [x] High-rate IMU quaternions verified (`|‖q‖ - 1| < 1e-5`, all repeated samples retained per frame).
- [x] Frame-to-telemetry sync drift `< 1 frame interval` (`~33.37 ms` median dt).
- [x] Horizontal telemetry positions match legacy `drone360` parser (`0.000000000 m` max diff).
- [x] All 45 M0 + M1 tests pass; `check_env.ps1` passes.
- [x] `M1_REPORT.md` written with handoff contract for M2.

---

## 5. Known Limitations & Optimization Note

* **Demux wall time (`272.13 s` for `30 s` slice):** Because FFmpeg `select='eq(n,...)'` decoded the full `284 s` 4K HEVC stream twice (front + rear) to guarantee exact 1:1 frame-index sync without seek drift. Easy future speedup (in M1 polish or M9): single-pass dual-output decode or keyframe-aligned `-ss` pre-seek (expected ~5–8× faster).
* **Diagnostic plots:** `matplotlib` is optional; if not installed in `C:\d2m_cache\venv`, `report.py` cleanly skips PNG plots while still writing `inspection_report.md`.

---

## 6. Handoff Notes for M2 (`Depth Anything V2` `fp16` + `(0,0) → (1,0)` Parallax Warping)

* **Primary Input Contract:** `C:\d2m_cache\extracted\m1_slice_30s\manifest.json` (`104` raw front + `104` raw rear unstitched fisheye keyframes, ENU poses, normalized quaternions, `imu_est_rate_hz = 3986.1`).
* **Recommended Next Step:** Ask to **plan M2** (`docs/archive/milestones/M2_PLAN.md`) using `.agents/skills/milestone-planner/SKILL.md` and `.agents/skills/temporal-360-gs-and-warping/SKILL.md`.
