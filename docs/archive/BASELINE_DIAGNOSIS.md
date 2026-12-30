# BASELINE DIAGNOSIS — `drone360-gaussian-splatting`

> **Purpose:** Preserve every concrete measurement, failure mode, and reverse-engineered `.OSV` telemetry fact from `../drone360-gaussian-splatting/` so planning agents never repeat failed experiments.

---

## 1. How the Legacy Pipeline Works

1. User manually exports a **stitched 4K equirectangular `.mp4`** from **DJI Studio** (`3840×1920`).
2. `ffmpeg` samples frames at fixed time intervals (`--every 1.8` s default).
3. `nerfstudio` splits each 360° frame into **8 pinhole perspective crops** (`960×960`, 120° FOV: 4 horizon, 2 up, 2 down).
4. **COLMAP 3.9.1** extracts SIFT features, runs sequential matching (`--SequentialMatching.overlap`), and executes **incremental mapping + bundle adjustment**.
5. **nerfstudio `splatfacto` (gsplat 1.5.3)** trains a **static 3DGS** model for **30,000 iterations** from scratch (holding out 10% of images for evaluation).
6. Post-hoc `.OSV` protobuf telemetry is decoded and aligned with the COLMAP path using **Umeyama similarity transform** (checks path RMS and gives metric scale).
7. Exports `splat.ply` and compact browser format `scene.d3sh` (SH degree 2, ~1/5 size of `.ply`).

### Existing Third-Party Patches Noted in Legacy Repo
* `gsplat 1.5.3` (`strategy/default.py`): fixed precedence bug `if step % self.reset_every == 0 & step > 0:` → `and` (without it opacity reset never ran: ~2× Gaussians, ~2 dB lower PSNR).
* `nerfstudio 1.1.5` (`process_data/colmap_utils.py`): exposed `--SequentialMatching.overlap` via `DRONE360_SEQ_OVERLAP`.

---

## 2. Verified Benchmark Numbers (Underground Parking Garage, DJI Avata 360, 142 s)

| Run ID | Method | SfM / Pose Time | Registered | PSNR | SSIM | LPIPS | Path Closure (Start→End) |
|---|---|---|---|---|---|---|---|
| `e6` | COLMAP 3.9.1 incremental mapper + refinement | **~62–66 min** (160 frames); **4.6 h + 78 min** (360 frames) | 1279 / 1280 | **27.56 dB** | **0.909** | **0.274** | **0.13 m** |
| `e10` | Telemetry poses + 30-frame bootstrap + BA | **22 min** (3× faster) | 1278 / 1280 | 24.72 dB (**-2.84**) | 0.867 | 0.390 | **1.90 m** (drift kept!) |
| `e11` | `e10` + rigid 8-crop rig constraint | 22 min | 1278 / 1280 | 24.97 dB (**-2.59**) | 0.872 | 0.380 | — |
| `e12` | GLOMAP (COLMAP 4.2.1), crops as independent images | 16.8 min | 1280 / 1280 | **15.65 dB** (collapsed) | 0.757 | 0.619 | broken (27× spread, 34° error) |
| `e14` | GLOMAP + 8-crop camera rig model | **7.9 min** (8× faster) | 1280 / 1280 | 24.09 dB (**-3.47**) | 0.856 | 0.354 | **1.30 m** |
| `e16` | `e14` + final 47-min COLMAP BA | 55 min | 1280 / 1280 | 24.36 dB (**-3.20**) | 0.862 | 0.345 | — |

### Other Verified Legacy Findings
* **Off-path quality (`2026-11-offpath-quality.md`):** Held-out views **1–4 m away from the path** drop to **~19 dB** with floaters. 2× denser frames gave +1–2 dB near the path; 4.5× gave **no further gain**.
* **Gap test (`2026-12-gap-test.md`):** Holding out the middle 20% of the flight loses 1.6–2.6 dB (high outdoor lines), **7.7 dB** (orbit), and **8.7 dB** (indoor). Proximity to scene geometry drives failure rate.
* **Browser export quality (`pipeline.md`):** Full model SH3 = `27.56 dB`; base-color `.splat` = `24.03 dB`; compact SH2 `.d3sh` = **`26.29 dB`**.
* **Floaters (`2026-11-floaters.md`):** Exposure compensation, pose refinement, anti-aliasing, `splatfacto-big`, scale regularization, and weak-Gaussian pruning (7.7% pruned) **failed to remove off-path floaters**.
* **Long-flight OOM (`pipeline.md`):** ~5,000 crops caused `CUDA error: out of memory` in `pin_memory`.
* **Outdoor public clips:** 32–36 dB PSNR, 0.1–0.25 m GPS agreement; close foliage (forest) needed 3× frames (19.9 → 24.1 dB); open moving water fails cleanly.
* **Indoor building (6m 46s, 238 m, 2 floors, no GPS):** 96% registered, 24.1 dB PSNR, 0.66 m telemetry RMS.
* **Key insight on DJI Studio panoramas (`e10`):** Exported panoramas are world-locked (< 2.5° crop orientation change across the entire flight while the drone turned 360°).

---

## 3. Why Optimizing the Legacy Repo Hit a Dead End

1. **8× image explosion:** Splitting each sphere into 8 pinhole crops forces COLMAP to solve 8× more images, and destroys zero-baseline rig constraints unless manually patched.
2. **Stitched equirectangular input:** Loses raw lens fidelity, bakes stitching seams, and discards per-unit dual-fisheye calibration.
3. **Disconnected pose estimation:** COLMAP ignores the drone's 1–4 kHz IMU; naive telemetry substitution (`e10`) keeps raw indoor height drift and lacks loop closure. Sub-pixel pose accuracy is mandatory for 3DGS (a 0.4° rotation error ≈ 2 px in `960×960` 120° FOV crops → **-3.5 dB PSNR**).
4. **Static, from-scratch training:** Every run executes 30,000 iterations with no temporal reuse between frame `t-1` and `t`.
5. **No depth priors inside training:** Depth Anything V2 was only tested post-hoc for virtual drone obstacle avoidance.
6. **No foveation:** Full-scene uniform rasterization wastes GPU budget outside the user's viewport.

---

## 4. Verified DJI Avata 360 `.OSV` Telemetry Schema (Reuse This!)

From `../drone360-gaussian-splatting/docs/drone360/telemetry.md` and `src/drone360/telemetry.py`:

* **Container:** `.OSV` contains an **unencrypted protobuf `"CAM meta"` stream** synchronized per video frame. (The separate `.DAT` flight log bundle IS encrypted `*.enc` with ~8 bits/byte entropy — do NOT attempt to decrypt it.)
* **Coordinate frame note:** Telemetry axes are **North-East-Up (NEU)** (left-handed relative to ENU). Always reorder to **East-North-Up (ENU)** (right-handed) before Umeyama/rotation fitting to avoid mirroring the height axis!

| Protobuf Field | Meaning | Units / Notes |
|---|---|---|
| `3.1.1` | Frame index | integer (1-based) |
| `3.1.2` | Device timestamp | microseconds `[µs]` (e.g., 33.37 ms/frame) |
| `3.2.3.1` | ISO | integer |
| `3.2.11.1` | Altitude | meters `[m]` |
| `3.4.14.2.1-3` | Aircraft local position `(x, y, z)` | meters `[m]`, `z = -altitude` |
| `3.4.14.3.1-3` | Velocity `(vx, vy, vz)` | `[m/s]` (up to ~3.8 m/s indoors) |
| `3.4.14.4.1-4` | Aircraft attitude quaternion | `(w, x, y, z)` |
| `3.3.2.1.3.1-4` | **High-rate camera orientation quaternions** | **~134 samples/frame (~4 kHz at 30 fps!)** |

### CRITICAL: Indoor Height Drift Hazard
On the garage flight (drone landed where it took off, 0.4 m horizontal gap):
* **COLMAP height closure:** within **0.03 m**.
* **ALL telemetry height sources** (OSV position, OSV altitude, SRT altitude): **ended 1.3–1.4 m below start**.
* **RMS by axis:** `x (north) = 0.22 m`, `y (east) = 0.14 m`, **`height = 0.35 m`**.
* **Cause:** Discrete downward vertical-velocity steps (0.2–1 m/s lasting < 1 s); slow climbs are missed.
* **Rule for new architecture:** Treat horizontal IMU/position and **high-rate orientation quaternions** as strong priors; treat **indoor telemetry height strictly as a soft prior** to be refined jointly by visual/depth alignment and loop closure.
