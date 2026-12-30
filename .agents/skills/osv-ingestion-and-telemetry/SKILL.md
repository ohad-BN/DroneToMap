---
name: osv-ingestion-and-telemetry
description: Direct ingestion of raw DJI Avata 360 / Osmo 360 .OSV files — dual-fisheye HEVC demuxing, unencrypted protobuf telemetry parsing (~4 kHz IMU), Gyro Veto blur filtering, ENU conversion, and indoor height-drift handling. Use whenever inspecting, extracting, or integrating .OSV video or DJI drone telemetry.
---

# OSV Ingestion & Telemetry Skill

Use this skill when building or debugging Stage 1 (raw `.OSV` extraction & telemetry decoding) in `DroneToMap(360MoreBetter)`.

## Core Principles
1. **Never require DJI Studio export.** Read the raw `.OSV` container directly so dual-fisheye pixel fidelity and embedded IMU telemetry are preserved.
2. **Never attempt to decrypt `.DAT` flight logs.** The `.DAT` bundle contains `*.enc` files (~8 bits/byte entropy). Use the unencrypted `.OSV` `"CAM meta"` protobuf stream (or optional user-supplied `DJIFlightRecord_*.txt` via `dji-log-parser` with DJI's free developer key).
3. **Reuse verified schema knowledge** from `../../drone360-gaussian-splatting/src/drone360/telemetry.py` and `docs/archive/BASELINE_DIAGNOSIS.md`.

## Verified DJI Avata 360 `.OSV` Protobuf Fields
| Field | Meaning | Units / Notes |
|---|---|---|
| `3.1.1` | Frame index | 1-based integer |
| `3.1.2` | Device timestamp | microseconds `[µs]` |
| `3.2.3.1` | ISO | integer |
| `3.2.11.1` | Altitude | meters `[m]` |
| `3.4.14.2.1-3` | Aircraft local position `(x, y, z)` | `[m]`, `z = -altitude` |
| `3.4.14.3.1-3` | Velocity `(vx, vy, vz)` | `[m/s]` |
| `3.4.14.4.1-4` | Aircraft attitude quaternion | `(w, x, y, z)` |
| `3.3.2.1.3.1-4` | High-rate camera orientation quaternions | ~134 samples/frame (~4 kHz at 30 fps) |

## Mandatory Guardrails
1. **Coordinate Frame (NEU → ENU):** Reorder telemetry axes from left-handed NEU to right-handed **ENU** before any rotation, Umeyama alignment, or 3DGS pose initialization. Otherwise the height axis mirrors on level flights.
2. **Indoor Height Drift:** On indoor flights (e.g., garage), telemetry height drifts **1.3–1.4 m downward** in discrete steps while horizontal `x/y` stays accurate (~0.14–0.22 m RMS). **Never** lock height as a hard ground truth indoors; treat it as a soft prior refined jointly with visual/depth residuals and loop closure.
3. **Gyro Veto (Motion Blur Rejection):** Using the ~4 kHz orientation quaternions (`3.3.2.1.3.1-4`), compute angular velocity magnitude $\omega$ across each candidate frame window. Reject or down-weight frames exceeding the blur threshold before keyframe selection.
4. **Adaptive Keyframing:** Select keyframes by baseline displacement and rotation angle (not blind fixed `--every S`), saving frames to disk so RAM/VRAM stays small on 6–8.6 GB `.OSV` files.
5. **Windows Non-ASCII Paths:** Check that FFmpeg/PyAV/output paths handle spaces and Hebrew characters, or route extracted temp artifacts to an ASCII cache path if any native tool fails.

## Verification Checklist
- Confirm dual video streams (front & rear fisheye) decode cleanly without stitching.
- Confirm frame count matches telemetry entry count (`3.1.1`) and timestamp deltas (`3.1.2`) match video FPS (~33.37 ms at 29.97 fps).
- Verify quaternion norms $\approx 1.0$ and log horizontal vs. vertical path closure on round-trip flights.
