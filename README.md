# DroneToMap (`360MoreBetter`) — Temporary Status README

> **Status Snapshot:** `M0 ✅` | `M1 ✅` | `M2 ✅` | `M3 ✅` | **`M4.P1 ✅` → Next: `M4.P2`** | `M5–M9 ⏳`  
> **Architecture:** Direct raw DJI `.OSV` dual-fisheye ingestion → frozen `fp16` Depth Anything V2 → IMU-seeded Joint Visual-Inertial Dual-Fisheye BA → native `gsplat 1.5.3` temporal 3DGS → two-tier blindspot repair → CUDA foveated ("tunnel vision") renderer → FastAPI + React 6DOF viewer.  
> **Non-Negotiable Pivot Rules:** No manual DJI Studio export, no 8-crop pinhole splitting, no batch COLMAP mapper, no deep-model training from scratch.

---

## 1. Where We Are on the Roadmap (`M0`–`M9`)

| Milestone | Scope | Status | Key Verified Result |
|---|---|---|---|
| **M0** | Workspace, ASCII CUDA 12.8 venv, `gsplat 1.5.3` patch, `benchmark.json` vs `e6`, `.OSV` inventory | **PASS** | `torch 2.7.1+cu128`, `gsplat 1.5.3` (`opacity_reset=patched`), CUDA smoke `1.15 MB`, 3/3 `.OSV` clean |
| **M1** | Standalone DJI Studio bypass CLI (`osv-extract`) — dual-fisheye HEVC + ~4 kHz protobuf IMU + Gyro Veto | **PASS** | `104` front + `104` rear raw `3840×3840` JPGs, `1,135,822` IMU quats (`3,986.1 Hz`), `0.000 m` horiz diff vs legacy |
| **M2** | Frozen `Depth Anything V2` (`fp16`) + `(0,0)→(1,0)` Z-buffer parallax warper & disocclusion masks | **PASS** | `208` depth maps (`768×768`) in `102.19 s`, **`156.52 MB`** peak VRAM; caught top-zenith/bottom-nadir mounting! |
| **M3** | IMU-seeded Joint Pose & Dual-Fisheye Calibration Solver (`d2m-pose`, zero COLMAP) | **PASS** | **`86.83 s` (`44.22×` faster than COLMAP!)**, **`0.8274 px`** reproj, `845` landmarks, `31` loops, **`21.05 MB`** VRAM |
| **M4.P1** | Native `gsplat 1.5.3` fisheye camera adapter (`camera.py`, `rasterizer.py`) + masked L1+SSIM | **PASS** | **`< 1.0 px` exact alignment** with M3 `project_kb`; `with_ut=False, packed=True, RGB+ED` verified live |
| **M4.P2–P6** | Hybrid depth+landmark init, temporal `t-1→t` seeder, streaming trainer, evaluator, exporters, `d2m-train` CLI | **NEXT** | Start at **`M4.P2`** (`docs/milestones/M4_PLAN.md`) |
| **M5** | Two-tier blindspot engine (`VisDom` + depth/normal reg + optional decoupled `Difix3D+`) | Pending | Beat `~19 dB` off-path baseline |
| **M6** | CUDA foveated ("tunnel vision") renderer (`VRSplat` / `VR-HTGS` patterns + live A/B toggle) | Pending | `60–120+ FPS` target |
| **M7** | FastAPI REST + WebSocket/SSE backend & single-GPU VRAM-locked job orchestrator | Pending | Resumable checkpoints + telemetry stream |
| **M8** | Vite + React + TS dashboard & 6DOF viewer (flight path line, forward/reverse/speed follow camera, foveated HUD) | Pending | Complete interactive product |
| **M9** | End-to-end validation across all 3 real `.OSV` files (`6.02–8.59 GB`), regression suite & launcher | Pending | Final benchmark report & release |

---

## 2. Key Files & Agent Governance

Read these before writing code:
* `docs/PROJECT_BRIEF.md` — rules, hardware limits, workspace layout
* `docs/ROADMAP.md` — full `M0`–`M9` roadmap (including required 3D route line & forward/backward/variable-speed follow camera in `M8`)
* `docs/MILESTONE_PLAYBOOK.md` — Phases → Sub-Phases → Agenda → 5-Layer Tests → Exit Gates
* `docs/BASELINE_DIAGNOSIS.md` — legacy `drone360` numbers & `.OSV` protobuf schema
* `docs/ARCHITECTURE_SPEC.md` & `docs/BLINDSPOTS_AND_TRAINING.md`
* Completed reports: `docs/milestones/M0_REPORT.md`, `M1_REPORT.md`, `M2_REPORT.md`, `M3_REPORT.md`
* Active plan: **`docs/milestones/M4_PLAN.md`** (resume at **`M4.P2`**)
* Workspace skills: `.agents/skills/{milestone-planner,osv-ingestion-and-telemetry,temporal-360-gs-and-warping,foveated-cuda-and-benchmarking}/SKILL.md`

---

## 3. Setup on Another Windows NVIDIA RTX Machine

> **Important:** Raw `.OSV` files (`6.02–8.59 GB` each), extracted frames, depth maps, caches, and venvs are **git-ignored**. Place your `.OSV` file(s) in `..\data\` (sibling to this repo folder) or set `D2M_DATA_DIR`.

```powershell
# 1. Check your GPU & VRAM first!
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# 2. Create the ASCII-safe venv (Python 3.12, PyTorch 2.7.1+cu128, gsplat 1.5.3 patched)
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -PatchGsplatOpacityReset

# 3. Install optional M2/M3 dependencies (do NOT touch torch or gsplat!)
$env:HF_HOME = "C:\d2m_cache\hf_cache"
& "C:\d2m_cache\venv\Scripts\python.exe" -m pip install "transformers>=4.44" "huggingface_hub" "safetensors" "opencv-python-headless"

# 4. Verify CUDA environment & gsplat patch
powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1

# 5. Re-run M1 -> M2 -> M3 locally on the 30 s slice (if you have the .OSV in ..\data\)
& "C:\d2m_cache\venv\Scripts\osv-extract.exe" extract "..\data\DJI_20261125163318_0005_D.OSV" --out "C:\d2m_cache\extracted\m1_slice_30s" --start 10 --end 40
& "C:\d2m_cache\venv\Scripts\d2m-warp.exe" depth "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --out "C:\d2m_cache\depth\m2_slice_30s" --work-res 512
& "C:\d2m_cache\venv\Scripts\d2m-pose.exe" solve "C:\d2m_cache\extracted\m1_slice_30s\manifest.json" --depth "C:\d2m_cache\depth\m2_slice_30s\depth_manifest.json" --out "C:\d2m_cache\poses\m3_slice_30s" --work-res 512
```

### Adapting for a Lesser RTX GPU (e.g., 4 GB–6 GB VRAM)
This repo was developed on an **`RTX 4070 Laptop GPU (8 GB VRAM)`** with `HARD_VRAM_LIMIT_MB = 7200.0`. On a smaller RTX card:
* **Check `nvidia-smi` first** and set your effective ceiling to **`total_vram_mb - 1000 MB`** (e.g., `~5,000 MB` for 6 GB VRAM, `~3,000 MB` for 4 GB VRAM).
* Use **`--work-res 512`** (or `640`) instead of `768` for `d2m-warp`, `d2m-pose`, and `d2m-train`.
* Cap **`max_gaussians`** lower in M4 (e.g., `120,000–180,000` on 6 GB, `80,000–120,000` on 4 GB).
* Keep **`Depth Anything V2 Small-hf` (`fp16`)** (only `~156 MB` peak VRAM!) and stream **1 image/step** from CPU LRU cache (never cache images on GPU).
* Make VRAM limits configurable via CLI flag / env var (`D2M_VRAM_LIMIT_MB`) rather than hardcoding `7200.0` in tests.
* Note on `gsplat 1.5.3`: **`with_ut=False, packed=True, render_mode="RGB+ED"`** is the verified fast path (packed mode is forbidden when `with_ut=True`).

---

## 4. Current Hardware Findings Worth Remembering
* **DJI Avata 360 `.OSV` dual-fisheye mounting:** Stream `0` (`front`) points **straight UP (zenith — sky)**; Stream `1` (`rear`) points **straight DOWN (nadir — ground/parking lot, rich static texture)**.
* **Active fisheye circle:** Masked strictly inside `r <= 0.94 * r_max` (excludes outer black bezel).
* **Indoor height drift:** Raw DJI altitude telemetry can drift `1.3–1.4 m` indoors → always treat height as a soft prior (`lambda_z << lambda_xy, lambda_rot`).
* **Origin centering:** Raw ENU `up_m` on `0005_D.OSV` starts around `~636.64 m` → always subtract `enu_origin_m` before float32 GPU math.
