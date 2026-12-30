# DroneToMap

[![Tests](https://github.com/ohad-BN/DroneToMap/actions/workflows/tests.yml/badge.svg)](https://github.com/ohad-BN/DroneToMap/actions/workflows/tests.yml)

DroneToMap turns a 360° video from a DJI Avata 360 drone into an interactive 3D scene and lets you fly through it in a
browser-based flight simulator. It works from the drone's raw `.OSV` file on your own **Windows, Linux, or Apple Silicon Mac** computer.

| A scene made from a two-minute flight | Flying through it in the simulator |
|---|---|
| ![3D scene of rooftops and trees](docs/images/scene.jpg) | ![Simulator with minimap, contact counter and radar](docs/images/simulator.jpg) |

- **Reconstruction without DJI Studio or COLMAP.** Finds camera positions from both unstitched fisheye lenses and flight telemetry, then trains a [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) model.
- **Two training engines to choose from:**
  - **DroneToMap C++/CUDA (faster, NVIDIA only):** native C++/CUDA trainer for rapid turnaround on NVIDIA RTX GPUs.
  - **Spirula Studio (highest quality, cross-OS):** official [Spirula Studio](https://github.com/harry7557558/spirula-studio) running on NVIDIA, AMD, Intel, and Apple Silicon GPUs, with 4 quality tiers (**Fast**, **Standard**, **Best**, **Maximum**) plus a **Filmed indoors** mode.
  - An older Python + CUDA engine (`v2`) stays available under Advanced/CLI as a reference.
- **Smooth physicality (no re-training required).** Multi-view **TSDF + ESDF** physics proxy with free-space corridor carving, pure-NumPy **Surface Nets** surface mesh, **strictly depth-occluded precision outlines** (zero X-Ray bleed), and hallway-safe OBB obstacle extraction (plus optional local **OWLv2** semantic labeling).
- **Flight simulator & spatial tools.** 6DOF drone physics with smooth ESDF wall-sliding, debounced **Crash & Object-Contact Counter**, **Whole-Scene Informational Minimap** (North-Up / Heading-Up, elevation tape, click-to-teleport), **3D Hologram Dollhouse Overview** (Z-cutaway, Auto-Peel, Click-to-Fly-Here), race courses, Xbox/DualSense controller support, and side-by-side **360° Photo Street-View Inspector**.
- **Works with or without NVIDIA.** On NVIDIA machines the server renders live with CUDA; on Mac, Linux, and Windows without NVIDIA the browser renders locally with WebGL2 via [Spark](https://sparkjs.dev), and all simulator tools (Minimap, Crash Counter, Occluded Hitboxes, 3D Hologram, CPU TSDF/ESDF physics) remain available.

---

## Results

A 120-second outdoor flight (195 m, 376 keyframes). Scores compare rendered images against photos held out of training (higher is better).

| Engine | GPU | Training | PSNR | SSIM | Peak GPU memory |
|---|---|---:|---:|---:|---:|
| C++/CUDA, current | RTX 3050 Laptop | 18.7 min | **23.86 dB** | **0.781** | **1,462 MB** |
| C++/CUDA, before error-guided growth | RTX 4070 Laptop | **4.3 min** | 23.61 dB | 0.770 | 1,492 MB |
| C++/CUDA, before error-guided growth | RTX 3050 Laptop | 19.8 min | 23.63 dB | 0.770 | 1,490 MB |
| Python with CUDA kernels | RTX 4070 Laptop | 22.5 min | 22.28 dB | 0.737 | 4,368 MB |
| Python with CUDA kernels | RTX 3050 Laptop | 40.5 min | 22.40 dB | 0.741 | 3,483 MB |

On a 60-second indoor clip the C++/CUDA engine scores **24.77 dB / 0.838**, the Python engine 21.55 dB / 0.801.
More measurements and a comparison with Spirula Studio are in the [engine report](docs/ENGINE_REPORT_HE.md) (Hebrew) and the [V2 benchmark report](docs/V2_BENCHMARK_REPORT.md).

---

## How it works

```mermaid
flowchart LR
    A[".OSV recording"] --> B["Extract keyframes<br/>and flight data"]
    B --> C["Solve camera<br/>positions"]
    C --> D["Train 3D model<br/>Native C++ or Spirula"]
    D --> E["TSDF + ESDF + Surface Nets<br/>OBB hitboxes + D2MP hologram"]
    E --> F["View & fly in browser<br/>CUDA server or Spark WebGL2"]
```

[Architecture](docs/ARCHITECTURE.md) describes every module, data format, and sequence diagram.

---

## Getting started

### Can my computer run it?

| Computer | DroneToMap C++ (fast) | Spirula Studio (best quality) | Viewing & flying (with V4 tools) |
|---|:---:|:---:|:---:|
| Windows 10/11, NVIDIA RTX | Yes | Yes | Yes (CUDA server) |
| Windows 10/11, AMD or Intel | No | Yes | Yes (Browser WebGL2) |
| Linux (Ubuntu 24.04), NVIDIA RTX | Yes | Yes | Yes (CUDA server) |
| Linux (Ubuntu 24.04), AMD or Intel | No | Yes | Yes (Browser WebGL2) |
| Mac with Apple chip (M1+, macOS 13+) | No | Yes | Yes (Browser WebGL2) |
| Mac with Intel processor | No | No | No |
| Windows on ARM | No | No | Not tested |

### What works on every OS vs NVIDIA-only?

| Feature | All OSes (Mac / Linux / AMD / Intel / NVIDIA) | NVIDIA + CUDA only |
|---|:---:|:---:|
| Spirula training (`Fast` / `Standard` / `Best` / `Maximum`) | Yes | Yes |
| DroneToMap C++/CUDA fast training | — | Yes |
| Live viewing & 6DOF flight simulator | Yes (Spark WebGL2) | Yes (CUDA server) |
| TSDF + ESDF smooth wall-sliding physics | Yes (CPU fallback) | Yes (GPU `gsplat`) |
| Occluded precision outlines (`Outline` / `Solid`, zero X-Ray) | Yes | Yes |
| Crash & Contact Counter, Whole-Scene Minimap, 3D Hologram | Yes | Yes |
| Race courses, controller support, 360° Inspector, Measure/Notes | Yes (CPU point pick) | Yes (GPU pick) |
| Haze removal (`defog`), Reliability map, Floor plan PNG, Re-flight plan, Fly-through MP4 | — | Yes |
| Optional local AI object labeling (`--semantic-ai` OWLv2) | CPU (slow) | GPU (fast) |

Spirula's Linux binary targets Ubuntu 24.04; older systems may lack required libraries. Complete trainings have been measured on Windows so far; CI verifies installation, tests, and startup on fresh Linux (x64 & ARM), macOS 15, and Windows computers without NVIDIA.

### Minimum requirements

| | Minimum | Recommended |
|---|---|---|
| Graphics card | Vulkan 1.2 support, 4 GB VRAM | Dedicated 6 GB+ GPU or Apple Silicon (M1+) |
| For DroneToMap C++/CUDA engine | NVIDIA RTX with 6 GB VRAM | RTX 3060 / 4070+ |
| System RAM | 8 GB | 16 GB+ |
| Free disk space | 20 GB | 50 GB+ |
| Browser | Current Chrome, Edge, Firefox, or Safari | Chrome or Edge |

Update your graphics driver before first launch. The website automatically checks your hardware and shows a notice if training is unsupported or will be slow (finished scenes can still be opened and flown).

---

### Install and launch (per OS)

```
git clone https://github.com/ohad-BN/DroneToMap.git
cd DroneToMap
```

> **Important:** Clone into a path containing **plain English (ASCII) characters only** (no spaces or non-ASCII folders if building CUDA extensions). Put `.OSV` recordings in `data/` inside the repo (or in `D2M_DATA_DIR`), or upload directly through the website.

#### Windows 10 / 11
1. Install prerequisites:
   ```powershell
   winget install Python.Python.3.12
   winget install OpenJS.NodeJS.LTS
   winget install Gyan.FFmpeg
   ```
2. Double-click **`start.bat`** (first run installs the Python venv, Node packages, and downloads/verifies Spirula Studio).
3. *(Optional — NVIDIA only, for the fast C++/CUDA engine):* install **CUDA Toolkit 12.8**, **CMake**, **Visual Studio 2022 Build Tools (C++)**, and **Ninja**, then run:
   ```powershell
   .\native\build.ps1
   ```
   Re-run `native\build.ps1` after pulling updates to `native/`.

#### macOS (Apple Silicon M1+, macOS 13+)
1. Install [Homebrew](https://brew.sh).
2. Double-click **`start.command`** (first run installs dependencies via Homebrew/pip/npm and fetches Spirula Studio).
   - If macOS Gatekeeper blocks `start.command`, open Terminal in the repo folder and run:
     ```bash
     chmod +x start.sh start.command
     bash start.sh
     ```
3. Scenes render locally in your browser via WebGL2 (Spark). No NVIDIA GPU is needed.

#### Linux (Ubuntu 24.04 x64 / ARM)
1. Open a terminal in the repo folder and run:
   ```bash
   chmod +x start.sh
   ./start.sh
   ```
   If any system package is missing (Python 3.12, Node.js, ffmpeg, or Spirula runtime libraries), the script prints the exact `apt` command to install it.
2. *(Optional — NVIDIA only, for the fast C++/CUDA engine):* install CUDA Toolkit 12.8 + CMake + build tools, then run:
   ```bash
   ./native/build.sh
   ```

After startup on any OS, open **http://127.0.0.1:5173** and keep the launcher window open while using the app.

---

## How to operate

### 1. Creating a job in the web UI
1. Go to **Datasets** and upload or select an `.OSV` recording.
2. Set the time slice (`start` – `end` seconds).
3. Pick your engine:
   - **DroneToMap engine (faster, NVIDIA only):** C++/CUDA trainer; resolution, steps, and splat cap can be adjusted under **Advanced**.
   - **Spirula engine (highest quality, all supported GPUs):** pick a quality tier:

     | Tier | Resolution | Steps | Max splats | Approx. time (RTX 3050) |
     |---|---:|---:|---:|---:|
     | **Fast** | 1920 px | 3,750 | 1M | ~8 min |
     | **Standard** | 2560 px | 7,500 | 1M | ~22 min |
     | **Best** *(default)* | 2560 px | 30,000 | 2M | ~1h 40m |
     | **Maximum** | 3840 px | 50,000 | 3M | ~6h 40m |

   - Check **Filmed indoors** for indoor flights (extracts ~2× more keyframes).
4. Click **Launch Pipeline**. When complete, TSDF/ESDF collisions, hallway-safe OBB hitboxes, and 3D Hologram points are generated automatically (GPU on NVIDIA, CPU fallback elsewhere). On NVIDIA machines, haze removal, reliability map, floor plan PNG, re-flight plan, and fly-through video are also created.

### 2. Flying & using the V4 simulator tools
Open any finished scene and switch to **Simulator** (`Playback | Free Fly | Simulator`). A compact status pill below the switcher displays the active **Engine · Renderer (`CUDA`/`WebGL2`) · Physics (`ESDF · TSDF`/`Voxel`)**.

| Control | Action |
|---|---|
| `W A S D` | Move forward / left / back / right |
| `Q` / `E` | Turn yaw left / right |
| `Space` / `Ctrl` | Climb / descend |
| `C` | Cycle camera view (`FPV` / `Chase` / `LOS`) |
| `Tab` | Toggle Simulator Setup drawer (flight modes, physics, hitboxes) |
| `V` | Open side-by-side real 360° Photo Inspector |
| `R` | Return to nearest point on recorded path (Free Fly) |
| `X` / `N` | Measure 3D distance / pin a scene note (Playback, Free Fly) |
| **Crash Counter** | Debounced wall/ceiling/object contact & crash count + breakdown |
| **Minimap** | Expand whole-scene map, toggle North-Up ↔ Heading-Up, click to teleport |
| **Hitboxes** | Toggle **Outline** (strictly depth-occluded, zero X-Ray) or **Solid** (debug) |
| **3D Hologram** | Interactive dollhouse overview with Z-cutaway slider, Auto-Peel & Click-to-Fly |

Full key bindings and Xbox/DualSense controller layouts are in the [simulator guide](docs/SIMULATOR.md).

### 3. Command line & upgrading existing scenes (no re-training!)
The CLI binaries live in **`C:\d2m_cache\venv\Scripts`** (Windows) or **`~/d2m_cache/venv/bin`** (Linux/macOS).

```powershell
# Windows full pipeline (replace `d2m-train run ... --engine native` with `d2m-spirula train` for Spirula)
$clip = "C:\d2m_cache\extracted\clip"; $poses = "C:\d2m_cache\poses\clip"; $run = "C:\d2m_cache\runs\clip"

osv-extract extract "..\data\flight.OSV" --out $clip --start 0 --end 120 --resize 3840
d2m-pose solve "$clip\manifest.json" --out $poses
d2m-train run "$clip\manifest.json" --poses "$poses\poses.json" --drone-mask-path "$poses\drone_mask.npz" `
  --out $run --camera-mode single_lens --engine native
d2m-collision build $run --mode tsdf --extract-objects
d2m-collision hologram $run
```

Upgrade any **already-rendered** scene in seconds without re-training 3DGS:
```powershell
# Windows (GPU TSDF + ESDF + Surface Nets mesh + hallway-safe OBBs + 3D hologram)
C:\d2m_cache\venv\Scripts\d2m-collision.exe build <run_dir> --mode tsdf --extract-objects
C:\d2m_cache\venv\Scripts\d2m-collision.exe hologram <run_dir>
```
```bash
# macOS / Linux (add --cpu-only if no NVIDIA GPU; add --semantic-ai for optional OWLv2 object labels)
~/d2m_cache/venv/bin/d2m-collision build <run_dir> --mode tsdf --extract-objects --cpu-only
~/d2m_cache/venv/bin/d2m-collision hologram <run_dir>
```

Check available GPUs for Spirula with `d2m-spirula check`, and pick a specific card via `D2M_SPIRULA_DEVICE`. See the full [command reference](docs/CLI.md).

---

## Troubleshooting

- **New features / endpoints return 404 after pulling updates:** Restart the backend server so new FastAPI routes (`/esdf`, `/tsdf-mesh`, `/hologram-points`, `/floor-plan/meta`) are registered, and rebuild the frontend (`npm --prefix frontend run build` or restart `start.*`).
- **macOS says `start.command` cannot be opened:** Right-click → Open, or run `chmod +x start.sh start.command && bash start.sh` in Terminal.
- **Test browser WebGL2 rendering on an NVIDIA PC:** Append **`?render=browser`** to any scene URL, or start the backend with `CUDA_VISIBLE_DEVICES=-1`.
- **Spirula fails to initialize graphics:** Update your GPU driver and verify Vulkan 1.2 support via `d2m-spirula check`. Integrated Intel/AMD GPUs work but run much slower than dedicated GPUs or Apple Silicon.
- **Port `5173` or `8000` already in use:** Close the previous launcher window or stop the existing process before restarting.
- **Slow or missing `native` option on Windows/Linux:** Ensure CUDA 12.8 + CMake + C++ toolchain are installed and `native\build.ps1` (or `native/build.sh`) finished cleanly.
- **Non-ASCII path errors:** Move the repo to a plain English path (e.g., `C:\DroneToMap` or `~/DroneToMap`).

---

## Tests

```powershell
# Python (unit, math, API, TSDF/ESDF, Spirula, CPU pick)
C:\d2m_cache\venv\Scripts\python.exe -m pytest

# Website (Vitest + TypeScript + production build)
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build

# C++ engine vs gsplat/PyTorch (NVIDIA GPU + native build required)
$env:PYTHONPATH = 'src'
C:\d2m_cache\venv\Scripts\python.exe -m pytest native/tests
```

On Linux/macOS replace `C:\d2m_cache\venv\Scripts\python.exe` with `~/d2m_cache/venv/bin/python`. See [testing](docs/TESTING.md).

---

## Limitations

- Fine indoor detail is still soft (~30% of the finest photo detail survives in the model).
- Surfaces within ~1 m of the camera are the softest; walls very close to the flight path can be sparse.
- The C++/CUDA engine does not yet include a sky model; long flights train in separate parts.
- Moving people, glass, and swaying trees are not modelled reliably.
- Optional `--semantic-ai` (OWLv2) downloads open-source weights on first run and skips cleanly when offline.

---

## Documentation

See the full [documentation index](docs/README.md). Recommended starting points:
- [Architecture](docs/ARCHITECTURE.md)
- [Command reference](docs/CLI.md)
- [Testing](docs/TESTING.md)
- [API schema](docs/api/openapi.json) (interactive Swagger at `http://127.0.0.1:8000/docs`)
- [Engine report](docs/ENGINE_REPORT_HE.md) & [Conclusions](docs/CONCLUSIONS_HE.md) (Hebrew)
- [Contributing](CONTRIBUTING.md)

---

## Authors

- **Ohad Ben Nun** ([@ohad-BN](https://github.com/ohad-BN)): Python pipeline, server, website, simulator, V4 features (Crash Counter, Minimap, 3D Hologram, TSDF/ESDF physics, occluded outlines)
- **Einav Shlomov** ([@EinavSlomov](https://github.com/EinavSlomov)): C++/CUDA native engine, Spirula Studio integration, cross-OS support, Spark browser renderer, reconstruction quality

## Third-party software

- [Spirula Studio](https://github.com/harry7557558/spirula-studio) (GPL-3.0) runs strictly as a separate downloaded program; none of its source code is part of this repository.
- Browser WebGL2 rendering uses [Spark](https://sparkjs.dev) (MIT licence) and [Three.js](https://threejs.org) (MIT licence).
