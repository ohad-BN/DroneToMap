# DroneToMap

[![Tests](https://github.com/ohad-BN/DroneToMap/actions/workflows/tests.yml/badge.svg)](https://github.com/ohad-BN/DroneToMap/actions/workflows/tests.yml)

DroneToMap turns a 360° video from a DJI Avata 360 drone into a 3D scene, and lets you fly through it in a
browser-based flight simulator. It works from the drone's raw `.OSV` file, on your own Windows, Linux or Mac computer.

- **Reconstruction.** Finds the camera positions from both fisheye lenses and the flight data, without DJI Studio
  or COLMAP, and trains a [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) model.
- **Two engines to choose from.** Our own C++/CUDA engine, which is faster and needs an NVIDIA card, or the official
  [Spirula Studio](https://github.com/harry7557558/spirula-studio), which takes longer, aims for the highest quality and
  runs on NVIDIA, AMD, Intel and Apple graphics. An older Python engine stays as a reference.
- **Flight simulator.** Drone physics, collisions with the real walls, race courses, and Xbox and DualSense controllers.
- **Honest comparison.** Pause anywhere and turn the original 360° photo and the 3D model side by side.

## Results

A 120-second outdoor flight (195 m, 376 keyframes). The scores compare rendered images with photos that were kept
out of training; higher is better.

| Engine | GPU | Training | PSNR | SSIM | Peak GPU memory |
|---|---|---:|---:|---:|---:|
| C++/CUDA, current | RTX 3050 Laptop | 18.7 min | **23.86 dB** | **0.781** | **1,462 MB** |
| C++/CUDA, before error-guided growth | RTX 4070 Laptop | **4.3 min** | 23.61 dB | 0.770 | 1,492 MB |
| C++/CUDA, before error-guided growth | RTX 3050 Laptop | 19.8 min | 23.63 dB | 0.770 | 1,490 MB |
| Python with CUDA kernels | RTX 4070 Laptop | 22.5 min | 22.28 dB | 0.737 | 4,368 MB |
| Python with CUDA kernels | RTX 3050 Laptop | 40.5 min | 22.40 dB | 0.741 | 3,483 MB |

The Python run on the RTX 4070 also trained its sky and local-colour models, which the others left out.
On a 60-second indoor clip the C++/CUDA engine scores 24.77 dB / 0.838, the Python one 21.55 dB / 0.801.
The method, more measurements and a comparison with Spirula Studio are in the
[engine report](docs/ENGINE_REPORT_HE.md) (Hebrew); the Python engine has its own
[benchmark report](docs/V2_BENCHMARK_REPORT.md).

## How it works

```mermaid
flowchart LR
    A[".OSV recording"] --> B["Extract keyframes<br/>and flight data"]
    B --> C["Solve camera<br/>positions"]
    C --> D["Train the 3D model<br/>C++/CUDA or Spirula"]
    D --> E["Build the<br/>collision grid"]
    E --> F["View and fly<br/>in the browser"]
```

[Architecture](docs/ARCHITECTURE.md) describes every part, with class and sequence diagrams.

## Getting started

### Can my computer run it?

| Computer | Our engine (fast) | Spirula engine (best quality) | Viewing and flying |
|---|:---:|:---:|:---:|
| Windows 10 or 11, NVIDIA card | Yes | Yes | Yes |
| Windows 10 or 11, AMD or Intel graphics | No | Yes | Yes |
| Linux, NVIDIA card | Yes | Yes | Yes |
| Linux, AMD or Intel graphics | No | Yes | Yes |
| Mac with an Apple chip (M1 or newer), macOS 13 or newer | No | Yes | Yes |
| Mac with an Intel processor | No | No | No |
| Windows on an ARM processor | No | No | Not tested |

Spirula's Linux version is built on Ubuntu 24.04; older systems may lack libraries it needs. Every computer trains by itself:
nothing is sent to a server. Complete trainings have been run on Windows so far; on Linux and Mac, automatic tests
check the installation, the camera solving code and the website, but not yet a full training on a real graphics card.
Our engine's own tests also pass on Linux with an NVIDIA card (Ubuntu 24.04 inside Windows).

### Minimum requirements

| | Minimum | Recommended |
|---|---|---|
| Graphics card | One that supports Vulkan 1.2, with 4 GB | Separate card with 6 GB or more, or an Apple chip |
| For our C++/CUDA engine | NVIDIA RTX with 6 GB | |
| Memory | 8 GB | 16 GB |
| Free disk space | 20 GB | 50 GB |
| Browser | A current Chrome, Edge, Firefox or Safari | |

Update the graphics driver before the first use. The website checks the computer and says so when it is too weak to train,
or will be slow. Graphics built into an Intel or AMD processor work, but take many times longer.

### Install and open

Clone into a path of plain English characters, and put the `.OSV` recording in `data/` inside the project
(or in the folder named by `D2M_DATA_DIR`), or upload it on the website. Then:

| System | What to do |
|---|---|
| Windows | Install Python 3.12, Node.js LTS and ffmpeg (commands below), then double-click `start.bat` |
| Linux | Run `./start.sh` in a terminal; it shows the command that installs what is missing |
| Mac | Install [Homebrew](https://brew.sh), then double-click `start.command` |

```powershell
winget install Python.Python.3.12
winget install OpenJS.NodeJS.LTS
winget install Gyan.FFmpeg
```

The first start offers to install the rest, including Spirula Studio, which is downloaded from its official release and checked
against its published checksum. After that it starts the servers and opens the website at http://127.0.0.1:5173. Keep its window
open while you work. If a Mac refuses to open `start.command`, run `bash start.sh` in a terminal.

The C++ engine is built separately, on computers with an NVIDIA card. It needs the CUDA Toolkit 12.8 and CMake; on Windows also
Visual Studio 2022 Build Tools (C++) and Ninja. Run `native\build.ps1` on Windows or `native/build.sh` on Linux, again after updating
the code. Until it is built, the website trains with Spirula.

Upload a recording, choose a time range, an engine and a quality, and follow the job until its scene can be opened.
Without an NVIDIA card, scenes are drawn by the browser, and haze removal, the reliability map, floor plan, re-flight plan and
fly-through video are skipped.

### From the command line

The commands are in `C:\d2m_cache\venv\Scripts`, or `~/d2m_cache/venv/bin` on Linux and Mac. For Spirula, use
`d2m-spirula train` instead of `d2m-train run`, and `d2m-spirula check` to see which graphics cards it can use.

```powershell
$clip = "C:\d2m_cache\extracted\clip"; $poses = "C:\d2m_cache\poses\clip"; $run = "C:\d2m_cache\runs\clip"

osv-extract extract "..\data\flight.OSV" --out $clip --start 0 --end 120 --resize 3840
d2m-pose solve "$clip\manifest.json" --out $poses
d2m-train run "$clip\manifest.json" --poses "$poses\poses.json" --drone-mask-path "$poses\drone_mask.npz" `
  --out $run --camera-mode single_lens --engine native
d2m-collision build $run
```

Restart the website and the new scene appears in the list. The [command reference](docs/CLI.md) covers the Python
engine's recipe, long flights, rendering benchmarks and the quality tiers.

### Flying

Open a scene and choose **Simulator**. `W A S D` moves, `Q E` turns, `Space` and `Ctrl` climb and descend, `V` opens
the real 360° photo, and `C` changes the camera. The [demo guide](docs/milestones/V3_DEMO_PLAYBOOK.md) lists all keys and
the controller layout.

## Tests

```powershell
C:\d2m_cache\venv\Scripts\python.exe -m pytest                  # Python
npm --prefix frontend test                                      # website
$env:PYTHONPATH = 'src'
C:\d2m_cache\venv\Scripts\python.exe -m pytest native/tests     # C++ engine, against gsplat and PyTorch
```

GitHub runs everything that needs no GPU on each pull request. See [testing](docs/TESTING.md).

## Limitations

- Fine detail is still soft: indoors, about 30% of the finest detail in the photos survives in the model.
- Surfaces within about a metre of the camera are the softest, and walls very close to the flight path can be missing.
- The C++ engine has no sky model yet, and long flights are reconstructed in separate parts.
- Results come from two clips of one flight. Moving people, glass and swaying trees are not modelled.

## Documentation

The [index](docs/README.md) lists every document. Start with the [architecture](docs/ARCHITECTURE.md), the
[engine report](docs/ENGINE_REPORT_HE.md) and the [conclusions](docs/CONCLUSIONS_HE.md) (both in Hebrew).
To work on the code, see [contributing](CONTRIBUTING.md).

## Authors

- **Ohad Ben Nun** ([@ohad-BN](https://github.com/ohad-BN)): Python pipeline, server, website and simulator
- **Einav Shlomov** ([@EinavSlomov](https://github.com/EinavSlomov)): C++/CUDA engine and reconstruction quality

## Third-party engine

[Spirula Studio](https://github.com/harry7557558/spirula-studio) by harry7557558 is free software under the GPL-3.0 licence. It is
offered here as it is: the installer downloads the official program to your computer, and DroneToMap starts it as a separate
program. None of its code is part of this repository. Its design also inspired our C++ engine, whose code is original and follows
published methods, cited in the reports. The browser draws scenes with [Spark](https://sparkjs.dev) (MIT licence).
