# DroneToMap

[![Tests](https://github.com/ohad-BN/DroneToMap/actions/workflows/tests.yml/badge.svg)](https://github.com/ohad-BN/DroneToMap/actions/workflows/tests.yml)

DroneToMap turns a 360° video from a DJI Avata 360 drone into a 3D scene, and lets you fly through it in a
browser-based flight simulator. It works from the drone's raw `.OSV` file on a single laptop GPU.

- **Reconstruction.** Finds the camera positions from both fisheye lenses and the flight data, without DJI Studio
  or COLMAP, and trains a [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) model.
- **Two training engines.** A Python reference (PyTorch and gsplat) and a C++/CUDA engine written for this project.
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
    C --> D["Train the 3D model<br/>Python or C++/CUDA"]
    D --> E["Build the<br/>collision grid"]
    E --> F["View and fly<br/>in the browser"]
```

[Architecture](docs/ARCHITECTURE.md) describes every part, with class and sequence diagrams.

## Getting started

### Requirements

- Windows 10 or 11 and an NVIDIA RTX GPU with at least 6 GB
- Python 3.10-3.12, Node.js LTS, and `ffmpeg` on the `PATH`
- A `.OSV` recording in `..\data\` or `data\`, or in the folder named by `D2M_DATA_DIR`
- For the C++ engine: CUDA Toolkit 12.8, Visual Studio 2022 Build Tools (C++), CMake and Ninja

Clone into a path of plain English characters: the CUDA compiler fails on others.

### Install and open

Double-click `start.bat` in the project folder. The first time, it offers to install what is missing; after that it
starts the servers and opens the website. Keep its window open while you work. The C++ engine is built separately, with
`native\build.ps1`.

The same steps by hand:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1    # environment in C:\d2m_cache\venv
powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1    # checks the GPU and the tools
native\build.ps1                                                  # the C++ engine; repeat after updating the code
.\start.bat                                                       # website and server
```

The website opens at http://127.0.0.1:5173 and the API documentation at http://127.0.0.1:8000/docs. Upload a
recording, choose a time range, and follow the job until its scene can be opened. The website
trains with the C++ engine when it is built, and otherwise says so and uses the slower Python one.

### From the command line

The commands are in `C:\d2m_cache\venv\Scripts`.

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

The code is original and follows published methods, cited in the reports. [Spirula Studio](https://github.com/harry7557558/spirula-studio)
(GPL-3.0) inspired the C++ engine's design and serves as a benchmark; none of its code is used here.
