# Testing

| Suite | Command | Needs |
|---|---|---|
| Python | `python -m pytest` | Tests that need a GPU, a recording or finished runs skip themselves when it is missing |
| Website | `npm --prefix frontend test` | Node.js |
| Website types and build | `npm --prefix frontend run build` | Node.js |
| Python style | `ruff check` | `pip install -e .[dev]` |
| Website style | `npm --prefix frontend run lint` | Node.js |
| C++ engine | `python -m pytest native/tests` with `PYTHONPATH=src` | NVIDIA GPU and a build from `native\build.ps1` |

`python` is `C:\d2m_cache\venv\Scripts\python.exe`. To measure coverage, add `--cov=d2m`.

## What GitHub checks

[tests.yml](../.github/workflows/tests.yml) runs the tests and style checks on every pull request and on pushes to the shared
branches. It also installs and starts the project on fresh Linux, Mac and Windows
computers without NVIDIA, with the scripts that users run. Its machines have no GPU, so the GPU tests and the C++ engine must be run on a computer that has
one before merging a change to training or rendering.

## Layout

| Folder | Checks |
|---|---|
| `tests/unit` | One module at a time: parsing, matching, selection, training recipes, file formats, commands |
| `tests/math` | Geometry against known answers: rotations, lens projection, bundle adjustment, collision grids |
| `tests/api` | Endpoints, job queue, uploads, WebSocket protocol, path security |
| `tests/cuda` | GPU memory limits, training and rendering on the GPU |
| `tests/integration` | Real recordings and finished runs, and scene files passed between parts |
| `native/tests` | The C++ engine's images, gradients and updates against gsplat and PyTorch |
| `frontend/src/**/__tests__` | Flight physics, collisions, courses, camera maths, live connection, pages and panels |

## Coverage

79% of the Python lines on 29 December 2026, without `tests/cuda` and with the CUDA kernels off. The least covered modules:

| Module | Why |
|---|---|
| `cli/pose_solve.py`, `cli/train_gs.py` | Whole-pipeline commands, exercised by real runs; their building blocks are tested |
| `cuda_ops`, `foveated/benchmark.py` | Need a GPU; covered by GPU tests and benchmark runs |
| `depth`, `cli/warp_demo.py` | Early experiments that the current pipeline skips |
| `check_env.py` | Reports on the installation itself |

On the website, the main viewer page and the drawing on its canvases are checked by hand, because the test environment has no WebGL.
To see the site as on a computer without NVIDIA, start the server with `CUDA_VISIBLE_DEVICES=-1`, or add `?render=browser` to a
scene's address to have the browser draw it (Spark WebGL2 + `SimOverlay3D` occluded outlines, `CrashBadge`, `SceneMinimap`, and `HologramOverview3D` all stay active).

### Key V4 / M4.6–M4.8 Suites
- **Backend:** `test_tsdf_esdf.py` (TSDF floater carving, ESDF `int8` round-trip, Surface Nets `D2MM`), `test_depth_consensus.py`, `test_object_extractor.py` (hallway purity gates), `test_semantic_labeler.py`, `test_hologram_points.py`, `test_tsdf_esdf_api.py`, `test_floor_plan_meta_api.py`, `test_spirula.py`, `test_cpu_pick.py`.
- **Frontend:** `esdfCollision.test.ts` (trilinear interpolation + 45° angled wall slide + `D2MM`), `hitboxShaders.test.ts` (depth-prepass + occluded outlines), `HitboxLegend.test.tsx`, `crashTracker.test.ts`, `minimapModel.test.ts`, `hologramModel.test.ts`, `EnginePicker.test.tsx`, `browserRenderer.test.ts`.

## Quality of the models

Tests do not show whether a model looks good. Every training run therefore holds out about one keyframe in ten, renders those
views and stores PSNR and SSIM in `train_summary.json`, with a side-by-side image in `eval_comparison.jpg`. A change to
training is accepted only after comparing these on the same clip.
