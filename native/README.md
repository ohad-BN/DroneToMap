# Native engine

C++20 / CUDA implementation of the DroneToMap pipeline. It reads and writes the same files as the
Python version in `src/d2m`, which stays the reference: every module here must match it numerically
before it replaces anything.

## Build and test

Needs Visual Studio 2022 Build Tools (C++), CUDA Toolkit 12.8, CMake and Ninja.

```powershell
native\build.ps1                                    # output: C:\d2m_cache\native_build\bin
C:\d2m_cache\native_build\bin\d2m.exe info
$env:PYTHONPATH = 'src'
C:\d2m_cache\venv\Scripts\python.exe -m pytest native/tests -q
C:\d2m_cache\venv\Scripts\python.exe native/tests/bench_image_loss.py
```

## Layout

| Path | Contents |
|---|---|
| `include/d2m/native.h` | C interface, also used by the parity tests |
| `src/core` | errors, CUDA helpers, device info |
| `src/kernels` | GPU kernels |
| `app` | the `d2m` command |
| `tests` | parity tests against `src/d2m`, and benchmarks |

## Sources

Code here is written for this project from published methods or taken from permissively licensed
projects, listed below. Spirula Studio (GPL-3.0) inspires the architecture; none of its code may be
copied or translated here.

| Module | Basis |
|---|---|
| `kernels/image_loss.cu` | SSIM: Wang et al., 2004; gradient derived in the file |
