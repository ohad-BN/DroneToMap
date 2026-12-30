#!/usr/bin/env bash
# Builds the C++/CUDA engine on Linux for the card in this computer. Needs an NVIDIA card, the CUDA Toolkit 12.x,
# CMake 3.25 or newer and a C++20 compiler. Windows: build.ps1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${D2M_NATIVE_BUILD:-${D2M_CACHE_DIR:-$HOME/d2m_cache}/native_build}"
NVCC="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
[ -x "$NVCC" ] || { echo "nvcc not found: install the CUDA Toolkit 12.8." >&2; exit 1; }
command -v cmake >/dev/null 2>&1 || { echo "cmake not found: sudo apt-get install cmake" >&2; exit 1; }
cmake -S "$HERE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_COMPILER=$NVCC" "-DCMAKE_CUDA_ARCHITECTURES=${D2M_CUDA_ARCHITECTURES:-native}"
cmake --build "$BUILD" --parallel
