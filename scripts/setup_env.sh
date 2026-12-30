#!/usr/bin/env bash
# Installs DroneToMap on Linux or macOS. Safe to run again: finished steps are skipped.
# D2M_CACHE_DIR chooses where the environment, recordings' working files and results go (default: ~/d2m_cache).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="${D2M_CACHE_DIR:-$HOME/d2m_cache}"
VENV="$CACHE/venv"
OS="$(uname -s)"
ARCH="$(uname -m)"

say() { printf '\n== %s\n' "$*"; }
stop() { printf '\nThe installation stopped: %s\n' "$*" >&2; exit 1; }

echo "=== DroneToMap setup ($OS $ARCH) ==="
echo "Project : $REPO"
echo "Cache   : $CACHE"
case "$OS" in
  Darwin)
    [ "$ARCH" = arm64 ] || stop "a Mac with an Apple chip (M1 or newer) is needed. Neither engine runs on Intel Macs."
    [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 13 ] || stop "macOS 13 or newer is needed; this is $(sw_vers -productVersion)." ;;
  Linux) ;;
  *) stop "$OS is not supported. On Windows, use start.bat." ;;
esac
case "$CACHE" in *[!A-Za-z0-9_./-]*) stop "the folder $CACHE has a space or a special character. Set D2M_CACHE_DIR to another one." ;; esac

find_python() {
  for name in python3.12 python3.11 python3.10 python3 /opt/homebrew/opt/python@3.12/bin/python3.12; do
    if command -v "$name" >/dev/null 2>&1 &&
      "$name" -c 'import sys, venv, ensurepip; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))' 2>/dev/null; then
      command -v "$name"
      return 0
    fi
  done
  return 1
}
export PATH="$CACHE/node/bin:$PATH"
node_ok() { command -v npm >/dev/null 2>&1 && node -e 'process.exit(+process.versions.node.split(".")[0] < 20 ? 1 : 0)' 2>/dev/null; }

# Many systems offer an older Node.js than the website needs, so the official one goes into the cache folder
install_node() {
  local url=https://nodejs.org/dist/latest-v22.x system=linux chip=x64 work name sum
  [ "$OS" = Darwin ] && system=darwin
  case "$ARCH" in arm64 | aarch64) chip=arm64 ;; esac
  work="$(mktemp -d)"
  curl -fsSL "$url/SHASUMS256.txt" -o "$work/sums" || return 1
  name="$(awk -v end="-$system-$chip.tar.gz" 'substr($2, length($2) - length(end) + 1) == end {print $2}' "$work/sums")"
  sum="$(awk -v name="$name" '$2 == name {print $1}' "$work/sums")"
  [ -n "$name" ] && curl -fL --progress-bar "$url/$name" -o "$work/$name" || return 1
  if command -v sha256sum >/dev/null 2>&1; then echo "$sum  $work/$name" | sha256sum -c - >/dev/null || return 1
  else echo "$sum  $work/$name" | shasum -a 256 -c - >/dev/null || return 1; fi
  rm -rf "$CACHE/node" && mkdir -p "$CACHE/node" && tar -xzf "$work/$name" -C "$CACHE/node" --strip-components 1
  hash -r # forget where the older one was
  rm -rf "$work"
}
vulkan_ok() { [ "$OS" = Darwin ] || PATH="$PATH:/usr/sbin:/sbin" ldconfig -p 2>/dev/null | grep libvulkan.so.1 >/dev/null; }
# Spirula Studio is one program with its window, so it needs the OpenGL library even when no window opens
opengl_ok() { [ "$OS" = Darwin ] || PATH="$PATH:/usr/sbin:/sbin" ldconfig -p 2>/dev/null | grep libOpenGL.so.0 >/dev/null; }

NVIDIA=no
if [ "$OS" = Linux ] && [ "$ARCH" = x86_64 ] && nvidia-smi -L >/dev/null 2>&1; then NVIDIA=yes; fi
# Compiling for the NVIDIA card: our engine, and gsplat on its first use
compiler_ok() {
  [ "$NVIDIA" = no ] || { command -v g++ && command -v cmake &&
    "$(find_python)" -c 'import os, sys, sysconfig; sys.exit(not os.path.exists(sysconfig.get_path("include") + "/Python.h"))'; } >/dev/null 2>&1
}

missing=()
find_python >/dev/null || missing+=("Python 3.10, 3.11 or 3.12")
command -v curl >/dev/null 2>&1 || missing+=("curl")
{ command -v ffmpeg && command -v ffprobe; } >/dev/null 2>&1 || missing+=("ffmpeg")
vulkan_ok || missing+=("the Vulkan library")
opengl_ok || missing+=("the OpenGL library")
compiler_ok || missing+=("a C++ compiler, CMake and the Python headers (for the NVIDIA card)")
if [ ${#missing[@]} -gt 0 ]; then
  say "Missing programs:"
  printf '   - %s\n' "${missing[@]}"
  command=""
  if [ "$OS" = Darwin ]; then
    command -v brew >/dev/null 2>&1 || stop "install Homebrew first (https://brew.sh), then run this again."
    command="brew install python@3.12 ffmpeg"
  elif command -v apt-get >/dev/null 2>&1; then
    command="sudo apt-get update && sudo apt-get install -y python3 python3-venv curl ffmpeg libvulkan1 mesa-vulkan-drivers libopengl0"
    [ "$NVIDIA" = no ] || command="$command g++ cmake python3-dev"
  elif command -v dnf >/dev/null 2>&1; then
    command="sudo dnf install -y python3.12 curl ffmpeg-free vulkan-loader mesa-vulkan-drivers libglvnd-opengl"
    [ "$NVIDIA" = no ] || command="$command gcc-c++ cmake python3.12-devel"
  elif command -v pacman >/dev/null 2>&1; then
    stop "install them with pacman, then run this again."
  fi
  [ -n "$command" ] || stop "install them with your system's package manager, then run this again."
  echo "This command installs them:"
  echo "   $command"
  answer=n
  if [ "${D2M_YES:-}" = 1 ]; then answer=y; elif [ -t 0 ]; then read -r -p "Run it now? [y/N] " answer; fi
  case "$answer" in y | Y) eval "$command" ;; *) stop "run that command, then start again." ;; esac
  find_python >/dev/null || stop "Python 3.10 to 3.12 is still missing. Your system may offer another version only; see https://www.python.org/downloads."
fi

free_gb="$(($(df -Pk "$HOME" | awk 'NR==2 {print $4}') / 1024 / 1024))"
[ "$free_gb" -ge 20 ] || echo "Warning: only $free_gb GB free; 20 GB or more is recommended."

mkdir -p "$CACHE"
export PIP_CACHE_DIR="$CACHE/pip_cache" TORCH_EXTENSIONS_DIR="$CACHE/torch_ext" # launch_app.sh uses the same one
export PATH="$VENV/bin:$PATH" # gsplat looks for ninja there
PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
  say "Creating the Python environment"
  "$(find_python)" -m venv "$VENV"
fi
"$PY" -m pip install --quiet --upgrade pip wheel "setuptools>=68"

if [ "$NVIDIA" = yes ]; then want=cuda; elif [ "$OS" = Linux ]; then want=cpu; else want=any; fi
have="$("$PY" -c 'import torch; print("cuda" if torch.version.cuda else "cpu")' 2>/dev/null || true)"
if [ -z "$have" ] || { [ "$want" != any ] && [ "$have" != "$want" ]; }; then
  say "Installing PyTorch ($([ "$NVIDIA" = yes ] && echo "for the NVIDIA card" || echo "without NVIDIA"))"
  case "$want" in
    cuda) "$PY" -m pip install "torch==2.7.1+cu128" --index-url https://download.pytorch.org/whl/cu128 ;;
    cpu) "$PY" -m pip install "torch==2.7.1+cpu" --index-url https://download.pytorch.org/whl/cpu ;;
    any) "$PY" -m pip install "torch==2.7.1" ;;
  esac
fi

say "Installing DroneToMap"
"$PY" -m pip install --quiet -e "$REPO[api,pose,dev]"

if [ "$NVIDIA" = yes ]; then
  if ! "$PY" -c "import gsplat" 2>/dev/null; then
    say "Installing gsplat (drawing scenes on the NVIDIA card)"
    "$PY" -m pip install "gsplat==1.5.3" || true
  fi
  # On Linux gsplat compiles itself the first time it draws, which needs the CUDA Toolkit
  if ! "$PY" -c "import sys; from d2m.check_env import run_gsplat_smoke_test as t; r = t(); print(r['detail']); sys.exit(not r['ok'])"; then
    "$PY" -m pip uninstall -y gsplat >/dev/null 2>&1 || true
    echo "gsplat does not work here (it needs the CUDA Toolkit 12.8), so your browser will draw the scenes. Nothing else is affected."
  fi
  if command -v nvcc >/dev/null 2>&1 || [ -x /usr/local/cuda/bin/nvcc ]; then
    say "Building the C++/CUDA engine"
    bash "$REPO/native/build.sh" || echo "The C++/CUDA engine was not built (reason above); training will use Spirula."
  else
    echo "The C++/CUDA engine needs the CUDA Toolkit 12.8 (https://developer.nvidia.com/cuda-12-8-0-download-archive)."
    echo "Until it is installed and native/build.sh is run, training uses Spirula."
  fi
fi

if ! node_ok; then
  say "Installing Node.js (for the website)"
  install_node && node_ok || stop "Node.js could not be downloaded. Install version 20 or newer from https://nodejs.org and run this again."
fi

say "Installing the website"
# Loading one compiled part shows whether an earlier installation fits this version of Node.js
(cd "$REPO/frontend" && { node -e 'require("@tailwindcss/oxide")' 2>/dev/null || npm ci --no-audit --no-fund; })

say "Downloading Spirula Studio and checking this computer"
D2M_CACHE_DIR="$CACHE" "$PY" -m d2m.cli.spirula install || echo "Spirula Studio was not installed (reason above)."
D2M_CACHE_DIR="$CACHE" "$PY" -m d2m.cli.spirula check || true

printf '\n=== Setup complete ===\n'
