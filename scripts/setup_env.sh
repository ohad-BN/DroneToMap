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
node_ok() { command -v npm >/dev/null 2>&1 && node -e 'process.exit(+process.versions.node.split(".")[0] < 18)' 2>/dev/null; }
vulkan_ok() { [ "$OS" = Darwin ] || PATH="$PATH:/usr/sbin:/sbin" ldconfig -p 2>/dev/null | grep libvulkan.so.1 >/dev/null; }

missing=()
find_python >/dev/null || missing+=("Python 3.10, 3.11 or 3.12")
node_ok || missing+=("Node.js 18 or newer")
{ command -v ffmpeg && command -v ffprobe; } >/dev/null 2>&1 || missing+=("ffmpeg")
vulkan_ok || missing+=("the Vulkan library")
if [ ${#missing[@]} -gt 0 ]; then
  say "Missing programs:"
  printf '   - %s\n' "${missing[@]}"
  command=""
  if [ "$OS" = Darwin ]; then
    command -v brew >/dev/null 2>&1 || stop "install Homebrew first (https://brew.sh), then run this again."
    command="brew install python@3.12 node ffmpeg"
  elif command -v apt-get >/dev/null 2>&1; then
    command="sudo apt-get update && sudo apt-get install -y python3 python3-venv nodejs npm ffmpeg libvulkan1 mesa-vulkan-drivers"
  elif command -v dnf >/dev/null 2>&1; then
    command="sudo dnf install -y python3.12 nodejs npm ffmpeg-free vulkan-loader mesa-vulkan-drivers"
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
  node_ok || stop "Node.js 18 or newer is still missing; see https://nodejs.org."
fi

free_gb="$(($(df -Pk "$HOME" | awk 'NR==2 {print $4}') / 1024 / 1024))"
[ "$free_gb" -ge 20 ] || echo "Warning: only $free_gb GB free; 20 GB or more is recommended."

mkdir -p "$CACHE"
export PIP_CACHE_DIR="$CACHE/pip_cache" TORCH_EXTENSIONS_DIR="$CACHE/torch_ext"
PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
  say "Creating the Python environment"
  "$(find_python)" -m venv "$VENV"
fi
"$PY" -m pip install --quiet --upgrade pip wheel "setuptools>=68"

NVIDIA=no
if [ "$OS" = Linux ] && [ "$ARCH" = x86_64 ] && nvidia-smi -L >/dev/null 2>&1; then NVIDIA=yes; fi
if [ "$NVIDIA" = yes ]; then want=cuda; elif [ "$OS" = Linux ]; then want=cpu; else want=any; fi
have="$("$PY" -c 'import torch; print("cuda" if torch.version.cuda else "cpu")' 2>/dev/null || true)"
if [ -z "$have" ] || { [ "$want" != any ] && [ "$have" != "$want" ]; }; then
  say "Installing PyTorch ($([ "$NVIDIA" = yes ] && echo "for the NVIDIA card" || echo "without NVIDIA"))"
  case "$want" in
    cuda) "$PY" -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128 ;;
    cpu) "$PY" -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cpu ;;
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

say "Installing the website"
if [ ! -d "$REPO/frontend/node_modules" ]; then (cd "$REPO/frontend" && npm ci --no-audit --no-fund); fi

say "Downloading Spirula Studio and checking this computer"
D2M_CACHE_DIR="$CACHE" "$PY" -m d2m.cli.spirula install || echo "Spirula Studio was not installed (reason above)."
D2M_CACHE_DIR="$CACHE" "$PY" -m d2m.cli.spirula check || true

printf '\n=== Setup complete ===\n'
