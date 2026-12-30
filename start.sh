#!/usr/bin/env bash
# Opens DroneToMap on Linux: ./start.sh   (macOS: double-click start.command; Windows: start.bat)
# The first run on a computer offers to install what is missing.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
CACHE="${D2M_CACHE_DIR:-$HOME/d2m_cache}"
if ! "$CACHE/venv/bin/python" -c "import d2m, fastapi, torch" 2>/dev/null || [ ! -d frontend/node_modules ]; then
  echo "DroneToMap is not installed on this computer yet. Installing downloads up to several GB."
  answer=n
  if [ "${D2M_YES:-}" = 1 ]; then answer=y; else read -r -p "Install now? [y/N] " answer; fi
  case "$answer" in y | Y) ;; *) exit 0 ;; esac
  bash scripts/setup_env.sh || exit 1
fi
exec bash scripts/launch_app.sh "$@"
