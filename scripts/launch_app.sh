#!/usr/bin/env bash
# Starts DroneToMap on Linux or macOS and opens the browser. Ctrl+C, or closing the window, stops it.
# --no-browser leaves the browser closed.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export D2M_CACHE_DIR="${D2M_CACHE_DIR:-$HOME/d2m_cache}"
export PATH="$D2M_CACHE_DIR/node/bin:$D2M_CACHE_DIR/venv/bin:$PATH" TORCH_EXTENSIONS_DIR="$D2M_CACHE_DIR/torch_ext"
export HF_HOME="$D2M_CACHE_DIR/hf_cache" PYTHONPATH="$REPO/src"
# Recordings: D2M_DATA_DIR, else ../data, else data/ inside the project
if [ -z "${D2M_DATA_DIR:-}" ] && [ ! -d "$REPO/../data" ] && [ -d "$REPO/data" ]; then export D2M_DATA_DIR="$REPO/data"; fi
PY="$D2M_CACHE_DIR/venv/bin/python"
API="http://127.0.0.1:8000"
SITE="http://127.0.0.1:5173"

open_site() {
  [ "${1:-}" = "--no-browser" ] && return
  if [ "$(uname -s)" = Darwin ]; then open "$SITE"; else xdg-open "$SITE" >/dev/null 2>&1 || echo "Open $SITE in your browser."; fi
}
answers() { curl -sf -m 2 "$1" >/dev/null 2>&1; }

if answers "$API/api/health" && curl -sf -m 2 "$SITE" 2>/dev/null | grep -q DroneToMap; then
  echo "DroneToMap is already running at $SITE"
  open_site "${1:-}"
  exit 0
fi
for port in 8000 5173; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "Port $port is used by another program. Close it and start again." >&2
    exit 1
  fi
done

"$PY" -m d2m.check_env --no-smoke

pids=()
cleanup() {
  trap - EXIT INT TERM HUP
  echo "Stopping DroneToMap..."
  for pid in ${pids[@]+"${pids[@]}"}; do kill -TERM "-$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 0' INT TERM HUP
set -m # each server in a process group of its own, so that all of it can be stopped

"$PY" -m d2m.cli.serve_api serve --host 127.0.0.1 --port 8000 &
pids+=($!)
(cd "$REPO/frontend" && exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort) &
pids+=($!)

for _ in $(seq 120); do
  for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || { echo "DroneToMap did not start; the reason is above." >&2; exit 1; }; done
  if answers "$API/api/health" && answers "$SITE"; then
    echo "DroneToMap is running at $SITE. Keep this window open; press Ctrl+C to stop."
    open_site "${1:-}"
    while kill -0 "${pids[0]}" 2>/dev/null && kill -0 "${pids[1]}" 2>/dev/null; do sleep 1; done
    echo "One of the servers stopped; the reason is above." >&2
    exit 1
  fi
  sleep 0.5
done
echo "DroneToMap did not answer in time." >&2
exit 1
