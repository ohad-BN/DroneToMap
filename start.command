#!/usr/bin/env bash
# Double-click on a Mac to open DroneToMap.
cd "$(dirname "$0")" || exit 1
# Finder starts this without the folder that Homebrew installs into
export PATH="/opt/homebrew/bin:$PATH"
bash start.sh
echo
read -r -p "Press Enter to close this window."
