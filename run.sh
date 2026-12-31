#!/bin/bash
# One command (Mac): ./run.sh   — installs everything needed, opens Web UI.
set -e
cd "$(dirname "$0")"
echo "=== Telugu Real-Motion Video (Mac) one-command setup + launch ==="
if ! command -v python3 >/dev/null 2>&1; then
  echo "Installing Python via Homebrew..."; brew install python@3.12
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Installing ffmpeg via Homebrew..."; brew install ffmpeg
fi
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
ARGS=()
for a in "$@"; do
  if [ "$a" = "--ai" ]; then
    echo "Installing local AI photoreal image/video packages (large, one time)..."
    .venv/bin/python -m pip install -q -r requirements-ai.txt
  else ARGS+=("$a"); fi
done
PYTHONPATH=src .venv/bin/python -m telugu_video.cli --voices || true
echo "Tip: for Telugu voice on Mac, download voice 'Lekha': System Settings > Accessibility > Spoken Content > System Voice > Manage Voices > Telugu."
PYTHONPATH=src exec .venv/bin/python -m telugu_video.cli --web "${ARGS[@]}"
