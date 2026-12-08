#!/usr/bin/env bash
# One-time Mac setup for telugu-book-local. Safe to re-run: installed
# pieces are skipped by Homebrew/pip. Large downloads are opt-in flags.
#
#   bash scripts/setup_mac.sh                 # core setup + --check
#   bash scripts/setup_mac.sh --pull-model    # also download Qwen2.5-32B (~20 GB)
#   bash scripts/setup_mac.sh --pull-model-14b
#   bash scripts/setup_mac.sh --images        # also local image-preset python packages
set -euo pipefail
cd "$(dirname "$0")/.."

PULL_MODEL=""
INSTALL_IMAGES=0
for arg in "$@"; do
  case "$arg" in
    --pull-model) PULL_MODEL="qwen2.5:32b-instruct-q4_K_M" ;;
    --pull-model-14b) PULL_MODEL="qwen2.5:14b-instruct-q4_K_M" ;;
    --images) INSTALL_IMAGES=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew not found. Install it first from https://brew.sh then re-run:"
  echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
  exit 1
fi

echo "==> OCR (Tesseract + Sanskrit/Hindi packs), LibreOffice, Telugu font"
brew install tesseract tesseract-lang
brew install --cask font-noto-sans-telugu
if ! brew install --cask libreoffice-still; then
  echo "LibreOffice Still cask failed. Updating Homebrew and retrying once..."
  brew update
  if ! brew install --cask libreoffice-still; then
    echo "WARNING: LibreOffice still failed. Continuing setup; PDF conversion"
    echo "needs it, so install it later (brew install --cask libreoffice-still"
    echo "or libreoffice.org) and re-run --check."
  fi
fi

echo "==> Ollama (local LLM runtime)"
if command -v ollama >/dev/null 2>&1 || [ -d /Applications/Ollama.app ]; then
  echo "Ollama already present; skipping install."
else
  brew install ollama
fi
# Start the server if it is not already answering on localhost.
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  brew services start ollama || echo "Start Ollama.app manually, then re-run --check."
fi

echo "==> Python (>= 3.10) + project venv"
PYTHON=python3
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  brew install python@3.12
  PYTHON="$(brew --prefix python@3.12)/bin/python3.12"
fi
"$PYTHON" --version
[ -d .venv ] || "$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt opencv-python-headless
if [ "$INSTALL_IMAGES" = "1" ]; then
  python -m pip install -r requirements-images.txt
fi
python -m pip install -e .

if [ -n "$PULL_MODEL" ]; then
  echo "==> Downloading local model $PULL_MODEL (one-time; offline after this)"
  ollama pull "$PULL_MODEL"
fi

echo "==> Verifying setup"
if [ -n "$PULL_MODEL" ]; then
  telugu-book --check --model "$PULL_MODEL"
else
  telugu-book --check || true
  echo
  echo "If only the model check failed, download it once with:"
  echo "  ollama pull qwen2.5:32b-instruct-q4_K_M"
fi
echo
echo "Next: activate the venv in each new Terminal:  source .venv/bin/activate"
echo "Then start the web interface + chatbot:       telugu-book-web"
echo "And open:                                      http://127.0.0.1:8765"
