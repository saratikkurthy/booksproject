#!/bin/bash
# Telugu Book - ONE command on Mac:  ./run.sh
# Auto-installs everything missing (Homebrew tools, Python venv, app,
# Ollama models), runs checks, then launches the Web UI.
# Options: ./run.sh --ocr-only    (OCR/Text PDF only: skips Ollama
#                                   install AND model downloads)
#          ./run.sh --skip-models (installs Ollama, no model downloads)
#          ./run.sh --balanced    (only gemma4:26b)
set -u
cd "$(dirname "$0")" || exit 1
SKIP_MODELS=0; BALANCED=0; OCR_ONLY=0
for a in "$@"; do
  case "$a" in
    --skip-models) SKIP_MODELS=1 ;;
    --balanced) BALANCED=1 ;;
    --ocr-only) OCR_ONLY=1; SKIP_MODELS=1 ;;
  esac
done
if [ "$OCR_ONLY" -eq 1 ]; then
  export TELUGU_BOOK_OCR_ONLY=1
  echo "OCR-only mode: skipping Ollama install and model downloads."
  echo "Text PDF only (Tesseract/Surya) works; Telugu Book translation/chat need Ollama later (run ./run.sh without --ocr-only)."
fi
echo "=== Telugu Book (Mac) one-command setup + launch ==="

# 1. Homebrew + system tools (skip if present)
if ! command -v brew >/dev/null 2>&1; then
  echo "Installing Homebrew (may ask for your password)..."
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
fi
command -v tesseract >/dev/null 2>&1 || brew install tesseract tesseract-lang
[ -d /Applications/LibreOffice.app ] || command -v soffice >/dev/null 2>&1 || \
  brew install --cask libreoffice || brew install --cask libreoffice-still
[ "$OCR_ONLY" -eq 1 ] || command -v ollama >/dev/null 2>&1 || brew install ollama
command -v python3.12 >/dev/null 2>&1 || brew install python@3.12

# 2. venv + app packages
[ -x .venv/bin/python ] || python3.12 -m venv .venv || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt opencv-python-headless
.venv/bin/pip install -q -e .
echo "Installing Real Video packages (torch/diffusers, one time)..."
.venv/bin/pip install -q -r requirements-video.txt || echo "Real Video packages failed - Books/Text PDF still work; see Real Video menu."

# 3. Ollama + models (skip already-pulled)
if [ "$OCR_ONLY" -eq 0 ] && [ "$SKIP_MODELS" -eq 0 ] && command -v ollama >/dev/null 2>&1; then
  export OLLAMA_NUM_PARALLEL=4
  curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1 || \
    (nohup ollama serve >/tmp/telugu-book-ollama.log 2>&1 & sleep 3)
  if [ "$BALANCED" -eq 1 ]; then MODELS="gemma4:26b";
  else MODELS="gemma4:31b gemma4:26b qwen3:32b-q4_K_M qwen3:30b-a3b-instruct-2507-q4_K_M"; fi
  HAVE="$(ollama list 2>/dev/null || true)"
  for m in $MODELS; do
    case "$HAVE" in
      *"${m%%:*}"*) echo "Model $m already present." ;;
      *) echo "Downloading model $m (one-time, large)..."; ollama pull "$m" ;;
    esac
  done
fi

# 4. Checks, then launch Web UI
echo "Running setup checks..."
if [ "$OCR_ONLY" -eq 1 ]; then
  .venv/bin/python -m telugu_book.cli --check --ocr-only --telugu-text --no-ocr-correction --no-images || true
else
  .venv/bin/python -m telugu_book.cli --check || true
fi
echo "Starting Real Video maker (replacing any old one on port 8770)..."
# An old detached video server kept serving the old page without progress:
# always stop whatever listens on 8770 first, then start this build fresh.
for pid in $(lsof -ti tcp:8770 2>/dev/null || true); do kill "$pid" 2>/dev/null || true; done
sleep 1
for pid in $(lsof -ti tcp:8770 2>/dev/null || true); do kill -9 "$pid" 2>/dev/null || true; done
(nohup bash -c 'while true; do .venv/bin/python video/app.py --web --port 8770 >>/tmp/telugu-real-video.log 2>&1; echo "video server exited, restarting in 2s" >>/tmp/telugu-real-video.log; sleep 2; done' >/dev/null 2>&1 &)
for i in 1 2 3 4 5 6 7 8 9 10; do
  sleep 1
  HEALTH="$(curl -s http://127.0.0.1:8770/api/health || true)"
  case "$HEALTH" in *2027-01-01.67*) echo "Real Video maker ready: $HEALTH"; break;; esac
  [ "$i" = 10 ] && echo "WARNING: Real Video maker did not confirm build .67 (got: $HEALTH) - see /tmp/telugu-real-video.log"
done
echo "Launching Web UI at http://127.0.0.1:8765 (leave this window open) - Books, Text PDF and Real Video all in the menu"
(sleep 2; open "http://127.0.0.1:8765") &
if [ "$OCR_ONLY" -eq 1 ]; then
  exec .venv/bin/python -m telugu_book.web --host 0.0.0.0 --port 8765 --ocr-only
fi
exec .venv/bin/python -m telugu_book.web --host 0.0.0.0 --port 8765
