# Telugu Book on Mac — step by step (from scratch)

## One command (recommended)

Unzip, open Terminal in the folder, run:

```bash
./run.sh
```

That auto-installs Homebrew tools, Python venv, the app, Ollama and models, runs checks, and launches the Web UI. Smaller Mac: `./run.sh --balanced`. Skip models: `./run.sh --skip-models`. Manual steps below are the fallback.

Same zip, same code as Windows (see WINDOWS.md). Everything after
setup is done in the **Web UI** — no command prompt needed for books.
Build in this zip: **2026-12-28.49-windows-support** (verify in Step 6).

## 0. Prerequisites

- Apple Silicon Mac recommended (M1+); 32 GB+ RAM for Quality models
  (64 GB ideal), ~10 GB disk + model downloads (Quality set ≈ 73 GB).
- Internet only for one-time downloads. After that: fully local/offline.

## 1. Unzip

1. Download `telugu-book-local.zip`, double-click to unzip.
2. Put the `telugu-book-local` folder e.g. in `~/BooksProject`.
   You should see `Start Telugu Book.command`, `src`, `MAC.md`.

> Updating later: stop the server, unzip the new zip, copy **everything
> inside** `telugu-book-local` (including `src`) over your folder,
> Replace, **preserving `.venv` and `web-data`**. Relaunch, verify the
> new build in the footer (Step 6). Never restart mid-job for new code.

## 2. One-time install

Terminal (only for this setup; books run from the Web UI):

```bash
# Homebrew from https://brew.sh if `brew` is missing, then:
brew install tesseract tesseract-lang libreoffice ollama python@3.12
cd ~/BooksProject/telugu-book-local
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt opencv-python-headless
.venv/bin/pip install -e .
```

Or the guided script: `bash scripts/setup_mac.sh --pull-model`.
LibreOffice cask variant if checksum fails: `brew install --cask libreoffice-still`.

## 3. Models (one-time downloads)

```bash
ollama pull gemma4:31b        # Quality generation
ollama pull gemma4:26b        # Balanced/Fast + Vision OCR
ollama pull qwen3:32b-q4_K_M  # correction
ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M  # Fast correction
```

Start Ollama with parallelism matching Web UI Workers (default 4):
`OLLAMA_NUM_PARALLEL=4 ollama serve` (or set it for the Ollama app).

## 4. Launch

Double-click **`Start Telugu Book.command`**; leave the window open.
Browser opens `http://127.0.0.1:8765`. Allow the macOS firewall prompt
if you want phone/family access (private Tailscale/Wi-Fi + access code;
never port-forward).

## 5. First sample (before any full book)

1. **Settings & Access → Setup status**: all required checks green.
2. Home → **Text PDF only** or **Telugu Book**; select PDF, tick
   **Sample first**, body pages (not cover/contents), Process.
3. Check shaping/density/no `[OCR unclear]` on readable pages, then
   run the full book. Resume reuses checkpoints after Stop.

## 6. Verify the build

Footer + first Live Log line: **`2026-12-28.49-windows-support`**.
Older = old server running or `src` not copied — quit launcher,
re-copy everything including `src` (preserve `.venv`/`web-data`),
relaunch, hard-refresh (Cmd+Shift+R).

## Optional extras

- **Images**: `.venv/bin/pip install -r requirements-images.txt`
  (MPS on Apple Silicon; large downloads) or untick Images.
- **YouTube**: Web UI → Install YouTube tools (yt-dlp, ffmpeg via
  Homebrew, mlx-whisper on Apple Silicon).
- **Surya OCR**: Web UI → Install Surya OCR (llama.cpp via Homebrew,
  ~1.4 GB model). Tesseract/Vision work without it.
- **Narration**: macOS `say` Telugu voice if available, else Piper.
- **Fonts**: bundled Noto fonts auto-install for LibreOffice.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `.venv missing` | Run Step 2 in this folder. |
| Tesseract/`tel` missing | `brew install tesseract tesseract-lang`, or Web UI → Install Telugu OCR. |
| LibreOffice not found | `brew install --cask libreoffice` (or `libreoffice-still`). |
| Model missing in dropdown | Ollama running? Model pulled? Only installed models are listed. |
| Slow generation | Quality is slow by design; Balanced/Fast selectable with guidance beside model choice. Workers must match `OLLAMA_NUM_PARALLEL`. |
| Port 8765 in use | Another launcher window is running (Freefall also uses 8765 — don't run both). |
| Old build in footer | See Step 6. |
