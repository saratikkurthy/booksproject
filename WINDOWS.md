# Telugu Book on Windows — step by step (from scratch)

## One command (recommended)

Unzip, open PowerShell (or Command Prompt) in the folder, run:

```powershell
.\run.bat
```

Or just double-click **`run.bat`**. That auto-installs Python, the
app, Tesseract, LibreOffice, Ollama and models, runs checks, and
launches the Web UI. Manual steps below are the fallback.

### Ollama is optional — OCR-only option

Only converting scanned PDFs to Text PDF on this PC? Skip Ollama
and all model downloads (saves ~16–73 GB and a long download):

```powershell
.\run.bat -OcrOnly
```

| Command | Ollama app | Models | What works |
|---|---|---|---|
| `.\run.bat` | installed | Quality set (~73 GB) | Everything: Text PDF, Telugu Book translation, chat, Vision OCR, correction |
| `.\run.bat -Balanced` | installed | only `gemma4:26b` (~16 GB) | Everything, smaller-PC models |
| `.\run.bat -SkipModels` | installed | none | OCR/Text PDF now; pull models later |
| **`.\run.bat -OcrOnly`** | **not installed** | **none** | **OCR/Text PDF only** (Tesseract, + Surya if you install it) |

In OCR-only mode the Web UI shows Ollama as **optional** in Setup
status (not red), and Vision OCR + Constrained correction untick
themselves with a note — they need Ollama. Telugu Book translation
and chat stay unavailable until you run `.\run.bat` (without
`-OcrOnly`) once to install Ollama + models; your jobs/checkpoints
are kept. Handwritten notes need Vision OCR or Surya.

> Do **not** run `.\run.ps1` directly: Windows blocks it by default
> (*"running scripts is disabled on this system"*). `run.bat` starts
> it with a per-process `-ExecutionPolicy Bypass` that applies only
> to this one run — it does not change your system policy, and you
> should not run `Set-ExecutionPolicy` yourself.

Same zip, same code as Mac. Everything after setup is done in the
**Web UI** — no command prompt needed for processing books.
Build in this zip: **2026-12-28.54-windows-surya-model-cache** (verify in Step 6).

## 0. Prerequisites

- Windows 10 (21H2+) or Windows 11, 64-bit.
- RAM: **OCR-only (`-OcrOnly`): 8 GB is enough.** With models:
  16 GB minimum for small models; **32 GB+ recommended** for the
  Quality models (31B/32B). A book that fits the Mac's 64 GB may need a
  smaller model on a 16 GB PC — pick Balanced/Fast in the Web UI there.
- Disk: ~10 GB for app + tools (OCR-only needs no model space),
  plus model downloads if you install them (see Models;
  Quality set ≈ 73 GB, one model ≈ 16–20 GB). SSD strongly recommended.
- Internet only for one-time downloads. After that: fully local/offline.
- Optional NVIDIA GPU helps Ollama/images; CPU-only works, slower.

## 1. Unzip

1. Download `telugu-book-local.zip`.
2. Right-click → **Extract All** → extract to e.g. `C:\BooksProject`
   (short path, no OneDrive folder — sync can corrupt checkpoints).
3. Open the extracted `telugu-book-local` folder. You should see
   `run.bat`, `Start Telugu Book.bat`, `Install-Windows.bat`, `src`,
   `WINDOWS.md`.

> Updating later: stop the server, unzip the new zip, copy **everything
> inside** `telugu-book-local` (including `src`) over your folder,
> Replace, **preserving `.venv` and `web-data`**. Then relaunch and
> verify the new build in the footer (Step 6).

## 2. One-click install

1. Double-click **`Install-Windows.bat`** — or, for OCR-only
   (no Ollama), run `Install-Windows.bat ocr-only` in PowerShell.
   - If Windows SmartScreen warns: **More info → Run anyway**
     (it is a plain text script; open in Notepad to inspect).
   - It installs Python 3.12 if missing (then asks you to close and
     re-run it once), creates `.venv`, installs the app, then installs
     **Tesseract OCR, LibreOffice, Ollama** via `winget`
     (`ocr-only` skips Ollama).
   - Tesseract installer: if asked, tick **Additional language data →
     Telugu, Sanskrit, Hindi** (needed packs: `tel`, `san`, `hin`).
   - Safe to re-run; already-installed parts are skipped.
2. Wait for `=== Setup done ===`, press a key to close.

Manual alternative (if winget is unavailable): install Python 3.12 from
python.org (tick *Add python.exe to PATH*), Tesseract from
github.com/UB-Mannheim/tesseract/wiki (tick Telugu/Sanskrit/Hindi),
LibreOffice from libreoffice.org, Ollama from ollama.com — then run
`Install-Windows.bat` again for the `.venv` part.

## 3. Models (one-time downloads — skip this step if OCR-only)

1. Open **Ollama** from the Start menu; leave it running (tray icon).
2. Open PowerShell (Start → type `powershell`) and pull what you need.
   Quality set (same as Mac, ~73 GB total):
   ```powershell
   ollama pull gemma4:31b
   ollama pull gemma4:26b
   ollama pull qwen3:32b-q4_K_M
   ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M
   ```
   Smaller PC (16 GB): pull only `gemma4:26b` and use Balanced/Fast.
3. Parallel workers: set environment variable `OLLAMA_NUM_PARALLEL=4`
   (Settings → search *environment variables* → User variables → New),
   then quit and reopen Ollama. Match it to Workers in the Web UI.

## 4. Launch

1. Double-click **`Start Telugu Book.bat`**. Leave the black window open.
2. Browser opens `http://127.0.0.1:8765`. If not, open it manually.
3. Windows Firewall prompt: **Allow access** (Private networks) — needed
   only for phone/family access on your Wi-Fi/Tailscale; never
   port-forward. The page shows an access code for other devices.

## 5. First sample (do this before any full book)

1. **Settings & Access → Setup status**: Tesseract and LibreOffice
   must be green; Ollama/models are green for translation, or shown
   **optional** in OCR-only mode. Fix red items first (Troubleshooting).
2. Home → **Text PDF only** (fast) or **Telugu Book** (translation).
3. Select a scanned PDF, tick **Sample first**, use body pages
   (not cover/contents), Process.
4. Download the result and check: correct Telugu shaping (no broken
   conjuncts), dense pages, no `[OCR unclear]` on readable pages.
5. Only then run the full book. Resume reuses checkpoints after Stop.

## 6. Verify the build

Footer of the Web UI and first Live Log line must show
**`2026-12-28.54-windows-surya-model-cache`**. If older: old server still running
or zip copied without `src` — close the launcher window, re-copy
everything including `src` (preserve `.venv`/`web-data`), relaunch,
hard-refresh (Ctrl+F5).

## Optional extras

- **Local images**: in PowerShell inside the folder:
  `.venv\Scripts\python -m pip install -r requirements-images.txt`
  (large; NVIDIA GPU recommended, CPU very slow). Or untick Images.
- **YouTube books**: Web UI → Settings & Access → Setup status →
  **Install YouTube tools** (installs yt-dlp + faster-whisper into
  `.venv`, ffmpeg via winget). mlx-whisper is Mac-only; Windows uses
  faster-whisper automatically.
- **Surya OCR** (optional, ~1.4 GB model): Web UI → **Install Surya
  OCR** — one click, nothing manual. It auto-downloads the official
  llama.cpp Windows build to `%LOCALAPPDATA%\llama.cpp` (winget
  fallback), installs `surya-ocr`, downloads the model and verifies.
  Watch progress/log in the same card; if it fails, click it again.
  Tesseract OCR works without Surya. If an older build showed
  `model_cached=False` after downloading, install .54 and click
  **Install Surya OCR** once more — it reuses/resumes the cached
  model (no full redownload) and then shows ready.
- **Telugu narration (audio)**: Piper for Windows + a Telugu `te_IN`
  `.onnx` voice; set `TELUGU_BOOK_PIPER_BIN` / `TELUGU_BOOK_PIPER_MODEL`
  environment variables. (macOS `say` does not exist on Windows.)
- **Fonts**: bundled Noto Telugu/Devanagari fonts are installed
  automatically for LibreOffice on first PDF conversion
  (`%LOCALAPPDATA%\Microsoft\Windows\Fonts`). Nirmala UI (built into
  Windows) is an automatic fallback.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `run.ps1 cannot be loaded because running scripts is disabled` | You ran `.\run.ps1` — run **`.\run.bat`** instead (or double-click it). Do not change the execution policy. |
| `No suitable Python runtime found` / `.venv` not created | Old build: update to .51 and run `.\run.bat` — it auto-installs Python 3.12 via winget and stops on error instead of cascading. |
| `.venv missing` on launch | Run `Install-Windows.bat` first. |
| Python installed but not found | Close window, re-run `Install-Windows.bat` (PATH refresh). |
| Tesseract not found / `tel` missing | Reinstall Tesseract ticking Telugu/Sanskrit/Hindi, or Web UI → Install Telugu OCR. Verify: `& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs` must list `tel san hin`. |
| LibreOffice not found | Install from libreoffice.org; expected at `C:\Program Files\LibreOffice\program\soffice.exe`. |
| Ollama model missing in dropdown | OCR-only? That is expected — Text PDF only works without Ollama. For translation: Ollama app running? Model pulled (Step 3)? Dropdown lists only installed models. |
| Vision/Correction unticked by themselves | No Ollama models found, so they auto-unticked (note shown in the form). Conversion uses Tesseract/Surya. Run `.\run.bat` without `-OcrOnly` to install Ollama + models, then re-tick. |
| Very slow / out of memory | Smaller model (Balanced/Fast), Workers 2, close other apps. 31B+32B together need ~40 GB+. |
| Port 8765 in use | Another Telugu Book window is running — use that one, or close it first. |
| Telugu boxes/invisible in PDF | Update to this build, relaunch (fonts auto-install), Resume; check Setup status font line. |
| Long paths / sync errors | Keep project in `C:\BooksProject`, not OneDrive/Desktop synced folders. |
| Antivirus blocks `.bat` | Inspect in Notepad, allow-list the folder; scripts only run pip/winget + the app. |

## Mac ↔ Windows

Jobs/checkpoints in `web-data` are portable: copy the whole project
folder (including `web-data`) between Mac and Windows and Resume —
checkpoints are reused. Do not run the same job on both at once.
Model files are per-machine (Ollama store), pull them on each machine.
