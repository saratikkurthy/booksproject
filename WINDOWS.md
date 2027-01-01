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
Build in this zip: **2027-01-01.67-video-resume-honesty** (verify in Step 6).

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
**`2027-01-01.67-video-resume-honesty`**. If older: old server still running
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


## Real Video live progress (.56)

Open **Real Video** in the side menu. While making a video you will see a
progress bar with percent, stage (model download/load, scene generation,
render, joining, subtitles/audio), scene x/y, elapsed time and ETA,
updating every few seconds. First run downloads the AI video model (large,
one time) — the stage line shows the downloaded size so far; keep the
computer awake and the tab open. Do not restart the server mid-job to
install an update; install after the job finishes, preserving
`.venv`/`web-data`.

## Real Video speed + resume (.57)

A 60-second video taking over an hour was the old settings: every scene
used 50 diffusion steps at 832x480 (81 frames), plus CPU offload on the
Mac GPU. Now choose **Speed / quality** in the Real Video page:

- **Fast** — 12 steps, smallest clip upscaled. Use for a first test.
- **Balanced (default)** — 20 steps, 640x368 for 16:9, 49 frames per
  scene, upscaled on render: about 7x less diffusion work than Quality.
- **Quality** — the old 50-step 832x480 settings; 60s can take >1 hour.

Finished scenes are checkpointed under `web-data/video-checkpoints/`.
If you stop and run the **same script with the same settings** again,
completed scenes are reused (log: "reused from checkpoint"); only the
scene that was in progress is redone. Changing preset/length/aspect
starts separate checkpoints. Note: scenes finished by the old .55/.56
run were in a temporary folder and cannot be reused by .57.

### Real Video tracking (.58)
Dashboard shows stage/scene/step/speed/elapsed/ETA/done/reused/preset/
device/model, scene cards with preview frames, and a downloadable detailed
log (`web-data/video-checkpoints/<job>/video.log`). Stop is safe: re-run
same script+settings to resume finished scenes.


Real Video (.61): **Previous videos** list under the maker shows earlier creations with scenes done; **Resume / finish this video** reuses checkpointed scenes (no re-upload, no regeneration) and only joins/subtitles/audio. If Make shows a red choose-script message, select the .docx in step 1 first.

### Real Video narration, music, shots (.62)
Script split into short shots (new clip every 5-6s, never looped),
Telugu narration required (Windows Telugu SAPI voice or Piper),
audible background music under narration, burned short-cue subtitles,
quality check before delivery. Old .61 looping checkpoints not reused.

### Real Video context + preview gate (.64)

Compared with the Muse benchmark video (120s, vertical 9:16, one consistent
seeker with glowing heart in a dark indigo/gold cosmic temple, calm
narration): default is now vertical 9:16, 120s, same character/world/seed
in every shot, symbolic context-matched story shots (rope/snake, mirror,
seasons, wheel, bondage/release), plain benchmark-style subtitles, and calm
narration (slow voice rate, sentence pauses, length auto-extends instead of
speeding the voice up; script timestamps are never spoken/subtitled).
Selectable local models: Wan 2.2 TI2V-5B (RECOMMENDED default, 720p/24fps
realistic motion, fits M2 Max 64GB, first download large), Wan 2.1 14B (best
local quality, very slow - preview first, full video overnight), Wan 2.1 1.3B
(draft only - too weak for realistic final video), LTX-Video, CogVideoX-5B.
Context planning: the local LLM (gemma4:31b via Ollama) reads the whole
Telugu script and plans one context-matched visual action per shot with one
consistent character/world (plan.json in the checkpoint folder; keyword
planner fallback if Ollama is off). Preview approval gate: press
'1. Plan scenes + preview one shot', watch the single generated shot, then
'2. Approve preview & make full video' (preview shot reused). Balanced is
32 steps at 432x768 vertical; Quality 50 steps native 720p-class.
Honest limit: no local model fully equals the Muse cloud benchmark; judge
the preview shot before committing hours to a full video.


### Real Video crash recovery (.65)
Generation runs in a separate worker process; jobs/progress persist in `web-data/video-jobs/` + checkpoint `progress.json`. If the video server/worker crashes (OOM), it auto-restarts and auto-resumes once reusing checkpointed scenes — no endless HTTP 502. If recovery fails, Previous videos → Resume.


### Real Video speed (.66)
A 2-minute video took 7+ hours at the old Balanced settings (20 shots x
32 steps x 97 frames x 432x768 on Wan 2.2 5B). Presets are recalibrated
from that measured run, with an honest estimate shown in the Real Video
page before you press Make: Fast (14 steps, 288x512, 12s shots) ~15-25 min
for 2 min; Balanced default (20 steps, 288x512 upscaled, 10s shots)
~35-60 min; Quality (32 steps, 432x768, 8s shots) ~4-5 hours. Wan 14B is
~3x slower again. Preview one shot first; new .66 checkpoints (shot plan
changed, old .65 clips are not reused).

### Real Video resume honesty (.67)
Previous videos now distinguishes current (.66/.67) checkpoints from older
ones. Current: Resume/Approve reuses the exact checkpoint folder (done or
preview scenes are not regenerated). Older (pre-.66, e.g. the 7+ hour .65
run): old scenes are NOT reused because the shot plan changed in .66, and
the button says so - 'Start fresh - preview one shot first'; it generates
only one preview shot, and the full video (Balanced ~35-60 min for 2 min)
starts only after you approve that preview in Previous videos. An
older-build job is also never auto-resumed into a fresh full generation
after a restart.
