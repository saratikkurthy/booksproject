# Telugu Book on Mac — step by step (from scratch)

## One command (recommended)

Unzip, open Terminal in the folder, run:

```bash
./run.sh
```

That auto-installs Homebrew tools, Python venv, the app, Ollama and models, runs checks, and launches the Web UI. Manual steps below are the fallback.

### Ollama is optional — OCR-only option

Only converting scanned PDFs to Text PDF? Skip Ollama and all
model downloads:

```bash
./run.sh --ocr-only
```

| Command | Ollama app | Models | What works |
|---|---|---|---|
| `./run.sh` | installed | Quality set (~73 GB) | Everything: Text PDF, translation, chat, Vision OCR, correction |
| `./run.sh --balanced` | installed | only `gemma4:26b` | Everything, smaller models |
| `./run.sh --skip-models` | installed | none | OCR/Text PDF now; pull models later |
| **`./run.sh --ocr-only`** | **not installed** | **none** | **OCR/Text PDF only** (Tesseract, + Surya if installed) |

In OCR-only mode Setup status shows Ollama as **optional** (not
red), and Vision OCR + Constrained correction untick themselves
with a note. Translation/chat need Ollama: run `./run.sh` without
`--ocr-only` once later; jobs/checkpoints are kept. Handwritten
notes need Vision OCR or Surya.

Same zip, same code as Windows (see WINDOWS.md). Everything after
setup is done in the **Web UI** — no command prompt needed for books.
Build in this zip: **2027-01-01.67-video-resume-honesty** (verify in Step 6).

## 0. Prerequisites

- Apple Silicon Mac recommended (M1+); OCR-only (`--ocr-only`)
  needs no model RAM/disk; Quality models want 32 GB+ RAM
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

## 3. Models (one-time downloads — skip if OCR-only)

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

Footer + first Live Log line: **`2027-01-01.67-video-resume-honesty`**.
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
| Model missing in dropdown | OCR-only? Expected — Text PDF only works without Ollama. Else: Ollama running? Model pulled? Only installed models are listed. |
| Vision/Correction unticked by themselves | No Ollama models found; conversion uses Tesseract/Surya. Run `./run.sh` without `--ocr-only`, then re-tick. |
| Slow generation | Quality is slow by design; Balanced/Fast selectable with guidance beside model choice. Workers must match `OLLAMA_NUM_PARALLEL`. |
| Port 8765 in use | Another launcher window is running (Freefall also uses 8765 — don't run both). |
| Old build in footer | See Step 6. |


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
The .61 video looped two 3-second clips for 30s each, with an inaudible
drone and no visible subtitles. Fixed: the script is split into short
shots (new clip/prompt/seed/framing every 5-6s; 60s Balanced = 10 shots,
clips slowed smoothly, never looped), **Telugu narration is required**
(local Telugu voice; if missing, it stops before generating and tells you
how to download the Lekha voice), **audible background music** is mixed
under the narration (toggle in the page), subtitles are burned in short
cues, and a quality check verifies audio volume, burned subtitles and
length before delivery. Old .61 checkpoints are not reused (they were the
looping clips); shots checkpoint/resume from .62 onward. More shots =
longer generation: the log shows an estimate first; use Fast for a first
test or a shorter length.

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
