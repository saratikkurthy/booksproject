# Telugu Real-Motion Video 🎬

**Telugu Word (.docx) script → real-motion MP4 (photorealistic, NOT cartoon)**, fully on your own computer
(Mac or Windows, same zip). You choose the **video length**, aspect, visual,
Telugu voice and subtitles.

## One command

| Computer | Command (in this folder) | Then |
|---|---|---|
| **Windows** | `.\run.bat` | Browser opens Web UI at http://127.0.0.1:8770 |
| **Mac** | `./run.sh` | Browser opens Web UI at http://127.0.0.1:8770 |

The one command auto-installs Python, ffmpeg and the app packages, then launches
the Web UI. Rest is in the Web UI only: upload `.docx`, set length etc., click
**Make video**, preview and download the MP4.

Step-by-step from scratch: [WINDOWS.md](WINDOWS.md) · [MAC.md](MAC.md)

## Inputs you control

- **Video length** — seconds (30 / 60 / 90 / 180 …). Scene timings are split by
  narration length; with a voice, speech rate is fitted to the length (a scene
  is extended only if narration cannot fit, and the log says so).
- **Aspect** — 16:9 YouTube, 9:16 Shorts/Reels, 1:1, 4:5.
- **Visual (default 🎥 Real motion)** — photorealistic scenes with cinematic
  camera movement. Source order: **your photos** (`photos/` folder, scene
  order) → **local AI photoreal images** (if installed, see below) →
  **photographic backdrop** (clouds/mist/light, no cartoon shapes).
  Cartoon illustration exists only if you explicitly choose it.
- **Mood / colour** — 🎬 Cinematic, 🛕 Temple, 🌿 Nature, 🌙 Night, 📜 Minimal.
- **Telugu voice** — Auto (best local), Piper local neural, Mac `Lekha`,
  Windows Telugu voice, eSpeak offline, Edge **online** (opt-in only), or
  **No voice** (Telugu subtitles + background drone music, exact length).
- **Subtitles** on/off, background music on/off, 720p/1080p.

## How to write the script (.docx)

- **Heading 1** = video title. **Heading 2** or `దృశ్యం 1: …` = new scene.
- Normal paragraphs = narration / subtitle text (Telugu).
- `[దృశ్య వివరణ: సూర్యోదయం, ఆలయం]` = visual note (not spoken).
- `అమ్మమ్మ: మాటలు` = speaker line (name shown in subtitle).
- Blank line = scene break. No markers at all also works — long text is
  auto-split into scenes.

Sample: `sample/chinna-deepam.docx` → `sample/chinna-deepam-video.mp4` (45 s).

## What "real motion" is (honest scope)

Each scene is a **photorealistic still** brought to life like a film shot:
smooth push-in / pull-out / pan / crane camera moves, parallax drifting mist
and bokeh light, film grain, vignette, cross-fades, film-style Telugu
subtitles (gradient scrim, no boxes). No cartoon characters or silhouettes.

Scene image source, in order (log + Web UI always say which was used):
1. **Your photos** — put `.jpg/.png` in `photos/` named in scene order
   (`01.jpg`, `02.jpg`, …). Most realistic: real places/people.
2. **Local AI photoreal images** — install once with `./run.sh --ai` (Mac) /
   `.\run.bat --ai` (Windows), then Visual = Real motion or AI photoreal.
   Default model Z-Image-Turbo (~33 GB first download, same model as the
   Telugu Book tool; `--image-model flux2-klein|sdxl` for smaller). Prompts
   are built from your visual notes + narration (Telugu keywords mapped to
   English, "photorealistic film still…", negative prompt excludes cartoon).
3. **Photographic backdrop** — fractal clouds, haze, ridges, water light and
   bokeh generated locally. Atmospheric, but no people/temple detail.

**Limits, plainly:** a still + camera motion is not people acting or
lip-sync. True generated motion needs a local AI *video* model — supported
experimentally via `--video-model <LTX/Wan/CogVideoX/Hunyuan model id>`
(heavy download, GPU/MPS, minutes per scene; any failure falls back to
photoreal still + camera motion and the log says so). Check what your
computer has: `--visual-check`.

## Telugu voice setup (optional)

- **Mac:** System Settings → Accessibility → Spoken Content → System Voice →
  Manage Voices → download Telugu **Lekha**. Then voice = Auto/Mac.
- **Windows:** Settings → Time & language → Speech → Add voices → Telugu
  (availability varies). Else use Piper/eSpeak, Edge online, or No voice.
- **Piper (best offline):** install `piper`, download a Telugu voice
  (`te_IN-*.onnx` + `.onnx.json`) into `voices/` folder here, or set
  `PIPER_TELUGU_MODEL`. Check with `--voices` (below).
- **eSpeak:** `brew install espeak-ng` (Mac) / winget eSpeak (Windows) — robotic.

## Command line (optional, Web UI is primary)

```bash
# Mac
PYTHONPATH=src .venv/bin/python -m telugu_video.cli script.docx --duration 60 --aspect 9:16 --visual real --voice auto
PYTHONPATH=src .venv/bin/python -m telugu_video.cli --visual-check
PYTHONPATH=src .venv/bin/python -m telugu_video.cli --voices
```
```powershell
# Windows
$env:PYTHONPATH="src"; .venv\Scripts\python -m telugu_video.cli script.docx --minutes 2 --aspect 16:9 --voice none
```

## Privacy

Local only by default; Web UI binds `127.0.0.1`. Only exception: if you
explicitly choose **Edge online voice**, narration text is sent to Microsoft's
speech service. No voice / Piper / Mac / Windows / eSpeak never leave the PC.

Build `2026-12-31.2-real-motion-video`.
