# Windows — step by step from scratch

## One command (recommended)
1. Unzip `telugu-animated-video.zip`, open the folder.
2. In the folder, right-click → **Open in Terminal** (PowerShell).
3. Run exactly:
   ```powershell
   .\run.bat
   ```
   Do **not** run `.\run.ps1` directly — Windows script policy blocks it;
   `run.bat` handles that for this process only.
4. First run auto-installs (via winget) Python 3.12 and ffmpeg if missing,
   creates `.venv`, installs app packages, then opens
   **http://127.0.0.1:8770** in your browser. Leave the window open.
5. In Web UI: choose Telugu `.docx`, set **length seconds**, aspect
   (9:16 for Shorts), visual **Real motion**, voice → **Make video** → preview → **Download MP4**.

## Verify
- Page footer shows build `2026-12-31.2`.
- Try `sample\chinna-deepam.docx`, length `45`, voice **No voice** first
  (works with no Telugu voice installed), then try Auto voice.

## Telugu voice on Windows
Settings → Time & language → Speech → Add voices → Telugu, if offered.
If no Telugu voice exists on your Windows, options: **No voice**
(subtitles+music), Piper local voice in `voices\`, eSpeak, or Edge online
voice (internet; text sent to Microsoft).

## Troubleshooting
- *“running scripts is disabled”* → you ran `run.ps1`; use `.\run.bat`.
- *Python/ffmpeg just installed but not found* → close window, open new
  Terminal in folder, run `.\run.bat` again (PATH refresh).
- *Port in use* → `.\run.bat --port 8771` then open http://127.0.0.1:8771
- Stop server: Ctrl+C in its window.

## Real photoreal scenes (optional, one time)
- Your photos: put `.jpg/.png` in `photos\` in scene order — used first.
- Local AI photoreal images: run `.\run.bat --ai` once (installs diffusers/torch;
  first video downloads the model, ~33 GB for Z-Image-Turbo). Then Visual =
  Real motion / AI photoreal in the Web UI. Without photos/AI, a photographic
  backdrop is used — never cartoon unless you choose Cartoon.
