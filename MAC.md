# Mac — step by step from scratch

## One command (recommended)
1. Unzip `telugu-animated-video.zip`, open the folder in Finder.
2. Right-click folder → **Services → New Terminal at Folder**
   (or open Terminal and `cd` into the folder).
3. Run exactly:
   ```bash
   ./run.sh
   ```
4. First run auto-installs ffmpeg (Homebrew) if missing, creates `.venv`,
   installs app packages, then opens **http://127.0.0.1:8770**.
   Leave the Terminal window open.
5. In Web UI: choose Telugu `.docx`, set **length seconds**, aspect
   (9:16 for Shorts), visual **Real motion**, voice → **Make video** → preview → **Download MP4**.

## Verify
- Page footer shows build `2026-12-31.2`.
- Try `sample/chinna-deepam.docx`, length `45`, voice **Auto** or **No voice**.

## Telugu voice on Mac (Lekha)
System Settings → Accessibility → Spoken Content → System Voice →
Manage Voices → Telugu → download **Lekha**. Then voice = Auto in Web UI.
Without it, Mac default voice will mispronounce Telugu — use No voice instead.

## Troubleshooting
- *Permission denied* → `chmod +x run.sh` once, then `./run.sh`.
- *Port in use* → `./run.sh --port 8771`, open http://127.0.0.1:8771
- Stop server: Ctrl+C in Terminal.

## Real photoreal scenes (optional, one time)
- Your photos: put `.jpg/.png` in `photos/` in scene order — used first.
- Local AI photoreal images: run `./run.sh --ai` once (installs diffusers/torch;
  first video downloads the model, ~33 GB for Z-Image-Turbo). Then Visual =
  Real motion / AI photoreal in the Web UI. Without photos/AI, a photographic
  backdrop is used — never cartoon unless you choose Cartoon.
