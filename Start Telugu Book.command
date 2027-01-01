#!/bin/zsh
# Double-click this file on the Mac to start the Telugu Book Web UI.
# The window shows addresses + access code for other devices on the
# same Wi-Fi or the family's private Tailscale network (never public
# port-forwarding/Funnel). No typing in Terminal is needed; leave this window open while using
# the browser page, and close it / press Ctrl+C only to stop the server.
cd "$(dirname "$0")" || exit 1
# Optional YouTube tools check (never blocks startup): the Web UI
# Settings & Access -> Setup status shows the same in plain language.
if [ -x ".venv/bin/python" ]; then
  ".venv/bin/python" -c '
import importlib.util, shutil, sys
missing = []
if not (shutil.which("yt-dlp") or importlib.util.find_spec("yt_dlp")):
    missing.append("yt-dlp")
if not shutil.which("ffmpeg"):
    missing.append("ffmpeg")
if not any(importlib.util.find_spec(m) for m in
           ("mlx_whisper", "faster_whisper", "whisper")):
    missing.append("local Whisper (mlx-whisper/faster-whisper)")
if missing:
    print("YouTube books: one-time setup missing: " + ", ".join(missing))
    print("PDF/webpage books work normally. For YouTube, open "
          "Settings & Access -> Setup status -> Install YouTube tools "
          "in the Web UI (this Mac only).")
else:
    print("YouTube books: yt-dlp + ffmpeg + local Whisper ready.")
' 2>/dev/null || true
fi
# Replace any old detached Real Video server (it would serve a stale page
# without progress), then start this build's video maker fresh.
if [ -x ".venv/bin/python" ] && [ -f "video/app.py" ]; then
  for pid in $(lsof -ti tcp:8770 2>/dev/null || true); do kill "$pid" 2>/dev/null || true; done
  sleep 1
  (nohup bash -c 'while true; do .venv/bin/python video/app.py --web --port 8770 >>/tmp/telugu-real-video.log 2>&1; echo "video server exited, restarting in 2s" >>/tmp/telugu-real-video.log; sleep 2; done' >/dev/null 2>&1 &)
  sleep 2
  curl -s http://127.0.0.1:8770/api/health || echo "Real Video maker not confirmed yet - see /tmp/telugu-real-video.log"
  echo
fi
(sleep 2; open "http://127.0.0.1:8765") &
if [ -x ".venv/bin/telugu-book-web" ]; then
  exec ".venv/bin/telugu-book-web" --host 0.0.0.0 --port 8765
elif [ -x ".venv/bin/python" ]; then
  exec ".venv/bin/python" -m telugu_book.web --host 0.0.0.0 --port 8765
else
  echo "Telugu Book is not installed in this folder yet (.venv missing)."
  echo "Please ask for one-time setup help, then double-click this file again."
  read -k 1 "?Press any key to close."
fi
