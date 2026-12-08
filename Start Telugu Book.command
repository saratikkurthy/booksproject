#!/bin/zsh
# Double-click this file on the Mac to start the Telugu Book Web UI.
# The window shows addresses + access code for other devices on the
# same Wi-Fi or the family's private Tailscale network (never public
# port-forwarding/Funnel). No typing in Terminal is needed; leave this window open while using
# the browser page, and close it / press Ctrl+C only to stop the server.
cd "$(dirname "$0")" || exit 1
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
