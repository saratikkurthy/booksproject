@echo off
rem Double-click this file on Windows to start the Telugu Book Web UI.
rem Leave this window open while using the browser page.
rem Close it / press Ctrl+C only to stop the server.
cd /d "%~dp0"
title Telugu Book - Web UI (leave open)
if exist ".venv\Scripts\telugu-book-web.exe" (
  start "" /min cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8765"
  ".venv\Scripts\telugu-book-web.exe" --host 0.0.0.0 --port 8765
) else if exist ".venv\Scripts\python.exe" (
  start "" /min cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8765"
  ".venv\Scripts\python.exe" -m telugu_book.web --host 0.0.0.0 --port 8765
) else (
  echo Telugu Book is not installed in this folder yet ^(.venv missing^).
  echo Double-click Install-Windows.bat first, then double-click this file again.
  echo See WINDOWS.md for step-by-step setup.
  pause
)
