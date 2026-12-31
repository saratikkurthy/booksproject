@echo off
rem One command (Windows): .\run.bat  — bypasses script policy for this process only.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
if errorlevel 1 pause
