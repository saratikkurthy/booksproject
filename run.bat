@echo off
rem Telugu Book - ONE command on Windows:  .\run.bat
rem (or just double-click this file)
rem
rem Why this file exists: Windows blocks .\run.ps1 by default
rem ("running scripts is disabled on this system"). This launcher
rem starts run.ps1 with -ExecutionPolicy Bypass, which applies ONLY
rem to this one PowerShell process. It does NOT change your system
rem execution policy - do not run Set-ExecutionPolicy yourself.
rem
rem Options: .\run.bat -OcrOnly      (OCR/Text PDF only: NO Ollama
rem                                     install, NO model downloads)
rem          .\run.bat -SkipModels   (installs Ollama, no model downloads)
rem          .\run.bat -Balanced     (only gemma4:26b, for smaller PCs)
setlocal EnableExtensions
cd /d "%~dp0"
title Telugu Book - setup + Web UI (leave open)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" (
  echo.
  echo Telugu Book setup/launch failed with exit code %EXITCODE%.
  echo See WINDOWS.md Troubleshooting, then run .\run.bat again.
  pause
)
exit /b %EXITCODE%
