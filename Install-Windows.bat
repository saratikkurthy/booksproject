@echo off
rem One-time Windows setup for Telugu Book. Safe to re-run.
rem Installs: Python venv + app, Tesseract, LibreOffice, Ollama (winget).
rem OCR/Text PDF only (no Ollama):  Install-Windows.bat ocr-only
rem Optional extras (images/YouTube/Surya) are in WINDOWS.md / Web UI.
setlocal EnableExtensions
cd /d "%~dp0"
title Telugu Book - Windows setup
set "OCR_ONLY="
if /i "%~1"=="ocr-only" set "OCR_ONLY=1"
if defined OCR_ONLY echo OCR-only mode: Ollama will NOT be installed.

echo === Telugu Book Windows setup ===
echo.

rem --- 1. Python 3.12 (verify a real runtime, not just the py launcher) ---
set "PY="
set "PYLAUNCHER_ALLOW_INSTALL=1"
py -3.12 -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul && set "PY=py -3.12"
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo No suitable Python runtime found. Installing Python 3.12 with winget...
  winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
if not defined PY (
  echo Python 3.12 could not be installed automatically.
  echo Install it from https://www.python.org/downloads/ ^(tick Add python.exe to PATH^),
  echo then double-click Install-Windows.bat again. See WINDOWS.md.
  pause
  exit /b 1
)
%PY% --version || (echo Python found but not working. See WINDOWS.md. & pause & exit /b 1)

rem --- 2. Virtual environment + app ---
if not exist ".venv\Scripts\python.exe" (
  echo Creating .venv ...
  %PY% -m venv .venv || (echo venv creation failed. & pause & exit /b 1)
)
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: .venv was not created ^(.venv\Scripts\python.exe missing^).
  echo Check disk space/antivirus, then run Install-Windows.bat again.
  pause
  exit /b 1
)
echo Installing Telugu Book packages ^(first time downloads PyMuPDF/Pillow/python-docx^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -m pip install opencv-python-headless
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 (echo Package install failed. Check internet, then re-run this file. & pause & exit /b 1)

rem --- 3. System tools via winget (skip if already present) ---
where winget >nul 2>nul
if errorlevel 1 (
  echo winget not found. Install "App Installer" from Microsoft Store, then re-run,
  echo or install Tesseract/LibreOffice/Ollama manually - see WINDOWS.md.
) else (
  if not exist "%ProgramFiles%\Tesseract-OCR\tesseract.exe" (
    echo Installing Tesseract OCR ^(choose Additional language data: Telugu, Sanskrit, Hindi if asked^)...
    winget install --id UB-Mannheim.TesseractOCR -e --accept-package-agreements --accept-source-agreements
  ) else (echo Tesseract already installed.)
  if not exist "%ProgramFiles%\LibreOffice\program\soffice.exe" (
    echo Installing LibreOffice...
    winget install --id TheDocumentFoundation.LibreOffice -e --accept-package-agreements --accept-source-agreements
  ) else (echo LibreOffice already installed.)
  if defined OCR_ONLY (
    echo Skipping Ollama install ^(OCR-only^).
  ) else (
  where ollama >nul 2>nul
  if errorlevel 1 (
    if not exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
      echo Installing Ollama...
      winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
    ) else (echo Ollama already installed.)
  ) else (echo Ollama already installed.)
  )
)

echo.
echo === Setup done ===
echo Next steps:
if defined OCR_ONLY (
echo  1. OCR-only: no Ollama/models needed for Text PDF only.
echo  2. For translation later, run .\run.bat without -OcrOnly.
) else (
echo  1. Open Ollama from Start menu ^(leave it running^).
echo  2. Download models once - see WINDOWS.md "Models" ^(large downloads^).
)
echo  3. Double-click "Start Telugu Book.bat", browser opens http://127.0.0.1:8765
echo  4. Settings ^& Access -^> Setup status: every required check must be green.
pause
