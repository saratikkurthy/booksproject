# Telugu Book - ONE command on Windows:  .\run.ps1
# Auto-installs everything missing (Python, app, Tesseract, LibreOffice,
# Ollama, models), runs checks, then launches the Web UI.
# Options: .\run.ps1 -SkipModels   (deps+launch only, no model downloads)
#          .\run.ps1 -Balanced     (only gemma4:26b, for smaller PCs)
param([switch]$SkipModels, [switch]$Balanced)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
Write-Host "=== Telugu Book (Windows) one-command setup + launch ==="

# 1. Python
$py = $null
if (Get-Command py -ErrorAction SilentlyContinue) { $py = @("py","-3.12") }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $py = @("python") }
if (-not $py) {
  Write-Host "Installing Python 3.12 (winget)..."
  winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
  Write-Host "Python installed. Close this window and run .\run.ps1 again (PATH refresh)."
  exit 0
}

# 2. venv + app packages
if (-not (Test-Path ".venv\Scripts\python.exe")) {
  Write-Host "Creating .venv..."
  & $py[0] $py[1..($py.Length-1)] -m venv .venv
}
& ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
& ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt opencv-python-headless
& ".venv\Scripts\python.exe" -m pip install -q -e .

# 3. System tools (winget, skip if present)
if (Get-Command winget -ErrorAction SilentlyContinue) {
  if (-not (Test-Path "$env:ProgramFiles\Tesseract-OCR\tesseract.exe")) {
    Write-Host "Installing Tesseract OCR (tick Telugu/Sanskrit/Hindi if asked)..."
    winget install --id UB-Mannheim.TesseractOCR -e --accept-package-agreements --accept-source-agreements
  }
  if (-not (Test-Path "$env:ProgramFiles\LibreOffice\program\soffice.exe")) {
    Write-Host "Installing LibreOffice..."
    winget install --id TheDocumentFoundation.LibreOffice -e --accept-package-agreements --accept-source-agreements
  }
  if (-not (Get-Command ollama -ErrorAction SilentlyContinue) -and
      -not (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) {
    Write-Host "Installing Ollama..."
    winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
  }
} else {
  Write-Host "winget missing: install App Installer from Microsoft Store, then re-run .\run.ps1 (see WINDOWS.md)."
}

# 4. Ollama + models (skip already-pulled)
$ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollama -and (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) {
  $ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
}
if ($ollama -and -not $SkipModels) {
  $env:OLLAMA_NUM_PARALLEL = "4"
  Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 3
  $models = if ($Balanced) { @("gemma4:26b") }
            else { @("gemma4:31b","gemma4:26b","qwen3:32b-q4_K_M","qwen3:30b-a3b-instruct-2507-q4_K_M") }
  $have = & $ollama list 2>$null | Out-String
  foreach ($m in $models) {
    if ($have -notmatch [regex]::Escape($m.Split(":")[0])) {
      Write-Host "Downloading model $m (one-time, large)..."
      & $ollama pull $m
    } else { Write-Host "Model $m already present." }
  }
}

# 5. Checks, then launch Web UI
Write-Host "Running setup checks..."
& ".venv\Scripts\python.exe" -m telugu_book.cli --check
Write-Host "Launching Web UI at http://127.0.0.1:8765 (leave this window open)"
Start-Job { Start-Sleep 2; Start-Process "http://127.0.0.1:8765" } | Out-Null
& ".venv\Scripts\python.exe" -m telugu_book.web --host 0.0.0.0 --port 8765
