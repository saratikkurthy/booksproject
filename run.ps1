# Telugu Book - ONE command on Windows:  .\run.bat
# (run.bat starts this script; .\run.ps1 alone is blocked by
# Windows' default execution policy - do not change that policy.)
# Auto-installs everything missing (Python 3.12, app, Tesseract,
# LibreOffice, Ollama, models), runs checks, then launches Web UI.
# Options: .\run.bat -OcrOnly      (OCR/Text PDF only: skips Ollama
#                                    install AND model downloads)
#          .\run.bat -SkipModels   (installs Ollama, no model downloads)
#          .\run.bat -Balanced     (only gemma4:26b, for smaller PCs)
# Stops at the first real failure instead of cascading errors.
param([switch]$SkipModels, [switch]$Balanced, [switch]$OcrOnly)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "=== Telugu Book (Windows) one-command setup + launch ==="
if ($OcrOnly) {
  # OCR/Text PDF only: no Ollama install, no model downloads.
  # The Web UI reads this flag and shows Ollama as optional;
  # Vision OCR + LLM correction auto-untick when no models exist.
  $SkipModels = $true
  $env:TELUGU_BOOK_OCR_ONLY = "1"
  Write-Host "OCR-only mode: skipping Ollama install and model downloads."
  Write-Host "Text PDF only (Tesseract/Surya) works; Telugu Book translation/chat need Ollama later (run .\run.bat without -OcrOnly)."
}

# Let the Python launcher auto-install a missing 3.12 runtime where
# supported (newer launchers); winget below is the main path.
$env:PYLAUNCHER_ALLOW_INSTALL = "1"

function Fail($Message) {
  Write-Host ""
  Write-Host "ERROR: $Message"
  Write-Host "Fix the above, then run .\run.bat again. See WINDOWS.md."
  exit 1
}

function Refresh-Path {
  $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
  $user = [Environment]::GetEnvironmentVariable("Path", "User")
  $env:Path = "$machine;$user"
}

# Return the real python.exe path if this candidate runs Python >= 3.10,
# else $null. Catches: py launcher with no runtime installed
# ("No suitable Python runtime found"), Microsoft Store stub, old Python.
function Test-Python($Exe, $PreArgs) {
  $prev = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    if ($Exe -match "\\") {
      if (-not (Test-Path $Exe)) { return $null }
    } elseif (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) {
      return $null
    }
    $out = & $Exe @PreArgs -c "import sys; print(sys.executable); print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out -or $out.Count -lt 2) { return $null }
    $exePath = ([string]$out[0]).Trim()
    $ver = ([string]$out[1]).Trim()
    if (-not (Test-Path $exePath)) { return $null }
    $parts = $ver.Split(".")
    if ([int]$parts[0] -lt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -lt 10)) {
      Write-Host "Ignoring $Exe (Python $ver, need >= 3.10)."
      return $null
    }
    Write-Host "Using Python $ver at $exePath"
    return $exePath
  } catch {
    return $null
  } finally {
    $ErrorActionPreference = $prev
  }
}

function Find-Python {
  foreach ($cand in @(@("py", @("-3.12")), @("py", @("-3")),
                      @("python", @()), @("python3", @()))) {
    $found = Test-Python $cand[0] $cand[1]
    if ($found) { return $found }
  }
  foreach ($base in @("$env:LOCALAPPDATA\Programs\Python",
                      "$env:ProgramFiles", "${env:ProgramFiles(x86)}")) {
    if (-not $base) { continue }
    foreach ($ver in @("Python312", "Python311", "Python310")) {
      $found = Test-Python "$base\$ver\python.exe" @()
      if ($found) { return $found }
    }
  }
  return $null
}

# 1. Python 3.12 (auto-install if missing / no suitable runtime)
$pythonExe = Find-Python
if (-not $pythonExe) {
  Write-Host "No suitable Python runtime found. Installing Python 3.12..."
  if (Get-Command winget -ErrorAction SilentlyContinue) {
    winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) {
      Write-Host "winget Python install returned exit code $LASTEXITCODE."
    }
    Refresh-Path
    $pythonExe = Find-Python
  }
  if (-not $pythonExe -and (Get-Command py -ErrorAction SilentlyContinue)) {
    # Launcher auto-install attempt (PYLAUNCHER_ALLOW_INSTALL=1 above).
    $pythonExe = Test-Python "py" @("-3.12")
  }
  if (-not $pythonExe) {
    Fail "Python 3.12 could not be installed automatically. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run .\run.bat again."
  }
}

# 2. venv + app packages (verify .venv\Scripts\python.exe really exists)
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if ((Test-Path ".venv") -and -not (Test-Path $venvPython)) {
  Write-Host "Removing incomplete .venv (no Scripts\python.exe)..."
  Remove-Item -Recurse -Force ".venv"
}
if (-not (Test-Path $venvPython)) {
  Write-Host "Creating .venv..."
  & $pythonExe -m venv .venv
  if ($LASTEXITCODE -ne 0) { Fail "venv creation failed (exit $LASTEXITCODE)." }
  if (-not (Test-Path $venvPython)) {
    Fail ".venv was not created ($venvPython missing). Check disk space/antivirus, then run .\run.bat again."
  }
}
foreach ($step in @(
    @("-m", "pip", "install", "-q", "--upgrade", "pip"),
    @("-m", "pip", "install", "-q", "-r", "requirements.txt", "opencv-python-headless"),
    @("-m", "pip", "install", "-q", "-e", "."))) {
  & $venvPython @step
  if ($LASTEXITCODE -ne 0) {
    Fail "Package install failed: python $($step -join ' ') (exit $LASTEXITCODE). Check internet, then run .\run.bat again."
  }
}

# 3. System tools (winget, skip if present; failures are reported by
#    the setup check in step 5, they do not cascade here)
if (Get-Command winget -ErrorAction SilentlyContinue) {
  if (-not (Test-Path "$env:ProgramFiles\Tesseract-OCR\tesseract.exe")) {
    Write-Host "Installing Tesseract OCR (tick Telugu/Sanskrit/Hindi if asked)..."
    winget install --id UB-Mannheim.TesseractOCR -e --accept-package-agreements --accept-source-agreements
  }
  if (-not (Test-Path "$env:ProgramFiles\LibreOffice\program\soffice.exe")) {
    Write-Host "Installing LibreOffice..."
    winget install --id TheDocumentFoundation.LibreOffice -e --accept-package-agreements --accept-source-agreements
  }
  if (-not $OcrOnly -and
      -not (Get-Command ollama -ErrorAction SilentlyContinue) -and
      -not (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) {
    Write-Host "Installing Ollama..."
    winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
  }
  Refresh-Path
} else {
  Write-Host "winget missing: install App Installer from Microsoft Store, then re-run .\run.bat (see WINDOWS.md)."
}

# 4. Ollama + models (skip already-pulled)
$ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollama -and (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) {
  $ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
}
if ($ollama -and -not $SkipModels -and -not $OcrOnly) {
  $env:OLLAMA_NUM_PARALLEL = "4"
  Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 3
  $models = if ($Balanced) { @("gemma4:26b") }
            else { @("gemma4:31b","gemma4:26b","qwen3:32b-q4_K_M","qwen3:30b-a3b-instruct-2507-q4_K_M") }
  $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  $have = & $ollama list 2>$null | Out-String
  $ErrorActionPreference = $prev
  foreach ($m in $models) {
    if ($have -notmatch [regex]::Escape($m.Split(":")[0])) {
      Write-Host "Downloading model $m (one-time, large)..."
      & $ollama pull $m
      if ($LASTEXITCODE -ne 0) {
        Write-Host "Model $m download failed (exit $LASTEXITCODE); continuing - pull it later from the Web UI setup check."
      }
    } else { Write-Host "Model $m already present." }
  }
}

# 5. Checks, then launch Web UI
Write-Host "Running setup checks..."
if ($OcrOnly) {
  & $venvPython -m telugu_book.cli --check --ocr-only --telugu-text --no-ocr-correction --no-images
} else {
  & $venvPython -m telugu_book.cli --check
}
if ($LASTEXITCODE -ne 0) {
  Write-Host "Setup check reported problems above; launching anyway so you can fix them in Settings & Access."
}
Write-Host "Installing Real Video packages (torch/diffusers, one time)..."
& $venvPython -m pip install -q -r requirements-video.txt
Write-Host "Starting Real Video maker (replacing any old one on port 8770)..."
try { Get-NetTCPConnection -LocalPort 8770 -State Listen -ErrorAction Stop |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue } } catch {}
Start-Sleep 1
Start-Process -WindowStyle Hidden powershell -ArgumentList "-NoProfile","-Command","while($true){ & '$venvPython' video\app.py --web --port 8770; Start-Sleep 2 }"
for ($i=0; $i -lt 10; $i++) { Start-Sleep 1
  try { $h = Invoke-RestMethod "http://127.0.0.1:8770/api/health" -TimeoutSec 2
    if ($h.build -like "*2027-01-01.67*") { Write-Host "Real Video maker ready: $($h.build)"; break } } catch {}
  if ($i -eq 9) { Write-Host "WARNING: Real Video maker did not confirm build .67" } }
Write-Host "Launching Web UI - Books, Text PDF and Real Video all in the menu at http://127.0.0.1:8765 (leave this window open)"
Start-Job { Start-Sleep 2; Start-Process "http://127.0.0.1:8765" } | Out-Null
if ($OcrOnly) {
  & $venvPython -m telugu_book.web --host 0.0.0.0 --port 8765 --ocr-only
} else {
  & $venvPython -m telugu_book.web --host 0.0.0.0 --port 8765
}
exit $LASTEXITCODE
