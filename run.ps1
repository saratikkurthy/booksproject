# One command (Windows): .\run.bat  (this script auto-installs Python/ffmpeg/app)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "=== Telugu Real-Motion Video (Windows) one-command setup + launch ==="
$env:PYLAUNCHER_ALLOW_INSTALL = "1"

function Find-Python {
  foreach ($cmd in @(@("py","-3.12"), @("py","-3"), @("python", $null))) {
    try {
      $exe = if ($cmd[1]) { & $cmd[0] $cmd[1] -c "import sys;print(sys.executable)" 2>$null }
             else { & $cmd[0] -c "import sys;print(sys.executable)" 2>$null }
      if ($exe -and (Test-Path $exe.Trim())) { return $exe.Trim() }
    } catch {}
  }
  $guess = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
  if (Test-Path $guess) { return $guess }
  return $null
}

$python = Find-Python
if (-not $python) {
  Write-Host "Installing Python 3.12 via winget..."
  winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
  $env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [Environment]::GetEnvironmentVariable("Path","User")
  $python = Find-Python
}
if (-not $python) { throw "Python could not be installed automatically. Install Python 3.12 from python.org (tick 'Add to PATH'), then run .\run.bat again." }
Write-Host "Python: $python"

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  Write-Host "Installing ffmpeg via winget..."
  winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
  $env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [Environment]::GetEnvironmentVariable("Path","User")
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  $ff = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($ff) { $env:Path = "$($ff.DirectoryName);$env:Path" }
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { throw "ffmpeg not found after install. Close this window, open a new PowerShell here and run .\run.bat again." }

if (-not (Test-Path ".venv\Scripts\python.exe")) {
  if (Test-Path ".venv") { Remove-Item -Recurse -Force ".venv" }
  & $python -m venv .venv
  if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Could not create .venv" }
}
& ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Installing app packages failed" }
if ($args -contains "--ai") {
  Write-Host "Installing local AI photoreal image/video packages (large, one time)..."
  & ".venv\Scripts\python.exe" -m pip install -q -r requirements-ai.txt
  if ($LASTEXITCODE -ne 0) { throw "Installing AI packages failed" }
  $args = @($args | Where-Object { $_ -ne "--ai" })
}
$env:PYTHONPATH = "src"
& ".venv\Scripts\python.exe" -m telugu_video.cli --voices
Write-Host "Tip: Telugu voice on Windows: Settings > Time & language > Speech > Add voices > Telugu (if available), else choose 'No voice' or Edge online voice in the Web UI."
& ".venv\Scripts\python.exe" -m telugu_video.cli --web @args
