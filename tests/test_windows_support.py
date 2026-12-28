"""Windows support (.49/.50): same codebase/zip on Mac + Windows."""
from pathlib import Path

from telugu_book import APP_BUILD
from telugu_book.platform_support import (find_tool, font_dirs, install_hint,
                                          is_windows, launcher_name,
                                          tool_candidates,
                                          user_font_install_dirs, winget_argv)

ROOT = Path(__file__).resolve().parents[1]
WIN_ENV = {"ProgramFiles": r"C:\Program Files",
           "ProgramFiles(x86)": r"C:\Program Files (x86)",
           "LOCALAPPDATA": r"C:\Users\s\AppData\Local",
           "APPDATA": r"C:\Users\s\AppData\Roaming",
           "WINDIR": r"C:\Windows"}


def test_build_stamp_52():
    assert APP_BUILD == "2026-12-28.53-windows-surya-auto-install"


def test_windows_tool_candidates():
    tess = [str(p) for p in tool_candidates("tesseract", "win32", WIN_ENV)]
    assert any("Tesseract-OCR" in p and p.endswith("tesseract.exe") for p in tess)
    lo = [str(p) for p in tool_candidates("soffice", "win32", WIN_ENV)]
    assert any("LibreOffice" in p and p.endswith("soffice.exe") for p in lo)
    oll = [str(p) for p in tool_candidates("ollama", "win32", WIN_ENV)]
    assert any(p.endswith("ollama.exe") for p in oll)


def test_mac_candidates_preserved():
    tess = [str(p) for p in tool_candidates("tesseract", "darwin", {})]
    assert "/opt/homebrew/bin/tesseract" in tess
    lo = [str(p) for p in tool_candidates("soffice", "darwin", {})]
    assert "/Applications/LibreOffice.app/Contents/MacOS/soffice" in lo


def test_find_tool_path_first():
    assert find_tool("tesseract", which=lambda n: "/x/tesseract") == "/x/tesseract"
    assert find_tool("nope-tool-xyz", which=lambda n: None) is None


def test_windows_font_dirs():
    dirs = [str(p).replace("\\", "/") for p in font_dirs("win32", WIN_ENV)]
    assert any(p.endswith("Windows/Fonts") for p in dirs)
    assert any("LibreOffice" in p for p in dirs)
    install = [str(p).replace("\\", "/") for p in user_font_install_dirs("win32", WIN_ENV)]
    assert install and all("C:" in p for p in install)


def test_launcher_and_hints():
    assert launcher_name("win32").endswith(".bat")
    assert launcher_name("darwin").endswith(".command")
    assert "winget" in install_hint("tesseract", "win32")
    assert "brew" in install_hint("tesseract", "darwin")
    assert is_windows("win32") and not is_windows("darwin")


def test_winget_argv_fixed():
    argv = winget_argv("winget", "UB-Mannheim.TesseractOCR")
    assert argv[:4] == ["winget", "install", "--id", "UB-Mannheim.TesseractOCR"]


def test_windows_files_in_zip_root():
    for name in ("run.bat", "run.ps1", "Start Telugu Book.bat",
                 "Install-Windows.bat",
                 "WINDOWS.md", "MAC.md", "Start Telugu Book.command"):
        assert (ROOT / name).is_file(), name
    bat = (ROOT / "Start Telugu Book.bat").read_text()
    assert ".venv\\Scripts" in bat and "8765" in bat
    inst = (ROOT / "Install-Windows.bat").read_text()
    for needle in ("winget", "TesseractOCR", "LibreOffice", "Ollama",
                   "-m venv", "requirements.txt"):
        assert needle in inst, needle
    win = (ROOT / "WINDOWS.md").read_text()
    for needle in ("Prerequisites", "Install-Windows.bat", "ollama pull",
                   "Start Telugu Book.bat", "2026-12-28.52",
                   "Sample first", "Troubleshooting"):
        assert needle in win, needle
    mac = (ROOT / "MAC.md").read_text()
    for needle in ("brew install", "Start Telugu Book.command",
                   "2026-12-28.52", "Troubleshooting"):
        assert needle in mac, needle


def test_one_command_bootstrap():
    ps1 = (ROOT / "run.ps1").read_text()
    for needle in ("winget", "ollama", "pull", "--check", "8765", "venv",
                   "PYLAUNCHER_ALLOW_INSTALL", "Python.Python.3.12",
                   "No suitable Python runtime",
                   r".venv\Scripts\python.exe", "exit 1"):
        assert needle in ps1, needle
    # Verified runtime, not just a py launcher with nothing installed,
    # and failures stop instead of cascading into pip/launch errors.
    assert "sys.version_info" in ps1 and "Test-Path $venvPython" in ps1
    assert '$ErrorActionPreference = "Stop"' in ps1
    sh = (ROOT / "run.sh").read_text()
    for needle in ("brew install", "ollama pull", "--check", "8765", "venv"):
        assert needle in sh, needle
    win = (ROOT / "WINDOWS.md").read_text()
    # One command is run.bat: .\run.ps1 alone is blocked by Windows'
    # default execution policy (Sarat, 2026-12-28).
    assert ".\\run.bat" in win
    assert "running scripts is disabled" in win
    bat = (ROOT / "run.bat").read_text()
    assert "-ExecutionPolicy Bypass" in bat
    assert '-File "%~dp0run.ps1" %*' in bat
    assert "Set-ExecutionPolicy" not in bat.replace(
        "do not run Set-ExecutionPolicy", "")
    assert "./run.sh" in (ROOT / "MAC.md").read_text()
