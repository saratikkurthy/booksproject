"""Cross-platform (macOS + Windows) tool/path resolution.

Single codebase/zip for both: every finder checks PATH first, then the
usual per-OS install locations, so a Web UI launched from Finder or
Explorer (stale PATH) still finds tools installed afterwards.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def is_windows(platform: str | None = None) -> bool:
    return (platform or sys.platform).startswith("win")


def is_macos(platform: str | None = None) -> bool:
    return (platform or sys.platform) == "darwin"


def device_name(platform: str | None = None) -> str:
    """User-facing name for the host: never say Mac on Windows."""
    if is_windows(platform):
        return "this Windows PC"
    if is_macos(platform):
        return "this Mac"
    return "this computer"


def firewall_hint(platform: str | None = None) -> str:
    if is_windows(platform):
        return "If Windows Firewall asks, click Allow access."
    if is_macos(platform):
        return "If macOS asks, click Allow for incoming connections."
    return "Allow incoming connections if the firewall asks."


def launcher_name(platform: str | None = None) -> str:
    return ("Start Telugu Book.bat" if is_windows(platform)
            else "Start Telugu Book.command")


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def tool_candidates(name: str, platform: str | None = None,
                    environ: dict | None = None) -> list[Path]:
    """Fixed install locations for a CLI tool, per OS (PATH checked
    separately by find_tool)."""
    env = os.environ if environ is None else environ
    exe = name + ".exe" if is_windows(platform) and not name.endswith(".exe") else name
    out: list[Path] = []
    try:
        out.append(Path(sys.executable).resolve().parent / exe)
    except Exception:
        pass
    if is_windows(platform):
        pf = env.get("ProgramFiles", r"C:\Program Files")
        pf86 = env.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local = env.get("LOCALAPPDATA", "")
        known = {
            "tesseract": [Path(pf) / "Tesseract-OCR" / exe,
                          Path(pf86) / "Tesseract-OCR" / exe],
            "soffice": [Path(pf) / "LibreOffice" / "program" / exe,
                        Path(pf86) / "LibreOffice" / "program" / exe],
            "libreoffice": [Path(pf) / "LibreOffice" / "program" / "soffice.exe"],
            "ffmpeg": [Path(pf) / "ffmpeg" / "bin" / exe],
            "llama-server": [Path(pf) / "llama.cpp" / exe,
                             Path(local) / "llama.cpp" / exe] if local else
                            [Path(pf) / "llama.cpp" / exe],
            "ollama": [Path(local) / "Programs" / "Ollama" / exe] if local else [],
            "piper": [Path(local) / "piper" / exe] if local else [],
        }
        out.extend(known.get(name, []))
        if local:
            out.append(Path(local) / "Microsoft" / "WinGet" / "Links" / exe)
    elif is_macos(platform):
        out.extend([Path("/opt/homebrew/bin") / name,
                    Path("/usr/local/bin") / name,
                    Path.home() / ".local" / "bin" / name])
        if name in {"soffice", "libreoffice"}:
            out.append(Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"))
    else:
        out.extend([Path("/usr/local/bin") / name, Path("/usr/bin") / name,
                    Path.home() / ".local" / "bin" / name])
    return out


def find_tool(name: str, which=shutil.which,
              platform: str | None = None) -> str | None:
    found = which(name)
    if found:
        return found
    if is_windows(platform) and not name.endswith(".exe"):
        found = which(name + ".exe")
        if found:
            return found
    for candidate in tool_candidates(name, platform):
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def font_dirs(platform: str | None = None,
              environ: dict | None = None) -> list[Path]:
    env = os.environ if environ is None else environ
    if is_windows(platform):
        dirs = []
        windir = env.get("WINDIR") or env.get("SystemRoot")
        if windir:
            dirs.append(Path(windir) / "Fonts")
        local = env.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
            dirs.append(Path(local) / "LibreOffice" / "4" / "user" / "fonts")
        appdata = env.get("APPDATA")
        if appdata:
            dirs.append(Path(appdata) / "LibreOffice" / "4" / "user" / "fonts")
        return dirs
    if is_macos(platform):
        return [Path.home() / "Library/Fonts", Path("/Library/Fonts"),
                Path("/System/Library/Fonts"),
                Path.home() / "Library/Application Support/LibreOffice/4/user/fonts"]
    return [Path("/usr/share/fonts"), Path.home() / ".fonts",
            Path.home() / ".local/share/fonts"]


def user_font_install_dirs(platform: str | None = None,
                           environ: dict | None = None) -> list[Path]:
    """Writable dirs where bundled fonts are installed for LibreOffice."""
    env = os.environ if environ is None else environ
    if is_windows(platform):
        dirs = []
        local = env.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
        appdata = env.get("APPDATA")
        if appdata:
            dirs.append(Path(appdata) / "LibreOffice" / "4" / "user" / "fonts")
        return dirs
    if is_macos(platform):
        return [Path.home() / "Library/Fonts",
                Path.home() / "Library/Application Support/LibreOffice/4/user/fonts"]
    return [Path.home() / ".local/share/fonts"]


# winget package ids (fixed argv only, no browser-supplied values)
WINGET_PACKAGES = {
    "tesseract": "UB-Mannheim.TesseractOCR",
    "ffmpeg": "Gyan.FFmpeg",
    "libreoffice": "TheDocumentFoundation.LibreOffice",
    "ollama": "Ollama.Ollama",
    "llama-server": "ggml.llamacpp",
}


def winget_argv(winget: str, package_id: str) -> list[str]:
    return [winget, "install", "--id", package_id, "-e",
            "--accept-package-agreements", "--accept-source-agreements",
            "--silent"]


def install_hint(tool: str, platform: str | None = None) -> str:
    if is_windows(platform):
        pkg = WINGET_PACKAGES.get(tool)
        if pkg:
            return (f"Windows: run Install-Windows.bat, or in PowerShell: "
                    f"winget install --id {pkg} -e")
        return "Windows: see WINDOWS.md step-by-step setup."
    if is_macos(platform):
        brew = {"tesseract": "brew install tesseract tesseract-lang",
                "ffmpeg": "brew install ffmpeg",
                "libreoffice": "brew install --cask libreoffice",
                "ollama": "brew install ollama"}.get(tool)
        if brew:
            return f"macOS: {brew}"
    return f"Install {tool} and relaunch {launcher_name(platform)}."
