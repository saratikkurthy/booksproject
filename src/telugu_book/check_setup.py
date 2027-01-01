"""--check: fail fast with clear messages before an overnight run."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .docx_book import find_libreoffice
from .images import image_backend_available
from .llm import LocalLLM, estimate_model_memory_gb, system_memory_gb
from .pdf_pages import find_tesseract, telugu_ocr_status
from .youtube import youtube_setup_status


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def _font_found(needle: str) -> str | None:
    from .platform_support import font_dirs
    roots = font_dirs()
    for root in roots:
        if root.exists():
            for path in root.rglob("*"):
                if needle.lower() in path.name.lower() and path.suffix.lower() in {
                    ".ttf", ".otf", ".ttc"
                }:
                    return str(path)
    fc_list = shutil.which("fc-list")
    if fc_list:
        try:
            out = subprocess.check_output([fc_list], text=True, timeout=30)
            for line in out.splitlines():
                if needle.lower() in line.lower():
                    return line.strip()
        except Exception:
            pass
    return None


def run_checks(config: Config) -> list[Check]:
    checks: list[Check] = []
    checks.append(Check("Python", sys.version_info >= (3, 10), sys.version.split()[0]))
    for module, pip_name in (("fitz", "PyMuPDF"), ("PIL", "Pillow"), ("docx", "python-docx")):
        found = importlib.util.find_spec(module) is not None
        checks.append(Check(pip_name, found,
                            "installed" if found else f"pip install {pip_name}"))
    cv2 = importlib.util.find_spec("cv2") is not None
    checks.append(Check("OpenCV (deskew)", cv2,
                        "installed" if cv2 else "optional: pip install opencv-python-headless",
                        required=False))

    tesseract = find_tesseract()
    if not tesseract:
        checks.append(Check("Tesseract", False,
                            __import__("telugu_book.platform_support", fromlist=["install_hint"]).install_hint("tesseract")))
    else:
        try:
            langs = subprocess.check_output(
                [tesseract, "--list-langs"], text=True, stderr=subprocess.STDOUT, timeout=30
            )
        except Exception as exc:
            langs = ""
            checks.append(Check("Tesseract languages", False, str(exc)))
        wanted = [x for x in config.ocr_langs.split("+") if x]
        missing = [x for x in wanted if x not in langs.split()]
        checks.append(Check(
            f"Tesseract {config.ocr_langs}", not missing,
            f"{config.ocr_langs} available" if not missing
            else f"missing {missing}: reinstall Tesseract with language packs (see WINDOWS.md / README)",
        ))

    tel_ocr = telugu_ocr_status()
    tel_needed = (config.is_telugu_text
                  or config.source_language == "telugu"
                  or "tel" in config.ocr_langs.split("+"))
    checks.append(Check(
        "Telugu OCR (tesseract tel pack)",
        bool(tel_ocr["tesseract"] and tel_ocr["tel"]),
        "installed (tel)" if tel_ocr["tel"] else
        "missing: Settings & Access -> Setup status -> Install "
        "Telugu OCR (one click)",
        required=tel_needed))

    soffice = find_libreoffice()
    checks.append(Check("LibreOffice (DOCX->PDF)", bool(soffice),
                        soffice or __import__("telugu_book.platform_support", fromlist=["install_hint"]).install_hint("libreoffice")))

    telugu_font = _font_found("Telugu")
    checks.append(Check("Telugu font", bool(telugu_font),
                        telugu_font or "bundled Noto Serif Telugu will be installed for LibreOffice"))
    if config.show_devanagari and config.source_language in {"sanskrit", "hindi"}:
        dev_font = _font_found("Devanagari")
        checks.append(Check("Devanagari font", bool(dev_font),
                            dev_font or "bundled Noto Serif Devanagari will be installed for LibreOffice", required=False))

    llm = LocalLLM(config.llm_backend, config.llm_model, config.llm_url, timeout=15, retries=1)
    ok, detail = llm.health()
    # Ollama is optional for OCR/Text PDF only (.52): required only
    # for translation/chat, Vision OCR, or LLM OCR correction.
    llm_required = not (
        getattr(config, "ocr_only", False)
        or (config.is_telugu_text and not config.ocr_correction
            and not getattr(config, "vision_model", None)))
    if not ok and not llm_required:
        detail += (" (optional: OCR/Text PDF only works without "
                   "Ollama; needed for Telugu Book translation, "
                   "chat, Vision OCR and LLM correction)")
    checks.append(Check(
        f"Local LLM ({config.llm_model})", ok, detail,
        required=llm_required))

    needed = estimate_model_memory_gb(config.llm_model)
    total = system_memory_gb()
    if needed and total:
        fits = needed < total * 0.85
        checks.append(Check(
            "Model fits memory", fits,
            f"model ~{needed:.0f} GB, machine {total:.0f} GB"
            + ("" if fits else " -- consider the 14B model"),
            required=False,
        ))

    if config.images:
        ok, detail = image_backend_available()
        checks.append(Check("Local image generation", ok, detail, required=False))

    yt = youtube_setup_status()
    checks.append(Check(
        "YouTube fetch (yt-dlp)", yt["yt_dlp"],
        yt["yt_dlp_detail"] if yt["yt_dlp"] else
        "optional, YouTube books only: Settings & Access -> Setup "
        "status -> Install YouTube tools", required=False))
    checks.append(Check(
        "YouTube audio decode (ffmpeg)", yt["ffmpeg"],
        yt["ffmpeg_detail"] if yt["ffmpeg"] else
        "optional, YouTube books only: Settings & Access -> Setup "
        "status -> Install YouTube tools (ffmpeg)",
        required=False))
    checks.append(Check(
        "YouTube transcription (local Whisper)", bool(yt["engine"]),
        f"{yt['engine']} ready; model downloads once on first use"
        if yt["engine"] else
        "optional, YouTube books only: Settings & Access -> Setup "
        "status -> Install YouTube tools (local Whisper)",
        required=False))

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        probe = config.output_dir / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        checks.append(Check("Output folder writable", True, str(config.output_dir)))
    except Exception as exc:
        checks.append(Check("Output folder writable", False, str(exc)))
    return checks


def print_checks(checks: list[Check]) -> bool:
    all_required_ok = True
    for check in checks:
        mark = "✓" if check.ok else ("✗" if check.required else "!")
        print(f"{mark} {check.name}: {check.detail}")
        if check.required and not check.ok:
            all_required_ok = False
    return all_required_ok
