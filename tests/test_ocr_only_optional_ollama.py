"""Ollama optional / OCR-only (.52): run.bat -OcrOnly and
run.sh --ocr-only skip Ollama install + models; UI Text PDF only
works without Ollama (Sarat, 2026-12-28: Windows may run only OCR).
Mac quality defaults (Vision+Correction ticked) are preserved when
models exist."""
from pathlib import Path
from unittest import mock

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, health, ocr_only_mode

ROOT = Path(__file__).resolve().parents[1]


def test_build_stamp_52():
    assert APP_BUILD == "2026-12-28.53-windows-surya-auto-install"


def test_windows_ocr_only_launcher():
    ps1 = (ROOT / "run.ps1").read_text()
    assert "[switch]$OcrOnly" in ps1
    assert 'TELUGU_BOOK_OCR_ONLY = "1"' in ps1
    # Ollama winget install and model pulls are both guarded.
    assert "if (-not $OcrOnly -and" in ps1
    assert "not $SkipModels -and -not $OcrOnly" in ps1
    assert "Ollama.Ollama" in ps1  # full mode still installs it
    # OCR-only check must not require the LLM; launch passes flag.
    assert "--check --ocr-only --telugu-text" in ps1
    assert "--no-ocr-correction --no-images" in ps1
    assert "telugu_book.web --host 0.0.0.0 --port 8765 --ocr-only" in ps1
    bat = (ROOT / "run.bat").read_text()
    assert "-OcrOnly" in bat and "-ExecutionPolicy Bypass" in bat
    inst = (ROOT / "Install-Windows.bat").read_text()
    assert 'if /i "%~1"=="ocr-only"' in inst
    assert "Skipping Ollama install" in inst


def test_mac_ocr_only_launcher():
    sh = (ROOT / "run.sh").read_text()
    assert "--ocr-only) OCR_ONLY=1" in sh
    assert "export TELUGU_BOOK_OCR_ONLY=1" in sh
    assert '[ "$OCR_ONLY" -eq 1 ] || command -v ollama' in sh
    assert "brew install ollama" in sh  # full mode unchanged
    assert "--check --ocr-only --telugu-text" in sh
    assert "telugu_book.web --host 0.0.0.0 --port 8765 --ocr-only" in sh


def test_health_ollama_optional():
    with mock.patch("telugu_book.web.available_models",
                    return_value=[]), \
            mock.patch("telugu_book.web.LocalLLM") as llm_cls, \
            mock.patch("telugu_book.web.image_backend_available",
                       return_value=(False, "not installed")):
        llm_cls.return_value.health.return_value = (
            False, "Ollama not reachable")
        result = health(ocr_only=True)
    assert result["ocr_only"] is True
    by_label = {c["label"]: c for c in result["checks"]}
    for label in ("Ollama", "Installed Ollama models", "Local images"):
        assert by_label[label]["optional"] is True, label
        assert by_label[label]["ok"] is False
    assert "optional" in by_label["Ollama"]["detail"]
    assert "Text PDF only works" in by_label["Ollama"]["detail"]
    # No non-optional check is the Ollama one: setup can be green
    # for OCR-only when Tesseract/LibreOffice are present.
    assert all(c.get("optional") for c in result["checks"]
               if "Ollama" in c["label"])


def test_ocr_only_env_flag(monkeypatch):
    monkeypatch.setenv("TELUGU_BOOK_OCR_ONLY", "1")
    assert ocr_only_mode() is True
    monkeypatch.setenv("TELUGU_BOOK_OCR_ONLY", "0")
    assert ocr_only_mode() is False
    monkeypatch.delenv("TELUGU_BOOK_OCR_ONLY")
    assert ocr_only_mode() is False


def test_check_setup_llm_not_required_ocr_only():
    from telugu_book.check_setup import run_checks
    from telugu_book.config import Config

    config = Config(conversion_mode="telugu-text", ocr_only=True,
                    ocr_correction=False, images=False)
    with mock.patch("telugu_book.check_setup.LocalLLM") as llm_cls:
        llm_cls.return_value.health.return_value = (
            False, "Ollama not reachable")
        checks = run_checks(config)
    llm_checks = [c for c in checks if c.name.startswith("Local LLM")]
    assert len(llm_checks) == 1
    assert llm_checks[0].required is False
    assert "optional" in llm_checks[0].detail


def test_scanned_ui_auto_unticks_without_models():
    # Quality defaults stay ticked in markup (Mac with models)...
    assert 'id="scannedVision" type="checkbox" checked' in INDEX_HTML
    assert 'id="scannedCorrection" type="checkbox" checked' in INDEX_HTML
    # ...but no models -> visible auto-untick + OCR-only note.
    assert 'id="scannedOcrOnlyNote"' in INDEX_HTML
    assert "OCR-only (no Ollama models)" in INDEX_HTML
    assert "applyOcrOnlyScannedDefaults(models)" in INDEX_HTML
    assert "el.dataset.autoOff='1'" in INDEX_HTML
    assert "dataset.touched" in INDEX_HTML  # manual choice respected
    # Surya-ready / handwritten must not re-tick Vision without models.
    assert "ollamaModelsAvailable!==false" in INDEX_HTML
    assert "OCR-only ready · no Ollama" in INDEX_HTML


def test_docs_ocr_only_option_clear():
    win = (ROOT / "WINDOWS.md").read_text()
    for needle in (".\\run.bat -OcrOnly", "Ollama is optional",
                   "not installed", "2026-12-28.52",
                   "Install-Windows.bat ocr-only"):
        assert needle in win, needle
    mac = (ROOT / "MAC.md").read_text()
    for needle in ("./run.sh --ocr-only", "Ollama is optional",
                   "2026-12-28.52"):
        assert needle in mac, needle
