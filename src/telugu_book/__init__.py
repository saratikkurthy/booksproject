"""Fully local Sanskrit/Hindi scanned PDF -> Telugu book pipeline."""

__version__ = "0.1.0"
# Visible build marker: logged first at every job start and shown in the
# Web UI Settings/footer, so an old server still running after a zip
# install is immediately obvious (Sarat's YouTube Resume ran old code
# twice with no way to tell). Bump on every delivered fix.
APP_BUILD = "2026-12-20.23-surya-status-instant"
BUILD_LOG_LINE = (
    f"Telugu Book build: {APP_BUILD} "
    "(Archive OCR visible: one-click Prefer Archive OCR resume, "
    "mantra/marker quality, fragment cleanup, "
    "5-page body sample via Pre-check, never silent front-matter "
    "1-5; completeness audit; Archive OCR cross-check; "
    "Telemetry side menu; fresh typed PDF primary download, "
    "OCR sample quality gate before full scanned runs, "
    "Vision OCR gemma4:26b strip transcription default, "
    "Tesseract-vs-vision sample gate, correction off by default, "
    "one-click Install Surya OCR (instant status check), Surya-vs-Vision-vs-Tesseract sample gate pages 1/2/5/51, DOCX-first LibreOffice-shaped fresh typed renderer v8, "
    "typeset, preserved images, searchable original-look secondary)")
PROMPT_VERSION = "17"  # 17: single-call verse generation, flagged-only review
# Previous prompt version whose completed correction/generation
# checkpoints are still reused on Resume (same fields/gates), so
# upgrading mid-book does not redo hours of finished verses. Only
# new/unfinished work uses the current prompt version.
LEGACY_PROMPT_VERSION = "16"
# Bumped when raw page extraction/OCR changes, so Resume re-extracts
# instead of reusing damaged raw checkpoints. 10: landscape single
# pages need a real centre gutter; 11: small landscape upscale/border.
PREPROCESS_VERSION = "12"  # 12: scanned raw/PSM sample-gate OCR
