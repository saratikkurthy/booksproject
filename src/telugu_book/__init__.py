"""Fully local Sanskrit/Hindi scanned PDF -> Telugu book pipeline."""

__version__ = "0.1.0"
# Visible build marker: logged first at every job start and shown in the
# Web UI Settings/footer, so an old server still running after a zip
# install is immediately obvious (Sarat's YouTube Resume ran old code
# twice with no way to tell). Bump on every delivered fix.
APP_BUILD = "2026-12-10.4-compact-ocr-edits"
BUILD_LOG_LINE = (
    f"Telugu Book build: {APP_BUILD} "
    "(compact OCR token edits: correction returns only changed "
    "tokens, capped at 400 output tokens, instead of complete "
    "corrected lines; completed correction checkpoints are reused)")
PROMPT_VERSION = "17"  # 17: single-call verse generation, flagged-only review
# Previous prompt version whose completed correction/generation
# checkpoints are still reused on Resume (same fields/gates), so
# upgrading mid-book does not redo hours of finished verses. Only
# new/unfinished work uses the current prompt version.
LEGACY_PROMPT_VERSION = "16"
# Bumped when raw page extraction/OCR changes, so Resume re-extracts
# instead of reusing damaged raw checkpoints. 9: glyph-order digital
# extraction + matra normalization (no invented consonants).
PREPROCESS_VERSION = "9"
