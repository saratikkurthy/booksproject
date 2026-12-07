"""Fully local Sanskrit/Hindi scanned PDF -> Telugu book pipeline."""

__version__ = "0.1.0"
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
