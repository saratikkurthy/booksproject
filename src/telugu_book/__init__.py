"""Fully local Sanskrit/Hindi scanned PDF -> Telugu book pipeline."""

__version__ = "0.1.0"
PROMPT_VERSION = "16"  # 16: bundled glossary grounding hints
# Bumped when raw page extraction/OCR changes, so Resume re-extracts
# instead of reusing damaged raw checkpoints. 9: glyph-order digital
# extraction + matra normalization (no invented consonants).
PREPROCESS_VERSION = "9"
