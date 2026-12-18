"""Fully local Sanskrit/Hindi scanned PDF -> Telugu book pipeline."""

__version__ = "0.1.0"
# Visible build marker: logged first at every job start and shown in the
# Web UI Settings/footer, so an old server still running after a zip
# install is immediately obvious (Sarat's YouTube Resume ran old code
# twice with no way to tell). Bump on every delivered fix.
APP_BUILD = "2026-12-18.8-completeness-audit"
BUILD_LOG_LINE = (
    f"Telugu Book build: {APP_BUILD} "
    "(completeness audit: selected/segmented/retained/excluded counts "
    "logged and in report, front-matter sample and paragraph-cap "
    "truncation warned, cover garbage excluded not unreadable; "
    "Archive OCR cross-check; Telemetry side menu)")
PROMPT_VERSION = "17"  # 17: single-call verse generation, flagged-only review
# Previous prompt version whose completed correction/generation
# checkpoints are still reused on Resume (same fields/gates), so
# upgrading mid-book does not redo hours of finished verses. Only
# new/unfinished work uses the current prompt version.
LEGACY_PROMPT_VERSION = "16"
# Bumped when raw page extraction/OCR changes, so Resume re-extracts
# instead of reusing damaged raw checkpoints. 10: landscape single
# pages need a real centre gutter; 11: small landscape upscale/border.
PREPROCESS_VERSION = "11"
