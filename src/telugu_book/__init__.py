"""Fully local Sanskrit/Hindi scanned PDF -> Telugu book pipeline."""

__version__ = "0.1.0"
# Visible build marker: logged first at every job start and shown in the
# Web UI Settings/footer, so an old server still running after a zip
# install is immediately obvious (Sarat's YouTube Resume ran old code
# twice with no way to tell). Bump on every delivered fix.
APP_BUILD = "2027-01-01.67-video-resume-honesty"
BUILD_LOG_LINE = (
    f"Telugu Book build: {APP_BUILD} "
    "(handwritten notes / mixed printed+handwritten Text PDF mode (Vision primary, Surya cross-check, Tesseract tie-break, [unclear: ...] markers, sample-first); Archive OCR visible: one-click Prefer Archive OCR resume, "
    "mantra/marker quality, fragment cleanup, "
    "5-page body sample via Pre-check, never silent front-matter "
    "1-5; completeness audit; Archive OCR cross-check; "
    "Telemetry side menu; fresh typed PDF primary download, renderer v27 exact page count (per-page fit, dense pages shrink alone, never global shrink or silent overflow), repeated running-title stripped from body, body density restored, voting v12 token-alignment + missing-line insertion + malformed-token penalty, "
    "OCR sample quality gate before full scanned runs, "
    "Vision OCR gemma4:26b strip transcription default, "
    "Tesseract-vs-vision sample gate, correction off by default, "
    "one-click Install Surya OCR (instant status check), Surya-vs-Vision-vs-Tesseract sample gate pages 1/2/3/5/51, front matter pages 2-3 forced Surya-only 400 DPI re-OCR (no sample checkpoint reuse), DOCX-first LibreOffice-shaped fresh typed renderer v27 (completeness guard: fragment body pages rendering much less than checkpoint OCR get missing best-OCR lines restored in order without duplication, front matter strict, handwritten untouched, completeness-restored pages/counts logged; running header uses script title from cover/front matter when job title is a filename slug, else de-slugified; never blank readable chart/table body pages: best OCR kept, [OCR unclear] only truly garbage/empty, unclear count/pages logged, Resume reuses checkpoints and re-OCRs only unreadable-checkpoint pages), weighted voting Surya 3/Vision 2/Tesseract 0.5 tie-break (contents+front matter Surya-only, no unclear marker when readable lines exist), constrained gemma4:31b edits + 2nd pass low-confidence words (contents expected-words only), expanded Telugu ritual dictionary/front-matter repairs, contents heading separate line + split merged entries by printed page numbers, Resume sample re-OCR via voting fingerprint, stale renderer <27 hidden, cover front lines not truncated (full author item 2 incl. గ్రంథకర్తృణా, wrap/shrink to fit), joined-variant OCR repairs on all printed text (cover/front/contents/title), front garbage stripped/merged lines split/centered, contents known terms, contents number-driven render split after each printed page number with dotted leaders each, remaining OCR word repairs with render-time dictionary defence, publication labels intact, converting menu compact cards, whole-page duplicate-version dedupe incl. short dedication pages (best single version per page, private-use/garbage glyphs stripped, headings/page numbers preserved), split-Telugu-word joins (శ్లో కములు) + పీఠిక/అంకితము heading on its own line, "
    "typeset, preserved images, searchable original-look secondary; "
    ".46 page-count underflow fails at once, no futile shrink retries; "
    ".47 Sample Resume never renames output/checkpoints; "
    ".48 stored OCR settings preserved on Resume (constrained "
    "correction/Vision/Surya choices no longer erased); "
    "card Resume buttons honour Pages/Sample and confirm selection); "
    ".49 Windows support: same zip/codebase on macOS+Windows, "
    "Start Telugu Book.bat + Install-Windows.bat, Windows tool/font "
    "paths, winget one-click installers, WINDOWS.md; "
    ".50 Windows one command is run.bat - per-process "
    "ExecutionPolicy Bypass, no system policy change; "
    ".51 Windows Python auto-install: verified runtime >=3.10, "
    "winget Python 3.12, stop on error, .venv python verified; "
    ".53 Windows Surya one-click auto-install: Install Surya OCR "
    "auto-downloads official llama.cpp win-cpu zip to "
    "%LOCALAPPDATA%\\llama.cpp (winget ggml.llamacpp + VC++ "
    "runtime fallback), then surya-ocr + ~1.4 GB model, no "
    "manual WINDOWS.md step; "
    ".52 OCR-only optional Ollama: run.bat -OcrOnly / "
    "run.sh --ocr-only skips Ollama install + models, Text PDF "
    "only works with Tesseract/Surya, Vision+Correction auto-off "
    "when no models, Ollama optional in setup status); "
    ".54 Windows Surya model-cache detection + temp-cleanup fix; "
    ".55 all options in one app (Telugu Book / Text PDF only / "
    "Real Video from Telugu script, photoreal AI video, no cartoon); "
    ".56 Real Video live progress: percent, stage, scene x/y, "
    "elapsed, ETA and heartbeat; "
    ".57 Real Video fast+resume: Balanced default (20 steps, "
    "640x368, 49 frames/scene, ~7x less diffusion work than old "
    "50-step 832x480 Quality), Fast 12 steps, Quality explicit, "
    "no CPU offload on MPS, per-scene checkpoints in "
    "web-data/video-checkpoints reused on stop/resume with same "
    "script+settings)")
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
