from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .check_setup import print_checks, run_checks
from .config import Config, DEFAULT_IMAGE_MODEL, DEFAULT_IMAGE_STYLE
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="telugu-book",
        description=(
            "Fully local Sanskrit/Telugu/Hindi/English PDF -> Telugu book. "
            "Sanskrit: Telugu lipi, pratipadartha, tatparyam, longer "
            "summary. Telugu: Telugu-script Sanskrit verses with the "
            "same fields, original shown once. Hindi/English: "
            "paragraph-wise Telugu translation. "
            "Images; DOCX + PDF with clickable TOC; checkpoint/resume. "
            "No cloud APIs."
        ),
    )
    p.add_argument("input_pdf", nargs="?", type=Path, help="Scanned (or digital) source PDF")
    p.add_argument("--web", action="store_true",
                   help="Start the local web interface + chatbot (all progress in browser)")
    p.add_argument("--host", default="0.0.0.0", help="Web UI bind address (LAN/private Tailscale, access-code protected)")
    p.add_argument("--port", type=int, default=64765, help="Web UI port")
    p.add_argument("--web-data-dir", type=Path, default=Path("web-data"),
                   help="Web UI jobs/outputs folder")
    p.add_argument("--check", action="store_true",
                   help="Verify packages, tesseract languages, fonts, LibreOffice, local model; fail fast")
    p.add_argument("--source-language", default="sanskrit",
                   choices=["sanskrit", "telugu", "hindi", "english", "sanskrit-hindi"],
                   help="Source book language: sanskrit = verse mode with "
                        "pratipadartha/tatparyam/vivaranam (default; "
                        "sanskrit-hindi is an alias); telugu = "
                        "Telugu-script Sanskrit verse mode with the same "
                        "fields; hindi/english = paragraph-wise Telugu "
                        "translation")
    p.add_argument("--telugu", dest="source_language",
                   action="store_const", const="telugu",
                   help="Alias for --source-language telugu")
    p.add_argument("--english", dest="source_language",
                   action="store_const", const="english",
                   help="Alias for --source-language english")
    p.add_argument("--hindi", dest="source_language",
                   action="store_const", const="hindi",
                   help="Alias for --source-language hindi")
    p.add_argument("--telugu-text", dest="conversion_mode",
                   action="store_const", const="telugu-text",
                   default="book",
                   help="Plain conversion: scanned Telugu PDF -> "
                        "searchable same-look PDF + TXT (tel OCR only; "
                        "no translation/pratipadartha/images). "
                        "Distinct from --source-language telugu verse "
                        "mode. The Web UI option is primary.")
    p.add_argument("--ocr-only", action="store_true",
                   help="OCR + save raw text only, no LLM calls (judge OCR quality first)")
    p.add_argument("--sample", action="store_true",
                   help="Sample-first gate: auto 5-page body sample (skips front matter) unless --pages is given")
    p.add_argument("--pages", help='Page range, e.g. "1-2" for a trial or "1-5,9"')
    p.add_argument("--output-dir", type=Path, default=Path("output"))
    p.add_argument("--output-name", default="telugu-book")
    p.add_argument("--title", help="Book title (default: input file name)")
    p.add_argument("--subtitle", help="Cover/title-page subtitle")
    p.add_argument("--source-note", help="Source/manuscript note for title page and introduction")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--ocr-langs", default=None,
                   help="Tesseract languages (default: san+hin for Sanskrit, "
                        "tel for Telugu, hin for Hindi, eng for English)")
    p.add_argument("--no-ocr", dest="ocr", action="store_false",
                   help="Digital PDFs only: never OCR")
    p.add_argument("--force-ocr", action="store_true",
                   help="Ignore the digital text layer and OCR the rendered "
                        "page (use when extraction damages Devanagari matras)")
    p.add_argument("--no-ocr-correction", dest="ocr_correction", action="store_false",
                   help="Skip the local-LLM OCR correction pass")
    p.add_argument("--no-preprocess", dest="preprocess", action="store_false")
    p.add_argument("--split-spreads", choices=["auto", "always", "never"], default="auto")
    p.add_argument("--llm-backend", choices=["ollama", "llamacpp"], default="ollama")
    p.add_argument("--model", dest="llm_model", default="qwen2.5:32b-instruct-q4_K_M",
                   help="Local model name, e.g. qwen2.5:32b-instruct-q4_K_M (quality) "
                        "or qwen2.5:14b-instruct-q4_K_M (about twice as fast)")
    p.add_argument("--llm-url", default="http://127.0.0.1:11434",
                   help="Local runtime URL only (127.0.0.1/localhost); cloud URLs are refused")
    p.add_argument("--workers", type=int, default=8,
                   help="Parallel local-LLM workers for OCR correction and verse "
                        "generation (default 8; effective concurrency is capped "
                        "at 8; set OLLAMA_NUM_PARALLEL=8)")
    p.add_argument("--images", dest="images", action="store_true", default=True)
    p.add_argument("--no-images", dest="images", action="store_false")
    p.add_argument("--image-frequency", choices=["scene", "chapter", "verse", "section"], default="scene")
    p.add_argument("--image-every", type=int, default=12,
                   help="Scene images about every N verses")
    p.add_argument("--image-model", default=DEFAULT_IMAGE_MODEL)
    p.add_argument("--image-size", type=int, default=1024)
    p.add_argument("--image-style", default=DEFAULT_IMAGE_STYLE)
    p.add_argument("--summary-min-words", type=int, default=None,
                   help="Minimum summary words (always also longer than tatparyam)")
    p.add_argument("--generation-mode", choices=["single", "multi"],
                   default="single",
                   help="single (default): one LLM call per verse for "
                        "pratipadartha/tatparyam/vivaranam/bhavam/note, "
                        "validated, per-field fallback; multi: one call "
                        "per field")
    p.add_argument("--review-mode", choices=["flagged", "full", "none"],
                   default="flagged",
                   help="flagged (default): quality-review only verses "
                        "with mechanical flags; full: review every "
                        "verse/paragraph; none: no review")
    p.add_argument("--quality-review", dest="quality_review",
                   action="store_true", default=None,
                   help="Full draft-review-revise each verse")
    p.add_argument("--no-quality-review", dest="quality_review",
                   action="store_false")
    p.add_argument("--correction-model", default=None,
                   help="Local model used only for OCR/page/verse correction; "
                        "main --model generates Telugu meanings. Example: "
                        "--model gemma4:26b --correction-model qwen3:32b-q4_K_M")
    p.add_argument("--vision-model", default=None,
                   help="Multimodal local model to transcribe page images "
                        "instead of Tesseract, e.g. --vision-model gemma4:31b")
    p.add_argument("--review-model", default=None,
                   help="Different local model to cross-check/revise each "
                        "verse draft, e.g. --review-model qwen3:32b-q4_K_M")
    p.add_argument("--think", action="store_true", default=False,
                   help="Enable model thinking/reasoning (slower, may improve meanings)")
    p.add_argument("--quality-model", default=None,
                   help="Denser local model used only to re-run verses "
                        "with automatic quality flags (placeholder, "
                        "tautology, word-list, copied vivaranam, missing "
                        "fields); the version with fewer flags is kept. "
                        "Example: --model qwen3:30b-a3b-instruct-2507-q4_K_M "
                        "--quality-model qwen3:32b-q4_K_M")
    p.add_argument("--show-devanagari", action="store_true", default=True,
                   help="Show original Devanagari verse (default)")
    p.add_argument("--hide-devanagari", dest="show_devanagari", action="store_false")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="Ignore/archive the checkpoint and start fresh")
    p.add_argument("--retry-failed", action="store_true",
                   help="Reprocess only previously failed pages/verses/images (plus unfinished)")
    p.add_argument("--telemetry-db", type=Path,
                   default=Path("web-data/telemetry.db"),
                   help="Local SQLite token telemetry DB "
                        "(default web-data/telemetry.db)")
    p.add_argument("--job-id", default="",
                   help="Stable book/job id for telemetry "
                        "(default: derived from output folder)")
    p.add_argument("--max-verses", type=int, default=None,
                   help="Stop after N verses/paragraphs (extra sample control)")
    return p


def config_from_args(args: argparse.Namespace) -> Config:
    pages = args.pages
    sample_reason = ""
    if args.sample and not pages:
        rec = None
        if args.input_pdf and Path(args.input_pdf).is_file():
            from .precheck import analyze_pdf
            rec = (analyze_pdf(args.input_pdf) or {}).get(
                "sample_recommendation")
        if rec and rec.get("page_spec"):
            pages = rec["page_spec"]
            sample_reason = rec.get("reason") or ""
        else:
            pages = "5-9"
            sample_reason = ("Auto body sample (heuristic): pages "
                             "5-9 to skip cover/front matter.")
        print(f"Sample pages: {pages} ({sample_reason})")
    elif args.sample and pages:
        sample_reason = f"Explicit sample Pages {pages}."
    output_name = args.output_name
    if args.sample and output_name == "telugu-book":
        output_name = "telugu-book-sample"
    llm_url = args.llm_url
    if args.llm_backend == "llamacpp" and llm_url == "http://127.0.0.1:11434":
        llm_url = "http://127.0.0.1:8080"
    return Config(
        input_pdf=args.input_pdf,
        output_dir=args.output_dir,
        output_name=output_name,
        title=args.title,
        subtitle=args.subtitle,
        source_note=args.source_note,
        pages=pages,
        sample_mode=bool(args.sample),
        sample_reason=sample_reason,
        dpi=args.dpi,
        source_language=args.source_language,
        conversion_mode=args.conversion_mode,
        ocr=args.ocr,
        force_ocr=args.force_ocr,
        ocr_langs=args.ocr_langs,
        ocr_correction=args.ocr_correction,
        preprocess=args.preprocess,
        split_spreads=args.split_spreads,
        llm_backend=args.llm_backend,
        llm_model=args.llm_model,
        llm_url=llm_url,
        workers=args.workers,
        images=args.images,
        image_frequency=args.image_frequency,
        image_every=args.image_every,
        image_model=args.image_model,
        image_size=args.image_size,
        image_style=args.image_style,
        summary_min_words=args.summary_min_words,
        generation_mode=args.generation_mode,
        review_mode=("full" if args.quality_review else
                     "none" if args.quality_review is False
                     else args.review_mode),
        quality_review=args.quality_review is not False,
        quality_model=args.quality_model,
        correction_model=args.correction_model,
        think=args.think,
        vision_model=args.vision_model,
        review_model=args.review_model,
        show_devanagari=args.show_devanagari,
        resume=args.resume,
        retry_failed=args.retry_failed,
        ocr_only=args.ocr_only,
        max_verses=args.max_verses,
        telemetry_db_path=getattr(args, "telemetry_db", None),
        job_id=getattr(args, "job_id", "") or "",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    try:
        if args.web:
            import os

            from .web import WebApp

            if args.ocr_only:
                os.environ["TELUGU_BOOK_OCR_ONLY"] = "1"
            WebApp(args.web_data_dir).serve(args.host, args.port)
            return 0
        config.validate()
        if args.check:
            return 0 if print_checks(run_checks(config)) else 1
        if not config.input_pdf:
            build_parser().print_usage(sys.stderr)
            print("error: input_pdf is required (or use --check)", file=sys.stderr)
            return 2
        run_pipeline(config)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
