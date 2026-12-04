"""End-to-end pipeline with checkpoint/resume after every unit of work.

Stage fingerprints:
- raw OCR      <- input file hash + pages + DPI + preprocessing + OCR langs
- correction   <- raw text hash + correction on/off + model + prompt version
- verse fields <- verse text hash + model + prompt version + summary target
- image        <- scene prompt + image model + size + style

Changing one stage redoes only that stage. Ctrl+C is safe at any point:
every completed page/verse/image is already on disk (atomic writes).

Exception, only when explicitly requested (keep_completed_on_model_change):
switching the LLM model inside an existing job keeps completed
correction/verse checkpoints from the previous model(s) -- same raw/verse
text and prompt version required -- and only new or unfinished work uses
the new model. A prompt-version change still invalidates as usual.
"""
from __future__ import annotations

import time
from pathlib import Path

from . import PREPROCESS_VERSION, PROMPT_VERSION
from .checkpoint import CheckpointStore, fingerprint, sha256_file
from .config import Config
from .docx_book import build_docx, chapter_verse_range, convert_docx_to_pdf, pdf_outline_pages
from .generation import correct_ocr_page, generate_verse
from .images import (
    IMAGE_QUALITY_VERSION,
    ImageBackendError,
    LocalImageGenerator,
    image_backend_available,
    should_generate,
)
from .llm import LocalLLM, generate_local
from .models import UNREADABLE, Verse, WordMeaning
from .pdf_pages import (
    devanagari_count,
    digital_text,
    ocr_image,
    parse_page_range,
    pdf_page_count,
    preprocess,
    render_page,
)
from .prompts import image_caption, image_prompt
from .segmentation import segment_pages
from .transliteration import devanagari_to_telugu, word_count


class RunLog:
    def __init__(self, path: Path, progress_callback=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.progress_callback = progress_callback
        self._fh = path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()
        if self.progress_callback:
            try:
                self.progress_callback(message)
            except Exception:
                pass  # UI reporting must never break processing

    def close(self) -> None:
        self._fh.close()


def _llm_stats_snapshot(llm) -> dict | None:
    stats = getattr(llm, "total_stats", None)
    return dict(stats) if isinstance(stats, dict) else None


def _log_llm_stats(log, label: str, before: dict | None, llm) -> None:
    after = _llm_stats_snapshot(llm)
    if not before or not after:
        return
    output_tokens = after.get("output_tokens", 0) - before.get("output_tokens", 0)
    seconds = after.get("eval_seconds", 0.0) - before.get("eval_seconds", 0.0)
    if output_tokens > 0 and seconds > 0:
        log(f"  {label}: {output_tokens} output tokens, "
            f"{output_tokens / seconds:.1f} tokens/sec")


def run_pipeline(config: Config, llm=None, image_generator=None,
                 progress_callback=None) -> dict:
    config.validate()
    if not config.input_pdf or not config.input_pdf.exists():
        raise FileNotFoundError(f"Input PDF not found: {config.input_pdf}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(config.output_dir / "run.log", progress_callback)
    checkpoint = CheckpointStore(
        config.output_dir / f".checkpoint-{config.output_name}",
        resume=config.resume,
        log=log,
    )
    try:
        return _run(config, checkpoint, log, llm, image_generator)
    except KeyboardInterrupt:
        log("Interrupted. Completed pages/verses/images are checkpointed; "
            "re-run the same command to resume from where it stopped.")
        raise
    finally:
        log.close()


def _run(config, checkpoint, log, llm, image_generator) -> dict:
    total_pages = pdf_page_count(config.input_pdf)
    pages = parse_page_range(config.pages, total_pages)
    log(f"Input: {config.input_pdf} ({total_pages} pages); processing pages {pages[0]}-{pages[-1]}"
        if len(pages) > 1 else f"Input: {config.input_pdf}; processing page {pages[0]}")

    needs_llm = not config.ocr_only and (config.ocr_correction or True)
    if needs_llm and llm is None:
        llm = LocalLLM(config.llm_backend, config.llm_model, config.llm_url,
                       timeout=config.llm_timeout, retries=config.llm_retries)
        ok, detail = llm.health()
        if not ok:
            raise RuntimeError(detail + "  (Run with --check to verify the whole setup.)")
        log(detail)

    # ---- Stage 1+2: render / digital text / OCR, checkpoint per page ----
    input_hash = sha256_file(config.input_pdf)
    source_fp = fingerprint({
        "input_sha256": input_hash, "pages": pages, "dpi": config.dpi,
        "ocr": config.ocr, "ocr_langs": config.ocr_langs,
        "preprocess": config.preprocess, "split": config.split_spreads,
        "preprocess_version": PREPROCESS_VERSION,
    })
    raw_pages: list[tuple[int, str]] = []
    for i, page_no in enumerate(pages, 1):
        name = f"page-{page_no:04d}.raw"
        cached = checkpoint.read_guarded_text(name, source_fp) if config.resume else None
        if cached is not None and not (config.retry_failed and checkpoint.is_failed(name)):
            log(f"page {i}/{len(pages)} (PDF page {page_no}): OCR checkpoint reused")
            raw_pages.append((page_no, cached))
            continue
        log(f"page {i}/{len(pages)} (PDF page {page_no}): rendering/OCR")
        try:
            text = digital_text(config.input_pdf, page_no)
            if text:
                log(f"  digital text layer found ({len(text)} chars); OCR skipped")
            elif not config.ocr:
                text = UNREADABLE
            else:
                image = render_page(config.input_pdf, page_no, config.dpi)
                gray = image.convert("L")
                histogram = gray.histogram()
                ink = sum(histogram[:180]) / max(1, image.width * image.height)
                log(f"  rendered page {page_no}: {image.width}x{image.height}px, "
                    f"ink coverage {ink * 100:.2f}%")
                parts = preprocess(image, config.split_spreads, config.preprocess)
                if len(parts) > 1:
                    log("  two-page spread split into 2 pages")
                text = "\n".join(ocr_image(part, config.ocr_langs) for part in parts)
                if devanagari_count(text) < 500:
                    # A dense printed page should yield far more. Retry with
                    # untouched halves and other page-segmentation modes,
                    # keeping whichever reads the most Devanagari.
                    log(f"  OCR yielded only {devanagari_count(text)} Devanagari "
                        "chars; trying OCR fallback variants")
                    raw_parts = preprocess(image, config.split_spreads, False)
                    from PIL import Image as PILImage

                    def transformed(source, operation):
                        return [part.transpose(operation) for part in source]

                    variants = [
                        ("mirrored halves, psm 6",
                         transformed(parts, PILImage.FLIP_LEFT_RIGHT),
                         config.ocr_langs, 6),
                        ("rotated 180 halves, psm 6",
                         transformed(parts, PILImage.ROTATE_180),
                         config.ocr_langs, 6),
                        ("flipped vertical halves, psm 6",
                         transformed(parts, PILImage.FLIP_TOP_BOTTOM),
                         config.ocr_langs, 6),
                        ("raw halves, psm 6", raw_parts, config.ocr_langs, 6),
                        ("raw halves, psm 4", raw_parts, config.ocr_langs, 4),
                        ("preprocessed, psm 4", parts, config.ocr_langs, 4),
                        ("raw halves, hin, psm 6", raw_parts, "hin", 6),
                        ("whole page, psm 4",
                         preprocess(image, "never", False),
                         config.ocr_langs, 4),
                    ]
                    for label, variant_parts, langs, psm in variants:
                        try:
                            candidate = "\n".join(
                                ocr_image(part, langs, psm=psm)
                                for part in variant_parts)
                        except Exception as exc:
                            log(f"    {label}: failed ({exc})")
                            continue
                        log(f"    {label}: {devanagari_count(candidate)} "
                            "Devanagari chars")
                        if devanagari_count(candidate) > devanagari_count(text):
                            text = candidate
            log(f"  raw OCR page {page_no}: {len(text)} chars")
            checkpoint.write_guarded_text(name, text, source_fp, {"page": page_no})
            checkpoint.clear_failed(name)
        except Exception as exc:
            log(f"  FAILED page {page_no}: {exc} (marked unreadable, continuing)")
            checkpoint.mark_failed(name, "ocr", str(exc))
            text = UNREADABLE
        raw_pages.append((page_no, text))

    checkpoint.write_text(
        "\n\n".join(f"--- page {n} ---\n{t}" for n, t in raw_pages),
        "raw_ocr.txt",
    )
    # Also copy raw OCR next to the outputs for easy inspection.
    (config.output_dir / f"{config.output_name}.raw-ocr.txt").write_text(
        "\n\n".join(f"--- page {n} ---\n{t}" for n, t in raw_pages), encoding="utf-8"
    )
    if config.ocr_only:
        log("OCR-only mode: raw OCR saved. Judge OCR quality before the full run.")
        return {"ocr_only": True, "pages": len(pages),
                "raw_ocr": str(config.output_dir / f"{config.output_name}.raw-ocr.txt")}

    # ---- Stage 3: local-LLM OCR correction, checkpoint per page ----------
    previous_models = (
        [m for m in config.previous_llm_models if m and m != config.llm_model]
        if config.keep_completed_on_model_change else [])
    if previous_models:
        log(f"Model for new/unfinished work: {config.llm_model}; completed "
            f"checkpoints from {', '.join(previous_models)} will be kept")
    corrected_pages: list[tuple[int, str]] = []
    correction_cache: dict[str, str] = {}
    for i, (page_no, raw) in enumerate(raw_pages, 1):
        name = f"page-{page_no:04d}.corrected"
        fp = fingerprint({
            "raw_sha256": fingerprint(raw), "correction": config.ocr_correction,
            "model": config.llm_model if config.ocr_correction else None,
            "prompt_version": PROMPT_VERSION,
        })
        candidate_fps = [fp] + [fingerprint({
            "raw_sha256": fingerprint(raw),
            "correction": config.ocr_correction,
            "model": model if config.ocr_correction else None,
            "prompt_version": PROMPT_VERSION,
        }) for model in previous_models]
        cached, matched_fp = (
            checkpoint.read_guarded_text_any(name, candidate_fps)
            if config.resume else (None, None))
        if cached is not None and not (config.retry_failed and checkpoint.is_failed(name)):
            kept = " (completed with previous model; kept)" \
                if matched_fp != fp else ""
            log(f"page {i}/{len(raw_pages)}: correction checkpoint reused{kept}")
            correction_cache[fp] = cached
            corrected_pages.append((page_no, cached))
            continue
        if fp in correction_cache and not (
                config.retry_failed and checkpoint.is_failed(name)):
            corrected = correction_cache[fp]
            log(f"page {i}/{len(raw_pages)}: identical page correction reused")
            checkpoint.write_guarded_text(name, corrected, fp, {"page": page_no})
            corrected_pages.append((page_no, corrected))
            continue
        if devanagari_count(raw) < 100:
            log(f"  page {page_no}: only {devanagari_count(raw)} Devanagari "
                "chars in raw OCR; marking page unreadable")
            corrected = UNREADABLE
        elif not config.ocr_correction or raw.strip() == UNREADABLE:
            corrected = raw
        else:
            log(f"page {i}/{len(raw_pages)}: OCR correction (local LLM)")
            stats_before = _llm_stats_snapshot(llm)
            try:
                corrected = correct_ocr_page(llm, raw, log=log)
                _log_llm_stats(log, "OCR correction", stats_before, llm)
                checkpoint.clear_failed(name)
            except Exception as exc:
                log(f"  FAILED correction page {page_no}: {exc} (using raw OCR, marked)")
                checkpoint.mark_failed(name, "ocr-correction", str(exc))
                corrected = raw
        log(f"  corrected page {page_no}: {len(raw)} raw chars -> "
            f"{len(corrected)} corrected chars, "
            f"{corrected.count(UNREADABLE)} unreadable marker(s)")
        correction_cache[fp] = corrected
        checkpoint.write_guarded_text(name, corrected, fp, {"page": page_no})
        corrected_pages.append((page_no, corrected))

    (config.output_dir / f"{config.output_name}.corrected.txt").write_text(
        "\n\n".join(f"--- page {n} ---\n{t}" for n, t in corrected_pages), encoding="utf-8"
    )

    # ---- Stage 4+5: segmentation + deterministic transliteration ---------
    chapters, verses = segment_pages(corrected_pages)
    if config.max_verses:
        verses = verses[:config.max_verses]
    log(f"Segmentation: {len(chapters)} chapter(s), {len(verses)} verse(s)/segment(s), "
        f"{sum(1 for v in verses if v.is_unreadable)} unreadable")
    checkpoint.write_json(
        {"chapters": [c.to_dict() for c in chapters],
         "verses": [v.to_dict() for v in verses]},
        "segmentation.json",
    )

    # ---- Stage 6-8: pratipadartha / tatparyam / longer summary -----------
    def save_verse(verse: Verse) -> None:
        checkpoint.write_json(verse.to_dict(), "verses", f"{verse.id}.json")

    generation_cache: dict[str, tuple[list[WordMeaning], str, str]] = {}
    for verse in verses:
        if verse.is_unreadable:
            save_verse(verse)
            continue
        verse.telugu = devanagari_to_telugu(verse.devanagari)
        gen_fp = fingerprint({
            "verse": verse.devanagari, "model": config.llm_model,
            "backend": config.llm_backend, "prompt_version": PROMPT_VERSION,
            "summary_min_words": config.summary_min_words,
        })
        verse.generation_fingerprint = gen_fp
        candidate_gen_fps = [gen_fp] + [fingerprint({
            "verse": verse.devanagari, "model": model,
            "backend": config.llm_backend, "prompt_version": PROMPT_VERSION,
            "summary_min_words": config.summary_min_words,
        }) for model in previous_models]
        saved = checkpoint.read_json("verses", f"{verse.id}.json") if config.resume else None
        kept_from_previous_model = False
        if (saved
                and saved.get("generation_fingerprint") in candidate_gen_fps
                and saved.get("devanagari") == verse.devanagari):
            restored = Verse.from_dict(saved)
            kept_from_previous_model = (
                saved.get("generation_fingerprint") != gen_fp)
            # Keep fresh segmentation identity; restore generated fields.
            # Keep the original fingerprint too, so the checkpoint still
            # records which model actually produced these fields.
            verse.generation_fingerprint = saved["generation_fingerprint"]
            verse.pratipadartha = restored.pratipadartha
            verse.tatparyam = restored.tatparyam
            verse.summary = restored.summary
            verse.image_path = restored.image_path
            verse.image_caption = restored.image_caption
            verse.image_prompt = restored.image_prompt
            verse.image_fingerprint = restored.image_fingerprint
            verse.status = restored.status
            verse.error = restored.error
        elif saved:
            log(f"verse {verse.global_index}: checkpoint ignored "
                "(verse text/model/settings changed); regenerating")
        save_verse(verse)  # transliteration checkpointed immediately

        complete = bool(verse.pratipadartha and verse.tatparyam and verse.summary)
        if complete:
            generation_cache[gen_fp] = (
                [WordMeaning(w.word, w.meaning) for w in verse.pratipadartha],
                verse.tatparyam,
                verse.summary,
            )
        elif gen_fp in generation_cache and not (
                config.retry_failed and checkpoint.is_failed(verse.id)):
            words, tatparyam, summary = generation_cache[gen_fp]
            verse.pratipadartha = [WordMeaning(w.word, w.meaning) for w in words]
            verse.tatparyam = tatparyam
            verse.summary = summary
            verse.status = "done"
            verse.error = ""
            verse.generation_fingerprint = gen_fp
            save_verse(verse)
            checkpoint.clear_failed(verse.id)
            log(f"verse {verse.global_index}/{len(verses)} done "
                "(identical segment reused)")
            continue
        if complete and not (config.retry_failed and checkpoint.is_failed(verse.id)):
            kept = " (completed with previous model; kept)" \
                if kept_from_previous_model else ""
            log(f"verse {verse.global_index}/{len(verses)} done "
                f"(checkpoint reused{kept})")
            continue
        if checkpoint.is_failed(verse.id) and not config.retry_failed and verse.status == "failed":
            log(f"verse {verse.global_index}/{len(verses)} previously failed; "
                "use --retry-failed to reprocess only failed units")
            continue
        log(f"verse {verse.global_index}/{len(verses)}: pratipadartha/tatparyam/summary")
        stats_before = _llm_stats_snapshot(llm)
        try:
            generate_verse(
                llm, verse, config.summary_min_words, checkpoint=save_verse,
                progress=lambda field, v=verse: log(
                    f"verse {v.global_index}/{len(verses)}: {field} "
                    f"({len(v.devanagari)} source chars)"),
            )
            # New/unfinished fields were just generated with the current
            # model, so the checkpoint fingerprint becomes the current one
            # (a fully kept previous-model verse never reaches here).
            verse.generation_fingerprint = gen_fp
            save_verse(verse)
            checkpoint.clear_failed(verse.id)
            generation_cache[gen_fp] = (
                [WordMeaning(w.word, w.meaning) for w in verse.pratipadartha],
                verse.tatparyam,
                verse.summary,
            )
            _log_llm_stats(log, f"verse {verse.global_index} generation",
                           stats_before, llm)
            log(f"verse {verse.global_index} done "
                f"(tatparyam {word_count(verse.tatparyam)} words, "
                f"summary {word_count(verse.summary)} words)")
        except Exception as exc:
            verse.status = "failed"
            verse.error = str(exc)
            save_verse(verse)
            checkpoint.mark_failed(verse.id, "generation", str(exc))
            log(f"  FAILED verse {verse.global_index}: {exc} (marked, continuing)")

    # ---- Stage 9: local images, cached, failure-isolated -----------------
    images_done = images_skipped = 0
    if config.images:
        available, detail = (True, "injected generator") if image_generator else image_backend_available()
        if not available:
            log(f"Images skipped: {detail}")
            images_skipped = len(verses)
        else:
            if image_generator is None:
                image_generator = LocalImageGenerator(
                    config.image_model, config.image_size, config.image_style
                )
            seen_chapters: set[int] = set()
            backend_failed = False
            for verse in verses:
                if verse.is_unreadable or not verse.tatparyam:
                    verse.image_path = ""
                    continue
                first_in_chapter = verse.chapter_index not in seen_chapters
                if not should_generate(verse.global_index, first_in_chapter,
                                       config.image_frequency, config.image_every):
                    # Do not let an older per-verse image checkpoint leak
                    # into a book now configured for one image per chapter.
                    verse.image_path = ""
                    continue
                seen_chapters.add(verse.chapter_index)
                image_path = checkpoint.path("images", f"{verse.id}.png")
                meta_name = f"{verse.id}.image"
                image_fp = fingerprint({
                    "tatparyam": verse.tatparyam, "summary": verse.summary,
                    "model": config.image_model, "size": config.image_size,
                    "style": config.image_style,
                    "quality": IMAGE_QUALITY_VERSION,
                })
                if (config.resume and image_path.exists()
                        and verse.image_fingerprint == image_fp):
                    verse.image_path = str(image_path)
                    log(f"verse {verse.global_index}: image checkpoint reused")
                    images_done += 1
                    continue
                if image_path.exists() and verse.image_fingerprint != image_fp:
                    log(f"verse {verse.global_index}: image checkpoint ignored "
                        "(image settings/scene changed); regenerating")
                    verse.image_prompt = ""
                    verse.image_caption = ""
                if backend_failed:
                    # Model could not load; do not repeat the load (or an
                    # LLM scene-prompt call) for every remaining verse.
                    # Checkpointed images above are still reused.
                    images_skipped += 1
                    continue
                try:
                    if not verse.image_prompt:
                        system, prompt = image_prompt(verse.tatparyam, verse.summary)
                        verse.image_prompt = generate_local(
                            llm, system, prompt, temperature=0.4,
                            max_tokens=120, context_tokens=8192)
                        save_verse(verse)
                    log(f"verse {verse.global_index}: generating local image")
                    image_generator.generate(verse.image_prompt, image_path)
                    if not verse.image_caption:
                        try:
                            system, prompt = image_caption(verse.summary)
                            verse.image_caption = generate_local(
                                llm, system, prompt, temperature=0.4,
                                max_tokens=120, context_tokens=8192)
                        except Exception:
                            verse.image_caption = verse.summary.split("।")[0][:120]
                    verse.image_path = str(image_path)
                    verse.image_fingerprint = image_fp
                    save_verse(verse)
                    checkpoint.clear_failed(meta_name)
                    images_done += 1
                except ImageBackendError as exc:
                    backend_failed = True
                    images_skipped += 1
                    checkpoint.mark_failed(meta_name, "image", str(exc))
                    log(f"  image skipped for verse {verse.global_index}: {exc}")
                    log("  remaining new images skipped (image model failed "
                        "to load once); the book will still be built")
                except Exception as exc:
                    images_skipped += 1
                    checkpoint.mark_failed(meta_name, "image", str(exc))
                    log(f"  image skipped for verse {verse.global_index}: {exc}")

    # ---- Stage 10: DOCX first, LibreOffice PDF, TOC page-number pass -----
    docx_path = config.output_dir / f"{config.output_name}.docx"
    pdf_path = config.output_dir / f"{config.output_name}.pdf"
    build_docx(chapters, verses, docx_path, config.book_title,
               telugu_font=config.telugu_font, devanagari_font=config.devanagari_font,
               show_devanagari=config.show_devanagari)
    log(f"Word book written: {docx_path}")
    convert_docx_to_pdf(docx_path, pdf_path, telugu_font=config.telugu_font)
    log(f"PDF book written: {pdf_path}")

    outline = pdf_outline_pages(pdf_path)
    toc_pages: dict[str, int] = {}
    for chapter in chapters:
        heading = chapter.title_telugu + chapter_verse_range(chapter, verses)
        if heading in outline:
            toc_pages[chapter.bookmark] = outline[heading]
    if toc_pages:
        # Second pass: same layout, now with true TOC page numbers.
        build_docx(chapters, verses, docx_path, config.book_title,
                   telugu_font=config.telugu_font, devanagari_font=config.devanagari_font,
                   show_devanagari=config.show_devanagari, toc_page_numbers=toc_pages)
        convert_docx_to_pdf(docx_path, pdf_path, telugu_font=config.telugu_font)
        log(f"TOC page numbers updated from PDF outline: {toc_pages}")
    else:
        log("TOC page numbers: update the TOC field in Word (right-click > Update Field); "
            "PDF bookmarks/links are already clickable.")

    violations = [
        v.id for v in verses
        if v.tatparyam and v.summary and word_count(v.summary) <= word_count(v.tatparyam)
    ]
    report = {
        "title": config.book_title,
        "pages_processed": pages,
        "chapters": len(chapters),
        "verses_found": len(verses),
        "unreadable_verses": sum(1 for v in verses if v.is_unreadable),
        "failed_verses": sum(1 for v in verses if v.status == "failed"),
        "summary_length_violations": violations,
        "images_generated_or_reused": images_done,
        "images_skipped": images_skipped,
        "docx": str(docx_path),
        "pdf": str(pdf_path),
        "checkpoint": str(checkpoint.root),
        "failures": checkpoint.failures(),
        "note": "Machine-generated meanings are a draft; verify before publication.",
    }
    checkpoint.write_json(report, "run_report.json")
    (config.output_dir / f"{config.output_name}.report.json").write_text(
        __import__("json").dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"Done: {report['verses_found']} verses, {report['unreadable_verses']} unreadable, "
        f"{report['failed_verses']} failed, {images_done} images. "
        "Sample-first gate: approve this sample before a full-book run.")
    return report
