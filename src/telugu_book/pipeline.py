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
the new model.

Prompt version 17 (single-call generation, flagged-only review) also
keeps completed prompt-16 correction/generation checkpoints: the fields
and quality gates are unchanged, so upgrading mid-book must not redo
hours of finished verses. Only new/unfinished work uses version 17.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from . import LEGACY_PROMPT_VERSION, PREPROCESS_VERSION, PROMPT_VERSION
from .checkpoint import CheckpointStore, fingerprint, sha256_file
from .config import Config
from .docx_book import LBL_INTRO, build_docx, chapter_label, convert_docx_to_pdf, pdf_outline_pages
from .generation import (
    correct_ocr_page, correct_verse_text, generate_verse,
    translate_paragraph)
from .images import (
    IMAGE_QUALITY_VERSION,
    ImageBackendError,
    LocalImageGenerator,
    image_backend_available,
    should_generate,
)
from .llm import LLMUnavailableError, LocalLLM, generate_local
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
from .prompts import (
    book_introduction, cover_prompt, image_caption, image_prompt,
    translate_heading)
from .quality import needs_rerun, quality_flags
from .segmentation import segment_pages
from .transliteration import contains_telugu, devanagari_to_telugu, word_count
from .website import detect_source_language, extract_readable, fetch_website, segment_website


def _digital_text(config, page_no: int) -> str:
    """Digital text for the configured source language.

    Falls back to the two-argument call so test doubles/monkeypatches of
    digital_text keep working.
    """
    import inspect
    try:
        params = inspect.signature(digital_text).parameters
    except (TypeError, ValueError):
        params = {}
    if "source_language" in params or len(params) >= 3:
        return digital_text(config.input_pdf, page_no,
                            source_language=config.source_language)
    return digital_text(config.input_pdf, page_no)


def _source_letter_count(text: str, source_language: str) -> int:
    import re as _re
    if source_language == "english":
        return len(_re.findall(r"[A-Za-z]", text or ""))
    if source_language == "telugu":
        return len(_re.findall(r"[\u0c00-\u0c7f]", text or ""))
    return devanagari_count(text)


def _generation_fingerprint(config, verse, model, context: str,
                            legacy: bool = False,
                            legacy_quality_review: bool = True) -> str:
    """Verse/paragraph generation fingerprint.

    legacy=True reproduces the prompt-16 fingerprint exactly, so
    completed checkpoints from before single-call generation are
    recognised and kept on Resume instead of being regenerated.
    """
    if config.is_prose:
        data = {
            "source_text": verse.source_text,
            "source_language": config.source_language,
            "stage": "paragraph-translation",
            "model": model, "backend": config.llm_backend,
            "prompt_version": LEGACY_PROMPT_VERSION if legacy else PROMPT_VERSION,
            "think": config.think,
            "review_model": config.review_model,
            "context": context,
        }
        if legacy:
            data["quality_review"] = legacy_quality_review
        else:
            data["review_mode"] = config.review_mode
        return fingerprint(data)
    data = {
        "verse": verse.devanagari, "model": model,
        "backend": config.llm_backend,
        "prompt_version": LEGACY_PROMPT_VERSION if legacy else PROMPT_VERSION,
        "summary_min_words": config.summary_min_words,
        "think": config.think,
        "review_model": config.review_model,
        "context": context,
    }
    if config.source_language == "telugu":
        data["source_language"] = "telugu"
    if legacy:
        data["quality_review"] = legacy_quality_review
    else:
        data["generation_mode"] = config.generation_mode
        data["review_mode"] = config.review_mode
    return fingerprint(data)


def _wait_with_heartbeat(log, label: str, futures, started: float) -> None:
    """Wait for parallel work, logging every minute so the UI never looks stuck."""
    pending = set(futures)
    total = len(pending)
    while pending:
        done, pending = wait(pending, timeout=60,
                              return_when=FIRST_COMPLETED)
        for future in done:
            try:
                future.result()
            except BaseException:
                # Circuit breaker: do not let queued groups start after a
                # stage-stopping failure (especially Ollama HTTP 5xx).
                # Running groups also check their stage stop event before
                # beginning new work; completed checkpoints stay on disk.
                for queued in pending:
                    queued.cancel()
                raise
        if pending:
            elapsed = int(time.monotonic() - started)
            log(f"{label} still running: {total - len(pending)}/{total} "
                f"task(s) complete, {len(pending)} pending, "
                f"{elapsed // 60}m {elapsed % 60:02d}s elapsed")


class RunLog:
    def __init__(self, path: Path, progress_callback=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.progress_callback = progress_callback
        self._fh = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        with self._lock:
            print(line, flush=True)
            self._fh.write(line + "\n")
            self._fh.flush()
            if self.progress_callback:
                try:
                    self.progress_callback(message)
                except Exception:
                    pass  # UI reporting must never break processing

    def close(self) -> None:
        with self._lock:
            self._fh.close()


def _llm_stats_snapshot(llm) -> dict | None:
    # Prefer per-thread stats so parallel workers do not attribute each
    # other's tokens to the verse/page they are processing.
    snapshot = getattr(llm, "thread_stats_snapshot", None)
    if callable(snapshot):
        return snapshot()
    stats = getattr(llm, "total_stats", None)
    return dict(stats) if isinstance(stats, dict) else None


def _llm_total_snapshot(llm) -> dict | None:
    stats = getattr(llm, "total_stats", None)
    return dict(stats) if isinstance(stats, dict) else None


def _log_aggregate_stats(log, label: str, before: dict | None, llm,
                         started: float, workers: int) -> None:
    after = _llm_total_snapshot(llm)
    elapsed = max(time.monotonic() - started, 0.001)
    if before and after:
        output_tokens = after.get("output_tokens", 0) - before.get(
            "output_tokens", 0)
        if output_tokens > 0:
            log(f"{label} aggregate: {output_tokens} output tokens in "
                f"{elapsed:.1f} sec = {output_tokens / elapsed:.1f} "
                f"tokens/sec across {workers} worker(s)")
            return
    log(f"{label} aggregate: finished in {elapsed:.1f} sec "
        f"across {workers} worker(s)")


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
    if config.is_website:
        if config.input_website and not config.input_website.exists() \
                and not config.website_url:
            raise FileNotFoundError(
                f"Website extraction not found: {config.input_website}")
    elif not config.input_pdf or not config.input_pdf.exists():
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
    except LLMUnavailableError as exc:
        log(f"Stopped because the local LLM is unavailable: {exc} "
            "Completed pages/verses/images are checkpointed and unfinished "
            "work was not marked failed; restart Ollama, then Resume.")
        raise
    finally:
        log.close()


def _load_website(config, log) -> dict:
    """Extracted website blocks: reuse the saved extraction on Resume,
    fetch (SSRF-guarded) only when it is missing or unusable.

    A 0-block / empty-text checkpoint (e.g. saved before div/br
    extraction existed) is invalidated and refetched on Resume instead
    of failing forever with "no readable text".
    """
    if config.input_website and config.input_website.exists():
        try:
            data = json.loads(
                config.input_website.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if data and data.get("blocks") and str(
                data.get("text") or "").strip():
            log(f"Website extraction checkpoint reused: "
                f"{data.get('title')!r} "
                f"({len(data.get('blocks', []))} block(s))")
            return data
        if config.website_url:
            log("Website extraction checkpoint has 0 readable block(s); "
                "invalidating it and fetching the page again")
        elif data is not None:
            return data
    if not config.website_url:
        raise FileNotFoundError(
            f"Website extraction not found: {config.input_website}")
    log(f"Fetching website: {config.website_url}")
    fetched = fetch_website(config.website_url)
    data = extract_readable(fetched["html"], fetched["final_url"])
    data.update({"url": fetched["url"], "final_url": fetched["final_url"]})
    if config.input_website:
        config.input_website.parent.mkdir(parents=True, exist_ok=True)
        config.input_website.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8")
    log(f"Website fetched: {data['title']!r}, "
        f"{len(data['blocks'])} readable block(s), "
        f"{len(data['text'])} chars")
    return data


def _run(config, checkpoint, log, llm, image_generator) -> dict:
    website = _load_website(config, log) if config.is_website else None
    if website is not None:
        total_pages = 1
        pages = [1]
        if not config.title and website.get("title"):
            config.title = website["title"]
        url = config.website_url or website.get("final_url") or ""
        if url and url not in (config.source_note or ""):
            config.source_note = (
                f"{config.source_note} " if config.source_note else ""
            ) + f"Source website: {url}"
        if config.source_language == "auto":
            config.source_language = detect_source_language(
                website.get("text", ""))
            log(f"Source language auto-detected: {config.source_language} "
                "(Telugu script = Telugu verse mode, Devanagari page = "
                "Hindi prose, otherwise English prose; choose Sanskrit "
                "for Devanagari verse mode)")
        log(f"Input: website {url} ({website.get('title')!r}); "
            "headings = chapters, paragraphs = "
            + ("verses (Telugu-script Sanskrit mode)"
               if config.is_telugu else
               "verses (Sanskrit mode)" if not config.is_prose
               else "paragraphs"))
    else:
        total_pages = pdf_page_count(config.input_pdf)
        pages = parse_page_range(config.pages, total_pages)
        log(f"Input: {config.input_pdf} ({total_pages} pages); processing pages {pages[0]}-{pages[-1]}"
            if len(pages) > 1 else f"Input: {config.input_pdf}; processing page {pages[0]}")

    log(f"Source language: {config.source_language}"
        + (" (paragraph-wise Telugu translation)" if config.is_prose
           else " (Telugu-script Sanskrit verse mode)"
           if config.is_telugu else " (verse mode)"))
    needs_llm = not config.ocr_only and (config.ocr_correction or True)
    quality_llm = None
    correction_llm = None
    review_llm = None
    correction_model = config.correction_model or config.llm_model
    if needs_llm and llm is None:
        llm = LocalLLM(config.llm_backend, config.llm_model, config.llm_url,
                       timeout=config.llm_timeout, retries=config.llm_retries,
                       think=config.think)
        ok, detail = llm.health()
        if not ok:
            raise RuntimeError(detail + "  (Run with --check to verify the whole setup.)")
        log(detail)
        if config.quality_model and config.quality_model != config.llm_model:
            quality_llm = LocalLLM(
                config.llm_backend, config.quality_model, config.llm_url,
                timeout=config.llm_timeout, retries=config.llm_retries,
                       think=config.think)
            ok, detail = quality_llm.health()
            if not ok:
                raise RuntimeError(
                    "Quality model for selective re-run is not available: "
                    + detail)
            log(f"Selective re-run model: {config.quality_model} "
                "(only auto-flagged verses)")
        if correction_model != config.llm_model:
            correction_llm = LocalLLM(
                config.llm_backend, correction_model, config.llm_url,
                timeout=config.llm_timeout, retries=config.llm_retries,
                think=False)
            ok, detail = correction_llm.health()
            if not ok:
                raise RuntimeError(
                    "Correction model is not available: " + detail)
            log(f"Correction model: {correction_model} "
                "(OCR/page/verse correction only)")
        if config.review_model and config.review_model != config.llm_model:
            review_llm = LocalLLM(
                config.llm_backend, config.review_model, config.llm_url,
                timeout=config.llm_timeout, retries=config.llm_retries,
                think=False)
            ok, detail = review_llm.health()
            if not ok:
                raise RuntimeError("Review model is not available: " + detail)
            log(f"Review model: {config.review_model} "
                "(cross-checks each verse draft)")
    elif needs_llm:
        # Injected LLM (tests): reuse it for the selective re-run.
        quality_llm = llm
        correction_llm = llm
        review_llm = llm
    if correction_llm is None:
        correction_llm = llm
    if config.effective_workers != config.workers:
        log(f"Worker safeguard: using {config.effective_workers} effective "
            f"workers instead of requested {config.workers}; real-book "
            "prompts made Ollama return HTTP 500 at 16/64 workers. Set "
            "OLLAMA_NUM_PARALLEL=8.")
    previous_models = (
        [m for m in config.previous_llm_models if m and m != config.llm_model]
        if config.keep_completed_on_model_change else [])

    if website is not None:
        # Clean digital text: no OCR and no LLM correction (same rule as
        # a typeset PDF text layer). Raw/corrected files still written
        # so downloads/chat/review behave exactly like a PDF job.
        extracted = website.get("text", "")
        if not extracted.strip():
            raise ValueError(
                "No readable text found on that web page. It may need "
                "JavaScript/login, or the URL may not be an article page.")
        raw_pages = [(1, extracted)]
        (config.output_dir / f"{config.output_name}.raw-ocr.txt").write_text(
            extracted, encoding="utf-8")
        (config.output_dir / f"{config.output_name}.extracted.txt").write_text(
            extracted, encoding="utf-8")
        if config.ocr_only:
            log("OCR-only mode: extracted website text saved.")
            return {"ocr_only": True, "pages": 1,
                    "raw_ocr": str(config.output_dir
                                   / f"{config.output_name}.raw-ocr.txt")}
        corrected_by_index = {1: extracted}
        log("Website text preserved exactly; OCR/correction skipped")
    else:
        # ---- Stage 1+2: render / digital text / OCR, checkpoint per page ----
        input_hash = sha256_file(config.input_pdf)
        source_fp_data = {
            "input_sha256": input_hash, "pages": pages, "dpi": config.dpi,
            "ocr": config.ocr, "force_ocr": config.force_ocr,
            "vision_model": config.vision_model,
            "ocr_langs": config.ocr_langs,
            "preprocess": config.preprocess, "split": config.split_spreads,
            "preprocess_version": PREPROCESS_VERSION,
        }
        if config.source_language != "sanskrit":
            # Sanskrit keeps its legacy fingerprint so existing checkpoints
            # are not invalidated; other modes can never collide with it
            # or with each other.
            source_fp_data["source_language"] = config.source_language
        source_fp = fingerprint(source_fp_data)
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
                text = "" if config.force_ocr else _digital_text(config, page_no)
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
                    if config.vision_model:
                        import base64 as _b64
                        import io as _io
                        vision_llm = LocalLLM(
                            config.llm_backend, config.vision_model,
                            config.llm_url, timeout=config.llm_timeout,
                            retries=config.llm_retries, think=False)
                        texts = []
                        for part in parts:
                            img = part.convert("RGB")
                            if img.width > 1600:
                                img = img.resize(
                                    (1600, int(img.height * 1600 / img.width)))
                            buf = _io.BytesIO()
                            img.save(buf, format="JPEG", quality=90)
                            _lang_name = {"english": "English",
                                          "hindi": "Hindi Devanagari"}.get(
                                              config.source_language,
                                              "Devanagari")
                            texts.append(vision_llm.generate(
                                f"You transcribe printed {_lang_name} pages exactly.",
                                "Transcribe every line of this page exactly as "
                                f"printed, in {_lang_name}, preserving line breaks, "
                                "numbers and punctuation. Do not translate, "
                                "summarise, correct or add anything. Output only "
                                "the transcription.",
                                temperature=0.0, max_tokens=2500,
                                images=[_b64.b64encode(buf.getvalue()).decode()]))
                        text = "\n".join(texts)
                        log(f"  vision OCR ({config.vision_model}): "
                            f"{len(text)} chars")
                    else:
                        text = "\n".join(ocr_image(part, config.ocr_langs) for part in parts)
                    if (not config.vision_model
                            and _source_letter_count(
                                text, config.source_language) < 500):
                        # A dense printed page should yield far more. Retry with
                        # untouched halves and other page-segmentation modes,
                        # keeping whichever reads the most source letters.
                        log(f"  OCR yielded only "
                            f"{_source_letter_count(text, config.source_language)} "
                            "source letters; trying OCR fallback variants")
                        raw_parts = preprocess(image, config.split_spreads, False)
                        from PIL import Image as PILImage

                        def transformed(source, operation):
                            return [part.transpose(operation) for part in source]

                        if config.source_language == "english":
                            variants = [
                                ("raw halves, psm 6", raw_parts,
                                 config.ocr_langs, 6),
                                ("raw halves, psm 4", raw_parts,
                                 config.ocr_langs, 4),
                                ("preprocessed, psm 4", parts,
                                 config.ocr_langs, 4),
                                ("whole page, psm 4",
                                 preprocess(image, "never", False),
                                 config.ocr_langs, 4),
                            ]
                        else:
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
                                ("raw halves, psm 6", raw_parts,
                                 config.ocr_langs, 6),
                                ("raw halves, psm 4", raw_parts,
                                 config.ocr_langs, 4),
                                ("preprocessed, psm 4", parts,
                                 config.ocr_langs, 4),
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
                            log(f"    {label}: "
                                f"{_source_letter_count(candidate, config.source_language)} "
                                "source letters")
                            if (_source_letter_count(candidate, config.source_language)
                                    > _source_letter_count(
                                        text, config.source_language)):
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
        corrected_by_index: dict[int, str] = {}
        correction_cache: dict[str, str] = {}
        pending_corrections: dict[str, list[dict]] = {}
        for i, (page_no, raw) in enumerate(raw_pages, 1):
            name = f"page-{page_no:04d}.corrected"
            # A typeset digital text layer is already the printed reading.
            # The Varuna benchmark showed LLM "correction" corrupting it
            # (शौनकाद्या -> शौनकाद्, स्नात्वा -> स्तात्वा, अव्ययाय -> वयस्याय),
            # so digital pages bypass correction and are preserved exactly;
            # segmentation only rejoins split conjuncts and drops headers.
            is_digital = (not config.force_ocr
                          and bool(_digital_text(config, page_no)))
            correction_on = config.ocr_correction and not is_digital

            def correction_fp(model, prompt_version=PROMPT_VERSION):
                data = {
                    "raw_sha256": fingerprint(raw), "correction": correction_on,
                    "digital": is_digital,
                    "model": model if correction_on else None,
                    "prompt_version": prompt_version,
                }
                if config.source_language != "sanskrit":
                    data["source_language"] = config.source_language
                return fingerprint(data)

            fp = correction_fp(correction_model)
            candidate_fps = [fp] + [correction_fp(model)
                                    for model in previous_models] + [
                correction_fp(model, LEGACY_PROMPT_VERSION)
                for model in [correction_model] + previous_models]
            cached, matched_fp = (
                checkpoint.read_guarded_text_any(name, candidate_fps)
                if config.resume else (None, None))
            if cached is not None and not (config.retry_failed and checkpoint.is_failed(name)):
                kept = " (completed with previous model; kept)" \
                    if matched_fp != fp else ""
                log(f"page {i}/{len(raw_pages)}: correction checkpoint reused{kept}")
                correction_cache[fp] = cached
                corrected_by_index[i] = cached
                continue
            if fp in correction_cache and not (
                    config.retry_failed and checkpoint.is_failed(name)):
                corrected = correction_cache[fp]
                log(f"page {i}/{len(raw_pages)}: identical page correction reused")
                checkpoint.write_guarded_text(name, corrected, fp, {"page": page_no})
                corrected_by_index[i] = corrected
                continue
            source_letters = _source_letter_count(raw, config.source_language)
            unreadable_threshold = 20 if config.is_prose else 100
            if source_letters < unreadable_threshold and not is_digital:
                log(f"  page {page_no}: only {source_letters} source letters "
                    "in raw OCR; marking page unreadable")
                corrected = UNREADABLE
            elif not correction_on or raw.strip() == UNREADABLE:
                if is_digital:
                    log(f"  page {page_no}: digital text preserved exactly; "
                        "LLM correction skipped")
                corrected = raw
            else:
                # Group identical pages so parallel workers never generate the
                # same correction twice.
                pending_corrections.setdefault(fp, []).append({
                    "index": i, "page_no": page_no, "raw": raw, "name": name,
                })
                continue
            log(f"  corrected page {page_no}: {len(raw)} raw chars -> "
                f"{len(corrected)} corrected chars, "
                f"{corrected.count(UNREADABLE)} unreadable marker(s)")
            log(f"page {i}/{len(raw_pages)}: correction complete")
            correction_cache[fp] = corrected
            checkpoint.write_guarded_text(name, corrected, fp, {"page": page_no})
            corrected_by_index[i] = corrected

        if pending_corrections:
            log(f"Parallel OCR correction: {len(pending_corrections)} page(s) "
                f"with {config.effective_workers} worker(s). Ollama must be started with "
                f"OLLAMA_NUM_PARALLEL={config.effective_workers} for true parallelism.")
            correction_started = time.monotonic()
            correction_stats_before = _llm_total_snapshot(llm)
            correction_stop = threading.Event()

            def correct_group(fp: str, entries: list[dict]) -> None:
                if correction_stop.is_set():
                    return
                leader = entries[0]
                raw = leader["raw"]
                log(f"page {leader['index']}/{len(raw_pages)}: "
                    "OCR correction (local LLM)")
                stats_before = _llm_stats_snapshot(correction_llm)
                error: Exception | None = None
                try:
                    corrected = correct_ocr_page(
                        correction_llm, raw, log=log,
                        source_language=config.source_language)
                    _log_llm_stats(log, "OCR correction", stats_before, correction_llm)
                except LLMUnavailableError as exc:
                    correction_stop.set()
                    log(f"  STOPPING OCR correction: {exc} Page "
                        f"{leader['page_no']} was not marked failed and no raw-OCR "
                        "fallback checkpoint was written; restart Ollama, then Resume.")
                    raise
                except Exception as exc:
                    error = exc
                    corrected = raw
                for entry in entries:
                    page_no = entry["page_no"]
                    if error is not None:
                        log(f"  FAILED correction page {page_no}: {error} "
                            "(using raw OCR, marked)")
                        checkpoint.mark_failed(
                            entry["name"], "ocr-correction", str(error))
                    else:
                        checkpoint.clear_failed(entry["name"])
                    log(f"  corrected page {page_no}: {len(raw)} raw chars -> "
                        f"{len(corrected)} corrected chars, "
                        f"{corrected.count(UNREADABLE)} unreadable marker(s)")
                    checkpoint.write_guarded_text(
                        entry["name"], corrected, fp, {"page": page_no})
                    corrected_by_index[entry["index"]] = corrected
                    log(f"page {entry['index']}/{len(raw_pages)}: "
                        "correction complete")

            with ThreadPoolExecutor(max_workers=config.effective_workers) as executor:
                futures = [
                    executor.submit(correct_group, fp, entries)
                    for fp, entries in pending_corrections.items()
                ]
                _wait_with_heartbeat(log, "OCR correction", futures,
                                     correction_started)
            _log_aggregate_stats(
                log, "OCR correction", correction_stats_before, llm,
                correction_started, config.effective_workers)

    corrected_pages = [
        (page_no, corrected_by_index[i])
        for i, (page_no, _raw) in enumerate(raw_pages, 1)
    ]

    (config.output_dir / f"{config.output_name}.corrected.txt").write_text(
        "\n\n".join(f"--- page {n} ---\n{t}" for n, t in corrected_pages), encoding="utf-8"
    )

    # ---- Stage 4+5: segmentation + deterministic transliteration ---------
    if website is not None:
        chapters, verses = segment_website(
            website.get("blocks", []), website.get("title", ""),
            config.source_language)
    else:
        chapters, verses = segment_pages(corrected_pages, config.source_language)
    if config.max_verses:
        verses = verses[:config.max_verses]
    # A page range / verse cap can include the next chapter heading while
    # retaining none of its verses. Drop such empty chapters so they do
    # not appear in the introduction summary, TOC, or as a blank chapter.
    retained_chapters = {v.chapter_index for v in verses}
    chapters = [c for c in chapters if c.index in retained_chapters]
    per_chapter = "/".join(
        str(sum(1 for v in verses if v.chapter_index == c.index))
        for c in chapters)
    log(f"Segmentation: {len(chapters)} chapter(s), {len(verses)} "
        f"{'paragraph(s)' if config.is_prose else 'verse(s)/segment(s)'} "
        f"(per chapter: {per_chapter or 'none'}), "
        f"{sum(1 for v in verses if v.is_unreadable)} unreadable")
    checkpoint.write_json(
        {"chapters": [c.to_dict() for c in chapters],
         "verses": [v.to_dict() for v in verses]},
        "segmentation.json",
    )

    # Verse-level OCR correction: page correction often leaves single
    # character errors that then corrupt every meaning. Correct each
    # short verse separately, checkpointed by fingerprint.
    if (config.ocr_correction and not config.ocr_only and not config.is_prose
            and not config.is_telugu and website is None):
        pending_verse_correction: dict[str, list[Verse]] = {}
        readable_for_context = [v for v in verses if not v.is_unreadable]
        correction_context: dict[str, str] = {}
        for pos, item in enumerate(readable_for_context):
            parts = []
            if pos > 0:
                parts.append(
                    f"Previous: {readable_for_context[pos - 1].devanagari}")
            if pos + 1 < len(readable_for_context):
                parts.append(
                    f"Next: {readable_for_context[pos + 1].devanagari}")
            if item.source_page:
                reference = _digital_text(config, item.source_page)
                if reference:
                    parts.append(
                        "Digital-text reference for this page "
                        f"(matras may be damaged):\n{reference[:3000]}")
            correction_context[item.id] = "\n".join(parts)
        for verse in verses:
            if verse.is_unreadable or len(verse.devanagari) > 1000:
                continue
            fp = fingerprint({
                "verse": verse.devanagari, "model": correction_model,
                "prompt_version": PROMPT_VERSION, "stage": "verse-correction",
            })
            legacy_fp = fingerprint({
                "verse": verse.devanagari, "model": correction_model,
                "prompt_version": LEGACY_PROMPT_VERSION,
                "stage": "verse-correction",
            })
            verse.correction_fingerprint = fp
            saved = (checkpoint.read_json("verses", f"{verse.id}.json")
                     if config.resume else None)
            if saved and saved.get("correction_fingerprint") in {fp, legacy_fp} \
                    and saved.get("devanagari"):
                verse.devanagari = saved["devanagari"]
                verse.telugu = devanagari_to_telugu(verse.devanagari)
            else:
                pending_verse_correction.setdefault(fp, []).append(verse)
        if pending_verse_correction:
            log(f"Verse-level OCR correction: "
                f"{sum(len(g) for g in pending_verse_correction.values())} "
                f"verse(s) with {config.effective_workers} worker(s)")

            def correct_verse_group(group: list[Verse]) -> None:
                leader = group[0]
                try:
                    corrected = correct_verse_text(
                        correction_llm, leader.devanagari,
                        correction_context.get(leader.id, ""))
                except LLMUnavailableError:
                    raise
                except Exception as exc:
                    log(f"  verse {leader.global_index}: verse correction "
                        f"failed ({exc}); keeping page-corrected text")
                    corrected = leader.devanagari
                for item in group:
                    item.devanagari = corrected
                    item.telugu = devanagari_to_telugu(corrected)
                    saved = checkpoint.read_json(
                        "verses", f"{item.id}.json") or item.to_dict()
                    saved.update({
                        "devanagari": item.devanagari,
                        "telugu": item.telugu,
                        "correction_fingerprint": item.correction_fingerprint,
                    })
                    checkpoint.write_json(saved, "verses", f"{item.id}.json")
                log(f"verse {leader.global_index}/{len(verses)}: "
                    "verse OCR correction complete")

            with ThreadPoolExecutor(
                    max_workers=config.effective_workers) as executor:
                futures = [executor.submit(correct_verse_group, group)
                           for group in pending_verse_correction.values()]
                _wait_with_heartbeat(log, "Verse OCR correction", futures,
                                     time.monotonic())

    # Story context for vivaranam: neighbouring verses from the same
    # book only, as in the Muse Varuna Purana output.
    chapter_by_index = {c.index: c for c in chapters}
    readable = [v for v in verses if not v.is_unreadable]
    context_by_id: dict[str, str] = {}
    for pos, verse in enumerate(readable):
        chapter = chapter_by_index.get(verse.chapter_index)
        if config.is_prose:
            parts = []
            if chapter and (chapter.title_source or chapter.title_devanagari):
                parts.append(
                    f"Chapter: {chapter.title_source or chapter.title_devanagari}")
            if pos > 0 and readable[pos - 1].chapter_index == verse.chapter_index:
                parts.append(
                    "Previous paragraph: "
                    + (readable[pos - 1].source_text
                       or readable[pos - 1].devanagari)[:600])
            if (pos + 1 < len(readable)
                    and readable[pos + 1].chapter_index == verse.chapter_index):
                parts.append(
                    "Next paragraph: "
                    + (readable[pos + 1].source_text
                       or readable[pos + 1].devanagari)[:600])
            context_by_id[verse.id] = "\n".join(parts)
            continue
        parts = []
        if chapter:
            parts.append(f"Chapter: {chapter.title_devanagari} "
                         f"{chapter.subtitle_devanagari}".strip())
        if verse.speaker_devanagari:
            parts.append(f"Speaker: {verse.speaker_devanagari}")
        # Wider story window (5 before / 5 after, same chapter) so the
        # model can track speaker, subject and object across the passage
        # instead of guessing from one isolated verse.
        window = []
        for other in readable[max(0, pos - 5):pos + 6]:
            if other.chapter_index != verse.chapter_index:
                continue
            marker = ">>>" if other is verse else "   "
            speaker = (f" [{other.speaker_devanagari}]"
                       if other.speaker_devanagari else "")
            window.append(f"{marker} {other.chapter_index}."
                          f"{other.number}{speaker} {other.devanagari}")
        if window:
            parts.append("Passage (>>> = this verse):\n" + "\n".join(window))
        context_by_id[verse.id] = "\n".join(parts)

    # ---- Stage 6-8: verse fields, or paragraph translation -------------
    unit = "paragraph" if config.is_prose else "verse"
    def save_verse(verse: Verse) -> None:
        checkpoint.write_json(verse.to_dict(), "verses", f"{verse.id}.json")

    generation_cache: dict[str, tuple] = {}
    pending_generation: dict[str, list[Verse]] = {}
    generation_resolved = 0
    for verse in verses:
        if verse.is_unreadable:
            save_verse(verse)
            generation_resolved += 1
            continue
        if config.is_prose:
            verse.source_text = verse.source_text or verse.devanagari
            verse.devanagari = verse.source_text
            verse.source_language = config.source_language
            verse.telugu = verse.translation or ""
        elif config.is_telugu:
            verse.source_text = verse.source_text or verse.devanagari
            verse.devanagari = verse.source_text
            verse.telugu = verse.source_text
            verse.source_language = "telugu"
        else:
            verse.telugu = devanagari_to_telugu(verse.devanagari)

        def generation_fp(model, _verse=verse, **kwargs):
            return _generation_fingerprint(
                config, _verse, model,
                context_by_id.get(_verse.id, ""), **kwargs)

        gen_fp = generation_fp(config.llm_model)
        verse.generation_fingerprint = gen_fp
        candidate_models = previous_models + (
            [config.quality_model]
            if config.quality_model and config.quality_model != config.llm_model
            else [])
        candidate_gen_fps = [gen_fp] + [generation_fp(model)
                                        for model in candidate_models] + [
            generation_fp(model, legacy=True,
                          legacy_quality_review=review_flag)
            for model in [config.llm_model] + candidate_models
            for review_flag in (True, False)]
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
            verse.translation = restored.translation or (
                restored.telugu if config.is_prose else "")
            if config.is_prose:
                verse.telugu = verse.translation
            verse.tatparyam = restored.tatparyam
            verse.summary = restored.summary
            verse.bhavam = restored.bhavam
            verse.note = restored.note
            verse.image_path = restored.image_path
            verse.image_caption = restored.image_caption
            verse.image_prompt = restored.image_prompt
            verse.image_fingerprint = restored.image_fingerprint
            verse.status = restored.status
            verse.error = restored.error
            verse.quality_flags = restored.quality_flags
            verse.quality_rerun_model = restored.quality_rerun_model
            verse.quality_rerun_fingerprint = restored.quality_rerun_fingerprint
        elif saved:
            log(f"{unit} {verse.global_index}: checkpoint ignored "
                "(source text/model/settings changed); regenerating")
        save_verse(verse)  # transliteration checkpointed immediately

        complete = bool(verse.translation) if config.is_prose else bool(
            verse.pratipadartha and verse.tatparyam
            and verse.summary and verse.bhavam)
        if complete:
            generation_cache[gen_fp] = (
                [WordMeaning(w.word, w.meaning) for w in verse.pratipadartha],
                verse.tatparyam,
                verse.summary,
                verse.bhavam,
                verse.note,
                verse.translation,
            )
        elif gen_fp in generation_cache and not (
                config.retry_failed and checkpoint.is_failed(verse.id)):
            words, tatparyam, summary, bhavam, note, translation = \
                generation_cache[gen_fp]
            verse.pratipadartha = [WordMeaning(w.word, w.meaning) for w in words]
            verse.tatparyam = tatparyam
            verse.summary = summary
            verse.bhavam = bhavam
            verse.note = note
            verse.translation = translation
            if config.is_prose:
                verse.telugu = translation
            verse.status = "done"
            verse.error = ""
            verse.generation_fingerprint = gen_fp
            save_verse(verse)
            checkpoint.clear_failed(verse.id)
            generation_resolved += 1
            log(f"{unit} {verse.global_index}/{len(verses)} done "
                f"({generation_resolved}/{len(verses)} generation complete; "
                "identical segment reused)")
            continue
        if complete and not (config.retry_failed and checkpoint.is_failed(verse.id)):
            kept = " (completed with previous model; kept)" \
                if kept_from_previous_model else ""
            generation_resolved += 1
            log(f"{unit} {verse.global_index}/{len(verses)} done "
                f"({generation_resolved}/{len(verses)} generation complete; "
                f"checkpoint reused{kept})")
            continue
        if checkpoint.is_failed(verse.id) and not config.retry_failed and verse.status == "failed":
            generation_resolved += 1
            log(f"{unit} {verse.global_index}/{len(verses)} previously failed; "
                f"({generation_resolved}/{len(verses)} generation complete) "
                "use --retry-failed to reprocess only failed units")
            continue
        # Identical pending segments share one generation task; followers
        # copy the leader's fields instead of duplicating LLM work.
        pending_generation.setdefault(gen_fp, []).append(verse)

    if pending_generation:
        pending_count = sum(len(group) for group in pending_generation.values())
        log(f"Generation mode: {config.generation_mode} "
            f"({'one LLM call per verse, per-field fallback' if config.generation_mode == 'single' and not config.is_prose else 'per-field calls'}); "
            f"quality review: {config.review_mode}")
        log(f"Parallel {unit} generation: {pending_count} {unit}(s)/segment(s) "
            f"in {len(pending_generation)} unique task(s) with "
            f"{config.effective_workers} worker(s). Ollama must be started with "
            f"OLLAMA_NUM_PARALLEL={config.effective_workers} for true parallelism.")
        generation_started = time.monotonic()
        generation_stats_before = _llm_total_snapshot(llm)
        generation_stop = threading.Event()
        resolved_lock = threading.Lock()

        def mark_resolved(count: int = 1) -> int:
            nonlocal generation_resolved
            with resolved_lock:
                generation_resolved += count
                return generation_resolved

        def generate_group(gen_fp: str, group: list[Verse]) -> None:
            if generation_stop.is_set():
                return
            # Generate from the copy with the most checkpointed fields so
            # partial pratipadartha/tatparyam work is reused.
            group.sort(
                key=lambda v: (
                    bool(v.translation), bool(v.pratipadartha),
                    bool(v.tatparyam), bool(v.summary), bool(v.bhavam)),
                reverse=True)
            verse = group[0]
            log(f"{unit} {verse.global_index}/{len(verses)}: "
                + ("Telugu translation" if config.is_prose
                   else "pratipadartha/tatparyam/vivaranam/bhavam"))
            stats_before = _llm_stats_snapshot(llm)
            try:
                if config.is_prose:
                    translate_paragraph(
                        llm, verse, checkpoint=save_verse,
                        progress=lambda field, v=verse: log(
                            f"{unit} {v.global_index}/{len(verses)}: {field} "
                            f"({len(v.source_text)} source chars)"),
                        context=context_by_id.get(verse.id, ""),
                        quality_review=config.quality_review,
                        review_llm=review_llm,
                        review_mode=config.review_mode,
                    )
                else:
                    generate_verse(
                        llm, verse, config.summary_min_words,
                        checkpoint=save_verse,
                        progress=lambda field, v=verse: log(
                            f"verse {v.global_index}/{len(verses)}: {field} "
                            f"({len(v.devanagari)} source chars)"),
                        context=context_by_id.get(verse.id, ""),
                        quality_review=config.quality_review,
                        review_llm=review_llm,
                        generation_mode=config.generation_mode,
                        review_mode=config.review_mode,
                    )
                # New/unfinished fields were just generated with the current
                # model, so the checkpoint fingerprint becomes the current
                # one (a fully kept previous-model verse never reaches here).
                verse.generation_fingerprint = gen_fp
                verse.status = "done"
                verse.error = ""
                save_verse(verse)
                checkpoint.clear_failed(verse.id)
                _log_llm_stats(log, f"{unit} {verse.global_index} generation",
                               stats_before, llm)
                resolved = mark_resolved()
                if config.is_prose:
                    log(f"{unit} {verse.global_index} done "
                        f"({resolved}/{len(verses)} generation complete; "
                        f"translation {word_count(verse.translation)} words)")
                else:
                    log(f"verse {verse.global_index} done "
                        f"({resolved}/{len(verses)} generation complete; "
                        f"tatparyam {word_count(verse.tatparyam)} words, "
                        f"summary {word_count(verse.summary)} words)")
                for follower in group[1:]:
                    follower.pratipadartha = [
                        WordMeaning(w.word, w.meaning)
                        for w in verse.pratipadartha]
                    follower.tatparyam = verse.tatparyam
                    follower.summary = verse.summary
                    follower.bhavam = verse.bhavam
                    follower.note = verse.note
                    follower.translation = verse.translation
                    if config.is_prose:
                        follower.telugu = verse.translation
                    follower.status = "done"
                    follower.error = ""
                    follower.generation_fingerprint = gen_fp
                    save_verse(follower)
                    checkpoint.clear_failed(follower.id)
                    resolved = mark_resolved()
                    log(f"{unit} {follower.global_index}/{len(verses)} done "
                        f"({resolved}/{len(verses)} generation complete; "
                        "identical segment reused)")
            except LLMUnavailableError as exc:
                generation_stop.set()
                for unfinished in group:
                    # Preserve any fields checkpointed before Ollama failed.
                    # Infrastructure failure must not turn unfinished verses
                    # into content failures or block Resume.
                    unfinished.status = "pending"
                    unfinished.error = ""
                    save_verse(unfinished)
                    checkpoint.clear_failed(unfinished.id)
                log(f"  STOPPING {unit} generation at {unit} "
                    f"{verse.global_index}: {exc} Unfinished {unit}s were not "
                    "marked failed; restart Ollama, then Resume.")
                raise
            except Exception as exc:
                for failed in group:
                    failed.status = "failed"
                    failed.error = str(exc)
                    save_verse(failed)
                    checkpoint.mark_failed(failed.id, "generation", str(exc))
                    resolved = mark_resolved()
                    log(f"  FAILED {unit} {failed.global_index}: {exc} "
                        f"({resolved}/{len(verses)} generation complete; "
                        "marked, continuing)")

        with ThreadPoolExecutor(max_workers=config.effective_workers) as executor:
            futures = [
                executor.submit(generate_group, gen_fp, group)
                for gen_fp, group in pending_generation.items()
            ]
            _wait_with_heartbeat(log, f"{unit.capitalize()} generation", futures,
                                 generation_started)
        _log_aggregate_stats(
            log, f"{unit.capitalize()} generation", generation_stats_before, llm,
            generation_started, config.effective_workers)

    # ---- Auto-flag + selective re-run with the denser model -------------
    # Flags catch mechanical failure classes only; they cannot prove a
    # meaning correct. Flagged verses are regenerated once with the
    # quality model and whichever version has fewer flags is kept, so a
    # worse re-run never replaces the draft. Source-damage flags are not
    # re-run (a denser model cannot fix the source); they stay flagged
    # for human review.
    def write_quality_flags(reviewed_ids: set[str] | None = None) -> int:
        flagged = []
        for verse in verses:
            verse.quality_flags = ([] if reviewed_ids and verse.id in reviewed_ids
                                   else quality_flags(verse))
            if verse.quality_flags:
                flagged.append({
                    "id": verse.id,
                    "verse": verse.global_index,
                    "chapter": verse.chapter_index,
                    "number": verse.number,
                    "source_page": verse.source_page,
                    "flags": verse.quality_flags,
                    "quality_rerun_model": verse.quality_rerun_model,
                })
            save_verse(verse)
        (config.output_dir / "quality-flags.json").write_text(
            json.dumps(flagged, ensure_ascii=False, indent=2),
            encoding="utf-8")
        return len(flagged)

    quality_rerun_count = 0
    flagged_count = write_quality_flags()
    log(f"Quality auto-flag: {flagged_count}/{len(verses)} {unit}(s) flagged "
        "(see quality-flags.json)")
    if (config.quality_model and config.quality_model != config.llm_model
            and quality_llm is not None):
        rerun_groups: dict[str, list[Verse]] = {}
        for verse in verses:
            if verse.is_unreadable or not needs_rerun(verse.quality_flags):
                continue
            attempt_data = {
                "verse": verse.devanagari,
                "quality_model": config.quality_model,
                "prompt_version": PROMPT_VERSION,
                "generation_mode": config.generation_mode,
                "review_mode": config.review_mode,
                "context": context_by_id.get(verse.id, ""),
            }
            if config.is_prose or config.is_telugu:
                attempt_data["source_language"] = config.source_language
                attempt_data["source_text"] = verse.source_text
            attempt_fp = fingerprint(attempt_data)
            legacy_attempt_data = {
                key: value for key, value in attempt_data.items()
                if key not in {"generation_mode", "review_mode"}}
            legacy_attempt_data["prompt_version"] = LEGACY_PROMPT_VERSION
            if verse.quality_rerun_fingerprint in {
                    attempt_fp, fingerprint(legacy_attempt_data)}:
                continue  # already tried this model on this text
            verse.quality_rerun_fingerprint = attempt_fp
            rerun_groups.setdefault(attempt_fp, []).append(verse)
        if rerun_groups:
            rerun_total = sum(len(g) for g in rerun_groups.values())
            log(f"Selective re-run: {rerun_total} flagged {unit}(s) with "
                f"{config.quality_model} ({len(rerun_groups)} unique task(s), "
                f"{config.effective_workers} worker(s)); unflagged {unit}s "
                "are not regenerated")
            rerun_started = time.monotonic()
            rerun_stop = threading.Event()
            rerun_count_lock = threading.Lock()

            def rerun_group(attempt_fp: str, group: list[Verse]) -> None:
                nonlocal quality_rerun_count
                if rerun_stop.is_set():
                    return
                leader = group[0]
                old_flags = list(leader.quality_flags)
                candidate = Verse.from_dict(leader.to_dict())
                candidate.pratipadartha = []
                candidate.tatparyam = ""
                candidate.summary = ""
                candidate.bhavam = ""
                candidate.note = ""
                candidate.translation = ""
                if config.is_prose:
                    candidate.telugu = ""
                candidate.status = "pending"
                candidate.error = ""
                try:
                    if config.is_prose:
                        translate_paragraph(
                            quality_llm, candidate, checkpoint=None,
                            progress=lambda field, v=leader: log(
                                f"{unit} {v.global_index}/{len(verses)}: "
                                f"quality re-run {field}"),
                            context=context_by_id.get(leader.id, ""),
                            quality_review=config.quality_review,
                            review_mode=config.review_mode,
                        )
                    else:
                        generate_verse(
                            quality_llm, candidate, config.summary_min_words,
                            checkpoint=None,
                            progress=lambda field, v=leader: log(
                                f"verse {v.global_index}/{len(verses)}: "
                                f"quality re-run {field}"),
                            context=context_by_id.get(leader.id, ""),
                            quality_review=config.quality_review,
                            generation_mode=config.generation_mode,
                            review_mode=config.review_mode,
                        )
                except LLMUnavailableError:
                    rerun_stop.set()
                    raise
                except Exception as exc:
                    for verse in group:
                        verse.quality_rerun_model = config.quality_model or ""
                        save_verse(verse)
                    log(f"  {unit} {leader.global_index}: quality re-run "
                        f"failed ({exc}); draft kept")
                    return
                new_flags = quality_flags(candidate)
                if len(new_flags) < len(old_flags):
                    quality_fp = _generation_fingerprint(
                        config, leader, config.quality_model,
                        context_by_id.get(leader.id, ""))
                    for verse in group:
                        verse.pratipadartha = [
                            WordMeaning(w.word, w.meaning)
                            for w in candidate.pratipadartha]
                        verse.tatparyam = candidate.tatparyam
                        verse.summary = candidate.summary
                        verse.bhavam = candidate.bhavam
                        verse.note = candidate.note
                        verse.translation = candidate.translation
                        if config.is_prose:
                            verse.telugu = candidate.translation
                        verse.status = "done"
                        verse.error = ""
                        verse.generation_fingerprint = quality_fp
                        verse.quality_rerun_model = config.quality_model or ""
                        verse.quality_flags = list(new_flags)
                        save_verse(verse)
                        checkpoint.clear_failed(verse.id)
                    with rerun_count_lock:
                        quality_rerun_count += len(group)
                    log(f"{unit} {leader.global_index}: quality re-run kept "
                        f"({len(old_flags)} -> {len(new_flags)} flag(s): "
                        f"{', '.join(new_flags) or 'none'})")
                else:
                    for verse in group:
                        verse.quality_rerun_model = config.quality_model or ""
                        save_verse(verse)
                    log(f"{unit} {leader.global_index}: quality re-run not "
                        f"better ({len(old_flags)} -> {len(new_flags)} "
                        "flag(s)); draft kept")

            with ThreadPoolExecutor(
                    max_workers=config.effective_workers) as executor:
                futures = [executor.submit(rerun_group, fp, group)
                           for fp, group in rerun_groups.items()]
                _wait_with_heartbeat(log, "Selective quality re-run",
                                     futures, rerun_started)
            flagged_count = write_quality_flags()
            log(f"Selective re-run complete: {quality_rerun_count} {unit}(s) "
                f"improved; {flagged_count}/{len(verses)} {unit}(s) still "
                "flagged for human review")

    # ---- Human review overrides (web UI edits win over drafts) ----------
    review_path = config.output_dir / "review-overrides.json"
    if review_path.exists():
        try:
            overrides = json.loads(review_path.read_text(encoding="utf-8"))
            applied = 0
            reviewed_ids: set[str] = set()
            for verse in verses:
                edit = overrides.get(verse.id) if isinstance(overrides, dict) else None
                if not isinstance(edit, dict):
                    continue
                for field_name in ("devanagari", "telugu", "tatparyam",
                                   "summary", "bhavam", "note",
                                   "source_text", "translation"):
                    if isinstance(edit.get(field_name), str):
                        setattr(verse, field_name, edit[field_name])
                if config.is_telugu:
                    # Original Telugu verse is shown once; keep its
                    # mirrors in sync whichever field was edited.
                    original = None
                    for key in ("source_text", "telugu", "devanagari"):
                        if isinstance(edit.get(key), str):
                            original = edit[key]
                            break
                    if original is not None:
                        verse.source_text = original
                        verse.devanagari = original
                        verse.telugu = original
                if config.is_prose:
                    # Keep original/translation mirrors in sync whichever
                    # field the reviewer edited.
                    if isinstance(edit.get("source_text"), str):
                        verse.devanagari = verse.source_text
                    elif isinstance(edit.get("devanagari"), str):
                        verse.source_text = verse.devanagari
                    if isinstance(edit.get("translation"), str):
                        verse.telugu = verse.translation
                    elif isinstance(edit.get("telugu"), str):
                        verse.translation = verse.telugu
                if isinstance(edit.get("pratipadartha"), str):
                    pairs = []
                    for part in edit["pratipadartha"].split(";"):
                        if "=" in part:
                            word, meaning = part.split("=", 1)
                            if word.strip() and meaning.strip():
                                pairs.append(WordMeaning(word.strip(), meaning.strip()))
                    if pairs:
                        verse.pratipadartha = pairs
                applied += 1
                if edit.get("reviewed"):
                    reviewed_ids.add(verse.id)
            if applied:
                log(f"Human review overrides applied to {applied} {unit}(s)")
                flagged_count = write_quality_flags(reviewed_ids)
        except Exception as exc:
            log(f"Human review overrides ignored: {exc}")

    # ---- Chapter heading translation (prose modes) ----------------------
    if config.is_prose and llm is not None:
        title_cache = checkpoint.read_json("chapter_titles.json") or {}
        if not isinstance(title_cache, dict):
            title_cache = {}
        cache_changed = False
        for chapter in chapters:
            heading = chapter.title_source or chapter.title_devanagari
            if not heading:
                continue
            chapter.title_source = heading
            fp = fingerprint({
                "heading": heading,
                "source_language": config.source_language,
                "model": config.llm_model,
                "prompt_version": PROMPT_VERSION,
            })
            cached = title_cache.get(fp)
            if cached and contains_telugu(str(cached)):
                chapter.title_translation = str(cached)
            else:
                try:
                    system, prompt = translate_heading(
                        heading, config.source_language)
                    translated = generate_local(
                        llm, system, prompt, temperature=0.1,
                        max_tokens=120, context_tokens=8192).strip()
                    if contains_telugu(translated):
                        chapter.title_translation = translated
                        title_cache[fp] = translated
                        cache_changed = True
                    else:
                        chapter.title_translation = (
                            chapter.title_translation or chapter.title_telugu)
                except Exception as exc:
                    log(f"Chapter heading translation kept original "
                        f"({heading!r}): {exc}")
                    chapter.title_translation = (
                        chapter.title_translation or chapter.title_telugu)
            chapter.title_telugu = chapter.title_translation
        if cache_changed:
            checkpoint.write_json(title_cache, "chapter_titles.json")

    # ---- Book introduction (Muse-style front matter) --------------------
    introduction = config.introduction or ""
    if not introduction:
        if config.is_prose:
            chapter_summary = "\n".join(
                f"{c.index}. {c.title_translation or c.title_source or c.title_devanagari}: "
                f"{sum(1 for v in verses if v.chapter_index == c.index)} paragraphs"
                for c in chapters)
            done_texts = [v.translation for v in verses if v.translation]
        else:
            chapter_summary = "\n".join(
                f"{c.index}. {c.subtitle_devanagari or c.title_devanagari}: "
                f"{sum(1 for v in verses if v.chapter_index == c.index)} verses"
                for c in chapters)
            done_texts = [v.tatparyam for v in verses if v.tatparyam]
        partial_scope = bool(config.max_verses or len(pages) < total_pages)
        intro_scope = (
            f"selected portion/sample only: "
            + ("website" if website is not None
               else f"{len(pages)} PDF page(s)")
            + (f", first {config.max_verses} {unit}s" if config.max_verses else "")
            if partial_scope else "full book")
        intro_data = {
            "title": config.book_title, "chapters": chapter_summary,
            "opening": done_texts[0] if done_texts else "",
            "closing": done_texts[-1] if done_texts else "",
            "source_note": config.source_note or "", "scope": intro_scope,
            "model": config.llm_model, "prompt_version": PROMPT_VERSION}
        if config.source_language != "sanskrit":
            intro_data["source_language"] = config.source_language
        intro_fp = fingerprint(intro_data)
        saved_intro = checkpoint.read_json("introduction.json") if config.resume else None
        if saved_intro and saved_intro.get("fingerprint") == intro_fp:
            introduction = saved_intro.get("text", "")
            log("Book introduction checkpoint reused")
        else:
            try:
                system, prompt = book_introduction(
                    config.book_title, chapter_summary,
                    done_texts[0] if done_texts else "",
                    done_texts[-1] if done_texts else "",
                    config.source_note or "", scope=intro_scope,
                    source_language=config.source_language)
                introduction = generate_local(
                    llm, system, prompt, temperature=0.3,
                    max_tokens=1400, context_tokens=8192).strip()
                checkpoint.write_json(
                    {"fingerprint": intro_fp, "text": introduction},
                    "introduction.json")
                log("Book introduction generated")
            except Exception as exc:
                log(f"Book introduction skipped: {exc}")
                introduction = ""

    # ---- Stage 9: local images, cached, failure-isolated -----------------
    images_done = images_skipped = 0
    cover_image_path = ""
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
            # Dedicated vertical cover art, separate from scene images.
            cover_path = checkpoint.path("images", "cover.png")
            cover_fp = fingerprint({
                "title": config.book_title, "introduction": introduction,
                "model": config.image_model, "style": config.image_style,
                "quality": IMAGE_QUALITY_VERSION, "size": "832x1216"})
            cover_meta = checkpoint.read_json("images", "cover.meta.json") if config.resume else None
            if cover_path.exists() and cover_meta and cover_meta.get("fingerprint") == cover_fp:
                cover_image_path = str(cover_path)
                log("Cover image checkpoint reused")
            else:
                try:
                    system, prompt = cover_prompt(
                        config.book_title, introduction,
                        config.source_language)
                    scene = generate_local(
                        llm, system, prompt, temperature=0.4,
                        max_tokens=140, context_tokens=8192)
                    log("Generating local cover image")
                    try:
                        image_generator.generate(scene, cover_path, width=832, height=1216)
                    except TypeError:
                        image_generator.generate(scene, cover_path)
                    checkpoint.write_json({"fingerprint": cover_fp, "prompt": scene},
                                          "images", "cover.meta.json")
                    cover_image_path = str(cover_path)
                    images_done += 1
                except ImageBackendError as exc:
                    backend_failed = True
                    images_skipped += 1
                    log(f"Cover image skipped: {exc}")
                except Exception as exc:
                    images_skipped += 1
                    log(f"Cover image skipped: {exc}")
            for verse in verses:
                scene_text = verse.translation if config.is_prose else verse.tatparyam
                scene_summary = verse.translation if config.is_prose else verse.summary
                if verse.is_unreadable or not scene_text:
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
                portrait = (verse.global_index // max(1, config.image_every)) % 4 == 3
                width, height = (832, 1216) if portrait else (1216, 832)
                if config.is_prose:
                    image_fp = fingerprint({
                        "translation": verse.translation,
                        "source_language": config.source_language,
                        "model": config.image_model,
                        "size": f"{width}x{height}",
                        "style": config.image_style,
                        "quality": IMAGE_QUALITY_VERSION,
                    })
                else:
                    image_fp = fingerprint({
                        "tatparyam": verse.tatparyam, "summary": verse.summary,
                        "model": config.image_model, "size": f"{width}x{height}",
                        "style": config.image_style,
                        "quality": IMAGE_QUALITY_VERSION,
                    })
                if (config.resume and image_path.exists()
                        and verse.image_fingerprint == image_fp):
                    verse.image_path = str(image_path)
                    log(f"{unit} {verse.global_index}: image checkpoint reused")
                    images_done += 1
                    continue
                if image_path.exists() and verse.image_fingerprint != image_fp:
                    log(f"{unit} {verse.global_index}: image checkpoint ignored "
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
                        system, prompt = image_prompt(scene_text, scene_summary)
                        verse.image_prompt = generate_local(
                            llm, system, prompt, temperature=0.4,
                            max_tokens=120, context_tokens=8192)
                        save_verse(verse)
                    log(f"{unit} {verse.global_index}: generating local image")
                    try:
                        image_generator.generate(verse.image_prompt, image_path,
                                                 width=width, height=height)
                    except TypeError:
                        image_generator.generate(verse.image_prompt, image_path)
                    if not verse.image_caption:
                        try:
                            system, prompt = image_caption(scene_summary)
                            verse.image_caption = generate_local(
                                llm, system, prompt, temperature=0.4,
                                max_tokens=120, context_tokens=8192)
                        except Exception:
                            verse.image_caption = scene_summary.split("।")[0][:120]
                    verse.image_path = str(image_path)
                    verse.image_fingerprint = image_fp
                    save_verse(verse)
                    checkpoint.clear_failed(meta_name)
                    images_done += 1
                except ImageBackendError as exc:
                    backend_failed = True
                    images_skipped += 1
                    checkpoint.mark_failed(meta_name, "image", str(exc))
                    log(f"  image skipped for {unit} {verse.global_index}: {exc}")
                    log("  remaining new images skipped (image model failed "
                        "to load once); the book will still be built")
                except Exception as exc:
                    images_skipped += 1
                    checkpoint.mark_failed(meta_name, "image", str(exc))
                    log(f"  image skipped for {unit} {verse.global_index}: {exc}")

    # ---- Stage 10: DOCX first, LibreOffice PDF, TOC page-number pass -----
    docx_path = config.output_dir / f"{config.output_name}.docx"
    pdf_path = config.output_dir / f"{config.output_name}.pdf"
    build_docx(chapters, verses, docx_path, config.book_title,
               telugu_font=config.telugu_font, devanagari_font=config.devanagari_font,
               show_devanagari=config.show_devanagari,
               subtitle=config.subtitle or "",
               source_note=config.source_note or "",
               introduction=introduction, cover_image=cover_image_path,
               source_language=config.source_language)
    log(f"Word book written: {docx_path}")
    convert_docx_to_pdf(docx_path, pdf_path, telugu_font=config.telugu_font)
    log(f"PDF book written: {pdf_path}")

    outline = pdf_outline_pages(pdf_path)
    toc_pages: dict[str, int] = {}
    if introduction and LBL_INTRO in outline:
        toc_pages["introduction"] = outline[LBL_INTRO]
    for chapter in chapters:
        heading = chapter_label(chapter, verses, config.source_language)
        if heading in outline:
            toc_pages[chapter.bookmark] = outline[heading]
    if toc_pages:
        # Second pass: same layout, now with true TOC page numbers.
        build_docx(chapters, verses, docx_path, config.book_title,
                   telugu_font=config.telugu_font, devanagari_font=config.devanagari_font,
                   show_devanagari=config.show_devanagari, toc_page_numbers=toc_pages,
                   subtitle=config.subtitle or "",
                   source_note=config.source_note or "",
                   introduction=introduction, cover_image=cover_image_path,
               source_language=config.source_language)
        convert_docx_to_pdf(docx_path, pdf_path, telugu_font=config.telugu_font)
        log(f"TOC page numbers updated from PDF outline: {toc_pages}")
    else:
        log("TOC page numbers: update the TOC field in Word (right-click > Update Field); "
            "PDF bookmarks/links are already clickable.")

    violations = [] if config.is_prose else [
        v.id for v in verses
        if v.tatparyam and v.summary and word_count(v.summary) <= word_count(v.tatparyam)
    ]
    report = {
        "title": config.book_title,
        "source_language": config.source_language,
        "pages_processed": pages,
        "source_type": "website" if website is not None else "pdf",
        "website_url": (config.website_url or website.get("final_url"))
                       if website is not None else None,
        "chapters": len(chapters),
        "verses_found": len(verses),
        "paragraphs_found": len(verses) if config.is_prose else 0,
        "segments_found": len(verses),
        "unreadable_verses": sum(1 for v in verses if v.is_unreadable),
        "failed_verses": sum(1 for v in verses if v.status == "failed"),
        "quality_flagged_verses": flagged_count,
        "quality_rerun_improved_verses": quality_rerun_count,
        "quality_model": config.quality_model,
        "summary_length_violations": violations,
        "images_generated_or_reused": images_done,
        "images_skipped": images_skipped,
        "docx": str(docx_path),
        "pdf": str(pdf_path),
        "checkpoint": str(checkpoint.root),
        "failures": checkpoint.failures(),
        "note": ("Machine-generated Telugu translation is a draft; "
                 "verify before publication." if config.is_prose else
                 "Machine-generated meanings are a draft; verify before publication."),
    }
    checkpoint.write_json(report, "run_report.json")
    (config.output_dir / f"{config.output_name}.report.json").write_text(
        __import__("json").dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"Done: {report['verses_found']} {unit}s, {report['unreadable_verses']} unreadable, "
        f"{report['failed_verses']} failed, {images_done} images. "
        "Sample-first gate: approve this sample before a full-book run.")
    return report
