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
Detailed bhavam (2026-12-07) deliberately does not bump the prompt
version either: completed verses keep their existing bhavam on ordinary
Resume, new/unfinished verses get the detailed description, and the
Web UI Regenerate bhavam action updates a processed book explicitly.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from . import (APP_BUILD, BUILD_LOG_LINE, LEGACY_PROMPT_VERSION,
               PREPROCESS_VERSION, PROMPT_VERSION)
from .checkpoint import CheckpointStore, fingerprint, sha256_file
from .config import Config
from .docx_book import LBL_INTRO, build_docx, chapter_label, convert_docx_to_pdf, pdf_outline_pages
from .generation import (
    correct_ocr_page, correct_ocr_page_with_status, correct_verse_text, ensure_bhavam, generate_verse,
    translate_paragraph)
from .images import (
    IMAGE_QUALITY_VERSION,
    ImageBackendError,
    ImageGenerationError,
    LocalImageGenerator,
    image_backend_available,
    image_model_settings,
    should_generate,
)
from .llm import LLMUnavailableError, LocalLLM, generate_local
from .models import UNREADABLE, Chapter, Verse, WordMeaning
from .pdf_pages import (
    devanagari_count,
    digital_text,
    ocr_image,
    ocr_image_lines,
    parse_page_range,
    pdf_page_count,
    preprocess,
    render_page,
)
from .telemetry import TelemetryDB
from .token_usage import TokenUsageTracker
from .prose_text import (
    archive_alignment_warning, choose_cleaner_ocr, clean_ocr_fragments,
    clean_telugu_transcript, garbled_transcript_issue,
    has_repetition_loop, is_garbage_source, is_telugu_text,
    is_tiny_noncontent, normalize_om_misreads, ocr_candidate_score,
    publisher_matter_score, source_text_quality, source_word_count,
    split_archive_ocr_pages, translation_length_issue)
from .prompts import (
    book_introduction, cover_prompt, image_caption, image_prompt,
    translate_heading)
from .quality import needs_rerun, quality_flags
from .segmentation import segment_pages
from .telugu_text import (UNREADABLE_PAGE, build_searchable_pdf,
                          build_typed_pdf,
                          build_text_docx, clean_ocr_text, plain_text,
                          script_letter_count, split_blocks,
                          telugu_letter_count)
from .transliteration import contains_telugu, devanagari_to_telugu, word_count
from .website import (assert_public_url, crawl_result_to_website_data,
                      crawl_website_chapters, detect_source_language,
                      extract_readable, fetch_website, segment_website)
from .book_tools import NotesStore, build_glossary
from . import book_processing as _bproc
from .youtube import (YouTubeCancelled, clean_youtube_title,
                      load_youtube_book, segment_youtube)


def _archive_host_allowed(url: str) -> bool:
    """True only for https://archive.org or https://*.archive.org.

    Archive download URLs redirect to a storage host such as
    ia801500.us.archive.org; the old check allowed only archive.org /
    www.archive.org, so every real djvu.txt fetch was rejected as
    "redirected off archive.org".
    """
    import urllib.parse
    parsed = urllib.parse.urlparse(url or "")
    host = (parsed.hostname or "").lower()
    return (parsed.scheme == "https" and not parsed.username
            and not parsed.password
            and (host == "archive.org" or host.endswith(".archive.org")))


def _fetch_archive_text(url: str, opener=None, max_redirects: int = 5):
    """Fetch Archive OCR text following redirects hop by hop.

    Every hop (initial URL and each redirect target) must be https on
    archive.org / *.archive.org AND resolve to public IPs only
    (assert_public_url), so a redirect can never reach a private/local
    address.  Returns (text, final_url, http_status).
    """
    import urllib.error
    import urllib.parse
    import urllib.request

    if opener is None:
        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers,
                                 newurl):
                return None  # surface 3xx; each hop is re-validated
        opener = urllib.request.build_opener(_NoRedirect).open
    current = url
    for _hop in range(max_redirects + 1):
        if not _archive_host_allowed(current):
            raise ValueError(
                "Archive OCR URL/redirect is not https on "
                f"archive.org/*.archive.org: {current}")
        assert_public_url(current)
        req = urllib.request.Request(
            current, headers={"User-Agent": "telugu-book-local/0.1"})
        try:
            resp = opener(req, timeout=60)
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                location = exc.headers.get("Location") if exc.headers \
                    else None
                if not location:
                    raise ValueError(
                        f"Archive OCR redirect HTTP {exc.code} without "
                        "a Location header")
                current = urllib.parse.urljoin(current, location)
                continue
            raise
        with resp:
            status = getattr(resp, "status", None) or resp.getcode()
            if status in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise ValueError(
                        f"Archive OCR redirect HTTP {status} without "
                        "a Location header")
                current = urllib.parse.urljoin(current, location)
                continue
            final = resp.geturl() or current
            if not _archive_host_allowed(final):
                raise ValueError(
                    "Archive OCR redirected off archive.org: " + final)
            assert_public_url(final)
            data = resp.read(10 * 1024 * 1024 + 1)
        if len(data) > 10 * 1024 * 1024:
            raise ValueError("Archive OCR text larger than 10 MB")
        return data.decode("utf-8", "replace"), final, status
    raise ValueError("Archive OCR redirected too many times")


def _fetch_archive_ocr_pages(config, checkpoint, log, total_pages):
    """Archive djvu.txt split into leaves, cached in checkpoints.

    Returns (pages, state): state is "off"/"none" (disabled or no
    Archive URL), "unavailable" (fetch failed), "unusable" (could not
    split into leaves) or "available".  The state feeds the OCR
    checkpoint fingerprint, so a run where Archive OCR was unavailable
    never silently reuses local-only OCR once Archive text becomes
    reachable.  Local OCR remains the source when pages is empty.
    Only archive.org download URLs are fetched (validated in Config),
    redirects stay on *.archive.org, size-capped.
    """
    mode = getattr(config, "archive_ocr_mode", "auto")
    url = getattr(config, "archive_text_url", None)
    if mode == "off":
        return [], "off"
    if not url:
        return [], "none"
    cached = checkpoint.read_text("archive-ocr.txt") if config.resume else None
    meta = checkpoint.read_json("archive-ocr.json") or {}
    text = cached if cached and meta.get("url") == url else None
    if text is not None:
        log(f"Archive OCR text checkpoint reused ({len(text)} chars; "
            f"fetched earlier from {meta.get('final_host') or 'archive.org'})")
    if text is None:
        try:
            import urllib.parse
            text, final, status = _fetch_archive_text(url)
            final_host = urllib.parse.urlparse(final).hostname or ""
            log(f"Archive OCR text fetched: HTTP {status} from "
                f"{final_host} ({len(text)} chars)")
            checkpoint.write_text(text, "archive-ocr.txt")
            checkpoint.write_json(
                {"url": url, "final_url": final, "final_host": final_host,
                 "status": status}, "archive-ocr.json")
        except Exception as exc:
            log(f"Archive OCR text unavailable ({exc}); local OCR only. "
                "OCR checkpoints from this run are fingerprinted as "
                "Archive-unavailable, so Resume re-OCRs with the "
                "cross-check once Archive text is reachable.")
            return [], "unavailable"
    pages = split_archive_ocr_pages(text, expected_pages=total_pages)
    if not pages:
        log("Archive OCR text could not be split into leaves safely; "
            "local OCR only (no page misalignment risk)")
        return [], "unusable"
    log(f"Archive OCR cross-check ({mode}): {len(pages)} leaf text(s) "
        f"for {total_pages} PDF page(s); per page the cleaner of "
        "local/Archive OCR is used and logged")
    return pages, "available"


def _ocr_gate_stats(verses, source_language, pages):
    """Consistent OCR-gate denominators, body segments only.

    Front matter (publisher/shop matter anywhere, plus garbage or
    publisher-like segments on the first two selected pages when the
    selection starts at PDF page 1) is excluded from the gate: a
    sample of pages 1-5 must not fail on cover/publisher garbage, and
    the log must say exactly what was evaluated.  Short (<80 chars)
    and unreadable segments are counted separately, never silently
    dropped from the denominator story.
    """
    total = len(verses)
    unreadable = [v for v in verses if v.is_unreadable]
    readable = [v for v in verses if not v.is_unreadable
                and len((v.source_text or v.devanagari or "").strip()) >= 80]
    short = total - len(unreadable) - len(readable)
    front_pages = set(pages[:2]) if pages and pages[0] == 1 else set()

    def _text(v):
        return v.source_text or v.devanagari or ""

    front, body = [], []
    for v in readable:
        publisher = publisher_matter_score(_text(v))
        if publisher >= 2 or (
                v.source_page in front_pages
                and (publisher >= 1
                     or is_garbage_source(_text(v), source_language))):
            front.append(v)
        else:
            body.append(v)
    bad_body = [v for v in body
                if is_garbage_source(_text(v), source_language)]
    bad_front = [v for v in front
                 if is_garbage_source(_text(v), source_language)]
    unreadable_body = [v for v in unreadable
                       if v.source_page not in front_pages]
    quality = source_text_quality(
        "\n".join(_text(v) for v in body) or
        "\n".join(_text(v) for v in readable), source_language)
    return {
        "total": total, "unreadable": len(unreadable),
        "unreadable_body": len(unreadable_body),
        "readable": len(readable), "short": short,
        "front": len(front), "bad_front": len(bad_front),
        "body": len(body), "bad_body": len(bad_body),
        "quality": quality,
        "front_matter_sample": bool(front) and len(body) < 3,
    }


def _completeness_audit(pages, total_pages, verses, seg_stats=None,
                        segmented_total=None, max_verses=None,
                        sample_mode=False):
    """No-silent-dropping audit: what was selected/segmented/kept/lost."""
    seg_stats = seg_stats or {}
    unreadable = sum(1 for v in verses if v.is_unreadable)
    body = [v for v in verses if not v.is_unreadable]
    body_chars = sum(len(v.source_text or v.devanagari or "")
                     for v in body)
    generated = sum(1 for v in verses
                    if (v.translation or v.tatparyam)
                    and not v.is_unreadable)
    cap_dropped = max(0, (segmented_total or len(verses)) - len(verses)) \
        if max_verses else 0
    warnings = []
    if cap_dropped:
        warnings.append(
            f"Maximum verses/paragraphs cap {max_verses} dropped "
            f"{cap_dropped} segmented paragraph(s) after the first "
            f"{len(verses)}; clear the cap or raise it for the full "
            "selection.")
    excluded_pages = seg_stats.get("excluded_pages") or []
    excluded_paras = seg_stats.get("excluded_paragraphs") or []
    body_pages = sorted({v.source_page for v in body if v.source_page})
    if (pages and pages[0] == 1 and body_pages
            and body_pages[0] == pages[-1] and len(pages) >= 3):
        warnings.append(
            f"Selection pages {pages[0]}-{pages[-1]} is front matter "
            f"plus only the first body page ({body_pages[0]}); it is "
            "not a body sample. Enter explicit body Pages (e.g. "
            "5-9), or tick Sample with blank Pages and run "
            "Pre-check so Pages auto-fills with a body sample, "
            "in a new job or Process more pages.")
    if len(pages) >= 3 and (len(body) < len(pages)
                            or body_chars / max(1, len(pages)) < 220):
        warnings.append(
            f"Only {len(body)} body paragraph(s) / {body_chars} source "
            f"chars from {len(pages)} selected page(s) -- implausibly "
            "few; the selection may be mostly front matter, pages may "
            "have been excluded, or OCR failed. Check Pages/Sample "
            "settings and the completeness counts before approving.")
    return {
        "source_pages": list(pages), "total_pages": total_pages,
        "sample_mode": bool(sample_mode),
        "segmented": segmented_total if segmented_total is not None
        else len(verses),
        "retained": len(verses), "unreadable": unreadable,
        "body_paragraphs": len(body), "body_source_chars": body_chars,
        "body_pages": body_pages, "generated": generated,
        "max_verses_cap": max_verses, "cap_dropped": cap_dropped,
        "excluded_pages": excluded_pages,
        "excluded_paragraphs": excluded_paras,
        "excluded_publisher_lines":
            seg_stats.get("excluded_publisher_lines", 0),
        "verdict": "warn" if warnings else "pass",
        "warnings": warnings,
    }


def _digital_text(config, page_no: int) -> str:
    """Digital text for the configured source language.

    Falls back to the two-argument call so test doubles/monkeypatches of
    digital_text keep working.
    """
    cache = getattr(config, "_digital_text_cache", None)
    if cache is None:
        cache = {}
        try:
            config._digital_text_cache = cache
        except Exception:
            cache = None
    if cache is not None and page_no in cache:
        return cache[page_no]
    import inspect
    try:
        params = inspect.signature(digital_text).parameters
    except (TypeError, ValueError):
        params = {}
    if "source_language" in params or len(params) >= 3:
        result = digital_text(config.input_pdf, page_no,
                              source_language=config.source_language)
    else:
        result = digital_text(config.input_pdf, page_no)
    if cache is not None:
        cache[page_no] = result
    return result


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
            if config.is_youtube:
                data["youtube_cleanup_transcript"] = bool(
                    config.youtube_cleanup_transcript)
                # 2: constrained Telugu proofread + garbled repair;
                # old passthrough checkpoints redo once on Resume.
                data["youtube_transcript_cleanup_version"] = 2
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


def _attach_usage(llm, checkpoint, stage: str):
    """Point an LLM client at this book's persistent token tracker."""
    tracker = getattr(checkpoint, "token_tracker", None)
    if llm is not None and tracker is not None:
        try:
            llm.usage_tracker = tracker
            llm.usage_category = "translation"
            llm.usage_stage = stage
        except Exception:
            pass
    return llm


def _set_usage_unit(llm, unit_type: str, unit_ref) -> None:
    """Tag this worker thread's LLM calls with page/verse/paragraph."""
    setter = getattr(llm, "set_usage_context", None)
    if callable(setter):
        try:
            setter(unit_type, str(unit_ref))
        except Exception:
            pass


def _usage_snapshot(checkpoint) -> dict | None:
    tracker = getattr(checkpoint, "token_tracker", None)
    return tracker.snapshot() if tracker is not None else None


def _telemetry_db_path(config):
    """web-data/telemetry.db for web jobs; explicit path wins.

    Direct pipeline/test calls without an explicit path and outside
    the web layout keep JSON-only accounting (no surprise files).
    """
    explicit = getattr(config, "telemetry_db_path", None)
    if explicit:
        return Path(explicit)
    output = Path(config.output_dir)
    # web-data/jobs/<id>/output -> web-data/telemetry.db
    if (len(output.parents) >= 3 and output.name == "output"
            and output.parent.parent.name == "jobs"):
        return output.parent.parent.parent / "telemetry.db"
    return None


def _start_token_tracking(config, checkpoint, log) -> None:
    """Open token tracking: telemetry DB (authoritative) + JSON cache.

    Existing books without token history keep it honestly unrecorded:
    the tracker marks history_complete=False when the checkpoint
    folder already holds work, and the UI says so.  A previous build's
    token_usage.json aggregate is imported into the DB exactly once.
    """
    db_path = _telemetry_db_path(config)
    db = TelemetryDB(db_path) if db_path else None
    job_id = getattr(config, "job_id", "") or ""
    if db is not None and not job_id:
        digest = hashlib.sha256(
            f"{checkpoint.root.resolve()}|{config.output_name}"
            .encode("utf-8")).hexdigest()[:12]
        job_id = f"local-{digest}"
    title = getattr(config, "job_title", "") or config.book_title
    source_type = getattr(config, "source_type", "") or (
        "youtube" if config.is_youtube else
        "website" if config.is_website else "upload")
    operation = getattr(config, "operation", "") or (
        "regenerate-bhavam" if config.bhavam_only else
        "regenerate-images" if config.images_only else "process")
    tracker = TokenUsageTracker(
        checkpoint.root, build=APP_BUILD, telemetry_db=db,
        job_id=job_id, title=title, source_type=source_type,
        source_language=config.source_language,
        conversion_mode=config.conversion_mode, status="running")
    checkpoint.token_tracker = tracker
    checkpoint.telemetry_db = db
    checkpoint.telemetry_job_id = job_id
    run_id = ""
    if db is not None and db.available:
        try:
            run_id = db.start_run(
                job_id, build=APP_BUILD, operation=operation,
                preset=getattr(config, "processing_preset", "") or "",
                main_model=config.llm_model,
                correction_model=config.correction_model or "",
                quality_model=config.quality_model or "",
                review_model=config.review_model or "",
                vision_model=config.vision_model or "",
                backend=config.llm_backend,
                workers=config.effective_workers)
        except Exception:
            run_id = ""
    tracker.run_id = run_id
    checkpoint.telemetry_run_id = run_id
    if db is not None and db.quarantined_path:
        log("Token telemetry DB was corrupt and was quarantined to "
            f"{db.quarantined_path}; a fresh DB was created and the "
            "per-book token totals were re-imported from "
            "token_usage.json. Book checkpoints are untouched.")
    snap = tracker.snapshot()
    total = snap["translation"]["total_tokens"]
    if total:
        log(f"Tokens used to translate this book so far: {total:,} "
            f"(prompt {snap['translation']['prompt_tokens']:,}, "
            f"output {snap['translation']['output_tokens']:,}, "
            f"{snap['translation']['calls']:,} LLM calls)"
            + ("" if snap["history_complete"] else
               " -- earlier work before token tracking was not recorded"))
    elif not snap["history_complete"]:
        log("Token tracking starts with this build: tokens used by "
            "earlier work on this book were not recorded; new LLM "
            "calls from now on are counted per book in the local "
            "telemetry DB (web-data/telemetry.db).")


def _finish_token_tracking(checkpoint, status: str) -> None:
    db = getattr(checkpoint, "telemetry_db", None)
    run_id = getattr(checkpoint, "telemetry_run_id", "")
    if db is not None and run_id:
        try:
            db.finish_run(run_id, status)
            job_id = getattr(checkpoint, "telemetry_job_id", "")
            if job_id:
                db.upsert_book(job_id, status=status)
        except Exception:
            pass  # accounting must never break book processing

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


class PipelineCancelled(RuntimeError):
    """Cooperative stop (Web UI Stop during image/bhavam regeneration)."""


def _check_cancelled(config) -> None:
    event = getattr(config, "cancel_event", None)
    if event is not None and event.is_set():
        if getattr(config, "bhavam_only", False):
            raise PipelineCancelled(
                "Bhavam regeneration stopped. Completed new bhavam "
                "descriptions are checkpointed and the previous book is "
                "kept; click Regenerate bhavam again to resume the "
                "remaining verses.")
        if getattr(config, "images_only", False):
            raise PipelineCancelled(
                "Image regeneration stopped. Completed new images are "
                "checkpointed and the previous book is kept; click "
                "Regenerate images again to resume the remaining images.")
        raise PipelineCancelled(
            "Processing stopped. Downloaded audio, transcript chunks, "
            "completed paragraphs/verses and images are checkpointed; "
            "click Resume to continue from where it stopped.")


class _ScanHeartbeat:
    """Progress + Stop for silent checkpoint scans.

    A Resume of a 713-page / 4,137-verse book re-scans every page and
    verse checkpoint before any model call.  Those scans used to emit
    no log line at all, so the UI looked stuck for many minutes after
    "page 713/713: correction checkpoint reused" and Stop was ignored
    until generation started.  Tick per unit: logs at most every
    ``every`` units / 15 seconds and raises PipelineCancelled as soon
    as Stop is pressed.
    """

    def __init__(self, config, log, label: str, total: int,
                 every: int = 250):
        self.config = config
        self.log = log
        self.label = label
        self.total = total
        self.every = max(1, every)
        self.started = time.monotonic()
        self.last_log = self.started

    def tick(self, done: int) -> None:
        if done % 25 == 0 or done >= self.total:
            _check_cancelled(self.config)
        now = time.monotonic()
        if (done >= self.total or done % self.every == 0
                or now - self.last_log >= 15):
            self.last_log = now
            elapsed = int(now - self.started)
            self.log(f"Working: {self.label} {done}/{self.total} "
                     f"checked, {elapsed // 60}m {elapsed % 60:02d}s "
                     "elapsed (no model call)")


def _context_by_id(config, chapters, verses) -> dict[str, str]:
    """Same-book passage context per verse/paragraph (speaker/syntax)."""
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
    return context_by_id


def _apply_review_overrides(config, verses, log):
    """Apply Web UI human-review edits in memory; return (applied, ids)."""
    review_path = config.output_dir / "review-overrides.json"
    if not review_path.exists():
        return 0, set()
    try:
        overrides = json.loads(review_path.read_text(encoding="utf-8"))
        applied = 0
        reviewed_ids: set[str] = set()
        unit = "paragraph" if config.is_prose else "verse"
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
        return applied, reviewed_ids
    except Exception as exc:
        log(f"Human review overrides ignored: {exc}")
        return 0, set()


def _existing_image_path(checkpoint, verse=None) -> str:
    name = "cover.png" if verse is None else f"{verse.id}.png"
    path = checkpoint.path("images", name)
    if path.exists():
        return str(path)
    stored = getattr(verse, "image_path", "") if verse is not None else ""
    if stored and Path(stored).exists():
        return str(stored)
    return ""


def _generate_image_atomic(generator, prompt: str, target: Path,
                           width: int, height: int) -> None:
    """Generate to a temp file; replace the old image only on success."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.regen.tmp.png")
    if tmp.exists():
        tmp.unlink()
    try:
        import inspect
        try:
            params = inspect.signature(generator.generate).parameters
        except (TypeError, ValueError):
            params = {}
        if "width" in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD
                for p in params.values()):
            generator.generate(prompt, tmp, width=width, height=height)
        else:
            generator.generate(prompt, tmp)
        if not tmp.exists():
            raise ImageGenerationError(
                "image generator did not write an image file")
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()


def _run_image_stage(config, checkpoint, log, llm, image_generator,
                     verses, introduction: str, unit: str,
                     reuse_existing_images: bool = False) -> dict:
    """Cover/scene images: cached, forced, or single-target.

    Failure-isolated and old-image-preserving: a failed new image never
    replaces the previous image, and a backend (model load) failure
    stops further attempts instead of repeating the load per verse.
    """
    result = {
        "cover_image_path": "", "images_done": 0, "images_skipped": 0,
        "images_regenerated": 0, "backend_failed": False,
        "backend_error": "",
    }
    target = config.regenerate_image_target
    force = bool(config.force_regenerate_images or config.images_only)
    if not config.images:
        for verse in verses:
            verse.image_path = ""
        if config.images_only:
            raise ValueError(
                "Images are switched off for this job; switch images on "
                "in the Regenerate images panel first")
        return result

    # Decide scene tasks first, without mutating preserved images.
    selected: list[Verse] = []
    seen_chapters: set[int] = set()
    for verse in verses:
        scene_text = verse.translation if config.is_prose else verse.tatparyam
        if verse.is_unreadable or not scene_text:
            continue
        first_in_chapter = verse.chapter_index not in seen_chapters
        if should_generate(verse.global_index, first_in_chapter,
                           config.image_frequency, config.image_every):
            selected.append(verse)
            seen_chapters.add(verse.chapter_index)
    if target and target != "cover":
        match = [v for v in verses if v.id == target]
        if not match:
            raise ValueError(f"No processed {unit} {target} in this job")
        verse = match[0]
        scene_text = verse.translation if config.is_prose else verse.tatparyam
        if verse.is_unreadable or not scene_text:
            raise ValueError(
                f"{unit.capitalize()} {verse.global_index} has no readable "
                "meaning to illustrate; its existing image/book are kept")
        scene_tasks = [verse]
    elif target == "cover":
        scene_tasks = []
    else:
        scene_tasks = selected
    cover_task = target is None or target == "cover"
    tasks: list[tuple[str, Verse | None]] = (
        [("cover", None)] if cover_task else []) + [
        (v.id, v) for v in scene_tasks]

    # Preserve images that are not being regenerated.
    if not cover_task:
        result["cover_image_path"] = _existing_image_path(checkpoint)
    task_ids = {task_id for task_id, _ in tasks}
    for verse in verses:
        if verse.id in task_ids:
            continue
        if target is None:
            # Frequency selection governs the rebuilt book.
            verse.image_path = ""
        else:
            verse.image_path = (
                _existing_image_path(checkpoint, verse)
                if verse.image_path else "")

    settings = image_model_settings(config.image_model)
    effective_style = config.effective_image_style
    log(f"Local images: {settings.describe(config.image_model)}; "
        f"frequency {config.image_frequency} every {config.image_every}; "
        f"style: {effective_style}")
    if force:
        log("Regenerate images: cover/scene prompts and images are "
            "regenerated; OCR/correction/segmentation/verse text "
            "checkpoints are reused (no text regeneration)")

    available, detail = (
        (True, "injected generator") if image_generator
        else image_backend_available(config.image_model))
    if not available:
        result["backend_failed"] = True
        result["backend_error"] = detail
        result["images_skipped"] = len(tasks)
        if cover_task:
            result["cover_image_path"] = _existing_image_path(checkpoint)
        for verse in scene_tasks:
            verse.image_path = _existing_image_path(checkpoint, verse)
        log(f"Images skipped: {detail}")
        log("Existing images/book are kept; remaining image attempts "
            "stopped (image backend unavailable)")
        return result
    if image_generator is None:
        image_generator = LocalImageGenerator(
            config.image_model, config.image_size, effective_style)

    # Interrupted/failed forced regeneration resumes only the remaining
    # images when the same settings are chosen again.  A completed run
    # does not block a later intentional regeneration.
    state_fp = fingerprint({
        "model": config.image_model, "style": effective_style,
        "frequency": config.image_frequency, "every": config.image_every,
        "size": config.image_size, "source_language": config.source_language,
        "quality": IMAGE_QUALITY_VERSION, "target": target,
        "title": config.book_title, "introduction": introduction,
        "scenes": {
            v.id: [v.translation if config.is_prose else v.tatparyam,
                   v.translation if config.is_prose else v.summary]
            for v in scene_tasks},
    })
    completed: set[str] = set()
    if force:
        state = checkpoint.read_json("images", "regeneration-state.json")
        if (isinstance(state, dict)
                and state.get("fingerprint") == state_fp
                and state.get("status") != "complete"):
            completed = {str(x) for x in state.get("completed") or []}
            if completed:
                log(f"Regenerate images: resuming interrupted run; "
                    f"{len(completed)} image(s) already regenerated "
                    "are kept, remaining images continue")

    def save_state(status: str) -> None:
        if force:
            checkpoint.write_json({
                "fingerprint": state_fp, "status": status,
                "completed": sorted(completed), "target": target,
                "model": config.image_model,
            }, "images", "regeneration-state.json")

    llm_holder = {"llm": llm}

    def ensure_llm():
        if llm_holder["llm"] is None:
            local = LocalLLM(
                config.llm_backend, config.llm_model, config.llm_url,
                timeout=config.llm_timeout, retries=config.llm_retries,
                think=False)
            ok, detail = local.health()
            if not ok:
                raise RuntimeError(
                    "Local LLM is needed only to write new image scene "
                    f"prompts, but it is unavailable: {detail}. Existing "
                    "images/book are kept; start Ollama, then Regenerate "
                    "images again.")
            log(detail)
            llm_holder["llm"] = local
        return _attach_usage(llm_holder["llm"], checkpoint,
                             "image_prompts")

    def save_verse(verse: Verse) -> None:
        checkpoint.write_json(verse.to_dict(), "verses", f"{verse.id}.json")

    backend_failed = False
    total = len(tasks)
    for index, (task_id, verse) in enumerate(tasks, 1):
        try:
            _check_cancelled(config)
        except PipelineCancelled:
            save_state("interrupted")
            raise
        is_cover = verse is None
        label = "cover" if is_cover else f"{unit} {verse.global_index}"
        image_path = checkpoint.path(
            "images", "cover.png" if is_cover else f"{verse.id}.png")
        existing = _existing_image_path(checkpoint, verse)
        if backend_failed:
            result["images_skipped"] += 1
            if is_cover:
                result["cover_image_path"] = existing
            else:
                verse.image_path = existing
            continue
        if force and task_id in completed and existing:
            if is_cover:
                result["cover_image_path"] = existing
            else:
                verse.image_path = existing
            result["images_done"] += 1
            log(f"Regenerate images {index}/{total}: {label} already "
                "regenerated in the interrupted run; kept")
            continue
        if is_cover:
            width, height = 832, 1216
            image_fp = fingerprint({
                "title": config.book_title, "introduction": introduction,
                "source_language": config.source_language,
                "model": config.image_model, "style": effective_style,
                "quality": IMAGE_QUALITY_VERSION, "size": "832x1216"})
            meta = checkpoint.read_json("images", "cover.meta.json")
            cached = bool(existing and (reuse_existing_images or (
                meta and meta.get("fingerprint") == image_fp)))
        else:
            portrait = (verse.global_index
                        // max(1, config.image_every)) % 4 == 3
            width, height = (832, 1216) if portrait else (1216, 832)
            if config.is_prose:
                fp_data = {"translation": verse.translation}
            else:
                fp_data = {"tatparyam": verse.tatparyam,
                           "summary": verse.summary}
            fp_data.update({
                "source_language": config.source_language,
                "model": config.image_model,
                "size": f"{width}x{height}", "style": effective_style,
                "quality": IMAGE_QUALITY_VERSION})
            image_fp = fingerprint(fp_data)
            cached = bool(existing and (reuse_existing_images
                          or verse.image_fingerprint == image_fp))
        if cached and not force:
            if is_cover:
                result["cover_image_path"] = existing
                log("Cover image checkpoint reused")
            else:
                verse.image_path = existing
                log(f"{unit} {verse.global_index}: image checkpoint reused")
            result["images_done"] += 1
            continue
        if existing and not force:
            log(f"{label}: image checkpoint ignored (image "
                "settings/scene changed); regenerating")
        try:
            if is_cover:
                system, prompt = cover_prompt(
                    config.book_title, introduction,
                    config.source_language,
                    source_type="youtube" if config.is_youtube else "")
                scene = generate_local(
                    ensure_llm(), system, prompt, temperature=0.4,
                    max_tokens=260, context_tokens=8192)
                log(f"Regenerate images {index}/{total}: generating "
                    "local cover image" if force else
                    "Generating local cover image")
                _generate_image_atomic(
                    image_generator, scene, image_path, width, height)
                checkpoint.write_json(
                    {"fingerprint": image_fp, "prompt": scene},
                    "images", "cover.meta.json")
                result["cover_image_path"] = str(image_path)
            else:
                scene_text = (verse.translation if config.is_prose
                              else verse.tatparyam)
                scene_summary = (verse.translation if config.is_prose
                                 else verse.summary)
                # Always write a fresh prompt when regenerating (new
                # Hindu-authenticity instructions); keep the old
                # prompt/caption/fingerprint until the new image has
                # actually replaced the old one.
                system, prompt = image_prompt(
                    scene_text, scene_summary, config.source_language,
                    source_type="youtube" if config.is_youtube else "")
                new_prompt = generate_local(
                    ensure_llm(), system, prompt, temperature=0.4,
                    max_tokens=260, context_tokens=8192)
                log(f"Regenerate images {index}/{total}: {unit} "
                    f"{verse.global_index}: generating local image"
                    if force else
                    f"{unit} {verse.global_index}: generating local image")
                _generate_image_atomic(
                    image_generator, new_prompt, image_path, width, height)
                try:
                    system, prompt = image_caption(scene_summary)
                    new_caption = generate_local(
                        ensure_llm(), system, prompt, temperature=0.4,
                        max_tokens=120, context_tokens=8192)
                except Exception:
                    new_caption = scene_summary.split("।")[0][:120]
                verse.image_prompt = new_prompt
                verse.image_caption = new_caption
                verse.image_path = str(image_path)
                verse.image_fingerprint = image_fp
                save_verse(verse)
                checkpoint.clear_failed(f"{verse.id}.image")
            completed.add(task_id)
            save_state("running")
            result["images_done"] += 1
            result["images_regenerated"] += 1
        except PipelineCancelled:
            save_state("interrupted")
            raise
        except ImageBackendError as exc:
            backend_failed = True
            result["backend_failed"] = True
            result["backend_error"] = str(exc)
            result["images_skipped"] += 1
            if is_cover:
                result["cover_image_path"] = existing
            else:
                verse.image_path = existing
                checkpoint.mark_failed(f"{verse.id}.image", "image", str(exc))
            log(f"  image skipped for {label}: {exc}")
            log("  remaining new images skipped (image model failed "
                "to load once); existing images/book are kept")
            save_state("incomplete")
        except Exception as exc:
            result["images_skipped"] += 1
            if is_cover:
                result["cover_image_path"] = existing
            else:
                verse.image_path = existing
                checkpoint.mark_failed(f"{verse.id}.image", "image", str(exc))
            log(f"  image skipped for {label}: {exc}; existing image kept")
            save_state("incomplete")
    save_state("complete" if result["images_skipped"] == 0 else "incomplete")
    return result



def _studio_state_for(config):
    try:
        path = Path(config.output_dir).parent / "studio.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def _studio_book_extras(config, chapters, verses):
    state=_studio_state_for(config)
    nested=[]
    for c in chapters:
        item=c.to_dict(); item["verses"]=[v.to_dict() for v in verses if v.chapter_index==c.index]; nested.append(item)
    try: notes=NotesStore(Path(config.output_dir).parent).list_notes()
    except Exception: notes=[]
    try:
        return {"index_entries": _bproc.build_index(nested, state.get("dictionary") or []),
                "bibliography": _bproc.bibliography_entries(config.source_note or "", title=config.book_title, author=state.get("author") or ""),
                "footnotes": _bproc.footnotes_from_notes(notes)}
    except Exception:
        return {}

def _build_book(config, chapters, verses, introduction: str,
                cover_image_path: str, log):
    """DOCX-first build to temp files; replace the old book on success."""
    docx_path = config.output_dir / f"{config.output_name}.docx"
    pdf_path = config.output_dir / f"{config.output_name}.pdf"
    tmp_docx = config.output_dir / f".{config.output_name}.rebuild.tmp.docx"
    tmp_pdf = config.output_dir / f".{config.output_name}.rebuild.tmp.pdf"
    for tmp in (tmp_docx, tmp_pdf):
        if tmp.exists():
            tmp.unlink()
    try:
        build_docx(chapters, verses, tmp_docx, config.book_title,
                   telugu_font=config.telugu_font,
                   devanagari_font=config.devanagari_font,
                   show_devanagari=config.show_devanagari,
                   subtitle=config.subtitle or "",
                   source_note=config.source_note or "",
                   introduction=introduction, cover_image=cover_image_path,
                   source_language=config.source_language,
                   prose=config.is_prose,
                   show_timestamps=bool(
                       config.is_youtube
                       and config.youtube_show_timestamps),
                   **_studio_book_extras(config, chapters, verses),
                   design=_studio_state_for(config).get('design'),
                   print_options=_studio_state_for(config).get('print'),
                   glossary_entries=(build_glossary(chapters, verses)
                                     if getattr(config, 'include_glossary', True)
                                     else None))
        convert_docx_to_pdf(tmp_docx, tmp_pdf,
                            telugu_font=config.telugu_font)
        outline = pdf_outline_pages(tmp_pdf) if tmp_pdf.exists() else {}
        toc_pages: dict[str, int] = {}
        if introduction and LBL_INTRO in outline:
            toc_pages["introduction"] = outline[LBL_INTRO]
        for chapter in chapters:
            heading = chapter_label(chapter, verses, config.source_language,
                                prose=config.is_prose)
            if heading in outline:
                toc_pages[chapter.bookmark] = outline[heading]
        if toc_pages:
            build_docx(chapters, verses, tmp_docx, config.book_title,
                       telugu_font=config.telugu_font,
                       devanagari_font=config.devanagari_font,
                       show_devanagari=config.show_devanagari,
                       toc_page_numbers=toc_pages,
                       subtitle=config.subtitle or "",
                       source_note=config.source_note or "",
                       introduction=introduction,
                       cover_image=cover_image_path,
                       source_language=config.source_language,
                   prose=config.is_prose,
                   show_timestamps=bool(
                       config.is_youtube
                       and config.youtube_show_timestamps),
                   **_studio_book_extras(config, chapters, verses),
                   design=_studio_state_for(config).get('design'),
                   print_options=_studio_state_for(config).get('print'),
                   glossary_entries=(build_glossary(chapters, verses)
                                     if getattr(config, 'include_glossary', True)
                                     else None))
            convert_docx_to_pdf(tmp_docx, tmp_pdf,
                                telugu_font=config.telugu_font)
            log(f"TOC page numbers updated from PDF outline: {toc_pages}")
        else:
            log("TOC page numbers: update the TOC field in Word "
                "(right-click > Update Field); PDF bookmarks/links are "
                "already clickable.")
        if tmp_docx.exists():
            tmp_docx.replace(docx_path)
        if tmp_pdf.exists():
            tmp_pdf.replace(pdf_path)
    finally:
        for tmp in (tmp_docx, tmp_pdf):
            if tmp.exists():
                tmp.unlink()
    log(f"Word book written: {docx_path}")
    log(f"PDF book written: {pdf_path}")
    return docx_path, pdf_path


def _finish_book(config, checkpoint, log, chapters, verses,
                 introduction: str, image_result: dict,
                 report_base: dict, unit: str) -> dict:
    if (getattr(config, "bhavam_only", False)
            and report_base.get("bhavam_skipped")
            and not report_base.get("bhavam_regenerated")):
        raise RuntimeError(
            "Regenerate bhavam did not replace any bhavam: "
            f"{report_base.get('bhavam_error') or 'generation failed'}. "
            "The previous bhavam and book are kept unchanged; check the "
            "local model, then click Regenerate bhavam again.")
    if (config.images_only and image_result["images_skipped"]
            and not image_result["images_regenerated"]):
        detail = image_result.get("backend_error") or (
            "the new image could not be generated")
        raise RuntimeError(
            f"Regenerate images did not replace any image: {detail}. "
            "The previous images and book are kept unchanged; fix the "
            "image model/packages, then click Regenerate images again.")
    _check_cancelled(config)
    docx_path, pdf_path = _build_book(
        config, chapters, verses, introduction,
        image_result["cover_image_path"], log)
    stale_epub = config.output_dir / f"{config.output_name}.epub"
    if stale_epub.exists():
        stale_epub.unlink()
        log("Previous EPUB removed (book rebuilt); click Make EPUB "
            "in Downloads for a fresh EPUB")
    violations = [] if config.is_prose else [
        v.id for v in verses
        if v.tatparyam and v.summary
        and word_count(v.summary) <= word_count(v.tatparyam)]
    total_images = (1 if image_result["cover_image_path"] else 0) + sum(
        1 for v in verses if v.image_path)
    report = {
        **report_base,
        "summary_length_violations": violations,
        "images_generated_or_reused": total_images,
        "images_regenerated": image_result["images_regenerated"],
        "images_skipped": image_result["images_skipped"],
        "image_model": config.image_model,
        "image_style": config.effective_image_style,
        "docx": str(docx_path),
        "pdf": str(pdf_path),
        "checkpoint": str(checkpoint.root),
        "failures": checkpoint.failures(),
        "token_usage": _usage_snapshot(checkpoint),
    }
    if report_base.get("bhavam_skipped"):
        report["bhavam_warning"] = (
            f"{report_base['bhavam_skipped']} verse(s) could not get a "
            "new detailed bhavam and the previous bhavam was kept for "
            "each; see the Live Log.")
        log(report["bhavam_warning"])
    if image_result["images_skipped"]:
        report["image_warning"] = (
            f"{image_result['images_skipped']} image(s) could not be "
            "regenerated and the previous image was kept for each; "
            "see the Live Log.")
        log(report["image_warning"])
    checkpoint.write_json(report, "run_report.json")
    (config.output_dir / f"{config.output_name}.report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Done: {report['verses_found']} {unit}s, "
        f"{report['unreadable_verses']} unreadable, "
        f"{report['failed_verses']} failed, {total_images} images. "
        "Sample-first gate: approve this sample before a full-book run.")
    usage = report.get("token_usage") or {}
    if usage.get("recorded"):
        tr = usage["translation"]
        log(f"Tokens used to translate this book: "
            f"{tr['total_tokens']:,} (prompt {tr['prompt_tokens']:,}, "
            f"output {tr['output_tokens']:,}, {tr['calls']:,} LLM calls)"
            + ("" if usage.get("history_complete") else
               " -- since token tracking started; earlier work was "
               "not recorded"))
    return report


def _load_processed_book(config, checkpoint, log, action="images"):
    """Load a processed book's checkpoints for image/bhavam regeneration.

    No OCR, correction, segmentation or verse-text generation happens
    here; incomplete text checkpoints are reported, not regenerated.
    """
    segmentation = checkpoint.read_json("segmentation.json")
    if not isinstance(segmentation, dict) or not segmentation.get("verses"):
        raise ValueError(
            "No processed book checkpoints found for this job yet. "
            "Process or Resume the book first; Regenerate "
            f"{action} reuses the processed text and does not redo it.")
    chapters = [Chapter.from_dict(c)
                for c in segmentation.get("chapters") or []]
    verses: list[Verse] = []
    incomplete = 0
    for segment in segmentation["verses"]:
        saved = checkpoint.read_json("verses", f"{segment.get('id')}.json")
        verse = Verse.from_dict(saved or segment)
        verses.append(verse)
        if saved is None:
            incomplete += 1
        elif verse.is_unreadable or verse.status == "failed":
            pass
        elif config.is_prose and not verse.translation:
            incomplete += 1
        elif not config.is_prose and not (
                verse.pratipadartha and verse.tatparyam
                and verse.summary
                and (verse.bhavam or action == "bhavam")):
            incomplete += 1
    if config.source_language == "auto":
        languages = [v.source_language for v in verses if v.source_language]
        config.source_language = (
            max(set(languages), key=languages.count)
            if languages else "sanskrit")
        log(f"Source language from processed checkpoints: "
            f"{config.source_language}")
    if incomplete:
        raise ValueError(
            f"Regenerate {action} needs a processed book: {incomplete} "
            "verse(s)/paragraph(s) have no completed text checkpoint. "
            f"Resume processing first; {action} regeneration does not "
            "redo OCR or other text.")
    _apply_review_overrides(config, verses, log)
    # Prose chapter-heading translations are cached; reuse them without
    # any LLM call so the rebuilt book keeps its translated headings.
    if config.is_prose:
        title_cache = checkpoint.read_json("chapter_titles.json") or {}
        if isinstance(title_cache, dict):
            for chapter in chapters:
                heading = chapter.title_source or chapter.title_devanagari
                if not heading:
                    continue
                chapter.title_source = heading
                fp = fingerprint({
                    "heading": heading,
                    "source_language": config.source_language,
                    "model": config.llm_model,
                    "prompt_version": PROMPT_VERSION})
                cached = title_cache.get(fp)
                if cached and contains_telugu(str(cached)):
                    chapter.title_translation = str(cached)
                    chapter.title_telugu = chapter.title_translation
    introduction = config.introduction or ""
    if not introduction:
        saved_intro = checkpoint.read_json("introduction.json")
        if isinstance(saved_intro, dict):
            introduction = str(saved_intro.get("text") or "")
    previous = checkpoint.read_json("run_report.json")
    if not isinstance(previous, dict):
        previous = {}
    log(f"Regenerate {action}: reusing processed checkpoints "
        f"({len(chapters)} chapter(s), {len(verses)} "
        f"{'paragraph(s)' if config.is_prose else 'verse(s)'}); "
        "OCR/correction/segmentation/other verse text are not regenerated")
    return chapters, verses, introduction, previous


def _run_images_only(config, checkpoint, log, llm, image_generator) -> dict:
    chapters, verses, introduction, previous = _load_processed_book(
        config, checkpoint, log)
    unit = "paragraph" if config.is_prose else "verse"
    image_result = _run_image_stage(
        config, checkpoint, log, llm, image_generator, verses,
        introduction, unit)
    report_base = {
        "build": APP_BUILD,
        "title": config.book_title,
        "source_language": config.source_language,
        "pages_processed": previous.get("pages_processed") or [],
        "source_type": previous.get(
            "source_type", "youtube" if config.is_youtube else "website" if config.is_website else "pdf"),
        "website_url": previous.get("website_url") or config.website_url,
        "youtube_url": previous.get("youtube_url") or config.youtube_url,
        "chapters": len(chapters),
        "verses_found": len(verses),
        "paragraphs_found": len(verses) if config.is_prose else 0,
        "segments_found": len(verses),
        "unreadable_verses": sum(1 for v in verses if v.is_unreadable),
        "failed_verses": sum(1 for v in verses if v.status == "failed"),
        "quality_flagged_verses": sum(
            1 for v in verses if v.quality_flags),
        "quality_rerun_improved_verses": previous.get(
            "quality_rerun_improved_verses", 0),
        "quality_model": config.quality_model,
        "note": previous.get("note") or (
            "Machine-generated Telugu translation is a draft; verify "
            "before publication." if config.is_prose else
            "Machine-generated meanings are a draft; verify before "
            "publication."),
    }
    return _finish_book(config, checkpoint, log, chapters, verses,
                        introduction, image_result, report_base, unit)


def _clear_bhavam_review_override(config, verse_id: str) -> None:
    """A regenerated bhavam must not be overwritten by an old review edit."""
    review_path = config.output_dir / "review-overrides.json"
    if not review_path.exists():
        return
    try:
        overrides = json.loads(review_path.read_text(encoding="utf-8"))
        edit = overrides.get(verse_id) if isinstance(overrides, dict) else None
        if isinstance(edit, dict) and "bhavam" in edit:
            edit.pop("bhavam", None)
            edit["reviewed"] = False
            review_path.write_text(
                json.dumps(overrides, ensure_ascii=False, indent=2),
                encoding="utf-8")
    except Exception:
        pass  # checkpoint already saved; override cleanup is best-effort


def _run_bhavam_only(config, checkpoint, log, llm) -> dict:
    """Regenerate detailed bhavam only for a processed verse book.

    OCR/correction/segmentation/pratipadartha/tatparyam/vivaranam/images
    checkpoints are reused. A verse keeps its old bhavam until a new one
    has generated successfully; stop/failure preserves the old book.
    """
    if config.is_prose:
        raise ValueError(
            "Regenerate bhavam is for Sanskrit/Telugu verse books; "
            "Hindi/English prose books have paragraph translations, "
            "not bhavam.")
    chapters, verses, introduction, previous = _load_processed_book(
        config, checkpoint, log, action="bhavam")
    target = config.regenerate_bhavam_target
    if target:
        tasks = [v for v in verses if v.id == target]
        if not tasks:
            raise ValueError(f"No processed verse {target} in this job")
        verse = tasks[0]
        if verse.is_unreadable or not verse.tatparyam or not verse.summary:
            raise ValueError(
                f"Verse {verse.global_index} has no completed "
                "tatparyam/vivaranam to describe; its existing bhavam/"
                "book are kept")
    else:
        tasks = [v for v in verses
                 if not v.is_unreadable and v.status != "failed"
                 and v.tatparyam and v.summary]
    if not tasks:
        raise ValueError(
            "No completed verses with tatparyam/vivaranam found; "
            "Resume processing first.")
    if llm is None:
        llm = LocalLLM(
            config.llm_backend, config.llm_model, config.llm_url,
            timeout=config.llm_timeout, retries=config.llm_retries,
            think=False)
        ok, detail = llm.health()
        if not ok:
            raise RuntimeError(
                "Local LLM is needed to regenerate bhavam, but it is "
                f"unavailable: {detail}. Previous bhavam/book are kept; "
                "start Ollama, then Regenerate bhavam again.")
        log(detail)
    _attach_usage(llm, checkpoint, "bhavam_regeneration")
    context_by_id = _context_by_id(config, chapters, verses)
    state_fp = fingerprint({
        "action": "regenerate-bhavam-detailed-v1",
        "model": config.llm_model, "backend": config.llm_backend,
        "source_language": config.source_language, "target": target,
        "verses": {v.id: [v.devanagari, v.tatparyam, v.summary,
                          context_by_id.get(v.id, "")]
                   for v in tasks},
    })
    completed: set[str] = set()
    state = checkpoint.read_json("bhavam-regeneration-state.json")
    if (isinstance(state, dict) and state.get("fingerprint") == state_fp
            and state.get("status") != "complete"):
        completed = {str(x) for x in state.get("completed") or []}
        if completed:
            log("Regenerate bhavam: resuming interrupted run; "
                f"{len(completed)} verse(s) already regenerated are "
                "kept, remaining verses continue")
    state_lock = threading.Lock()

    def save_state(status: str) -> None:
        with state_lock:
            checkpoint.write_json({
                "fingerprint": state_fp, "status": status,
                "completed": sorted(completed), "target": target,
                "model": config.llm_model,
            }, "bhavam-regeneration-state.json")

    regenerated = skipped = 0
    first_error = ""
    counter_lock = threading.Lock()
    stop_event = threading.Event()
    total = len(tasks)
    log(f"Regenerate bhavam: detailed description for {total} verse(s) "
        f"with {config.llm_model}, {config.effective_workers} worker(s); "
        "other fields and images are reused")

    def work(index: int, verse: Verse) -> None:
        nonlocal regenerated, skipped, first_error
        _check_cancelled(config)
        if stop_event.is_set():
            return
        if verse.id in completed:
            log(f"Regenerate bhavam {index}/{total}: verse "
                f"{verse.global_index} already regenerated in the "
                "interrupted run; kept")
            return
        log(f"Regenerate bhavam {index}/{total}: verse "
            f"{verse.global_index} detailed bhavam")
        _set_usage_unit(llm, "verse", verse.id)
        candidate = Verse.from_dict(verse.to_dict())
        old_note = verse.note
        candidate.bhavam = ""
        try:
            ensure_bhavam(
                llm, candidate, force=True,
                context=context_by_id.get(verse.id, ""),
                progress=lambda msg, v=verse: log(
                    f"  verse {v.global_index}: {msg}"))
        except LLMUnavailableError as exc:
            stop_event.set()
            with counter_lock:
                skipped += 1
                first_error = first_error or str(exc)
            log(f"  verse {verse.global_index}: bhavam regeneration "
                f"stopped ({exc}); previous bhavam kept")
            save_state("incomplete")
            return
        except Exception as exc:
            with counter_lock:
                skipped += 1
                first_error = first_error or str(exc)
            log(f"  verse {verse.global_index}: bhavam regeneration "
                f"failed ({exc}); previous bhavam kept")
            save_state("incomplete")
            return
        verse.bhavam = candidate.bhavam
        verse.note = candidate.note or old_note
        verse.quality_flags = quality_flags(verse)
        checkpoint.write_json(verse.to_dict(), "verses", f"{verse.id}.json")
        _clear_bhavam_review_override(config, verse.id)
        with counter_lock:
            regenerated += 1
            completed.add(verse.id)
        save_state("running")
        log(f"Regenerate bhavam {index}/{total}: verse "
            f"{verse.global_index} done ({word_count(verse.bhavam)} words)")

    try:
        with ThreadPoolExecutor(
                max_workers=config.effective_workers) as executor:
            futures = [executor.submit(work, i, v)
                       for i, v in enumerate(tasks, 1)]
            _wait_with_heartbeat(log, "Regenerate bhavam", futures,
                                 time.monotonic())
    except PipelineCancelled:
        save_state("interrupted")
        raise
    save_state("complete" if skipped == 0 else "incomplete")
    cover_image_path = _existing_image_path(checkpoint)
    for verse in verses:
        verse.image_path = (_existing_image_path(checkpoint, verse)
                            if verse.image_path else "")
    image_result = {
        "cover_image_path": cover_image_path,
        "images_done": 0, "images_skipped": 0,
        "images_regenerated": 0, "backend_failed": False,
        "backend_error": "",
    }
    flagged = []
    for verse in verses:
        verse.quality_flags = quality_flags(verse)
        if verse.quality_flags:
            flagged.append({
                "id": verse.id, "verse": verse.global_index,
                "chapter": verse.chapter_index, "number": verse.number,
                "source_page": verse.source_page,
                "flags": verse.quality_flags,
                "quality_rerun_model": verse.quality_rerun_model,
            })
        checkpoint.write_json(verse.to_dict(), "verses", f"{verse.id}.json")
    (config.output_dir / "quality-flags.json").write_text(
        json.dumps(flagged, ensure_ascii=False, indent=2), encoding="utf-8")
    report_base = {
        "build": APP_BUILD,
        "title": config.book_title,
        "source_language": config.source_language,
        "pages_processed": previous.get("pages_processed") or [],
        "source_type": previous.get(
            "source_type", "youtube" if config.is_youtube else "website" if config.is_website else "pdf"),
        "website_url": previous.get("website_url") or config.website_url,
        "youtube_url": previous.get("youtube_url") or config.youtube_url,
        "chapters": len(chapters),
        "verses_found": len(verses),
        "paragraphs_found": 0,
        "segments_found": len(verses),
        "unreadable_verses": sum(1 for v in verses if v.is_unreadable),
        "failed_verses": sum(1 for v in verses if v.status == "failed"),
        "quality_flagged_verses": len(flagged),
        "quality_rerun_improved_verses": previous.get(
            "quality_rerun_improved_verses", 0),
        "quality_model": config.quality_model,
        "bhavam_regenerated": regenerated,
        "bhavam_skipped": skipped,
        "bhavam_error": first_error,
        "note": previous.get("note") or (
            "Machine-generated meanings are a draft; verify before "
            "publication."),
    }
    return _finish_book(config, checkpoint, log, chapters, verses,
                        introduction, image_result, report_base, "verse")


def _run_telugu_text(config, checkpoint, log, llm) -> dict:
    """Plain scanned Telugu PDF -> one searchable PDF + TXT.

    No translation/pratipadartha/introduction/images.  Per-page OCR
    (Tesseract tel) and optional local-LLM correction are checkpointed
    exactly like book mode, so Resume/Process-more-pages reuse pages.
    Paragraph checkpoints + segmentation.json are written so Review,
    Search and Chat work over the extracted text.
    """
    total_pages = pdf_page_count(config.input_pdf)
    pages = parse_page_range(config.pages, total_pages)
    log(f"Input: {config.input_pdf} ({total_pages} pages); processing "
        f"pages {pages[0]}-{pages[-1]}" if len(pages) > 1 else
        f"Input: {config.input_pdf}; processing page {pages[0]}")
    ocr_language = config.scanned_ocr_language
    source_kind = getattr(config, "scanned_source_kind", "printed") or "printed"
    handwritten = source_kind in ("handwritten", "mixed")
    outputs = config.scanned_outputs
    log("Mode: Scanned PDF -> Text PDF (plain OCR conversion; "
        "no translation, pratipadartha or images)")
    log(f"Source kind: {source_kind}; OCR language: {ocr_language} ({config.ocr_langs}); "
        f"outputs: {', '.join(outputs)}")
    log(f"OCR languages: {config.ocr_langs}; local-LLM OCR correction: "
        + ("on" if config.ocr_correction else
           "off (raw OCR text is used; no model needed)"))
    def script_letter_count_lang(text):
        return script_letter_count(text, ocr_language)

    correction_model = config.correction_model or config.llm_model
    voting = bool(config.surya_ocr and config.vision_model
                  and (ocr_language in ("telugu", "telugu-english")
                       or handwritten))
    if voting and config.ocr_correction:
        # .27: constrained edits only, gemma4:31b.
        from .ocr_voting import CONSTRAINED_CORRECTION_MODEL
        correction_model = CONSTRAINED_CORRECTION_MODEL
    if config.ocr_correction and (config.vision_model or config.surya_ocr) and not voting:
        # Vision replaces text correction (see gate below); do not
        # health-check / load the correction model at all.
        pass
    elif config.ocr_correction and llm is None:
        llm = LocalLLM(config.llm_backend, correction_model,
                       config.llm_url, timeout=config.llm_timeout,
                       retries=config.llm_retries, think=False)
        ok, detail = llm.health()
        if not ok:
            raise RuntimeError(
                detail + "  (OCR correction is on; untick Local-LLM "
                "OCR correction to convert with raw OCR only.)")
        log(detail)
    if llm is not None:
        _attach_usage(llm, checkpoint, "ocr_correction")
    log(f"Job options: build {APP_BUILD}; pages {pages[0]}-{pages[-1]} "
        f"of {total_pages}; scanned OCR language {ocr_language} "
        f"({config.ocr_langs}); DPI {config.dpi}; split spreads "
        f"{config.split_spreads}; preprocessing "
        f"{'on' if config.preprocess else 'off'} "
        f"(v{PREPROCESS_VERSION}); Force OCR "
        f"{'ON' if config.force_ocr else 'off'}; correction model "
        f"{correction_model}; workers {config.effective_workers}")
    input_hash = sha256_file(config.input_pdf)
    # Sample-first OCR quality gate: before a long run, OCR 5 sample
    # pages with variants, apply the winner, and stop if even the
    # winner is garbage and no correction/vision will clean it.
    if (len(pages) > 10 and not config.sample_mode
            and not config.scanned_sample_approved
            and not config.scanned_allow_garbage):
        raise RuntimeError(
            "Sample-first: full scanned conversion blocked until a "
            "5-page sample is approved. Tick Sample first (pages 1-5), "
            "check cover/contents/body, then Resume/Process full with "
            "Sample approved ticked — or tick Convert anyway to "
            "override explicitly.")
    log(f"OCR correction: {'ON model '+correction_model if config.ocr_correction else 'OFF'}; "
        f"vision: {config.vision_model or 'off'}; surya: {'ON' if config.surya_ocr else 'off'}; sample approved: "
        f"{config.scanned_sample_approved}")
    ocr_sample = None
    gate_vision_texts: dict[int, str] = {}
    if (config.scanned_sample_gate and config.ocr
            and (len(pages) > 10 or config.vision_model or config.surya_ocr)):
        from .precheck import ocr_sample_preflight
        log("OCR sample quality gate: testing Tesseract variants"
            + (f" vs Vision OCR ({config.vision_model})"
               if config.vision_model else "")
            + (" vs Surya OCR" if config.surya_ocr else "")
            + " on sample pages 1, 2, 3, 5, 51 before converting...")
        try:
            if config.vision_model:
                _gate_llm = LocalLLM(
                    config.llm_backend, config.vision_model,
                    config.llm_url, timeout=config.llm_timeout,
                    retries=1, think=False)
                _ok, _detail = _gate_llm.health()
                if not _ok:
                    raise RuntimeError(_detail)
            else:
                _gate_llm = None
            _correction_llm = None
            if voting and config.ocr_correction:
                _correction_llm = LocalLLM(
                    config.llm_backend, correction_model,
                    config.llm_url, timeout=config.llm_timeout,
                    retries=1, think=False)
                _ok, _detail = _correction_llm.health()
                if not _ok:
                    log(f"Constrained correction {correction_model} "
                        f"unavailable ({_detail}); voting only, "
                        "no invented corrections")
                    _correction_llm = None
                else:
                    _attach_usage(_correction_llm, checkpoint,
                                  "ocr_correction")
                    log(f"Constrained correction: {correction_model} "
                        "(validated edits only)")
            ocr_sample = ocr_sample_preflight(
                config.input_pdf, language=ocr_language,
                ocr_langs=config.ocr_langs,
                split_spreads=config.split_spreads, log=log,
                vision_model=config.vision_model,
                vision_llm=_gate_llm,
                llm_backend=config.llm_backend,
                llm_url=config.llm_url,
                surya=config.surya_ocr,
                correction_llm=_correction_llm,
                correction_model=correction_model,
                sample_pages=None, source_kind=source_kind)
        except Exception as exc:
            if config.vision_model and not config.scanned_allow_garbage:
                from .vision_ocr import vision_remedy
                raise RuntimeError(vision_remedy(
                    config.vision_model, str(exc))) from exc
            log(f"OCR sample gate could not run ({exc}); continuing "
                "with the selected OCR settings")
            ocr_sample = None
        if ocr_sample:
            best = ocr_sample["best"]
            log(f"OCR sample gate: {ocr_sample['summary']}")
            if best.get("engine") == "vote":
                gate_vision_texts = {int(k): v for k, v in
                    (ocr_sample.get("vision_texts") or {}).items()}
                log("OCR engine chosen by sample: weighted vote "
                    + ("Vision 3 / Surya 2 / Tesseract 0.5 tie-break "
                       "(handwritten; [unclear: ...] kept) + "
                       if source_kind == "handwritten" else
                       "Vision 2.5 / Surya 2.5 / Tesseract 0.5 + "
                       if source_kind == "mixed" else
                       "Surya 3 / Vision 2 / Tesseract 0.5 tie-break "
                       "(contents + front matter Surya-only) + ")
                    + f"constrained {correction_model} edits; "
                    f"{len(ocr_sample.get('voting_corrections') or [])} "
                    "correction(s) logged; sample pages re-OCR'd, "
                    "old checkpoints not reused for them")
            elif best.get("engine") == "surya":
                config.surya_ocr = True; config.vision_model = None
                gate_vision_texts = {int(k): v for k, v in
                    (ocr_sample.get("vision_texts") or {}).items()}
                log(f"OCR engine chosen by sample: Surya OCR "
                    f"(cleaner, {best.get('seconds_per_page',0)}s/page); "
                    f"{len(gate_vision_texts)} sample page(s) reused")
            elif best.get("engine") == "vision":
                config.surya_ocr = False
                config.vision_model = (best.get("vision_model")
                                       or config.vision_model)
                gate_vision_texts = {
                    int(k): v for k, v in
                    (ocr_sample.get("vision_texts") or {}).items()}
                log(f"OCR engine chosen by sample: Vision OCR "
                    f"{config.vision_model} (cleaner than Tesseract); "
                    f"{len(gate_vision_texts)} sample page(s) reused")
            else:
                config.dpi = int(best["dpi"])
                config.preprocess = bool(best["preprocess"])
                config.scanned_ocr_psm = int(best["psm"])
                if ocr_language == "telugu":
                    config.ocr_langs = best["langs"]
                config.surya_ocr = False
                if config.vision_model and not ocr_sample.get(
                        "vision_error"):
                    log("OCR engine chosen by sample: Tesseract "
                        f"{best['label']} scored cleaner than Vision "
                        f"OCR {config.vision_model}; using Tesseract")
                    config.vision_model = None
                if not ocr_sample.get("vision_error"):
                    log(f"OCR settings applied from sample: {best['label']}")
            if (ocr_sample["verdict"] == "fail"
                    and not config.scanned_allow_garbage
                    and (ocr_sample.get("vision_error") or ocr_sample.get("surya_error")
                         or not config.ocr_correction)):
                raise RuntimeError(
                    "OCR sample quality gate FAILED: "
                    f"{ocr_sample['summary']}. Converting "
                    f"{len(pages)} pages now would type garbage as "
                    "clean text. Remedy: " + ocr_sample["remedy"])
            if ocr_sample["verdict"] != "pass":
                log("WARNING: OCR sample is "
                    f"{ocr_sample['verdict'].upper()} "
                    f"(garbage {best['mean_garbage']:.0%}). "
                    + ocr_sample["remedy"])
    # Vision replaces text-only correction: qwen correction of bad
    # OCR made Sarat's .18 sample worse, so never run both.
    if (config.vision_model or config.surya_ocr) and config.ocr_correction and not voting:
        log("Text-only OCR correction OFF: Vision OCR "
            f"{config.vision_model} replaces it (correction of bad "
            "OCR corrupts text further)")
        config.ocr_correction = False
    if config.vision_model and not gate_vision_texts:
        # No gate reuse (gate off / full run): verify the vision
        # model before OCR-ing pages, stop with remedy if missing.
        from .vision_ocr import vision_remedy
        _vision_check = LocalLLM(
            config.llm_backend, config.vision_model, config.llm_url,
            timeout=config.llm_timeout, retries=1, think=False)
        _ok, _detail = _vision_check.health()
        if not _ok and not config.scanned_allow_garbage:
            raise RuntimeError(vision_remedy(
                config.vision_model, _detail))
        log(f"Vision OCR model: {config.vision_model} ({_detail})")

    from .vision_ocr import OCR_TEXT_VERSION
    from .ocr_voting import VOTING_VERSION
    def _scanned_fp_data(page_no=None, legacy=False, ocr_text_version=None):
        data = {
            "input_sha256": input_hash, "dpi": config.dpi,
            "ocr": config.ocr, "force_ocr": config.force_ocr,
            "vision_model": config.vision_model, "surya_ocr": config.surya_ocr,
            "ocr_voting": voting,
            # .28 weighted voting: bump invalidates .27 voted
            # checkpoints, so Resume sample re-OCRs pages 1-5
            # (incl. 3-4, which the sample gate does not cover)
            # instead of reusing Tesseract-dragged text.  Only
            # present for voting jobs; other jobs keep their fp.
            **({"voting_version": VOTING_VERSION} if voting else {}),
            "correction_model": correction_model if voting and config.ocr_correction else None,
            "ocr_langs": config.ocr_langs,
            "preprocess": config.preprocess,
            "split": config.split_spreads,
            "preprocess_version": PREPROCESS_VERSION,
            "source_language": "telugu", "conversion_mode": "telugu-text",
            "scanned_ocr_language": ocr_language,
            **({"scanned_source_kind": source_kind} if handwritten else {}),
        }
        if legacy:
            data["pages"] = pages
        else:
            # Per-page, no page range: Process-more-pages reuses
            # finished pages; any OCR setting change redoes OCR.
            data["page"] = page_no
            data["ocr_fp_version"] = 5
            data["ocr_text_version"] = (OCR_TEXT_VERSION
                                         if ocr_text_version is None
                                         else ocr_text_version)
            data["scanned_ocr_psm"] = config.scanned_ocr_psm
        return data

    def source_fp_for(page_no):
        return fingerprint(_scanned_fp_data(page_no))

    legacy_source_fp = fingerprint(_scanned_fp_data(legacy=True))
    def _legacy_page_fp(page_no):
        # .24 and earlier: ocr_fp_version 4, no ocr_text_version key.
        data = _scanned_fp_data(page_no)
        data["ocr_fp_version"] = 4
        data.pop("ocr_text_version", None)
        data.pop("voting_version", None)
        return fingerprint(data)
    # OCR line boxes (PDF points) for the searchable same-look PDF,
    # checkpointed per page.  Jobs from before boxes existed re-OCR
    # pages for boxes only on Resume; text checkpoints are reused.
    def boxes_fp_for(page_no):
        return fingerprint({"source_fp": source_fp_for(page_no),
                            "boxes": "tsv-v4",
                            "ocr_text_version": OCR_TEXT_VERSION})

    boxes_by_page: dict[int, list[dict]] = {}

    def load_boxes(page_no):
        data = checkpoint.read_json(f"page-{page_no:04d}.boxes.json")
        if data and data.get("fp") in (
                boxes_fp_for(page_no),
                fingerprint({"source_fp": _legacy_page_fp(page_no),
                             "boxes": "tsv-v3"}),
                fingerprint({"source_fp": legacy_source_fp,
                             "boxes": "tsv-v2"})):
            return data.get("lines") or []
        return None

    def compute_boxes(page_no, text):
        lines: list[dict] = []
        if (config.ocr
                and text.strip() != UNREADABLE
                and script_letter_count_lang(text) >= 3):
            try:
                image = render_page(config.input_pdf, page_no, config.dpi)
                scale = 72.0 / config.dpi
                raw_lines = ocr_image_lines(image, config.ocr_langs,
                                            psm=config.scanned_ocr_psm)
                lines = [{"text": clean_ocr_text(line["text"]),
                          "x": line["x"] * scale, "y": line["y"] * scale,
                          "w": line["w"] * scale, "h": line["h"] * scale,
                          "confidence": line.get("confidence"),
                          "words": [{"text": w.get("text", ""),
                                     "x": w.get("x", 0) * scale,
                                     "y": w.get("y", 0) * scale,
                                     "w": w.get("w", 0) * scale,
                                     "h": w.get("h", 0) * scale,
                                     "confidence": w.get("confidence")}
                                    for w in line.get("words") or []]}
                         for line in raw_lines
                         if clean_ocr_text(line["text"])
                         and (line.get("confidence") is None
                              or line.get("confidence", 0) >= 20)]
                box_letters = script_letter_count_lang(
                    " ".join(line["text"] for line in lines))
                if (not config.vision_model
                        and box_letters
                        < 0.6 * script_letter_count_lang(text)):
                    log(f"  page {page_no}: OCR line boxes cover only "
                        f"{box_letters} script letters; searchable PDF "
                        "will use estimated line positions")
                    lines = []
                else:
                    log(f"  page {page_no}: {len(lines)} OCR line "
                        "box(es) for searchable PDF")
            except Exception as exc:
                log(f"  page {page_no}: OCR line boxes failed ({exc}); "
                    "searchable PDF will use estimated line positions")
                lines = []
        checkpoint.write_json({"fp": boxes_fp_for(page_no),
                               "lines": lines},
                              f"page-{page_no:04d}.boxes.json")
        return lines

    raw_pages: list[tuple[int, str]] = []
    for i, page_no in enumerate(pages, 1):
        _check_cancelled(config)
        name = f"page-{page_no:04d}.raw"
        # Also accept book-mode OCR checkpoints copied from an existing
        # book job ("Convert source to Text PDF only"): same input,
        # pages, DPI and OCR settings, fingerprint without the
        # scanned-mode keys (Sanskrit keeps its legacy fingerprint).
        book_fp_data = {
            "input_sha256": input_hash, "pages": pages,
            "dpi": config.dpi, "ocr": config.ocr,
            "force_ocr": config.force_ocr,
            "vision_model": config.vision_model,
            "ocr_langs": config.ocr_langs,
            "preprocess": config.preprocess,
            "split": config.split_spreads,
            "preprocess_version": PREPROCESS_VERSION,
        }
        if ocr_language != "sanskrit":
            book_fp_data["source_language"] = ocr_language
        source_fp = source_fp_for(page_no)
        _cached_text, _matched_fp = (
            checkpoint.read_guarded_text_any(
                name, [source_fp, _legacy_page_fp(page_no),
                       legacy_source_fp,
                       fingerprint(book_fp_data)])
            if config.resume else (None, None))
        cached = _cached_text
        if page_no in gate_vision_texts:
            cached = None  # .27 sample pages re-OCR'd by gate vote
        if config.sample_mode and len(pages) <= 10:
            cached = None  # .30: no checkpoint reuse for sample pages
        if cached is not None and voting and _matched_fp != source_fp:
            cached = None  # legacy single-engine text not reused
        if cached is not None and (
                cached.strip() in (UNREADABLE, UNREADABLE_PAGE)
                or script_letter_count_lang(cached) < 3):
            # .42: checkpoint itself unreadable (89 blank Jathaka
            # pages) -- re-OCR only this page on Resume; every
            # readable checkpoint is reused, render fix applies.
            log(f"page {i}/{len(pages)} (PDF page {page_no}): "
                "stored OCR unreadable; re-OCR this page only "
                "(other checkpoints reused)")
            cached = None
        if cached is not None and not (
                config.retry_failed and checkpoint.is_failed(name)):
            from .vision_ocr import dedupe_page_text_with_count
            cached, _removed = dedupe_page_text_with_count(cached)
            log(f"page {i}/{len(pages)} (PDF page {page_no}): "
                "OCR checkpoint reused"
                + (" (legacy OCR text; render dedupe applied, "
                   "no re-OCR)" if _matched_fp != source_fp else "")
                + (f"; {_removed} duplicate line(s) removed"
                   if _removed else ""))
            lines = load_boxes(page_no)
            if lines is None:
                log(f"  page {page_no}: no OCR line boxes checkpoint; "
                    "re-OCR for boxes only (text checkpoint reused)")
                lines = compute_boxes(page_no, cached)
            boxes_by_page[page_no] = lines
            raw_pages.append((page_no, cached))
            continue
        log(f"page {i}/{len(pages)} (PDF page {page_no}): rendering/OCR")
        try:
            text = "" if (config.force_ocr or handwritten) else _digital_text(config, page_no)
            if text and script_letter_count_lang(text) >= 200:
                log(f"  digital text layer found "
                    f"({len(text)} chars); OCR skipped for this page")
            elif not config.ocr:
                text = UNREADABLE
            else:
                image = render_page(config.input_pdf, page_no, config.dpi)
                parts = preprocess(image, config.split_spreads,
                                   config.preprocess)
                if len(parts) > 1:
                    log("  two-page spread split into 2 pages")
                if page_no in gate_vision_texts:
                    text = gate_vision_texts[page_no]
                    log(f"  {'Surya OCR' if config.surya_ocr else 'vision OCR'}: "
                        f"{len(text)} chars (sample gate, reused)")
                elif voting:
                    from .ocr_voting import (constrained_llm_correct,
                                             page_ocr_mode,
                                             vote_engine_texts)
                    from .vision_ocr import (surya_transcribe_image,
                                             transcribe_image)
                    engine_texts = {}
                    try:
                        if page_no in (2, 3) and not handwritten:
                            from .vision_ocr import surya_transcribe_page
                            log(f"  page {page_no}: forced Surya-only "
                                "400 DPI front-matter re-OCR "
                                "(no checkpoint reuse)")
                            engine_texts["surya"] = surya_transcribe_page(
                                config.input_pdf, page_no, dpi=400)
                        else:
                            engine_texts["surya"] = "\n".join(
                                surya_transcribe_image(part) for part in parts)
                    except Exception as exc:
                        log(f"  Surya OCR page {page_no} failed ({exc}); "
                            "voting with remaining engines")
                    _mode = page_ocr_mode(engine_texts,
                                          page_no=page_no)
                    if _mode in ("contents-surya", "front-surya"):
                        # Surya lines only: do not even run Vision/
                        # Tesseract on contents/front-matter pages.
                        log(f"  page {page_no}: {_mode} -- Surya "
                            "lines only, Vision/Tesseract skipped")
                    else:
                        _vllm = LocalLLM(
                            config.llm_backend, config.vision_model,
                            config.llm_url, timeout=config.llm_timeout,
                            retries=config.llm_retries, think=False)
                        _attach_usage(_vllm, checkpoint, "vision_ocr")
                        _set_usage_unit(_vllm, "page", page_no)
                        try:
                            engine_texts["vision"] = "\n\n".join(
                                transcribe_image(_vllm, part, ocr_language,
                                                 source_kind=source_kind)
                                for part in parts)
                        except Exception as exc:
                            log(f"  Vision OCR page {page_no} failed ({exc}); "
                                "voting with remaining engines")
                        try:
                            engine_texts["tesseract"] = "\n\n".join(
                                ocr_image(part, config.ocr_langs,
                                          psm=config.scanned_ocr_psm)
                                for part in parts)
                        except Exception as exc:
                            log(f"  Tesseract page {page_no} failed ({exc})")
                    voted = vote_engine_texts(engine_texts,
                                              page_no=page_no,
                                              source_kind=source_kind,
                                              language=ocr_language)
                    text = voted["text"]
                    log(f"  weighted vote page {page_no} "
                        f"[{voted.get('mode', 'weighted')}]: "
                        f"{'+'.join(voted['engines'])} confidence "
                        f"{voted['confidence']:.0%}, dictionary "
                        f"{voted['dictionary']:.0%}, "
                        f"{len(voted['corrections'])} correction(s)"
                        + (f", {voted.get('unclear_count', 0)} unclear, "
                           f"language {voted.get('detected_language')}"
                           if handwritten else ""))
                    for c in voted["corrections"][:20]:
                        log(f"    vote correction: {c.get('from')} -> "
                            f"{c.get('to')} ({c.get('source')})")
                    if config.ocr_correction and voted.get(
                            "constrained_correction", True):
                        _cllm = LocalLLM(
                            config.llm_backend, correction_model,
                            config.llm_url, timeout=config.llm_timeout,
                            retries=1, think=False)
                        _attach_usage(_cllm, checkpoint,
                                      "ocr_correction")
                        _set_usage_unit(_cllm, "page", page_no)
                        fixed = constrained_llm_correct(
                            _cllm, text, page_no=page_no, log=log,
                            expected_only=voted.get('mode','').startswith('contents'),
                            source_kind=source_kind)
                        text = fixed["text"]
                elif config.surya_ocr:
                    from .vision_ocr import surya_transcribe_image
                    text = "\n".join(surya_transcribe_image(part)
                                         for part in parts)
                    log(f"  Surya OCR: {len(text)} chars")
                elif config.vision_model:
                    from .vision_ocr import transcribe_image
                    vision_llm = LocalLLM(
                        config.llm_backend, config.vision_model,
                        config.llm_url, timeout=config.llm_timeout,
                        retries=config.llm_retries, think=False)
                    _attach_usage(vision_llm, checkpoint, "vision_ocr")
                    _set_usage_unit(vision_llm, "page", page_no)
                    text = "\n\n".join(
                        transcribe_image(vision_llm, part, ocr_language,
                                         source_kind=source_kind)
                        for part in parts)
                    log(f"  vision OCR ({config.vision_model}): "
                        f"{len(text)} chars")
                else:
                    text = "\n\n".join(
                        ocr_image(part, config.ocr_langs,
                                  psm=config.scanned_ocr_psm)
                        for part in parts)
                    _quality = source_text_quality(text, ocr_language)
                    if (script_letter_count_lang(text) < 300
                            or _quality["verdict"] != "good"):
                        log(f"  OCR quality {_quality['verdict']} "
                            f"(garbage "
                            f"{_quality['garbage_token_ratio']:.0%}, "
                            f"{script_letter_count_lang(text)} script "
                            "letters); trying OCR fallback variants")
                        variants = [
                            ("preprocessed, psm 4", parts, 4),
                            ("raw, psm 6",
                             preprocess(image, config.split_spreads,
                                        False), 6),
                            ("raw, psm 4",
                             preprocess(image, config.split_spreads,
                                        False), 4),
                            ("whole page, psm 4",
                             preprocess(image, "never", False), 4),
                        ]
                        for label, variant_parts, psm in variants:
                            try:
                                candidate = "\n\n".join(
                                    ocr_image(part, config.ocr_langs,
                                              psm=psm)
                                    for part in variant_parts)
                            except Exception as exc:
                                log(f"    {label}: failed ({exc})")
                                continue
                            log(f"    {label}: "
                                f"{script_letter_count_lang(candidate)} "
                                "script letters, score "
                                f"{ocr_candidate_score(candidate, ocr_language):.0f}")
                            if (ocr_candidate_score(candidate,
                                                    ocr_language)
                                    > ocr_candidate_score(text,
                                                          ocr_language)):
                                text = candidate
            text = clean_ocr_text(text)
            if script_letter_count_lang(text) < 3:
                text = UNREADABLE
                log(f"  page {page_no}: no readable text; "
                    "marked unreadable, continuing")
            else:
                log(f"  raw OCR page {page_no}: {len(text)} chars, "
                    f"{script_letter_count_lang(text)} script letters")
            from .vision_ocr import dedupe_page_text_with_count
            text, _removed = dedupe_page_text_with_count(text)
            if _removed:
                log(f"  page {page_no}: {_removed} duplicate "
                    "OCR line(s) removed")
            checkpoint.write_guarded_text(
                name, text, source_fp, {"page": page_no})
            checkpoint.clear_failed(name)
        except PipelineCancelled:
            raise
        except Exception as exc:
            if ((config.vision_model or config.surya_ocr)
                    and (config.sample_mode or len(pages) <= 10)
                    and not config.scanned_allow_garbage):
                from .vision_ocr import vision_remedy
                raise RuntimeError(vision_remedy(
                    config.vision_model,
                    f"page {page_no}: {exc}")) from exc
            # Missing tel pack etc. must stop with the setup guidance,
            # not silently mark every page unreadable.
            if "language pack" in str(exc) or "tesseract not found" \
                    in str(exc):
                raise
            log(f"  FAILED page {page_no}: {exc} "
                "(marked unreadable, continuing)")
            checkpoint.mark_failed(name, "ocr", str(exc))
            text = UNREADABLE
        boxes_by_page[page_no] = compute_boxes(page_no, text)
        raw_pages.append((page_no, text))

    (config.output_dir / f"{config.output_name}.raw-ocr.txt").write_text(
        "\n\n".join(f"--- page {n} ---\n{t}" for n, t in raw_pages),
        encoding="utf-8")
    if config.ocr_only:
        log("OCR-only mode: raw OCR saved.")
        return {"ocr_only": True, "pages": len(pages),
                "conversion_mode": "telugu-text",
                "raw_ocr": str(config.output_dir
                               / f"{config.output_name}.raw-ocr.txt")}

    # Optional local-LLM correction, checkpoint per page.
    corrected_pages: list[tuple[int, str]] = []
    correction_calls = correction_reused = correction_failures = 0
    for i, (page_no, raw) in enumerate(raw_pages, 1):
        _check_cancelled(config)
        name = f"page-{page_no:04d}.corrected"
        correction_on = bool(config.ocr_correction and not voting
                             and raw.strip() != UNREADABLE)
        fp = fingerprint({
            "raw_sha256": fingerprint(raw),
            "correction": correction_on,
            "model": correction_model if correction_on else None,
            "prompt_version": PROMPT_VERSION,
            "source_language": "telugu-text",
            "scanned_ocr_language": ocr_language,
            "conversion_mode": "telugu-text",
            **({"scanned_source_kind": source_kind} if handwritten else {}),
            "ocr_text_version": OCR_TEXT_VERSION,
        })
        cached = checkpoint.read_guarded_text(name, fp) \
            if config.resume else None
        if cached is not None and config.retry_failed \
                and checkpoint.is_failed(name):
            cached = None
        if cached is not None:
            correction_reused += 1
            log(f"page {i}/{len(raw_pages)}: correction checkpoint reused")
            corrected_pages.append((page_no, cached))
            continue
        if not correction_on:
            corrected = raw
        else:
            correction_calls += 1
            log(f"page {i}/{len(raw_pages)}: OCR correction call {correction_calls} model {correction_model}")
            _set_usage_unit(llm, "page", page_no)
            correction_error = None
            try:
                corrected, correction_error = correct_ocr_page_with_status(
                    llm, raw, log=log,
                    source_language=("telugu-text" if ocr_language
                                     in {"telugu", "telugu-english"}
                                     else ocr_language))
                corrected = clean_ocr_text(corrected)
                if script_letter_count_lang(corrected) < 3:
                    corrected = raw
            except LLMUnavailableError:
                raise
            except Exception as exc:
                correction_error = str(exc)
                log(f"  correction failed for page {page_no}: {exc}; "
                    "keeping raw OCR text, continuing")
                corrected = raw
            if correction_error:
                correction_failures += 1
                log(f"  page {page_no}: OCR correction repeat-limit/"
                    f"fallback ({correction_error}); marked failed/"
                    "flagged, raw OCR kept, continuing")
                checkpoint.mark_failed(name, "ocr-correction",
                                       correction_error)
            else:
                checkpoint.clear_failed(name)
        checkpoint.write_guarded_text(
            name, corrected, fp, {"page": page_no})
        log(f"page {i}/{len(raw_pages)}: correction complete")
        corrected_pages.append((page_no, corrected))
    log(f"OCR correction summary: {correction_calls} model call(s), "
        f"{correction_reused} checkpoint(s) reused, "
        f"{correction_failures} failure(s), model {correction_model}")
    if (config.ocr_correction and correction_calls
            and correction_failures > max(2, correction_calls * 0.2)
            and not config.scanned_allow_garbage):
        raise RuntimeError(
            f"OCR correction failed on {correction_failures}/"
            f"{correction_calls} pages; stopping before typing garbage. "
            "Check Ollama/model, or tick Convert anyway explicitly.")
    from .vision_ocr import dedupe_page_text_with_count as _dedupe_count
    _deduped_corrected = []
    _total_removed = 0
    for _page_no, _text in corrected_pages:
        _clean, _removed = _dedupe_count(_text)
        _total_removed += _removed
        _deduped_corrected.append((_page_no, _clean))
    corrected_pages = _deduped_corrected
    if _total_removed:
        log(f"Duplicate OCR lines removed from stored text: "
            f"{_total_removed} (render dedupe, no re-OCR)")
    (config.output_dir / f"{config.output_name}.corrected.txt").write_text(
        "\n\n".join(f"--- page {n} ---\n{t}"
                     for n, t in corrected_pages),
        encoding="utf-8")

    # Paragraph checkpoints (one chapter per source page) so Review /
    # Search / Chat / notes work over the extracted text.  Human-review
    # edits (translation field) are applied on Resume rebuild.
    log(f"Working: preparing text pages from {len(corrected_pages)} "
        "page(s) (no model call)")
    chapters: list[Chapter] = []
    verses: list[Verse] = []
    index = 0
    _prep = _ScanHeartbeat(config, log, "text-page preparation",
                           len(corrected_pages), every=100)
    for _prep_i, (page_no, text) in enumerate(corrected_pages, 1):
        _prep.tick(_prep_i)
        chapter = Chapter(
            index=len(chapters) + 1,
            title_devanagari=f"పేజీ {page_no}",
            title_telugu=f"పేజీ {page_no}",
            title_source=f"పేజీ {page_no}",
            title_translation=f"పేజీ {page_no}",
            source_page=page_no)
        chapters.append(chapter)
        for block in split_blocks(text, ocr_language):
            index += 1
            unreadable = block["kind"] == "unreadable"
            verses.append(Verse(
                id=f"v{index:06d}", global_index=index,
                chapter_index=chapter.index, number=str(index),
                devanagari=UNREADABLE if unreadable else block["text"],
                telugu=UNREADABLE if unreadable else block["text"],
                source_text=UNREADABLE if unreadable else block["text"],
                translation="" if unreadable else block["text"],
                source_language="telugu-text",
                kind="unreadable" if unreadable else "paragraph",
                status="unreadable" if unreadable else "done",
                source_page=page_no))
    _apply_review_overrides(config, verses, log)
    # Rebuild page texts from (possibly review-edited) paragraphs,
    # preserving page order/breaks and heading separation.
    verses_by_chapter: dict[int, list[Verse]] = {}
    for _verse in verses:
        verses_by_chapter.setdefault(_verse.chapter_index,
                                     []).append(_verse)
    edited_pages: list[tuple[int, str]] = []
    for chapter, (page_no, _text) in zip(chapters, corrected_pages):
        own = verses_by_chapter.get(chapter.index, [])
        if own and all(v.is_unreadable for v in own):
            edited_pages.append((page_no, UNREADABLE))
            continue
        edited_pages.append((page_no, "\n\n".join(
            (v.translation or v.source_text) for v in own
            if not v.is_unreadable)))
    # Optional scanned features (defaults preserve prior output).
    from . import scanned_features as _sf
    detected_language = _sf.detect_language_from_pages(
        [{"page": n, "text": t} for n, t in edited_pages])
    if ocr_language == "auto":
        log(f"Auto-detected language: {detected_language}")
    removed_blank, removed_duplicates = [], []
    if config.scanned_remove_header_footer:
        _cleaned, _removed_hf = \
            _sf.strip_headers_footers_watermarks(
                [{"page": n, "text": t} for n, t in edited_pages],
                return_report=True)
        edited_pages = [(d["page_no"], d["text"]) for d in _cleaned]
        log(f"Header/footer/watermark repeated lines removed: "
            f"{_removed_hf}")
    else:
        _removed_hf = []
    if config.scanned_remove_blank:
        kept = []
        for n, t in edited_pages:
            if _sf.is_blank_page(t):
                removed_blank.append(n)
            else:
                kept.append((n, t))
        if kept:
            edited_pages = kept
        log(f"Blank pages removed: {removed_blank or 'none'}")
    _check_cancelled(config)
    log(f"Working: checking {len(edited_pages)} page(s) for "
        "duplicates (no model call)")
    duplicate_pages = _sf.find_duplicate_pages(
        [{"page": n, "text": t} for n, t in edited_pages])
    if config.scanned_remove_duplicates and duplicate_pages:
        drop = {page for d in duplicate_pages
                for page in (d.get("pages") or [])[1:]}
        drop.discard(None)
        kept = [(n, t) for n, t in edited_pages if n not in drop]
        if kept:
            removed_duplicates = sorted(drop)
            edited_pages = kept
        log(f"Duplicate pages removed: {removed_duplicates or 'none'}")
    detected_chapters = _sf.detect_chapters(
        [{"page": n, "text": t} for n, t in edited_pages])
    printed_numbers = {str(n): _sf.detect_printed_page_number(t)
                       for n, t in edited_pages}
    suggested_title = _sf.suggest_title(
        [{"page": n, "text": t} for n, t in edited_pages],
        fallback=config.book_title)
    spellcheck = (_sf.check_telugu_spelling(
        "\n".join(t for _n, t in edited_pages))[:200]
        if config.scanned_spellcheck else [])
    if spellcheck:
        log(f"Telugu spell-check flagged {len(spellcheck)} word(s) "
            "(report only; text unchanged)")
    checkpoint.write_json(
        {"chapters": [c.to_dict() for c in chapters],
         "verses": [v.to_dict() for v in verses]},
        "segmentation.json")
    _write_scan = _ScanHeartbeat(config, log, "paragraph checkpoints",
                                 len(verses), every=500)
    for _write_i, verse in enumerate(verses, 1):
        checkpoint.write_json(verse.to_dict(), "verses",
                              f"{verse.id}.json")
        _write_scan.tick(_write_i)
    log(f"Segmentation: {len(chapters)} page(s), {len(verses)} "
        "paragraph(s)/heading(s)")

    # Outputs: the searchable PDF (same look as original scan,
    # compressed smaller, line-positioned invisible text) is ALWAYS
    # generated as the secondary download; the fresh typed PDF
    # (clean typed pages) is primary.  TXT is on by
    # default; Word/EPUB/plain-text PDF/page images are opt-in only
    # (plain-text PDF reflows text and loses the original look, so it
    # is never a default).  Unselected outputs from earlier runs are
    # removed so Downloads never shows confusing stale files.
    out = config.output_dir
    name = config.output_name
    txt_path = out / f"{name}.txt"
    docx_path = out / f"{name}.docx"
    plain_pdf_path = out / f"{name}-plain-text.pdf"
    typed_pdf_path = out / f"{name}-fresh-typed.pdf"
    epub_path = out / f"{name}.epub"
    images_zip_path = out / f"{name}-page-images.zip"
    markdown_path = out / f"{name}.md"
    html_path = out / f"{name}.html"
    audio_zip_path = out / f"{name}-audio.zip"
    chapters_zip_path = out / f"{name}-chapters.zip"
    # Legacy secondary plain PDF name from older builds: always stale.
    legacy_plain = out / f"{name}.pdf"
    if legacy_plain.exists():
        legacy_plain.unlink()
    for key, path in (("txt", txt_path), ("typed_pdf", typed_pdf_path),
                      ("docx", docx_path),
                      ("plain_pdf", plain_pdf_path),
                      ("epub", epub_path),
                      ("page_images", images_zip_path),
                      ("markdown", markdown_path), ("html", html_path),
                      ("audio", audio_zip_path),
                      ("chapters", chapters_zip_path)):
        if key not in outputs and path.exists():
            path.unlink()
    output_errors: dict[str, str] = {}
    if "txt" in outputs:
        txt_path.write_text(plain_text(edited_pages, ocr_language),
                            encoding="utf-8")
        log(f"Plain text written: {txt_path}")
    if "docx" in outputs or "plain_pdf" in outputs:
        # Plain-text PDF is DOCX-first (LibreOffice) for correct
        # Telugu shaping; when Word itself was not selected the DOCX
        # is a temporary intermediate and is removed afterwards.
        docx_target = (docx_path if "docx" in outputs
                       else out / f".{name}.plain.tmp.docx")
        try:
            build_text_docx(edited_pages, docx_target,
                            config.book_title,
                            subtitle=config.subtitle or "",
                            source_note=config.source_note or "",
                            telugu_font=config.telugu_font,
                            language=ocr_language)
            if "docx" in outputs:
                log(f"Word document written: {docx_path}")
            if "plain_pdf" in outputs:
                convert_docx_to_pdf(docx_target, plain_pdf_path,
                                    config.telugu_font)
                log(f"Plain-text PDF written (optional, reflowed "
                    f"text): {plain_pdf_path}")
        except Exception as exc:
            output_errors["docx/plain_pdf"] = str(exc)
            log(f"Optional Word/plain-text PDF failed ({exc}); "
                "searchable PDF is unaffected")
            for path in (docx_path, plain_pdf_path):
                if path.exists():
                    path.unlink()
        finally:
            if "docx" not in outputs and docx_target.exists():
                docx_target.unlink()
    if "epub" in outputs:
        try:
            from .epub_book import write_epub
            epub_lang = {"telugu": "te", "telugu-english": "te",
                         "english": "en", "hindi": "hi",
                         "sanskrit": "sa", "auto": "te"}.get(
                             ocr_language, "te")
            write_epub(chapters, verses, epub_path,
                       title=config.book_title,
                       subtitle=config.subtitle or "",
                       source_note=config.source_note or "",
                       source_language="english", language=epub_lang)
            log(f"EPUB written: {epub_path}")
        except Exception as exc:
            output_errors["epub"] = str(exc)
            log(f"Optional EPUB failed ({exc}); searchable PDF is "
                "unaffected")
            if epub_path.exists():
                epub_path.unlink()
    if "page_images" in outputs:
        try:
            import io as _io
            import zipfile as _zipfile
            with _zipfile.ZipFile(images_zip_path, "w",
                                  _zipfile.ZIP_DEFLATED) as zf:
                for page_no, _text in edited_pages:
                    image = render_page(config.input_pdf, page_no,
                                        config.dpi).convert("RGB")
                    buf = _io.BytesIO()
                    image.save(buf, format="JPEG", quality=85)
                    zf.writestr(f"page-{page_no:04d}.jpg",
                                buf.getvalue())
            log(f"Page images ZIP written: {images_zip_path}")
        except Exception as exc:
            output_errors["page_images"] = str(exc)
            log(f"Optional page images failed ({exc}); searchable "
                "PDF is unaffected")
            if images_zip_path.exists():
                images_zip_path.unlink()
    if "markdown" in outputs:
        try:
            markdown_path.write_text(_sf.pages_to_markdown(
                [{"page": n, "text": t} for n, t in edited_pages],
                title=config.book_title),
                encoding="utf-8")
            log(f"Markdown written: {markdown_path}")
        except Exception as exc:
            output_errors["markdown"] = str(exc)
    if "html" in outputs:
        try:
            html_path.write_text(_sf.pages_to_html(
                [{"page": n, "text": t} for n, t in edited_pages],
                title=config.book_title), encoding="utf-8")
            log(f"HTML written: {html_path}")
        except Exception as exc:
            output_errors["html"] = str(exc)
    if "chapters" in outputs:
        try:
            import zipfile as _zf
            parts = _sf.detect_chapters(
                [{"page": n, "text": t} for n, t in edited_pages])
            with _zf.ZipFile(chapters_zip_path, "w",
                             _zf.ZIP_DEFLATED) as zf:
                for i, part in enumerate(parts, 1):
                    title = part.get("title") or f"Chapter {i}"
                    zf.writestr(
                        f"{i:02d}-{_sf.safe_filename(title)}.txt",
                        part.get("text") or "")
            log(f"Chapter-wise ZIP written: {chapters_zip_path} "
                f"({len(parts)} part(s))")
        except Exception as exc:
            output_errors["chapters"] = str(exc)
            log(f"Optional chapter ZIP failed ({exc})")
    if "audio" in outputs:
        try:
            import zipfile as _zf
            from .audio import synthesize_chapter, tts_status
            status = tts_status()
            if not status.get("available"):
                raise RuntimeError(status.get("detail") or
                                   "No local Telugu TTS voice available")
            audio_dir = out / "audio"
            audio_dir.mkdir(exist_ok=True)
            parts = _sf.detect_chapters(
                [{"page": n, "text": t} for n, t in edited_pages])
            with _zf.ZipFile(audio_zip_path, "w",
                             _zf.ZIP_DEFLATED) as zf:
                for i, part in enumerate(parts, 1):
                    wav = audio_dir / f"scanned-chapter-{i:02d}.wav"
                    synthesize_chapter(part.get("text") or "", wav)
                    zf.write(wav, wav.name)
            log(f"Audio narration ZIP written: {audio_zip_path}")
        except Exception as exc:
            output_errors["audio"] = str(exc)
            log(f"Optional audio failed ({exc}); searchable PDF "
                "is unaffected")
            if audio_zip_path.exists():
                audio_zip_path.unlink()
    overlay_path = out / f"{name}-searchable-scan.pdf"
    overlay_note = ""
    searchable_stats = {}
    input_size = (config.input_pdf.stat().st_size
                  if config.input_pdf and config.input_pdf.is_file()
                  else None)
    # Aim smaller than the processed share of the source (the whole
    # source for a full conversion).
    target_bytes = (int(input_size * len(pages) / total_pages)
                    if input_size and total_pages else None)
    _check_cancelled(config)
    log(f"Working: building searchable Text PDF from "
        f"{len(edited_pages)} page(s) (no model call)")
    try:
        searchable_stats = build_searchable_pdf(
            config.input_pdf,
            [{"page_no": n, "text": t,
              "lines": boxes_by_page.get(n) or []}
             for n, t in edited_pages],
            overlay_path, quality=config.scanned_pdf_quality,
            target_bytes=target_bytes, log=log,
            cleanup=config.scanned_cleanup,
            crop_margins=config.scanned_crop_margins,
            deskew=config.scanned_deskew,
            progress=lambda done, total: (
                _check_cancelled(config),
                log(f"Working: searchable Text PDF page "
                    f"{done}/{total} (no model call)")
                if done % 25 == 0 or done == total else None))
        if config.scanned_bookmarks and detected_chapters:
            try:
                from .scanned_tools import add_outline
                page_index = {n: i + 1 for i, (n, _t)
                              in enumerate(edited_pages)}
                outline = [(1, c.get("title") or "Chapter",
                            page_index.get(c.get("start_page"), 1))
                           for c in detected_chapters if c.get("title")]
                _tmp_outline = overlay_path.with_suffix(".outline.pdf")
                add_outline(overlay_path, _tmp_outline, outline)
                _tmp_outline.replace(overlay_path)
                log(f"PDF bookmarks/outline added: {len(outline)}")
            except Exception as exc:
                log(f"PDF outline failed ({exc}); searchable PDF kept")
        if config.scanned_rename_by_title and suggested_title:
            renamed = out / (_sf.safe_filename(suggested_title)
                             + "-searchable-scan.pdf")
            if renamed != overlay_path:
                renamed.write_bytes(overlay_path.read_bytes())
                overlay_path = renamed
                log(f"Searchable PDF renamed by title: {overlay_path.name}")
        log(f"Searchable PDF written: {overlay_path} (same look as "
            "original scan, compressed; text selectable/copyable "
            "in reading order)")
    except PipelineCancelled:
        raise
    except Exception as exc:
        overlay_path = None
        overlay_note = (
            f"Searchable PDF could not be built ({exc}). "
            "Resume this job to regenerate the searchable PDF; "
            "finished OCR checkpoints are reused.")
        log(f"ERROR: {overlay_note}")
    typed_stats = {}
    typed_error = ""
    if "typed_pdf" in outputs:
        # Same page count as selected source pages, even if blank/
        # duplicate removal changed edited_pages for other outputs.
        edited_map = dict(edited_pages)
        _check_cancelled(config)
        log(f"Working: building fresh typed PDF (clean typed text, "
            f"benchmark A4 serif layout + preserved images) "
            f"from {len(pages)} page(s) (no model call)")
        try:
            typed_stats = build_typed_pdf(
                config.input_pdf,
                [{"page_no": n,
                  "text": edited_map.get(n, UNREADABLE),
                  "lines": boxes_by_page.get(n) or []}
                 for n in pages],
                typed_pdf_path, title=config.book_title,
                chapters=detected_chapters,
                printed_numbers=printed_numbers, log=log,
                source_kind=source_kind,
                progress=lambda done, total: (
                    _check_cancelled(config),
                    log(f"Working: fresh typed PDF page {done}/{total} "
                        "(no model call)")
                    if done % 25 == 0 or done == total else None))
            if not typed_stats.get("page_count_matches"):
                typed_error = ("Fresh typed PDF page count does not "
                               "match selected source pages")
                log(f"ERROR: {typed_error}")
            else:
                log(f"Fresh typed PDF written: {typed_pdf_path} "
                    f"({typed_stats.get('pages')} pages, same count/"
                    "A4 pages, newly typeset benchmark layout, "
                    "clickable index/bookmarks, preserved images)")
        except PipelineCancelled:
            raise
        except Exception as exc:
            typed_error = (f"Fresh typed PDF could not be built "
                           f"({exc}). Resume this job to regenerate "
                           "it; finished OCR checkpoints are reused.")
            output_errors["typed_pdf"] = str(exc)
            log(f"ERROR: {typed_error}")
            if typed_pdf_path.exists():
                typed_pdf_path.unlink()
    unreadable_pages = sum(
        1 for _n, t in edited_pages if t.strip() == UNREADABLE)
    def _bytes(path):
        return path.stat().st_size if path and Path(path).is_file() else None
    input_bytes = _bytes(config.input_pdf)
    searchable_bytes = _bytes(overlay_path)
    # Compare against the processed share of the source, not the
    # whole book: a 5-page sample is not "98% smaller" in any
    # useful sense.
    comparison_bytes = target_bytes or input_bytes
    saved_bytes = (comparison_bytes - searchable_bytes
                   if comparison_bytes is not None
                   and searchable_bytes is not None else None)
    reduction = (round(saved_bytes / comparison_bytes * 100, 1)
                 if saved_bytes is not None and comparison_bytes
                 else None)
    def _fmt_size(n):
        return (f"{n / 1e6:.1f} MB" if n and n >= 1_000_000
                else f"{round((n or 0) / 1024)} KB")
    if input_bytes is not None and searchable_bytes is not None:
        change = (f"{reduction}% smaller" if reduction and reduction > 0
                  else f"{abs(reduction)}% larger"
                  if reduction and reduction < 0 else "same size")
        partial = (f" for {len(pages)}/{total_pages} pages; "
                   f"scanned share ~{_fmt_size(comparison_bytes)}"
                   if len(pages) < total_pages else "")
        log(f"File size: scanned PDF {_fmt_size(input_bytes)} -> "
            f"searchable PDF (same look) {_fmt_size(searchable_bytes)} "
            f"({change}{partial}); Telugu text is selectable/copyable "
            "in reading order")
    report = {
        "build": APP_BUILD,
        "title": config.book_title,
        "source_language": ocr_language,
        "conversion_mode": "telugu-text",
        "source_type": "pdf",
        "pages_processed": pages,
        "processed_page_count": len(pages),
        "total_pages": total_pages,
        "comparison_input_bytes": comparison_bytes,
        "chapters": len(chapters),
        "verses_found": len(verses),
        "paragraphs_found": len(verses),
        "segments_found": len(verses),
        "unreadable_verses": sum(1 for v in verses if v.is_unreadable),
        "unreadable_pages": unreadable_pages,
        "failed_verses": 0,
        "quality_flagged_verses": 0,
        "images_generated_or_reused": 0,
        "images_regenerated": 0,
        "images_skipped": 0,
        "ocr_langs": config.ocr_langs,
        "scanned_ocr_language": ocr_language,
        "scanned_source_kind": source_kind,
        "unclear_markers": sum(
            t.count("[unclear") for _, t in edited_pages),
        "scanned_outputs": list(outputs),
        "detected_language": detected_language,
        "detected_chapters": detected_chapters,
        "printed_page_numbers": printed_numbers,
        "suggested_title": suggested_title,
        "spellcheck": spellcheck,
        "duplicate_pages": duplicate_pages,
        "removed_blank_pages": removed_blank,
        "removed_duplicate_pages": removed_duplicates,
        "removed_header_footer": _removed_hf,
        "vision_model": config.vision_model,
        "markdown": str(markdown_path) if "markdown" in outputs
                    and markdown_path.is_file() else "",
        "html": str(html_path) if "html" in outputs
                and html_path.is_file() else "",
        "audio_zip": str(audio_zip_path) if "audio" in outputs
                     and audio_zip_path.is_file() else "",
        "chapters_zip": str(chapters_zip_path)
                        if "chapters" in outputs
                        and chapters_zip_path.is_file() else "",
        "output_errors": output_errors,
        "preview_text": (edited_pages[0][1][:600]
                         if edited_pages else ""),
        "page_status": [
            {"page": n,
             "status": ("unreadable" if t.strip() == UNREADABLE
                        else "done"),
             "chars": len(t),
             "printed_page_number": printed_numbers.get(str(n)),
             "mean_confidence": (
                 round(sum(c for c in (
                     line.get("confidence")
                     for line in boxes_by_page.get(n) or [])
                     if c is not None) / max(1, sum(
                     1 for line in boxes_by_page.get(n) or []
                     if line.get("confidence") is not None)), 1)
                 if any(line.get("confidence") is not None
                        for line in boxes_by_page.get(n) or [])
                 else None),
             "low_confidence_lines": sum(
                 1 for line in boxes_by_page.get(n) or []
                 if line.get("confidence") is not None
                 and line["confidence"] < 60)}
            for n, t in edited_pages],
        "ocr_correction": bool(config.ocr_correction),
        "ocr_sample_gate": ({k: v for k, v in ocr_sample.items() if k != "vision_texts"} if ocr_sample else None),
        "correction_calls": correction_calls,
        "correction_reused": correction_reused,
        "correction_failures": correction_failures,
        "correction_model": correction_model if config.ocr_correction else "",
        "docx": str(docx_path) if "docx" in outputs
                and docx_path.is_file() else "",
        "plain_pdf": str(plain_pdf_path) if "plain_pdf" in outputs
                     and plain_pdf_path.is_file() else "",
        "typed_pdf": str(typed_pdf_path) if "typed_pdf" in outputs
                     and typed_pdf_path.is_file() else "",
        "typed_pdf_bytes": _bytes(typed_pdf_path)
                           if "typed_pdf" in outputs else None,
        "typed_pdf_build": typed_stats,
        "typed_pdf_error": typed_error,
        "typed_pdf_page_count_matches": bool(
            typed_stats.get("page_count_matches")),
        "epub": str(epub_path) if "epub" in outputs
                and epub_path.is_file() else "",
        "page_images_zip": str(images_zip_path)
                           if "page_images" in outputs
                           and images_zip_path.is_file() else "",
        "pdf": str(overlay_path) if overlay_path else "",
        "txt": str(txt_path) if "txt" in outputs else "",
        "searchable_scan_pdf": str(overlay_path) if overlay_path else "",
        "input_pdf_bytes": input_bytes,
        "text_pdf_bytes": _bytes(plain_pdf_path)
                          if "plain_pdf" in outputs else None,
        "docx_bytes": _bytes(docx_path) if "docx" in outputs else None,
        "epub_bytes": _bytes(epub_path) if "epub" in outputs else None,
        "page_images_bytes": _bytes(images_zip_path)
                             if "page_images" in outputs else None,
        "txt_bytes": _bytes(txt_path) if "txt" in outputs else None,
        "searchable_scan_pdf_bytes": searchable_bytes,
        "searchable_pdf_bytes": searchable_bytes,
        "searchable_size_reduction_percent": reduction,
        "searchable_error": overlay_note,
        "scanned_pdf_quality": config.scanned_pdf_quality,
        "searchable_build": searchable_stats,
        "saved_bytes": saved_bytes,
        "size_reduction_percent": reduction,
        "checkpoint": str(checkpoint.root),
        "failures": checkpoint.failures(),
        "token_usage": _usage_snapshot(checkpoint),
        "note": ("Plain Telugu OCR conversion (draft): OCR errors "
                 "depend on scan quality; verify against the source "
                 "before publication. No translation was generated."
                 + (" " + overlay_note if overlay_note else "")),
    }
    checkpoint.write_json(report, "run_report.json")
    (config.output_dir / f"{config.output_name}.report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8")
    log(f"Done: {len(verses)} paragraphs, "
        f"{report['unreadable_verses']} unreadable, 0 failed, "
        "0 images. Sample-first gate: approve this sample before a "
        "full-book run.")
    return report



def run_pipeline(config: Config, llm=None, image_generator=None,
                 progress_callback=None) -> dict:
    config.validate()
    if config.is_telugu_text and (config.bhavam_only
                                  or config.images_only):
        raise ValueError(
            "Telugu scanned PDF -> Text PDF has no bhavam/images to "
            "regenerate; Resume the job to rebuild the text PDF.")
    if config.bhavam_only:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        log = RunLog(config.output_dir / "run.log", progress_callback)
        log(BUILD_LOG_LINE)
        checkpoint = CheckpointStore(
            config.output_dir / f".checkpoint-{config.output_name}",
            resume=True, log=log)
        _start_token_tracking(config, checkpoint, log)
        _run_status = "done"
        try:
            return _run_bhavam_only(config, checkpoint, log, llm)
        except PipelineCancelled as exc:
            _run_status = "interrupted"
            log(str(exc))
            raise
        except Exception:
            _run_status = "failed"
            raise
        finally:
            _finish_token_tracking(checkpoint, _run_status)
            log.close()
    if config.images_only:
        # Already-processed book: source file/website is not needed and
        # checkpoints are always resumed (never archived).
        config.output_dir.mkdir(parents=True, exist_ok=True)
        log = RunLog(config.output_dir / "run.log", progress_callback)
        log(BUILD_LOG_LINE)
        checkpoint = CheckpointStore(
            config.output_dir / f".checkpoint-{config.output_name}",
            resume=True, log=log)
        _start_token_tracking(config, checkpoint, log)
        _run_status = "done"
        try:
            return _run_images_only(
                config, checkpoint, log, llm, image_generator)
        except PipelineCancelled as exc:
            _run_status = "interrupted"
            log(str(exc))
            raise
        except Exception:
            _run_status = "failed"
            raise
        finally:
            _finish_token_tracking(checkpoint, _run_status)
            log.close()
    if config.is_youtube:
        if not config.youtube_url:
            raise ValueError("Paste a YouTube video or playlist URL first.")
    elif config.is_website:
        if config.input_website and not config.input_website.exists() \
                and not config.website_url:
            raise FileNotFoundError(
                f"Website extraction not found: {config.input_website}")
    elif not config.input_pdf or not config.input_pdf.exists():
        raise FileNotFoundError(f"Input PDF not found: {config.input_pdf}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(config.output_dir / "run.log", progress_callback)
    log(BUILD_LOG_LINE)
    checkpoint = CheckpointStore(
        config.output_dir / f".checkpoint-{config.output_name}",
        resume=config.resume,
        log=log,
    )
    _start_token_tracking(config, checkpoint, log)
    _run_status = "done"
    try:
        if config.is_telugu_text:
            return _run_telugu_text(config, checkpoint, log, llm)
        return _run(config, checkpoint, log, llm, image_generator)
    except (PipelineCancelled, YouTubeCancelled) as exc:
        _run_status = "interrupted"
        log(str(exc))
        raise
    except KeyboardInterrupt:
        _run_status = "interrupted"
        log("Interrupted. Completed pages/verses/images are checkpointed; "
            "re-run the same command to resume from where it stopped.")
        raise
    except LLMUnavailableError as exc:
        _run_status = "interrupted"
        log(f"Stopped because the local LLM is unavailable: {exc} "
            "Completed pages/verses/images are checkpointed and unfinished "
            "work was not marked failed; restart Ollama, then Resume.")
        raise
    except Exception:
        _run_status = "failed"
        raise
    finally:
        _finish_token_tracking(checkpoint, _run_status)
        log.close()


def _load_website(config, log) -> dict:
    """Extracted website blocks: reuse the saved extraction on Resume,
    fetch (SSRF-guarded) only when it is missing or unusable.

    Multi-chapter crawl (config.website_crawl): same-site chapter links
    are crawled into one book; per-chapter blocks are checkpointed in
    website.json so Resume refetches only missing/failed chapters.
    A 0-block checkpoint is invalidated and refetched on Resume.
    """
    saved = None
    if config.input_website and config.input_website.exists():
        try:
            saved = json.loads(
                config.input_website.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = None
    usable = bool(saved and saved.get("blocks")
                  and str(saved.get("text") or "").strip())
    crawl = bool(getattr(config, "website_crawl", False))
    if usable and not (crawl and saved.get("crawl_failures")):
        log(f"Website extraction checkpoint reused: "
            f"{saved.get('title')!r} "
            f"({len(saved.get('blocks', []))} block(s))")
        return saved
    if not config.website_url:
        if saved is not None and not crawl:
            return saved
        raise FileNotFoundError(
            f"Website extraction not found: {config.input_website}")
    if crawl:
        log(f"Crawling website chapters from: {config.website_url} "
            f"(max {config.website_max_chapters} chapters, same site)")
        cache = (saved or {}).get("crawl_cache") or None
        known = (saved or {}).get("crawl_discovered") or None
        def _crawl_progress(event):
            kind = event.get("kind") or event.get("type") or ""
            if kind in {"chapter", "cached", "failure"}:
                log(f"Website chapter {event.get('index')}/"
                    f"{event.get('total')}: {event.get('title') or ''} "
                    f"[{kind}]")
            return True
        result = crawl_website_chapters(
            config.website_url,
            max_chapters=config.website_max_chapters,
            cache=cache, known_chapters=known,
            progress_callback=_crawl_progress)
        data = crawl_result_to_website_data(result)
        data["crawl_cache"] = result.get("chapters") or []
        data["crawl_discovered"] = result.get("discovered") or []
        data["crawl_failures"] = result.get("failures") or []
        data["crawl_warnings"] = result.get("warnings") or []
        for failure in data["crawl_failures"]:
            log(f"Website chapter failed (kept as gap, Resume retries): "
                f"{failure.get('title') or failure.get('url')}: "
                f"{failure.get('error')}")
        log(f"Website crawl: {len(data['crawl_cache'])} chapter(s), "
            f"{len(data['blocks'])} readable block(s), "
            f"{len(data['crawl_failures'])} failed chapter(s)")
    else:
        if saved is not None and config.input_website and \
                config.input_website.exists():
            log("Website extraction checkpoint has 0 readable block(s); "
                "invalidating it and fetching the page again")
        log(f"Fetching website: {config.website_url}")
        fetched = fetch_website(config.website_url)
        data = extract_readable(fetched["html"], fetched["final_url"])
        data.update({"url": fetched["url"],
                     "final_url": fetched["final_url"]})
        log(f"Website fetched: {data['title']!r}, "
            f"{len(data['blocks'])} readable block(s), "
            f"{len(data['text'])} chars")
    if config.input_website:
        config.input_website.parent.mkdir(parents=True, exist_ok=True)
        config.input_website.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return data


def _load_youtube(config, checkpoint, log) -> dict:
    """Fetch/transcribe the pasted YouTube URL into a transcript record.

    Audio download and per-chunk transcripts live under the job
    checkpoint, so Resume reuses them. Injectable client/transcriber
    config hooks exist for tests only.
    """
    _check_cancelled(config)
    return load_youtube_book(
        config.youtube_url, checkpoint.path("youtube"),
        source_language=config.source_language,
        use_captions=config.youtube_use_captions,
        transcription_engine=config.youtube_transcription_engine,
        transcription_model=config.youtube_transcription_model,
        max_videos=config.youtube_max_videos,
        sample_mode=config.sample_mode,
        sample_minutes=config.youtube_sample_minutes,
        log=log, cancel_event=config.cancel_event,
        client=getattr(config, "youtube_client", None),
        transcriber=getattr(config, "youtube_transcriber", None),
        status=getattr(config, "youtube_setup_status", None),
        ffmpeg=getattr(config, "youtube_ffmpeg", None),
        runner=getattr(config, "youtube_ffmpeg_runner", None))


def _run(config, checkpoint, log, llm, image_generator) -> dict:
    youtube = _load_youtube(config, checkpoint, log) \
        if config.is_youtube else None
    website = _load_website(config, log) if config.is_website else None
    if youtube is not None:
        total_pages = 1
        pages = [1]
        youtube_title = clean_youtube_title(youtube.get("title") or "")
        if not config.title or "skip navigation" in \
                config.title.lower() or "avatar image" in \
                config.title.lower():
            if config.title and youtube_title:
                log(f"YouTube title cleaned: {config.title!r} -> "
                    f"{youtube_title!r} (metadata title)")
            config.title = youtube_title or config.title
        else:
            config.title = clean_youtube_title(
                config.title, youtube_title)
        note = youtube.get("source_note") or ""
        if note and note not in (config.source_note or ""):
            config.source_note = (
                f"{config.source_note} " if config.source_note else ""
            ) + note
        if config.source_language == "auto":
            detected = str(youtube.get("detected_language")
                           or "english").strip().lower()
            # Never let a stored Whisper code (ta) become the book's
            # source language: normalise codes to names, and let an
            # explicit title/metadata hint override it on every Resume.
            code_names = {"te": "telugu", "ta": "tamil", "hi": "hindi",
                          "en": "english", "sa": "sanskrit",
                          "kn": "kannada", "ml": "malayalam"}
            detected = code_names.get(detected, detected)
            hint = str(youtube.get("language_hint") or "").strip().lower()
            if hint:
                if detected != hint:
                    log(f"YouTube language re-evaluated: stored/detected "
                        f"{detected} overridden by title/metadata hint "
                        f"{hint} (transcript script: "
                        f"{youtube.get('transcript_script') or 'unknown'})")
                detected = hint
            config.source_language = detected
            log(f"Source language auto-detected: {config.source_language} "
                "(re-evaluated from title/metadata hint + transcript "
                "script on every Resume)")
        log(f"Input: YouTube {config.youtube_url} "
            f"({youtube.get('title')!r}); chapters = YouTube chapters/"
            "time sections, paragraphs = transcript paragraphs"
            + (f"; sample mode first {config.youtube_sample_minutes} "
               "minute(s)" if config.sample_mode else ""))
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
    elif youtube is not None:
        pass
    else:
        total_pages = pdf_page_count(config.input_pdf)
        pages = parse_page_range(config.pages, total_pages)
        log(f"Input: {config.input_pdf} ({total_pages} pages); processing pages {pages[0]}-{pages[-1]}"
            if len(pages) > 1 else f"Input: {config.input_pdf}; processing page {pages[0]}")

    log(f"Source language: {config.source_language}"
        + (" (paragraph-wise Telugu translation)" if config.is_prose
           else " (Telugu-script Sanskrit verse mode)"
           if config.is_telugu else " (verse mode)"))
    log(f"Job options: build {APP_BUILD}; pages "
        f"{pages[0]}-{pages[-1]} of {total_pages}; source "
        f"{config.source_language}; OCR languages {config.ocr_langs}; "
        f"DPI {config.dpi}; split spreads {config.split_spreads}; "
        f"preprocessing {'on' if config.preprocess else 'off'} "
        f"(v{PREPROCESS_VERSION}); Force OCR "
        f"{'ON' if config.force_ocr else 'off'}; Archive OCR "
        f"{getattr(config, 'archive_ocr_mode', 'auto')}"
        f"{' (' + str(getattr(config, 'archive_text_url', '')) + ')' if getattr(config, 'archive_text_url', None) else ' (no Archive text URL)'}; "
        f"model {config.llm_model}; correction model "
        f"{config.correction_model or config.llm_model}; workers "
        f"{config.effective_workers}"
        + (f"; SAMPLE pages {pages[0]}-{pages[-1]}"
           + (f" ({config.sample_reason})"
              if getattr(config, "sample_reason", "") else
              " (explicit Pages)")
           if getattr(config, "sample_mode", False) else ""))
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
    _attach_usage(llm, checkpoint, "generation")
    if quality_llm is not None and quality_llm is not llm:
        _attach_usage(quality_llm, checkpoint, "quality_rerun")
    if correction_llm is not None and correction_llm is not llm:
        _attach_usage(correction_llm, checkpoint, "correction")
    if review_llm is not None and review_llm is not llm:
        _attach_usage(review_llm, checkpoint, "review")
    if config.effective_workers != config.workers:
        log(f"Worker safeguard: using {config.effective_workers} effective "
            f"workers instead of requested {config.workers}; real-book "
            "prompts made Ollama return HTTP 500 at 16/64 workers. Set "
            "OLLAMA_NUM_PARALLEL=8.")
    previous_models = (
        [m for m in config.previous_llm_models if m and m != config.llm_model]
        if config.keep_completed_on_model_change else [])

    archive_used_pages: list[int] = []
    if website is not None or youtube is not None:
        # Clean digital text / local transcript: no OCR and no LLM page
        # correction. Raw/corrected files still written so downloads/
        # chat/review behave exactly like a PDF job.
        extracted = (youtube or website).get("text", "")
        if not extracted.strip():
            raise ValueError(
                "No readable text found on that web page. It may need "
                "JavaScript/login, or the URL may not be an article page."
                if website is not None else
                "No speech transcript was produced from that YouTube "
                "video. It may be silent/music-only; try Source "
                "language Auto or a larger transcription model.")
        raw_pages = [(1, extracted)]
        (config.output_dir / f"{config.output_name}.raw-ocr.txt").write_text(
            extracted, encoding="utf-8")
        (config.output_dir / f"{config.output_name}.extracted.txt").write_text(
            extracted, encoding="utf-8")
        if config.ocr_only:
            log("OCR-only mode: extracted text saved.")
            return {"ocr_only": True, "pages": 1,
                    "raw_ocr": str(config.output_dir
                                   / f"{config.output_name}.raw-ocr.txt")}
        corrected_by_index = {1: extracted}
        log("YouTube transcript preserved with timestamps; OCR skipped"
            if youtube is not None else
            "Website text preserved exactly; OCR/correction skipped")
        if youtube is not None:
            (config.output_dir / "youtube-transcript.txt").write_text(
                extracted, encoding="utf-8")
            (config.output_dir / "youtube-metadata.json").write_text(
                json.dumps({
                    "title": youtube.get("title"),
                    "kind": youtube.get("kind"),
                    "source_note": youtube.get("source_note"),
                    "detected_language": youtube.get("detected_language"),
                    "transcript_source": youtube.get("transcript_source"),
                    "failures": youtube.get("failures") or [],
                    "videos": [
                        {**(v.get("metadata") or {}),
                         "transcript_source": v.get("transcript_source"),
                         "language": v.get("language"),
                         "segments": len(v.get("segments") or []),
                         "error": v.get("error", "")}
                        for v in youtube.get("videos") or []],
                }, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        # ---- Stage 1+2: render / digital text / OCR, checkpoint per page ----
        input_hash = sha256_file(config.input_pdf)
        # Fetch Archive OCR first: its availability/text is part of the
        # OCR fingerprint.  The .6 bug was that a run whose Archive
        # fetch failed wrote local-only checkpoints under the same
        # fingerprint as a cross-checked run, so Resume reused them
        # forever and the cross-check never happened.
        archive_pages, archive_state = _fetch_archive_ocr_pages(
            config, checkpoint, log, total_pages)
        _archive_mode = getattr(config, "archive_ocr_mode", "auto")
        _archive_url = getattr(config, "archive_text_url", None)

        def source_fp_for(page_no):
            """Per-page OCR fingerprint: every setting that can change
            the raw text.  The selected page *range* is deliberately
            not included, so Process-more-pages reuses finished pages;
            changing DPI, OCR languages, split mode, preprocessing,
            Force OCR, source language, Archive mode/URL, Archive
            availability or the Archive text itself redoes OCR."""
            archive_text = (archive_pages[page_no - 1]
                            if archive_pages
                            and 1 <= page_no <= len(archive_pages) else None)
            return fingerprint({
                "input_sha256": input_hash, "page": page_no,
                "dpi": config.dpi, "ocr": config.ocr,
                "force_ocr": config.force_ocr,
                "vision_model": config.vision_model,
                "ocr_langs": config.ocr_langs,
                "preprocess": config.preprocess,
                "split": config.split_spreads,
                "preprocess_version": PREPROCESS_VERSION,
                "source_language": config.source_language,
                "archive_ocr_mode": _archive_mode,
                "archive_text_url": _archive_url,
                "archive_state": archive_state,
                "archive_text_sha256": (fingerprint(archive_text)
                                        if archive_text is not None
                                        else None),
                "ocr_fp_version": 3,
            })

        # Legacy (.6 and earlier) global fingerprint, accepted only
        # when Archive OCR is not usable now: then the legacy result
        # is the same local-only OCR this run would produce, and its
        # fingerprint already proves DPI/languages/split/preprocess
        # version are unchanged.  When Archive text IS available now,
        # legacy checkpoints are ignored so pages re-OCR with the
        # cross-check instead of reusing local-only text.
        _legacy_fp_data = {
            "input_sha256": input_hash, "pages": pages, "dpi": config.dpi,
            "ocr": config.ocr, "force_ocr": config.force_ocr,
            "vision_model": config.vision_model,
            "ocr_langs": config.ocr_langs,
            "preprocess": config.preprocess, "split": config.split_spreads,
            "preprocess_version": PREPROCESS_VERSION,
            "archive_ocr_mode": _archive_mode,
            "archive_text_url": _archive_url,
        }
        if config.source_language != "sanskrit":
            _legacy_fp_data["source_language"] = config.source_language
        legacy_source_fp = fingerprint(_legacy_fp_data)
        source_fp_by_page: dict[int, str] = {}
        raw_pages: list[tuple[int, str]] = []
        for i, page_no in enumerate(pages, 1):
            _check_cancelled(config)
            name = f"page-{page_no:04d}.raw"
            source_fp = source_fp_for(page_no)
            source_fp_by_page[page_no] = source_fp
            _candidates = [source_fp]
            if archive_state != "available":
                _candidates.append(legacy_source_fp)
            cached, _matched = checkpoint.read_guarded_text_any(
                name, _candidates) if config.resume else (None, None)
            if cached is not None and not (config.retry_failed and checkpoint.is_failed(name)):
                log(f"page {i}/{len(pages)} (PDF page {page_no}): OCR checkpoint reused"
                    + (" (legacy fingerprint; Archive OCR not usable "
                       "this run)" if _matched == legacy_source_fp
                       else ""))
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
                        from .vision_ocr import transcribe_image
                        vision_llm = LocalLLM(
                            config.llm_backend, config.vision_model,
                            config.llm_url, timeout=config.llm_timeout,
                            retries=config.llm_retries, think=False)
                        _attach_usage(vision_llm, checkpoint, "vision_ocr")
                        _set_usage_unit(vision_llm, "page", page_no)
                        text = "\n\n".join(
                            transcribe_image(
                                vision_llm, part,
                                config.source_language)
                            for part in parts)
                        log(f"  vision OCR ({config.vision_model}): "
                            f"{len(text)} chars")
                    else:
                        text = "\n".join(ocr_image(part, config.ocr_langs) for part in parts)
                    _ocr_quality = source_text_quality(
                        text, config.source_language)
                    if (not config.vision_model and (
                            _source_letter_count(
                                text, config.source_language) < 500
                            or _ocr_quality["verdict"] != "good")):
                        # A dense printed page should yield far more. Retry with
                        # untouched halves and other page-segmentation modes,
                        # keeping whichever reads the most source letters.
                        log(f"  OCR quality {_ocr_quality['verdict']} "
                            f"({_source_letter_count(text, config.source_language)} "
                            "source letters, "
                            f"{_ocr_quality['garbage_token_ratio']:.0%} garbage "
                            "tokens); trying OCR fallback variants "
                            "(cleaner deterministic score wins)")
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
                                ("preprocessed, san+hin, psm 6", parts,
                                 "san+hin", 6),
                                ("preprocessed, hin, psm 6", parts,
                                 "hin", 6),
                                ("preprocessed, san+hin, psm 4", parts,
                                 "san+hin", 4),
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
                            cand_score = ocr_candidate_score(
                                candidate, config.source_language)
                            log(f"    {label}: "
                                f"{_source_letter_count(candidate, config.source_language)} "
                                f"source letters, score {cand_score:.0f}")
                            if cand_score > ocr_candidate_score(
                                    text, config.source_language) + 20:
                                text = candidate
                text = clean_ocr_fragments(text, config.source_language)
                if archive_pages and 1 <= page_no <= len(archive_pages):
                    chosen, src, local_score, arch_score = choose_cleaner_ocr(
                        text, archive_pages[page_no - 1],
                        config.source_language,
                        getattr(config, "archive_ocr_mode", "auto"))
                    log(f"  OCR cross-check page {page_no}: local score "
                        f"{local_score:.0f}, Archive score {arch_score:.0f} "
                        f"-> using {src} OCR")
                    _align = archive_alignment_warning(
                        text, archive_pages, page_no)
                    if _align:
                        log(f"  WARNING: Archive leaf alignment may be "
                            f"shifted on page {page_no}: local OCR "
                            f"matches Archive leaf {_align} far better "
                            "than the same leaf; check page mapping "
                            "before trusting this sample")
                    if src == "archive":
                        archive_used_pages.append(page_no)
                    text = chosen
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
        log(f"Working: checking page-correction checkpoints for "
            f"{len(raw_pages)} page(s) (no model call yet)")
        for i, (page_no, raw) in enumerate(raw_pages, 1):
            _check_cancelled(config)
            name = f"page-{page_no:04d}.corrected"
            # A typeset digital text layer is already the printed reading.
            # The Varuna benchmark showed LLM "correction" corrupting it
            # (शौनकाद्या -> शौनकाद्, स्नात्वा -> स्तात्वा, अव्ययाय -> वयस्याय),
            # so digital pages bypass correction and are preserved exactly;
            # segmentation only rejoins split conjuncts and drops headers.
            is_digital = (not config.force_ocr
                          and bool(_digital_text(config, page_no)))
            correction_on = config.ocr_correction and not is_digital

            def correction_fp(model, prompt_version=PROMPT_VERSION,
                              legacy=False):
                if legacy:
                    # Pre-.7 fingerprint.  Accepted only as a migration
                    # candidate: it contains the raw-text hash, so any
                    # OCR change (DPI/languages/split/Archive) that
                    # changes the raw text redoes correction; identical
                    # raw text would correct identically anyway.
                    data = {
                        "raw_sha256": fingerprint(raw),
                        "correction": correction_on,
                        "digital": is_digital,
                        "model": model if correction_on else None,
                        "prompt_version": prompt_version,
                    }
                    if config.source_language != "sanskrit":
                        data["source_language"] = config.source_language
                    return fingerprint(data)
                return fingerprint({
                    "raw_sha256": fingerprint(raw),
                    "correction": correction_on,
                    "digital": is_digital,
                    "model": model if correction_on else None,
                    "prompt_version": prompt_version,
                    "source_language": config.source_language,
                    # OCR settings that produced the raw text: changing
                    # any of them redoes OCR (per-page source
                    # fingerprint) and therefore correction.
                    "ocr_source_fp": source_fp_by_page.get(page_no),
                    "dpi": config.dpi, "ocr_langs": config.ocr_langs,
                    "split": config.split_spreads,
                    "preprocess": config.preprocess,
                    "preprocess_version": PREPROCESS_VERSION,
                    "force_ocr": config.force_ocr,
                    "archive_ocr_mode": getattr(
                        config, "archive_ocr_mode", "auto"),
                    "archive_text_url": getattr(
                        config, "archive_text_url", None),
                })

            fp = correction_fp(correction_model)
            candidate_fps = [fp] + [correction_fp(model)
                                    for model in previous_models] + [
                correction_fp(model, pv, legacy=True)
                for model in [correction_model] + previous_models
                for pv in (PROMPT_VERSION, LEGACY_PROMPT_VERSION)]
            cached, matched_fp = (
                checkpoint.read_guarded_text_any(name, candidate_fps)
                if config.resume else (None, None))
            if cached is not None and not (config.retry_failed and checkpoint.is_failed(name)):
                kept = (" (kept: previous model or legacy fingerprint "
                        "with identical raw OCR)") \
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
                _check_cancelled(config)
                leader = entries[0]
                raw = leader["raw"]
                log(f"page {leader['index']}/{len(raw_pages)}: "
                    "OCR correction (local LLM)")
                stats_before = _llm_stats_snapshot(correction_llm)
                _set_usage_unit(correction_llm, "page", leader["page_no"])
                error: Exception | None = None
                try:
                    corrected, correction_error = \
                        correct_ocr_page_with_status(
                            correction_llm, raw, log=log,
                            source_language=config.source_language)
                    if correction_error:
                        error = RuntimeError(correction_error)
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
                            "(raw-OCR fallback for this page only, marked "
                            "failed/flagged for Resume/retry-failed, "
                            "continuing with remaining pages)")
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
    # Remember the previous segmentation before overwriting it: a job
    # segmented before tiny separator/number blocks were dropped has
    # extra failed paragraphs, and removing them shifts paragraph ids.
    # That specific Resume repair reuses successful checkpoints by exact
    # source text (below) instead of redoing finished translations.
    old_segmentation = checkpoint.read_json("segmentation.json")
    _check_cancelled(config)
    if website is None and youtube is None:
        log(f"Working: segmentation of {len(corrected_pages)} "
            "page(s) into chapters/verses (no model call)")
    _seg_started = time.monotonic()

    def _seg_progress(done, total, units):
        _check_cancelled(config)
        if done % 100 == 0 or done == total:
            log(f"Working: segmentation page {done}/{total}, "
                f"{units} verse(s)/segment(s) so far "
                "(no model call)")

    if youtube is not None:
        chapters, verses = segment_youtube(
            youtube, config.source_language,
            section_minutes=config.youtube_section_minutes)
    elif website is not None:
        chapters, verses = segment_website(
            website.get("blocks", []), website.get("title", ""),
            config.source_language)
    seg_stats: dict = {}
    if youtube is None and website is None:
        chapters, verses = segment_pages(
            corrected_pages, config.source_language,
            progress=_seg_progress, stats=seg_stats)
    segmented_total = len(verses)
    if config.max_verses and len(verses) > config.max_verses:
        log(f"WARNING: Maximum verses/paragraphs cap "
            f"{config.max_verses} truncates {len(verses)} segmented "
            f"paragraph(s)/verse(s) to "
            f"{config.max_verses}; {len(verses) - config.max_verses} "
            "dropped by the cap (clear/raise Maximum verses/"
            "paragraphs for the full selection)")
        verses = verses[:config.max_verses]
    # A page range / verse cap can include the next chapter heading while
    # retaining none of its verses. Drop such empty chapters so they do
    # not appear in the introduction summary, TOC, or as a blank chapter.
    retained_chapters = {v.chapter_index for v in verses}
    chapters = [c for c in chapters if c.index in retained_chapters]
    # Book Studio segmentation editor override (merge/split/move/rename/
    # renumber saved from Web UI). Applied on Resume/rebuild; changed or
    # new verses regenerate via fingerprint, unchanged checkpoints reuse.
    try:
        _override = checkpoint.read_json("studio-segmentation.json")
    except Exception:
        _override = None
    if isinstance(_override, dict) and _override.get("chapters"):
        try:
            _nested = _override["chapters"]
            _chapters = [Chapter.from_dict({k: v for k, v in c.items()
                                           if k != "verses"})
                         for c in _nested]
            _verses = []
            for _c in _nested:
                for _v in _c.get("verses") or []:
                    _verses.append(Verse.from_dict(_v))
            if _chapters and _verses:
                chapters, verses = _chapters, _verses
                log("Book Studio segmentation override applied "
                    f"({len(chapters)} chapter(s), {len(verses)} verse(s))")
        except Exception as _exc:
            log(f"Book Studio segmentation override ignored: {_exc}")
    _counts: dict[int, int] = {}
    for _verse in verses:
        _counts[_verse.chapter_index] = \
            _counts.get(_verse.chapter_index, 0) + 1
    per_chapter = "/".join(str(_counts.get(c.index, 0))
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
    completeness = _completeness_audit(
        pages, total_pages, verses, seg_stats,
        segmented_total=segmented_total, max_verses=config.max_verses,
        sample_mode=bool(getattr(config, "sample_mode", False)))
    log(f"Completeness: selected PDF page(s) "
        f"{pages[0]}-{pages[-1]} of {total_pages}; segmented "
        f"{completeness['segmented']}, retained "
        f"{completeness['retained']} ({completeness['body_paragraphs']} "
        f"body, {completeness['unreadable']} unreadable, body pages "
        f"{completeness['body_pages'] or 'none'}); excluded "
        f"{len(completeness['excluded_pages'])} front/back page(s) "
        f"{[e.get('page') for e in completeness['excluded_pages']]} and "
        f"{len(completeness['excluded_paragraphs'])} front-matter "
        f"paragraph(s) with reasons in report; cap dropped "
        f"{completeness['cap_dropped']}")
    for _w in completeness["warnings"]:
        log(f"COMPLETENESS WARNING: {_w}")
    # OCR garbage gate: never send a mostly-garbled book to generation,
    # where the model invents fluent text from fragments.  Individual
    # bad paragraphs are marked unreadable in the generation scan; a
    # mostly-bad book stops here with the exact Web UI remedy.  The
    # gate evaluates body segments only (front matter excluded) and
    # every denominator is logged, so "11 paragraphs, gate 4/7" can
    # no longer look like two different counts of the same thing.
    if website is None and youtube is None and not config.is_telugu_text:
        _gate = _ocr_gate_stats(verses, config.source_language, pages)
        _quality = _gate["quality"]
        log(f"OCR quality gate: {_gate['total']} segment(s) total; "
            f"{_gate['readable']} readable (>=80 chars), "
            f"{_gate['short']} short and {_gate['unreadable']} "
            f"unreadable excluded from evaluation; "
            f"{_gate['front']} front-matter segment(s) excluded "
            f"({_gate['bad_front']} of them garbage); evaluating "
            f"{_gate['body']} body segment(s): {_gate['bad_body']} "
            f"garbage; aggregate {_quality['expected_ratio']:.0%} "
            f"expected script, {_quality['garbage_token_ratio']:.0%} "
            "garbage tokens")
        _remedy = (
            "In the Web UI use a new job, or Resume after changing "
            "Advanced options (changed DPI/OCR languages/split/Archive "
            "mode now re-OCRs instead of reusing checkpoints): Source "
            "language Hindi for Hindi instructions + Sanskrit mantras; "
            "Archive OCR Auto, or Prefer if Auto still leaves garbage "
            "(Archive sources); OCR languages blank (hin cross-checked "
            "against san+hin), or one comparison sample with san+hin "
            "typed explicitly; Split two-page spreads Never for a "
            "landscape single-page/pocket book (Auto otherwise, Always "
            "only for a true spread); Force OCR ON; DPI 400 for small "
            "pocket/landscape pages (300 for large clean pages); "
            "preprocessing ON; and sample body pages, not front matter "
            "(for Sandhya Gita Press: Pages 5-9, not 1-5). Check the "
            "sample raw OCR before the full book.")
        if _gate["front_matter_sample"] and _gate["bad_front"]:
            log("QUALITY WARNING: this selection is mostly front "
                "matter (cover/publisher pages) with garbage OCR and "
                f"only {_gate['body']} body segment(s) to judge; sample "
                "does NOT pass yet. Choose body pages for the sample "
                "(e.g. start after the cover/publisher leaves). "
                + _remedy)
        _evaluated = _gate["body"] + _gate["unreadable_body"]
        _bad_ratio = ((_gate["bad_body"] + _gate["unreadable_body"])
                      / _evaluated) if _evaluated else 0.0
        if _gate["body"] >= 3 and _bad_ratio >= 0.15:
            log(f"QUALITY WARNING: {_gate['unreadable_body']} unreadable "
                f"+ {_gate['bad_body']} garbage of {_evaluated} "
                f"evaluated body segment(s) = {_bad_ratio:.0%}; sample "
                "does NOT pass yet. " + _remedy)
        if _gate["body"] >= 3 and _gate["bad_body"] / _gate["body"] >= 0.35:
            raise ValueError(
                "OCR quality gate stopped this job before generation: "
                f"{_gate['bad_body']} of {_gate['body']} evaluated body "
                "segments look like OCR garbage (mixed "
                "scripts/digits/symbols/fragments), so translating "
                "them would invent text. " + _remedy)
    old_verses = (old_segmentation.get("verses")
                  if isinstance(old_segmentation, dict) else None) or []
    tiny_old = [v for v in old_verses if isinstance(v, dict)
                and is_tiny_noncontent(
                    v.get("source_text") or v.get("devanagari") or "")]
    tiny_repair = bool(config.is_prose and tiny_old
                       and len(verses) < len(old_verses))
    if tiny_repair:
        log(f"Tiny-paragraph repair: {len(tiny_old)} separator/number "
            f"block(s) from the previous segmentation are no longer "
            f"paragraphs ({len(old_verses)} -> {len(verses)}); successful "
            "translations/images/introduction are reused by source text, "
            "failed tiny blocks are not retried")

    # Verse-level OCR correction: page correction often leaves single
    # character errors that then corrupt every meaning. Correct each
    # short verse separately, checkpointed by fingerprint.
    if (config.ocr_correction and not config.ocr_only and not config.is_prose
            and not config.is_telugu and website is None and youtube is None):
        pending_verse_correction: dict[str, list[Verse]] = {}
        log(f"Working: checking verse-correction checkpoints for "
            f"{len(verses)} verse(s) (no model call yet)")
        _vc_scan = _ScanHeartbeat(config, log,
                                  "verse-correction checkpoint scan",
                                  len(verses))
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
        _vc_reused = 0
        for _vc_i, verse in enumerate(verses, 1):
            _vc_scan.tick(_vc_i)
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
                _vc_reused += 1
                verse.devanagari = saved["devanagari"]
                verse.telugu = devanagari_to_telugu(verse.devanagari)
            else:
                pending_verse_correction.setdefault(fp, []).append(verse)
        log(f"Verse-correction checkpoint scan complete: "
            f"{_vc_reused} reused, "
            f"{sum(len(g) for g in pending_verse_correction.values())} "
            "pending")
        if pending_verse_correction:
            log(f"Verse-level OCR correction: "
                f"{sum(len(g) for g in pending_verse_correction.values())} "
                f"verse(s) with {config.effective_workers} worker(s)")

            def correct_verse_group(group: list[Verse]) -> None:
                _check_cancelled(config)
                leader = group[0]
                _set_usage_unit(correction_llm, "verse", leader.id)
                try:
                    corrected = correct_verse_text(
                        correction_llm, leader.devanagari,
                        correction_context.get(leader.id, ""),
                        log=log, source_language=config.source_language)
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

    context_by_id = _context_by_id(config, chapters, verses)

    # ---- Stage 6-8: verse fields, or paragraph translation -------------
    unit = "paragraph" if config.is_prose else "verse"
    def save_verse(verse: Verse) -> None:
        checkpoint.write_json(verse.to_dict(), "verses", f"{verse.id}.json")

    # Successful prose checkpoints by exact source text, for the
    # tiny-paragraph Resume repair only (ids shifted when separator
    # blocks were dropped; the translation itself is unchanged).
    content_checkpoints: dict[str, dict] = {}
    if tiny_repair:
        verses_dir = checkpoint.path("verses")
        if verses_dir.exists():
            for path in sorted(verses_dir.glob("*.json")):
                saved = checkpoint.read_json("verses", path.name)
                if not isinstance(saved, dict):
                    continue
                source_text = saved.get("source_text") or saved.get(
                    "devanagari") or ""
                translation = saved.get("translation") or saved.get(
                    "telugu") or ""
                if (not source_text or saved.get("status") == "failed"
                        or not translation
                        or saved.get("source_language")
                        not in (config.source_language, None, "")):
                    continue
                previous = content_checkpoints.get(source_text)
                if previous is None or (
                        saved.get("image_path")
                        and not previous.get("image_path")):
                    content_checkpoints[source_text] = saved

    generation_cache: dict[str, tuple] = {}
    prose_repair_count = 0
    pending_generation: dict[str, list[Verse]] = {}
    generation_resolved = 0
    log(f"Working: checking generation checkpoints for "
        f"{len(verses)} {unit}(s) (no model call yet)")
    _gen_scan = _ScanHeartbeat(config, log,
                               "generation checkpoint scan", len(verses))
    for _gen_i, verse in enumerate(verses, 1):
        _gen_scan.tick(_gen_i)
        if verse.is_unreadable:
            save_verse(verse)
            generation_resolved += 1
            continue
        if config.is_prose and website is None and youtube is None and \
                is_garbage_source(verse.source_text or verse.devanagari,
                                  config.source_language):
            # One garbled paragraph (cover/publisher page, watermark,
            # split-line fragments) must not become invented prose.
            verse.kind = "unreadable"
            verse.status = "unreadable"
            verse.translation = UNREADABLE
            verse.telugu = UNREADABLE
            verse.error = "OCR garbage gate: marked unreadable, not translated"
            save_verse(verse)
            generation_resolved += 1
            log(f"{unit} {verse.global_index}: OCR garbage gate marked "
                "this paragraph unreadable instead of translating it")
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
        matched_by_content = False
        if tiny_repair and not (
                saved
                and saved.get("generation_fingerprint") in candidate_gen_fps
                and saved.get("devanagari") == verse.devanagari):
            by_content = content_checkpoints.get(verse.source_text)
            if by_content is not None:
                saved = by_content
                matched_by_content = True
        if (saved
                and (matched_by_content or (
                    saved.get("generation_fingerprint") in candidate_gen_fps
                    and saved.get("devanagari") == verse.devanagari))):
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
        if config.is_prose and saved and (
                matched_by_content or (
                    saved.get("generation_fingerprint") in candidate_gen_fps
                    and saved.get("devanagari") == verse.devanagari)):
            source_text = verse.source_text or verse.devanagari
            telugu_source = is_telugu_text(
                source_text, config.source_language)
            repair_reason = ""
            if verse.status == "failed" or checkpoint.is_failed(verse.id):
                repair_reason = "previously failed"
            elif verse.translation and translation_length_issue(
                    source_text, verse.translation):
                repair_reason = translation_length_issue(
                    source_text, verse.translation)
            elif verse.translation and has_repetition_loop(
                    verse.translation):
                repair_reason = "translation repetition loop"
            elif verse.translation and (
                    verse.translation.count("అస్పష్టంగా ఉంది") >= 2
                    or re.search(r"[\u0900-\u097f]", verse.translation)):
                repair_reason = "unclear-marker/Devanagari-fragment repair"
            elif verse.translation and garbled_transcript_issue(
                    verse.translation, "telugu"):
                repair_reason = ("garbled transcript: "
                                 + garbled_transcript_issue(
                                     verse.translation, "telugu"))
            elif telugu_source and verse.translation and not (
                    config.is_youtube
                    and config.youtube_cleanup_transcript) and \
                    verse.translation != clean_telugu_transcript(source_text):
                # With constrained cleanup on, a proofread paragraph
                # legitimately differs from the raw transcript; only
                # a rewrite with cleanup off is repaired here.
                repair_reason = "Telugu source was LLM-rewritten"
            if repair_reason:
                prose_repair_count += 1
                log(f"{unit} {verse.global_index}: prose repair "
                    f"({repair_reason}); redoing only this paragraph, "
                    "audio/transcript/images/introduction checkpoints "
                    "are reused")
                verse.translation = ""
                verse.telugu = ""
                verse.status = "pending"
                verse.error = ""
                verse.quality_flags = []
                checkpoint.clear_failed(verse.id)
        save_verse(verse)  # transliteration checkpointed immediately

        complete = bool(verse.translation) if config.is_prose else bool(
            verse.pratipadartha and verse.tatparyam
            and verse.summary and verse.bhavam)
        if complete and tiny_repair:
            # A failed marker at this id may belong to a dropped tiny
            # block from the old segmentation, not to this paragraph.
            checkpoint.clear_failed(verse.id)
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
            if matched_by_content:
                kept = " (by source text after tiny-paragraph repair)"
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

    log(f"Generation checkpoint scan complete: "
        f"{generation_resolved}/{len(verses)} already complete, "
        f"{sum(len(g) for g in pending_generation.values())} pending")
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
            _check_cancelled(config)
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
            _set_usage_unit(llm, unit, verse.id)
            if review_llm is not None:
                _set_usage_unit(review_llm, unit, verse.id)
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
                        cleanup_transcript=bool(
                            config.is_youtube
                            and config.youtube_cleanup_transcript),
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
                        f"translation {source_word_count(verse.source_text)}"
                        f" -> {word_count(verse.translation)} words)")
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
        _flag_scan = _ScanHeartbeat(config, log, "quality-flag check",
                                    len(verses), every=1000)
        for _flag_i, verse in enumerate(verses, 1):
            _flag_scan.tick(_flag_i)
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
                _check_cancelled(config)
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
                _set_usage_unit(quality_llm, unit, leader.id)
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
                            cleanup_transcript=bool(
                                config.is_youtube
                                and config.youtube_cleanup_transcript),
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
    applied, reviewed_ids = _apply_review_overrides(config, verses, log)
    if applied:
        flagged_count = write_quality_flags(reviewed_ids)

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
            if config.source_language == "telugu" and contains_telugu(heading):
                chapter.title_translation = heading
                chapter.title_telugu = heading
                continue
            import re as _re
            if _re.fullmatch(r"Section \d+ \([0-9:]+–[0-9:]+\)", heading):
                chapter.title_translation = heading
                chapter.title_telugu = heading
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
        checkpoint.write_json(
            {"chapters": [c.to_dict() for c in chapters],
             "verses": [v.to_dict() for v in verses]},
            "segmentation.json")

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
        partial_scope = bool(
            config.max_verses or len(pages) < total_pages
            or (youtube is not None and config.sample_mode))
        intro_scope = (
            f"selected portion/sample only: "
            + (f"YouTube sample, first {config.youtube_sample_minutes} "
               "minute(s)" if youtube is not None and config.sample_mode
               else "YouTube video/playlist" if youtube is not None
               else "website" if website is not None
               else f"PDF page(s) {pages[0]}-{pages[-1]} of {total_pages}")
            + (f", first {config.max_verses} {unit}s" if config.max_verses else "")
            if partial_scope else "full book")
        intro_data = {
            "title": config.book_title, "chapters": chapter_summary,
            "opening": done_texts[0] if done_texts else "",
            "closing": done_texts[-1] if done_texts else "",
            "source_note": config.source_note or "", "scope": intro_scope,
            "completeness_warnings": completeness["warnings"],
            "model": config.llm_model, "prompt_version": PROMPT_VERSION}
        if config.source_language != "sanskrit":
            intro_data["source_language"] = config.source_language
        if youtube is not None:
            intro_data["source_type"] = "youtube"
            intro_data["sample_mode"] = bool(config.sample_mode)
        intro_fp = fingerprint(intro_data)
        saved_intro = checkpoint.read_json("introduction.json") if config.resume else None
        saved_intro_text = str((saved_intro or {}).get("text") or "")
        intro_garbage = bool(saved_intro_text) and (
            "skip navigation" in saved_intro_text.lower()
            or "avatar image" in saved_intro_text.lower()
            or (config.source_language == "telugu"
                and ("తమిళ" in saved_intro_text
                     or "tamil" in saved_intro_text.lower())))
        if intro_garbage:
            log("Book introduction regenerated (saved introduction "
                "mentions garbage title / wrong language)")
        reuse_intro = bool(saved_intro and saved_intro.get("text")
                           and not intro_garbage and (
            saved_intro.get("fingerprint") == intro_fp
            or ((tiny_repair or (prose_repair_count and youtube is None))
                and saved_intro.get("fingerprint") != intro_fp)))
        if reuse_intro:
            introduction = saved_intro.get("text", "")
            log("Book introduction checkpoint reused"
                + (" (prose repair; not regenerated)"
                   if saved_intro.get("fingerprint") != intro_fp else ""))
        elif prose_repair_count and youtube is not None and saved_intro:
            log("Book introduction regenerated (YouTube title/language/"
                "paragraph repair)")
        else:
            try:
                system, prompt = book_introduction(
                    config.book_title, chapter_summary,
                    done_texts[0] if done_texts else "",
                    done_texts[-1] if done_texts else "",
                    config.source_note or "", scope=intro_scope,
                    source_language=config.source_language,
                    prose=config.is_prose,
                    source_type="youtube" if youtube is not None else "")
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

    if introduction and completeness["warnings"]:
        introduction = introduction.rstrip() + (
            "\n\nScope note: this is a partial/sample selection "
            f"(PDF pages {pages[0]}-{pages[-1]} of {total_pages}), not "
            "the complete book/body sample. "
            + " ".join(completeness["warnings"]))
    if introduction:
        introduction = introduction.rstrip() + (
            f"\n\nGenerated with Telugu Book build {APP_BUILD}; "
            f"selected PDF pages {pages[0]}-{pages[-1]} of "
            f"{total_pages}.")
    # ---- Stage 9: local images, cached, failure-isolated -----------------
    image_result = _run_image_stage(
        config, checkpoint, log, llm, image_generator, verses,
        introduction, unit,
        reuse_existing_images=bool(prose_repair_count))

    # ---- Stage 10: DOCX first, LibreOffice PDF, TOC page-number pass -----
    _marker_count = sum(
        (v.translation or v.tatparyam or "").count("అస్పష్టంగా ఉంది")
        + (v.translation or v.tatparyam or "").lower().count("unreadable")
        for v in verses)
    _garbage_n = sum(1 for v in verses if not v.is_unreadable and
                     is_garbage_source(v.source_text or v.devanagari,
                                       config.source_language))
    _unreadable_n = sum(1 for v in verses if v.is_unreadable)
    _quality_ratio = (_unreadable_n + _garbage_n) / max(1, len(verses))
    ocr_quality_report = {
        "segments": len(verses), "unreadable": _unreadable_n,
        "garbage_segments": _garbage_n,
        "unclear_markers_in_output": _marker_count,
        "bad_ratio": round(_quality_ratio, 3),
        "marker_ratio": round(_marker_count / max(1, len(verses)), 3),
        "verdict": ("fail" if _quality_ratio >= 0.35
                    or _marker_count > max(5, len(verses) // 2) else
                    "warn" if _quality_ratio >= 0.15 or _marker_count > 2
                    else "pass"),
        "archive_ocr_mode": getattr(config, "archive_ocr_mode", "auto"),
        "archive_ocr_pages_used": list(archive_used_pages),
        "recommendation": (
            "Sample does not pass: try Archive OCR Auto/Prefer, OCR "
            "languages san+hin, DPI 400, correct Split spreads, new "
            "5-page sample." if _quality_ratio >= 0.15
            or _marker_count > 2 else ""),
    }
    if ocr_quality_report["verdict"] != "pass":
        log(f"QUALITY {ocr_quality_report['verdict'].upper()}: "
            f"{_unreadable_n} unreadable, {_garbage_n} garbage, "
            f"{_marker_count} unclear marker(s) in output; "
            f"{ocr_quality_report['recommendation']}")
    report_base = {
        "build": APP_BUILD,
        "title": config.book_title,
        "source_language": config.source_language,
        "pages_processed": [] if youtube is not None else pages,
        "source_type": ("youtube" if youtube is not None
                        else "website" if website is not None else "pdf"),
        "website_url": (config.website_url or website.get("final_url"))
                       if website is not None else None,
        "youtube_url": config.youtube_url if youtube is not None else None,
        "youtube": ({
            "kind": youtube.get("kind"),
            "title": youtube.get("title"),
            "detected_language": youtube.get("detected_language"),
            "transcript_source": youtube.get("transcript_source"),
            "transcription_engine": config.youtube_transcription_engine,
            "transcription_model": config.youtube_transcription_model,
            "sample_mode": bool(config.sample_mode),
            "sample_minutes": (config.youtube_sample_minutes
                               if config.sample_mode else None),
            "videos": [
                {**(v.get("metadata") or {}),
                 "transcript_source": v.get("transcript_source"),
                 "language": v.get("language"),
                 "segments": len(v.get("segments") or []),
                 "error": v.get("error", "")}
                for v in youtube.get("videos") or []],
            "failures": youtube.get("failures") or [],
        } if youtube is not None else None),
        "chapters": len(chapters),
        "verses_found": len(verses),
        "paragraphs_found": len(verses) if config.is_prose else 0,
        "segments_found": len(verses),
        "unreadable_verses": sum(1 for v in verses if v.is_unreadable),
        "failed_verses": sum(1 for v in verses if v.status == "failed"),
        "quality_flagged_verses": flagged_count,
        "ocr_quality": ocr_quality_report,
        "completeness": _completeness_audit(
            pages, total_pages, verses, seg_stats,
            segmented_total=segmented_total,
            max_verses=config.max_verses,
            sample_mode=bool(getattr(config, "sample_mode", False))),
        "archive_ocr_pages_used": list(archive_used_pages),
        "quality_rerun_improved_verses": quality_rerun_count,
        "quality_model": config.quality_model,
        "note": ("Machine-generated Telugu translation from a local "
                 "YouTube audio transcript is a draft; transcription "
                 "may mishear names/words — verify before publication."
                 if youtube is not None else
                 "Machine-generated Telugu translation is a draft; "
                 "verify before publication." if config.is_prose else
                 "Machine-generated meanings are a draft; verify before publication."),
    }
    return _finish_book(config, checkpoint, log, chapters, verses,
                        introduction, image_result, report_base, unit)
