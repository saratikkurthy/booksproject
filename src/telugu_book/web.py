"""Local web interface + chatbot for the Telugu book pipeline.

Stdlib only (no Flask/FastAPI dependency): a ThreadingHTTPServer bound to
0.0.0.0 by default so other devices on the same Wi-Fi or the family's
private Tailscale network can monitor jobs, protected by a persistent
access code (localhost needs no code). It must not be exposed publicly by
port-forwarding, Tailscale Funnel, ngrok, or a similar tunnel. The browser UI is the control room for everything:

- select a PDF from local files (upload), by PDF URL (direct PDF link or
  an archive.org item link), by Website URL (public page fetched with
  an SSRF guard; readable headings/paragraphs extracted), or by YouTube
  URL (audio fetched with yt-dlp and transcribed locally with Whisper;
  captions only as an explicit Advanced fast-path option)
- watch all progress live: upload/download bytes, OCR page by page, LLM
  correction, segmentation, per-verse pratipadartha/tatparyam/summary,
  images, DOCX/PDF build, full log, report, failures
- browse processed verses, download DOCX/PDF/report/text outputs
- chat about the processed file; answers come from the local LLM grounded
  in retrieved verses/pages, with sources shown

The LLM stays local (Ollama/llama.cpp on localhost). The only outbound
network use is downloading a PDF/website/YouTube URL the user explicitly
pasted, plus first-use local model downloads.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import mimetypes
import queue
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import APP_BUILD
from .config import (
    DEFAULT_IMAGE_STYLE, IMAGE_MODEL_PRESETS, LEGACY_IMAGE_STYLE,
    SCANNED_OCR_LANGUAGES, SCANNED_SOURCE_KINDS, Config,
    normalize_scanned_outputs,
    normalize_source_language)
from .images import image_backend_available, image_model_settings
from .llm import LocalLLM, generate_local
from .pipeline import PipelineCancelled, _fetch_archive_text, run_pipeline
from .prose_text import split_archive_ocr_pages
from .telemetry import TelemetryDB
from .token_usage import TokenUsageTracker, read_token_usage
from .audio import build_chapter_text, synthesize_chapter, tts_status
from .book_tools import NotesStore, build_glossary, search_book
from .epub_book import write_epub
from .job_queue import QUEUED as _QUEUE_QUEUED, RUNNING as _QUEUE_RUNNING, JobQueue
from .models import Chapter, Verse
from .precheck import (analyze_pdf, analyze_website_blocks,
                       analyze_youtube_metadata, estimate_time,
                       suggest_body_sample)
from .roles import RoleStore, can as role_can
from .website import (assert_public_url, crawl_result_to_website_data,
                      crawl_website_chapters, extract_readable,
                      fetch_website, preview_website_chapters)
from .youtube import (TRANSCRIPTION_MODELS, YouTubeCancelled,
                      fetch_youtube_metadata, parse_youtube_url,
                      youtube_setup_status)
from .youtube_setup import YouTubeToolsInstaller
from .ocr_setup import TeluguOcrInstaller
from .surya_setup import SuryaOcrInstaller
from .vision_ocr import surya_status, surya_available
from .pdf_pages import telugu_ocr_status
from . import productive as _prod
from . import productive_ops as _pops
from . import book_studio as _studio
from . import studio3 as _studio3
from . import book_processing as _bproc
from . import book_design as _bdesign
from . import book_analysis as _banalysis
from . import editorial as _editorial
from .source_importers import parse_source_import, import_summary
import base64 as _b64

MAX_UPLOAD_BYTES = 2 * 1024 ** 3
MAX_DOWNLOAD_BYTES = 2 * 1024 ** 3
def available_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    """Every model installed in local Ollama; no hardcoded model list."""
    models: list[str] = []
    try:
        # Only ever query a localhost Ollama, even if the UI was edited.
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
                "localhost", "127.0.0.1", "::1"}:
            return []
        with urllib.request.urlopen(
                base_url.rstrip("/") + "/api/tags", timeout=1) as response:
            payload = json.loads(response.read().decode("utf-8"))
        for item in payload.get("models", []):
            name = str(item.get("name") or item.get("model") or "").strip()
            if name and name not in models:
                models.append(name)
    except Exception:
        pass
    return models


# Preferred default only; the dropdown list itself is never hardcoded.
# Defaulting to the first entry Ollama returns would let list order
# (in practice most-recently-pulled first) silently switch new jobs to
# a benchmark model instead of the quality benchmark winner.
PREFERRED_DEFAULT_MODEL = "qwen3:32b-q4_K_M"


def _default_from(models: list[str]) -> str:
    for candidate in (PREFERRED_DEFAULT_MODEL, Config().llm_model):
        if candidate in models:
            return candidate
    return models[0] if models else Config().llm_model


def default_model(models: list[str] | None = None) -> str:
    return _default_from(available_models() if models is None else models)
# Selected-job progress stages, per job type: only the steps that job
# actually runs, in plain words.  A PDF book never transcribes YouTube
# audio, and a scanned Text PDF conversion never generates meanings or
# images, so those steps are not shown (or ticked) for them.
STAGES_PDF_BOOK = [
    ("download", "Upload"),
    ("ocr", "OCR"),
    ("correction", "Correction"),
    ("segmentation", "Segmentation (no model call)"),
    ("generation", "Telugu meanings"),
    ("images", "Images"),
    ("book", "Word/PDF"),
]
STAGES_SCANNED = [
    ("download", "Upload"),
    ("ocr", "OCR"),
    ("book", "Searchable Text PDF (no model call)"),
]
STAGES_WEBSITE = [
    ("download", "Fetch"),
    ("extract", "Extract"),
    ("generation", "Telugu meanings"),
    ("images", "Images"),
    ("book", "Book"),
]
STAGES_YOUTUBE = [
    ("download", "Fetch audio"),
    ("transcription", "Transcribe"),
    ("generation", "Telugu"),
    ("images", "Images"),
    ("book", "Book"),
]
STAGES_IMPORT = [
    ("download", "Import"),
    ("extract", "Extract"),
    ("generation", "Telugu meanings"),
    ("images", "Images"),
    ("book", "Book"),
]
# Back-compat default (PDF book) for older clients of /api/jobs.
STAGES = STAGES_PDF_BOOK


def job_kind(job: dict) -> str:
    """scanned | website | youtube | import | pdf -- drives stage list."""
    if (job.get("options") or {}).get("conversion_mode") == "telugu-text":
        return "scanned"
    source_type = job.get("source_type") or "upload"
    if source_type in {"website", "youtube", "import"}:
        return source_type
    return "pdf"


def stages_for_job(job: dict) -> list:
    """Only the stages this job type runs; Images hidden when off."""
    kind = job_kind(job)
    stages = {
        "scanned": STAGES_SCANNED,
        "website": STAGES_WEBSITE,
        "youtube": STAGES_YOUTUBE,
        "import": STAGES_IMPORT,
    }.get(kind, STAGES_PDF_BOOK)
    if kind != "scanned" and not (job.get("options") or {}).get(
            "images", True):
        stages = [s for s in stages if s[0] != "images"]
    return [list(s) for s in stages]


def stage_label(job: dict) -> str:
    """Plain label for the job's current stage (never the raw key)."""
    stage = job.get("stage") or "queued"
    if stage == "queued":
        return "Queued"
    if stage == "done":
        return "Done"
    for key, label in stages_for_job(job):
        if key == stage:
            return label
    # Stage from another job type (stale/legacy): map to the closest
    # step this job actually has instead of showing an irrelevant one.
    fallback = {"transcription": "generation", "extract": "segmentation",
                "segmentation": "extract", "correction": "ocr",
                "ocr": "extract", "generation": "book",
                "images": "book", "download": "download"}
    wanted = fallback.get(stage)
    for key, label in stages_for_job(job):
        if key == wanted:
            return label
    return "Working"


def _now() -> float:
    return time.time()


def _slug(text: str, fallback: str = "book") -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text or "").strip("-").lower()
    return slug[:60] or fallback


def _safe_filename(name: str) -> str:
    name = Path(urllib.parse.unquote(name or "book.pdf")).name
    name = re.sub(r"[^\w .()\-]+", "_", name).strip() or "book.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


# --------------------------------------------------------------------------
# URL resolution (direct PDF + archive.org item links)
# --------------------------------------------------------------------------

def archive_identifier(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname not in {"archive.org", "www.archive.org"}:
        return None
    match = re.match(r"/(?:details|stream|download)/([^/]+)", parsed.path)
    return urllib.parse.unquote(match.group(1)) if match else None


def is_archive_source(job: dict) -> bool:
    """True only for archive.org item jobs (generic, any book).

    Used to show the one-click "Resume with Prefer Archive OCR"
    button in My Books; local uploads / direct PDFs / website /
    YouTube jobs must not show it.  Archive hints (set once the
    item is resolved) count too, so a job whose stored source URL
    was a download link still qualifies.
    """
    hints = job.get("archive_hints") or {}
    if hints.get("identifier") or hints.get("full_text_url"):
        return True
    return bool(
        archive_identifier(str(job.get("source_url") or ""))
        or archive_identifier(str(job.get("resolved_url") or "")))


def archive_leaf_hint(url: str) -> int | None:
    """archive.org .../page/n106/... -> PDF page 107 (leaves are 0-based)."""
    match = re.search(r"/page/n(\d+)", urllib.parse.urlparse(url).path)
    return int(match.group(1)) + 1 if match else None


def choose_archive_pdf(files: list[dict]) -> dict | None:
    """Pick the best PDF from Archive metadata: original scan over derivatives."""
    pdfs = [f for f in files if str(f.get("name", "")).lower().endswith(".pdf")]
    if not pdfs:
        return None

    def score(f: dict) -> tuple:
        name = str(f.get("name", "")).lower()
        derivative = name.endswith(("_text.pdf", "_bw.pdf", "_jp2.pdf"))
        original = str(f.get("source", "")).lower() == "original"
        try:
            size = int(f.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        return (not derivative, original, size)

    return max(pdfs, key=score)


def clean_archive_title(title: str, identifier: str = "") -> str:
    """Human title from Archive metadata/filename, never the raw id."""
    text = re.sub(r"\s+", " ", str(title or "")).strip()
    if not text or text == identifier:
        text = re.sub(r"^[A-Za-z0-9]{3,6}_", "", identifier)
        text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"\.(pdf|epub|txt)$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" -_")
    return text.title() if text.islower() else text


_ARCHIVE_LANG = {"hi": "hindi", "hin": "hindi", "sa": "sanskrit",
                 "san": "sanskrit", "te": "telugu", "tel": "telugu",
                 "en": "english", "eng": "english"}


def archive_hints(metadata: dict, identifier: str) -> dict:
    """Title/language/full-text hints from Archive metadata (no download)."""
    meta = metadata.get("metadata") or {}
    files = metadata.get("files") or []
    lang_raw = str(meta.get("ocr_detected_lang")
                   or meta.get("language") or "").strip().lower()
    if isinstance(meta.get("language"), list) and meta["language"]:
        lang_raw = str(meta["language"][0]).strip().lower()
    full_text = next((f for f in files if str(f.get("name", ""))
                      .lower().endswith("_djvu.txt")), None)
    page_count = None
    for f in files:
        if str(f.get("format", "")).lower().startswith("single page"):
            try:
                page_count = int(f.get("filecount") or 0) or None
            except (TypeError, ValueError):
                pass
    return {
        "identifier": identifier,
        "title": clean_archive_title(meta.get("title") or "", identifier),
        "creator": str(meta.get("creator") or ""),
        "language_hint": _ARCHIVE_LANG.get(lang_raw, ""),
        "ocr_detected_lang": lang_raw,
        "ocr_detected_script": meta.get("ocr_detected_script") or [],
        "page_count": page_count,
        "full_text_file": (full_text or {}).get("name", ""),
        "full_text_size": int((full_text or {}).get("size") or 0) or None,
        "full_text_url": (
            "https://archive.org/download/"
            f"{urllib.parse.quote(identifier)}/"
            f"{urllib.parse.quote(full_text['name'])}"
            if full_text else ""),
    }


def _assert_public_url(url: str) -> None:
    assert_public_url(url)


def resolve_pdf_url(url: str, opener=None) -> dict:
    """Return {download_url, filename, title, page_hint} for a user URL."""
    url = url.strip()
    _assert_public_url(url)
    page_hint = archive_leaf_hint(url)
    identifier = archive_identifier(url)
    if identifier:
        meta_url = f"https://archive.org/metadata/{urllib.parse.quote(identifier)}"
        request = urllib.request.Request(
            meta_url, headers={"User-Agent": "telugu-book-local/0.1"})
        open_fn = opener or urllib.request.urlopen
        with open_fn(request, timeout=60) as resp:
            metadata = json.loads(resp.read().decode("utf-8"))
        chosen = choose_archive_pdf(metadata.get("files", []))
        if not chosen:
            raise ValueError(f"No PDF file found in archive.org item {identifier!r}")
        filename = chosen["name"]
        download_url = (
            "https://archive.org/download/"
            f"{urllib.parse.quote(identifier)}/{urllib.parse.quote(filename)}"
        )
        hints = archive_hints(metadata, identifier)
        return {"download_url": download_url, "filename": _safe_filename(filename),
                "title": hints["title"], "page_hint": page_hint,
                "size": int(chosen.get("size") or 0) or None,
                "archive": hints}
    filename = _safe_filename(Path(urllib.parse.urlparse(url).path).name or "book.pdf")
    return {"download_url": url, "filename": filename,
            "title": Path(filename).stem, "page_hint": page_hint, "size": None}


def archive_body_sample(hints: dict, source_language: str = "hindi",
                        fetcher=None) -> dict | None:
    """Body-sample suggestion for an Archive item, or None.

    Fetches the Archive djvu OCR text (source text only; translation
    stays local), splits it into leaves and finds the first body
    leaf, so Sandhya suggests 5-9 instead of front-matter 1-5.
    Falls back to the labelled page-5 heuristic when the text is
    unavailable/unusable but the leaf count is known.
    """
    hints = hints or {}
    total = hints.get("page_count")
    texts = None
    url = hints.get("full_text_url") or ""
    if url:
        try:
            text, _final, _status = (fetcher or _fetch_archive_text)(url)
            leaves = split_archive_ocr_pages(
                text, expected_pages=total)
            if leaves:
                texts = leaves
                total = total or len(leaves)
        except Exception:
            texts = None
    if not total:
        return None
    return suggest_body_sample(
        total, texts, span=5, source_language=source_language or "hindi",
        source="Archive OCR" if texts else "Archive metadata")


def resolve_sample_options(options: dict, *, url: str | None = None,
                           pdf_bytes: bytes | None = None) -> dict:
    """Resolve Sample+blank Pages to a visible body sample.

    Explicit Pages are respected.  Archive URLs use Archive OCR
    leaves (Sandhya -> 5-9); local PDFs use the text layer or the
    labelled heuristic.  When no suggestion is possible, raise with
    Web UI instructions instead of silently sampling pages 1-5
    (front matter) or the full book.
    """
    if not options.get("sample") or options.get(
            "conversion_mode") == "telugu-text":
        return options
    stale_front = str(options.get("pages") or "").strip() in {
        "1-5", "1 - 5", "1,2,3,4,5"}
    if options.get("pages") and not stale_front:
        options["sample_reason"] = options.get("sample_reason") or (
            f"Explicit sample Pages {options['pages']} entered in "
            "the Web UI.")
        return options
    rec = None
    if url:
        resolved = resolve_pdf_url(url)
        hints = resolved.get("archive") or {}
        if hints:
            rec = archive_body_sample(
                hints, source_language=options.get("source_language")
                or hints.get("language_hint") or "hindi")
    elif pdf_bytes:
        import tempfile as _tempfile
        with _tempfile.NamedTemporaryFile(
                suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = Path(tmp.name)
        try:
            rec = (analyze_pdf(tmp_path) or {}).get(
                "sample_recommendation")
        finally:
            tmp_path.unlink(missing_ok=True)
    if not rec or not rec.get("page_spec"):
        raise ValueError(
            "Sample is ticked but Pages is blank and no body sample "
            "could be auto-selected. Run Pre-check (it auto-fills "
            "Pages with a body sample to verify), or enter explicit "
            "body Pages such as 5-9. Sample no longer silently "
            "means pages 1-5 (cover/front matter).")
    if stale_front and rec["page_spec"] == "1-5":
        options["sample_reason"] = options.get("sample_reason") or (
            "Explicit sample Pages 1-5 entered in the Web UI "
            "(body starts on page 1).")
        return options
    options["pages"] = rec["page_spec"]
    options["sample_reason"] = (
        (f"Stale sample Pages 1-5 replaced with body sample "
         f"{rec['page_spec']}. " if stale_front else "")
        + (rec.get("reason") or
           f"Auto body sample pages {rec['page_spec']}."))
    return options

def download_pdf(url: str, dest: Path, progress=None) -> int:
    """Stream a PDF to disk, reporting (downloaded, total_or_None)."""
    _assert_public_url(url)
    request = urllib.request.Request(
        url, headers={"User-Agent": "telugu-book-local/0.1"})
    downloaded = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as resp:
        final_url = resp.geturl()
        _assert_public_url(final_url)
        total = int(resp.headers.get("Content-Length") or 0) or None
        with tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > MAX_DOWNLOAD_BYTES:
                    raise ValueError("PDF is larger than the 2 GB safety limit")
                fh.write(chunk)
                if progress:
                    progress(downloaded, total)
    with tmp.open("rb") as fh:
        magic = fh.read(5)
    if magic != b"%PDF-":
        tmp.unlink(missing_ok=True)
        raise ValueError("Downloaded file is not a PDF (check the URL)")
    tmp.replace(dest)
    return downloaded


# --------------------------------------------------------------------------
# Chat retrieval over the processed file
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "what", "which",
    "who", "how", "why", "when", "where", "does", "do", "did", "tell", "me",
    "about", "explain", "meaning", "verse", "chapter", "page", "book",
}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1]


REVIEW_FIELDS = ("devanagari", "telugu", "pratipadartha", "tatparyam",
                 "summary", "bhavam", "note", "source_text", "translation")


def load_review_overrides(job_dir: Path) -> dict:
    path = job_dir / "output" / "review-overrides.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_review_override(job_dir: Path, verse_id: str, fields: dict) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", verse_id or ""):
        raise ValueError("Invalid verse id")
    overrides = load_review_overrides(job_dir)
    edit = {k: str(fields.get(k) or "") for k in REVIEW_FIELDS}
    edit["reviewed"] = bool(fields.get("reviewed"))
    overrides[verse_id] = edit
    path = job_dir / "output" / "review-overrides.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(overrides, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)
    return edit


def load_processed_chunks(job_dir: Path,
                          output_name: str = "telugu-book") -> list[dict]:
    """Verses + corrected page text from a finished job, as chat sources."""
    chunks: list[dict] = []
    output = job_dir / "output"
    checkpoint = output / f".checkpoint-{output_name}"
    if not (checkpoint / "verses").is_dir():
        # Jobs created before output names were configurable, or a name
        # changed before a rebuild: fall back to any checkpoint present.
        candidates = [d for d in output.glob(".checkpoint-*")
                      if (d / "verses").is_dir()] if output.is_dir() else []
        if candidates:
            checkpoint = max(candidates, key=lambda d: d.stat().st_mtime)
            output_name = checkpoint.name.removeprefix(".checkpoint-")
    verses_dir = checkpoint / "verses"
    if verses_dir.is_dir():
        for path in sorted(verses_dir.glob("*.json")):
            try:
                v = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            pratipadartha = "; ".join(
                f"{w.get('word', '')} = {w.get('meaning', '')}"
                for w in v.get("pratipadartha", []) if isinstance(w, dict))
            _parts = [
                v.get("source_text", ""), v.get("devanagari", ""),
                v.get("translation", ""), v.get("telugu", ""), pratipadartha,
                v.get("tatparyam", ""), v.get("summary", ""), v.get("bhavam", ""), v.get("note", ""),
            ]
            text = "\n".join(dict.fromkeys(x for x in _parts if x))
            if text.strip():
                chunks.append({
                    "fields": {
                        "source_language": v.get("source_language", ""),
                        "kind": v.get("kind", ""),
                        "devanagari": v.get("devanagari", ""),
                        "telugu": v.get("telugu", ""),
                        "source_text": v.get("source_text", ""),
                        "translation": v.get("translation", ""),
                        "pratipadartha": pratipadartha,
                        "tatparyam": v.get("tatparyam", ""),
                        "summary": v.get("summary", ""),
                        "bhavam": v.get("bhavam", ""),
                        "note": v.get("note", ""),
                        "timestamp_label": v.get("timestamp_label", ""),
                    },
                    "id": v.get("id", path.stem),
                    "has_image": bool(v.get("image_path")) or (
                        checkpoint / "images"
                        / f"{v.get('id', path.stem)}.png").exists(),
                    "image_prompt": v.get("image_prompt") or "",
                    "image_caption": v.get("image_caption") or "",
                    "quality_flags": v.get("quality_flags") or [],
                    "label": (
                        f"Paragraph {v.get('global_index') or v.get('number')} "
                        f"[YouTube {v.get('timestamp_label')}]"
                        if v.get('timestamp_label')
                        else f"Paragraph {v.get('global_index') or v.get('number')} "
                        f"(PDF page {v.get('source_page')})"
                        if v.get('kind') == 'paragraph'
                        or v.get('source_language') in {
                            'hindi', 'english', 'telugu-text'}
                        else f"Verse {v.get('number') or v.get('global_index')} "
                        f"(PDF page {v.get('source_page')})"),
                    "timestamp_label": v.get("timestamp_label", ""),
                    "source_url": v.get("source_url", ""),
                    "text": text,
                })
    if any(c.get("timestamp_label") for c in chunks):
        return chunks
    corrected = output / f"{output_name}.corrected.txt"
    if not corrected.exists():
        corrected = output / "telugu-book.corrected.txt"
    if corrected.exists():
        raw = corrected.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(r"--- page (\d+) ---\n(.*?)(?=\n--- page |\Z)",
                                 raw, re.DOTALL):
            text = match.group(2).strip()
            if text:
                chunks.append({"id": f"page-{match.group(1)}",
                               "label": f"PDF page {match.group(1)} (corrected OCR)",
                               "text": text[:6000]})
    return chunks


def retrieve(chunks: list[dict], question: str, limit: int = 6) -> list[dict]:
    query = [t for t in _tokens(question) if t not in _STOP]
    if not query or not chunks:
        return chunks[:limit]
    scored = []
    for chunk in chunks:
        haystack = chunk["text"].lower()
        score = sum(haystack.count(token) for token in query)
        # Exact phrase / verse-number mentions should win decisively.
        if question.strip().lower() in haystack:
            score += 10
        scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    best = [chunk for score, chunk in scored if score > 0][:limit]
    return best or chunks[:limit]


def answer_question(job: dict, job_dir: Path, question: str, llm) -> dict:
    search_started = time.perf_counter()
    chunks = load_processed_chunks(
        job_dir, (job.get("options") or {}).get("output_name") or "telugu-book")
    if not chunks:
        raise ValueError("No processed text found for this job yet")
    sources = retrieve(chunks, question)
    search_seconds = time.perf_counter() - search_started
    context = "\n\n".join(f"[{s['label']}]\n{s['text']}" for s in sources)
    history = job.get("chat", [])[-6:]
    history_text = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in history)
    system = (
        "You are a careful assistant answering questions about one processed "
        "book. Answer ONLY from the provided excerpts of that book. Cite the "
        "source label in square brackets for every claim, e.g. [Verse 5 "
        "(PDF page 107)] or [Paragraph 5 (PDF page 107)]. If the excerpts "
        "do not contain the answer, say so "
        "plainly instead of guessing. Reply in the language of the question "
        "(Telugu, Hindi, Sanskrit or English). Meanings in the excerpts are "
        "machine-generated drafts; mention that only if asked about accuracy."
    )
    prompt = (
        f"Book: {job.get('title')}\n\nExcerpts:\n{context}\n\n"
        + (f"Recent chat:\n{history_text}\n\n" if history_text else "")
        + f"Question: {question}"
    )
    model_started = time.perf_counter()
    answer = generate_local(llm, system, prompt, temperature=0.2,
                            max_tokens=1200, context_tokens=8192)
    model_seconds = time.perf_counter() - model_started
    stats = getattr(llm, "last_stats", None) or {}
    output_tokens = int(stats.get("output_tokens") or 0)
    timing = {
        "search_seconds": round(search_seconds, 2),
        "model_seconds": round(model_seconds, 2),
        "total_seconds": round(search_seconds + model_seconds, 2),
        "prompt_tokens": int(stats.get("prompt_tokens") or 0),
        "output_tokens": output_tokens,
        "tokens_per_second": (round(output_tokens / model_seconds, 1)
                              if output_tokens and model_seconds > 0 else None),
        "sources_used": len(sources),
    }
    return {"answer": answer, "timing": timing,
            "sources": [{"id": s["id"], "label": s["label"]} for s in sources]}


# --------------------------------------------------------------------------
# Jobs: persistence, live events, progress parsing
# --------------------------------------------------------------------------

def _page_set(spec: str | None) -> set[int] | None:
    """Parse a page spec; None means the full book."""
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                start, end = int(start_s), int(end_s)
                if start < 1 or end < start:
                    raise ValueError
                pages.update(range(start, end + 1))
            else:
                page = int(part)
                if page < 1:
                    raise ValueError
                pages.add(page)
        except ValueError:
            raise ValueError(f"Invalid page range {part!r}; use e.g. 35-39")
    if not pages:
        raise ValueError("Enter pages to add, e.g. 35-39")
    return pages


def merge_page_specs(existing: str | None, additional: str | None) -> str | None:
    """Union of page selections; None means full book.

    Adding pages to an existing job keeps one combined book: checkpoints
    for already-processed pages/verses are reused and only new pages run.
    """
    existing_set = _page_set(existing)
    if existing_set is None:
        return None
    additional_set = _page_set(additional)
    if additional_set is None:
        return None
    merged = sorted(existing_set | additional_set)
    ranges: list[str] = []
    start = previous = merged[0]
    for page in merged[1:]:
        if page == previous + 1:
            previous = page
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = page
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def front_matter_sample_info(job: dict) -> dict | None:
    """Detect a sample job trapped on front-matter pages (e.g. 1-5).

    Returns selected/suggested body pages + completeness warnings, or
    None.  A done/interrupted sample whose selection is only the
    first pages and whose report warns it is front matter (or which
    is still ticked Sample on pages 1-5) must offer one-click body
    pages instead of silently rerunning the same front matter.
    """
    options = job.get("options") or {}
    if (options.get("conversion_mode") == "telugu-text"
            or job.get("source_type") in {"website", "youtube"}):
        return None
    try:
        pages = _page_set(options.get("pages"))
    except ValueError:
        return None
    if not pages or min(pages) != 1:
        return None
    report = job.get("report") or {}
    completeness = report.get("completeness") or {}
    warnings = list(completeness.get("warnings") or [])
    front_warning = any("front matter" in w for w in warnings)
    if not front_warning and not (
            options.get("sample") and max(pages) <= 5):
        return None
    total = report.get("total_pages") or (
        job.get("archive_hints") or {}).get("page_count")
    body_pages = completeness.get("body_pages") or []
    start = body_pages[0] if body_pages else max(pages)
    if total and start > total:
        return None
    end = start + 4
    if total:
        end = min(end, int(total))
    suggested = f"{start}-{end}" if end > start else str(start)
    if _page_set(suggested) <= pages:
        return None
    return {
        "selected_pages": options.get("pages"),
        "suggested_body_pages": suggested,
        "total_pages": total,
        "warnings": warnings,
        "warning": (
            f"This job's selection is pages {options.get('pages')} "
            f"(front matter plus at most the first body page), not a "
            f"body sample. Process body sample {suggested} in this "
            "same job (checkpoints reused) to judge body quality."),
        "build": report.get("build"),
    }


# --------------------------------------------------------------------------
# Web job options: every user-facing CLI/Config option, stored per job.
# The browser is the primary interface; these helpers are the single
# server-side validation/normalisation path for create, Resume and
# Process-more-pages so the three can never drift apart.
# --------------------------------------------------------------------------

_BOOL_TRUE = {"1", "true", "on", "yes"}
_BOOL_FALSE = {"0", "false", "off", "no", ""}

# Options that identify a job's checkpoints/output files. They are chosen
# at creation and shown read-only afterwards; changing them mid-job would
# orphan checkpoints, chat sources and downloads.
IMMUTABLE_JOB_OPTIONS = ("source_language", "output_name",
                         "conversion_mode")


def _default_web_options() -> dict:
    cfg = Config()
    return {
        "title": None,
        "subtitle": None,
        "source_note": None,
        "introduction": None,
        "pages": None,
        "sample": False,
        "sample_reason": None,
        "max_verses": None,
        "output_name": cfg.output_name,
        "source_language": cfg.source_language,
        "conversion_mode": cfg.conversion_mode,
        "scanned_pdf_quality": cfg.scanned_pdf_quality,
        "scanned_ocr_language": cfg.scanned_ocr_language,
        "scanned_source_kind": cfg.scanned_source_kind,
        "scanned_outputs": list(cfg.scanned_outputs),
        "scanned_cleanup": cfg.scanned_cleanup,
        "scanned_remove_blank": cfg.scanned_remove_blank,
        "scanned_remove_duplicates": cfg.scanned_remove_duplicates,
        "scanned_crop_margins": cfg.scanned_crop_margins,
        "scanned_deskew": cfg.scanned_deskew,
        "scanned_remove_header_footer": cfg.scanned_remove_header_footer,
        "scanned_spellcheck": cfg.scanned_spellcheck,
        "scanned_preserve_tables": cfg.scanned_preserve_tables,
        "scanned_rename_by_title": cfg.scanned_rename_by_title,
        "scanned_bookmarks": cfg.scanned_bookmarks,
        "scanned_sample_gate": cfg.scanned_sample_gate,
        "scanned_allow_garbage": cfg.scanned_allow_garbage,
        "scanned_sample_approved": cfg.scanned_sample_approved,
        "scanned_ocr_psm": cfg.scanned_ocr_psm,
        "model": None,  # filled from installed Ollama models
        "correction_model": None,
        "review_model": None,
        "vision_model": None, "surya_ocr": False,
        "quality_model": None,
        "workers": cfg.workers,
        "images": cfg.images,
        "image_frequency": cfg.image_frequency,
        "image_every": cfg.image_every,
        "image_model": cfg.image_model,
        "image_size": cfg.image_size,
        "image_style": cfg.image_style,
        "ocr": cfg.ocr,
        "force_ocr": cfg.force_ocr,
        "ocr_langs": None,  # blank = automatic for the source language
        "archive_ocr_mode": cfg.archive_ocr_mode,
        "ocr_correction": cfg.ocr_correction,
        "preprocess": cfg.preprocess,
        "split_spreads": cfg.split_spreads,
        "dpi": cfg.dpi,
        "ocr_only": cfg.ocr_only,
        "quality_review": cfg.quality_review,
        "generation_mode": cfg.generation_mode,
        "review_mode": cfg.review_mode,
        "think": cfg.think,
        "summary_min_words": None,
        "show_devanagari": cfg.show_devanagari,
        "llm_backend": cfg.llm_backend,
        "llm_url": cfg.llm_url,
        "llm_timeout": cfg.llm_timeout,
        "llm_retries": cfg.llm_retries,
        "telugu_font": cfg.telugu_font,
        "devanagari_font": cfg.devanagari_font,
        "retry_failed": True,
        "fresh_restart": False,
        "website_crawl": False,
        "website_max_chapters": 60,
        "include_glossary": True,
        "youtube_use_captions": cfg.youtube_use_captions,
        "youtube_transcription_engine": cfg.youtube_transcription_engine,
        "youtube_transcription_model": cfg.youtube_transcription_model,
        "youtube_show_timestamps": cfg.youtube_show_timestamps,
        "youtube_cleanup_transcript": cfg.youtube_cleanup_transcript,
        "youtube_max_videos": cfg.youtube_max_videos,
        "youtube_section_minutes": cfg.youtube_section_minutes,
        "youtube_sample_minutes": cfg.youtube_sample_minutes,
    }


def _bool_from(value, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    text = str(value).strip().lower()
    if text in _BOOL_TRUE:
        return True
    if text in _BOOL_FALSE:
        return False
    raise ValueError(f"{label} must be on or off")


def _int_from(value, label: str, low: int, high: int) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        number = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a whole number") from None
    if not low <= number <= high:
        raise ValueError(f"{label} must be between {low} and {high}")
    return number


def _optional_int_from(value, label: str, low: int, high: int):
    if value is None or str(value).strip() == "":
        return None
    return _int_from(value, label, low, high)


def _text_from(value, label: str, limit: int = 500):
    text = "" if value is None else str(value).strip()
    if len(text) > limit:
        raise ValueError(f"{label} is too long (maximum {limit} characters)")
    return text or None


def _model_from(value, label: str):
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    if len(text) > 200 or any(ch.isspace() for ch in text):
        raise ValueError(f"{label} name is invalid")
    return text


def _choice_from(value, label: str, choices: set[str]) -> str:
    text = str(value or "").strip().lower()
    if text not in choices:
        raise ValueError(f"{label} must be one of: {', '.join(sorted(choices))}")
    return text


def _options_from(fields: dict, existing: dict | None = None) -> dict:
    """Validate/normalise web options, filling defaults or existing values.

    Unknown keys are ignored (job bookkeeping such as checkpoint_models is
    preserved by the caller). Raises ValueError with a user-facing message.
    """
    fields = dict(fields or {})
    merged = _default_web_options()
    if existing:
        for key in merged:
            if key in existing:
                merged[key] = existing[key]
    for key in merged:
        if key in fields:
            merged[key] = fields[key]
    # Existing jobs keep their stored image model, but an untouched old
    # default style is upgraded to the Hindu-authentic default.  A style
    # the user edited is preserved exactly.
    if str(merged.get("image_style") or "").strip() == LEGACY_IMAGE_STYLE:
        merged["image_style"] = DEFAULT_IMAGE_STYLE

    options = {
        "title": _text_from(merged["title"], "Book title"),
        "subtitle": _text_from(merged["subtitle"], "Subtitle"),
        "source_note": _text_from(merged["source_note"], "Source note", 2000),
        "introduction": _text_from(
            merged["introduction"], "Introduction", 20000),
        "pages": _text_from(merged["pages"], "Pages", 200),
        "sample": _bool_from(merged["sample"], "Sample mode"),
        "sample_reason": _text_from(
            merged.get("sample_reason"), "Sample reason", 500),
        "max_verses": _optional_int_from(
            merged["max_verses"], "Maximum verses/paragraphs", 1, 100000),
        "output_name": _text_from(
            merged["output_name"], "Output file name", 80) or "telugu-book",
        "source_language": normalize_source_language(
            merged["source_language"]),
        "conversion_mode": _choice_from(
            merged.get("conversion_mode") or "book", "Conversion mode",
            {"book", "telugu-text"}),
        "scanned_pdf_quality": _choice_from(
            merged.get("scanned_pdf_quality") or "balanced",
            "Scanned PDF quality", {"balanced", "smaller", "best"}),
        "scanned_ocr_language": _choice_from(
            merged.get("scanned_ocr_language") or "telugu",
            "Scanned OCR language", set(SCANNED_OCR_LANGUAGES)),
        "scanned_source_kind": _choice_from(
            merged.get("scanned_source_kind") or "printed",
            "Scanned source kind", set(SCANNED_SOURCE_KINDS)),
        "scanned_outputs": list(normalize_scanned_outputs(
            merged.get("scanned_outputs"))),
        "scanned_cleanup": _choice_from(
            merged.get("scanned_cleanup") or "none",
            "Scanned cleanup", {"none", "enhance", "bw"}),
        "scanned_remove_blank": _bool_from(merged.get("scanned_remove_blank", False), "scanned_remove_blank"),
        "scanned_remove_duplicates": _bool_from(merged.get("scanned_remove_duplicates", False), "scanned_remove_duplicates"),
        "scanned_crop_margins": _bool_from(merged.get("scanned_crop_margins", False), "scanned_crop_margins"),
        "scanned_deskew": _bool_from(merged.get("scanned_deskew", False), "scanned_deskew"),
        "scanned_remove_header_footer": _bool_from(merged.get("scanned_remove_header_footer", False), "scanned_remove_header_footer"),
        "scanned_spellcheck": _bool_from(merged.get("scanned_spellcheck", False), "scanned_spellcheck"),
        "scanned_preserve_tables": _bool_from(merged.get("scanned_preserve_tables", False), "scanned_preserve_tables"),
        "scanned_rename_by_title": _bool_from(merged.get("scanned_rename_by_title", False), "scanned_rename_by_title"),
        "scanned_bookmarks": _bool_from(merged.get("scanned_bookmarks", False), "scanned_bookmarks"),
        "scanned_sample_gate": _bool_from(merged.get("scanned_sample_gate", True), "OCR sample quality gate"),
        "scanned_allow_garbage": _bool_from(merged.get("scanned_allow_garbage", False), "Allow garbage OCR"),
        "scanned_sample_approved": _bool_from(merged.get("scanned_sample_approved", False), "Sample approved"),
        "scanned_ocr_psm": _int_from(merged.get("scanned_ocr_psm", 3), "Scanned OCR PSM", 3, 6),
        "model": _model_from(merged["model"], "Local model")
                 or default_model(),
        "correction_model": _model_from(
            merged["correction_model"], "Correction model"),
        "review_model": _model_from(merged["review_model"], "Review model"),
        "vision_model": _model_from(merged["vision_model"], "Vision model"),
        "surya_ocr": _bool_from(merged.get("surya_ocr", False), "Surya OCR"),
        "quality_model": _model_from(merged["quality_model"], "Quality model"),
        "workers": _int_from(merged["workers"], "Parallel workers", 1, 64),
        "images": _bool_from(merged["images"], "Images"),
        "image_frequency": _choice_from(
            merged["image_frequency"], "Image frequency",
            {"scene", "chapter", "verse", "section"}),
        "image_every": _int_from(
            merged["image_every"], "Image every N verses/paragraphs", 1, 100),
        "image_model": _text_from(
            merged["image_model"], "Image model", 300) or "",
        "image_size": _int_from(merged["image_size"], "Image size", 256, 2048),
        "image_style": _text_from(
            merged["image_style"], "Image style", 2000) or "",
        "ocr": _bool_from(merged["ocr"], "OCR"),
        "force_ocr": _bool_from(merged["force_ocr"], "Force OCR"),
        "ocr_langs": _text_from(merged["ocr_langs"], "OCR languages", 100),
        "archive_ocr_mode": _choice_from(
            merged.get("archive_ocr_mode") or "auto", "Archive OCR",
            {"auto", "prefer", "off"}),
        "ocr_correction": _bool_from(
            merged["ocr_correction"], "OCR correction"),
        "preprocess": _bool_from(merged["preprocess"], "Scan preprocessing"),
        "split_spreads": _choice_from(
            merged["split_spreads"], "Split two-page spreads",
            {"auto", "always", "never"}),
        "dpi": _int_from(merged["dpi"], "Scan DPI", 150, 600),
        "ocr_only": _bool_from(merged["ocr_only"], "OCR only"),
        "quality_review": _bool_from(
            merged["quality_review"], "Quality review"),
        "generation_mode": _choice_from(
            merged.get("generation_mode") or "single", "Generation mode",
            {"single", "multi"}),
        "review_mode": _choice_from(
            merged.get("review_mode") or "flagged", "Review mode",
            {"flagged", "full", "none"}),
        "think": _bool_from(merged["think"], "Model thinking"),
        "summary_min_words": _optional_int_from(
            merged["summary_min_words"], "Summary minimum words", 1, 10000),
        "show_devanagari": _bool_from(
            merged["show_devanagari"], "Show Devanagari original"),
        "llm_backend": _choice_from(
            merged["llm_backend"], "Local LLM backend",
            {"ollama", "llamacpp"}),
        "llm_url": _text_from(merged["llm_url"], "Local LLM URL", 300) or "",
        "llm_timeout": _int_from(
            merged["llm_timeout"], "LLM timeout (seconds)", 10, 7200),
        "llm_retries": _int_from(merged["llm_retries"], "LLM retries", 0, 10),
        "telugu_font": _text_from(merged["telugu_font"], "Telugu font", 100)
                       or "Noto Serif Telugu",
        "devanagari_font": _text_from(
            merged["devanagari_font"], "Devanagari font", 100)
            or "Noto Serif Devanagari",
        "retry_failed": _bool_from(merged["retry_failed"], "Retry failed"),
        "fresh_restart": _bool_from(
            merged["fresh_restart"], "Fresh restart"),
        "website_crawl": _bool_from(
            merged.get("website_crawl", False), "Multi-chapter website"),
        "website_max_chapters": _int_from(
            merged.get("website_max_chapters", 60),
            "Maximum website chapters", 1, 500),
        "include_glossary": _bool_from(
            merged.get("include_glossary", True), "Glossary appendix"),
        "youtube_use_captions": _bool_from(
            merged.get("youtube_use_captions", False),
            "YouTube captions fast path"),
        "youtube_transcription_engine": _choice_from(
            merged.get("youtube_transcription_engine") or "auto",
            "YouTube transcription engine",
            {"auto", "mlx-whisper", "faster-whisper", "openai-whisper"}),
        "youtube_transcription_model": _choice_from(
            merged.get("youtube_transcription_model") or "large-v3",
            "YouTube transcription model", set(TRANSCRIPTION_MODELS)),
        "youtube_show_timestamps": _bool_from(
            merged.get("youtube_show_timestamps", False),
            "Show YouTube timestamps"),
        "youtube_cleanup_transcript": _bool_from(
            merged.get("youtube_cleanup_transcript", True),
            "Clean up YouTube transcript"),
        "youtube_max_videos": _int_from(
            merged.get("youtube_max_videos", 20),
            "Maximum playlist videos", 1, 100),
        "youtube_section_minutes": _int_from(
            merged.get("youtube_section_minutes", 10),
            "YouTube section minutes", 1, 120),
        "youtube_sample_minutes": _int_from(
            merged.get("youtube_sample_minutes", 10),
            "YouTube sample minutes", 1, 180),
    }
    if options["conversion_mode"] == "telugu-text":
        # Plain scanned OCR conversion, distinct from verse mode.
        # .19: Vision OCR (gemma4:26b) is the default engine for
        # scanned Telugu old print; text-only correction is OFF by
        # default because it corrupts bad OCR further (.18 sample).
        # Explicit fields (stored jobs / UI choices) always win.
        # .48: "explicit" must include the stored job's options,
        # not only this call's fields -- _config_from_options and
        # _process renormalise with fields={} + existing=stored,
        # so checking fields alone erased every stored choice on
        # every run: constrained correction ON (the scanned UI
        # default, "keep ticked with Surya + Vision voting") was
        # silently forced OFF in the pipeline config (and then
        # saved back as False), while Vision/Surya explicitly
        # unticked at creation were silently forced back ON.
        # Defaults below now apply only when neither the caller
        # nor the stored job ever set the option.
        _explicit = set(fields) | set(existing or {})
        _hw = options["scanned_source_kind"] in ("handwritten", "mixed")
        if "vision_model" not in _explicit and (_hw or
                options["scanned_ocr_language"] in (
                    "telugu", "telugu-english", "auto")):
            options["vision_model"] = "gemma4:26b"
        if "surya_ocr" not in _explicit and (_hw or
                options["scanned_ocr_language"] in (
                    "telugu", "telugu-english", "auto")) and surya_available():
            options["surya_ocr"] = True
        if "ocr_correction" not in _explicit:
            options["ocr_correction"] = False
        options["source_language"] = "telugu"
        options["ocr_langs"] = SCANNED_OCR_LANGUAGES[
            options["scanned_ocr_language"]]
        options["images"] = False
        options["include_glossary"] = False
        options["quality_model"] = None
        options["review_model"] = None
    # Legacy jobs stored only quality_review: False meant no review.
    # New UI sends review_mode; keep the bool in sync either way.
    if "review_mode" not in fields and not options["quality_review"]:
        options["review_mode"] = "none"
    options["quality_review"] = options["review_mode"] != "none"
    if options["pages"]:
        _page_set(options["pages"])  # raises a clear message if invalid
    if options["sample"] and not options["pages"]:
        if options["conversion_mode"] == "telugu-text":
            # Scanned Text-PDF sample: first pages are the point
            # (check OCR look/size); the UI fills Pages visibly.
            options["pages"] = "1-5"
            options["sample_reason"] = options.get("sample_reason") or (
                "Scanned Text-PDF sample: pages 1-5.")
        # Book sample with blank Pages is resolved visibly before
        # job creation (Pre-check auto-fills Pages, or the create
        # handler auto-selects a body sample and records the
        # reason).  It must never silently mean pages 1-5 here:
        # that kept sampling cover/front matter (Sandhya).
    if (existing is None and options["sample"]
            and options["output_name"] == "telugu-book"):
        # Creation only (.47): output_name is immutable for an
        # existing job (IMMUTABLE_JOB_OPTIONS, shown read-only in
        # Resume settings) because the checkpoint dir and every
        # download name derive from it.  Renaming on a Sample
        # Resume of a full-book job (Chandrika: telugu-book ->
        # telugu-book-sample) orphaned its .checkpoint-telugu-book
        # checkpoints, and the rename never reverted, so the
        # following full Resume ran in the sample checkpoint dir
        # and wrote the full book under a "-sample" name.
        options["output_name"] = "telugu-book-sample"
    if options["force_ocr"] and not options["ocr"]:
        raise ValueError(
            "Force OCR needs OCR switched on; turn OCR on or Force OCR off")
    if options["vision_model"] and not options["ocr"]:
        raise ValueError(
            "Vision OCR needs OCR switched on; turn OCR on or choose "
            "Vision model: None")
    if options["llm_backend"] == "llamacpp" and options["llm_url"] in {
            "", "http://127.0.0.1:11434"}:
        options["llm_url"] = "http://127.0.0.1:8080"
    if options["llm_backend"] == "ollama" and not options["llm_url"]:
        options["llm_url"] = "http://127.0.0.1:11434"
    # Final shared validation (output name, OCR languages, local-only URL,
    # image fields, ranges) exactly as the pipeline will apply it.
    Config(
        output_name=options["output_name"],
        # Auto resolves after website extraction; validate as Sanskrit.
        source_language=("sanskrit" if options["source_language"] == "auto"
                         else options["source_language"]),
        conversion_mode=options["conversion_mode"],
        scanned_pdf_quality=options["scanned_pdf_quality"],
        scanned_ocr_language=options["scanned_ocr_language"],
        scanned_source_kind=options["scanned_source_kind"],
        scanned_outputs=tuple(options["scanned_outputs"]),
        scanned_cleanup=options["scanned_cleanup"],
        scanned_remove_blank=options["scanned_remove_blank"],
        scanned_remove_duplicates=options["scanned_remove_duplicates"],
        scanned_crop_margins=options["scanned_crop_margins"],
        scanned_deskew=options["scanned_deskew"],
        scanned_remove_header_footer=options["scanned_remove_header_footer"],
        scanned_spellcheck=options["scanned_spellcheck"],
        scanned_preserve_tables=options["scanned_preserve_tables"],
        scanned_rename_by_title=options["scanned_rename_by_title"],
        scanned_bookmarks=options["scanned_bookmarks"],
        scanned_sample_gate=options["scanned_sample_gate"],
        scanned_allow_garbage=options["scanned_allow_garbage"],
        scanned_sample_approved=options.get("scanned_sample_approved", False),
        scanned_ocr_psm=options["scanned_ocr_psm"],
        ocr_langs=options["ocr_langs"],
        archive_ocr_mode=options["archive_ocr_mode"],
        dpi=options["dpi"], workers=options["workers"],
        image_frequency=options["image_frequency"],
        image_every=options["image_every"],
        image_model=options["image_model"],
        image_size=options["image_size"],
        image_style=options["image_style"],
        images=options["images"],
        summary_min_words=options["summary_min_words"],
        max_verses=options["max_verses"],
        llm_backend=options["llm_backend"], llm_model=options["model"],
        llm_url=options["llm_url"], llm_timeout=options["llm_timeout"],
        llm_retries=options["llm_retries"],
        quality_model=options["quality_model"],
        correction_model=options["correction_model"],
        vision_model=options["vision_model"], surya_ocr=options["surya_ocr"],
        review_model=options["review_model"],
        split_spreads=options["split_spreads"],
        generation_mode=options["generation_mode"],
        review_mode=options["review_mode"],
        quality_review=options["quality_review"],
        youtube_use_captions=options["youtube_use_captions"],
        youtube_transcription_engine=options[
            "youtube_transcription_engine"],
        youtube_transcription_model=options["youtube_transcription_model"],
        youtube_show_timestamps=options["youtube_show_timestamps"],
        youtube_cleanup_transcript=options["youtube_cleanup_transcript"],
        youtube_max_videos=options["youtube_max_videos"],
        youtube_section_minutes=options["youtube_section_minutes"],
        youtube_sample_minutes=options["youtube_sample_minutes"],
    ).validate()
    return options


def _config_from_options(job: dict, job_dir: Path) -> Config:
    """Build the pipeline Config from a job's stored web options."""
    options = _options_from({}, existing=job.get("options") or {})
    is_website = job.get("source_type") in {"website", "import"}
    is_youtube = job.get("source_type") == "youtube"
    return Config(
        input_pdf=None if (is_website or is_youtube)
        else job_dir / "input.pdf",
        input_website=(job_dir / "website.json") if is_website else None,
        website_url=(job.get("source_url") if job.get("source_type") == "website" else None),
        youtube_url=job.get("source_url") if is_youtube else None,
        youtube_use_captions=options["youtube_use_captions"],
        youtube_transcription_engine=options[
            "youtube_transcription_engine"],
        youtube_transcription_model=options["youtube_transcription_model"],
        youtube_show_timestamps=options["youtube_show_timestamps"],
        youtube_cleanup_transcript=options["youtube_cleanup_transcript"],
        youtube_max_videos=options["youtube_max_videos"],
        youtube_section_minutes=options["youtube_section_minutes"],
        youtube_sample_minutes=options["youtube_sample_minutes"],
        sample_mode=bool(options["sample"]),
        sample_reason=options.get("sample_reason") or "",
        output_dir=job_dir / "output",
        output_name=options["output_name"],
        title=options["title"] or (None if is_youtube
                                   else job.get("title")),
        subtitle=options["subtitle"],
        source_note=options["source_note"],
        introduction=options["introduction"],
        pages=None if is_youtube else options["pages"],
        dpi=options["dpi"],
        source_language=options["source_language"],
        conversion_mode=options["conversion_mode"],
        scanned_pdf_quality=options["scanned_pdf_quality"],
        scanned_ocr_language=options["scanned_ocr_language"],
        scanned_source_kind=options["scanned_source_kind"],
        scanned_outputs=tuple(options["scanned_outputs"]),
        scanned_cleanup=options["scanned_cleanup"],
        scanned_remove_blank=options["scanned_remove_blank"],
        scanned_remove_duplicates=options["scanned_remove_duplicates"],
        scanned_crop_margins=options["scanned_crop_margins"],
        scanned_deskew=options["scanned_deskew"],
        scanned_remove_header_footer=options["scanned_remove_header_footer"],
        scanned_spellcheck=options["scanned_spellcheck"],
        scanned_preserve_tables=options["scanned_preserve_tables"],
        scanned_rename_by_title=options["scanned_rename_by_title"],
        scanned_bookmarks=options["scanned_bookmarks"],
        scanned_sample_gate=options["scanned_sample_gate"],
        scanned_allow_garbage=options["scanned_allow_garbage"],
        scanned_sample_approved=options.get("scanned_sample_approved", False),
        scanned_ocr_psm=options["scanned_ocr_psm"],
        ocr=options["ocr"],
        force_ocr=options["force_ocr"],
        ocr_langs=options["ocr_langs"],
        archive_ocr_mode=options["archive_ocr_mode"],
        archive_text_url=(job.get("archive_hints") or {}).get("full_text_url") or None,
        archive_identifier=(job.get("archive_hints") or {}).get("identifier") or None,
        ocr_correction=options["ocr_correction"],
        preprocess=options["preprocess"],
        split_spreads=options["split_spreads"],
        llm_backend=options["llm_backend"],
        llm_model=options["model"],
        llm_url=options["llm_url"],
        llm_timeout=options["llm_timeout"],
        llm_retries=options["llm_retries"],
        workers=options["workers"],
        keep_completed_on_model_change=bool(
            (job.get("options") or {}).get("keep_completed_on_model_change")),
        previous_llm_models=tuple(
            (job.get("options") or {}).get("checkpoint_models") or []),
        images=options["images"],
        image_frequency=options["image_frequency"],
        image_every=options["image_every"],
        image_model=options["image_model"],
        image_size=options["image_size"],
        image_style=options["image_style"],
        summary_min_words=options["summary_min_words"],
        generation_mode=options["generation_mode"],
        review_mode=options["review_mode"],
        quality_review=options["quality_review"],
        quality_model=options["quality_model"],
        correction_model=options["correction_model"],
        think=options["think"],
        vision_model=options["vision_model"], surya_ocr=options["surya_ocr"],
        review_model=options["review_model"],
        show_devanagari=options["show_devanagari"],
        telugu_font=options["telugu_font"],
        devanagari_font=options["devanagari_font"],
        # Fresh restart is a one-shot web action: archive checkpoints once,
        # then normal Resume behaviour returns (reset by the caller).
        resume=not options["fresh_restart"],
        retry_failed=options["retry_failed"],
        ocr_only=options["ocr_only"],
        max_verses=options["max_verses"],
        website_crawl=options["website_crawl"],
        website_max_chapters=options["website_max_chapters"],
        include_glossary=options["include_glossary"],
        # Telemetry DB lives in web-data (job_dir = web-data/jobs/<id>)
        # so token history survives zip updates preserving web-data.
        telemetry_db_path=job_dir.parent.parent / "telemetry.db",
        job_id=job.get("id") or "",
        job_title=job.get("title") or "",
        source_type=job.get("source_type") or "",
        operation=job.get("operation") or "process",
        processing_preset=str(
            (job.get("options") or {}).get("processing_preset") or ""),
    )


class JobManager:
    def __init__(self, data_dir: Path, pipeline_runner=None, llm_factory=None,
                 auto_start_queue: bool = True):
        self.data_dir = Path(data_dir)
        self.jobs_dir = self.data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline_runner = pipeline_runner or run_pipeline
        # None = build the chat LLM from the job's stored backend/URL/model.
        self.llm_factory = llm_factory
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()  # one heavy job at a time (RAM)
        self.jobs: dict[str, dict] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[queue.Queue]] = {}
        self.job_queue = JobQueue(self.data_dir)
        # Local SQLite token telemetry (web-data/telemetry.db):
        # authoritative per-book token totals across the library.
        self.telemetry = TelemetryDB(self.data_dir / "telemetry.db")
        self._queue_worker: threading.Thread | None = None
        self._queue_worker_lock = threading.Lock()
        # Job this process is actually running right now (set by the
        # queue loop around _process). A persisted "running" queue
        # entry that is not this job is stale -- left behind by a
        # previous server process -- and must be recovered, not
        # honoured, or Resume queues forever behind a dead entry.
        self._active_job_id: str | None = None
        self._active_lock = threading.Lock()
        # Resume/start requested for the job that is still running in
        # this process (previous run unwinding): enqueue() dedupes
        # against the running entry, so remember to re-queue it the
        # moment the current run finishes instead of losing the Resume.
        self._pending_reruns: set[str] = set()
        self._audio_stop: dict[str, threading.Event] = {}
        self._load_existing()
        self._sync_telemetry_books()
        # Restart survival + stale-running recovery: queued jobs stay
        # queued and resume in order; a running entry from a dead
        # process is re-queued (Resume was requested) or removed
        # (job interrupted, awaiting Resume) -- never left blocking.
        self._reconcile_queue_on_startup()
        if auto_start_queue and self.job_queue.queued_ids():
            self._ensure_queue_worker()

    # -- persistence -------------------------------------------------------
    def job_dir(self, job_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{12}", job_id or ""):
            raise KeyError(job_id)
        return self.jobs_dir / job_id

    # -- token telemetry ---------------------------------------------------
    def _job_telemetry_meta(self, job: dict) -> dict:
        options = job.get("options") or {}
        return {
            "title": job.get("title") or "",
            "source_type": job.get("source_type") or "",
            "source_language": options.get("source_language") or "",
            "conversion_mode": options.get("conversion_mode") or "book",
            "status": job.get("status") or "",
            "created_at": str(job.get("created_at") or ""),
        }

    def _sync_telemetry_books(self) -> None:
        """Register existing jobs in the telemetry DB; import any
        previous build's token_usage.json aggregate exactly once."""
        try:
            for job in list(self.jobs.values()):
                meta = self._job_telemetry_meta(job)
                checkpoint = self._checkpoint_dir(job)
                if (checkpoint / "token_usage.json").exists():
                    self.telemetry.import_token_usage_json(
                        job["id"], checkpoint, build=APP_BUILD,
                        title=meta["title"],
                        source_type=meta["source_type"],
                        source_language=meta["source_language"],
                        conversion_mode=meta["conversion_mode"])
                self.telemetry.upsert_book(
                    job["id"], checkpoint_dir=str(checkpoint), **meta)
        except Exception:
            pass  # accounting must never break the Web UI

    def _token_usage(self, job: dict) -> dict:
        """DB-authoritative per-book token snapshot (JSON fallback)."""
        checkpoint = self._checkpoint_dir(job)
        try:
            snap = self.telemetry.book_snapshot(job["id"])
            json_snap = read_token_usage(checkpoint)
            json_total = sum(
                (json_snap.get(cat) or {}).get("total_tokens") or 0
                for cat in ("translation", "chat"))
            db_total = 0
            if snap and snap.get("recorded"):
                db_total = sum(
                    (snap.get(cat) or {}).get("total_tokens") or 0
                    for cat in ("translation", "chat"))
            if json_snap.get("recorded") and json_total > db_total:
                # JSON cache ahead of DB (upgrade import, or a DB write
                # failed earlier): import/reconcile the delta once.
                meta = self._job_telemetry_meta(job)
                self.telemetry.import_token_usage_json(
                    job["id"], checkpoint, build=APP_BUILD,
                    title=meta["title"], source_type=meta["source_type"],
                    source_language=meta["source_language"],
                    conversion_mode=meta["conversion_mode"])
                snap = self.telemetry.book_snapshot(job["id"])
            if snap is not None and snap.get("recorded"):
                return snap
            return json_snap
        except Exception:
            return read_token_usage(checkpoint)

    def telemetry_summary(self) -> dict:
        try:
            return self.telemetry.summary()
        except Exception as exc:
            return {"available": False, "error": str(exc)}

    def telemetry_viewer(self, params: dict | None = None) -> dict:
        """Filtered Telemetry Viewer payload (read-only aggregates)."""
        self._sync_telemetry_books()
        payload = self.telemetry.viewer(params or {})
        for section in payload.get("book_sections") or []:
            job = self.jobs.get(section.get("job_id") or "")
            if not job:
                continue
            cover = self._checkpoint_dir(job) / "images" / "cover.png"
            if cover.is_file():
                section["cover_url"] = (
                    f"/api/jobs/{job['id']}/telemetry-cover")
            elif ((job.get("options") or {}).get("conversion_mode")
                    == "telugu-text"
                    and (self.job_dir(job["id"]) / "input.pdf").is_file()):
                section["cover_url"] = (
                    f"/api/jobs/{job['id']}/scanned-thumbnail")
        return payload

    def telemetry_cover(self, job) -> bytes:
        """Small cached JPEG of a book cover for Telemetry cards."""
        cover = self._checkpoint_dir(job) / "images" / "cover.png"
        if not cover.is_file():
            raise ValueError("Cover not available")
        cache = self.job_dir(job["id"]) / "telemetry-cover-thumb.jpg"
        if (cache.is_file()
                and cache.stat().st_mtime >= cover.stat().st_mtime):
            return cache.read_bytes()
        import io
        from PIL import Image
        with Image.open(cover) as image:
            image = image.convert("RGB")
            image.thumbnail((240, 360))
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=76)
        data = buf.getvalue()
        try:
            cache.write_bytes(data)
        except OSError:
            pass
        return data

    def _load_existing(self) -> None:
        for path in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            try:
                job["options"] = {
                    **_options_from({}, existing=job.get("options") or {}),
                    **{k: v for k, v in (job.get("options") or {}).items()
                       if k in {"checkpoint_models",
                                "keep_completed_on_model_change"}},
                }
            except Exception:
                job["options"] = job.get("options") or {}
            job.setdefault("operation", "process")
            # Status is left exactly as saved here; whether a queued /
            # running job is genuinely queued, interrupted, or blocked
            # behind a stale running queue entry can only be decided
            # together with the persisted queue, which
            # _reconcile_queue_on_startup() does next.
            self.jobs[job["id"]] = job

    # -- queue recovery ----------------------------------------------------
    def _get_active_job_id(self) -> str | None:
        with self._active_lock:
            return self._active_job_id

    def _set_active_job_id(self, job_id: str | None) -> None:
        with self._active_lock:
            self._active_job_id = job_id

    def _reconcile_queue_on_startup(self) -> None:
        """Make persisted queue entries and job statuses agree.

        This process has just started, so no queue entry is backed by
        a live worker. In particular a ``running`` entry is stale:
        previously it survived relaunch, ``enqueue`` deduped Resume
        against it, ``next_queued`` skipped it, and the job sat at
        "Queued" forever (Productivity showed Queued: 0).
        """
        self.job_queue.prune(set(self.jobs))
        states = {e["job_id"]: e["state"]
                  for e in self.job_queue.entries()}
        for job in list(self.jobs.values()):
            state = states.get(job["id"])
            status = job.get("status")
            if state is None:
                if status in {"queued", "running", "downloading"}:
                    job["status"] = "interrupted"
                    self.emit(
                        job, "status",
                        "Server restarted during processing. Press "
                        "Resume to continue from checkpoints.",
                        stage="queued", progress=job.get("progress", 0))
                continue
            if status in {"done", "failed"}:
                # Outcome already recorded; the entry is leftover.
                self.job_queue.mark_finished(job["id"])
                continue
            if state == _QUEUE_RUNNING and status != "queued":
                # Was mid-run when the previous server stopped: the
                # job is interrupted and awaits Resume, and the dead
                # running entry must not block the queue meanwhile.
                self.job_queue.mark_finished(job["id"])
                job["status"] = "interrupted"
                self.emit(
                    job, "status",
                    "Recovered stale queue entry from the previous "
                    "server run; job is interrupted. Press Resume to "
                    "continue from checkpoints.",
                    stage="queued", progress=job.get("progress", 0))
            elif state == _QUEUE_RUNNING:
                # Resume/start was requested (status queued) but the
                # entry still says running from the dead process:
                # re-queue it in place so it starts automatically.
                self.job_queue.recover_stale_running(job["id"])
                job["status"] = "queued"
                self.emit(
                    job, "status",
                    "Recovered stale queue entry from the previous "
                    "server run; job re-queued and will start "
                    "automatically from checkpoints -- no need to "
                    "click Resume again.",
                    stage="queued", progress=job.get("progress", 0))
            else:  # queued entry: genuinely waiting its turn
                if status != "queued":
                    job["status"] = "queued"
                    self.emit(
                        job, "status",
                        "Recovered queued job from the previous "
                        "server run; it will start automatically "
                        "from checkpoints.",
                        stage="queued", progress=job.get("progress", 0))
                else:
                    job["detail"] = "Queued (waiting its turn)"

    def _recover_stale_running(self) -> str | None:
        """Re-queue a persisted running entry no live worker owns.

        Returns the recovered job id, or None when there is no running
        entry or this process is genuinely running it (one heavy job
        at a time is preserved).
        """
        running = self.job_queue.running_id()
        if running is None or running == self._get_active_job_id():
            return None
        recovered = self.job_queue.recover_stale_running(running)
        if recovered is None:
            return None
        job = self.jobs.get(recovered)
        if job is not None:
            if job.get("status") not in {"done", "failed"}:
                job["status"] = "queued"
            self.emit(
                job, "status",
                "Recovered stale queue entry (no live worker was "
                "running it); job re-queued and will start "
                "automatically from checkpoints -- no need to click "
                "Resume again.",
                stage="queued", progress=job.get("progress", 0))
        return recovered

    def _save(self, job: dict) -> None:
        path = self.job_dir(job["id"]) / "job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)

    def public(self, job: dict) -> dict:
        out = {k: v for k, v in job.items() if k != "chat"}
        try:
            out["options"] = {
                **_options_from({}, existing=job.get("options") or {}),
                **{k: v for k, v in (job.get("options") or {}).items()
                   if k in {"checkpoint_models",
                            "keep_completed_on_model_change"}},
            }
        except Exception:
            out["options"] = job.get("options") or {}
        out["chat_messages"] = len(job.get("chat", []))
        out["downloads"] = self._downloads(job)
        out["file_sizes"] = self._file_sizes(job)
        out["scanned_thumbnail_url"] = (
            f"/api/jobs/{job['id']}/scanned-thumbnail"
            if (job.get("options") or {}).get("conversion_mode")
            == "telugu-text"
            and (self.job_dir(job["id"]) / "input.pdf").is_file()
            else "")
        try:
            out["token_usage"] = self._token_usage(job)
        except Exception:
            out["token_usage"] = read_token_usage(
                self.job_dir(job["id"]) / "output")
        out["front_matter_sample"] = front_matter_sample_info(job)
        out["is_archive_source"] = is_archive_source(job)
        out["stages"] = stages_for_job(job)
        out["stage_label"] = stage_label(job)
        out["queue_position"] = self.job_queue.position(job["id"])
        out["queued"] = job["id"] in self.job_queue.queued_ids()
        return out

    @staticmethod
    def _searchable_is_stale(job: dict) -> bool:
        """True when a scanned job's searchable PDF predates the
        compressed same-look fix (build 2026-12-08.6).

        Such a file can be larger than the source with scrambled
        selectable text, so it must never be offered as the
        "same look, smaller" download; Resume regenerates it from
        the finished OCR checkpoints.  Outputs from .6 onward are
        current and are not forced to regenerate on later builds.
        """
        if (job.get("options") or {}).get(
                "conversion_mode") != "telugu-text":
            return False
        build = str((job.get("report") or {}).get("build") or "")
        match = re.match(r"(\d{4}-\d{2}-\d{2})\.(\d+)", build)
        if not match:
            return True
        return (match.group(1), int(match.group(2))) < (
            "2026-12-08", 6)

    @staticmethod
    def _typed_is_stale(job: dict) -> bool:
        """True when an on-disk fresh typed PDF predates renderer
        v27 (.44 exact page count: per-page fit, dense-page-only shrink, running-title strip, density; v26 (.43 completeness guard restores missing lines on
        fragment body pages + script-title running header for
        filename-slug job titles, render-only checkpoint reuse;
        v25 (.42 never blank readable chart/table pages, best OCR kept, marker only truly garbage, unclear logged, Resume reuses checkpoints/re-OCRs only unreadable pages; v24 (.41 short-page dedupe/split-word joins/heading line, v23 (.40 whole-page duplicate-version dedupe, v22 (.39 cover front lines not truncated, v21 (.38 visual-split/double-colon repairs, v20 (.37 joined-variant OCR repairs on all printed text, .36 OCR word repairs, .35 contents number-driven split, .34 contents/front lines, .33 converting menu, .32 front/contents cleanup, .31 handwritten, .30 dictionary/2nd-pass, weighted Surya voting, contents/front Surya-only,
        no unclear marker when readable lines exist).  Hide until
        Resume regenerates; voting jobs re-OCR sample pages via
        the voting fingerprint, other checkpoints are reused."""
        if (job.get("options") or {}).get(
                "conversion_mode") != "telugu-text":
            return False
        stats = (job.get("report") or {}).get("typed_pdf_build") or {}
        try:
            return int(stats.get("renderer_version") or 0) < 27
        except (TypeError, ValueError):
            return True

    def _file_sizes(self, job: dict) -> dict:
        """Input vs searchable-PDF sizes for scanned jobs.

        The comparison refers to the searchable same-look PDF only.
        There is no secondary plain-text PDF for scanned jobs, so a
        stale plain PDF from an older build is never used here.  For
        a sample/partial-pages job the comparison base is the
        processed share of the source, never the whole source --
        comparing 5 sample pages with the full book would claim a
        meaningless ~98% reduction.
        """
        job_dir = self.job_dir(job["id"])
        name = (job.get("options") or {}).get("output_name") or "telugu-book"
        telugu_text = (job.get("options") or {}).get(
            "conversion_mode") == "telugu-text"
        paths = {
            "input_pdf_bytes": job_dir / "input.pdf",
            "txt_bytes": job_dir / "output" / f"{name}.txt",
            "searchable_scan_pdf_bytes": (
                job_dir / "output" / f"{name}-searchable-scan.pdf"),
        }
        if not telugu_text:
            paths["text_pdf_bytes"] = job_dir / "output" / f"{name}.pdf"
            paths["docx_bytes"] = job_dir / "output" / f"{name}.docx"
        sizes = {key: (path.stat().st_size if path.is_file() else None)
                 for key, path in paths.items()}
        if telugu_text:
            # Optional outputs are reported for the size cards, but
            # the reduction comparison below uses searchable only.
            try:
                selected = normalize_scanned_outputs(
                    (job.get("options") or {}).get("scanned_outputs"))
            except ValueError:
                selected = normalize_scanned_outputs(None)
            for key, output_key, filename in (
                    ("text_pdf_bytes", "plain_pdf",
                     f"{name}-plain-text.pdf"),
                    ("typed_pdf_bytes", "typed_pdf",
                     f"{name}-fresh-typed.pdf"),
                    ("docx_bytes", "docx", f"{name}.docx"),
                    ("epub_bytes", "epub", f"{name}.epub"),
                    ("page_images_bytes", "page_images",
                     f"{name}-page-images.zip")):
                path = job_dir / "output" / filename
                sizes[key] = (path.stat().st_size
                              if output_key in selected
                              and path.is_file() else None)
        source = sizes["input_pdf_bytes"]
        searchable = sizes["searchable_scan_pdf_bytes"]
        stale = bool(telugu_text and searchable is not None
                     and self._searchable_is_stale(job))
        sizes["searchable_stale"] = stale
        typed_path = (job_dir / "output"
                      / f"{name}-fresh-typed.pdf")
        sizes["typed_stale"] = bool(
            telugu_text and typed_path.is_file()
            and self._typed_is_stale(job))
        if sizes["typed_stale"]:
            sizes["typed_pdf_bytes"] = None
        report = job.get("report") or {}
        processed = report.get("processed_page_count")
        if not isinstance(processed, int):
            pages_done = report.get("pages_processed")
            processed = (len(pages_done)
                         if isinstance(pages_done, list) else None)
        total = report.get("total_pages")
        if not isinstance(total, int):
            total = None
        options = job.get("options") or {}
        partial = bool(
            telugu_text
            and not (processed and total and processed >= total)
            and ((processed and total and processed < total)
                 or options.get("sample")
                 or str(options.get("pages") or "").strip()))
        comparison = source
        if partial:
            comparison = (
                round(source * processed / total)
                if source and processed and total
                and processed < total else None)
        sizes["comparison_input_bytes"] = comparison
        sizes["processed_pages"] = processed
        sizes["total_pages"] = total
        sizes["is_partial"] = partial
        if stale:
            # The on-disk file is the pre-fix output; do not present
            # its size as the reduced-size result.
            sizes["searchable_scan_pdf_bytes"] = None
            searchable = None
        reduction = (
            round((comparison - searchable) / comparison * 100, 1)
            if comparison and searchable is not None else None)
        sizes["searchable_size_reduction_percent"] = reduction
        sizes["saved_bytes"] = (
            comparison - searchable
            if comparison is not None and searchable is not None
            else None)
        sizes["size_reduction_percent"] = reduction
        return sizes

    def _downloads(self, job: dict) -> list[dict]:
        output = self.job_dir(job["id"]) / "output"
        name = (job.get("options") or {}).get("output_name") or "telugu-book"
        telugu_text = (job.get("options") or {}).get(
            "conversion_mode") == "telugu-text"
        if telugu_text:
            # Fresh typed PDF is the ONE primary download; the
            # searchable original-scanned-look PDF is secondary.
            # text PDF (removed entirely), no Word, no duplicate
            # searchable-scan label, no report/source clutter.
            # A pre-fix searchable PDF (larger than source, scrambled
            # text) is hidden until Resume regenerates it, so the
            # primary button never downloads the old defective file.
            # Selected outputs only (existing jobs default to
            # searchable + TXT).  Plain-text PDF appears only when
            # explicitly selected, clearly labelled optional.
            try:
                selected = normalize_scanned_outputs(
                    (job.get("options") or {}).get("scanned_outputs"))
            except ValueError:
                selected = normalize_scanned_outputs(None)
            all_candidates = {
                "typed_pdf": (
                    "Download fresh typed PDF (clean typed text, "
                    "original layout + preserved images, same pages, clickable index)",
                    f"{name}-fresh-typed.pdf", True),
                "searchable": (
                    "Download searchable PDF (original scanned look, "
                    "smaller)",
                    f"{name}-searchable-scan.pdf", False),
                "txt": ("Plain text (TXT)", f"{name}.txt", False),
                "docx": ("Word document (DOCX, optional)",
                         f"{name}.docx", False),
                "epub": ("EPUB (optional)", f"{name}.epub", False),
                "plain_pdf": (
                    "Plain-text PDF (optional — reflowed text, "
                    "not same look)", f"{name}-plain-text.pdf", False),
                "page_images": ("Page images (ZIP, optional)",
                                f"{name}-page-images.zip", False),
                "markdown": ("Markdown (optional)", f"{name}.md", False),
                "html": ("HTML (optional)", f"{name}.html", False),
                "audio": ("Audio narration (ZIP, optional)",
                          f"{name}-audio.zip", False),
                "chapters": ("Chapter-wise files (ZIP, optional)",
                             f"{name}-chapters.zip", False),
            }
            if (job.get("options") or {}).get(
                    "scanned_rename_by_title") and output.is_dir():
                renamed = sorted(
                    output.glob("*-searchable-scan.pdf"),
                    key=lambda x: x.stat().st_mtime, reverse=True)
                if renamed:
                    all_candidates["searchable"] = (
                        all_candidates["searchable"][0],
                        renamed[0].name, True)
            # Fresh typed PDF is the primary download, always first;
            # the searchable original-scanned-look PDF is secondary.
            priority = ["typed_pdf", "searchable", "txt", "docx",
                        "epub", "plain_pdf", "page_images", "markdown",
                        "html", "audio", "chapters"]
            candidates = [all_candidates[key] for key in priority
                          if key in selected]
            # Existing jobs: show fresh typed PDF if already generated
            # even when their stored outputs predate this feature --
            # but never a stale v1 typed file that still looked like
            # a scan; Resume regenerates the clean typed layout.
            if "typed_pdf" not in selected and (
                    output / f"{name}-fresh-typed.pdf").is_file() \
                    and not self._typed_is_stale(job):
                candidates.insert(0, all_candidates["typed_pdf"])
            if self._typed_is_stale(job):
                candidates = [c for c in candidates
                              if not c[1].endswith("-fresh-typed.pdf")]
            if self._searchable_is_stale(job):
                candidates = [c for c in candidates
                              if not c[1].endswith(
                                  "-searchable-scan.pdf")]
        else:
            candidates = [
                ("Telugu book (PDF)", f"{name}.pdf", True),
                ("Telugu book (Word)", f"{name}.docx", False),
                ("Telugu plain text (TXT)", f"{name}.txt", False),
                ("Telugu book (EPUB)", f"{name}.epub", False),
                ("Run report", f"{name}.report.json", False),
                ("Quality flags", "quality-flags.json", False),
                ("Corrected text", f"{name}.corrected.txt", False),
                ("Raw OCR text", f"{name}.raw-ocr.txt", False),
                ("Extracted website text", f"{name}.extracted.txt", False),
                ("YouTube transcript (timestamped)",
                 "youtube-transcript.txt", False),
                ("YouTube metadata", "youtube-metadata.json", False),
                ("Source PDF", "../input.pdf", False),
                ("Source website (HTML)", "../source.html", False),
            ]
        downloads = []
        for label, filename, primary in candidates:
            path = (output / filename).resolve()
            if path.is_file():
                downloads.append({"label": label,
                                  "name": Path(filename).name,
                                  "size": path.stat().st_size,
                                  "primary": primary})
        return downloads

    # -- events ------------------------------------------------------------
    def emit(self, job: dict, kind: str, message: str, **fields) -> None:
        event = {"time": _now(), "kind": kind, "message": message, **fields}
        job["updated_at"] = event["time"]
        if "stage" in fields:
            job["stage"] = fields["stage"]
        if "progress" in fields and fields["progress"] is not None:
            job["progress"] = max(0.0, min(100.0, float(fields["progress"])))
        job["detail"] = message
        with self._lock:
            self._save(job)
            events_path = self.job_dir(job["id"]) / "events.jsonl"
            with events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            subscribers = list(self._subscribers.get(job["id"], []))
        payload = {"event": event, "job": self.public(job)}
        for subscriber in subscribers:
            subscriber.put(payload)

    def subscribe(self, job_id: str) -> queue.Queue:
        subscriber: queue.Queue = queue.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(subscriber)
        return subscriber

    def unsubscribe(self, job_id: str, subscriber: queue.Queue) -> None:
        with self._lock:
            subscribers = self._subscribers.get(job_id, [])
            if subscriber in subscribers:
                subscribers.remove(subscriber)

    def events(self, job_id: str, limit: int = 500) -> list[dict]:
        path = self.job_dir(job_id) / "events.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        events = []
        for line in lines[-limit:]:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events

    # -- creation / processing ---------------------------------------------
    def create_job(self, options: dict, source: dict) -> dict:
        options = _options_from(options)
        if source.get("type") in {"website", "youtube", "import"}:
            options["pages"] = None
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "title": options.get("title") or source.get("title") or "Telugu Book",
            "source_type": source["type"],  # upload | url | website | youtube
            "source_name": source.get("name", ""),
            "source_url": source.get("url", ""),
            "resolved_url": source.get("resolved_url", ""),
            "status": "queued",
            "operation": "process",
            "stage": "queued",
            "progress": 0.0,
            "detail": "Queued",
            "options": options,
            "report": None,
            "error": "",
            "chat": [],
            "created_at": _now(),
            "updated_at": _now(),
        }
        self.jobs[job_id] = job
        self.job_dir(job_id).mkdir(parents=True, exist_ok=True)
        self._save(job)
        try:
            # Dimension row only: recorded stays False until the first
            # tracked run, so a brand-new book shows Not recorded.
            self.telemetry.upsert_book(
                job_id, recorded=False, history_complete=False,
                **self._job_telemetry_meta(job))
        except Exception:
            pass
        return job


    def convert_source_to_text_pdf(self, job: dict) -> dict:
        """Queue a fast scanned-only conversion of an existing PDF job.

        Creates a NEW telugu-text job reusing the source job's input.pdf
        (copied, so the original job is untouched) and its per-page OCR
        checkpoints where present.  No translation/meanings/images and
        no LLM correction, so it is OCR-only fast.  It goes through the
        normal queue: one heavy job at a time, so a running book job is
        never disturbed -- this conversion simply waits its turn.
        """
        options_in = job.get("options") or {}
        if options_in.get("conversion_mode") == "telugu-text":
            raise ValueError(
                "This job is already a Scanned PDF -> Text PDF "
                "conversion; Resume it instead.")
        if job.get("source_type") in {"website", "youtube", "import"}:
            raise ValueError(
                "Scanned PDF -> Text PDF only works for PDF book jobs; "
                "this job has no source PDF.")
        src_dir = self.job_dir(job["id"])
        src_pdf = src_dir / "input.pdf"
        if not src_pdf.is_file():
            raise ValueError(
                "Source PDF not found for this job yet (still "
                "downloading?); wait for the download, then retry.")
        lang_map = {"sanskrit": "sanskrit", "hindi": "hindi",
                    "english": "english", "telugu": "telugu",
                    "auto": "auto"}
        scanned_lang = lang_map.get(
            str(options_in.get("source_language") or "sanskrit").lower(),
            "auto")
        base_name = str(options_in.get("output_name") or "telugu-book")
        output_name = (base_name + "-text")[:80]
        title = str(job.get("title") or "Telugu Book")
        new_job = self.create_job(
            {
                "conversion_mode": "telugu-text",
                "scanned_ocr_language": scanned_lang,
                "scanned_outputs": "searchable,typed_pdf,txt",
                "scanned_pdf_quality": "balanced",
                "source_language": "telugu",
                "title": f"{title} — Text PDF only",
                "output_name": output_name,
                "pages": options_in.get("pages") or "",
                "sample": False,
                "ocr": True,
                "force_ocr": bool(options_in.get("force_ocr")),
                "ocr_correction": True,
                "images": False,
                "include_glossary": False,
                "model": "", "quality_model": "", "review_model": "",
                "vision_model": "", "correction_model": options_in.get("correction_model") or options_in.get("model") or "qwen3:32b-q4_K_M",
                "dpi": options_in.get("dpi") or 300,
                "preprocess": options_in.get("preprocess", True),
                "split_spreads": options_in.get("split_spreads") or "auto",
                "workers": options_in.get("workers") or 4,
                "retry_failed": True,
            },
            {"type": "upload",
             "name": job.get("source_name") or "input.pdf",
             "title": f"{title} — Text PDF only"})
        new_dir = self.job_dir(new_job["id"])
        shutil.copyfile(src_pdf, new_dir / "input.pdf")
        # Reuse per-page OCR checkpoints from the book job where they
        # exist.  Copy (never move) only page raw/box files; the
        # running job keeps writing its own checkpoints undisturbed.
        copied = 0
        src_pages = (src_dir / "output"
                     / f".checkpoint-{base_name}" / "pages")
        if src_pages.is_dir():
            dst_pages = (new_dir / "output"
                         / f".checkpoint-{output_name}" / "pages")
            dst_pages.mkdir(parents=True, exist_ok=True)
            for path in sorted(src_pages.glob("page-*.raw.*")):
                try:
                    shutil.copyfile(path, dst_pages / path.name)
                    copied += 1
                except OSError:
                    continue
        new_job["derived_from"] = job["id"]
        new_job["ocr_checkpoints_copied"] = copied
        self._save(new_job)
        running = self._get_active_job_id()
        self.emit(
            new_job, "status",
            "Scanned PDF -> Text PDF only (fast, OCR only; no "
            "translation, meanings or images) queued from "
            f"“{title}”. Source PDF reused; {copied} OCR checkpoint "
            "file(s) copied for reuse."
            + (" Another job is running, so this waits in the queue "
               "(one heavy job at a time) and starts automatically "
               "after it -- or stop that job to run this first."
               if running and running != new_job["id"] else ""),
            stage="queued", progress=0)
        self.start(new_job)
        return new_job

    def start(self, job: dict, uploaded_bytes: bytes | None = None) -> None:
        """Queue the job; one heavy job runs at a time, in queue order."""
        if uploaded_bytes is not None:
            (self.job_dir(job["id"]) / "input.pdf").write_bytes(uploaded_bytes)
        job["status"] = "queued"
        # A persisted running entry with no live worker behind it
        # (previous server process) must not dedupe this Resume into
        # oblivion: recover it to queued first, then enqueue is a
        # harmless no-op for the recovered job itself.
        self._recover_stale_running()
        if self._get_active_job_id() == job["id"]:
            # This very job is still running/unwinding in this
            # process. enqueue() would dedupe against its running
            # entry and the Resume would be lost when that entry is
            # removed on finish, so remember to re-queue it then.
            with self._active_lock:
                self._pending_reruns.add(job["id"])
            self._save(job)
            self.emit(
                job, "status",
                "Waiting for the previous run of this job to finish "
                "releasing it; Resume will then start automatically "
                "from checkpoints -- do not click Stop/Resume again.",
                stage="queued", progress=job.get("progress", 0))
            self._ensure_queue_worker()
            return
        self.job_queue.enqueue(job["id"])
        self._save(job)
        self._ensure_queue_worker()

    @contextmanager
    def _run_slot(self, job: dict):
        """One heavy job at a time, with the wait made visible.

        A Resume can be picked up by the queue (so Productivity shows
        Queued: 0) while the previous run is still unwinding -- its
        parallel correction workers may hold this lock for minutes.
        Blocking silently there left the job showing only "Queued"
        with no log line, indistinguishable from a stuck queue.
        """
        if not self._run_lock.acquire(blocking=False):
            self.emit(
                job, "status",
                "Waiting for the previous run to finish releasing "
                "the job before starting; checkpoints are safe and "
                "this starts automatically -- do not click "
                "Stop/Resume again.",
                stage="queued", progress=job.get("progress", 0))
            self._run_lock.acquire()
        try:
            yield
        finally:
            self._run_lock.release()

    def _ensure_queue_worker(self) -> None:
        with self._queue_worker_lock:
            if self._queue_worker is not None \
                    and self._queue_worker.is_alive():
                return
            self._queue_worker = threading.Thread(
                target=self._queue_loop, daemon=True)
            self._queue_worker.start()

    def _queue_loop(self) -> None:
        while True:
            # Never let a stale running entry (dead previous process,
            # or a worker that died outside _process) block the queue.
            self._recover_stale_running()
            # Productivity: pause-all / overnight window / very low disk
            # hold queued work (running job is never interrupted).
            held_notice: tuple[str, str] | None = None
            while self.job_queue.next_queued():
                gate = self.queue_gate()
                if gate.get("can_run", True):
                    break
                waiting_id = self.job_queue.next_queued()
                reason = str(gate.get("reason") or "queue paused")
                if waiting_id and held_notice != (waiting_id, reason):
                    held_notice = (waiting_id, reason)
                    waiting_job = self.jobs.get(waiting_id)
                    if waiting_job is not None:
                        self.emit(
                            waiting_job, "status",
                            f"Queued but held: {reason}. It will start "
                            "automatically when the queue can run.",
                            stage="queued",
                            progress=waiting_job.get("progress", 0))
                time.sleep(20)
                self._recover_stale_running()
            job_id = self.job_queue.next_queued()
            if not job_id:
                return
            job = self.jobs.get(job_id)
            if job is None:
                self.job_queue.cancel(job_id)
                continue
            # Claim active ownership before mark_started so a
            # concurrent start()/recovery can tell this running entry
            # is genuinely live and must not be recovered.
            self._set_active_job_id(job_id)
            if self.job_queue.mark_started(job_id) != job_id:
                self._set_active_job_id(None)
                # Do not silently exit (that left queued jobs stuck
                # with no worker): recover a stale running entry if
                # that is the blocker, otherwise say why and retry.
                if self._recover_stale_running() is not None:
                    continue
                running = self.job_queue.running_id()
                self.emit(
                    job, "status",
                    "Queue could not start this job yet"
                    + (f" (another job is marked running: {running})"
                       if running else "")
                    + "; will retry automatically -- do not click "
                    "Stop/Resume again.",
                    stage="queued", progress=job.get("progress", 0))
                time.sleep(5)
                continue
            try:
                self._process(job, None)
            finally:
                self.job_queue.mark_finished(job_id)
                self._set_active_job_id(None)
                with self._active_lock:
                    rerun = job_id in self._pending_reruns
                    self._pending_reruns.discard(job_id)
                if rerun and job_id in self.jobs:
                    # Resume was requested while the previous run was
                    # still unwinding; honour it now instead of
                    # dropping it with the finished queue entry. (The
                    # finishing run overwrites job status, so the
                    # pending flag itself is the signal.)
                    job["status"] = "queued"
                    self.job_queue.enqueue(job_id)
                    self.emit(
                        job, "status",
                        "Previous run finished; starting the queued "
                        "Resume now from checkpoints.",
                        stage="queued", progress=job.get("progress", 0))

    def queue_status(self) -> dict:
        return {"queued": self.job_queue.queued_ids(),
                "running": self.job_queue.running_id(),
                "order": self.job_queue.order()}

    def active_work(self) -> list[str]:
        """Titles of queued/running jobs or audio generation.

        Used to stop a tools install from changing Python packages /
        ffmpeg underneath work that is already in progress.
        """
        active = [
            str(job.get("title") or job.get("id") or "book")
            for job in self.jobs.values()
            if job.get("status") in {"queued", "running", "downloading"}]
        for job_id in list(self._audio_stop):
            job = self.jobs.get(job_id) or {}
            title = str(job.get("title") or job_id)
            if title not in active:
                active.append(title + " (audio)")
        return active

    def queue_move(self, job_id: str, direction: int) -> dict:
        self.job_queue.move(job_id, direction)
        return self.queue_status()

    def queue_cancel(self, job_id: str) -> dict:
        if not self.job_queue.cancel(job_id):
            raise ValueError("Only a queued (not running) job can be "
                             "removed from the queue")
        job = self.jobs.get(job_id)
        if job is not None and job.get("status") == "queued":
            job["status"] = "interrupted"
            self.emit(job, "status",
                      "Removed from queue; Resume to run it later",
                      stage="queued", progress=job.get("progress", 0))
        return self.queue_status()

    # -- processed-book helpers: search/glossary/notes/EPUB/audio -------
    def load_book(self, job: dict):
        checkpoint = self._checkpoint_dir(job)
        seg_path = checkpoint / "segmentation.json"
        if not seg_path.exists():
            raise ValueError("No processed book yet; process/resume first")
        segmentation = json.loads(seg_path.read_text(encoding="utf-8"))
        chapters = [Chapter.from_dict(c)
                    for c in segmentation.get("chapters") or []]
        verses = []
        for segment in segmentation.get("verses") or []:
            saved_path = checkpoint / "verses" / f"{segment.get('id')}.json"
            saved = None
            if saved_path.exists():
                try:
                    saved = json.loads(saved_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    saved = None
            verse = Verse.from_dict(saved or segment)
            # Scene image checkpoint path for EPUB embedding.
            img = checkpoint / "images" / f"{verse.id}.png"
            if img.exists() and not verse.image_path:
                verse.image_path = str(img)
            verses.append(verse)
        cover = checkpoint / "images" / "cover.png"
        introduction = ""
        intro_path = checkpoint / "introduction.json"
        if intro_path.exists():
            try:
                introduction = str(json.loads(
                    intro_path.read_text(encoding="utf-8")).get("text") or "")
            except (OSError, json.JSONDecodeError, AttributeError):
                pass
        return chapters, verses, (str(cover) if cover.exists() else ""), introduction


    # -- productivity pack: reading/search/quality/study/ops ----------
    def _productive_state(self) -> dict:
        path = self.data_dir / "productive-state.json"
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                state = {}
        except Exception:
            state = {}
        state.setdefault("queue", _pops.default_queue_state())
        state.setdefault("autobackup", {"enabled": False,
                                        "interval_hours": 24, "keep": 7,
                                        "last_backup_at": None})
        state.setdefault("inbox_known", [])
        return state

    def _save_productive_state(self, state: dict) -> dict:
        path = self.data_dir / "productive-state.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)
        return state

    def queue_gate(self) -> dict:
        state = self._productive_state()
        gate = _pops.queue_can_run(state.get("queue"))
        try:
            free = shutil.disk_usage(self.data_dir).free
        except OSError:
            free = None
        gate["disk_free_bytes"] = free
        gate["low_disk_warning"] = _pops.low_disk_warning(
            {"free_bytes": free} if free is not None else {})
        if free is not None and free < 256 * 1024 * 1024:
            gate["can_run"] = False
            gate["reason"] = "Paused: less than 256 MB disk free"
        return gate

    def book_dict(self, job: dict) -> dict:
        chapters, verses, _cover, intro = self.load_book(job)
        return {"id": job["id"], "title": job.get("title") or "",
                "author": job.get("author") or "",
                "status": job.get("status"),
                "source_type": job.get("source_type"),
                "report": job.get("report") or {},
                "introduction": intro,
                "chapters": [c.to_dict() for c in chapters],
                "verses": [v.to_dict() for v in verses],
                "notes": NotesStore(
                    self.job_dir(job["id"])).list_notes(),
                "review_overrides": load_review_overrides(
                    self.job_dir(job["id"])),
                "chat": job.get("chat") or []}

    def _book_dicts(self, ids=None):
        out = []
        for job in self.jobs.values():
            if ids and job["id"] not in ids:
                continue
            try:
                out.append(self.book_dict(job))
            except Exception:
                continue
        return out

    def reading_book(self, job: dict) -> dict:
        book = self.book_dict(job)
        units = []
        for v in book["verses"]:
            units.append({
                "id": v.get("id"), "chapter_index": v.get("chapter_index"),
                "number": v.get("number"),
                "label": f"{v.get('chapter_index')}.{v.get('number')}",
                "kind": v.get("kind"), "source_page": v.get("source_page"),
                "timestamp_label": v.get("timestamp_label") or "",
                "devanagari": v.get("devanagari") or "",
                "telugu": v.get("telugu") or "",
                "source_text": v.get("source_text") or "",
                "translation": v.get("translation") or "",
                "pratipadartha": v.get("pratipadartha") or [],
                "tatparyam": v.get("tatparyam") or "",
                "summary": v.get("summary") or "",
                "bhavam": v.get("bhavam") or "",
                "note": v.get("note") or "",
                "quality_flags": v.get("quality_flags") or [],
                "citation": _prod.format_citation(book, v)})
        return {"id": book["id"], "title": book["title"],
                "introduction": book["introduction"],
                "chapters": [{"index": c.get("index"),
                              "title": (c.get("title_telugu")
                                        or c.get("title_translation")
                                        or c.get("title_devanagari")
                                        or c.get("title_source") or "")}
                             for c in book["chapters"]],
                "units": units, "total": len(units)}

    def productivity_overview(self) -> dict:
        jobs = [self.public(j) for j in self.jobs.values()]
        try:
            meta = _enh_call("load_library_meta", self.data_dir)
        except Exception:
            meta = {}
        state = self._productive_state()
        books = self._book_dicts()
        inbox = self.inbox_status()
        backups = self._backup_files()
        ab = state.get("autobackup") or {}
        plan = _pops.auto_backup_plan(
            backups, last_backup_at=ab.get("last_backup_at"),
            interval_hours=float(ab.get("interval_hours") or 24),
            enabled=bool(ab.get("enabled")),
            keep=int(ab.get("keep") or 7))
        return {"smart_collections": _pops.smart_collections(jobs),
                "quality": _prod.quality_summary(books),
                "resources": self.resources(),
                "queue_gate": self.queue_gate(),
                "queue": self.queue_status(),
                "inbox": inbox, "autobackup": {**ab, "plan": plan,
                                               "backups": backups},
                "library_meta": meta}

    def resources(self) -> dict:
        def ollama_ps():
            with urllib.request.urlopen(
                    "http://127.0.0.1:11434/api/ps", timeout=2) as r:
                return json.loads(r.read().decode("utf-8"))
        return _pops.resource_snapshot(self.data_dir,
                                       ollama_fetcher=ollama_ps)

    def inbox_status(self) -> dict:
        folder = self.data_dir / "inbox"
        folder.mkdir(parents=True, exist_ok=True)
        state = self._productive_state()
        scan = _pops.scan_inbox_folder(
            folder, known=state.get("inbox_known") or [])
        scan["folder"] = str(folder)
        return scan

    def inbox_queue(self, options: dict | None = None) -> dict:
        folder = self.data_dir / "inbox"
        folder.mkdir(parents=True, exist_ok=True)
        state = self._productive_state()
        scan = _pops.scan_inbox_folder(
            folder, known=state.get("inbox_known") or [])
        created, known = [], list(state.get("inbox_known") or [])
        for entry in scan.get("new_files") or scan.get("files") or []:
            if entry.get("known") or entry.get("duplicate"):
                continue
            path = Path(entry.get("path") or "")
            if not path.is_file() or path.suffix.lower() != ".pdf":
                continue
            opts = dict(options or {})
            opts.setdefault("title", path.stem)
            job = self.create_job(opts, {"type": "upload",
                                         "name": path.name,
                                         "title": path.stem})
            self.start(job, path.read_bytes())
            created.append({"id": job["id"], "title": job["title"],
                            "file": path.name})
            known.append({k: entry.get(k) for k in
                          ("name", "size_bytes", "mtime")})
        state["inbox_known"] = known[-500:]
        self._save_productive_state(state)
        return {"created": created, "scan": scan}

    def _backup_files(self) -> list[dict]:
        folder = self.data_dir / "backups"
        if not folder.is_dir():
            return []
        return [{"name": f.name, "path": str(f),
                 "size_bytes": f.stat().st_size,
                 "modified_at": f.stat().st_mtime}
                for f in sorted(folder.glob("*.zip")) if f.is_file()]

    def run_autobackup(self, force: bool = False) -> dict:
        state = self._productive_state()
        ab = state.get("autobackup") or {}
        plan = _pops.auto_backup_plan(
            self._backup_files(),
            last_backup_at=ab.get("last_backup_at"),
            interval_hours=float(ab.get("interval_hours") or 24),
            enabled=bool(ab.get("enabled")) or force,
            keep=int(ab.get("keep") or 7))
        due = force or plan.get("due") or plan.get("backup_due") or \
            (plan.get("due_info") or {}).get("due")
        if not due:
            return {"created": None, "plan": plan,
                    "message": "Auto-backup not due yet"}
        folder = self.data_dir / "backups"
        folder.mkdir(parents=True, exist_ok=True)
        name = _pops.backup_filename()
        body = _zip_bytes(_enh_call("create_backup_zip", self.data_dir))
        (folder / name).write_bytes(body)
        ab["last_backup_at"] = time.time()
        state["autobackup"] = ab
        self._save_productive_state(state)
        prune = _pops.backups_to_prune(
            self._backup_files(), keep=int(ab.get("keep") or 7))
        removed = []
        for entry in prune.get("prune") or prune.get("files") or []:
            name2 = Path(str(entry.get("name") or entry)).name
            target = folder / name2
            if target.is_file() and target.name != name:
                target.unlink()
                removed.append(name2)
        return {"created": name, "removed": removed, "plan": plan}


    # -- book creation & processing studio -------------------------------
    def _studio_state(self, job):
        path = self.job_dir(job["id"]) / "studio.json"
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            return state if isinstance(state, dict) else {}
        except Exception:
            return {}

    def _save_studio_state(self, job, state):
        path = self.job_dir(job["id"]) / "studio.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)
        return state

    def _tm(self):
        path = self.data_dir / "translation-memory.json"
        try:
            return _bproc.tm_import(path.read_text(encoding="utf-8"))
        except Exception:
            return _bproc.tm_import({})

    def _save_tm(self, tm):
        path = self.data_dir / "translation-memory.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(_bproc.tm_export(tm), encoding="utf-8")
        tmp.replace(path)

    def studio_chapters(self, job):
        """Chapters with verses nested; studio segmentation override wins."""
        override = self._checkpoint_dir(job) / "studio-segmentation.json"
        if override.exists():
            try:
                data = json.loads(override.read_text(encoding="utf-8"))
                chapters = data.get("chapters") or []
                if chapters and all(isinstance(c, dict) for c in chapters):
                    return chapters
            except Exception:
                pass
        chapters, verses, _c, _i = self.load_book(job)
        by_chapter = {}
        for verse in verses:
            by_chapter.setdefault(verse.chapter_index, []).append(
                verse.to_dict())
        out = []
        for chapter in chapters:
            item = chapter.to_dict()
            item["verses"] = by_chapter.get(chapter.index, [])
            out.append(item)
        return out

    def _studio_light_chapters(self, job):
        """Segmentation-only chapters; no per-verse checkpoint reads.

        Book Studio overview on a running 4,137-verse book used to read
        every verse checkpoint twice plus several whole-book reports
        while generation workers held the CPU, so the browser fetch
        died with a generic "Load failed". This reads only
        segmentation.json (or the studio override) and counts verse
        checkpoint files without opening them.
        Returns (chapters, verse_total, checkpoint_files, error).
        """
        checkpoint = self._checkpoint_dir(job)
        chapters_raw, verses_raw = [], []
        override = checkpoint / "studio-segmentation.json"
        seg_path = checkpoint / "segmentation.json"
        error = ""
        try:
            if override.exists():
                data = json.loads(override.read_text(encoding="utf-8"))
                nested = data.get("nested_chapters") or data.get("chapters")
                if nested and all(isinstance(c, dict) and "verses" in c
                                  for c in nested):
                    chapters = [dict(c) for c in nested]
                    total = sum(len(c.get("verses") or []) for c in chapters)
                    return chapters, total, self._verse_checkpoint_count(
                        checkpoint), ""
            if not seg_path.exists():
                return [], 0, 0, "segmentation not available yet"
            data = json.loads(seg_path.read_text(encoding="utf-8"))
            chapters_raw = [c for c in data.get("chapters") or []
                            if isinstance(c, dict)]
            verses_raw = [v for v in data.get("verses") or []
                          if isinstance(v, dict)]
        except Exception as exc:
            return [], 0, 0, f"segmentation could not be read: {exc}"
        by_chapter = {}
        for verse in verses_raw:
            by_chapter.setdefault(verse.get("chapter_index"), []).append(verse)
        chapters = []
        for chapter in chapters_raw:
            item = dict(chapter)
            item["verses"] = by_chapter.get(chapter.get("index"), [])
            chapters.append(item)
        if not chapters and verses_raw:
            chapters = [{"index": 1, "verses": verses_raw}]
        return (chapters, len(verses_raw),
                self._verse_checkpoint_count(checkpoint), error)

    @staticmethod
    def _verse_checkpoint_count(checkpoint):
        try:
            verses_dir = checkpoint / "verses"
            if not verses_dir.is_dir():
                return 0
            return sum(1 for entry in verses_dir.iterdir()
                       if entry.name.endswith(".json"))
        except Exception:
            return 0

    def _save_segmentation_override(self, job, chapters):
        checkpoint = self._checkpoint_dir(job)
        checkpoint.mkdir(parents=True, exist_ok=True)
        flat = []
        for pos, chapter in enumerate(chapters, 1):
            for verse in chapter.get("verses") or []:
                verse = dict(verse)
                verse.setdefault("chapter_index", chapter.get("index", pos))
                flat.append(verse)
        payload = {"chapters": [{k: v for k, v in c.items() if k != "verses"}
                                for c in chapters],
                   "verses": flat, "nested_chapters": chapters}
        # Pipeline hook reads nested_chapters; keep flat too for tools.
        (checkpoint / "studio-segmentation.json").write_text(
            json.dumps({"chapters": chapters, **payload},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    def _page_texts(self, job, suffix):
        output = self.job_dir(job["id"]) / "output"
        name = (job.get("options") or {}).get("output_name") or "telugu-book"
        for candidate in (output / f"{name}.{suffix}",
                          output / f"telugu-book.{suffix}"):
            if candidate.exists():
                raw = candidate.read_text(encoding="utf-8", errors="replace")
                return {int(m.group(1)): m.group(2).strip() for m in
                        re.finditer(r"--- page (\d+) ---\n(.*?)(?=\n--- page |\Z)",
                                    raw, re.DOTALL)}
        return {}

    def _studio_snapshot_data(self, job, state, chapters=None):
        if chapters is None:
            try: chapters = self.studio_chapters(job)
            except Exception: chapters = []
        fields = {}
        for c in chapters or []:
            for v in c.get("verses") or []:
                if v.get("id"):
                    fields[v["id"]] = {k: v.get(k) for k in
                        ("devanagari","telugu","source_text","translation","tatparyam","summary","vivaranam","bhavam","note") if v.get(k)}
        return {"fields": fields, "design": state.get("design") or {},
                "print": state.get("print") or {}, "author": state.get("author") or "",
                "front_back": state.get("front_back") or {},
                "metadata": {"title": job.get("title") or "",
                             "subtitle": (job.get("options") or {}).get("subtitle") or "",
                             "source_note": (job.get("options") or {}).get("source_note") or ""}}


    @staticmethod
    def _studio3_compact(value, _depth=0):
        """Cap a studio3 result to a small JSON summary for the overview."""
        if isinstance(value, dict):
            out = {}
            for key, item in list(value.items())[:12]:
                if isinstance(item, (list, tuple)):
                    out[str(key)] = {"count": len(item)}
                elif isinstance(item, dict) and _depth < 2:
                    out[str(key)] = JobManager._studio3_compact(item, _depth + 1)
                elif isinstance(item, (str, int, float, bool)) or item is None:
                    out[str(key)] = item[:160] if isinstance(item, str) else item
            return out
        if isinstance(value, (list, tuple)):
            return {"count": len(value)}
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value[:160] if isinstance(value, str) else value
        return {"count": 0}

    def _studio3_overview(self, chapters, raw_pages, corrected):
        """Lazy-action companion: compact counts only, never the full reports.

        Each report is computed defensively; a failure (or a very large
        book, for the pairwise duplicate scan) degrades to a note instead
        of breaking the whole Book Studio overview. Full detail is behind
        the studio_action actions below.
        """
        summary = {}
        if not chapters:
            return summary
        verse_total = sum(len(c.get("verses") or []) for c in chapters)
        checks = [
            ("confidence", lambda: _studio3.field_confidence_dashboard(chapters)),
            ("separation", lambda: _studio3.separation_report(chapters)),
            ("readability", lambda: _studio3.readability_report(chapters)),
            ("tables_figures", lambda: _studio3.table_figure_report(
                {page: corrected.get(page) or raw_pages.get(page) or ""
                 for page in sorted(set(raw_pages) | set(corrected))[:500]})),
        ]
        if verse_total <= 1500:
            checks.append(("duplicates", lambda: _studio3.duplicate_verses(
                chapters, 0.85)))
        else:
            summary["duplicates"] = {"skipped": "large book; use the "
                                     "Duplicates tab"}
        for name, run in checks:
            try:
                summary[name] = self._studio3_compact(run())
            except Exception as exc:  # studio3 must not break the overview
                summary[name] = {"error": str(exc)[:200]}
        return summary

    def _studio_partial_overview(self, job, state, chapters, verse_total,
                                 checkpoint_files, running, error=""):
        """Lightweight Book Studio load for running/large/incomplete books.

        Never reads per-verse checkpoints or runs whole-book reports, so
        it cannot stall behind generation workers. Heavy tabs degrade
        to an explicit unavailable note instead of failing the load.
        """
        warnings = [error] if error else []
        unavailable = ["consistency report", "index & volumes",
                       "accessibility check", "studio3 reports",
                       "image gallery", "change list"]
        if running:
            message = (
                "Book is still processing — showing available data only. "
                f"{verse_total} verse(s)/paragraph(s) segmented, "
                f"{checkpoint_files} verse checkpoint(s) saved so far. "
                "Consistency, index, accessibility, studio3 reports and "
                "image gallery become available after generation "
                "completes. Loading this page does not affect the "
                "running job.")
        elif error:
            message = (
                f"Book data is incomplete ({error}). Showing what is "
                "available; the rest becomes available after processing "
                "completes.")
        else:
            message = (
                f"Large book ({verse_total} verses) — showing a "
                "lightweight summary. Whole-book reports are available "
                "from their tabs on demand.")
        dictionary = state.get("dictionary") or []
        try:
            design = _bdesign.validate_design(state.get("design") or {})
        except Exception as exc:
            design = {}
            warnings.append(f"design: {exc}")
        raw_pages = corrected = {}
        pages = []
        try:
            raw_pages = self._page_texts(job, "raw-ocr.txt")
            corrected = self._page_texts(job, "corrected.txt")
            for page_no in sorted(set(raw_pages) | set(corrected))[:50]:
                text = corrected.get(page_no) or raw_pages.get(page_no) or ""
                pages.append({"page": page_no,
                              "quality": _studio.ocr_page_quality(text),
                              "raw_chars": len(raw_pages.get(page_no) or ""),
                              "corrected_chars":
                                  len(corrected.get(page_no) or "")})
        except Exception as exc:
            warnings.append(f"page texts: {exc}")
        try:
            segmentation = (_studio.segmentation_preview(chapters)
                            if chapters else None)
        except Exception as exc:
            segmentation = None
            warnings.append(f"segmentation preview: {exc}")
        try:
            tm_entries = len(self._tm().get("entries") or [])
        except Exception:
            tm_entries = 0
        checkpoint = self._checkpoint_dir(job)
        cover_exists = (checkpoint / "images" / "cover.png").exists()
        workflow = state.get("workflow") or _editorial.new_workflow()
        return {
            "job": {"id": job["id"], "title": job.get("title"),
                    "status": job.get("status"),
                    "model": (job.get("options") or {}).get("model")},
            "status": {"partial": True, "running": running,
                       "message": message, "unavailable": unavailable,
                       "verse_total": verse_total,
                       "checkpoint_files": checkpoint_files,
                       "warnings": warnings},
            "sample_gate": _studio.sample_gate_status({**job, **state}),
            "preflight": {"pages": pages,
                          "thumbnail_url":
                              f"/api/jobs/{job['id']}/scanned-thumbnail",
                          "segmentation": segmentation},
            "chapters": [{"index": c.get("index"),
                          "title": (c.get("title_telugu")
                                    or c.get("title_translation")
                                    or c.get("title_devanagari")
                                    or c.get("title") or ""),
                          "verse_count": len(c.get("verses") or []),
                          "verses": [{"id": v.get("id"),
                                      "number": v.get("number"),
                                      "text": (v.get("devanagari")
                                               or v.get("source_text")
                                               or "")[:160]}
                                     for v in (c.get("verses") or [])[:30]]}
                         for c in chapters],
            "consistency": {"skipped": message},
            "dictionary": dictionary,
            "translation_memory": {
                "entries": tm_entries,
                "glossary_overrides": state.get("glossary_overrides") or {}},
            "design": design, "templates": _bdesign.list_templates(),
            "cover": _bdesign.cover_design(
                job.get("title") or "",
                (job.get("options") or {}).get("subtitle") or "",
                state.get("author") or "", design=design),
            "images": _bdesign.image_gallery([{
                "id": "cover", "label": "Cover image",
                "exists": cover_exists,
                "status": (state.get("image_approvals") or {}).get(
                    "cover", "pending"),
                "path": "images/cover.png", "kind": "cover"}]),
            "index": [], "bibliography": _bproc.bibliography_entries(
                (job.get("options") or {}).get("source_note") or "",
                title=job.get("title") or "",
                author=state.get("author") or ""),
            "footnotes": [], "volumes": [],
            "print": _bproc.print_options(state.get("print") or {}),
            "pdf_metadata": _bproc.pdf_metadata(
                job.get("title") or "", author=state.get("author") or ""),
            "accessibility": None,
            "preferred_model": state.get("preferred_model") or "",
            "editorial": {
                "workflow": workflow,
                "summary": _editorial.workflow_summary(workflow),
                "versions": [{k: v.get(k) for k in
                              ("id", "label", "actor", "created_at",
                               "content_hash")}
                             for v in state.get("versions") or []],
                "annotations": state.get("annotations") or [],
                "change_list": [],
            },
            "front_back": state.get("front_back")
            or _banalysis.normalize_front_back_matter({}),
            "export_profiles": _banalysis.export_profiles(),
            "export_profile": state.get("export_profile") or "",
            "image_prompts": state.get("image_prompts") or {},
            "studio3": {"skipped": message},
            "image_prompt_consistency": [],
        }

    def studio_overview(self, job):
        state = self._studio_state(job)
        running = job.get("status") in {"running", "queued", "downloading"}
        light, verse_total, checkpoint_files, light_error = \
            self._studio_light_chapters(job)
        if running or verse_total > 1500 or light_error:
            return self._studio_partial_overview(
                job, state, light, verse_total, checkpoint_files,
                running, light_error)
        try:
            chapters = self.studio_chapters(job)
        except Exception:
            chapters = []
        raw_pages = self._page_texts(job, "raw-ocr.txt")
        corrected = self._page_texts(job, "corrected.txt")
        pages = []
        for page_no in sorted(set(raw_pages) | set(corrected))[:200]:
            text = corrected.get(page_no) or raw_pages.get(page_no) or ""
            pages.append({"page": page_no,
                          "quality": _studio.ocr_page_quality(text),
                          "raw_chars": len(raw_pages.get(page_no) or ""),
                          "corrected_chars": len(corrected.get(page_no) or "")})
        dictionary = state.get("dictionary") or []
        design = _bdesign.validate_design(state.get("design") or {})
        notes = []
        try:
            notes = NotesStore(self.job_dir(job["id"])).list_notes()
        except Exception:
            pass
        images = []
        try:
            images = self.images(job)
        except Exception:
            pass
        approvals = state.get("image_approvals") or {}
        for image in images:
            image["status"] = approvals.get(image.get("id"), "pending")
            image.setdefault("path", f"images/{image.get('id')}.png")
            image.setdefault("kind", "cover" if image.get("id") == "cover" else "scene")
        tm = self._tm()
        warnings = []

        def safe(name, fn, default):
            try:
                return fn()
            except Exception as exc:
                warnings.append(f"{name}: {exc}")
                return default

        consistency = safe("consistency", lambda: _studio.check_book(
            chapters, dictionary) if chapters else None, None)
        index = safe("index", lambda: _bproc.build_index(
            chapters, dictionary) if chapters else [], [])
        volumes = safe("volumes", lambda: _bproc.multi_volume_split(
            chapters) if chapters else [], [])
        accessibility = safe("accessibility", lambda:
                             _bproc.accessibility_check(chapters)
                             if chapters else None, None)
        change_list = safe("change list", lambda: _editorial.change_summary(
            (state.get("last_build_snapshot") or {}).get("data"),
            self._studio_snapshot_data(job, state, chapters)), [])
        return {
            "job": {"id": job["id"], "title": job.get("title"),
                    "status": job.get("status"),
                    "model": (job.get("options") or {}).get("model")},
            "status": {"partial": bool(warnings), "running": False,
                       "message": ("Loaded with warnings: "
                                   + "; ".join(warnings)) if warnings else "",
                       "unavailable": [], "verse_total": verse_total,
                       "checkpoint_files": checkpoint_files,
                       "warnings": warnings},
            "sample_gate": _studio.sample_gate_status(
                {**job, **state}),
            "preflight": {"pages": pages,
                          "thumbnail_url": f"/api/jobs/{job['id']}/scanned-thumbnail",
                          "segmentation": _studio.segmentation_preview(chapters)
                          if chapters else None},
            "chapters": [{"index": c.get("index"),
                          "title": (c.get("title_telugu") or c.get("title_translation")
                                    or c.get("title_devanagari") or c.get("title") or ""),
                          "verses": [{"id": v.get("id"), "number": v.get("number"),
                                      "text": (v.get("devanagari") or v.get("source_text") or "")[:160]}
                                     for v in c.get("verses") or []]}
                         for c in chapters],
            "consistency": consistency,
            "dictionary": dictionary,
            "translation_memory": {"entries": len(tm.get("entries") or []),
                                   "glossary_overrides": state.get("glossary_overrides") or {}},
            "design": design, "templates": _bdesign.list_templates(),
            "cover": _bdesign.cover_design(
                job.get("title") or "", (job.get("options") or {}).get("subtitle") or "",
                state.get("author") or "", design=design),
            "images": _bdesign.image_gallery(images),
            "index": index,
            "bibliography": _bproc.bibliography_entries(
                (job.get("options") or {}).get("source_note") or "",
                title=job.get("title") or "", author=state.get("author") or ""),
            "footnotes": _bproc.footnotes_from_notes(notes),
            "volumes": volumes,
            "print": _bproc.print_options(state.get("print") or {}),
            "pdf_metadata": _bproc.pdf_metadata(
                job.get("title") or "", author=state.get("author") or ""),
            "accessibility": accessibility,
            "preferred_model": state.get("preferred_model") or "",
            "editorial": {
                "workflow": state.get("workflow") or _editorial.new_workflow(),
                "summary": _editorial.workflow_summary(state.get("workflow") or _editorial.new_workflow()),
                "versions": [{k: v.get(k) for k in ("id","label","actor","created_at","content_hash")} for v in state.get("versions") or []],
                "annotations": state.get("annotations") or [],
"change_list": change_list,
            },
            "front_back": state.get("front_back") or _banalysis.normalize_front_back_matter({}),
            "export_profiles": _banalysis.export_profiles(),
            "export_profile": state.get("export_profile") or "",
            "image_prompts": state.get("image_prompts") or {},
            "studio3": self._studio3_overview(chapters, raw_pages, corrected),
            "image_prompt_consistency": _banalysis.check_image_prompt_consistency(
                [{"prompt": (state.get("image_prompts") or {}).get(im.get("id")) or im.get("prompt") or "",
                  "verse_id": im.get("id"), "label": im.get("label")} for im in images if ((state.get("image_prompts") or {}).get(im.get("id")) or im.get("prompt"))]),
        }

    def studio_action(self, job, action, payload):
        payload = payload or {}
        state = self._studio_state(job)
        chapters = None
        def need_chapters():
            nonlocal chapters
            if chapters is None:
                chapters = self.studio_chapters(job)
            return chapters
        if action == "approve_sample":
            state.update(_studio.approve_sample({**job, **state}))
            # approve_sample may return full job; keep only gate fields.
            state = {k: v for k, v in state.items()
                     if k in {"sample_approved", "sample_approved_at",
                              "sample_approved_by", "design", "dictionary",
                              "glossary_overrides", "image_approvals",
                              "print", "author", "preferred_model"}}
            state["sample_approved"] = True
            self._save_studio_state(job, state)
            return {"sample_gate": _studio.sample_gate_status({**job, **state})}
        if action in {"seg_merge", "seg_split", "seg_move", "seg_rename",
                      "seg_renumber"}:
            ch = need_chapters()
            cp = int(payload.get("chapter_pos") or 0)
            vp = int(payload.get("verse_pos") or 0)
            if action == "seg_merge":
                ch = _studio.merge_verses(ch, cp, [vp, vp + 1])
            elif action == "seg_split":
                ch = _studio.split_verse(ch, cp, vp,
                                         marker=payload.get("marker") or None)
            elif action == "seg_move":
                ch = _studio.move_verse(ch, cp, vp,
                                        int(payload.get("to_chapter_pos") or 0))
            elif action == "seg_rename":
                ch = _studio.rename_chapter(ch, cp, str(payload.get("title") or ""))
            else:
                ch = _studio.renumber_chapters(ch)
            self._save_segmentation_override(job, ch)
            return {"segmentation": _studio.segmentation_preview(ch),
                    "message": "Segmentation edit saved. Resume the book to rebuild Word/PDF; changed/new verses regenerate, unchanged checkpoints are reused."}
        if action == "ocr_diff":
            page = int(payload.get("page") or 1)
            raw = self._page_texts(job, "raw-ocr.txt").get(page, "")
            corrected = self._page_texts(job, "corrected.txt").get(page, "")
            return {"page": page, "raw": raw, "corrected": corrected,
                    "edits": _studio.diff_edits(raw, corrected),
                    "quality": _studio.ocr_page_quality(corrected or raw)}
        if action == "ocr_accept":
            page = int(payload.get("page") or 1)
            raw = self._page_texts(job, "raw-ocr.txt").get(page, "")
            corrected = self._page_texts(job, "corrected.txt").get(page, "")
            edits = _studio.diff_edits(raw, corrected)
            text = _studio.apply_accepted_edits(
                raw, edits, payload.get("accepted_ids") or [])
            accepted = state.setdefault("ocr_accepted", {})
            accepted[str(page)] = text
            self._save_studio_state(job, state)
            return {"page": page, "text": text,
                    "message": "Accepted OCR text saved in Book Studio. It does not silently rewrite checkpoints; use Review/Resume for book rebuild."}
        if action == "dict_import":
            entries = _studio.import_custom_dictionary(
                str(payload.get("text") or ""))
            if isinstance(entries, dict):
                entries = entries.get("entries") or []
            state["dictionary"] = entries
            self._save_studio_state(job, state)
            return {"dictionary": entries, "count": len(entries)}
        if action == "dict_export":
            return {"text": _studio.export_custom_dictionary(
                state.get("dictionary") or [],
                format=str(payload.get("format") or "csv"))}
        if action == "terminology":
            texts = []
            for c in need_chapters():
                for v in c.get("verses") or []:
                    texts.append(v.get("tatparyam") or "")
            return _studio.terminology_consistency(
                texts, state.get("dictionary") or [])
        if action == "compare_models":
            other = self.jobs.get(str(payload.get("other_job_id") or ""))
            if not other:
                raise ValueError("Choose a second processed book/sample to compare")
            a = [v for c in need_chapters() for v in c.get("verses") or []]
            b = [v for c in self.studio_chapters(other)
                 for v in c.get("verses") or []]
            return _bproc.compare_model_samples(
                {"model": (job.get("options") or {}).get("model") or "A",
                 "verses": a},
                {"model": (other.get("options") or {}).get("model") or "B",
                 "verses": b})
        if action == "choose_model":
            model = str(payload.get("model") or "").strip()
            if not model:
                raise ValueError("Choose a model")
            state["preferred_model"] = model
            self._save_studio_state(job, state)
            return {"preferred_model": model,
                    "message": "Saved as preferred model for this book; select it on Resume/New Book to use it."}
        if action == "tm_add":
            tm = self._tm()
            _bproc.tm_add(tm, str(payload.get("source") or ""),
                          str(payload.get("target") or ""),
                          kind=str(payload.get("kind") or "glossary"))
            self._save_tm(tm)
            return {"entries": len(tm.get("entries") or [])}
        if action == "tm_extract":
            tm = _bproc.approved_pratipadartha_to_tm(
                need_chapters(), tm=self._tm())
            self._save_tm(tm)
            return {"entries": len(tm.get("entries") or []),
                    "message": "Approved pratipadartha saved to translation memory for reuse across books."}
        if action == "glossary_override":
            overrides = dict(state.get("glossary_overrides") or {})
            term = str(payload.get("term") or "").strip()
            if term:
                overrides[term] = str(payload.get("replacement") or "")
            state["glossary_overrides"] = overrides
            self._save_studio_state(job, state)
            return {"glossary_overrides": overrides}
        if action == "consistency":
            return _studio.check_book(need_chapters(),
                                      state.get("dictionary") or [])
        if action == "design_save":
            design = _bdesign.validate_design(payload.get("design") or {})
            state["design"] = design
            if payload.get("author") is not None:
                state["author"] = str(payload.get("author") or "")
            self._save_studio_state(job, state)
            return {"design": design,
                    "cover": _bdesign.cover_design(job.get("title") or "",
                                                   design=design),
                    "message": "Design saved. Resume/rebuild applies fonts/glossary/front-back choices stored for this book; cover preview updates here."}
        if action in {"image_approve", "image_reject", "image_regenerate"}:
            approvals = dict(state.get("image_approvals") or {})
            status = {"image_approve": "approved", "image_reject": "rejected",
                      "image_regenerate": "regenerate"}[action]
            approvals[str(payload.get("image_id") or "")] = status
            state["image_approvals"] = approvals
            self._save_studio_state(job, state)
            return {"image_approvals": approvals,
                    "message": "Image decision saved. Use Downloads → Regenerate images for actual regeneration."}
        if action == "incremental_plan":
            return _bproc.plan_incremental(
                need_chapters(), new_pages=payload.get("pages"),
                chapter_range=payload.get("chapter_range"),
                verse_range=payload.get("verse_range"))
        if action == "reprocess_range":
            if job.get("status") in {"queued", "running", "downloading"}:
                raise ValueError("Book is already running")
            selected = _bproc.select_verse_range(
                need_chapters(), payload.get("chapter"),
                payload.get("start"), payload.get("end"))
            ids = [v.get("id") for v in selected if isinstance(v, dict)]
            checkpoint = self._checkpoint_dir(job)
            removed = 0
            for verse_id in ids:
                path = checkpoint / "verses" / f"{verse_id}.json"
                if path.exists():
                    path.unlink(); removed += 1
            self.resume(job, options={})
            return {"selected": ids, "checkpoints_cleared": removed,
                    "message": "Resume queued; only selected verse checkpoints were cleared, others are reused."}
        if action == "print_save":
            _po=_bproc.print_options(payload.get("print") or {})
            state["print"] = _po.get("options") or _po
            self._save_studio_state(job, state)
            return {"print": state["print"],
                    "pdf_metadata": _bproc.pdf_metadata(job.get("title") or "")}
        if action == "version_snapshot":
            snap = _editorial.make_snapshot(str(payload.get("label") or "Snapshot"),
                self._studio_snapshot_data(job, state, need_chapters()),
                actor=str(payload.get("actor") or "editor"))
            versions = list(state.get("versions") or []); versions.append(snap)
            state["versions"] = versions[-50:]
            if payload.get("mark_build"):
                state["last_build_snapshot"] = snap
            self._save_studio_state(job, state)
            return {"version": {k: snap.get(k) for k in ("id","label","actor","created_at","content_hash")},
                    "count": len(state["versions"])}
        if action in {"version_diff", "version_restore"}:
            versions = {v.get("id"): v for v in state.get("versions") or []}
            snap = versions.get(str(payload.get("version_id") or ""))
            if not snap: raise ValueError("Choose a saved version")
            if action == "version_diff":
                other = versions.get(str(payload.get("other_id") or ""))
                current = other or _editorial.make_snapshot("current", self._studio_snapshot_data(job, state, need_chapters()))
                return {"changes": _editorial.diff_snapshots(snap, current)[:300]}
            data = _editorial.restore_snapshot(snap)
            for key in ("design","print","author","front_back"):
                if key in data: state[key] = data[key]
            restored = 0
            for verse_id, fields in (data.get("fields") or {}).items():
                try:
                    save_review_override(self.job_dir(job["id"]), verse_id,
                        {**fields, "summary": fields.get("summary") or fields.get("vivaranam") or ""})
                    restored += 1
                except Exception: pass
            self._save_studio_state(job, state)
            return {"restored_fields": restored,
                    "message": "Version restored into design/metadata/front-back matter and review overrides. Resume/rebuild to apply to Word/PDF."}
        if action in {"workflow_transition","workflow_assign","comment_add","comment_resolve"}:
            wf = state.get("workflow") or _editorial.new_workflow()
            actor = str(payload.get("actor") or "editor")
            if action == "workflow_transition":
                wf = _editorial.transition(wf, str(payload.get("status") or ""), actor=actor,
                    note=str(payload.get("note") or ""))
            elif action == "workflow_assign":
                wf = _editorial.assign(wf, str(payload.get("assignee") or ""), actor=actor)
            elif action == "comment_add":
                wf = _editorial.add_comment(wf, actor, str(payload.get("text") or ""),
                    target=str(payload.get("target") or ""))
            else:
                wf = _editorial.resolve_comment(wf, str(payload.get("comment_id") or ""),
                    resolved_by=actor, resolution=str(payload.get("resolution") or ""))
            state["workflow"] = wf; self._save_studio_state(job, state)
            return {"workflow": wf, "summary": _editorial.workflow_summary(wf)}
        if action in {"annotations_export","annotations_import","change_list"}:
            if action == "annotations_export":
                return {"text": _editorial.export_annotations(state.get("annotations") or [],
                        format=str(payload.get("format") or "json"))}
            if action == "annotations_import":
                anns = _editorial.import_annotations(str(payload.get("text") or ""))
                state["annotations"] = anns; self._save_studio_state(job, state)
                return {"annotations": anns, "count": len(anns)}
            return _editorial.change_summary((state.get("last_build_snapshot") or {}).get("data"),
                self._studio_snapshot_data(job, state, need_chapters()))
        if action in {"proofread","sanskrit_analysis","parallel_export"}:
            verses = [v for c in need_chapters() for v in c.get("verses") or []]
            if action == "proofread":
                dictionary = [e.get("meaning") or e.get("term") for e in state.get("dictionary") or [] if isinstance(e, dict)]
                return _banalysis.proofread_telugu(verses, dictionary=dictionary or None)
            if action == "sanskrit_analysis":
                return _banalysis.analyze_sanskrit(verses)
            fmt = str(payload.get("format") or "markdown").lower()
            return {"format": fmt, "text": _banalysis.export_parallel(verses, fmt, title=job.get("title") or "")}
        if action == "front_back_save":
            fb = _banalysis.normalize_front_back_matter(payload.get("front_back") or {})
            state["front_back"] = fb; self._save_studio_state(job, state)
            return {"front_back": fb,
                    "message": "Front/back matter saved. Resume/rebuild applies stored design choices; check ISBN errors if shown."}
        if action == "export_profile_apply":
            profile = _banalysis.get_export_profile(str(payload.get("profile") or ""))
            state["export_profile"] = profile.get("id") or profile.get("name")
            print_opts = dict(state.get("print") or {})
            if profile.get("page_size"): print_opts["page_size"] = str(profile["page_size"]).upper()
            if profile.get("margin_mm") is not None:
                m = profile["margin_mm"]; print_opts["margins_mm"] = {"top":m,"bottom":m,"left":m,"right":m}
            if profile.get("bleed_mm") is not None: print_opts["bleed_mm"] = profile["bleed_mm"]
            state["print"] = print_opts; self._save_studio_state(job, state)
            return {"profile": profile, "print": print_opts,
                    "message": "Export profile saved to print/design settings. Resume/rebuild to apply; Phone/Kindle are reflowable EPUB guidance, A4 book layout remains the PDF base."}
        if action in {"image_prompt_save","image_replace_upload"}:
            image_id = str(payload.get("image_id") or "")
            if not re.fullmatch(r"cover|[A-Za-z0-9][A-Za-z0-9_-]{0,79}", image_id):
                raise ValueError("Choose an image")
            if action == "image_prompt_save":
                prompt = str(payload.get("prompt") or "")
                check = _banalysis.validate_image_prompt(prompt)
                if not check.get("valid"): raise ValueError("; ".join(check.get("errors") or ["Invalid prompt"]))
                prompts = dict(state.get("image_prompts") or {}); prompts[image_id] = prompt
                state["image_prompts"] = prompts; self._save_studio_state(job, state)
                return {"image_prompts": prompts, "check": check,
                        "message": "Scene prompt saved. Regenerate this image from Downloads to use a new image; prompt is kept here for consistency."}
            raw = str(payload.get("data_base64") or "")
            if "," in raw and raw[:30].lower().startswith("data:"): raw = raw.split(",",1)[1]
            try: data = _b64.b64decode(raw, validate=True)
            except Exception: raise ValueError("Uploaded image could not be read")
            if len(data) > 25*1024*1024: raise ValueError("Image is larger than 25 MB")
            if not (data.startswith(b"\x89PNG") or data.startswith(b"\xff\xd8\xff") or data[:4]==b"RIFF"):
                raise ValueError("Upload a PNG, JPEG or WebP image")
            checkpoint = self._checkpoint_dir(job); (checkpoint/"images").mkdir(parents=True, exist_ok=True)
            target = checkpoint/"images"/f"{image_id}.png"
            tmp = target.with_suffix(".tmp"); tmp.write_bytes(data); tmp.replace(target)
            return {"message": "Your image replaced this scene/cover image. Resume/rebuild to rebuild Word/PDF with it."}

        if action in {"confidence", "repair_plan", "ocr_compare",
                      "separation", "separation_override", "summaries",
                      "study_questions", "transliteration", "concordance",
                      "duplicates", "readability", "tables_figures",
                      "audio_manifest", "pronunciation_glossary"}:
            # Viewer read-only is enforced at /api/studio/action: every
            # action here except separation_override is in its read_actions
            # allowlist; separation_override falls through to
            # require_editor("edit") there, like seg_* edits.
            def _num(key, default):
                try:
                    return float(payload.get(key))
                except (TypeError, ValueError):
                    return default
            def _wrap(result):
                return result if isinstance(result, dict) else {"result": result}
            if action == "confidence":
                return _wrap(_studio3.field_confidence_dashboard(need_chapters()))
            if action == "repair_plan":
                return _wrap(_studio3.auto_repair_plan(
                    need_chapters(), threshold=_num("threshold", 70)))
            if action == "ocr_compare":
                raw_pages = self._page_texts(job, "raw-ocr.txt")
                corrected = self._page_texts(job, "corrected.txt")
                digital = {}
                for suffix in ("source.txt", "digital.txt", "extracted.txt"):
                    digital = self._page_texts(job, suffix)
                    if digital:
                        break
                page = payload.get("page")
                def _sample(pages):
                    if page not in (None, ""):
                        return pages.get(int(page), "")[:60000]
                    return "\n".join(pages[k] for k in sorted(pages)[:20])[:60000]
                samples = {}
                if raw_pages:
                    samples["raw_ocr"] = _sample(raw_pages)
                if corrected:
                    samples["corrected"] = _sample(corrected)
                if digital:
                    samples["digital"] = _sample(digital)
                else:
                    # No digital text layer file: the verses' source text
                    # is the closest digital/source sample available.
                    source = "\n".join(
                        str(v.get("devanagari") or v.get("source_text") or "")
                        for c in need_chapters()
                        for v in c.get("verses") or [])[:60000]
                    if source.strip():
                        samples["digital"] = source
                vision = str(payload.get("vision_text") or "").strip()
                if vision:
                    samples["vision"] = vision[:60000]
                if len(samples) < 2:
                    raise ValueError("Need at least two OCR/text samples to "
                                     "compare (raw OCR, corrected, digital/"
                                     "source, or paste vision-model text)")
                return _wrap(_studio3.ocr_engine_compare(samples))
            if action == "separation":
                return _wrap(_studio3.separation_report(need_chapters()))
            if action == "separation_override":
                verse_id = str(payload.get("verse_id") or "").strip()
                kind = str(payload.get("kind") or "").strip()
                if not verse_id or not kind:
                    raise ValueError("Give the verse id and its kind "
                                     "(for example verse, speaker, colophon)")
                updated = _studio3.separation_override(
                    need_chapters(), verse_id, kind,
                    speaker=str(payload.get("speaker") or ""))
                self._save_segmentation_override(job, updated)
                result = {"message": "Separation override saved. Resume the "
                                     "book to rebuild Word/PDF; unchanged "
                                     "checkpoints are reused."}
                try:
                    result["separation"] = _studio3.separation_report(updated)
                except Exception:
                    pass
                return result
            if action == "summaries":
                return _wrap(_studio3.summary_levels(need_chapters()))
            if action == "study_questions":
                try:
                    per_chapter = int(payload.get("per_chapter") or 5)
                except (TypeError, ValueError):
                    per_chapter = 5
                questions = _studio3.study_questions(
                    need_chapters(), per_chapter=max(1, min(20, per_chapter)))
                fmt = str(payload.get("format") or "").strip()
                if fmt:
                    exported = _studio3.quiz_export(questions, fmt)
                    if isinstance(exported, dict):
                        return {"format": fmt, "questions": questions,
                                **exported}
                    return {"format": fmt, "text": str(exported),
                            "questions": questions}
                return _wrap(questions)
            if action == "transliteration":
                text = str(payload.get("text") or "")
                if text.strip() and not payload.get("export"):
                    return _wrap(_studio3.transliterate_schemes(text))
                scheme = str(payload.get("scheme") or "iast").strip() or "iast"
                fmt = str(payload.get("format") or "text").strip() or "text"
                exported = _studio3.transliteration_export(
                    need_chapters(), scheme, fmt)
                if isinstance(exported, dict):
                    return {"scheme": scheme, "format": fmt, **exported}
                return {"scheme": scheme, "format": fmt,
                        "text": str(exported)}
            if action == "concordance":
                return _wrap(_studio3.concordance(need_chapters()))
            if action == "duplicates":
                other_books = []
                for other in self.jobs.values():
                    if other.get("id") == job.get("id"):
                        continue
                    try:
                        other_chapters = self.studio_chapters(other)
                    except Exception:
                        continue
                    if other_chapters:
                        other_books.append({"title": other.get("title") or "Other book", "chapters": other_chapters})
                    if len(other_books) >= 20:
                        break
                return _wrap(_studio3.duplicate_verses(
                    need_chapters(), _num("threshold", 0.85),
                    other_books=other_books or None))
            if action == "readability":
                return _wrap(_studio3.readability_report(need_chapters()))
            if action == "tables_figures":
                raw_pages = self._page_texts(job, "raw-ocr.txt")
                corrected = self._page_texts(job, "corrected.txt")
                pages = {page: corrected.get(page) or raw_pages.get(page) or ""
                         for page in sorted(set(raw_pages) | set(corrected))[:500]}
                return _wrap(_studio3.table_figure_report(pages))
            if action == "audio_manifest":
                return _wrap(_studio3.audio_sync_manifest(need_chapters()))
            return _wrap(_studio3.pronunciation_glossary(need_chapters()))
        raise ValueError(f"Unknown Book Studio action: {action}")

    # -- scanned features: history/search/editor/tools --------------------
    def record_download(self, job, name, role):
        try:
            path = self.data_dir / "download-history.jsonl"
            entry = {"time": _now(), "role": role or "viewer",
                     "job_id": job.get("id"), "title": job.get("title"),
                     "file": name}
            with self._lock:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def download_history(self, limit=100):
        path = self.data_dir / "download-history.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(out))

    def scanned_search(self, query):
        query = (query or "").strip()
        if not query:
            return []
        results = []
        for job in self.jobs.values():
            if (job.get("options") or {}).get("conversion_mode") != "telugu-text":
                continue
            try:
                chapters, verses, _c, _i = self.load_book(job)
            except Exception:
                continue
            for verse in verses:
                text = verse.translation or verse.source_text or ""
                pos = text.lower().find(query.lower())
                if pos >= 0:
                    results.append({
                        "job_id": job["id"], "title": job.get("title"),
                        "page": verse.source_page,
                        "snippet": text[max(0, pos-60):pos+120]})
                    if len(results) >= 100:
                        return results
        return results

    def scanned_thumbnail(self, job) -> bytes:
        """Cached first-page JPEG thumbnail for scanned-book cards."""
        job_dir = self.job_dir(job["id"])
        source = job_dir / "input.pdf"
        if not source.is_file():
            raise ValueError("Scanned PDF is not available")
        cache = job_dir / "scanned-thumbnail.jpg"
        if cache.is_file() and cache.stat().st_mtime >= source.stat().st_mtime:
            return cache.read_bytes()
        import io
        from .pdf_pages import render_page
        image = render_page(source, 1, 72).convert("RGB")
        image.thumbnail((240, 320))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=72)
        data = buf.getvalue()
        try:
            cache.write_bytes(data)
        except OSError:
            pass
        return data

    def scanned_page(self, job, page_no):
        import base64, io
        from .pdf_pages import render_page
        job_dir = self.job_dir(job["id"])
        checkpoint = self._checkpoint_dir(job)
        lines = []
        boxes = checkpoint / f"page-{page_no:04d}.boxes.json"
        if boxes.exists():
            try:
                lines = json.loads(boxes.read_text(encoding="utf-8")).get("lines") or []
            except Exception:
                lines = []
        text = ""
        try:
            _ch, verses, _c, _i = self.load_book(job)
            text = "\n\n".join(v.translation or v.source_text for v in verses
                               if v.source_page == page_no)
        except Exception:
            pass
        if not lines and text:
            lines = [{"text": line, "confidence": None,
                      "words": [{"text": w, "confidence": None}
                                for w in line.split()]}
                     for line in text.splitlines() if line.strip()]
        spell = []
        try:
            from .scanned_features import check_telugu_spelling
            spell = check_telugu_spelling(text)
        except Exception:
            spell = []
        image = render_page(job_dir / "input.pdf", page_no, 150).convert("RGB")
        buf = io.BytesIO(); image.save(buf, format="JPEG", quality=80)
        return {"page": page_no, "text": text, "lines": lines,
                "spellcheck": spell,
                "image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}

    def scanned_correct(self, job, page_no, old, new):
        if not old or not new:
            raise ValueError("Word correction needs old and new text")
        _ch, verses, _c, _i = self.load_book(job)
        changed = 0
        for verse in verses:
            if verse.source_page != page_no:
                continue
            text = verse.translation or verse.source_text or ""
            if old in text:
                edited = text.replace(old, new, 1)
                overrides = load_review_overrides(self.job_dir(job["id"]))
                prior = overrides.get(verse.id) or {}
                save_review_override(self.job_dir(job["id"]), verse.id,
                                     {**prior, "translation": edited,
                                      "source_text": verse.source_text,
                                      "reviewed": True})
                changed += 1
                break
        if not changed:
            raise ValueError("Word not found on that page")
        return {"saved": True, "changed": changed}

    def search(self, job: dict, query: str) -> list[dict]:
        chapters, verses, _cover, _intro = self.load_book(job)
        notes = NotesStore(self.job_dir(job["id"])).list_notes()
        return search_book(chapters, query, notes, verses=verses, limit=100)

    def glossary(self, job: dict) -> list[dict]:
        chapters, verses, _cover, _intro = self.load_book(job)
        return build_glossary(chapters, verses)

    def make_epub(self, job: dict) -> dict:
        chapters, verses, cover, introduction = self.load_book(job)
        options = job.get("options") or {}
        name = options.get("output_name") or "telugu-book"
        out = self.job_dir(job["id"]) / "output" / f"{name}.epub"
        source_note = options.get("source_note") or ""
        if not source_note and job.get("source_type") == "youtube":
            meta_path = (self.job_dir(job["id"]) / "output"
                         / "youtube-metadata.json")
            try:
                source_note = str(json.loads(meta_path.read_text(
                    encoding="utf-8")).get("source_note") or "")
            except (OSError, json.JSONDecodeError, AttributeError):
                source_note = ""
        write_epub(chapters, verses, out,
                   title=job.get("title") or "Telugu Book",
                   subtitle=options.get("subtitle") or "",
                   cover_image=cover,
                   glossary_entries=(build_glossary(chapters, verses)
                                     if options.get("include_glossary", True)
                                     else None),
                   source_note=source_note,
                   introduction=introduction,
                   source_language=options.get("source_language")
                   or "sanskrit",
                   prose=(job.get("source_type") == "youtube"
                          or options.get("source_language")
                          in {"hindi", "english"}),
                   show_timestamps=bool(
                       job.get("source_type") == "youtube"
                       and options.get("youtube_show_timestamps")),
                   show_devanagari=bool(options.get("show_devanagari", True)))
        self.emit(job, "status", f"EPUB ready: {out.name}",
                  stage="done", progress=100)
        return {"name": out.name, "size": out.stat().st_size}

    def audio_status(self, job: dict) -> dict:
        audio_dir = self.job_dir(job["id"]) / "output" / "audio"
        files = []
        if audio_dir.is_dir():
            for path in sorted(audio_dir.glob("chapter-*.*")):
                if path.suffix.lower() in {".wav", ".aiff", ".mp3"}:
                    files.append({"name": path.name,
                                  "size": path.stat().st_size,
                                  "url": f"/api/jobs/{job['id']}/audio/"
                                         f"{path.name}"})
        return {"tts": tts_status(), "files": files,
                "generating": job["id"] in self._audio_stop}

    def generate_audio(self, job: dict, force: bool = False) -> None:
        status = tts_status()
        if not status.get("available"):
            raise ValueError(
                "No local Telugu text-to-speech found. "
                + str(status.get("setup_hint") or ""))
        if job["id"] in self._audio_stop:
            raise ValueError("Audio generation is already running")
        chapters, verses, _cover, _intro = self.load_book(job)
        stop = threading.Event()
        self._audio_stop[job["id"]] = stop
        def work():
            try:
                audio_dir = self.job_dir(job["id"]) / "output" / "audio"
                audio_dir.mkdir(parents=True, exist_ok=True)
                by_chapter: dict[int, list] = {}
                for verse in verses:
                    by_chapter.setdefault(verse.chapter_index, []).append(verse)
                done = 0
                for chapter in chapters:
                    if stop.is_set():
                        self.emit(job, "status",
                                  "Audio generation stopped; finished "
                                  "chapters are kept", stage="done",
                                  progress=100)
                        return
                    text = build_chapter_text(
                        chapter, by_chapter.get(chapter.index, []),
                        source_language=(job.get("options") or {}).get(
                            "source_language") or "sanskrit",
                        prose=(job.get("source_type") == "youtube"
                               or (job.get("options") or {}).get(
                                   "conversion_mode") == "telugu-text"
                               or (job.get("options") or {}).get(
                                   "source_language")
                               in {"hindi", "english"}))
                    if not text.strip():
                        continue
                    out = audio_dir / f"chapter-{chapter.index:02d}.wav"
                    synthesize_chapter(text, out, force=force)
                    done += 1
                    self.emit(job, "status",
                              f"Audio chapter {done}/{len(chapters)} ready: "
                              f"{out.name}", stage="done", progress=100)
                self.emit(job, "done",
                          f"Audio narration ready ({done} chapter(s))",
                          stage="done", progress=100)
            except Exception as exc:
                self.emit(job, "error", f"Audio failed: {exc}",
                          stage="done", progress=100)
            finally:
                self._audio_stop.pop(job["id"], None)
        threading.Thread(target=work, daemon=True).start()

    def stop_audio(self, job: dict) -> None:
        event = self._audio_stop.get(job["id"])
        if event is None:
            raise ValueError("Audio generation is not running")
        event.set()

    def _switch_model(self, job: dict, model: str | None) -> str:
        """Switch model for unfinished work, keeping completed checkpoints."""
        model = (model or "").strip()
        previous_model = job["options"].get("model") or default_model()
        if not model or model == previous_model:
            return f"model {previous_model}"
        checkpoint_models = list(
            job["options"].get("checkpoint_models") or [])
        if previous_model not in checkpoint_models:
            checkpoint_models.append(previous_model)
        job["options"]["checkpoint_models"] = checkpoint_models
        job["options"]["keep_completed_on_model_change"] = True
        job["options"]["model"] = model
        return (f"model for unfinished work: {model} "
                f"(completed checkpoints from {previous_model} kept)")

    def _apply_updates(self, job: dict, updates: dict | None,
                       model: str | None = None,
                       workers: int | None = None,
                       quality_model: str | None = None) -> str:
        """Validate and store option changes for Resume/Process-more.

        Returns a model note. Nothing is mutated if validation fails.
        Source language and output name are creation-time settings.
        """
        updates = dict(updates or {})
        # Legacy flat fields from older clients/tests.
        if model is not None:
            updates["model"] = model
        if workers is not None:
            updates["workers"] = workers
        if quality_model is not None:
            updates["quality_model"] = quality_model
        existing = job.get("options") or {}
        for key in IMMUTABLE_JOB_OPTIONS:
            if key in updates and str(updates[key] or "") != str(
                    existing.get(key) or ""):
                raise ValueError(
                    f"{key.replace('_', ' ').title()} is set when the job "
                    "is created and cannot change for this job; create a "
                    "new job to use a different value")
            updates.pop(key, None)
        # Sample + blank Pages on Resume must never expand to the
        # full book or revert to front-matter 1-5: keep this job's
        # existing selection, or tell the user how to add body pages.
        _sample_update = updates.get("sample", existing.get("sample")) or False
        _pages_update = updates.get("pages", existing.get("pages"))
        if (_bool_from(_sample_update, "Sample mode")
                and not str(_pages_update or "").strip()
                and existing.get("conversion_mode") != "telugu-text"
                and job.get("source_type") not in {"website", "youtube"}):
            if existing.get("pages"):
                updates["pages"] = existing["pages"]
                updates.setdefault(
                    "sample_reason",
                    existing.get("sample_reason") or
                    f"Resume keeps this job's sample Pages "
                    f"{existing['pages']}; use Process more pages "
                    "to add body/full-book pages.")
            else:
                raise ValueError(
                    "Sample is ticked but Pages is blank. Enter "
                    "explicit body Pages (e.g. 5-9) in Pages in "
                    "this job, or untick Sample to Resume the full "
                    "book. Sample no longer silently means pages 1-5.")
        merged = _options_from(updates, existing=existing)
        # Model switch bookkeeping must see the previous model, so apply
        # every other option first, then switch the main model.
        previous_model = existing.get("model") or merged["model"]
        job["options"] = {
            **merged,
            **{k: existing[k] for k in
               ("checkpoint_models", "keep_completed_on_model_change")
               if k in existing},
            "model": previous_model,
        }
        if merged["title"]:
            job["title"] = merged["title"]
        return self._switch_model(job, merged["model"])

    def resume(self, job: dict, model: str | None = None,
               workers: int | None = None,
               quality_model: str | None = None,
               options: dict | None = None) -> None:
        if job["status"] in {"queued", "running", "downloading"}:
            raise ValueError("Job is already running")
        options = dict(options or {})
        confirmed_front = bool(
            options.pop("confirm_front_matter_sample", False))
        front = front_matter_sample_info(job)
        effective_pages = options.get(
            "pages", (job.get("options") or {}).get("pages"))
        if (front and job["status"] == "done" and not confirmed_front
                and str(effective_pages or "") ==
                str(front["selected_pages"] or "")):
            raise ValueError(
                front["warning"] + " Resume would rerun the same "
                "front-matter pages; click 'Process body sample "
                f"{front['suggested_body_pages']}' instead, or "
                "confirm rerunning the front-matter selection.")
        model_note = self._apply_updates(
            job, options, model, workers, quality_model)
        if front:
            self.emit(job, "status", "WARNING: " + front["warning"],
                      stage="queued", progress=job.get("progress", 0))
        if job.get("source_type") in {"website", "youtube"}:
            job["options"]["pages"] = None
        job["operation"] = "process"
        job["status"] = "queued"
        job["error"] = ""
        fresh = " Fresh restart: old checkpoints will be archived." \
            if job["options"].get("fresh_restart") else ""
        self.emit(
            job, "status",
            f"Resume queued (checkpoints will be reused); {model_note}; "
            f"parallel workers {job['options'].get('workers', 8)}.{fresh}",
            stage="queued", progress=job.get("progress", 0))
        self.start(job)

    def add_pages(self, job: dict, pages: str | None,
                  model: str | None = None,
                  workers: int | None = None,
                  quality_model: str | None = None,
                  options: dict | None = None) -> None:
        if job["status"] in {"queued", "running", "downloading"}:
            raise ValueError("Job is already running")
        if job.get("source_type") == "website":
            raise ValueError(
                "Website jobs have no pages; use Resume with a larger "
                "Maximum paragraphs to process more of the page")
        if job.get("source_type") == "youtube":
            raise ValueError(
                "YouTube jobs have no pages; use Resume (untick Sample "
                "mode for the full video/playlist, or raise Maximum "
                "paragraphs)")
        existing = job["options"].get("pages")
        if not existing:
            raise ValueError("This job already covers the full book")
        merged_pages = merge_page_specs(existing, pages)
        if merged_pages == merge_page_specs(existing, existing):
            raise ValueError("Those pages are already included in this job")
        updates = dict(options or {})
        updates.pop("pages", None)  # pages here means pages to add
        model_note = self._apply_updates(
            job, updates, model, workers, quality_model)
        job["options"]["pages"] = merged_pages
        # Adding pages is by definition not a fresh restart/sample cap on
        # the old selection; keep max_verses only if explicitly updated.
        job["options"]["fresh_restart"] = False
        if job["options"].get("sample"):
            job["options"]["sample"] = False
            job["options"]["sample_reason"] = (
                "Process more pages added "
                f"{pages or 'the full book'}; combined selection "
                f"{merged_pages or 'full book'} (no longer only "
                "the sample).")
        job["operation"] = "process"
        job["status"] = "queued"
        job["error"] = ""
        self.emit(job, "status",
                  f"Added pages {pages}; combined selection is now "
                  f"{merged_pages or 'full book'} (checkpoints will be reused); "
                  f"{model_note}; parallel workers "
                  f"{job['options'].get('workers', 8)}",
                  stage="queued", progress=job.get("progress", 0))
        self.start(job)


    def _checkpoint_dir(self, job: dict) -> Path:
        output = self.job_dir(job["id"]) / "output"
        name = (job.get("options") or {}).get("output_name") or "telugu-book"
        checkpoint = output / f".checkpoint-{name}"
        if not (checkpoint / "segmentation.json").exists() and output.is_dir():
            candidates = [d for d in output.glob(".checkpoint-*")
                          if (d / "segmentation.json").exists()]
            if candidates:
                checkpoint = max(candidates, key=lambda d: d.stat().st_mtime)
        return checkpoint

    def images(self, job: dict) -> list[dict]:
        """Existing cover/scene images for single-image regeneration."""
        checkpoint = self._checkpoint_dir(job)
        images = [{
            "id": "cover", "label": "Cover image",
            "exists": (checkpoint / "images" / "cover.png").exists(),
            "prompt": "", "caption": "",
        }]
        meta_path = checkpoint / "images" / "cover.meta.json"
        if meta_path.exists():
            try:
                images[0]["prompt"] = json.loads(
                    meta_path.read_text(encoding="utf-8")).get("prompt", "")
            except (OSError, json.JSONDecodeError):
                pass
        segmentation_path = checkpoint / "segmentation.json"
        if segmentation_path.exists():
            try:
                segmentation = json.loads(
                    segmentation_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                segmentation = {}
            for segment in segmentation.get("verses") or []:
                verse_id = segment.get("id")
                if not verse_id:
                    continue
                saved = {}
                verse_path = checkpoint / "verses" / f"{verse_id}.json"
                if verse_path.exists():
                    try:
                        saved = json.loads(
                            verse_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        saved = {}
                exists = (checkpoint / "images" / f"{verse_id}.png").exists()
                if not exists and not saved.get("image_path"):
                    continue
                unit = ("Paragraph" if saved.get("kind") == "paragraph"
                        or saved.get("source_language")
                        in {"hindi", "english", "telugu", "sanskrit"}
                        and saved.get("timestamp_label")
                        or saved.get("source_language") in {"hindi", "english"}
                        else "Verse")
                images.append({
                    "id": verse_id,
                    "label": f"{unit} {saved.get('number') or segment.get('number') or saved.get('global_index') or segment.get('global_index')} scene image",
                    "exists": exists,
                    "prompt": saved.get("image_prompt") or "",
                    "caption": saved.get("image_caption") or "",
                })
        return images

    def regenerate_images(self, job: dict, options: dict | None = None,
                          target: str | None = None) -> None:
        """Force cover/scene regeneration reusing processed text.

        Only image settings may change here; OCR/text/model settings are
        deliberately not applied, so this action can never redo text.
        """
        if job["status"] in {"queued", "running", "downloading"}:
            raise ValueError("Job is already running")
        checkpoint = self._checkpoint_dir(job)
        if not (checkpoint / "segmentation.json").exists():
            raise ValueError(
                "No processed book checkpoints found for this job yet. "
                "Process or Resume the book first; Regenerate images "
                "reuses the processed text and does not redo it.")
        if target is not None and not re.fullmatch(
                r"cover|[A-Za-z0-9][A-Za-z0-9_-]{0,79}", str(target)):
            raise ValueError("Image regeneration target is invalid")
        updates = {key: value for key, value in dict(options or {}).items()
                   if key in {"images", "image_frequency", "image_every",
                              "image_model", "image_size", "image_style"}}
        updates["images"] = True
        existing = job.get("options") or {}
        # Sample + blank Pages on Resume must never expand to the
        # full book or revert to front-matter 1-5: keep this job's
        # existing selection, or tell the user how to add body pages.
        _sample_update = updates.get("sample", existing.get("sample")) or False
        _pages_update = updates.get("pages", existing.get("pages"))
        if (_bool_from(_sample_update, "Sample mode")
                and not str(_pages_update or "").strip()
                and existing.get("conversion_mode") != "telugu-text"
                and job.get("source_type") not in {"website", "youtube"}):
            if existing.get("pages"):
                updates["pages"] = existing["pages"]
                updates.setdefault(
                    "sample_reason",
                    existing.get("sample_reason") or
                    f"Resume keeps this job's sample Pages "
                    f"{existing['pages']}; use Process more pages "
                    "to add body/full-book pages.")
            else:
                raise ValueError(
                    "Sample is ticked but Pages is blank. Enter "
                    "explicit body Pages (e.g. 5-9) in Pages in "
                    "this job, or untick Sample to Resume the full "
                    "book. Sample no longer silently means pages 1-5.")
        merged = _options_from(updates, existing=existing)
        job["options"] = {
            **merged,
            **{k: existing[k] for k in
               ("checkpoint_models", "keep_completed_on_model_change")
               if k in existing},
        }
        job["operation"] = "regenerate-images"
        job["image_regeneration_target"] = target
        job["status"] = "queued"
        job["error"] = ""
        self._stop_events[job["id"]] = threading.Event()
        settings = image_model_settings(job["options"]["image_model"])
        what = ("cover image" if target == "cover"
                else f"scene image {target}" if target
                else "cover + scene images")
        self.emit(
            job, "status",
            f"Regenerate images queued ({what}); "
            f"{settings.describe(job['options']['image_model'])}; "
            "OCR/correction/segmentation/verse text checkpoints will be "
            "reused and Word/PDF rebuilt. Existing images/book are kept "
            "if a new image fails.",
            stage="images", progress=5)
        self.start(job)

    def regenerate_bhavam(self, job: dict, options: dict | None = None,
                          target: str | None = None) -> None:
        """Regenerate detailed bhavam only, reusing processed checkpoints.

        Only model/workers may change here; OCR/other text/image settings
        are deliberately not applied.
        """
        if job["status"] in {"queued", "running", "downloading"}:
            raise ValueError("Job is already running")
        checkpoint = self._checkpoint_dir(job)
        if not (checkpoint / "segmentation.json").exists():
            raise ValueError(
                "No processed book checkpoints found for this job yet. "
                "Process or Resume the book first; Regenerate bhavam "
                "reuses the processed text and does not redo it.")
        if target is not None and not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", str(target)):
            raise ValueError("Bhavam regeneration target is invalid")
        updates = {key: value for key, value in dict(options or {}).items()
                   if key in {"model", "workers"}}
        existing = job.get("options") or {}
        # Sample + blank Pages on Resume must never expand to the
        # full book or revert to front-matter 1-5: keep this job's
        # existing selection, or tell the user how to add body pages.
        _sample_update = updates.get("sample", existing.get("sample")) or False
        _pages_update = updates.get("pages", existing.get("pages"))
        if (_bool_from(_sample_update, "Sample mode")
                and not str(_pages_update or "").strip()
                and existing.get("conversion_mode") != "telugu-text"
                and job.get("source_type") not in {"website", "youtube"}):
            if existing.get("pages"):
                updates["pages"] = existing["pages"]
                updates.setdefault(
                    "sample_reason",
                    existing.get("sample_reason") or
                    f"Resume keeps this job's sample Pages "
                    f"{existing['pages']}; use Process more pages "
                    "to add body/full-book pages.")
            else:
                raise ValueError(
                    "Sample is ticked but Pages is blank. Enter "
                    "explicit body Pages (e.g. 5-9) in Pages in "
                    "this job, or untick Sample to Resume the full "
                    "book. Sample no longer silently means pages 1-5.")
        merged = _options_from(updates, existing=existing)
        job["options"] = {
            **merged,
            **{k: existing[k] for k in
               ("checkpoint_models", "keep_completed_on_model_change")
               if k in existing},
        }
        job["operation"] = "regenerate-bhavam"
        job["bhavam_regeneration_target"] = target
        job["status"] = "queued"
        job["error"] = ""
        self._stop_events[job["id"]] = threading.Event()
        what = f"verse {target}" if target else "all verses"
        self.emit(
            job, "status",
            f"Regenerate bhavam queued ({what}); detailed description "
            f"with {job['options'].get('model')}; OCR/correction/"
            "segmentation/pratipadartha/tatparyam/vivaranam/images "
            "checkpoints will be reused and Word/PDF rebuilt. Previous "
            "bhavam/book are kept if generation fails.",
            stage="generation", progress=5)
        self.start(job)


    def stop(self, job: dict) -> None:
        """Cooperative stop: queued -> dequeue; running -> checkpoint stop.

        Fetch/transcription check the stop event between chunks,
        generation between paragraphs/verses, images between images.
        Work already checkpointed is reused on Resume.
        """
        if job["status"] not in {"queued", "running", "downloading"}:
            raise ValueError("Job is not running")
        with self._active_lock:
            self._pending_reruns.discard(job["id"])
        if job["status"] == "queued" and self.job_queue.cancel(job["id"]):
            job["status"] = "interrupted"
            self.emit(job, "status",
                      "Stopped before starting (removed from queue); "
                      "Resume to run it later",
                      stage="queued", progress=job.get("progress", 0))
            return
        event = self._stop_events.get(job["id"])
        if event is None:
            event = self._stop_events[job["id"]] = threading.Event()
        event.set()
        operation = job.get("operation")
        if operation == "regenerate-bhavam":
            message = ("Stopping bhavam regeneration after the current "
                       "verse; completed bhavam and the previous book "
                       "are kept")
            stage = "generation"
        elif operation == "regenerate-images":
            message = ("Stopping image regeneration after the current "
                       "image; completed images and the previous book "
                       "are kept")
            stage = "images"
        elif job.get("source_type") == "youtube":
            message = ("Stopping after the current YouTube fetch/"
                       "transcription chunk or paragraph; downloaded "
                       "audio, transcript chunks and finished "
                       "paragraphs are checkpointed — Resume continues")
            stage = job.get("stage") or "transcription"
        else:
            message = ("Stopping after the current page/verse; finished "
                       "work is checkpointed — Resume continues")
            stage = job.get("stage") or "generation"
        self.emit(job, "status", message, stage=stage,
                  progress=job.get("progress", 5))

    def _process(self, job: dict, uploaded_bytes: bytes | None) -> None:
        job_dir = self.job_dir(job["id"])
        input_pdf = job_dir / "input.pdf"
        try:
            with self._run_slot(job):
                if job.get("operation") == "regenerate-bhavam":
                    job["status"] = "running"
                    self.emit(job, "progress",
                              "Regenerate bhavam: reusing processed "
                              "checkpoints; only detailed bhavam is "
                              "regenerated",
                              stage="generation", progress=8)
                    config = _config_from_options(job, job_dir)
                    config.bhavam_only = True
                    config.regenerate_bhavam_target = job.get(
                        "bhavam_regeneration_target")
                    config.resume = True
                    config.cancel_event = self._stop_events.get(job["id"])
                    report = self.pipeline_runner(
                        config,
                        progress_callback=lambda msg: self._pipeline_event(
                            job, msg))
                    job["report"] = {**(job.get("report") or {}), **report}
                    job["status"] = "done"
                    warning = report.get("bhavam_warning")
                    self.emit(
                        job, "done",
                        "Regenerate bhavam complete. Word/PDF rebuilt "
                        "from processed checkpoints."
                        + (f" {warning}" if warning else ""),
                        stage="done", progress=100)
                    return
                if job.get("operation") == "regenerate-images":
                    job["status"] = "running"
                    self.emit(job, "progress",
                              "Regenerate images: reusing processed text "
                              "checkpoints; no OCR/text regeneration",
                              stage="images", progress=8)
                    config = _config_from_options(job, job_dir)
                    config.images = True
                    config.images_only = True
                    config.force_regenerate_images = True
                    config.regenerate_image_target = job.get(
                        "image_regeneration_target")
                    config.resume = True
                    config.cancel_event = self._stop_events.get(job["id"])
                    report = self.pipeline_runner(
                        config,
                        progress_callback=lambda msg: self._pipeline_event(
                            job, msg))
                    job["report"] = {**(job.get("report") or {}), **report}
                    job["status"] = "done"
                    warning = report.get("image_warning")
                    self.emit(
                        job, "done",
                        "Regenerate images complete. Word/PDF rebuilt "
                        "from processed text checkpoints."
                        + (f" {warning}" if warning else ""),
                        stage="done", progress=100)
                    return
                if job.get("source_type") == "youtube":
                    job["status"] = "downloading"
                    self.emit(
                        job, "progress",
                        "YouTube: fetching metadata/audio, then local "
                        "transcription (audio default; captions only "
                        "if the Advanced option is on)",
                        stage="download", progress=2)
                elif job.get("source_type") == "website":
                    job["status"] = "downloading"
                    extraction_path = job_dir / "website.json"
                    checkpoint_usable = False
                    if extraction_path.exists():
                        try:
                            saved = json.loads(extraction_path.read_text(
                                encoding="utf-8"))
                            checkpoint_usable = bool(
                                saved.get("blocks")
                                and str(saved.get("text") or "").strip())
                        except (OSError, json.JSONDecodeError):
                            checkpoint_usable = False
                    crawl = bool((job.get("options") or {}).get(
                        "website_crawl"))
                    if crawl and extraction_path.exists():
                        try:
                            saved_crawl = json.loads(
                                extraction_path.read_text(encoding="utf-8"))
                            if saved_crawl.get("crawl_failures"):
                                checkpoint_usable = False
                        except (OSError, json.JSONDecodeError):
                            checkpoint_usable = False
                    if checkpoint_usable:
                        self.emit(job, "progress",
                                  "Website extraction reused from "
                                  "checkpoint (page not fetched again)",
                                  stage="download", progress=8)
                    elif crawl:
                        # Pipeline crawls chapters with per-chapter
                        # checkpoints; Resume refetches only missing.
                        self.emit(job, "progress",
                                  "Multi-chapter website: crawling "
                                  "same-site chapter links into one book",
                                  stage="download", progress=2)
                    else:
                        if extraction_path.exists():
                            self.emit(
                                job, "progress",
                                "Website extraction checkpoint has 0 "
                                "readable block(s); invalidating it and "
                                "fetching the page again",
                                stage="download", progress=2)
                        self.emit(job, "progress",
                                  f"Fetching website {job['source_url']}",
                                  stage="download", progress=2)
                        fetched = fetch_website(job["source_url"])
                        (job_dir / "source.html").write_text(
                            fetched["html"], encoding="utf-8")
                        data = extract_readable(
                            fetched["html"], fetched["final_url"])
                        data.update({"url": fetched["url"],
                                     "final_url": fetched["final_url"]})
                        extraction_path.write_text(
                            json.dumps(data, ensure_ascii=False, indent=2),
                            encoding="utf-8")
                        job["resolved_url"] = fetched["final_url"]
                        if not job["options"].get("title") and data["title"]:
                            job["title"] = data["title"]
                        if not job["options"].get("source_note"):
                            job["options"]["source_note"] = (
                                f"Source website: {fetched['final_url']}")
                        self.emit(
                            job, "progress",
                            f"Website fetched: {data['title']!r}, "
                            f"{len(data['blocks'])} readable block(s)",
                            stage="download", progress=9)
                elif job.get("source_type") == "import":
                    if not (job_dir / "website.json").exists():
                        raise ValueError("Imported book text is missing; create the import job again")
                    self.emit(job, "progress",
                              "Imported EPUB/DOCX/TXT/MD/HTML text ready; starting processing",
                              stage="download", progress=9)
                elif uploaded_bytes is not None:
                    job["status"] = "running"
                    self.emit(job, "progress",
                              f"Saving uploaded PDF ({len(uploaded_bytes)} bytes)",
                              stage="download", progress=5)
                    input_pdf.write_bytes(uploaded_bytes)
                elif not input_pdf.exists():
                    if job["source_type"] != "url":
                        raise ValueError("Source PDF is missing; upload it again")
                    job["status"] = "downloading"
                    resolved = resolve_pdf_url(job["source_url"])
                    job["resolved_url"] = resolved["download_url"]
                    hints = resolved.get("archive") or {}
                    if hints:
                        job["archive_hints"] = hints
                        if not job["options"].get("title") and hints.get("title"):
                            job["title"] = hints["title"]
                            job["options"]["title"] = hints["title"]
                        if not job["options"].get("source_note"):
                            job["options"]["source_note"] = (
                                f"Source: archive.org item "
                                f"{hints.get('identifier')}"
                                + (f" ({hints['creator']})"
                                   if hints.get("creator") else "")
                                + ". OCR: local OCR cross-checked with "
                                  "Archive.org OCR text per page "
                                  "(cleaner text used; see log/report).")
                        self.emit(
                            job, "progress",
                            f"Archive.org: {hints.get('title')!r}, "
                            f"{hints.get('page_count') or '?'} leaves, "
                            f"detected language "
                            f"{hints.get('language_hint') or 'unknown'}"
                            + ("; Archive OCR cross-check "
                               f"{job['options'].get('archive_ocr_mode','auto')} "
                               "(cleaner page text wins, logged per page)"
                               if hints.get("full_text_url") else ""),
                            stage="download", progress=1)
                    if not job["options"].get("pages") and resolved.get("page_hint"):
                        start = resolved["page_hint"]
                        job["options"]["pages"] = f"{start}-{start + 4}"
                    self.emit(job, "progress",
                              f"Downloading {resolved['filename']} from URL",
                              stage="download", progress=1)
                    last = {"at": 0.0}

                    def on_progress(done: int, total: int | None) -> None:
                        now = time.monotonic()
                        if now - last["at"] < 0.5 and total and done < total:
                            return
                        last["at"] = now
                        pct = (done / total * 9 + 1) if total else None
                        size = (f"{done / 1e6:.1f} / {total / 1e6:.1f} MB"
                                if total else f"{done / 1e6:.1f} MB")
                        self.emit(job, "progress", f"Downloading PDF: {size}",
                                  stage="download", progress=pct,
                                  downloaded=done, total=total)

                    download_pdf(resolved["download_url"], input_pdf, on_progress)
                self.emit(job, "progress",
                          "YouTube transcript ready; starting processing"
                          if job.get("source_type") == "youtube"
                          else "Imported text ready; starting processing"
                          if job.get("source_type") == "import"
                          else "Website text ready; starting processing"
                          if job.get("source_type") == "website"
                          else "PDF ready; starting processing",
                          stage=("transcription"
                                 if job.get("source_type") == "youtube"
                                 else "extract"
                                 if job.get("source_type")
                                 in {"website", "import"}
                                 else "ocr"), progress=10)
                job["status"] = "running"
                options = _options_from(
                    {}, existing=job.get("options") or {})
                job["options"] = {
                    **options,
                    **{k: v for k, v in (job.get("options") or {}).items()
                       if k in {"checkpoint_models",
                                "keep_completed_on_model_change"}},
                }
                config = _config_from_options(job, job_dir)
                # Fresh stop event per run so Resume is not pre-stopped.
                self._stop_events[job["id"]] = threading.Event()
                config.cancel_event = self._stop_events[job["id"]]
                if options.get("fresh_restart"):
                    # One-shot: consumed now that Config captured it.
                    job["options"]["fresh_restart"] = False
                    self._save(job)
                report = self.pipeline_runner(
                    config, progress_callback=lambda msg: self._pipeline_event(job, msg))
                job["report"] = report
                if report.get("title") and not options.get("title"):
                    job["title"] = report["title"]
                job["status"] = "done"
                self.emit(job, "done",
                          "Processing complete. You can now chat about this file.",
                          stage="done", progress=100)
        except (PipelineCancelled, YouTubeCancelled) as exc:
            job["status"] = "interrupted"
            job["error"] = ""
            self.emit(job, "status", str(exc),
                      stage=("generation" if job.get("operation")
                             == "regenerate-bhavam"
                             else "images" if job.get("operation")
                             == "regenerate-images"
                             else job.get("stage") or "generation"),
                      progress=job.get("progress", 5))
        except Exception as exc:  # surfaced in UI, never swallowed
            job["status"] = "failed"
            job["error"] = str(exc)
            self.emit(job, "error", f"Failed: {exc}", stage=job.get("stage", "queued"))

    def _pipeline_event(self, job: dict, message: str) -> None:
        stage, progress = parse_progress(
            message, images=bool(job["options"].get("images", True)),
            kind=job_kind(job))
        # Unrecognized log lines keep the current stage: resetting to
        # OCR made the selected-job stage look stale/wrong mid-run.
        self.emit(job, "log", message,
                  stage=stage or job.get("stage") or "queued",
                  progress=progress)

    # -- chat ---------------------------------------------------------------
    def chat(self, job: dict, question: str) -> dict:
        if job["status"] != "done":
            raise ValueError("Chat unlocks after processing completes")
        question = question.strip()
        if not question:
            raise ValueError("Ask a question first")
        self.emit(job, "chat", "Searching processed verses/pages for your question",
                  stage="done", progress=100)
        options = _options_from({}, existing=job.get("options") or {})
        if self.llm_factory is not None:
            llm = self.llm_factory(options["model"])
        else:
            llm = LocalLLM(
                options["llm_backend"], options["model"],
                options["llm_url"], timeout=options["llm_timeout"],
                retries=options["llm_retries"], think=False)
        meta = self._job_telemetry_meta(job)
        tracker = TokenUsageTracker(
            self._checkpoint_dir(job), build=APP_BUILD,
            telemetry_db=self.telemetry, job_id=job["id"],
            title=meta["title"], source_type=meta["source_type"],
            source_language=meta["source_language"],
            conversion_mode=meta["conversion_mode"], status="done")
        run_id = ""
        try:
            run_id = self.telemetry.start_run(
                job["id"], build=APP_BUILD, operation="chat",
                main_model=options.get("model") or "",
                backend=options.get("llm_backend") or "", workers=1)
            tracker.run_id = run_id
        except Exception:
            pass
        try:
            llm.usage_tracker = tracker
            llm.usage_category = "chat"
            llm.usage_stage = "chat"
            if hasattr(llm, "set_usage_context"):
                llm.set_usage_context("chat", job["id"])
        except Exception:
            pass
        try:
            result = answer_question(
                job, self.job_dir(job["id"]), question, llm)
        except Exception:
            try:
                self.telemetry.finish_run(run_id, "failed")
            except Exception:
                pass
            raise
        try:
            self.telemetry.finish_run(run_id, "done")
        except Exception:
            pass
        if not isinstance(llm, LocalLLM):
            # Injected/test clients do not self-record; real LocalLLM
            # already recorded in _record_stats, so never double-count.
            timing0 = result.get("timing") or {}
            tracker.record("chat", "chat", options.get("model") or "",
                           int(timing0.get("prompt_tokens") or 0),
                           int(timing0.get("output_tokens") or 0),
                           backend=options.get("llm_backend") or "",
                           unit_type="chat", unit_ref=job["id"])
        job.setdefault("chat", []).extend([
            {"role": "user", "content": question, "time": _now()},
            {"role": "assistant", "content": result["answer"],
             "sources": result["sources"], "time": _now()},
        ])
        self._save(job)
        timing = result.get("timing") or {}
        self.emit(job, "chat",
                  "Answer ready in "
                  f"{timing.get('total_seconds', '?')}s "
                  f"(search {timing.get('search_seconds', '?')}s, "
                  f"model {timing.get('model_seconds', '?')}s, "
                  f"{timing.get('output_tokens', 0)} output tokens"
                  + (f" at {timing['tokens_per_second']} tokens/sec"
                     if timing.get("tokens_per_second") else "")
                  + ")",
                  stage="done", progress=100)
        return result


def parse_progress(message: str, images: bool = True,
                   kind: str = "pdf") -> tuple[str | None, float | None]:
    """Map a pipeline log line to (stage, overall percent).

    Stage is None for lines that do not identify a stage; the caller
    keeps the job's current stage instead of resetting it (the old
    OCR fallback made mid-generation jobs look stuck on OCR).
    ``kind`` is job_kind(): scanned/website/youtube/import/pdf, so a
    scanned conversion reports only Upload/OCR/Searchable Text PDF
    stages and a website job reports Fetch/Extract, never OCR.
    """
    text = message.lower()
    scanned = kind == "scanned"
    # -- YouTube fetch / transcribe (YouTube jobs only) ----------------
    match = re.search(r"fetching youtube audio: (\d+)%", text)
    if match:
        return "download", 2 + 8 * int(match.group(1)) / 100
    if "fetching youtube" in text or "youtube metadata" in text \
            or "youtube playlist" in text or "youtube video" in text \
            or "youtube captions" in text:
        return "download", None
    match = re.search(r"transcribing youtube audio: (\d+)%", text)
    if match:
        return "transcription", 10 + 35 * int(match.group(1)) / 100
    if "transcription model" in text or "splitting youtube audio" in text \
            or "youtube audio chunks" in text \
            or "youtube audio fetched" in text \
            or "youtube audio checkpoint" in text \
            or "youtube transcript preserved" in text:
        return "transcription", None
    if "youtube transcript ready" in text:
        return "transcription", 48
    # -- Website fetch / extract (website + import jobs) ---------------
    if "fetching website" in text or "crawling website" in text \
            or "website chapter" in text:
        return "download", None
    if "website fetched" in text or "website extraction" in text \
            or "website crawl:" in text or "imported" in text:
        return "extract", None
    # -- Scanned Text PDF build (scanned jobs only) --------------------
    if scanned and ("searchable pdf" in text
                    or "plain text written" in text
                    or "word document written" in text
                    or "plain-text pdf written" in text
                    or "epub written" in text
                    or "markdown written" in text
                    or "html written" in text
                    or "pdf bookmarks" in text
                    or "file size:" in text
                    or text.startswith("segmentation:")):
        return "book", 95
    # -- Silent-scan heartbeats (checkpoint scans, segmentation) -------
    if "working: segmentation" in text:
        return ("extract" if kind in {"website", "import"}
                else "segmentation"), None
    if "working: verse-correction checkpoint scan" in text \
            or "verse-correction checkpoint scan complete" in text:
        return "correction", None
    if "working: generation checkpoint scan" in text \
            or "generation checkpoint scan complete" in text \
            or "working: quality-flag check" in text:
        return "generation", None
    if "working: checking page-correction checkpoints" in text:
        return ("ocr" if scanned else "correction"), None
    if scanned and ("working: preparing text pages" in text
                    or "working: text-page preparation" in text
                    or "working: checking" in text and "duplicates" in text
                    or "working: paragraph checkpoints" in text
                    or "working: building searchable" in text
                    or "working: searchable text pdf" in text):
        return "book", 90
    # -- OCR pages ------------------------------------------------------
    match = re.search(r"page (\d+)/(\d+).*?(rendering/ocr|ocr checkpoint)", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        if scanned:
            return "ocr", 10 + 80 * done / max(total, 1)
        return "ocr", 10 + 25 * done / max(total, 1)
    # -- Correction (page + verse level) --------------------------------
    # Parallel correction finishes pages out of order, so "page
    # 713/713: correction complete" can arrive while most pages are
    # still pending.  The number is the page index, not a completed
    # count: report the stage only, never a percent from it (that
    # pinned the bar at 50% and looked like the final page was done).
    if re.search(r"page \d+/\d+: (correction complete|ocr correction"
                 r"|correction checkpoint|identical page correction)", text) \
            or "parallel ocr correction" in text \
            or "verse-level ocr correction" in text \
            or "verse ocr correction" in text \
            or "corrected page" in text:
        return ("ocr" if scanned else "correction"), None
    if text.startswith("segmentation:"):
        return ("extract" if kind in {"website", "import"}
                else "segmentation"), 52
    # -- Telugu meanings / translation ----------------------------------
    match = re.search(r"\((\d+)/(\d+) generation complete", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        end = 82 if images else 94
        return "generation", 52 + (end - 52) * done / max(total, 1)
    if "parallel verse generation" in text \
            or "parallel paragraph generation" in text \
            or text.startswith("generation mode:") \
            or "quality auto-flag" in text \
            or "selective re-run" in text:
        return "generation", None
    if re.search(r"(verse|paragraph) \d+/\d+", text) and (
            "pratipadartha" in text or "telugu translation" in text
            or "done" in text or "previously failed" in text
            or "source chars" in text or "checkpoint" in text):
        return "generation", None
    match = re.search(r"regenerate bhavam (\d+)/(\d+)", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        return "generation", 10 + 80 * max(done - 1, 0) / max(total, 1)
    if text.startswith("regenerate bhavam"):
        return "generation", 8
    # -- Images ----------------------------------------------------------
    match = re.search(r"regenerate images (\d+)/(\d+)", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        return "images", 10 + 80 * max(done - 1, 0) / max(total, 1)
    if text.startswith("regenerate images"):
        return "images", 8
    if "generating local image" in text or "image checkpoint" in text \
            or "image skipped" in text or text.startswith("images skipped") \
            or text.startswith("local images:"):
        return "images", 88
    # -- Book build -------------------------------------------------------
    if "book introduction" in text:
        return "book", 94
    if "word book written" in text:
        return "book", 96
    if "pdf book written" in text or "toc page numbers" in text:
        return "book", 98
    if text.startswith("done:"):
        return "done", 100
    if "ollama reachable" in text or "llama.cpp" in text:
        return ("extract" if kind in {"website", "import", "youtube"}
                else "ocr"), 10
    return None, None


# --------------------------------------------------------------------------
# HTTP server + browser UI
# --------------------------------------------------------------------------

def parse_multipart(body: bytes, content_type: str) -> tuple[dict, dict]:
    """Minimal multipart/form-data parser -> (fields, files{name:(filename,bytes)})."""
    match = re.search(r"boundary=([^;]+)", content_type)
    if not match:
        raise ValueError("Missing multipart boundary")
    boundary = match.group(1).strip().strip('"').encode()
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in body.split(b"--" + boundary):
        if not part or part in {b"--", b"--\r\n", b"\r\n"}:
            continue
        part = part.removeprefix(b"\r\n").removesuffix(b"\r\n")
        if part.endswith(b"--"):
            part = part[:-2].removesuffix(b"\r\n")
        header_blob, separator, data = part.partition(b"\r\n\r\n")
        if not separator:
            continue
        headers = header_blob.decode("utf-8", "replace")
        name_match = re.search(r'name="([^"]+)"', headers)
        if not name_match:
            continue
        filename_match = re.search(r'filename="([^"]*)"', headers)
        if filename_match and filename_match.group(1):
            files[name_match.group(1)] = (filename_match.group(1), data)
        else:
            fields[name_match.group(1)] = data.decode("utf-8", "replace")
    return fields, files


def _workers_from(value) -> int:
    try:
        return max(1, min(64, int(value)))
    except (TypeError, ValueError):
        return 8


# -- LAN / private Tailscale access code ---------------------------------
ACCESS_COOKIE = "telugu_book_access"
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no look-alike chars
TAILSCALE_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_LAN_NETWORKS = tuple(ipaddress.ip_network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
LOGIN_MAX_FAILED_ATTEMPTS = 5
LOGIN_LOCKOUT_SECONDS = 5 * 60


def _new_access_code() -> str:
    """12 characters grouped 4-4-4 for new/regenerated codes."""
    return "-".join("".join(secrets.choice(_CODE_ALPHABET) for _ in range(4))
                    for _ in range(3))


def _cookie_token(code: str) -> str:
    # Derived from the code, so regenerating the code invalidates old cookies.
    return hmac.new(code.encode(), b"telugu-book-lan-v1",
                    hashlib.sha256).hexdigest()


def _is_loopback(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return False


def _ipv4(value: str) -> ipaddress.IPv4Address | None:
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return None
    return addr if isinstance(addr, ipaddress.IPv4Address) else None


def _is_tailscale_ip(value: str) -> bool:
    addr = _ipv4(value)
    return bool(addr and addr in TAILSCALE_NETWORK)


def _is_lan_ip(value: str) -> bool:
    addr = _ipv4(value)
    return bool(addr and any(addr in network for network in _LAN_NETWORKS))


def _parse_interface_ipv4s(text: str) -> set[str]:
    """Safely extract IPv4 addresses from ifconfig/ip address output."""
    found: set[str] = set()
    for value in re.findall(
            r"\binet\s+(?:addr:)?(\d{1,3}(?:\.\d{1,3}){3})\b",
            text or ""):
        addr = _ipv4(value)
        if addr is not None:
            found.add(str(addr))
    return found


def _interface_ipv4s() -> set[str]:
    """Enumerate interface IPv4s on macOS/Linux without a shell."""
    commands: list[list[str]] = []
    if shutil.which("ifconfig"):
        commands.append(["ifconfig"])
    if shutil.which("ip"):
        commands.append(["ip", "-4", "addr", "show"])
    for command in commands:
        try:
            result = subprocess.run(
                command, text=True, capture_output=True, timeout=2,
                check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        found = _parse_interface_ipv4s(result.stdout or "")
        if found:
            return found
    return set()


def _candidate_ipv4s() -> list[str]:
    """Deduped interface/hostname/route IPv4s, sorted numerically."""
    ips = set(_interface_ipv4s())
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))  # routing lookup only, sends nothing
            ips.add(sock.getsockname()[0])
        finally:
            sock.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None,
                                       socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    valid = [ip for ip in ips if _ipv4(ip) is not None]
    return sorted(valid, key=lambda ip: int(_ipv4(ip)))


def lan_urls(port: int, ips: list[str] | None = None) -> list[str]:
    """Same-Wi-Fi URLs (hostname + RFC1918 LAN IPs; never Tailscale IPs)."""
    urls: list[str] = []
    host = socket.gethostname().split(".")[0]
    if host:
        urls.append(f"http://{host}.local:{port}")
    for ip in (_candidate_ipv4s() if ips is None else ips):
        if _is_lan_ip(ip):
            url = f"http://{ip}:{port}"
            if url not in urls:
                urls.append(url)
    return urls


def tailscale_urls(port: int, ips: list[str] | None = None) -> list[str]:
    """Private Tailscale URLs (100.64.0.0/10 addresses only)."""
    urls: list[str] = []
    candidates = _candidate_ipv4s() if ips is None else ips
    # Dedupe while keeping a stable numeric order for valid addresses.
    unique = sorted({ip for ip in candidates if _ipv4(ip) is not None},
                    key=lambda ip: int(_ipv4(ip)))
    for ip in unique:
        if _is_tailscale_ip(ip):
            urls.append(f"http://{ip}:{port}")
    return urls


def access_urls(port: int) -> dict[str, list[str]]:
    """Separate same-Wi-Fi and Tailscale URLs from one interface scan."""
    ips = _candidate_ipv4s()
    return {"urls": lan_urls(port, ips),
            "tailscale_urls": tailscale_urls(port, ips)}


LOGIN_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Telugu Book — access code</title>
<style>body{font-family:system-ui,sans-serif;margin:0;min-height:100vh;display:grid;place-items:center;padding:20px;
background:radial-gradient(700px 400px at 20% 0%,rgba(91,61,240,.45),transparent),linear-gradient(150deg,#101d4d,#3157d5 60%,#5b3df0);color:#17203a}
.card{background:#fff;border-radius:24px;padding:30px;width:min(400px,100%);box-shadow:0 24px 60px rgba(0,0,0,.35)}
h1{margin:.2rem 0;color:#101d4d}
input{width:100%;padding:13px;font-size:18px;text-align:center;border:1.5px solid #d7deee;border-radius:12px;
letter-spacing:2px;text-transform:uppercase;box-sizing:border-box}
button{width:100%;padding:13px;margin-top:12px;font-size:16px;cursor:pointer;border:0;border-radius:12px;font-weight:800;color:#101d4d;background:linear-gradient(145deg,#ecd27a,#c9a227)}
.bad{color:#b3261e}
</style></head><body><div class="card">
<h1>Telugu Book</h1>
<p>Enter the access code shown in Settings &amp; Access in the Web UI
on this computer.</p>
__ERROR__
<form method="post" action="/login">
<input name="code" autocomplete="one-time-code" autocapitalize="characters"
 placeholder="XXXX-XXXX-XXXX" autofocus>
<button type="submit">Open</button></form>
<p>Use only on the same Wi-Fi or your family's private Tailscale network.
Do not share this code publicly.</p>
</div></body></html>"""


# -- Overall enhancements (Library/analytics/storage/backup/presets/...) --
# Backend lives in telugu_book.app_enhancements (separate module). Imported
# lazily so the Web UI still loads if that module is absent/older; the
# endpoints then answer 503 instead of breaking every other view.
def _app_enhancements():
    try:
        import importlib
        return importlib.import_module("telugu_book.app_enhancements")
    except Exception:
        return None


def _enh_call(name, *args, **kwargs):
    """Call app_enhancements.<name>, dropping kwargs it does not accept."""
    import inspect
    module = _app_enhancements()
    fn = getattr(module, name, None) if module is not None else None
    if fn is None:
        raise RuntimeError(
            "Overall-enhancements backend (app_enhancements) is not "
            "available in this install; reinstall the full zip "
            "(including src) preserving .venv and web-data.")
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if params and not any(
            q.kind == inspect.Parameter.VAR_KEYWORD
            for q in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **kwargs)


def _enh_payload(result, list_key="items"):
    """Normalise backend returns (list/dict/other) to a JSON dict."""
    if isinstance(result, dict):
        return result
    if isinstance(result, (list, tuple)):
        return {list_key: list(result)}
    if result is None:
        return {}
    return {"result": result}


def _zip_bytes(result) -> bytes:
    """Accept bytes / path / {'bytes'|'path'|'file'} from the backend."""
    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    if isinstance(result, dict):
        for key in ("bytes", "data", "content"):
            if isinstance(result.get(key), (bytes, bytearray)):
                return bytes(result[key])
        for key in ("path", "file", "filename", "zip_path"):
            if result.get(key):
                return Path(str(result[key])).read_bytes()
    if isinstance(result, (str, Path)):
        return Path(result).read_bytes()
    raise ValueError("Backend did not return a ZIP file")


def _ollama_models_detailed(
        base_url: str = "http://127.0.0.1:11434") -> list[dict]:
    """Installed Ollama models with sizes (localhost only, like
    available_models); [] when Ollama is not reachable."""
    try:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
                "localhost", "127.0.0.1", "::1"}:
            return []
        with urllib.request.urlopen(
                base_url.rstrip("/") + "/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    out = []
    for item in payload.get("models", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("model") or "").strip()
        if name:
            out.append({"name": name, "model": name,
                        "size": item.get("size"),
                        "size_bytes": item.get("size"),
                        "modified_at": item.get("modified_at"),
                        "details": item.get("details") or {}})
    return out



class WebApp:
    def __init__(self, data_dir: Path = Path("web-data"),
                 youtube_installer=None, telugu_ocr_installer=None, surya_installer=None,
                 **manager_kwargs):
        self.manager = JobManager(Path(data_dir), **manager_kwargs)
        # One-click YouTube tools setup; exposed only to localhost.
        self.youtube_installer = youtube_installer or \
            YouTubeToolsInstaller()
        # One-click Telugu OCR (tesseract + tel) setup; localhost only.
        self.telugu_ocr_installer = telugu_ocr_installer or \
            TeluguOcrInstaller()
        self.surya_installer = surya_installer or SuryaOcrInstaller()
        self.port = 8765
        self._client_ip_override: str | None = None  # tests simulate LAN
        self._code_lock = threading.Lock()
        self._login_lock = threading.Lock()
        # client IP -> {"failures": int, "locked_until": monotonic seconds}
        self._login_failures: dict[str, dict[str, float]] = {}
        self._access_code = self._load_or_create_code()
        # Family roles: existing single code = editor (full control);
        # optional viewer code (hashed) = view/download/chat only.
        # Localhost is always admin. Legacy plaintext editor code file
        # is kept so the code Sarat already shared keeps working and
        # stays visible in Settings on this computer.
        self.role_store = RoleStore(
            self.manager.data_dir, migrate_legacy=False)
        try:
            if self.role_store.verify_code(self._access_code) != "editor":
                self.role_store.set_code("editor", self._access_code)
        except Exception:
            pass
        self._secret = self._load_or_create_secret()

    # -- access code -------------------------------------------------------
    @property
    def _code_path(self) -> Path:
        return self.manager.data_dir / "access-code.json"

    def _load_or_create_code(self) -> str:
        try:
            code = json.loads(self._code_path.read_text(
                encoding="utf-8")).get("code", "")
            if isinstance(code, str) and len(code) >= 8:
                return code
        except (OSError, json.JSONDecodeError):
            pass
        return self._save_code(_new_access_code())

    def _save_code(self, code: str) -> str:
        self.manager.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._code_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"code": code}), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self._code_path)
        return code

    @property
    def access_code(self) -> str:
        with self._code_lock:
            return self._access_code

    def regenerate_code(self, role: str = "editor") -> str:
        role = (role or "editor").strip().lower()
        if role == "viewer":
            return self.role_store.regenerate_code("viewer")
        if role != "editor":
            raise ValueError("Role must be viewer or editor")
        with self._code_lock:
            self._access_code = self._save_code(_new_access_code())
            self.role_store.set_code("editor", self._access_code)
            return self._access_code

    def _load_or_create_secret(self) -> str:
        path = self.manager.data_dir / "server-secret.json"
        try:
            secret = json.loads(path.read_text(encoding="utf-8"))["secret"]
            if isinstance(secret, str) and len(secret) >= 32:
                return secret
        except Exception:
            pass
        secret = secrets.token_hex(32)
        self.manager.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"secret": secret}), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(path)
        return secret

    def role_for_code(self, supplied: str) -> str | None:
        if self.check_code(supplied):
            return "editor"
        return self.role_store.verify_code(supplied or "")

    def cookie_for_role(self, role: str) -> str:
        fingerprint = ""
        try:
            fingerprint = self.role_store.code_fingerprint(role) or ""
        except Exception:
            pass
        token = hmac.new(self._secret.encode(),
                         f"{role}:{fingerprint}".encode(),
                         hashlib.sha256).hexdigest()
        return f"{role}.{token}"

    def role_for(self, client_ip: str,
                 cookie_header: str | None) -> str | None:
        if _is_loopback(client_ip):
            return "admin"
        value = ""
        for part in (cookie_header or "").split(";"):
            name, _, val = part.strip().partition("=")
            if name == ACCESS_COOKIE:
                value = val
        if not value:
            return None
        if "." in value:
            role, _, _token = value.partition(".")
            if role in {"viewer", "editor"} and hmac.compare_digest(
                    value, self.cookie_for_role(role)):
                return role
            return None
        # Legacy cookie from before roles: editor.
        if hmac.compare_digest(value, _cookie_token(self.access_code)):
            return "editor"
        return None

    def check_code(self, supplied: str) -> bool:
        supplied = re.sub(r"[^A-Za-z0-9]", "", supplied or "").upper()
        expected = re.sub(r"[^A-Za-z0-9]", "", self.access_code).upper()
        return bool(supplied) and hmac.compare_digest(supplied, expected)

    def login_lockout_remaining(self, client_ip: str) -> int:
        """Seconds left in this IP's login lockout (0 = not locked)."""
        if _is_loopback(client_ip):
            return 0
        now = time.monotonic()
        with self._login_lock:
            state = self._login_failures.get(client_ip)
            if not state:
                return 0
            remaining = state.get("locked_until", 0) - now
            if remaining <= 0:
                if state.get("locked_until"):
                    self._login_failures.pop(client_ip, None)
                return 0
            return int(remaining) + (1 if remaining % 1 else 0)

    def record_login_failure(self, client_ip: str) -> int:
        """Count a wrong code; return lockout seconds if now locked."""
        if _is_loopback(client_ip):
            return 0
        now = time.monotonic()
        with self._login_lock:
            state = self._login_failures.setdefault(
                client_ip, {"failures": 0, "locked_until": 0})
            if state.get("locked_until", 0) > now:
                return self._lockout_seconds(state["locked_until"] - now)
            if state.get("locked_until"):
                state = {"failures": 0, "locked_until": 0}
                self._login_failures[client_ip] = state
            state["failures"] += 1
            if state["failures"] >= LOGIN_MAX_FAILED_ATTEMPTS:
                state["locked_until"] = now + LOGIN_LOCKOUT_SECONDS
                return LOGIN_LOCKOUT_SECONDS
            return 0

    @staticmethod
    def _lockout_seconds(remaining: float) -> int:
        return int(remaining) + (1 if remaining % 1 else 0)

    def clear_login_failures(self, client_ip: str) -> None:
        with self._login_lock:
            self._login_failures.pop(client_ip, None)

    def authorized(self, client_ip: str, cookie_header: str | None) -> bool:
        return self.role_for(client_ip, cookie_header) is not None

    def handler_class(self):
        manager = self.manager
        app = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "TeluguBookWeb/0.1"

            def log_message(self, *args):  # keep terminal clean; UI shows logs
                pass

            # -- helpers ---------------------------------------------------
            def send_json(self, payload, status=200):
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_UPLOAD_BYTES:
                    raise ValueError("Upload is larger than the 2 GB safety limit")
                return self.rfile.read(length) if length else b""

            def job_or_404(self, job_id: str):
                job = manager.jobs.get(job_id)
                if not job:
                    self.send_json({"error": "Job not found"}, 404)
                return job

            # -- LAN access -------------------------------------------------
            @property
            def client_ip(self) -> str:
                return app._client_ip_override or self.client_address[0]

            @property
            def is_local(self) -> bool:
                return _is_loopback(self.client_ip)

            def is_authorized(self) -> bool:
                return app.authorized(self.client_ip,
                                      self.headers.get("Cookie"))

            @property
            def role(self) -> str | None:
                return app.role_for(self.client_ip,
                                    self.headers.get("Cookie"))

            def require_role(self, action: str) -> bool:
                if role_can(self.role or "", action):
                    return True
                self.send_json(
                    {"error": "View-only access: this action needs the "
                              "editor code (ask on this computer in Settings "
                              "& Access)"}, 403)
                return False

            def require_editor(self, action="edit") -> bool:
                """Editor/admin only (viewer is read-only). Localhost is
                admin. Used for backup/restore/cleanup/bulk-delete/
                preset-save/model-test/library edits."""
                return self.require_role(action)

            def send_bytes(self, body, filename, content_type):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def enh_jobs(self):
                jobs = sorted(manager.jobs.values(),
                              key=lambda j: j.get("created_at") or 0,
                              reverse=True)
                return [manager.public(j) for j in jobs]

            def require_local_admin(self) -> bool:
                """Tools installation is localhost/admin only.

                A remote editor/viewer code must never be able to make
                the Mac download/install packages, even though editors
                can run books.
                """
                if self.is_local and self.role == "admin" and \
                        role_can(self.role, "install-tools"):
                    return True
                self.send_json(
                    {"error": "Tool installation can only be "
                              "started on this computer (localhost). "
                              "Family/editor/viewer access cannot "
                              "install tools."}, 403)
                return False

            def block_if_installing(self) -> bool:
                """True when a heavy action may proceed."""
                if app.youtube_installer.running:
                    self.send_json(
                        {"error": "YouTube tools are installing. Wait "
                                  "for setup to finish, then "
                                  "start/resume the book.",
                         "install": app.youtube_installer.state()}, 409)
                    return False
                if app.surya_installer.running:
                    self.send_json({"error": "Surya OCR is installing. Wait for setup to finish, then start/resume the book.", "install": app.surya_installer.state()}, 409); return False
                if app.telugu_ocr_installer.running:
                    self.send_json(
                        {"error": "Telugu OCR is installing. Wait for "
                                  "setup to finish, then start/resume "
                                  "the book.",
                         "install": app.telugu_ocr_installer.state()},
                        409)
                    return False
                return True

            def send_login(self, status=200, error="", retry_after=None):
                body = LOGIN_HTML.replace(
                    "__ERROR__",
                    f'<p class="bad">{error}</p>' if error else ""
                ).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                if retry_after:
                    self.send_header("Retry-After", str(retry_after))
                self.end_headers()
                self.wfile.write(body)

            def send_login_lockout(self, remaining: int):
                minutes = max(1, (remaining + 59) // 60)
                self.send_login(
                    429,
                    "Too many wrong access-code attempts. "
                    f"Try again in about {minutes} minute"
                    f"{'s' if minutes != 1 else ''}.",
                    retry_after=remaining)

            def require_auth(self) -> bool:
                """True if request may proceed; else response already sent."""
                if self.is_authorized():
                    return True
                self.send_json({"error": "Access code required"}, 401)
                return False

            def csrf_ok(self) -> bool:
                if self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return False
                origin = self.headers.get("Origin") or \
                    self.headers.get("Referer") or ""
                if not origin:
                    return True
                host = urllib.parse.urlparse(origin).netloc
                return host == (self.headers.get("Host") or "")

            # -- GET ---------------------------------------------------------
            def _restart_video_server(self):
                """Auto-restart crashed video server (.65: no endless 502).
                Generation is in a separate worker, so restarting this
                lightweight server recovers persisted jobs/progress."""
                import sys as _sys
                roots = [Path.cwd(), Path(__file__).resolve().parents[2]]
                for root in roots:
                    app_py = root / "video" / "app.py"
                    if not app_py.exists():
                        continue
                    py = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                    exe = str(py) if py.exists() else _sys.executable
                    try:
                        logf = open(root / "web-data" / "video-server.log", "ab")
                    except Exception:
                        logf = subprocess.DEVNULL
                    try:
                        subprocess.Popen([exe, str(app_py), "--web", "--port", "8770"],
                                         cwd=str(root), stdout=logf,
                                         stderr=subprocess.STDOUT,
                                         start_new_session=True)
                    except Exception:
                        continue
                    for _ in range(30):
                        time.sleep(0.5)
                        try:
                            with urllib.request.urlopen(
                                    "http://127.0.0.1:8770/api/health", timeout=2) as r:
                                if r.status == 200:
                                    return True
                        except Exception:
                            pass
                return False

            def proxy_video(self, method):
                """Same-origin /video/* -> 127.0.0.1:8770/*; on crash,
                auto-restart the video server and retry once (.65)."""
                import http.client
                parsed = urllib.parse.urlparse(self.path)
                target = parsed.path[len("/video"):] or "/"
                if parsed.query:
                    target += "?" + parsed.query
                body = self.read_body() if method == "POST" else None
                headers = {}
                if self.headers.get("Content-Type"):
                    headers["Content-Type"] = self.headers["Content-Type"]
                resp = data = None
                last_exc = None
                for attempt in range(2):
                    conn = http.client.HTTPConnection("127.0.0.1", 8770, timeout=30)
                    try:
                        conn.request(method, target, body=body, headers=headers)
                        resp = conn.getresponse()
                        data = resp.read()
                        break
                    except Exception as exc:
                        last_exc = exc
                        if attempt == 0 and self._restart_video_server():
                            continue
                    finally:
                        conn.close()
                if resp is None:
                    # Never endless 502: tell UI recovery path; jobs/progress
                    # are on disk and Previous videos can resume them.
                    self.send_json({"error": "Real Video server crashed and "
                                    "auto-restart failed. Quit launcher, relaunch "
                                    "one command, Real Video -> Previous videos -> "
                                    "Resume (done scenes reused). (" + str(last_exc) + ")",
                                    "recoverable": True}, 502)
                    return
                self.send_response(resp.status)
                self.send_header("Content-Type",
                                 resp.getheader("Content-Type") or "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                try:
                    if path == "/login":
                        if self.is_authorized():
                            self.send_response(302)
                            self.send_header("Location", "/")
                            self.end_headers()
                        else:
                            self.send_login()
                        return
                    if not self.is_authorized():
                        if path == "/":
                            self.send_login()
                        else:
                            self.send_json(
                                {"error": "Access code required"}, 401)
                        return
                    if path == "/video" or path.startswith("/video/"):
                        self.proxy_video("GET")
                        return
                    if path == "/api/access":
                        port = self.server.server_address[1]
                        payload = {"local": self.is_local,
                                   "role": self.role,
                                   "viewer_code_set": app.role_store.has_code(
                                       "viewer"),
                                   **access_urls(port)}
                        if self.is_local:  # code only ever shown on this computer
                            payload["code"] = app.access_code
                        self.send_json(payload)
                    elif path == "/":
                        body = INDEX_HTML.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                        self.end_headers()
                        self.wfile.write(body)
                    elif path == "/api/health":
                        query = urllib.parse.parse_qs(parsed.query)
                        payload = health(
                            backend=(query.get("llm_backend") or ["ollama"])[0],
                            llm_url=(query.get("llm_url") or
                                     ["http://127.0.0.1:11434"])[0],
                            model=(query.get("model") or [""])[0],
                            source_language=(query.get("source_language")
                                             or ["sanskrit"])[0],
                            ocr_langs=(query.get("ocr_langs") or [""])[0],
                            image_model=(query.get("image_model")
                                         or [""])[0],
                            conversion_mode=(
                                query.get("conversion_mode")
                                or ["book"])[0])
                        payload["can_install_youtube_tools"] = bool(
                            self.is_local and self.role == "admin")
                        payload["can_install_telugu_ocr"] = bool(
                            self.is_local and self.role == "admin")
                        payload["can_install_surya_ocr"] = bool(
                            self.is_local and self.role == "admin")
                        payload["surya_ocr"] = surya_status()
                        # Install log/state is shown only on this computer.
                        if self.is_local:
                            payload["youtube_install"] = \
                                app.youtube_installer.state()
                            payload["telugu_ocr_install"] = \
                                app.telugu_ocr_installer.state()
                            payload["surya_install"] = app.surya_installer.state()
                        self.send_json(payload)
                    elif path == "/api/setup/youtube":
                        if not self.require_local_admin():
                            return
                        self.send_json({
                            "install": app.youtube_installer.state(),
                            "youtube": youtube_setup_status(),
                            "can_install": True})
                    elif path == "/api/setup/telugu-ocr":
                        if not self.require_local_admin():
                            return
                        self.send_json({
                            "install":
                                app.telugu_ocr_installer.state(),
                            "telugu_ocr": telugu_ocr_status(),
                            "can_install": True})
                    elif path == "/api/setup/surya-ocr":
                        if not self.require_local_admin(): return
                        refresh = (urllib.parse.parse_qs(parsed.query)
                                   .get("refresh") or [""])[0] == "1"
                        self.send_json({"install": app.surya_installer.state(), "surya_ocr": surya_status(force=refresh), "can_install": True})
                    elif path == "/api/models":
                        query = urllib.parse.parse_qs(parsed.query)
                        url = (query.get("llm_url") or
                               ["http://127.0.0.1:11434"])[0]
                        models = available_models(url)
                        self.send_json({"models": models,
                                        "default_model": default_model(models)})
                    elif path == "/api/download-history":
                        if not role_can(self.role or "", "download-history"):
                            self.send_json({"error": "Editor/admin only"}, 403)
                        else:
                            self.send_json({"history": manager.download_history()})
                    elif path == "/api/scanned-search":
                        q = (urllib.parse.parse_qs(parsed.query).get("q") or [""])[0]
                        self.send_json({"results": manager.scanned_search(q)})
                    elif match := re.fullmatch(r"/api/tools/([a-f0-9]{12})/([^/]+)", path):
                        tool_dir = (manager.data_dir / "tools" / match.group(1)).resolve()
                        tool_path = (tool_dir / Path(urllib.parse.unquote(match.group(2))).name).resolve()
                        if tool_dir not in tool_path.parents or not tool_path.is_file():
                            self.send_json({"error": "File not available"}, 404)
                        else:
                            body = tool_path.read_bytes()
                            self.send_response(200)
                            self.send_header("Content-Type", mimetypes.guess_type(tool_path.name)[0] or "application/octet-stream")
                            self.send_header("Content-Disposition", f'attachment; filename="{tool_path.name}"')
                            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/scanned-thumbnail", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            try:
                                body = manager.scanned_thumbnail(job)
                            except Exception:
                                self.send_json({"error": "Thumbnail not available"}, 404)
                            else:
                                self.send_response(200)
                                self.send_header("Content-Type", "image/jpeg")
                                self.send_header("Cache-Control", "private, max-age=86400")
                                self.send_header("Content-Length", str(len(body)))
                                self.end_headers(); self.wfile.write(body)
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/telemetry-cover", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            try:
                                body = manager.telemetry_cover(job)
                            except Exception:
                                self.send_json({"error": "Cover not available"}, 404)
                            else:
                                self.send_response(200)
                                self.send_header("Content-Type", "image/jpeg")
                                self.send_header("Cache-Control", "private, max-age=86400")
                                self.send_header("Content-Length", str(len(body)))
                                self.end_headers(); self.wfile.write(body)
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/scanned-page", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            page = int((urllib.parse.parse_qs(parsed.query).get("page") or ["1"])[0])
                            self.send_json(manager.scanned_page(job, page))
                    elif path == "/api/library":
                        query = urllib.parse.parse_qs(parsed.query)
                        def q1(*names):
                            for n in names:
                                if query.get(n):
                                    return query[n][0]
                            return ""
                        fav = q1("favorite", "favourite")
                        payload = _enh_payload(_enh_call(
                            "library_view", self.enh_jobs(),
                            manager.data_dir,
                            query=q1("q", "query", "search"),
                            source_type=q1("source_type", "type", "kind"),
                            status=q1("status"), tag=q1("tag"),
                            favorite=(True if fav in {"1", "true", "yes"}
                                      else False if fav in
                                      {"0", "false", "no"} else None),
                            collection=q1("collection")), "items")
                        if "items" not in payload:
                            for key in ("books", "jobs", "entries",
                                        "library", "results"):
                                if isinstance(payload.get(key), list):
                                    payload["items"] = payload[key]
                                    break
                        payload.setdefault("items", [])
                        if "duplicate_groups" not in payload:
                            try:
                                payload["duplicate_groups"] = _enh_call(
                                    "duplicate_groups", self.enh_jobs())
                            except Exception:
                                payload["duplicate_groups"] = []
                        if "meta" not in payload:
                            try:
                                payload["meta"] = _enh_call(
                                    "load_library_meta", manager.data_dir)
                            except Exception:
                                payload["meta"] = {}
                        payload["role"] = self.role
                        self.send_json(payload)
                    elif path == "/api/analytics":
                        payload = _enh_payload(_enh_call(
                            "analytics", self.enh_jobs(),
                            manager.data_dir), "analytics")
                        payload.setdefault("build", APP_BUILD)
                        self.send_json(payload)
                    elif path in {"/api/telemetry",
                                  "/api/telemetry/viewer",
                                  "/api/telemetry/calls",
                                  "/api/telemetry/books",
                                  "/api/telemetry/runs"}:
                        # Viewer aggregates are read-only: view-only
                        # family access may see them; export below
                        # stays editor/admin only.
                        query = {k: v[0] for k, v in
                                 urllib.parse.parse_qs(
                                     parsed.query).items()}
                        try:
                            viewer = manager.telemetry_viewer(query)
                        except ValueError as exc:
                            self.send_json({"error": str(exc)}, 400)
                            return
                        if path == "/api/telemetry/calls":
                            payload = {"calls": viewer["calls"],
                                       "filters": viewer["filters"]}
                        elif path == "/api/telemetry/books":
                            payload = {"by_book": viewer["by_book"],
                                       "book_sections": viewer.get(
                                           "book_sections", []),
                                       "facets": viewer["facets"],
                                       "filters": viewer["filters"]}
                        elif path == "/api/telemetry/runs":
                            payload = {"runs": viewer["runs"],
                                       "filters": viewer["filters"]}
                        elif path == "/api/telemetry/viewer" or query:
                            payload = {"telemetry": viewer,
                                       "viewer": viewer}
                        else:
                            payload = {
                                "telemetry": manager.telemetry_summary()}
                        payload.update({"build": APP_BUILD,
                                        "role": self.role})
                        self.send_json(payload)
                    elif path in {"/api/telemetry/export.csv",
                                  "/api/telemetry/export.json"}:
                        # Export contains every book title + usage row:
                        # editor/admin only, like backup download.
                        if not self.require_editor("settings"):
                            return
                        query = {k: v[0] for k, v in
                                 urllib.parse.parse_qs(
                                     parsed.query).items()}
                        try:
                            if path.endswith(".csv"):
                                body = manager.telemetry.export_csv(
                                    params=query or None)
                                self.send_bytes(
                                    body, "token-telemetry.csv",
                                    "text/csv")
                            else:
                                body = manager.telemetry.export_json(
                                    params=query or None)
                                self.send_bytes(
                                    body, "token-telemetry.json",
                                    "application/json")
                        except ValueError as exc:
                            self.send_json({"error": str(exc)}, 400)
                    elif path == "/api/storage":
                        self.send_json(_enh_payload(_enh_call(
                            "storage_report", manager.data_dir,
                            self.enh_jobs()), "storage"))
                    elif path == "/api/cleanup":
                        if not self.require_editor("settings"):
                            return
                        self.send_json(_enh_payload(_enh_call(
                            "cleanup_candidates", manager.data_dir),
                            "candidates"))
                    elif path == "/api/backup":
                        # Backup download is editor/admin only: it
                        # contains every book/checkpoint on this computer.
                        if not self.require_editor("settings"):
                            return
                        try:
                            manager.telemetry.checkpoint()
                        except Exception:
                            pass
                        body = _zip_bytes(_enh_call(
                            "create_backup_zip", manager.data_dir))
                        self.send_bytes(
                            body, "telugu-book-backup.zip",
                            "application/zip")
                    elif path == "/api/diagnostics":
                        models = _ollama_models_detailed()
                        payload = _enh_payload(_enh_call(
                            "diagnostics", manager.data_dir,
                            models=models,
                            setup={"build": APP_BUILD}), "checks")
                        payload.setdefault("build", APP_BUILD)
                        self.send_json(payload)
                    elif path == "/api/presets":
                        payload = _enh_payload(_enh_call(
                            "list_presets", manager.data_dir), "presets")
                        if "presets" not in payload:
                            for key in ("items", "templates"):
                                if isinstance(payload.get(key), list):
                                    payload["presets"] = payload[key]
                                    break
                        payload.setdefault("presets", [])
                        payload["role"] = self.role
                        self.send_json(payload)
                    elif path == "/api/models/manager":
                        query = urllib.parse.parse_qs(parsed.query)
                        url = (query.get("llm_url") or
                               ["http://127.0.0.1:11434"])[0]
                        detailed = _ollama_models_detailed(url)
                        try:
                            result = _enh_call("model_manager", detailed)
                        except TypeError:
                            result = _enh_call(
                                "model_manager",
                                [m["name"] for m in detailed])
                        payload = _enh_payload(result, "models")
                        if "models" not in payload:
                            for key in ("items", "installed"):
                                if isinstance(payload.get(key), list):
                                    payload["models"] = payload[key]
                                    break
                        payload.setdefault("models", detailed)
                        payload.setdefault(
                            "default_model",
                            default_model([m["name"] for m in detailed]))
                        payload["role"] = self.role
                        self.send_json(payload)

                    elif path == "/api/studio/overview":
                        query = urllib.parse.parse_qs(parsed.query)
                        job = self.job_or_404((query.get("job_id") or [""])[0])
                        if job:
                            payload = manager.studio_overview(job)
                            payload["role"] = self.role
                            self.send_json(payload)
                    elif path == "/api/productivity/overview":
                        payload = manager.productivity_overview()
                        payload["role"] = self.role
                        self.send_json(payload)
                    elif path == "/api/productivity/search":
                        query = urllib.parse.parse_qs(parsed.query)
                        q = (query.get("q") or [""])[0]
                        ids = [i for i in (query.get("book_ids") or [""])[0].split(",") if i]
                        fields = [f for f in (query.get("fields") or [""])[0].split(",") if f]
                        self.send_json({"results": _prod.search_books(
                            manager._book_dicts(ids or None), q,
                            fields=fields or None,
                            kinds=[k for k in (query.get("kinds") or [""])[0].split(",") if k] or None,
                            limit=100)})
                    elif path == "/api/productivity/quality":
                        books = manager._book_dicts()
                        self.send_json({"queue": _prod.quality_queue(books, limit=300),
                                        "summary": _prod.quality_summary(books),
                                        "correction_progress": _prod.correction_progress(books)})
                    elif path == "/api/productivity/resources":
                        self.send_json(manager.resources())
                    elif path == "/api/productivity/inbox":
                        self.send_json(manager.inbox_status())
                    elif path in {"/api/productivity/catalog.csv",
                                  "/api/productivity/catalog.json"}:
                        try:
                            meta = _enh_call("load_library_meta", manager.data_dir)
                        except Exception:
                            meta = {}
                        jobs = [manager.public(j) for j in manager.jobs.values()]
                        if path.endswith(".csv"):
                            self.send_bytes(_pops.export_library_catalog_csv(
                                jobs, library_meta=meta).encode("utf-8"),
                                "library-catalog.csv", "text/csv; charset=utf-8")
                        else:
                            self.send_bytes(_pops.export_library_catalog_json(
                                jobs, library_meta=meta).encode("utf-8"),
                                "library-catalog.json", "application/json")
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/reading", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.send_json(manager.reading_book(job))
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/export/(annotations|chat|study|flashcards)\.(md|txt|csv)", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            kind, ext = match.group(2), match.group(3)
                            book = manager.book_dict(job)
                            if kind == "flashcards":
                                cards = _prod.flashcards_from_pratipadartha(
                                    book, book_title=book["title"],
                                    include_context=True)
                                body = _prod.flashcards_to_anki_csv(cards)
                                name, ctype = "flashcards-anki.csv", "text/csv; charset=utf-8"
                            else:
                                fmt = "markdown" if ext == "md" else "txt"
                                if kind == "annotations":
                                    body = _prod.export_annotations(
                                        book["notes"], book_title=book["title"], format=fmt)
                                elif kind == "chat":
                                    body = _prod.export_chat(
                                        book["chat"], book_title=book["title"], format=fmt)
                                else:
                                    body = _prod.export_study_notes(
                                        book["notes"], book["chat"],
                                        book_title=book["title"], format=fmt)
                                name = f"{kind}.{ext}"
                                ctype = "text/markdown; charset=utf-8" if ext == "md" else "text/plain; charset=utf-8"
                            self.send_bytes(body.encode("utf-8"),
                                            f"{_slug(job['title'])}-{name}", ctype)
                    elif path == "/api/jobs":
                        jobs = sorted(manager.jobs.values(),
                                      key=lambda j: j["created_at"], reverse=True)
                        models = available_models()
                        self.send_json({"jobs": [manager.public(j) for j in jobs],
                                        "models": models,
                                        "default_model": default_model(models),
                                        "stages": STAGES})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.send_json({"job": manager.public(job),
                                            "events": manager.events(job["id"]),
                                            "chat": job.get("chat", [])})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/events", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.stream_events(job)
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/verses", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            job_dir = manager.job_dir(job["id"])
                            chunks = load_processed_chunks(
        job_dir, (job.get("options") or {}).get("output_name") or "telugu-book")
                            overrides = load_review_overrides(job_dir)
                            verses = []
                            for c in chunks:
                                if c["id"].startswith("page-"):
                                    continue
                                edit = overrides.get(c["id"]) or {}
                                if edit:
                                    c = {**c, "fields": {**c.get("fields", {}),
                                         **{k: edit[k] for k in REVIEW_FIELDS
                                            if k in edit}},
                                         "reviewed": bool(edit.get("reviewed"))}
                                verses.append(c)
                            self.send_json({"verses": verses})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/images", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.send_json({"images": manager.images(job)})
                    elif path == "/api/queue":
                        self.send_json(manager.queue_status())
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/search", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            query = (urllib.parse.parse_qs(parsed.query)
                                     .get("q") or [""])[0]
                            self.send_json(
                                {"results": manager.search(job, query)})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/glossary", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.send_json(
                                {"glossary": manager.glossary(job)})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/notes", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            store = NotesStore(manager.job_dir(job["id"]))
                            self.send_json({"notes": store.list_notes()})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/audio", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.send_json(manager.audio_status(job))
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/audio/([^/]+)", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            name = Path(urllib.parse.unquote(
                                match.group(2))).name
                            audio_path = (manager.job_dir(job["id"])
                                          / "output" / "audio" / name)
                            if not audio_path.is_file() or \
                                    audio_path.suffix.lower() not in {
                                        ".wav", ".aiff", ".mp3"}:
                                self.send_json(
                                    {"error": "Audio not available"}, 404)
                            else:
                                body = audio_path.read_bytes()
                                self.send_response(200)
                                self.send_header(
                                    "Content-Type",
                                    mimetypes.guess_type(name)[0]
                                    or "audio/wav")
                                self.send_header("Content-Length",
                                                 str(len(body)))
                                self.end_headers()
                                self.wfile.write(body)
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/download/([^/]+)", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.download(job, urllib.parse.unquote(match.group(2)))
                    else:
                        self.send_json({"error": "Not found"}, 404)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    self.send_json({"error": str(exc)}, 500)

            def stream_events(self, job):
                subscriber = manager.subscribe(job["id"])
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    initial = {"event": {"kind": "status",
                                         "message": job.get("detail", "")},
                               "job": manager.public(job)}
                    self.wfile.write(
                        f"data: {json.dumps(initial, ensure_ascii=False)}\n\n"
                        .encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            payload = subscriber.get(timeout=20)
                            self.wfile.write(
                                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                                .encode("utf-8"))
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                finally:
                    manager.unsubscribe(job["id"], subscriber)

            def download(self, job, name: str):
                allowed = {d["name"] for d in manager._downloads(job)}
                if name not in allowed:
                    self.send_json({"error": "File not available"}, 404)
                    return
                job_dir = manager.job_dir(job["id"])
                path = (job_dir / name if name in {"input.pdf", "source.html"}
                        else job_dir / "output" / name)
                body = path.read_bytes()
                manager.record_download(job, name, self.role)
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    mimetypes.guess_type(name)[0] or "application/octet-stream")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{_slug(job["title"])}-{name}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            # -- POST --------------------------------------------------------
            def do_POST(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                try:
                    if path == "/login":
                        form = urllib.parse.parse_qs(
                            self.read_body().decode("utf-8", "replace"))
                        remaining = app.login_lockout_remaining(
                            self.client_ip)
                        if remaining:
                            self.send_login_lockout(remaining)
                        elif (login_role := app.role_for_code(
                                (form.get("code") or [""])[0])):
                            app.clear_login_failures(self.client_ip)
                            forwarded_proto = (
                                self.headers.get("X-Forwarded-Proto") or ""
                            ).split(",")[0].strip().lower()
                            secure = ("; Secure"
                                      if forwarded_proto == "https" else "")
                            self.send_response(302)
                            self.send_header("Location", "/")
                            self.send_header(
                                "Set-Cookie",
                                f"{ACCESS_COOKIE}="
                                f"{app.cookie_for_role(login_role)}; "
                                "Path=/; HttpOnly; SameSite=Lax; "
                                f"Max-Age=2592000{secure}")
                            self.end_headers()
                        else:
                            remaining = app.record_login_failure(
                                self.client_ip)
                            if remaining:
                                self.send_login_lockout(remaining)
                            else:
                                self.send_login(401, "Wrong access code.")
                        return
                    if not self.require_auth():
                        return
                    if not self.csrf_ok():
                        self.send_json({"error": "Cross-site request "
                                                 "blocked"}, 403)
                        return
                    if path == "/video" or path.startswith("/video/"):
                        self.proxy_video("POST")
                        return
                    if path == "/api/access/regenerate":
                        if not self.is_local:
                            self.send_json({"error": "Only on this computer"}, 403)
                            return
                        payload = {}
                        try:
                            payload = json.loads(self.read_body() or b"{}")
                        except Exception:
                            payload = {}
                        role = str(payload.get("role") or "editor")
                        self.send_json({"code": app.regenerate_code(role),
                                        "role": role})
                    elif path == "/api/setup/youtube/install":
                        # Browser payload is ignored completely: the
                        # installer uses fixed argv/requirements only.
                        self.read_body()
                        if not self.require_local_admin():
                            return
                        active = manager.active_work()
                        if active:
                            self.send_json(
                                {"error": "A book is queued/running "
                                          f"({active[0]}). Wait for it "
                                          "to finish or stop it before "
                                          "installing YouTube tools, so "
                                          "packages do not change "
                                          "underneath running work.",
                                 "install":
                                     app.youtube_installer.state()},
                                409)
                            return
                        started, state = app.youtube_installer.start()
                        if not started:
                            self.send_json(
                                {"error": "YouTube tools are already "
                                          "installing. Watch the "
                                          "install log below.",
                                 "install": state}, 409)
                            return
                        self.send_json({"install": state}, 202)
                    elif path == "/api/setup/telugu-ocr/install":
                        self.read_body()  # payload ignored; fixed argv
                        if not self.require_local_admin():
                            return
                        active = manager.active_work()
                        if active:
                            self.send_json(
                                {"error": "A book is queued/running "
                                          f"({active[0]}). Wait for it "
                                          "to finish or stop it before "
                                          "installing Telugu OCR.",
                                 "install":
                                     app.telugu_ocr_installer.state()},
                                409)
                            return
                        started, state = \
                            app.telugu_ocr_installer.start()
                        if not started:
                            self.send_json(
                                {"error": "Telugu OCR is already "
                                          "installing. Watch the "
                                          "install log below.",
                                 "install": state}, 409)
                            return
                        self.send_json({"install": state}, 202)
                    elif path == "/api/setup/surya-ocr/install":
                        self.read_body()
                        if not self.require_local_admin(): return
                        active = manager.active_work()
                        if active:
                            self.send_json({"error": f"A book is queued/running ({active[0]}). Wait or stop it before installing Surya OCR.", "install": app.surya_installer.state()}, 409); return
                        started, state = app.surya_installer.start()
                        if not started:
                            self.send_json({"error": "Surya OCR is already installing. Watch the install log below.", "install": state}, 409); return
                        self.send_json({"install": state}, 202)
                    elif path == "/api/precheck/youtube":
                        if not self.require_role("create"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        url = str(payload.get("url") or "").strip()
                        if not url:
                            raise ValueError("Paste a YouTube URL first")
                        parse_youtube_url(url)  # host/id validation
                        options = _options_from(payload)
                        metadata = fetch_youtube_metadata(
                            url,
                            max_videos=options["youtube_max_videos"])
                        analysis = analyze_youtube_metadata(
                            metadata, model=options.get("model"),
                            workers=options.get("workers", 4),
                            transcription_engine=options[
                                "youtube_transcription_engine"],
                            transcription_model=options[
                                "youtube_transcription_model"],
                            use_captions=options["youtube_use_captions"],
                            sample_minutes=options[
                                "youtube_sample_minutes"])
                        analysis["time_estimate"] = {
                            "minutes_low": analysis["total_minutes_low"],
                            "minutes_likely": analysis[
                                "total_minutes_likely"],
                            "minutes_high": analysis["total_minutes_high"],
                        }
                        self.send_json({"precheck": analysis})
                    elif path == "/api/precheck/website":
                        if not self.require_role("create"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        url = str(payload.get("url") or "").strip()
                        if not url:
                            raise ValueError("Paste a website URL first")
                        assert_public_url(url)
                        crawl = bool(payload.get("website_crawl"))
                        max_chapters = _int_from(
                            payload.get("website_max_chapters", 60),
                            "Maximum website chapters", 1, 500)
                        if crawl:
                            preview = preview_website_chapters(
                                url, max_chapters=max_chapters)
                            chapters = preview.get("chapters") or []
                            analysis = analyze_website_blocks(
                                [], chapters=[{"heading": c.get("title"),
                                               "paragraphs": []}
                                              for c in chapters])
                            analysis["chapters_preview"] = chapters
                            analysis["warnings"] = list(
                                analysis.get("warnings") or []) + list(
                                preview.get("warnings") or [])
                        else:
                            fetched = fetch_website(url)
                            data = extract_readable(
                                fetched["html"], fetched["final_url"])
                            analysis = analyze_website_blocks(
                                data.get("blocks") or [])
                            analysis["title"] = data.get("title")
                        units = analysis.get("estimated_units") or 0
                        analysis["time_estimate"] = estimate_time(
                            units, model=payload.get("model"),
                            workers=_workers_from(payload.get("workers", 4)))
                        self.send_json({"precheck": analysis})
                    elif path == "/api/precheck/pdf-url":
                        if not self.require_role("create"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        url = str(payload.get("url") or "").strip()
                        if not url:
                            raise ValueError("Paste a PDF / archive.org link first")
                        resolved = resolve_pdf_url(url)
                        hints = resolved.get("archive") or {}
                        warnings = []
                        if hints.get("language_hint") == "hindi":
                            warnings.append(
                                "Archive detected Hindi: choose Source "
                                "language Hindi (Hindi instructions + "
                                "Sanskrit mantras), OCR languages blank "
                                "(auto cross-checks hin vs san+hin), "
                                "Archive OCR Auto, Split spreads Auto "
                                "(Never for landscape single pages), "
                                "DPI 400 for small pocket books, Sample first.")
                        if hints.get("full_text_url"):
                            warnings.append(
                                "Archive full OCR text exists: Advanced "
                                "-> Archive OCR Auto uses it per page only "
                                "when clearly cleaner than local OCR "
                                "(Prefer = use when usable, Off = local "
                                "only). Watermarks are stripped; Om "
                                "misreads are repaired only in mantra "
                                "context, doubtful mantras stay marked.")
                        # Body sample from Archive OCR leaves (Sandhya
                        # -> 5-9); UI auto-fills Pages when Sample is
                        # ticked so it is visible before Process.
                        sample_rec = archive_body_sample(
                            hints,
                            source_language=(
                                hints.get("language_hint") or "hindi"))
                        if sample_rec:
                            warnings.append(
                                "Sample pages auto-filled: "
                                + sample_rec["page_spec"] + " -- "
                                + sample_rec["reason"]
                                + " Verify Pages before Process; "
                                "explicit Pages are respected.")
                        analysis = {
                            "ok": True, "title": resolved.get("title"),
                            "page_count": hints.get("page_count"),
                            "estimated_units": None,
                            "archive": hints, "warnings": warnings,
                            "sample_recommendation": sample_rec or {
                                "page_spec": "",
                                "reason": "Enter explicit body Pages "
                                          "(e.g. 5-9) for the sample; "
                                          "blank Pages + Sample no "
                                          "longer means pages 1-5."},
                            "time_estimate": {"minutes_low": None,
                                              "minutes_high": None},
                        }
                        self.send_json({"precheck": analysis})
                    elif path == "/api/precheck/pdf":
                        if not self.require_role("create"):
                            return
                        content_type = self.headers.get("Content-Type", "")
                        body = self.read_body()
                        if not content_type.startswith("multipart/form-data"):
                            raise ValueError("Choose a PDF file first")
                        fields, files = parse_multipart(body, content_type)
                        if "pdf" not in files:
                            raise ValueError("Choose a PDF file first")
                        _filename, data = files["pdf"]
                        if not data.startswith(b"%PDF-"):
                            raise ValueError("Selected file is not a PDF")
                        import tempfile as _tempfile
                        with _tempfile.NamedTemporaryFile(
                                suffix=".pdf", delete=False) as tmp:
                            tmp.write(data)
                            tmp_path = Path(tmp.name)
                        try:
                            analysis = analyze_pdf(
                                tmp_path, pages=fields.get("pages") or None)
                        finally:
                            tmp_path.unlink(missing_ok=True)
                        units = analysis.get("estimated_units") or 0
                        if fields.get("conversion_mode") == "telugu-text":
                            # Plain OCR: no per-verse LLM generation.
                            _sel = analysis.get("selected_pages") or []
                            selected = (len(_sel) if isinstance(_sel, list)
                                        else _sel) or analysis.get(
                                            "page_count") or 0
                            analysis["conversion_mode"] = "telugu-text"
                            analysis.setdefault("warnings", []).append(
                                "Telugu scanned PDF -> Text PDF: plain "
                                "tel OCR only (no translation/images); "
                                "check Setup status for the tel pack.")
                            analysis["time_estimate"] = {
                                "minutes_low": max(1, round(selected * 0.2)),
                                "minutes_high": max(2, round(selected * 1.5)),
                                "assumptions": "OCR only, roughly "
                                               "0.2-1.5 min/page; "
                                               "optional LLM correction "
                                               "adds time."}
                        else:
                            analysis["time_estimate"] = estimate_time(
                                units, model=fields.get("model"),
                                workers=_workers_from(
                                    fields.get("workers", 4)))
                        self.send_json({"precheck": analysis})
                    elif match := re.fullmatch(
                            r"/api/queue/([a-f0-9]{12})/(move|cancel)", path):
                        if not self.require_role("queue"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        if match.group(2) == "move":
                            result = manager.queue_move(
                                match.group(1),
                                int(payload.get("direction") or -1))
                        else:
                            result = manager.queue_cancel(match.group(1))
                        self.send_json(result)
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/epub", path):
                        if not self.require_role("regenerate"):
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.send_json({"epub": manager.make_epub(job)})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/audio/generate", path):
                        if not self.require_role("regenerate"):
                            return
                        if not self.block_if_installing():
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            manager.generate_audio(
                                job, force=bool(payload.get("force")))
                            self.send_json(manager.audio_status(job))
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/audio/stop", path):
                        if not self.require_role("stop"):
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            manager.stop_audio(job)
                            self.send_json({"stopping": True})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/notes", path):
                        if not self.require_role("notes-write"):
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            store = NotesStore(manager.job_dir(job["id"]))
                            action = str(payload.get("action") or "add")
                            if action == "add":
                                note = store.add_note(
                                    str(payload.get("verse_id") or ""),
                                    str(payload.get("text") or ""),
                                    author=str(payload.get("author")
                                               or "Family"),
                                    bookmark=bool(payload.get("bookmark")))
                                self.send_json({"note": note})
                            elif action == "bookmark":
                                note = store.set_bookmark(
                                    str(payload.get("verse_id") or ""),
                                    bool(payload.get("bookmark", True)),
                                    author=str(payload.get("author")
                                               or "Family"))
                                self.send_json({"note": note})
                            elif action == "update":
                                note = store.update_note(
                                    str(payload.get("id") or ""),
                                    text=payload.get("text"),
                                    author=payload.get("author"),
                                    bookmark=payload.get("bookmark"))
                                self.send_json({"note": note})
                            elif action == "delete":
                                deleted = store.delete_note(
                                    str(payload.get("id") or ""))
                                self.send_json({"deleted": deleted})
                            else:
                                raise ValueError("Unknown notes action")
                    elif path in {"/api/scanned-tools", "/api/scanned-preview", "/api/ocr-sample-check"}:
                        if not self.require_role("create"):
                            return
                        content_type = self.headers.get("Content-Type", "")
                        fields, files = parse_multipart(self.read_body(), content_type)
                        pdf_files = [(k, files[k]) for k in sorted(files) if k == "pdf" or k.startswith("pdf_")]
                        if not pdf_files:
                            raise ValueError("Choose PDF file(s) first")
                        for _k, (_fn, data) in pdf_files:
                            if not data.startswith(b"%PDF-"):
                                raise ValueError("Selected file is not a PDF")
                        if path == "/api/ocr-sample-check":
                            import tempfile as _tf
                            from .precheck import ocr_sample_preflight
                            lang = fields.get("scanned_ocr_language") or "telugu"
                            if lang not in SCANNED_OCR_LANGUAGES:
                                lang = "telugu"
                            with _tf.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                                tmp.write(pdf_files[0][1][1]); tmp_path = Path(tmp.name)
                            try:
                                _corr_llm = None
                                if fields.get("correction_model"):
                                    from .llm import LocalLLM as _LLM
                                    _corr_llm = _LLM(
                                        "ollama",
                                        fields["correction_model"],
                                        timeout=900, retries=1,
                                        think=False)
                                    _ok, _d = _corr_llm.health()
                                    if not _ok:
                                        _corr_llm = None
                                result = ocr_sample_preflight(
                                    tmp_path, language=lang,
                                    ocr_langs=SCANNED_OCR_LANGUAGES[lang],
                                    vision_model=(fields.get(
                                        "vision_model") or None),
                                    surya=fields.get("surya_ocr") in ("1","true","on","yes"),
                                    correction_llm=_corr_llm,
                                    correction_model=fields.get(
                                        "correction_model") or "",
                                    source_kind=(fields.get(
                                        "scanned_source_kind")
                                        if fields.get("scanned_source_kind")
                                        in SCANNED_SOURCE_KINDS
                                        else "printed"))
                                result.pop("vision_texts", None)
                                self.send_json(result)
                            finally:
                                tmp_path.unlink(missing_ok=True)
                        elif path == "/api/scanned-preview":
                            import base64 as _b64, io as _io, tempfile as _tf
                            from .pdf_pages import render_page as _render
                            with _tf.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                                tmp.write(pdf_files[0][1][1]); tmp_path = Path(tmp.name)
                            try:
                                image = _render(tmp_path, 1, 150).convert("RGB")
                                angle, crop_box = 0, None
                                try:
                                    from .scanned_features import estimate_skew_angle
                                    angle = estimate_skew_angle(image)
                                except Exception:
                                    pass
                                buf = _io.BytesIO(); image.save(buf, format="JPEG", quality=80)
                                self.send_json({"angle": angle, "crop_box": crop_box,
                                                "image": "data:image/jpeg;base64," + _b64.b64encode(buf.getvalue()).decode()})
                            finally:
                                tmp_path.unlink(missing_ok=True)
                        else:
                            from . import scanned_tools as _tools
                            tool_id = uuid.uuid4().hex[:12]
                            tool_dir = manager.data_dir / "tools" / tool_id
                            tool_dir.mkdir(parents=True, exist_ok=True)
                            inputs = []
                            for i, (_k, (filename, data)) in enumerate(pdf_files):
                                dest = tool_dir / f"input-{i}-{_safe_filename(filename)}"
                                dest.write_bytes(data); inputs.append(dest)
                            action = fields.get("action") or "compress"
                            out_dir = tool_dir / "output"
                            out_dir.mkdir(parents=True, exist_ok=True)
                            ranges = fields.get("ranges") or ""
                            if action == "compress":
                                outputs = []
                                for inp in inputs:
                                    dest = out_dir / f"{inp.stem}-compressed.pdf"
                                    _tools.compress_pdf(
                                        inp, dest, quality=fields.get(
                                            "quality") or "balanced")
                                    outputs.append(dest)
                            elif action == "split":
                                result = _tools.split_pdf(
                                    inputs[0], out_dir,
                                    ranges=ranges or None,
                                    every_n=None if ranges else 10)
                                outputs = [Path(x) for x in
                                           result.get("outputs") or
                                           sorted(out_dir.glob("*.pdf"))]
                            elif action == "merge":
                                dest = out_dir / "merged.pdf"
                                _tools.merge_pdfs(inputs, dest,
                                                  add_file_bookmarks=True)
                                outputs = [dest]
                            elif action == "extract_pages":
                                dest = out_dir / "extracted-pages.pdf"
                                _tools.extract_pages(
                                    inputs[0], dest, ranges or "1")
                                outputs = [dest]
                            elif action == "extract_images":
                                dest = out_dir / "extracted-images.zip"
                                _tools.extract_images_zip(inputs[0], dest)
                                outputs = [dest]
                            else:
                                raise ValueError("Unknown PDF tool action")
                            self.send_json({"files": [
                                {"name": Path(o).name, "size": Path(o).stat().st_size,
                                 "url": f"/api/tools/{tool_id}/{urllib.parse.quote(Path(o).name)}"}
                                for o in outputs]})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/scanned-correct", path):
                        if not self.require_role("edit"):
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            self.send_json(manager.scanned_correct(
                                job, int(payload.get("page") or 1),
                                str(payload.get("old") or ""),
                                str(payload.get("new") or "")))
                    elif path == "/api/jobs":
                        if not self.require_role("create"):
                            return
                        if not self.block_if_installing():
                            return
                        self.create_job()
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/chat", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            result = manager.chat(job, payload.get("question", ""))
                            self.send_json(result)
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/review", path):
                        if not self.require_role("edit"):
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            if job["status"] in {"queued", "running", "downloading"}:
                                raise ValueError("Cannot review while job is running")
                            payload = json.loads(self.read_body() or b"{}")
                            edit = save_review_override(
                                manager.job_dir(job["id"]),
                                str(payload.get("verse_id") or ""), payload)
                            self.send_json({"saved": True, "edit": edit})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/add-pages", path):
                        if not self.require_role("start"):
                            return
                        if not self.block_if_installing():
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            manager.add_pages(
                                job, payload.get("pages"),
                                payload.get("model"), payload.get("workers"),
                                payload.get("quality_model"),
                                options=payload.get("options") or payload)
                            self.send_json({"job": manager.public(job)})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/resume", path):
                        if not self.require_role("resume"):
                            return
                        if not self.block_if_installing():
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            manager.resume(
                                job, payload.get("model"),
                                payload.get("workers"),
                                payload.get("quality_model"),
                                options=payload.get("options") or payload)
                            self.send_json({"job": manager.public(job)})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/convert-text-pdf",
                            path):
                        if not self.require_role("create"):
                            return
                        if not self.block_if_installing():
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            new_job = manager.convert_source_to_text_pdf(job)
                            self.send_json(
                                {"job": manager.public(new_job),
                                 "source_job_id": job["id"]})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/regenerate-images",
                            path):
                        if not self.require_role("regenerate"):
                            return
                        if not self.block_if_installing():
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            manager.regenerate_images(
                                job,
                                options=payload.get("options") or payload,
                                target=payload.get("target"))
                            self.send_json({"job": manager.public(job)})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/regenerate-bhavam",
                            path):
                        if not self.require_role("regenerate"):
                            return
                        if not self.block_if_installing():
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            manager.regenerate_bhavam(
                                job,
                                options=payload.get("options") or payload,
                                target=payload.get("target"))
                            self.send_json({"job": manager.public(job)})
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/stop", path):
                        if not self.require_role("stop"):
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            manager.stop(job)
                            self.send_json({"job": manager.public(job)})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/delete", path):
                        if not self.require_role("delete"):
                            return
                        job = self.job_or_404(match.group(1))
                        if job:
                            if job["status"] in {"queued", "running", "downloading"}:
                                raise ValueError("Cannot delete a running job")
                            manager.job_queue.cancel(job["id"])
                            manager.jobs.pop(job["id"], None)
                            shutil.rmtree(manager.job_dir(job["id"]),
                                          ignore_errors=True)
                            self.send_json({"deleted": job["id"]})
                    elif path == "/api/library" or re.fullmatch(
                            r"/api/library/([a-f0-9]{12})", path):
                        if not self.require_editor("edit"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        match = re.fullmatch(
                            r"/api/library/([a-f0-9]{12})", path)
                        job_id = (match.group(1) if match else
                                  str(payload.get("job_id")
                                      or payload.get("id") or ""))
                        if job_id not in manager.jobs:
                            self.send_json({"error": "Job not found"}, 404)
                            return
                        tags = payload.get("tags")
                        if isinstance(tags, str):
                            tags = [t.strip() for t in
                                    re.split(r"[,;]", tags) if t.strip()]
                        result = _enh_call(
                            "update_library_entry", manager.data_dir,
                            job_id, tags=tags,
                            favorite=payload.get("favorite",
                                                 payload.get("favourite")),
                            collection=payload.get("collection"))
                        self.send_json(_enh_payload(result, "entry"))
                    elif path == "/api/cleanup":
                        if not self.require_editor("settings"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        categories = (payload.get("categories")
                                      or payload.get("selected")
                                      or payload.get("category") or [])
                        if isinstance(categories, str):
                            categories = [categories]
                        if not categories:
                            raise ValueError(
                                "Choose at least one cleanup category")
                        result = _enh_call(
                            "perform_cleanup", manager.data_dir,
                            list(categories))
                        self.send_json(_enh_payload(result, "cleaned"))
                    elif path == "/api/backup":
                        if not self.require_editor("settings"):
                            return
                        try:
                            manager.telemetry.checkpoint()
                        except Exception:
                            pass
                        body = _zip_bytes(_enh_call(
                            "create_backup_zip", manager.data_dir))
                        self.send_bytes(body, "telugu-book-backup.zip",
                                        "application/zip")
                    elif path == "/api/restore":
                        if not self.require_editor("settings"):
                            return
                        if any(j.get("status") in
                               {"queued", "running", "downloading"}
                               for j in manager.jobs.values()):
                            self.send_json(
                                {"error": "Stop the running book before "
                                          "restoring a backup"}, 409)
                            return
                        content_type = self.headers.get(
                            "Content-Type", "")
                        body = self.read_body()
                        if content_type.startswith("multipart/form-data"):
                            _fields, files = parse_multipart(
                                body, content_type)
                            if not files:
                                raise ValueError(
                                    "Choose a backup ZIP file first")
                            body = next(iter(files.values()))[1]
                        if not body.startswith(b"PK"):
                            raise ValueError(
                                "That file is not a backup ZIP")
                        result = _enh_call(
                            "restore_backup_zip", manager.data_dir, body)
                        # Reload restored jobs so Library/My Books agree.
                        manager.jobs.clear()
                        manager._load_existing()
                        manager.job_queue.prune(set(manager.jobs))
                        payload = _enh_payload(result, "restored")
                        payload["jobs"] = len(manager.jobs)
                        self.send_json(payload)
                    elif path == "/api/presets":
                        if not self.require_editor("settings"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        name = str(payload.get("name") or "").strip()
                        kind = str(payload.get("kind") or "new").strip()
                        settings = payload.get("settings")
                        if not name:
                            raise ValueError("Give the preset a name")
                        if not isinstance(settings, dict):
                            raise ValueError("Preset settings are missing")
                        result = _enh_call(
                            "save_preset", manager.data_dir, name, kind,
                            settings)
                        self.send_json(_enh_payload(result, "preset"))
                    elif path == "/api/presets/delete":
                        if not self.require_editor("settings"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        result = _enh_call(
                            "delete_preset", manager.data_dir,
                            str(payload.get("name") or ""),
                            str(payload.get("kind") or "new"))
                        self.send_json(_enh_payload(result, "deleted"))
                    elif path == "/api/models/test":
                        if not self.require_editor("settings"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        model = str(payload.get("model") or "").strip()
                        if not model:
                            raise ValueError("Choose a model to test")
                        backend = str(payload.get("backend")
                                      or payload.get("llm_backend")
                                      or "ollama")
                        if backend not in {"ollama", "llamacpp"}:
                            raise ValueError("Unknown local LLM backend")
                        url = str(payload.get("llm_url")
                                  or "http://127.0.0.1:11434")
                        try:
                            timeout = max(5, min(60, int(
                                payload.get("timeout") or 30)))
                        except (TypeError, ValueError):
                            timeout = 30
                        started = time.time()
                        try:
                            # LocalLLM refuses non-localhost URLs.
                            llm = LocalLLM(backend, model, url,
                                           timeout=timeout, retries=1)
                            reply = generate_local(
                                llm, "Reply with one short word.",
                                "Reply with: OK", max_tokens=16,
                                temperature=0)
                            self.send_json({
                                "ok": True, "model": model,
                                "reply": str(reply)[:200],
                                "seconds": round(time.time() - started, 2)})
                        except Exception as exc:
                            self.send_json({
                                "ok": False, "model": model,
                                "error": str(exc),
                                "seconds": round(time.time() - started, 2)})

                    elif path == "/api/productivity/quality/action":
                        if not self.require_editor("edit"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        action = str(payload.get("action") or "")
                        items = payload.get("items") or []
                        approved, queued, skipped = 0, [], []
                        if action == "approve":
                            for item in items:
                                job = manager.jobs.get(str(item.get("book_id") or ""))
                                verse_id = str(item.get("verse_id") or "")
                                if not job or not verse_id:
                                    skipped.append(item); continue
                                overrides = load_review_overrides(manager.job_dir(job["id"]))
                                prior = overrides.get(verse_id) or {}
                                save_review_override(manager.job_dir(job["id"]), verse_id,
                                                     {**prior, "reviewed": True})
                                approved += 1
                        elif action == "rerun":
                            # Existing selective quality re-run runs on
                            # Resume with a quality model; queue each
                            # affected book once (checkpoints reused).
                            seen = set()
                            for item in items:
                                jid = str(item.get("book_id") or "")
                                if jid in seen:
                                    continue
                                seen.add(jid)
                                job = manager.jobs.get(jid)
                                if not job or job.get("status") in {"queued", "running", "downloading"}:
                                    skipped.append(item); continue
                                try:
                                    manager.resume(job, quality_model=str(
                                        payload.get("quality_model") or "") or None)
                                    queued.append(jid)
                                except Exception:
                                    skipped.append(item)
                        else:
                            raise ValueError("Choose approve or rerun")
                        self.send_json({"approved": approved, "queued": queued,
                                        "skipped": len(skipped)})
                    elif path == "/api/productivity/metadata":
                        if not self.require_editor("edit"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        ids = [str(i) for i in payload.get("ids") or []]
                        ids = [i for i in ids if i in manager.jobs]
                        if not ids:
                            raise ValueError("Select at least one book")
                        title = str(payload.get("title") or "").strip()
                        author = payload.get("author")
                        tags = payload.get("tags")
                        if isinstance(tags, str):
                            tags = [t.strip() for t in re.split(r"[,;]", tags) if t.strip()]
                        collection = payload.get("collection")
                        for jid in ids:
                            job = manager.jobs[jid]
                            if title:
                                # Bulk rename: same title only sensible
                                # for one book; suffix others to avoid
                                # identical names.
                                job["title"] = title if len(ids) == 1 else f"{title} ({jid[:4]})"
                                if isinstance(job.get("options"), dict):
                                    job["options"]["title"] = job["title"]
                            if author is not None:
                                job["author"] = str(author).strip()[:200]
                            manager._save(job)
                            if tags is not None or collection is not None:
                                _enh_call("update_library_metadata",
                                          manager.data_dir, jid,
                                          tags=tags, collection=collection)
                        self.send_json({"updated": ids})
                    elif path == "/api/productivity/queue":
                        if not self.require_editor("queue"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        state = manager._productive_state()
                        action = str(payload.get("action") or "")
                        if action == "pause":
                            state["queue"] = _pops.pause_queue(state.get("queue"), reason="Paused from Productivity")
                        elif action == "resume":
                            state["queue"] = _pops.resume_queue(state.get("queue"))
                        elif action == "schedule":
                            state["queue"] = _pops.set_queue_schedule(
                                state.get("queue"),
                                enabled=bool(payload.get("enabled")),
                                start=payload.get("start") or "22:00",
                                end=payload.get("end") or "07:00")
                        else:
                            raise ValueError("Choose pause, resume or schedule")
                        manager._save_productive_state(state)
                        if action == "resume" or (action == "schedule" and manager.queue_gate().get("can_run")):
                            manager._ensure_queue_worker()
                        self.send_json({"queue_gate": manager.queue_gate(),
                                        "queue": manager.queue_status()})
                    elif path == "/api/productivity/inbox/queue":
                        if not self.require_editor("create"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        self.send_json(manager.inbox_queue(payload.get("options") or {}))
                    elif path == "/api/productivity/inbox/upload":
                        if not self.require_editor("upload"):
                            return
                        body = self.read_body()
                        _fields, files = parse_multipart(
                            body, self.headers.get("Content-Type", ""))
                        if not files:
                            raise ValueError("Choose PDF file(s) first")
                        folder = manager.data_dir / "inbox"
                        folder.mkdir(parents=True, exist_ok=True)
                        saved = []
                        for filename, data in files.values():
                            name = Path(filename).name
                            if not name.lower().endswith(".pdf") or not data.startswith(b"%PDF"):
                                continue
                            target = folder / name
                            if target.exists():
                                target = folder / f"{target.stem}-{uuid.uuid4().hex[:6]}.pdf"
                            target.write_bytes(data)
                            saved.append(target.name)
                        if not saved:
                            raise ValueError("No valid PDF files were uploaded")
                        self.send_json({"saved": saved, **manager.inbox_queue({})})
                    elif path == "/api/productivity/autobackup":
                        if not self.require_editor("settings"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        state = manager._productive_state()
                        ab = state.get("autobackup") or {}
                        for key in ("enabled", "interval_hours", "keep"):
                            if key in payload:
                                ab[key] = payload[key]
                        ab["enabled"] = bool(ab.get("enabled"))
                        ab["interval_hours"] = max(1, min(720, float(ab.get("interval_hours") or 24)))
                        ab["keep"] = max(1, min(100, int(ab.get("keep") or 7)))
                        state["autobackup"] = ab
                        manager._save_productive_state(state)
                        result = {"autobackup": ab}
                        if payload.get("run_now"):
                            result.update(manager.run_autobackup(force=True))
                        elif ab["enabled"]:
                            result.update(manager.run_autobackup())
                        self.send_json(result)
                    elif path == "/api/studio/action":
                        payload = json.loads(self.read_body() or b"{}")
                        job = manager.jobs.get(str(payload.get("job_id") or ""))
                        if not job:
                            raise ValueError("Choose a processed book first")
                        action = str(payload.get("action") or "")
                        read_actions = {"ocr_diff", "dict_export", "terminology",
                                        "compare_models", "consistency",
                                        "incremental_plan", "version_diff",
                                        "annotations_export", "change_list",
                                        "proofread", "sanskrit_analysis",
                                        "parallel_export",
                                        # studio3 read-only reports; its one
                                        # mutation, separation_override, is
                                        # editor-only like the seg_* edits.
                                        "confidence", "repair_plan",
                                        "ocr_compare", "separation",
                                        "summaries", "study_questions",
                                        "transliteration", "concordance",
                                        "duplicates", "readability",
                                        "tables_figures", "audio_manifest",
                                        "pronunciation_glossary"}
                        if action not in read_actions and not self.require_editor("edit"):
                            return
                        self.send_json(manager.studio_action(
                            job, action, payload.get("payload") or {}))
                    elif path == "/api/productivity/compare":
                        payload = json.loads(self.read_body() or b"{}")
                        left = manager.jobs.get(str(payload.get("left") or ""))
                        right = manager.jobs.get(str(payload.get("right") or ""))
                        if not left or not right:
                            raise ValueError("Choose two processed books to compare")
                        self.send_json(_prod.compare_books(
                            manager.book_dict(left), manager.book_dict(right)))
                    elif path == "/api/jobs/bulk-export":
                        # Download only: viewer may export, like other
                        # book downloads. Bulk delete below is editor-only.
                        payload = json.loads(self.read_body() or b"{}")
                        ids = [str(i) for i in (payload.get("ids")
                                                or payload.get("job_ids")
                                                or [])]
                        ids = [i for i in ids if i in manager.jobs]
                        if not ids:
                            raise ValueError("Select at least one book")
                        body = _zip_bytes(_enh_call(
                            "bulk_export_zip", manager.data_dir,
                            self.enh_jobs(), ids))
                        self.send_bytes(body, "telugu-books-export.zip",
                                        "application/zip")
                    elif path == "/api/jobs/bulk-delete":
                        if not self.require_editor("delete"):
                            return
                        payload = json.loads(self.read_body() or b"{}")
                        ids = [str(i) for i in (payload.get("ids")
                                                or payload.get("job_ids")
                                                or [])]
                        deleted, skipped = [], []
                        for job_id in ids:
                            job = manager.jobs.get(job_id)
                            if not job or job.get("status") in {
                                    "queued", "running", "downloading"}:
                                skipped.append(job_id)
                                continue
                            manager.job_queue.cancel(job_id)
                            manager.jobs.pop(job_id, None)
                            shutil.rmtree(manager.job_dir(job_id),
                                          ignore_errors=True)
                            deleted.append(job_id)
                        self.send_json({"deleted": deleted,
                                        "skipped": skipped})
                    else:
                        self.send_json({"error": "Not found"}, 404)
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, 400)
                except Exception as exc:
                    self.send_json({"error": str(exc)}, 500)

            def do_DELETE(self):
                parsed = urllib.parse.urlparse(self.path)
                try:
                    if not self.is_authorized():
                        self.send_json(
                            {"error": "Access code required"}, 401)
                        return
                    if not self.csrf_ok():
                        self.send_json(
                            {"error": "Cross-site request blocked"}, 403)
                        return
                    if parsed.path == "/api/presets":
                        if not self.require_editor("settings"):
                            return
                        query = urllib.parse.parse_qs(parsed.query)
                        result = _enh_call(
                            "delete_preset", manager.data_dir,
                            (query.get("name") or [""])[0],
                            (query.get("kind") or ["new"])[0])
                        self.send_json(_enh_payload(result, "deleted"))
                    else:
                        self.send_json({"error": "Not found"}, 404)
                except Exception as exc:
                    self.send_json({"error": str(exc)}, 500)

            def create_job(self):
                content_type = self.headers.get("Content-Type", "")
                body = self.read_body()
                if content_type.startswith("multipart/form-data"):
                    fields, files = parse_multipart(body, content_type)
                    if "import_file" in files:
                        filename, data = files["import_file"]
                        parsed = parse_source_import(Path(filename).name, data)
                        options = _options_from(fields)
                        options["pages"] = None
                        if options["sample"] and not options["max_verses"]:
                            options["max_verses"] = 12
                        if not options.get("title"): options["title"] = parsed.get("title") or Path(filename).stem
                        if not options.get("source_note"):
                            options["source_note"] = f"Imported from {filename}" + (f" by {parsed['author']}" if parsed.get("author") else "")
                        job = manager.create_job(options, {"type": "import", "name": Path(filename).name, "title": options["title"]})
                        blocks = []
                        for chapter in parsed.get("chapters") or []:
                            if chapter.get("title"): blocks.append({"kind":"heading","level":2,"text":chapter["title"]})
                            for para in chapter.get("paragraphs") or []:
                                blocks.append({"kind":"paragraph","level":0,"text":para})
                        payload = {"title": parsed.get("title") or options["title"], "blocks": blocks,
                                   "text": parsed.get("text") or "", "import_summary": import_summary(parsed)}
                        (manager.job_dir(job["id"])/"website.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                        (manager.job_dir(job["id"])/"source-import.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
                        manager.emit(job, "progress", f"Imported {filename}: {len(blocks)} block(s)", stage="download", progress=5)
                        manager.start(job)
                        self.send_json({"job": manager.public(job), "jobs": [manager.public(job)]}, 201)
                        return
                    pdf_files = [files[k] for k in sorted(files)
                                 if k == "pdf" or k.startswith("pdf_")]
                    if not pdf_files:
                        raise ValueError("Choose a local PDF file first")
                    if len(pdf_files) > 50:
                        raise ValueError("Batch limit is 50 PDFs")
                    for filename, data in pdf_files:
                        if not data.startswith(b"%PDF-"):
                            raise ValueError(
                                f"Selected file is not a PDF: {filename}")
                    options = _options_from(fields)
                    if options["source_language"] == "auto":
                        raise ValueError(
                            "Source language Auto is for Website/YouTube "
                            "URL sources; choose Sanskrit, Telugu, Hindi "
                            "or English for a PDF")
                    if len(pdf_files) == 1:
                        options = resolve_sample_options(
                            options, pdf_bytes=pdf_files[0][1])
                    elif options.get("sample") and not options.get("pages"):
                        raise ValueError(
                            "Batch Sample needs explicit Pages (body "
                            "pages such as 5-9); auto body sample "
                            "works for a single PDF via Pre-check.")
                    jobs = []
                    for filename, data in pdf_files:
                        job = manager.create_job(options, {
                            "type": "upload",
                            "name": _safe_filename(filename),
                            "title": Path(filename).stem})
                        manager.emit(
                            job, "progress",
                            f"Uploaded {filename} ({len(data) / 1e6:.1f} MB)"
                            + (f" · batch {len(jobs)+1}/{len(pdf_files)}"
                               if len(pdf_files) > 1 else ""),
                            stage="download", progress=5)
                        manager.start(job, uploaded_bytes=data)
                        jobs.append(job)
                    job = jobs[0]
                else:
                    payload = json.loads(body or b"{}")
                    url = (payload.get("url") or "").strip()
                    source_type = (payload.get("source_type") or "url")
                    if source_type not in {"url", "website", "youtube"}:
                        raise ValueError("Unknown source type")
                    if not url:
                        raise ValueError(
                            "Paste a YouTube video or playlist URL first"
                            if source_type == "youtube" else
                            "Paste a website URL first"
                            if source_type == "website" else
                            "Paste a PDF or archive.org URL first")
                    if source_type == "youtube":
                        # Exact YouTube host/id validation; private/local
                        # and lookalike hosts are rejected here.
                        url = parse_youtube_url(url).canonical_url
                    else:
                        assert_public_url(url)
                    options = _options_from(payload)
                    if (options["conversion_mode"] == "telugu-text"
                            and source_type != "url"):
                        raise ValueError(
                            "Telugu scanned PDF -> Text PDF needs a "
                            "PDF file or PDF link, not a "
                            "webpage/YouTube source")
                    if source_type == "website":
                        # Pages do not apply; sample = first paragraphs.
                        options["pages"] = None
                        if options["sample"] and not options["max_verses"]:
                            options["max_verses"] = 12
                    elif source_type == "youtube":
                        # Pages do not apply; sample = first minutes.
                        options["pages"] = None
                    elif options["source_language"] == "auto":
                        raise ValueError(
                            "Source language Auto is for Website/YouTube "
                            "URL sources; choose Sanskrit, Telugu, Hindi "
                            "or English for a PDF")
                    if source_type == "url":
                        options = resolve_sample_options(options, url=url)
                    job = manager.create_job(options, {
                        "type": source_type, "url": url, "name": url,
                        "title": options.get("title") or "Telugu Book"})
                    manager.emit(
                        job, "progress",
                        f"YouTube URL received: {url} (audio will be "
                        "fetched and transcribed locally)"
                        if source_type == "youtube"
                        else f"URL received: {url}",
                        stage="download", progress=1)
                    manager.start(job)
                self.send_json({"job": manager.public(job), "jobs": [manager.public(j) for j in locals().get("jobs", [job])]}, 201)

        return Handler

    def serve(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        self.port = port
        server = ThreadingHTTPServer((host, port), self.handler_class())
        from .platform_support import device_name, firewall_hint
        print(f"Telugu Book web UI on {device_name()}: "
              f"http://127.0.0.1:{port}")
        if host not in {"127.0.0.1", "localhost", "::1"}:
            urls = access_urls(port)
            for url in urls["urls"]:
                print(f"From other devices on the same Wi-Fi: {url}")
            for url in urls["tailscale_urls"]:
                print("Family over internet (private Tailscale): "
                      f"{url}")
            if not urls["tailscale_urls"]:
                print("Family over internet: install/sign in to "
                      "Tailscale on this computer, then restart this server "
                      "to see the private Tailscale address.")
            print(f"Access code for other devices: {self.access_code}")
            print("Private access only: same Wi-Fi or Tailscale. Do not "
                  "port-forward, use Tailscale Funnel, or otherwise "
                  "expose this publicly. Anyone with the code has full "
                  f"job control. {firewall_hint()}")
        print("Leave this window open. Press Ctrl+C only to stop.")
        print(f"Jobs and outputs are stored under: {self.manager.data_dir.resolve()}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


def ocr_only_mode() -> bool:
    """True when launched OCR-only (run.bat -OcrOnly / run.sh
    --ocr-only / --ocr-only): Ollama was deliberately not
    installed. Text PDF only must work fully without it."""
    return os.environ.get("TELUGU_BOOK_OCR_ONLY", "").strip().lower() \
        in {"1", "true", "yes", "on"}


def health(backend: str = "ollama",
           llm_url: str = "http://127.0.0.1:11434",
           model: str = "", source_language: str = "sanskrit",
           ocr_langs: str = "", image_model: str = "",
           conversion_mode: str = "book",
           ocr_only: bool | None = None) -> dict:
    """Setup status for the Web UI (the in-browser equivalent of --check).

    Ollama/models/images are optional (.52): OCR/Text PDF only
    (Tesseract/Surya) works without Ollama; they are needed only
    for Telugu Book translation, chat, Vision OCR and LLM
    correction, so their absence never turns setup red."""
    if ocr_only is None:
        ocr_only = ocr_only_mode()
    checks = [{"label": "Telugu Book build", "ok": True,
               "detail": APP_BUILD}]
    from .docx_book import find_libreoffice as _find_lo
    from .pdf_pages import find_tesseract as _find_tess
    for label, found in [("Tesseract", _find_tess()),
                         ("LibreOffice", _find_lo())]:
        checks.append({"label": label, "ok": bool(found),
                       "detail": found or "not found"})
    # OCR language packs needed for the selected source language.
    try:
        wanted = ocr_langs or Config(
            source_language=source_language,
            conversion_mode=conversion_mode).ocr_langs
    except Exception:
        wanted = ocr_langs or "san+hin"
    tesseract = _find_tess()
    if tesseract:
        try:
            import subprocess
            listed = subprocess.run(
                [tesseract, "--list-langs"], text=True,
                capture_output=True, timeout=10).stdout.split()
            missing = [x for x in wanted.split("+") if x not in listed]
            checks.append({
                "label": f"OCR languages ({wanted})",
                "ok": not missing,
                "detail": "installed" if not missing
                          else f"missing: {', '.join(missing)}"})
        except Exception as exc:
            checks.append({"label": f"OCR languages ({wanted})",
                           "ok": False, "detail": str(exc)})
    tel_ocr = telugu_ocr_status()
    tel_needed = (conversion_mode == "telugu-text"
                  or source_language == "telugu"
                  or "tel" in wanted.split("+"))
    checks.append({
        "label": "Telugu OCR (tesseract tel pack)",
        "ok": bool(tel_ocr["tesseract"] and tel_ocr["tel"]),
        "optional": not tel_needed,
        "detail": ("installed (tel)" if tel_ocr["tel"] else
                   "Telugu (tel) pack missing — needed for Telugu "
                   "scanned PDF -> Text PDF. " + tel_ocr["setup_hint"])})
    backend = backend if backend in {"ollama", "llamacpp"} else "ollama"
    label = "Ollama" if backend == "ollama" else "llama.cpp"
    try:
        llm = LocalLLM(backend, model or default_model(), llm_url,
                       timeout=5, retries=1)
        ok, detail = llm.health()
        if not ok:
            detail += (" — optional: OCR/Text PDF only works "
                       "without Ollama; needed for Telugu Book "
                       "translation, chat, Vision OCR and LLM "
                       "correction")
        checks.append({"label": label, "ok": ok, "optional": True,
                       "detail": detail})
        if backend == "ollama":
            models = available_models(llm_url)
            checks.append({
                "label": "Installed Ollama models",
                "ok": bool(models), "optional": True,
                "detail": ", ".join(models) or
                "none pulled yet — optional for OCR/Text PDF only"})
    except Exception as exc:
        checks.append({"label": label, "ok": False, "optional": True,
                       "detail": str(exc) +
                       " — optional for OCR/Text PDF only"})
    ok, detail = image_backend_available(image_model or None)
    checks.append({"label": "Local images", "ok": ok,
                   "optional": True, "detail": detail})
    yt = youtube_setup_status()
    checks.append({
        "label": "YouTube fetch (yt-dlp)", "ok": yt["yt_dlp"],
        "optional": True,
        "detail": yt["yt_dlp_detail"] if yt["yt_dlp"] else
        "not found — needed only for YouTube books. " + yt["setup_hint"]})
    checks.append({
        "label": "YouTube audio decode (ffmpeg)", "ok": yt["ffmpeg"],
        "optional": True,
        "detail": yt["ffmpeg_detail"] if yt["ffmpeg"] else
        "not found — needed only for YouTube books. " + yt["setup_hint"]})
    checks.append({
        "label": "YouTube transcription (local Whisper)",
        "ok": bool(yt["engine"]), "optional": True,
        "detail": (f"{yt['engine']} ready (mlx-whisper preferred on "
                   "Apple Silicon, then faster-whisper, then "
                   "openai-whisper); transcription model downloads "
                   "once on first use"
                   if yt["engine"] else
                   "no mlx-whisper/faster-whisper/openai-whisper "
                   "installed — needed only for YouTube books. "
                   + yt["setup_hint"])})
    surya = surya_status()
    checks.append({"label": "Surya OCR", "ok": surya["ready"], "optional": True,
        "detail": "installed and ready (default for Telugu scanned if ticked)" if surya["ready"] else "not installed — Settings & Access → Setup status → Install Surya OCR (~1.4 GB model)"})
    return {"checks": checks, "youtube": yt, "surya_ocr": surya,
            "telugu_ocr": tel_ocr, "build": APP_BUILD,
            "ocr_only": bool(ocr_only)}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="telugu-book-web",
        description="Local web UI + chatbot for the Telugu book pipeline")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Bind address (default LAN/private Tailscale, access-code "
                             "protected; 127.0.0.1 = this computer only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path("web-data"))
    parser.add_argument(
        "--ocr-only", action="store_true",
        help="OCR/Text PDF only: Ollama optional/not installed "
             "(run.bat -OcrOnly / run.sh --ocr-only)")
    args = parser.parse_args(argv)
    if args.ocr_only:
        os.environ["TELUGU_BOOK_OCR_ONLY"] = "1"
    WebApp(args.data_dir).serve(args.host, args.port)
    return 0



INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Telugu Book — Local Web UI + Chatbot</title>
<style>
:root{color-scheme:light;
--navy:#101d4d;--navy2:#1b2f73;--blue:#3157d5;--violet:#5b3df0;--gold:#c9a227;--gold2:#ecd27a;--goldsoft:#fdf6dd;
--bg:#eef2ff;--card:#ffffff;--ink:#17203a;--muted:#66708c;--line:#e3e8f5;--line2:#d7deee;
--bad:#b3261e;--ok:#128a52;--warn:#92600a;
--r:20px;--r-s:12px;--shadow:0 6px 22px rgba(20,35,90,.08);--shadow-lift:0 14px 34px -12px rgba(20,35,90,.28)}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans Telugu","Noto Sans",sans-serif;
background:linear-gradient(180deg,#e7edff,#f7f8fc 260px);color:var(--ink);line-height:1.55;font-size:15.5px;-webkit-font-smoothing:antialiased}
h1,h2,h3{letter-spacing:-.01em}button,input,select,textarea{font:inherit}
::selection{background:var(--gold2)}
[hidden]{display:none!important}
/* ---------- app shell ---------- */
.app{min-height:100vh}
.sidebar{position:fixed;inset:0 auto 0 0;width:258px;z-index:40;display:flex;flex-direction:column;
background:linear-gradient(180deg,#101d4d,#1b2f73 70%,#243a86);color:#fff;padding:22px 16px 16px;
box-shadow:8px 0 34px -20px rgba(16,29,77,.75);transition:width .2s,transform .25s}
.brand{display:flex;gap:13px;align-items:center;padding:2px 6px 20px;border-bottom:1px solid rgba(255,255,255,.14);margin-bottom:18px}
.brandmark{width:50px;height:50px;flex:0 0 auto;border-radius:15px;display:flex;align-items:center;justify-content:center;
background:linear-gradient(145deg,var(--gold2),var(--gold) 60%,#a87f10);color:var(--navy);
box-shadow:0 10px 22px -8px rgba(201,162,39,.9),inset 0 1px 0 rgba(255,255,255,.55)}
.brand h1{margin:0;font-size:22px;font-weight:800;line-height:1.1}.brand .gold{color:var(--gold2)}
.brandsub{color:#b9c6f5;font-size:11px;margin-top:4px;letter-spacing:.07em;text-transform:uppercase;font-weight:700}
.menu{display:flex;flex-direction:column;gap:5px;overflow-y:auto;padding-bottom:6px}
.navgroup{color:#8fa3d9;font-size:11px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;padding:14px 13px 3px}
.navdivider{border-top:1px solid rgba(255,255,255,.14);margin:12px 4px 8px}
.navchev{margin-left:auto;font-size:13px;opacity:.8;transition:transform .15s}
#toolsToggle[aria-expanded="true"] .navchev{transform:rotate(90deg)}
#toolsNav{display:flex;flex-direction:column;gap:5px}
#toolsNav[hidden]{display:none}
#toolsNav .navitem{padding-left:22px}
body.nav-collapsed .navgroup,body.nav-collapsed .navchev{display:none}
.createsheet .bigchoices{grid-template-columns:1fr;margin:14px 0}
.createsheet h2{margin:0}
.card>h2:first-child{margin-top:0}
.navitem{display:flex;align-items:center;gap:12px;width:100%;text-align:left;background:transparent;color:#dbe4ff;
border:0;border-radius:13px;padding:11px 13px;font-weight:600;min-height:47px;cursor:pointer;transition:background .15s,color .15s}
.navitem:hover{background:#26397e;color:#fff}
.navitem.active{background:linear-gradient(135deg,var(--blue),var(--violet));color:#fff;box-shadow:0 8px 18px -8px rgba(0,0,0,.55)}
.navicon{width:26px;height:26px;flex:0 0 auto;display:flex;align-items:center;justify-content:center;border-radius:8px;background:rgba(255,255,255,.09)}
.navicon svg,.bicon svg,.srcicon svg,.staticon svg{width:17px;height:17px}
.navitem.active .navicon{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}
.sidefoot{margin-top:auto;color:#a9bddd;font-size:12px;line-height:1.65;padding:16px 8px 2px;border-top:1px solid rgba(255,255,255,.14)}
.sidehealth{display:flex;align-items:center;gap:8px;color:#dbe4ff;font-weight:650;margin-bottom:5px}
.sidehealth::before{content:"";width:9px;height:9px;border-radius:50%;background:#43d68a;box-shadow:0 0 0 4px rgba(67,214,138,.18);flex:0 0 auto}
.sidehealth.bad::before{background:#ff8a80;box-shadow:0 0 0 4px rgba(255,138,128,.18)}
.content{margin-left:258px;min-height:100vh;transition:margin .2s}
.topbar{position:sticky;top:0;z-index:30;display:flex;align-items:center;gap:14px;
background:rgba(238,242,255,.92);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
padding:13px 28px;border-bottom:1px solid var(--line)}
#menuToggle{background:#fff;color:var(--navy);border:1.5px solid var(--line2);width:44px;padding:9px 0;font-size:17px;box-shadow:none;flex:0 0 auto}
#pageTitle{font-size:22px;font-weight:800;color:var(--navy);line-height:1.15}
.topsub{color:var(--muted);font-size:12.5px;margin-top:2px}
#topJobPill{margin-left:auto;display:none;align-items:center;gap:8px;background:#fff;border:1px solid var(--line);
border-radius:99px;padding:6px 15px 6px 9px;font-size:12.5px;font-weight:650;color:var(--navy);box-shadow:var(--shadow);
max-width:38vw;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.topnew{margin-left:0;flex:0 0 auto}
#topJobPill + .topnew{margin-left:0}
main{display:block;max-width:1180px;margin:0 auto;padding:26px 28px 48px;width:100%}
.view[hidden]{display:none}.view{animation:fade .18s ease}.view.narrow{max-width:860px;margin:0 auto}
@keyframes fade{from{opacity:0;transform:translateY(4px)}to{opacity:1}}
.scrim{display:none}
body.nav-collapsed .sidebar{width:84px}body.nav-collapsed .content{margin-left:84px}
body.nav-collapsed .brandtext,body.nav-collapsed .navlabel,body.nav-collapsed .sidefoot{display:none}
body.nav-collapsed .navitem{justify-content:center;padding:11px 0}
body.nav-collapsed .brand{justify-content:center;padding-left:0;padding-right:0}
/* ---------- cards & type ---------- */
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:24px;margin-bottom:18px;box-shadow:var(--shadow);min-width:0}
.card>h2:first-child{margin-top:0}
h2{font-size:18px;margin:0 0 10px;color:var(--navy);font-weight:750}
h3{color:var(--navy)}
.muted{color:var(--muted);font-size:13.5px}.bad{color:var(--bad)}.ok{color:var(--ok)}
.helptext{color:var(--muted);font-size:13px;line-height:1.55;margin:6px 0 0}
a{color:var(--blue);font-weight:650}
.empty{border:1.5px dashed var(--line2);border-radius:16px;padding:30px 18px;text-align:center;color:var(--muted);background:#f7f9ff;line-height:1.7}
.pill{display:inline-block;background:#e3ebff;border-radius:99px;padding:3px 11px;font-size:12px;font-weight:700;color:#2446b8;margin-right:6px}
/* ---------- simple home: two choices + current job ---------- */
.bigchoices{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}
.bigchoice{text-align:left;background:#fff;border:2px solid var(--line2);border-radius:20px;padding:26px;color:var(--ink);box-shadow:var(--shadow);min-height:150px}
.bigchoice:hover{border-color:var(--gold);filter:none;transform:translateY(-2px)}
.bigchoice .bctitle{display:block;font-size:24px;font-weight:850;color:var(--navy);margin-bottom:8px;line-height:1.2}
.bigchoice .bcdesc{display:block;font-size:15px;color:var(--muted);line-height:1.55;font-weight:550}
.bigchoice .bcspeed{display:inline-block;margin-top:14px;font-size:13px;font-weight:800;border-radius:99px;padding:4px 12px;background:#fdecea;color:#b3261e}
.bigchoice.fast .bcspeed{background:#e6f6ee;color:var(--ok)}
.currentjob{background:#fff;border:1px solid var(--line);border-radius:20px;padding:24px;margin-bottom:16px;box-shadow:var(--shadow)}
.currentjob .cjsentence{font-size:19px;line-height:1.55;color:var(--navy);font-weight:650}
.currentjob .cjnext{font-size:15px;color:var(--muted);line-height:1.55;margin-top:6px}
.currentjob .cjwaiting{font-size:15px;color:#8a6d00;background:var(--goldsoft);border:1px solid rgba(201,162,39,.45);border-radius:12px;padding:10px 14px;margin-top:12px;line-height:1.5}
.currentjob .cjrow{display:flex;align-items:center;gap:14px;margin:16px 0 4px}
.currentjob .cjrow .bar{flex:1}
#dashActions{margin-top:16px}
#dashActions button,#dashActions a.btn{font-size:16px;font-weight:800;padding:13px 26px;border-radius:13px}
@media(max-width:760px){.bigchoices{grid-template-columns:1fr}}
/* ---------- hero & stats ---------- */
.hero{position:relative;overflow:hidden;color:#fff;border-radius:24px;padding:30px;margin-bottom:18px;
background:radial-gradient(620px 300px at 92% -20%,rgba(236,210,122,.5),transparent 60%),
linear-gradient(135deg,#101d4d,#3157d5 58%,#5b3df0);box-shadow:0 20px 44px -16px rgba(16,29,77,.55)}
.hero::after{content:"";position:absolute;right:-70px;bottom:-120px;width:300px;height:300px;border-radius:50%;
border:42px solid rgba(255,255,255,.07);pointer-events:none}
.hero-grid{position:relative;z-index:1;display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:26px;align-items:center}
.hero h2{color:#fff;font-size:30px;margin:0 0 8px;line-height:1.15}
.hero p{color:#d7e2f4;margin:0 0 20px;max-width:520px;line-height:1.6}
.hero .primary,.primary{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy);font-size:16px;font-weight:800;
padding:14px 26px;border-radius:14px;border:0;cursor:pointer;box-shadow:0 12px 26px -10px rgba(201,162,39,.9)}
.heropanel{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.22);border-radius:18px;padding:18px 20px;backdrop-filter:blur(6px)}
.heropanel .herolabel{font-size:11.5px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:var(--gold2);margin-bottom:7px}
#dashSelected{color:#fff;font-size:15px;line-height:1.55}
#dashSelected b{font-size:17px}
.herobar{display:flex;align-items:center;gap:12px;margin:13px 0 4px}
.herobar .bar{background:rgba(255,255,255,.22);box-shadow:none}
.herobar .bar i{background:linear-gradient(90deg,var(--gold2),var(--gold))}
#dashProgressText{font-weight:850;font-size:15px;min-width:44px;text-align:right}
.nextstep{background:rgba(253,246,221,.14);border:1px solid rgba(236,210,122,.45);color:#fdf3d0;
border-radius:13px;padding:11px 14px;margin-top:12px;line-height:1.55;font-size:14px}
#dashActions{display:flex;flex-wrap:wrap;gap:9px;margin-top:14px}
#dashActions button{min-height:42px;padding:9px 17px;border-radius:11px}
#dashActions button:not(.secondary){background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}
#dashActions button.secondary{background:rgba(255,255,255,.12);color:#fff;border:1.5px solid rgba(255,255,255,.4)}
#dashHealth{color:#c9d6f2;margin-top:13px}
.statgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:18px}
.stat{position:relative;overflow:hidden;background:#fff;border:1px solid var(--line);border-top:4px solid var(--blue);
border-radius:var(--r);box-shadow:var(--shadow);padding:20px;transition:transform .12s,box-shadow .12s}
.stat:hover{transform:translateY(-2px);box-shadow:var(--shadow-lift)}
.stat.gold{border-top-color:var(--gold)}.stat.green{border-top-color:#1a9e62}.stat.red{border-top-color:#e05252}
.stat .staticon{position:absolute;top:15px;right:16px;width:38px;height:38px;border-radius:12px;display:flex;align-items:center;justify-content:center;background:#eef3ff;color:var(--blue)}
.stat.gold .staticon{background:var(--goldsoft);color:#a87f10}
.stat.green .staticon{background:#e6f6ee;color:var(--ok)}
.stat.red .staticon{background:#fdecea;color:var(--bad)}
.stat span{display:block;font-size:34px;font-weight:850;color:var(--navy);line-height:1}
.stat label{display:block;margin:9px 0 0;font-size:12px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
/* ---------- forms & buttons ---------- */
label{display:block;font-size:12.5px;font-weight:650;letter-spacing:.02em;color:#46536e;margin:15px 0 6px}
input,select,textarea{width:100%;padding:11px 13px;border:1.5px solid var(--line2);border-radius:var(--r-s);
background:#fff;color:var(--ink);min-height:45px;transition:border-color .15s,box-shadow .15s}
input::placeholder,textarea::placeholder{color:#a3abbc}
input:hover,select:hover,textarea:hover{border-color:#bcc9e6}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--blue);box-shadow:0 0 0 3px rgba(49,87,213,.18)}
input[type=file]{padding:9px 12px;background:#f7f9ff}
input:disabled,select:disabled,textarea:disabled{background:#f1f3f9;color:var(--muted)}
button{background:linear-gradient(135deg,var(--blue),var(--violet));color:#fff;border:0;border-radius:var(--r-s);
padding:11px 18px;font-weight:700;cursor:pointer;min-height:45px;box-shadow:0 6px 16px -8px rgba(49,87,213,.7);
transition:transform .12s,box-shadow .12s,filter .12s}
button:hover{filter:brightness(1.1);transform:translateY(-1px)}button:active{transform:translateY(0)}
button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid rgba(201,162,39,.6);outline-offset:2px}
button.secondary{background:#fff;color:var(--navy);border:1.5px solid var(--line2);box-shadow:none}
button.secondary:hover{border-color:var(--blue);background:#f4f7ff;filter:none}
button:disabled{opacity:.42;cursor:not-allowed;transform:none;box-shadow:none}
#process{width:100%;background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy);font-size:17px;
font-weight:850;padding:15px;border-radius:14px;box-shadow:0 12px 26px -10px rgba(201,162,39,.9)}
.row{display:flex;gap:12px;align-items:end}.row>*{flex:1;min-width:0}
.check{display:flex;gap:10px;align-items:center;margin-top:14px;color:var(--ink);font-size:14px;font-weight:550;cursor:pointer;
background:#f7f9ff;border:1px solid var(--line);border-radius:12px;padding:11px 13px}
.check input{width:19px;height:19px;min-height:0;accent-color:var(--blue);flex:0 0 auto;cursor:pointer}
.loghead .check{background:none;border:0;padding:0}
/* ---------- wizard ---------- */
.wizardsteps{display:flex;gap:0;margin:2px 0 8px}
.wizardsteps span{flex:1;display:flex;align-items:center;gap:9px;color:var(--muted);font-size:13px;font-weight:700;padding:0 4px}
.wizardsteps span b{display:flex;align-items:center;justify-content:center;width:30px;height:30px;flex:0 0 auto;border-radius:50%;
background:#e3ebff;color:#2446b8;font-size:13.5px;box-shadow:0 0 0 4px #eef3ff}
.wizardsteps span:not(:last-child)::after{content:"";flex:1;height:2px;background:linear-gradient(90deg,var(--gold),var(--line2));border-radius:2px;margin:0 6px}
.stephead{font-weight:800;color:var(--navy);margin:26px 0 4px;font-size:16.5px;display:flex;align-items:center;
padding-top:20px;border-top:1px solid var(--line)}
.stephead:first-of-type{margin-top:8px;padding-top:6px;border-top:0}
.step{display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:50%;
background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy);font-size:13.5px;font-weight:850;
margin-right:10px;flex:0 0 auto;box-shadow:0 4px 10px -3px rgba(201,162,39,.8)}
.tabs{display:flex;gap:6px;background:#e8edfb;border-radius:15px;padding:5px;margin:12px 0}
.sourcecards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;background:none;padding:0;margin:14px 0 4px}
.sourcecards button{background:#fff;border:2px solid var(--line2);border-radius:17px;padding:18px 16px;text-align:left;
color:var(--ink);min-height:118px;box-shadow:var(--shadow)}
.sourcecards button:hover{border-color:#bcc9e6;transform:translateY(-2px);filter:none}
.srcicon{display:flex;align-items:center;justify-content:center;width:42px;height:42px;border-radius:13px;
background:#eef3ff;color:var(--blue);margin-bottom:11px}
.srcicon svg{width:20px;height:20px}
.sourcecards button .srctitle{display:block;font-size:16px;font-weight:800;color:var(--navy);margin-bottom:4px}
.sourcecards button .srcdesc{display:block;font-size:12.5px;color:var(--muted);line-height:1.45;font-weight:550}
.sourcecards button.active{border-color:var(--gold);background:linear-gradient(180deg,#fffdf4,#fdf6dd);
box-shadow:0 0 0 3px rgba(201,162,39,.22),var(--shadow)}
.sourcecards button.active .srcicon{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}
.stickybar{position:sticky;bottom:14px;margin-top:20px;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);
border:1.5px solid var(--line2);border-radius:17px;padding:16px;box-shadow:0 18px 40px -16px rgba(20,35,90,.4);z-index:5}
.summarybox{background:#f4f7ff;border:1.5px solid #d5deee;border-radius:13px;padding:13px 15px;line-height:1.65;margin-bottom:12px}
.summarybox b{color:var(--navy)}
.field-error{display:none;background:#fde8e6;color:var(--bad);border-radius:12px;padding:12px 14px;margin-bottom:12px;font-weight:650}
details{border-top:1px solid var(--line);padding:10px 0}
summary{cursor:pointer;font-weight:700;color:var(--navy);padding:2px 0}
details.advanced,details.compact{border:1px solid var(--line);border-radius:15px;padding:14px 18px;margin-top:18px;background:#fbfcff}
details.advanced h3{font-size:12.5px;letter-spacing:.07em;text-transform:uppercase;margin:22px 0 2px;color:var(--blue)}
details.compact{margin:0 0 18px;background:#fff;box-shadow:var(--shadow)}
/* ---------- progress ---------- */
.bar{height:13px;background:#e6ebf7;border-radius:99px;overflow:hidden;flex:1;box-shadow:inset 0 1px 3px rgba(16,29,77,.14)}
.bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--blue),var(--violet) 55%,var(--gold));transition:width .45s ease}
.minibar{height:6px;background:#e6ebf7;border-radius:99px;overflow:hidden;margin-top:9px}
.minibar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--blue),var(--gold))}
.stages{display:flex;flex-wrap:wrap;gap:7px;margin:15px 0}
.stage{border:1px solid var(--line);border-radius:99px;padding:5px 13px;font-size:12px;font-weight:600;color:var(--muted);background:#f7f9ff}
.stage.active{border-color:var(--gold);color:var(--navy);font-weight:800;background:var(--goldsoft);box-shadow:0 0 0 3px rgba(201,162,39,.18)}
.stage.done{border-color:#bfe3cf;color:var(--ok);background:#f0faf4}
#log{overflow:auto;background:linear-gradient(180deg,#0d1c33,#0a1628);color:#dbe7fa;border:1px solid #1d3357;
border-radius:15px;padding:17px 19px;font:12.5px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace;
white-space:pre-wrap;word-break:break-word;box-shadow:inset 0 2px 14px rgba(0,0,0,.35);
height:calc(100vh - 300px);min-height:340px}
.loghead{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:6px}
.loghead .big{font-size:19px;font-weight:800;color:var(--navy)}
.logline-error{color:#ffb4ab;font-weight:700}.logline-ok{color:#9fe8bb}
.setupbanner{border:1.5px solid #ecd27a;background:#fdf6dd;color:#5c4a08;border-radius:14px;padding:13px 15px;margin-top:12px;line-height:1.6}
.setupbanner.ready{border-color:#bfe3cf;background:#f0faf4;color:#14532d}
.setupbanner button{margin-top:9px}
.installbox{border:1px solid var(--line);border-radius:15px;background:#f7f9ff;padding:15px;margin-top:14px}
.installbox h3{margin:0 0 6px}
.installprogress{display:flex;align-items:center;gap:12px;margin:12px 0}
#youtubeInstallLog{overflow:auto;max-height:280px;background:#0d1c33;color:#dbe7fa;border:1px solid #1d3357;border-radius:12px;padding:13px 15px;font:12px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;word-break:break-word;margin:12px 0 0}
/* ---------- book cards ---------- */
.jobgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(350px,100%),1fr));gap:15px}
.jobgrid .empty{grid-column:1/-1}
.job{position:relative;border:1.5px solid var(--line);border-radius:17px;padding:17px;cursor:pointer;background:#fff;
box-shadow:var(--shadow);transition:border-color .15s,box-shadow .15s,transform .12s;min-width:0;overflow:hidden}
.job::before{content:"";position:absolute;inset:0 auto 0 0;width:5px;background:linear-gradient(180deg,var(--blue),var(--gold));opacity:.55}
.job:hover{border-color:var(--gold);box-shadow:var(--shadow-lift);transform:translateY(-2px)}
.job.selected{border-color:var(--gold);background:linear-gradient(180deg,#fffdf4,#fdf8e7);box-shadow:0 0 0 1px var(--gold),var(--shadow)}
.jobhead{display:flex;align-items:center;gap:12px}
.jobcover{width:46px;height:58px;flex:0 0 auto;border-radius:5px 9px 9px 5px;display:flex;align-items:center;justify-content:center;
font-size:21px;font-weight:850;color:var(--gold2);background:linear-gradient(150deg,#1b2f73,#3157d5 65%,#7a5c08);
box-shadow:inset 4px 0 0 rgba(236,210,122,.75),0 8px 16px -8px rgba(16,29,77,.6)}
.jobtitlewrap{flex:1;min-width:0}
.jobtitle{display:block;color:var(--navy);font-size:15.5px;font-weight:800;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.jobstatus{font-size:12.5px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
.jobtokens{font-size:14px;color:var(--navy);margin-top:6px}
.jobpct{flex:0 0 auto;font-weight:850;color:var(--navy);font-size:13px;min-width:40px;text-align:right}
.jobmeta{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.chip{display:inline-flex;align-items:center;max-width:100%;background:#f0f3fc;color:#5b6577;border:1px solid #e3e8f5;
border-radius:99px;padding:2px 10px;font-size:11.5px;font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chip.model{max-width:190px;background:#e3ebff;border-color:#cfddfb;color:#2446b8}
.jobbar{display:flex;align-items:center;gap:10px;margin-top:12px}
.jobbar .minibar{flex:1;margin-top:0}
.jobtools{display:flex;flex-wrap:wrap;align-items:center;gap:11px;margin-bottom:16px}
.jobtools input[type=search]{flex:1 1 230px;margin:0}
.filterchips{display:flex;flex-wrap:wrap;gap:6px}
.filterchip{background:#fff;color:var(--muted);border:1.5px solid var(--line2);border-radius:99px;padding:7px 14px;
font-size:12.5px;font-weight:700;box-shadow:none;min-height:38px}
.filterchip:hover{border-color:var(--gold);color:var(--navy);transform:none;filter:none}
.filterchip.active{background:linear-gradient(145deg,var(--gold2),var(--gold));border-color:var(--gold);color:var(--navy)}
.filterchip .fcount{opacity:.65;font-weight:850;margin-left:4px}
.badge{flex:0 0 auto;display:inline-flex;align-items:center;gap:6px;border-radius:99px;padding:3px 11px;
font-size:11.5px;font-weight:750;letter-spacing:.02em;text-transform:capitalize}
.badge::before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor}
.badge.running,.badge.queued,.badge.downloading{background:#e3ecfd;color:var(--blue)}
.badge.running::before{animation:pulse 1.2s ease-in-out infinite}
.badge.done{background:#e2f4e9;color:var(--ok)}
.badge.failed,.badge.error{background:#fde8e6;color:var(--bad)}
.badge.interrupted{background:#fdf0d3;color:#92600a}
.badge.idle{background:#eef1f8;color:var(--muted)}
@keyframes pulse{50%{opacity:.25}}
.jobactions{display:flex;gap:8px;align-items:center;margin-top:14px;flex-wrap:wrap}
.jobactions button,.jobactions a.btn{min-height:42px;padding:9px 16px;border-radius:11px;font-weight:750;
text-decoration:none;display:inline-flex;align-items:center;gap:7px}
.jobactions a.btn{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy);box-shadow:0 8px 18px -9px rgba(201,162,39,.9)}
.jobmenu{border:0;padding:0;margin-left:auto}
.jobmenu summary{list-style:none;background:#fff;border:1.5px solid var(--line2);border-radius:11px;padding:9px 15px;min-height:42px}
.jobmenu summary::-webkit-details-marker{display:none}
.jobmenu .menulinks{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;justify-content:flex-end}
.jobmenu .menulinks button{min-height:38px;padding:7px 12px;font-size:13px}
/* ---------- downloads / review / chat / settings ---------- */
#downloads{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(250px,100%),1fr));gap:13px}
#downloads a{display:flex;align-items:center;gap:11px;background:#fff;border:1px solid var(--line);border-radius:15px;
padding:15px 16px;text-decoration:none;color:var(--navy);box-shadow:var(--shadow);transition:border-color .15s,transform .12s}
#downloads a:hover{border-color:var(--gold);transform:translateY(-2px)}
.dlicon{width:38px;height:38px;flex:0 0 auto;border-radius:11px;display:flex;align-items:center;justify-content:center;
background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy);font-weight:850}
#downloads .dlsize{margin-left:auto;color:var(--muted);font-size:12.5px;font-weight:600;white-space:nowrap}
#downloads a.primary-download{grid-column:1/-1;padding:22px 20px;font-size:19px;font-weight:850;border:2px solid var(--gold);background:linear-gradient(145deg,#fff8e6,#fff)}
#downloads a.primary-download .dlicon{width:48px;height:48px;font-size:22px}
#downloads a.small-download{padding:9px 13px;font-size:13px;box-shadow:none}
.scan-hero{background:linear-gradient(135deg,var(--navy),#27408b 55%,var(--violet));color:#fff;border-radius:19px;padding:24px 24px 20px;margin-bottom:18px}
.scan-hero h2{color:#fff;margin:0 0 7px;font-size:25px}.scan-hero p{color:#dbe4fb;margin:0;line-height:1.6}
.scan-hero .scan-badges{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.scan-hero .scan-badges span{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.35);border-radius:99px;padding:4px 12px;font-size:12.5px;font-weight:700}
.dropzone{border:2px dashed var(--line2);border-radius:17px;padding:26px 18px;text-align:center;background:#fbfcff;cursor:pointer;transition:border-color .15s,background .15s}
.dropzone:hover,.dropzone.dragover{border-color:var(--gold);background:#fff8e6}
.dropzone .dz-title{font-size:17px;font-weight:850;color:var(--navy)}
.dropzone .dz-sub{color:var(--muted);font-size:13px;margin-top:5px}
.fileinfo{display:none;margin-top:11px;background:#f4f7ff;border:1px solid var(--line);border-radius:13px;padding:11px 14px;font-size:13.5px}
.fileinfo.show{display:block}
.scan-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(210px,100%),1fr));gap:13px;margin-top:6px}
.scan-card{border:1.5px solid var(--line);border-radius:16px;padding:15px 16px;background:#fff}
.scan-card h3{margin:0 0 9px;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--blue)}
.quality-cards{display:grid;gap:9px}
.kind-cards{grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.quality-card{display:flex;gap:9px;align-items:flex-start;border:1.5px solid var(--line);border-radius:13px;padding:12px 13px;cursor:pointer;background:#fff;margin:0;min-width:0;transition:border-color .15s,background .15s,box-shadow .15s}
.quality-card:hover{border-color:var(--gold)}
.quality-card:has(input:checked){border-color:var(--gold);background:#fff8e6;box-shadow:0 0 0 2px rgba(201,162,39,.28)}
.quality-card:has(input:focus-visible){outline:3px solid rgba(201,162,39,.6);outline-offset:2px}
.quality-card input[type=radio]{width:18px;height:18px;min-height:0;padding:0;margin:2px 0 0;flex:0 0 auto;accent-color:var(--blue);cursor:pointer}
.quality-card>span{flex:1;min-width:0}
.quality-card b{display:block;color:var(--navy);font-size:15px;line-height:1.3}
.quality-card small{display:block;color:var(--muted);line-height:1.45;font-size:12.5px;margin-top:3px}
@media(max-width:760px){.kind-cards{grid-template-columns:1fr}}
.output-list{display:grid;gap:8px}.output-list label.check{margin:0}
.scan-progress{height:13px;background:#e8edf8;border-radius:99px;overflow:hidden;margin:10px 0 6px}
.scan-progress i{display:block;height:100%;background:linear-gradient(90deg,var(--blue),var(--violet));border-radius:99px;transition:width .3s}
.pagechips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;max-height:132px;overflow:auto}
.pagechip{font-size:11.5px;font-weight:750;border-radius:99px;padding:3px 10px;background:#e2f4e9;color:var(--ok)}
.pagechip.unreadable{background:#fde8e6;color:var(--bad)}
.sizecards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(170px,100%),1fr));gap:11px;margin-top:12px}
.sizecard{border:1px solid var(--line);border-radius:14px;padding:12px 14px;background:#fbfcff}
.sizecard b{display:block;font-size:19px;color:var(--navy)}.sizecard small{color:var(--muted)}
.sizebar{height:9px;background:#e8edf8;border-radius:99px;margin-top:8px;overflow:hidden}
.sizebar i{display:block;height:100%;background:linear-gradient(90deg,var(--gold2),var(--gold))}
.previewbox{margin-top:12px;background:#fffdf4;border:1px solid #eadfae;border-radius:14px;padding:13px 15px;white-space:pre-wrap;line-height:1.65;font-size:14px;max-height:190px;overflow:auto}
.recent-scan{display:grid;gap:9px;margin-top:10px}
.recent-scan .recent-row{display:flex;gap:10px;align-items:center;border:1px solid var(--line);border-radius:13px;padding:10px 13px;background:#fff;flex-wrap:wrap}
.recent-scan .recent-row b{color:var(--navy)}
.scan-library{border:2px solid #d5deee;background:linear-gradient(180deg,#f8faff,#fff);border-radius:19px;padding:17px;margin:17px 0}
.scan-library-head{display:flex;gap:12px;align-items:flex-start;justify-content:space-between}.scan-library-head h3{margin:0;color:var(--navy);font-size:20px}.scan-library-head p{margin:4px 0 0;color:var(--muted)}
.scan-count{flex:0 0 auto;background:var(--navy);color:#fff;border-radius:99px;padding:5px 11px;font-weight:800;font-size:12.5px}
.scan-library-tools{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}.scan-library-tools input[type=search]{flex:1 1 240px;margin:0}.scan-sort{display:flex;align-items:center;gap:7px;font-weight:750;color:var(--navy)}.scan-sort select{margin:0;width:auto}
.scan-filters{margin-top:11px}.scan-book-grid{grid-template-columns:repeat(auto-fill,minmax(min(300px,100%),1fr));margin-top:13px}
.scan-book-card{position:relative;display:grid;grid-template-columns:72px 1fr;gap:13px;border:2px solid var(--line);border-radius:17px;padding:13px;background:#fff;cursor:pointer;min-width:0;transition:border-color .15s,box-shadow .15s,transform .12s}
.scan-book-card:hover{border-color:var(--gold);transform:translateY(-2px);box-shadow:var(--shadow)}
.scan-book-card:focus-visible{outline:3px solid var(--gold);outline-offset:2px}
.scan-book-card.selected{border-color:var(--gold);background:linear-gradient(180deg,#fffdf4,#fdf6dd);box-shadow:0 0 0 2px rgba(201,162,39,.35),var(--shadow)}
.scan-thumb{width:72px;height:96px;border-radius:8px;overflow:hidden;background:linear-gradient(150deg,#1b2f73,#3157d5 65%,#7a5c08);color:var(--gold2);display:flex;align-items:center;justify-content:center;font-size:28px;font-weight:850;box-shadow:inset 4px 0 0 rgba(236,210,122,.75)}
.scan-thumb img{width:100%;height:100%;object-fit:cover;display:block}
.scan-book-main{min-width:0}.scan-book-title{color:var(--navy);font-weight:850;font-size:16px;line-height:1.3;overflow-wrap:anywhere}
.scan-book-file{color:var(--muted);font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
.scan-book-meta{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}.scan-selected-badge{display:inline-block;background:var(--gold);color:var(--navy);border-radius:99px;padding:2px 9px;font-size:11.5px;font-weight:850;margin-bottom:6px}
.scan-book-actions{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:7px}.scan-book-actions button,.scan-book-actions a.btn{min-height:40px;padding:8px 12px;border-radius:10px;font-weight:750;text-decoration:none;display:inline-flex;align-items:center}
.scan-book-actions a.btn{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}
.scan-empty{grid-column:1/-1;text-align:center;border:1.5px dashed var(--line2);border-radius:15px;padding:24px 16px;color:var(--muted);background:#fff}
@media(max-width:560px){.scan-library{padding:13px}.scan-book-card{grid-template-columns:58px 1fr}.scan-thumb{width:58px;height:78px}.scan-library-tools{display:grid}.scan-sort select{flex:1}}
.scan-editor{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:13px;margin-top:12px}.scan-editor img{width:100%;border:1px solid var(--line);border-radius:12px}.conf-low{background:#ffe1e0;border-radius:4px;padding:1px 3px;cursor:pointer}.conf-mid{background:#fff3c4;border-radius:4px;padding:1px 3px;cursor:pointer}.scan-word{cursor:pointer}
.fastscan{border:2px solid var(--gold);background:linear-gradient(145deg,#fff8e6,#fff);border-radius:19px;padding:20px 22px;margin-bottom:18px}
.fastscan h2{margin:0 0 6px;font-size:21px}.fastscan p{margin:0 0 12px;line-height:1.55}
.scanned-download{margin-top:12px}
.scanned-download a.primary-download{display:flex;align-items:center;gap:12px;padding:18px;font-size:18px;font-weight:850;color:var(--navy);text-decoration:none;background:linear-gradient(145deg,#fff8e6,#fff);border:2px solid var(--gold);border-radius:15px}
.scanned-download .dlsize{margin-left:auto;color:var(--muted);font-size:13px;font-weight:700;white-space:nowrap}
.scanned-download .small-download{display:inline-block;margin-top:9px;font-size:13px}
.download-error{margin-top:12px;padding:15px 17px;border:1.5px solid #e5a3a3;background:#fdf0f0;border-radius:15px;color:#7a1f1f}
.download-error button{margin-top:10px}
details.review-card{border:1px solid var(--line);border-radius:15px;padding:13px 17px;margin:11px 0;background:#fff;
transition:border-color .15s,box-shadow .15s}
details.review-card:hover{border-color:var(--gold);box-shadow:var(--shadow)}
details.review-card[open]{border-color:#bcc9e6;box-shadow:var(--shadow)}
.verse{white-space:pre-wrap;line-height:1.7}
#chat{overflow:auto;display:flex;flex-direction:column;gap:12px;padding:6px 2px;height:calc(100vh - 445px);min-height:280px}
.msg{padding:12px 15px;border-radius:17px;max-width:88%;white-space:pre-wrap;line-height:1.6;box-shadow:0 2px 8px -4px rgba(16,29,77,.2)}
.msg.user{align-self:flex-end;background:linear-gradient(135deg,var(--blue),var(--violet));color:#fff;border-bottom-right-radius:5px}
.msg.assistant{align-self:flex-start;background:#f7f9ff;border:1px solid var(--line);border-bottom-left-radius:5px}
.sources{font-size:12px;color:var(--muted);margin-top:8px;padding-top:7px;border-top:1px solid var(--line)}
.copyrow{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0}
.copyrow button{min-height:38px;padding:7px 13px;font-size:13px}
.helpsteps{line-height:1.85;padding-left:22px;margin:8px 0}
.helpsteps li::marker{color:var(--gold);font-weight:850}
#toast{position:fixed;left:50%;bottom:96px;transform:translateX(-50%) translateY(20px);background:var(--navy);color:#fff;
border-radius:14px;padding:13px 20px;font-weight:700;box-shadow:0 18px 40px -12px rgba(0,0,0,.5);opacity:0;
pointer-events:none;transition:.25s;z-index:80;max-width:92vw;text-align:center}
#toast.show{opacity:1;transform:translateX(-50%)}
.bottomnav{display:none;position:fixed;left:10px;right:10px;bottom:10px;z-index:45;
background:rgba(16,29,77,.97);backdrop-filter:blur(10px);border-radius:21px;padding:7px;
box-shadow:0 18px 40px -12px rgba(10,24,48,.65)}
.bottomnav button{flex:1;background:transparent;color:#c9d6f2;border:0;box-shadow:none;border-radius:15px;
padding:8px 2px;min-height:54px;font-size:10.5px;font-weight:700;display:flex;flex-direction:column;align-items:center;gap:3px}
.bottomnav button .bicon{display:flex;line-height:1}
.bottomnav button:hover{transform:none;filter:none;color:#fff}
.bottomnav button.active{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}
/* ---------- responsive ---------- */
@media(max-width:1020px){.sourcecards{grid-template-columns:repeat(2,1fr)}.hero-grid{grid-template-columns:1fr;gap:18px}.statgrid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:900px){
.sidebar{transform:translateX(-106%);width:274px;box-shadow:0 0 50px rgba(0,0,0,.4)}
body.nav-open .sidebar{transform:none}.content{margin-left:0!important}
body.nav-open .scrim{display:block;position:fixed;inset:0;background:rgba(10,20,40,.5);z-index:35;backdrop-filter:blur(2px)}
main{padding:18px 13px 104px}.topbar{padding:11px 14px}.card{padding:18px;border-radius:17px}
#topJobPill{display:none!important}.topnew{margin-left:auto;padding:10px 14px}
.row{flex-wrap:wrap}.row>*{flex:1 1 140px}
#log{height:calc(100vh - 320px);min-height:300px}#chat{height:320px}.msg{max-width:94%}
.bottomnav{display:flex!important}.stickybar{bottom:88px}}
@media(max-width:700px){
.sourcecards{grid-template-columns:1fr}.sourcecards button{min-height:0;padding:15px}
.hero{padding:22px 19px;border-radius:20px}.hero h2{font-size:24px}
.wizardsteps span{font-size:11.5px}.wizardsteps span b{width:26px;height:26px}
.stat{padding:16px}.stat span{font-size:27px}.stat .staticon{width:32px;height:32px}
.topsub{display:none}#pageTitle{font-size:19px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
/* ---------- overall enhancements: library/settings/appearance ---------- */
:focus-visible{outline:3px solid var(--gold);outline-offset:2px;border-radius:6px}
.enh-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}
.enh-card{border:1px solid var(--line);border-radius:16px;padding:16px;background:var(--card);min-width:0}
.enh-card h3{margin-top:0}.enh-num{font-size:26px;font-weight:800;color:var(--navy)}
.lib-filters{display:grid;grid-template-columns:2fr 1fr 1fr 1fr 1fr auto;gap:10px;align-items:end}
.lib-filters label{font-size:12px;font-weight:700;color:var(--muted)}
.lib-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;margin-top:14px}
.lib-card{border:1.5px solid var(--line);border-radius:17px;padding:16px;background:var(--card);min-width:0}
.lib-card.selected{border-color:var(--blue);box-shadow:var(--shadow-lift)}
.lib-title{font-weight:800;color:var(--navy);overflow-wrap:anywhere}
.lib-meta{color:var(--muted);font-size:13px;margin:6px 0}
.lib-actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.lib-actions button{padding:7px 12px;min-height:38px}
.fav-btn[aria-pressed="true"]{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}
.dup-badge{background:#fff3cd;color:#664d03;border:1px solid #ffecb5;border-radius:99px;padding:2px 9px;font-size:12px;font-weight:700}
.tagchip{display:inline-block;background:#e3ebff;color:#2446b8;border-radius:99px;padding:2px 9px;font-size:12px;font-weight:650;margin:2px 4px 2px 0}
.lib-tablewrap{overflow-x:auto;margin-top:14px}
.lib-table{border-collapse:collapse;width:100%;min-width:760px}
.lib-table th,.lib-table td{border-bottom:1px solid var(--line);padding:10px;text-align:left;vertical-align:top}
.bulkbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:14px;padding:12px;border:1px dashed var(--line2);border-radius:14px}
.settings-tabs{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 16px}
.settings-tabs button[aria-selected="true"]{background:linear-gradient(135deg,var(--blue),var(--violet));color:#fff}

/* ---------- telemetry viewer ---------- */
.tel-filters{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(170px,100%),1fr));gap:12px;align-items:end}
.tel-filters label{margin:0}.tel-actions{display:flex;flex-wrap:wrap;gap:9px;align-items:center;margin-top:14px}
.tel-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(170px,100%),1fr));gap:13px;margin:16px 0}
.tel-card{background:linear-gradient(180deg,#fff,#f7f9ff);border:1.5px solid var(--line);border-radius:16px;padding:15px;box-shadow:var(--shadow);min-width:0}
.tel-card small{display:block;color:var(--muted);font-weight:750;text-transform:uppercase;letter-spacing:.05em;font-size:11px}
.tel-card b{display:block;color:var(--navy);font-size:25px;line-height:1.15;margin:5px 0;overflow-wrap:anywhere}
.tel-card span{color:var(--muted);font-size:13px;line-height:1.45}
.tel-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:16px}
.tel-tablewrap{overflow:auto;max-width:100%;border:1px solid var(--line);border-radius:13px}
.tel-table{border-collapse:collapse;width:100%;min-width:680px;font-size:13.5px}
.tel-table th,.tel-table td{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
.tel-table th{background:#f4f7ff;color:var(--navy);position:sticky;top:0;z-index:1}
.tel-table td.num,.tel-table th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.tel-link{background:none;border:0;box-shadow:none;color:var(--blue);padding:0;font:inherit;font-weight:750;text-align:left;cursor:pointer}
.tel-link:hover{text-decoration:underline;filter:none;transform:none}
.tel-chart{width:100%;height:auto;display:block}.tel-bar{cursor:pointer}.tel-bar:hover{opacity:.78}
.tel-hbars{display:grid;gap:9px}.tel-hbar{display:grid;grid-template-columns:minmax(110px,34%) 1fr auto;gap:10px;align-items:center;width:100%;background:none;border:0;box-shadow:none;color:inherit;padding:3px 0;text-align:left;cursor:pointer}
.tel-hbar:hover{filter:none;transform:none}.tel-hbar .track{height:15px;background:#e6ebf7;border-radius:99px;overflow:hidden;display:flex}
.tel-hbar .prompt{background:var(--blue)}.tel-hbar .output{background:var(--gold)}
.tel-legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);font-size:13px;margin:8px 0}
.tel-legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.tel-pager{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}
body.dark .tel-card{background:var(--card)}body.dark .tel-table th{background:#121a3d}
/* Telemetry: separate side-menu page, one visual section per book */
.tel-book-toolbar{display:grid;grid-template-columns:minmax(220px,1fr) minmax(180px,260px) auto;gap:12px;align-items:end;margin:16px 0 6px}
.tel-book-toolbar label{margin:0}.tel-book-count{color:var(--muted);font-weight:700;padding-bottom:12px;white-space:nowrap}
.tel-book-sections{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(430px,100%),1fr));gap:16px;margin:12px 0 18px;align-items:start}
.tel-book-section{border:1.5px solid var(--line);border-radius:19px;padding:17px;background:linear-gradient(180deg,var(--card),#f8faff);box-shadow:var(--shadow);min-width:0;overflow:hidden}
body.dark .tel-book-section{background:var(--card)}
.tel-book-head{display:grid;grid-template-columns:76px minmax(0,1fr);gap:15px;align-items:start}
.tel-book-cover{width:76px;height:108px;border-radius:10px;overflow:hidden;background:linear-gradient(150deg,#16265c,#3157d5 62%,#7a5c08);color:var(--gold2);display:flex;align-items:center;justify-content:center;font-size:30px;font-weight:900;box-shadow:inset 4px 0 0 rgba(236,210,122,.8),0 8px 18px -10px rgba(16,29,77,.7)}
.tel-book-cover img{width:100%;height:100%;object-fit:cover;display:block}
.tel-book-title{font-size:19px;line-height:1.3;color:var(--navy);font-weight:850;overflow-wrap:anywhere}
.tel-book-meta{display:flex;flex-wrap:wrap;gap:6px;margin:7px 0}.tel-chip{display:inline-flex;align-items:center;border:1px solid var(--line);background:#eef3ff;color:#2446b8;border-radius:99px;padding:2px 9px;font-size:12px;font-weight:700;max-width:100%;overflow-wrap:anywhere}
body.dark .tel-chip{background:#26397e;color:#dbe4ff}.tel-chip.warn{background:#fff3cd;color:#664d03;border-color:#ffecb5}.tel-chip.chat{background:#eef7ee;color:#27632a}
.tel-book-total{font-size:34px;line-height:1.05;font-weight:900;color:var(--navy);letter-spacing:-.02em}.tel-book-total small{display:block;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:3px}
.tel-share{height:8px;background:#e6ebf7;border-radius:99px;overflow:hidden;margin:12px 0 5px}.tel-share i{display:block;height:100%;background:linear-gradient(90deg,var(--blue),var(--gold));border-radius:99px}
.tel-po-bar{display:flex;height:18px;border-radius:99px;overflow:hidden;background:#e6ebf7;margin:12px 0 7px}.tel-po-bar .prompt{background:var(--blue)}.tel-po-bar .output{background:var(--gold)}
.tel-po-labels{display:flex;justify-content:space-between;gap:10px;color:var(--muted);font-size:13px;flex-wrap:wrap}
.tel-book-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:14px 0}.tel-book-stats div{background:rgba(49,87,213,.06);border:1px solid var(--line);border-radius:12px;padding:9px;min-width:0}.tel-book-stats small{display:block;color:var(--muted);font-size:10.5px;font-weight:800;text-transform:uppercase;letter-spacing:.04em}.tel-book-stats b{display:block;color:var(--navy);font-size:16px;overflow-wrap:anywhere}
.tel-mini-title{font-size:12px;font-weight:850;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin:13px 0 7px}
.tel-stage-bars{display:grid;gap:7px}.tel-stage-row{display:grid;grid-template-columns:minmax(92px,32%) 1fr auto;gap:9px;align-items:center;font-size:13px}.tel-stage-row .track{height:11px;background:#e6ebf7;border-radius:99px;overflow:hidden;display:flex}.tel-stage-row .prompt{background:var(--blue)}.tel-stage-row .output{background:var(--gold)}
.tel-model-chips{display:flex;flex-wrap:wrap;gap:6px}.tel-spark{display:flex;align-items:end;gap:3px;height:52px;padding-top:6px;border-bottom:1px solid var(--line)}.tel-spark i{flex:1;min-width:3px;background:linear-gradient(180deg,var(--gold),var(--blue));border-radius:4px 4px 0 0;display:block}
.tel-book-expand{margin-top:14px;border-top:1px solid var(--line);padding-top:10px}.tel-book-expand>summary{cursor:pointer;font-weight:800;color:var(--blue)}.tel-detail-list{display:grid;gap:7px;margin:10px 0;font-size:13px}.tel-detail-list div{border-bottom:1px solid var(--line);padding-bottom:7px;overflow-wrap:anywhere}
.tel-advanced{margin:14px 0}.tel-advanced>summary,.tel-detail-tables>summary{cursor:pointer;font-weight:850;color:var(--navy);padding:6px 0}
@media(max-width:700px){.tel-book-toolbar{grid-template-columns:1fr}.tel-book-count{padding:0}.tel-book-sections{grid-template-columns:1fr}.tel-book-head{grid-template-columns:62px minmax(0,1fr);gap:12px}.tel-book-cover{width:62px;height:90px}.tel-book-total{font-size:28px}.tel-book-stats{grid-template-columns:1fr 1fr}.tel-stage-row{grid-template-columns:1fr;gap:3px}}

@media(max-width:700px){.tel-filters{grid-template-columns:1fr 1fr}.tel-card b{font-size:21px}.tel-hbar{grid-template-columns:1fr;gap:4px}}
.kv{display:flex;justify-content:space-between;gap:14px;padding:7px 0;border-bottom:1px solid var(--line)}
.kv b{text-align:right;overflow-wrap:anywhere}
.modal-backdrop{position:fixed;inset:0;background:rgba(10,18,48,.55);z-index:80;display:grid;place-items:center;padding:18px}
.modal{background:var(--card);color:var(--ink);border-radius:20px;max-width:560px;width:100%;max-height:86vh;overflow:auto;padding:24px;box-shadow:var(--shadow-lift)}
.modal kbd{background:var(--bg);border:1px solid var(--line2);border-bottom-width:3px;border-radius:6px;padding:1px 7px;font-family:inherit;font-weight:700}
.checklist label{display:block;padding:8px 0;border-bottom:1px solid var(--line)}
body.font-large{font-size:17.5px}body.font-xlarge{font-size:19.5px}
body.high-contrast{--muted:#33406b;--line:#9aa8cc;--line2:#7d8fbd}
body.dark{color-scheme:dark;--bg:#0d1430;--card:#1a2347;--ink:#eef2ff;--muted:#b9c6f5;--line:#33406e;--line2:#46548a;--navy:#dbe4ff;--goldsoft:#2a2a14;background:linear-gradient(180deg,#0d1430,#121a3d 260px)}
body.dark .topbar{background:rgba(13,20,48,.94)}
body.dark .job,body.dark .stat,body.dark #menuToggle,body.dark .empty{background:var(--card);color:var(--ink)}
body.dark input,body.dark select,body.dark textarea{background:#121a3d;color:var(--ink);border-color:var(--line2)}
body.dark .tagchip{background:#26397e;color:#dbe4ff}
body.dark .dup-badge{background:#3a2f08;color:#ffe69c;border-color:#664d03}
body.dark.high-contrast{--muted:#e3eaff;--line:#8fa1d6;--line2:#aebcf0}
@media(max-width:900px){.lib-filters{grid-template-columns:1fr 1fr}.lib-grid{grid-template-columns:1fr}.settings-tabs button{flex:1 1 42%}}
.prod-tabs{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px}.prod-tabs button[aria-selected="true"]{background:linear-gradient(135deg,var(--blue),var(--violet));color:#fff}
.read-unit{border:1px solid var(--line);border-radius:14px;padding:16px;margin:12px 0;background:var(--card)}
.read-unit.current{border-color:var(--gold);box-shadow:var(--shadow-lift)}
#readingUnits{line-height:1.75}.prod-result{border-bottom:1px solid var(--line);padding:10px 0}
</style></head><body>
<div class="app">
<aside class="sidebar" id="sidebar">
 <div class="brand"><div class="brandmark" aria-hidden="true"><svg width="27" height="27" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 6c-1.8-1.5-4.2-2.2-7-2.2v13.2c2.8 0 5.2.7 7 2.2 1.8-1.5 4.2-2.2 7-2.2V3.8c-2.8 0-5.2.7-7 2.2z"/><path d="M12 6v13.2"/></svg></div><div class="brandtext"><h1>Telugu <span class="gold">Book</span></h1><div class="brandsub">Local book studio</div></div></div>
 <nav class="menu" aria-label="Main menu">
  <button type="button" class="navitem active" data-nav="dashboard"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg></span><span class="navlabel">Home</span></button>
  <button type="button" class="navitem" data-nav="jobs"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V4a2 2 0 0 0-2-2H6.5A2.5 2.5 0 0 0 4 4.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></svg></span><span class="navlabel">My Books</span></button>
  <button type="button" class="navitem" data-nav="log"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg></span><span class="navlabel">Progress</span></button>
  <div class="navgroup">Telemetry</div>
  <button type="button" class="navitem" data-nav="telemetry"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg></span><span class="navlabel">Telemetry</span></button>
  <div class="navgroup">Create</div>
  <button type="button" class="navitem" data-nav="new"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/></svg></span><span class="navlabel">Telugu Book</span></button>
  <button type="button" class="navitem" data-nav="scanned"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7V5a1 1 0 0 1 1-1h2M17 4h2a1 1 0 0 1 1 1v2M20 17v2a1 1 0 0 1-1 1h-2M7 20H5a1 1 0 0 1-1-1v-2"/><path d="M8 9h8M8 13h8M8 17h5"/></svg></span><span class="navlabel">Text PDF only</span></button>
  <button type="button" class="navitem" data-nav="video"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="5" width="15" height="14" rx="2"/><path d="m17 10 5-3v10l-5-3"/></svg></span><span class="navlabel">Real Video</span></button>
  <div class="navgroup">Read &amp; Chat</div>
  <button type="button" class="navitem" data-nav="chat"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 11.5a8.5 8.5 0 0 1-12.4 7.5L3 21l2-5.6A8.5 8.5 0 1 1 21 11.5z"/></svg></span><span class="navlabel">Chat</span></button>
  <button type="button" class="navitem" data-nav="review"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17 3a2.8 2.8 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5z"/></svg></span><span class="navlabel">Review</span></button>
  <button type="button" class="navitem" id="toolsToggle" aria-expanded="false" aria-controls="toolsNav"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2.2"/><circle cx="9" cy="17" r="2.2"/></svg></span><span class="navlabel">Tools</span><span class="navchev" aria-hidden="true">›</span></button>
  <div id="toolsNav" hidden>
  <button type="button" class="navitem" data-nav="library"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg></span><span class="navlabel">Library</span></button>
  <button type="button" class="navitem" data-nav="productivity"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20V10M18 20V4M6 20v-4"/></svg></span><span class="navlabel">Productivity</span></button>
  <button type="button" class="navitem" data-nav="studio"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg></span><span class="navlabel">Book Studio</span></button>
  <button type="button" class="navitem" data-nav="downloads"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m0 0 5-5m-5 5-5-5"/><path d="M4 21h16"/></svg></span><span class="navlabel">Downloads</span></button>
  </div>
  <div class="navdivider"></div>
  <button type="button" class="navitem" data-nav="settings"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1a2 2 0 1 1-2.9 2.9l-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.2a1.7 1.7 0 0 0-1-1.5 1.7 1.7 0 0 0-1.9.3l-.1.1a2 2 0 1 1-2.9-2.9l.1-.1a1.7 1.7 0 0 0 .3-1.9 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.2a1.7 1.7 0 0 0 1.5-1 1.7 1.7 0 0 0-.3-1.9l-.1-.1a2 2 0 1 1 2.9-2.9l.1.1a1.7 1.7 0 0 0 1.9.3h0a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.2a1.7 1.7 0 0 0 1 1.5h0a1.7 1.7 0 0 0 1.9-.3l.1-.1a2 2 0 1 1 2.9 2.9l-.1.1a1.7 1.7 0 0 0-.3 1.9v0a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.2a1.7 1.7 0 0 0-1.4 1z"/></svg></span><span class="navlabel">Settings</span></button>
  <button type="button" class="navitem" data-nav="help"><span class="navicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 2.6-3 4"/><path d="M12 17h.01"/></svg></span><span class="navlabel">Help</span></button>
 </nav>
 <div class="sidefoot"><div class="sidehealth" id="sideHealth">Checking setup…</div>Runs locally on this computer.<br>Same Wi-Fi / private Tailscale access in Settings.</div>
</aside>
<div class="scrim" id="scrim"></div>
<div class="content">
 <div class="topbar"><button type="button" id="menuToggle" aria-label="Toggle menu">☰</button>
  <div><div id="pageTitle">Home</div><div class="topsub" id="pageSub">Sanskrit · Telugu · Hindi · English → Telugu book</div></div><div id="topJobPill"></div><button type="button" class="topnew" id="topCreate">＋ Create</button></div>
<main>
<section class="view" id="view-dashboard" data-view="dashboard">
 <div class="bigchoices">
  <button type="button" class="bigchoice" data-go="new">
   <span class="bctitle">1. Telugu Book</span>
   <span class="bcdesc">Full Telugu book with meanings (pratipadartha, tatparyam, vivaranam, bhavam) and images.</span>
   <span class="bcspeed">Slow — large books can take days</span></button>
  <button type="button" class="bigchoice fast" data-go="scanned">
   <span class="bctitle">2. Scanned PDF → Text PDF only</span>
   <span class="bcdesc">Searchable text PDF only. No translation, no meanings, no images.</span>
   <span class="bcspeed">Fast — minutes to about an hour</span></button>
   <button type="button" class="bigchoice" data-go="video">
   <span class="bctitle">3. Real Video from Telugu script</span>
   <span class="bcdesc">Telugu Word (.docx) script → photorealistic real-motion AI video. Not cartoon.</span>
   <span class="bcspeed">You choose the video length</span></button>
 </div>
 <div class="currentjob">
  <div class="cjsentence" id="dashSelected">No job yet. Choose 1, 2 or 3 above to start.</div>
  <div class="cjrow"><div class="bar"><i id="dashProgressFill" style="width:0%"></i></div><strong id="dashProgressText">0%</strong></div>
  <div class="cjnext" id="dashNext"></div>
  <div class="cjwaiting" id="dashWaiting" hidden></div>
  <div id="dashActions"></div>
 </div>
 <details class="compact"><summary>Details — stats, queue, recent books, setup</summary>
  <p class="helptext" id="dashHealth">Checking setup…</p>
 <div class="statgrid">
  <div class="stat"><div class="staticon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V4a2 2 0 0 0-2-2H6.5A2.5 2.5 0 0 0 4 4.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></svg></div><span id="dashTotal">0</span><label>Books / jobs</label></div>
  <div class="stat gold"><div class="staticon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M9 13h6M9 17h6"/></svg></div><span id="dashUnits">0</span><label>Verses / paragraphs</label></div>
  <div class="stat red"><div class="staticon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg></div><span id="dashFailed">0</span><label>Failed / flagged</label></div>
  <div class="stat green"><div class="staticon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/></svg></div><span id="dashImages">0</span><label>Images</label></div>
 </div>
 <div class="card"><h2>Book queue</h2><p class="muted">Books run one at a time, in this order. Reorder or remove queued books; the queue survives restarting the server.</p><div id="queueList" class="muted">Queue is empty.</div></div>
  <div class="card" id="dashEnhancements"><h2>Library at a glance</h2>
  <div id="dashAnalytics" class="enh-grid"><div class="muted">Loading analytics…</div></div>
  <div class="enh-grid" style="margin-top:14px">
   <div class="enh-card"><h3>Recent activity</h3><div id="dashActivity" class="muted">—</div></div>
   <div class="enh-card"><h3>Storage usage</h3><div id="dashStorage" class="muted">—</div></div>
   <div class="enh-card"><h3>Job history &amp; ETA</h3><div id="dashEta" class="muted">—</div>
    <p><button type="button" class="secondary" data-go="library">Open Library</button></p></div>
  </div>
 </div>
<div class="card"><h2>Recent books</h2><div id="dashJobs" class="jobgrid">No jobs yet. Choose 1 or 2 above.</div></div>
 </details>
</section>
<section class="view" id="view-library" data-view="library" hidden>
 <div class="card">  <p class="muted">Every book in one place: Telugu books, scanned PDF → Text PDF, website and YouTube jobs. Search, filter by type/status/tag/collection/favourites, spot duplicates, and bulk export. <span data-editor-only>Editors can favourite, tag, collect and bulk-delete finished books.</span></p>
  <div class="lib-filters" role="search">
   <div><label for="librarySearch">Global search</label><input id="librarySearch" type="search" placeholder="Search title, tag, collection…  ( / )"></div>
   <div><label for="libraryType">Type</label><select id="libraryType"><option value="">All types</option><option value="book">Telugu book</option><option value="scanned">Scanned PDF → Text PDF</option><option value="website">Website</option><option value="youtube">YouTube</option></select></div>
   <div><label for="libraryStatus">Status</label><select id="libraryStatus"><option value="">All statuses</option><option value="done">Done</option><option value="running">Running</option><option value="queued">Queued</option><option value="interrupted">Interrupted</option><option value="failed">Failed</option></select></div>
   <div><label for="libraryTag">Tag</label><input id="libraryTag" list="libraryTagList" placeholder="Any tag"><datalist id="libraryTagList"></datalist></div>
   <div><label for="libraryCollection">Collection</label><input id="libraryCollection" list="libraryCollectionList" placeholder="Any collection"><datalist id="libraryCollectionList"></datalist></div>
   <label class="check"><input id="libraryFavorite" type="checkbox"> Favourites only</label>
  </div>
  <div class="bulkbar">
   <label class="check"><input id="librarySelectAll" type="checkbox"> Select all shown</label>
   <span id="librarySelectedCount" class="muted">0 selected</span>
   <button type="button" class="secondary" id="libraryBulkExport">Bulk export selected (ZIP)</button>
   <button type="button" class="secondary" id="libraryBulkDelete" data-editor-only>Bulk delete selected</button>
   <span style="margin-left:auto"></span>
   <button type="button" class="secondary" id="libraryViewCards" aria-pressed="true">Cards</button>
   <button type="button" class="secondary" id="libraryViewTable" aria-pressed="false">Table</button>
   <button type="button" class="secondary" id="libraryRefresh">Refresh</button>
  </div>
  <div id="libraryDuplicates" class="muted" style="margin-top:12px"></div>
  <div id="libraryList" class="lib-grid" aria-live="polite">Loading library…</div>
 </div>
</section>

<section class="view" id="view-productivity" data-view="productivity" hidden>
 <div class="card">  <p class="muted">Reading mode, cross-book search, quality queue, flashcards/exports, smart collections, inbox auto-queue, overnight schedule, resources, auto-backup and book comparison. Everything stays local.</p>
  <div class="prod-tabs" role="tablist" aria-label="Productivity sections">
   <button type="button" data-prod-tab="read" aria-selected="true">Read</button>
   <button type="button" data-prod-tab="search" aria-selected="false">Search all books</button>
   <button type="button" data-prod-tab="quality" aria-selected="false">Quality queue</button>
   <button type="button" data-prod-tab="study" aria-selected="false">Study &amp; exports</button>
   <button type="button" data-prod-tab="organize" aria-selected="false">Organize</button>
   <button type="button" data-prod-tab="automate" aria-selected="false">Automate</button>
   <button type="button" data-prod-tab="compare" aria-selected="false">Compare</button>
  </div>

  <div data-prod-pane="read">
   <div class="row"><div><label>Book</label><select id="readBook"></select></div>
   <div><label>Chapter</label><select id="readChapter"><option value="">All chapters</option></select></div>
   <div><label>Reading font size</label><input id="readFont" type="range" min="14" max="28" value="18"></div>
   <div><label>Daily goal (verses/paragraphs)</label><input id="readGoal" type="number" min="1" max="500" value="10"></div></div>
   <p><button type="button" id="readContinue">Continue reading</button>
   <span id="readProgress" class="muted" role="status"></span></p>
   <div class="bar"><i id="readProgressFill" style="width:0%"></i></div>
   <div id="readingUnits">Choose a processed book.</div>
  </div>

  <div data-prod-pane="search" hidden>
   <div class="row"><input id="crossSearchQ" type="search" placeholder="Search every processed book…">
   <select id="crossSearchKind"><option value="">Verses + paragraphs</option><option value="verse">Verses only</option><option value="paragraph">Paragraphs only</option></select>
   <button type="button" id="crossSearchBtn">Search all books</button></div>
   <div id="crossSearchResults" class="muted">Results show book, verse/page and snippet; tap to open in Reading mode.</div>
  </div>

  <div data-prod-pane="quality" hidden>
   <p id="qualitySummary" class="muted">Loading quality queue…</p>
   <div class="row" data-editor-only><button type="button" id="qualityApprove">Approve selected</button>
   <button type="button" class="secondary" id="qualityRerun">Re-run selected books (quality model)</button></div>
   <div id="qualityQueue"></div>
  </div>

  <div data-prod-pane="study" hidden>
   <label>Book for flashcards / exports</label><select id="studyBook"></select>
   <p class="muted">Flashcards come from pratipadartha (word = meaning). Anki CSV imports into Anki as Front/Back/Tags. Annotations = notes/bookmarks; study notes = annotations + saved chat Q&amp;A.</p>
   <div id="studyLinks" class="lib-actions"></div>
   <p><a class="btn secondary" href="/api/productivity/catalog.csv">Library catalog CSV</a>
   <a class="btn secondary" href="/api/productivity/catalog.json">Library catalog JSON</a></p>
  </div>

  <div data-prod-pane="organize" hidden>
   <h3>Smart collections</h3><div id="smartCollections" class="enh-grid">Loading…</div>
   <h3>Bulk metadata editor</h3>
   <p class="muted">Tick books, then set title/author/tags/collection. Leave a field blank to keep it.</p>
   <div id="metaBooks"></div>
   <div class="row"><input id="metaTitle" placeholder="Title (one book, or base title)">
   <input id="metaAuthor" placeholder="Author">
   <input id="metaTags" placeholder="Tags, comma separated">
   <input id="metaCollection" placeholder="Collection"></div>
   <p data-editor-only><button type="button" id="metaSave">Save metadata for selected</button></p>
  </div>

  <div data-prod-pane="automate" hidden>
   <div class="enh-grid">
    <div class="enh-card"><h3>Watch folder / inbox</h3><div id="inboxStatus" class="muted">Loading…</div>
     <p class="muted">Drop PDFs into the inbox folder on this computer, or upload here; new PDFs are queued automatically (already-queued files are skipped).</p>
     <input id="inboxFiles" type="file" accept="application/pdf,.pdf" multiple>
     <p data-editor-only><button type="button" id="inboxUpload">Upload &amp; queue PDFs</button>
     <button type="button" class="secondary" id="inboxScan">Scan inbox &amp; queue new</button></p></div>
    <div class="enh-card"><h3>Queue pause &amp; overnight schedule</h3><div id="queueGate" class="muted">Loading…</div>
     <div class="row"><label>From <input id="schedStart" type="time" value="22:00"></label>
     <label>To <input id="schedEnd" type="time" value="07:00"></label>
     <label class="check"><input id="schedEnabled" type="checkbox"> Overnight only</label></div>
     <p data-editor-only><button type="button" id="queuePause">Pause all queued</button>
     <button type="button" class="secondary" id="queueResume">Resume queue</button>
     <button type="button" class="secondary" id="schedSave">Save schedule</button></p></div>
    <div class="enh-card"><h3>Resources</h3><div id="resourceStatus" class="muted">Loading…</div>
     <p><button type="button" class="secondary" id="resourceRefresh">Refresh resources</button></p></div>
    <div class="enh-card"><h3>Auto-backup (local)</h3><div id="autobackupStatus" class="muted">Loading…</div>
     <div class="row"><label class="check"><input id="abEnabled" type="checkbox"> Enabled</label>
     <label>Every hours <input id="abHours" type="number" min="1" max="720" value="24"></label>
     <label>Keep backups <input id="abKeep" type="number" min="1" max="100" value="7"></label></div>
     <p class="muted">Runs while this app is open (checked when Productivity loads); old backups beyond “keep” are removed. Secrets are excluded, as in manual backup.</p>
     <p data-editor-only><button type="button" id="abSave">Save auto-backup</button>
     <button type="button" class="secondary" id="abRun">Back up now</button></p></div>
   </div>
  </div>

  <div data-prod-pane="compare" hidden>
   <div class="row"><div><label>Book / edition A</label><select id="compareA"></select></div>
   <div><label>Book / edition B</label><select id="compareB"></select></div>
   <button type="button" id="compareBtn">Compare books</button></div>
   <div id="compareResult" class="muted">Shows similarity, changed verses/paragraphs and field differences.</div>
  </div>
 </div>
</section>

<section class="view" id="view-studio" data-view="studio" hidden>
 <div class="card">  <p class="muted">Preflight/sample approval, segmentation &amp; OCR correction, model A/B, translation memory, consistency, design, index/volumes, incremental reprocessing and print options for a processed book. Local only; viewer is read-only.</p>
  <div class="row"><div><label>Book</label><select id="studioBook"></select></div>
  <button type="button" id="studioLoad">Load Book Studio</button>
  <span id="studioStatus" class="muted" role="status"></span></div>
  <div class="prod-tabs" role="tablist" aria-label="Book Studio sections">
   <button type="button" data-studio-tab="preflight" aria-selected="true">Preflight &amp; sample</button>
   <button type="button" data-studio-tab="segmentation" aria-selected="false">Segmentation editor</button>
   <button type="button" data-studio-tab="ocr" aria-selected="false">OCR correction</button>
   <button type="button" data-studio-tab="models" aria-selected="false">Model A/B</button>
   <button type="button" data-studio-tab="memory" aria-selected="false">Memory &amp; glossary</button>
   <button type="button" data-studio-tab="consistency" aria-selected="false">Consistency</button>
   <button type="button" data-studio-tab="design" aria-selected="false">Design studio</button>
   <button type="button" data-studio-tab="index" aria-selected="false">Index &amp; volumes</button>
   <button type="button" data-studio-tab="incremental" aria-selected="false">Incremental</button>
   <button type="button" data-studio-tab="print" aria-selected="false">Print &amp; export</button>
   <button type="button" data-studio-tab="editorial" aria-selected="false">Versions &amp; editorial</button>
   <button type="button" data-studio-tab="analysis" aria-selected="false">Proof &amp; Sanskrit</button>
   <button type="button" data-studio-tab="matter" aria-selected="false">Matter &amp; profiles</button>
   <button type="button" data-studio-tab="imageprompts" aria-selected="false">Image prompts</button>
   <button type="button" data-studio-tab="confidence" aria-selected="false">Confidence &amp; repair</button>
   <button type="button" data-studio-tab="ocrcompare" aria-selected="false">OCR compare</button>
   <button type="button" data-studio-tab="separation" aria-selected="false">Separation</button>
   <button type="button" data-studio-tab="summaries" aria-selected="false">Summaries &amp; quiz</button>
   <button type="button" data-studio-tab="transliteration" aria-selected="false">Transliteration</button>
   <button type="button" data-studio-tab="concordance" aria-selected="false">Concordance</button>
   <button type="button" data-studio-tab="duplicates" aria-selected="false">Duplicates</button>
   <button type="button" data-studio-tab="readability" aria-selected="false">Readability</button>
   <button type="button" data-studio-tab="tablesfigures" aria-selected="false">Tables &amp; figures</button>
   <button type="button" data-studio-tab="audiosync" aria-selected="false">Audio sync</button>
  </div>
  <div data-studio-pane="preflight">
   <div id="studioPreflight" class="muted">Load a processed book.</div>
   <p data-editor-only><button type="button" id="studioApproveSample">Approve sample — allow full book</button></p>
  </div>
  <div data-studio-pane="segmentation" hidden>
   <p class="muted">Chapter/verse positions are 0-based as shown. Edits save as an override; Resume rebuilds Word/PDF, changed/new verses regenerate, unchanged checkpoints are reused.</p>
   <div class="row"><label>Chapter pos <input id="segChapter" type="number" value="0" min="0"></label>
   <label>Verse pos <input id="segVerse" type="number" value="0" min="0"></label>
   <label>To chapter pos <input id="segToChapter" type="number" value="1" min="0"></label>
   <label>Split marker <input id="segMarker" placeholder="॥"></label>
   <label>Chapter title <input id="segTitle" placeholder="New chapter title"></label></div>
   <p data-editor-only>
    <button type="button" data-seg="seg_merge">Merge with next verse</button>
    <button type="button" class="secondary" data-seg="seg_split">Split verse</button>
    <button type="button" class="secondary" data-seg="seg_move">Move verse to chapter</button>
    <button type="button" class="secondary" data-seg="seg_rename">Rename chapter</button>
    <button type="button" class="secondary" data-seg="seg_renumber">Fix numbering</button></p>
   <div id="studioChapters"></div>
  </div>
  <div data-studio-pane="ocr" hidden>
   <div class="row"><label>Page <input id="ocrPage" type="number" value="1" min="1"></label>
   <button type="button" id="ocrDiffBtn">Show raw vs corrected</button></div>
   <div id="ocrDiff" class="muted">Page image thumbnail is in Preflight. Tick edits to accept, then save.</div>
   <p data-editor-only><button type="button" id="ocrAcceptBtn">Save accepted edits</button></p>
   <h3>Custom dictionary / terminology</h3>
   <textarea id="dictText" rows="5" placeholder="term,meaning&#10;వరుణుడు,జల దేవుడు"></textarea>
   <p data-editor-only><button type="button" id="dictImport">Import dictionary CSV/JSON</button>
   <button type="button" class="secondary" id="dictExport">Export dictionary</button>
   <button type="button" class="secondary" id="terminologyBtn">Check terminology consistency</button></p>
   <div id="dictResult" class="muted"></div>
  </div>
  <div data-studio-pane="models" hidden>
   <div class="row"><div><label>Compare with book/sample B</label><select id="studioBookB"></select></div>
   <button type="button" id="modelCompareBtn">Compare model samples A/B</button></div>
   <div id="modelCompare" class="muted">Mechanical scoring: completeness, script, length, placeholders. It does not prove better meanings.</div>
   <div class="row"><label>Preferred model <input id="preferredModel" placeholder="gemma4:31b"></label></div>
   <p data-editor-only><button type="button" id="chooseModelBtn">Save preferred model</button></p>
  </div>
  <div data-studio-pane="memory" hidden>
   <div id="tmStatus" class="muted"></div>
   <div class="row"><label>Source term <input id="tmSource"></label><label>Approved Telugu <input id="tmTarget"></label></div>
   <p data-editor-only><button type="button" id="tmAdd">Add to translation memory</button>
   <button type="button" class="secondary" id="tmExtract">Save approved pratipadartha to memory</button></p>
   <div class="row"><label>Glossary term <input id="glossTerm"></label><label>Always use <input id="glossReplacement"></label></div>
   <p data-editor-only><button type="button" id="glossOverride">Save glossary override</button></p>
  </div>
  <div data-studio-pane="consistency" hidden><div id="studioConsistency" class="muted"></div></div>
  <div data-studio-pane="design" hidden>
   <div class="row"><div><label>Layout template</label><select id="designTemplate">
    <option value="classic">Classic navy/gold</option><option value="minimal">Minimal</option>
    <option value="temple">Temple maroon/gold</option><option value="scholarly">Scholarly</option></select></div>
   <label>Author <input id="designAuthor"></label>
   <label>Cover colour <input id="designCoverColor" type="color" value="#0b3556"></label>
   <label>Accent colour <input id="designAccentColor" type="color" value="#f6c453"></label>
   <div><label>Header/footer</label><select id="designHeaderFooter">
    <option value="page_only">Page number only</option><option value="title_and_page">Book title + page</option>
    <option value="chapter_and_page">Chapter + page</option><option value="none">None</option></select></div></div>
   <label>Preface / front matter text</label><textarea id="designPreface" rows="3"></textarea>
   <label class="check"><input id="designIndex" type="checkbox"> Include index</label>
   <label class="check"><input id="designBibliography" type="checkbox"> Include bibliography</label>
   <p data-editor-only><button type="button" id="designSave">Save design</button></p>
   <div id="coverPreview"></div><h3>Image gallery — approve / replace / regenerate</h3><div id="studioImages"></div>
  </div>
  <div data-studio-pane="index" hidden><div id="studioIndex" class="muted"></div></div>
  <div data-studio-pane="incremental" hidden>
   <p class="muted">Add pages/chapters with My Books → Process more pages (checkpoints reused). Reprocess only a chapter/verse range here: only those verse checkpoints are cleared before Resume.</p>
   <div class="row"><label>Chapter <input id="incChapter" type="number" value="1" min="1"></label>
   <label>From verse <input id="incStart" type="number" value="1" min="1"></label>
   <label>To verse <input id="incEnd" type="number" value="12" min="1"></label>
   <button type="button" class="secondary" id="incPlan">Plan incremental</button></div>
   <p data-editor-only><button type="button" id="incReprocess">Reprocess selected range only</button></p>
   <div id="incResult" class="muted"></div>
  </div>
  <div data-studio-pane="print" hidden>
   <div class="row"><div><label>Page size</label><select id="printSize"><option>A4</option><option>A5</option><option>Letter</option></select></div>
   <label>Margin mm <input id="printMargin" type="number" value="15" min="5" max="40"></label>
   <label>Bleed mm <input id="printBleed" type="number" value="0" min="0" max="10"></label>
   <label class="check"><input id="printGray" type="checkbox"> Grayscale print</label></div>
   <p data-editor-only><button type="button" id="printSave">Save print options</button></p>
   <div id="printResult" class="muted"></div>
  </div>
  <div data-studio-pane="editorial" hidden>
   <div id="editorialStatus" class="muted">Load a book.</div>
   <div class="row"><label>Version label <input id="versionLabel" placeholder="Before review"></label>
   <label>Your name <input id="editorialActor" placeholder="Editor"></label>
   <label class="check"><input id="versionMarkBuild" type="checkbox"> Mark as last build</label></div>
   <p data-editor-only><button type="button" id="versionSnapshot">Save version snapshot</button></p>
   <div class="row"><div><label>Saved version</label><select id="versionSelect"></select></div>
   <button type="button" class="secondary" id="versionDiff">Diff vs current</button></div>
   <p data-editor-only><button type="button" id="versionRestore">Restore selected version</button></p>
   <h3>Editorial workflow</h3>
   <div class="row"><div><label>Status</label><select id="workflowStatus"><option>draft</option><option>review</option><option>approved</option><option>published</option></select></div>
   <label>Assignee <input id="workflowAssignee" placeholder="Name"></label></div>
   <p data-editor-only><button type="button" id="workflowTransition">Move status</button>
   <button type="button" class="secondary" id="workflowAssign">Assign</button></p>
   <div class="row"><label>Comment target <input id="commentTarget" placeholder="1.5 / chapter 2"></label>
   <label>Comment <input id="commentText" placeholder="Please check…"></label></div>
   <p data-editor-only><button type="button" id="commentAdd">Add comment</button></p>
   <div id="workflowComments"></div>
   <h3>Proof annotations &amp; change list</h3>
   <textarea id="annotationsText" rows="5" placeholder="Annotations JSON/CSV"></textarea>
   <p><button type="button" class="secondary" id="annotationsExport">Export annotations</button>
   <button type="button" class="secondary" id="changeListBtn">Change list since last build</button></p>
   <p data-editor-only><button type="button" id="annotationsImport">Import annotations</button></p>
   <div id="editorialResult" class="muted"></div>
  </div>
  <div data-studio-pane="analysis" hidden>
   <p class="muted">Telugu proofreading (repeated words, punctuation, mixed script; spelling only against your custom dictionary), Sanskrit sandhi/metre/speaker-entity analysis, and parallel/interlinear export. Sandhi/metre hints are labelled heuristic unless from pratipadartha.</p>
   <p><button type="button" id="proofreadBtn">Run Telugu proofreading</button>
   <button type="button" class="secondary" id="sanskritBtn">Sanskrit analysis</button>
   <button type="button" class="secondary" id="parallelMd">Export parallel Markdown</button>
   <button type="button" class="secondary" id="parallelHtml">Export interlinear HTML</button></p>
   <textarea id="parallelText" rows="6" placeholder="Parallel export appears here"></textarea>
   <div id="analysisResult" class="muted"></div>
  </div>
  <div data-studio-pane="matter" hidden>
   <label>Dedication</label><textarea id="matterDedication" rows="2"></textarea>
   <label>Acknowledgements</label><textarea id="matterAck" rows="2"></textarea>
   <div class="row"><label>Copyright holder <input id="matterHolder"></label>
   <label>Year <input id="matterYear" type="number"></label>
   <label>Publisher <input id="matterPublisher"></label>
   <label>ISBN <input id="matterIsbn" placeholder="978-…"></label></div>
   <label>Colophon</label><textarea id="matterColophon" rows="2"></textarea>
   <p data-editor-only><button type="button" id="matterSave">Save front/back matter</button></p>
   <h3>Export profile</h3>
   <div class="row"><div><label>Profile</label><select id="exportProfile">
    <option value="phone">Phone</option><option value="kindle">Kindle</option>
    <option value="print">Print</option><option value="a4">A4</option>
    <option value="a5">A5</option><option value="large_print">Large print</option></select></div></div>
   <p data-editor-only><button type="button" id="exportProfileApply">Apply export profile</button></p>
   <div id="matterResult" class="muted"></div>
  </div>
  <div data-studio-pane="imageprompts" hidden>
   <p class="muted">Edit a scene prompt, check style consistency, or replace an image with your own PNG/JPEG/WebP. Regenerate from Downloads for a new generated image.</p>
   <div id="imagePromptConsistency" class="muted"></div>
   <div class="row"><label>Image id <input id="imagePromptId" placeholder="cover or verse id"></label></div>
   <label>Scene prompt</label><textarea id="imagePromptText" rows="4"></textarea>
   <p data-editor-only><button type="button" id="imagePromptSave">Save scene prompt</button></p>
   <label>Replace with your own image</label><input id="imageReplaceFile" type="file" accept="image/png,image/jpeg,image/webp">
   <p data-editor-only><button type="button" id="imageReplaceBtn">Upload replacement image</button></p>
   <div id="imagePromptResult" class="muted"></div>
  </div>
  <div data-studio-pane="confidence" hidden>
   <p class="muted">Per-field confidence for every verse, and an auto-repair plan for fields below the threshold. Reports only — nothing is changed here.</p>
   <div id="s3Overview" class="muted"></div>
   <div class="row"><label>Repair threshold <input id="s3RepairThreshold" type="number" value="70" min="0" max="100"></label>
   <button type="button" data-s3="confidence" data-s3-target="s3ConfidenceResult">Field confidence</button>
   <button type="button" class="secondary" id="s3RepairBtn">Auto-repair plan</button></div>
   <div id="s3ConfidenceResult" class="muted"></div>
  </div>
  <div data-studio-pane="ocrcompare" hidden>
   <p class="muted">Compare raw OCR, corrected text and digital/source text. Optionally paste vision-model text for the same page.</p>
   <div class="row"><label>Page (blank = first pages) <input id="s3OcrPage" type="number" min="1"></label></div>
   <label>Vision-model text (optional)</label><textarea id="s3VisionText" rows="4"></textarea>
   <p><button type="button" id="s3OcrCompareBtn">Compare OCR engines</button></p>
   <div id="s3OcrCompareResult" class="muted"></div>
  </div>
  <div data-studio-pane="separation" hidden>
   <p class="muted">How verses, speaker lines, colophons and other blocks were separated. Editors can override one verse's kind/speaker; Resume rebuilds Word/PDF reusing unchanged checkpoints.</p>
   <p><button type="button" data-s3="separation" data-s3-target="s3SeparationResult">Separation report</button></p>
   <div class="row" data-editor-only><label>Verse id <input id="s3SepVerseId" placeholder="verse id"></label>
   <label>Kind <input id="s3SepKind" list="s3SepKinds" placeholder="verse / speaker / colophon"><datalist id="s3SepKinds"><option value="verse"></option><option value="speaker"></option><option value="colophon"></option><option value="heading"></option><option value="prose"></option><option value="note"></option></datalist></label>
   <label>Speaker <input id="s3SepSpeaker" placeholder="optional"></label>
   <button type="button" id="s3SepOverrideBtn">Save separation override</button></div>
   <div id="s3SeparationResult" class="muted"></div>
  </div>
  <div data-studio-pane="summaries" hidden>
   <p class="muted">Chapter/book summaries at several lengths, plus study questions you can export as a quiz.</p>
   <div class="row"><label>Questions per chapter <input id="s3PerChapter" type="number" value="5" min="1" max="20"></label>
   <div><label>Quiz export format</label><select id="s3QuizFormat"><option value="markdown">Markdown</option><option value="json">JSON</option><option value="csv">CSV</option></select></div></div>
   <p><button type="button" data-s3="summaries" data-s3-target="s3SummariesResult">Summary levels</button>
   <button type="button" class="secondary" id="s3QuestionsBtn">Study questions</button>
   <button type="button" class="secondary" id="s3QuizExportBtn">Export quiz</button></p>
   <div id="s3SummariesResult" class="muted"></div>
  </div>
  <div data-studio-pane="transliteration" hidden>
   <p class="muted">Convert a line into every transliteration scheme, or export the whole book in one scheme.</p>
   <label>Text</label><textarea id="s3TranslitText" rows="3" placeholder="धर्मक्षेत्रे कुरुक्षेत्रे"></textarea>
   <div class="row"><div><label>Scheme</label><select id="s3TranslitScheme"><option value="iast">IAST</option><option value="pronunciation">English pronunciation</option><option value="devanagari">Devanagari</option><option value="telugu">Telugu</option></select></div>
   <div><label>Export format</label><select id="s3TranslitFormat"><option value="text">Text</option><option value="markdown">Markdown</option></select></div></div>
   <p><button type="button" id="s3TranslitBtn">Convert text</button>
   <button type="button" class="secondary" id="s3TranslitExportBtn">Export book</button></p>
   <div id="s3TranslitResult" class="muted"></div>
  </div>
  <div data-studio-pane="concordance" hidden>
   <p class="muted">Every word and where it occurs in this book.</p>
   <p><button type="button" data-s3="concordance" data-s3-target="s3ConcordanceResult">Build concordance</button></p>
   <div id="s3ConcordanceResult" class="muted"></div>
  </div>
  <div data-studio-pane="duplicates" hidden>
   <p class="muted">Repeated/near-duplicate verses in this book and across your other books.</p>
   <div class="row"><label>Similarity threshold <input id="s3DupThreshold" type="number" value="0.85" min="0" max="1" step="0.01"></label>
   <button type="button" id="s3DuplicatesBtn">Find duplicates</button></div>
   <div id="s3DuplicatesResult" class="muted"></div>
  </div>
  <div data-studio-pane="readability" hidden>
   <p class="muted">Telugu readability of the translation fields, per chapter and overall.</p>
   <p><button type="button" data-s3="readability" data-s3-target="s3ReadabilityResult">Readability report</button></p>
   <div id="s3ReadabilityResult" class="muted"></div>
  </div>
  <div data-studio-pane="tablesfigures" hidden>
   <p class="muted">Tables, figures and captions detected in the page text.</p>
   <p><button type="button" data-s3="tables_figures" data-s3-target="s3TablesResult">Tables &amp; figures report</button></p>
   <div id="s3TablesResult" class="muted"></div>
  </div>
  <div data-studio-pane="audiosync" hidden>
   <p class="muted">Audio sync manifest (verse order/timing cues for narration) and a pronunciation glossary.</p>
   <p><button type="button" data-s3="audio_manifest" data-s3-target="s3AudioResult">Audio sync manifest</button>
   <button type="button" class="secondary" data-s3="pronunciation_glossary" data-s3-target="s3AudioResult">Pronunciation glossary</button></p>
   <div id="s3AudioResult" class="muted"></div>
  </div>
 </div>
</section>
<section class="view narrow" id="view-new" data-view="new" hidden>
 <div class="card">
  <p class="helptext" style="margin:0 0 14px">Only need searchable text, no meanings? <button type="button" class="secondary" data-go="scanned">⚡ Scanned PDF → Text PDF only — fast</button></p>
  <div class="wizardsteps" aria-label="Three steps"><span><b>1</b> Choose source</span><span><b>2</b> Language &amp; pages</span><span><b>3</b> Model, images &amp; start</span></div>
  <div class="stephead" style="margin-top:0"><span class="step">1</span>Where is your book?</div>
  <div class="tabs sourcecards" role="group" aria-label="Choose source type"><button id="tabLocal" class="active"><span class="srcicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M9 13h6M9 17h6"/></svg></span><span class="srctitle">PDF file</span><span class="srcdesc">A book PDF saved on this computer</span></button>
  <button id="tabUrl"><span class="srcicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/><path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/></svg></span><span class="srctitle">PDF link</span><span class="srcdesc">Direct PDF link or archive.org book link</span></button>
  <button id="tabYoutube"><span class="srcicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2.5" y="5" width="19" height="14" rx="4"/><path d="m10 9.5 5 2.5-5 2.5z"/></svg></span><span class="srctitle">YouTube URL</span><span class="srcdesc">Video/playlist audio → local transcript → Telugu book</span></button>
  <button id="tabImport"><span class="srctitle">EPUB / DOCX / text</span><span class="srcdesc">EPUB, Word, TXT, Markdown or HTML book file</span></button>
  <button id="tabWebsite"><span class="srcicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a15 15 0 0 1 0 18M12 3a15 15 0 0 0 0 18"/></svg></span><span class="srctitle">Webpage</span><span class="srcdesc">An article/webpage — English, Hindi, Sanskrit or Telugu</span></button></div>
  <div id="localPane"><label>PDF from this computer</label><p class="helptext">Scanned or digital PDF. Large books are fine.</p>
   <input id="pdfFile" type="file" accept="application/pdf,.pdf"></div>
  <div id="urlPane" hidden><label>Direct PDF URL or archive.org item link</label><p class="helptext">Use this for a PDF link — not a normal webpage. For a webpage, choose Webpage above.</p>
   <input id="pdfUrl" placeholder="https://archive.org/details/gita-ananda-bhashya-tika/page/n106/mode/1up"></div>
  <div id="importPane" hidden><label>EPUB / DOCX / TXT / Markdown / HTML file</label>
   <p class="helptext">Chapters/headings and paragraphs are imported locally into a book job. Choose Source language Auto/English/Hindi/Sanskrit/Telugu; pages are ignored, Sample = first 12 paragraphs.</p>
   <input id="importFile" type="file" accept=".epub,.docx,.txt,.md,.markdown,.html,.htm"></div>
  <div id="websitePane" hidden><label>Public website / article URL</label>
   <input id="websiteUrl" placeholder="https://example.com/article">
   <label class="check"><input id="websiteCrawl" data-scope="new" data-option="website_crawl" type="checkbox"> <b>Multi-chapter website book</b> — follow same-site chapter links (index/sidebar/next chapter) into one book</label>
   <label>Maximum website chapters</label><input id="websiteMaxChapters" data-scope="new" data-option="website_max_chapters" type="number" value="60" min="1" max="500">
   <p class="muted">Headings become chapters, paragraphs become Telugu paragraphs. Choose Source language <b>Auto</b> (Telugu-script page → Telugu verse mode, Devanagari page → Hindi, otherwise English), Hindi/English, Sanskrit for Devanagari verse mode, or Telugu for Telugu-script Sanskrit verses. Pages are ignored; use Maximum verses/paragraphs / Sample mode.</p></div>
  <div id="youtubePane" hidden><label>YouTube video or playlist URL</label>
   <input id="youtubeUrl" placeholder="https://www.youtube.com/watch?v=… or https://youtu.be/…">
   <p class="muted">The video <b>audio</b> is fetched with yt-dlp and transcribed <b>locally</b> on this computer (Whisper), then translated paragraph-wise into Telugu. Chapters come from YouTube chapters when present, otherwise time sections. A playlist becomes one chapter per video (cap in the Advanced section). Private/age-restricted videos cannot be fetched. Only the link you paste is fetched; transcription/translation stay local.</p>
   <label>Transcription model (local Whisper)</label>
   <select id="youtubeTranscriptionModel" data-scope="new" data-option="youtube_transcription_model"><option value="tiny">Tiny — fastest, lowest accuracy · ~75 MB first download</option><option value="base">Base — fast, basic accuracy · ~145 MB first download</option><option value="small">Small — balanced speed/accuracy · ~465 MB first download</option><option value="medium">Medium — slower, better accuracy · ~1.5 GB first download</option><option value="large-v3-turbo">Large v3 Turbo — faster, good for clear speech · ~1.6 GB first download</option><option value="large-v3" selected>Large v3 — recommended for Telugu/Indic, singing &amp; music (slower, best accuracy) · ~3.1 GB first download</option></select>
   <p class="helptext">Large v3 is recommended for Telugu/Indic speech, singing and music; Turbo is faster for clear speech. First use downloads the selected model once (size in the label), then it runs locally/offline. Keep the computer awake. When the title or Source language names a language (e.g. Telugu), transcription is forced to that language with a title-based prompt instead of auto-detect. Captions fast-path, engine, timestamps, playlist cap, section/sample minutes are in the <b>Advanced → YouTube</b> section below.</p>
   <div id="youtubeSetupHint" class="setupbanner" role="status">Checking YouTube setup (yt-dlp, ffmpeg, local Whisper)…</div></div>
<div class="stephead"><span class="step">2</span>Language &amp; pages / minutes</div>
<label>Source language</label><select id="sourceLanguage" data-scope="new" data-option="source_language">
   <option value="sanskrit" selected>Sanskrit — Devanagari verses, pratipadartha, tatparyam, vivaranam</option>
   <option value="telugu">Telugu — Telugu-script Sanskrit verses, pratipadartha, tatparyam, vivaranam</option>
   <option value="auto">Auto — website/YouTube only (detect script / spoken language)</option>
   <option value="hindi">Hindi — paragraph-wise Telugu translation</option>
   <option value="english">English — paragraph-wise Telugu translation</option></select>
  <p class="helptext">For <b>YouTube</b>, every spoken language (Sanskrit/Hindi/English/Telugu/Auto) becomes paragraph-wise Telugu; Telugu speech stays Telugu with cleanup. Pages are ignored for YouTube — Sample mode uses the first minutes (Advanced → YouTube → Sample minutes).</p>
  <div class="row"><div><label>Pages</label><p class="helptext">Body sample example: <b>5-9</b> (skips cover/front matter). <b>10-20</b> for a section, or blank for the full book. Tick Sample + blank Pages, then Pre-check auto-fills body Pages here — verify before Process.</p><input id="pages" data-scope="new" data-option="pages" placeholder="5-9 body sample · blank = full book"><input id="sampleReason" data-scope="new" data-option="sample_reason" type="hidden" value=""></div>
  <div><label>Maximum verses / paragraphs</label><input id="maxVerses" data-scope="new" data-option="max_verses" type="number" min="1" max="100000" placeholder="blank = no limit"></div></div>
  <label class="check"><input id="sample" data-scope="new" data-option="sample" type="checkbox"> <b>Sample first (recommended)</b> — tick this, leave Pages blank, then click <b>Pre-check</b>: Pages auto-fills with a 5-page <b>body</b> sample (Archive OCR/text layer finds first body page; Sandhya → 5-9), never silent pages 1–5 front matter. Verify/edit Pages, then Process. Explicit Pages are respected. Webpage: first 12 paragraphs; YouTube: first minutes.</label>
<label>Book title (optional)</label><input id="title" data-scope="new" data-option="title" placeholder="వారుణోపపురాణం">
  <label>Subtitle (optional)</label><input id="subtitle" data-scope="new" data-option="subtitle" placeholder="అష్టాదశ ఉపపురాణాలలో ఒకటి">
  <label>Source note (optional)</label><input id="sourceNote" data-scope="new" data-option="source_note" placeholder="మూల ప్రతి / manuscript / collection details">
<div class="stephead"><span class="step">3</span>Model, images &amp; start</div>
  <label>Processing preset — quality vs speed (sets models below; change individually after)</label><select id="modelPreset" data-model-preset="new"><option value="quality" selected>Quality — best meanings, slowest (large books can take days)</option><option value="balanced">Balanced — faster MoE translation + quality correction</option><option value="fast">Fast — much faster MoE/small models, lower quality, sample first</option><option value="custom">Custom — my own model choices below</option></select><p class="helptext" id="modelPresetHelpNew"></p><label>Local model (new jobs only) — translation model</label><p class="helptext">Recommended: <b>gemma4:31b</b> if installed. Only models installed on this computer are listed.</p><select id="model" data-scope="new" data-option="model" data-model-role="model"></select>
  <label>Quality model for auto-flagged verses only (optional)</label><select id="qualityModel" data-scope="new" data-option="quality_model" data-model-role="quality_model" data-blank="None (flag only, no re-run)"></select>
  <label>Speed (parallel workers)</label><p class="helptext">Recommended: <b>4</b>. Higher is not always faster and can overload the model.</p><select id="workers" data-scope="new" data-option="workers"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>8</option><option>12</option><option>16</option><option>24</option><option>32</option><option>48</option><option>64</option></select>
  <label class="check"><input id="images" data-scope="new" data-option="images" type="checkbox" checked> Generate cover + scene images</label>
  <label class="check"><input id="correction" data-scope="new" data-option="ocr_correction" type="checkbox" checked> Local-LLM OCR correction</label>
  <label class="check"><input id="includeGlossary" data-scope="new" data-option="include_glossary" type="checkbox" checked> Include glossary appendix (from pratipadartha) in PDF/Word/EPUB</label>
  <div class="row" style="margin:10px 0"><button type="button" class="secondary" id="precheckBtn">Pre-check before starting</button></div>
  <div id="precheckResult" class="muted" style="margin:8px 0"></div>
  <label class="check"><input id="ForceOcr" data-scope="new" data-option="force_ocr" type="checkbox"> <b>Force OCR</b> — tick for Varuna / damaged Devanagari text layer (ignore digital text, OCR every page)</label>
  <details class="advanced"><summary>Advanced options</summary>
  <p class="muted">Every processing option is here. Defaults are sensible; changing some options on Resume redoes only the affected checkpoints (for example OCR settings redo OCR, model settings redo generation).</p>
  <label>Output file name</label><input id="OutputName" data-scope="new" data-option="output_name" type="text" value="telugu-book" placeholder="telugu-book" >
  <label>Book introduction (optional; blank = generate locally)</label><textarea id="Introduction" data-scope="new" data-option="introduction" rows="4" placeholder="Leave blank to generate from the processed book"></textarea>
<h3>YouTube</h3>
  <p class="muted">Default: the video <b>audio</b> is fetched and transcribed locally. Captions are only a fast-path option below.</p>
  <label class="check"><input id="YoutubeUseCaptions" data-scope="new" data-option="youtube_use_captions" type="checkbox"> <b>Use YouTube captions if available (fast path)</b> — instead of transcribing the audio; falls back to audio transcription if no suitable captions exist</label>
  <label>Transcription engine (local)</label><select id="YoutubeTranscriptionEngine" data-scope="new" data-option="youtube_transcription_engine"><option value="auto" selected>Auto — mlx-whisper on Apple Silicon if installed, else faster-whisper, else openai-whisper</option><option value="mlx-whisper">mlx-whisper (Apple Silicon)</option><option value="faster-whisper">faster-whisper</option><option value="openai-whisper">openai-whisper</option></select>
  
  <label class="check"><input id="YoutubeCleanupTranscript" data-scope="new" data-option="youtube_cleanup_transcript" type="checkbox" checked> Clean up transcript (Telugu: spelling/punctuation proofread only, same length; other languages: while translating)</label>
  <label class="check"><input id="YoutubeShowTimestamps" data-scope="new" data-option="youtube_show_timestamps" type="checkbox"> Show timestamps [MM:SS] before paragraphs in PDF/Word/EPUB</label>
  <label>Maximum playlist videos</label><input id="YoutubeMaxVideos" data-scope="new" data-option="youtube_max_videos" type="number" value="20" min="1" max="100">
  <label>Time-section length (minutes, when the video has no chapters)</label><input id="YoutubeSectionMinutes" data-scope="new" data-option="youtube_section_minutes" type="number" value="10" min="1" max="120">
  <label>Sample minutes (Sample mode = first N minutes)</label><input id="YoutubeSampleMinutes" data-scope="new" data-option="youtube_sample_minutes" type="number" value="10" min="1" max="180">
  <h3>Models</h3>
  <label>Correction model (OCR/page/verse correction)</label><select id="CorrectionModel" data-scope="new" data-option="correction_model" data-model-role="correction_model" data-blank="Same as main model"></select>
  <label>Review model (cross-check each draft)</label><select id="ReviewModel" data-scope="new" data-option="review_model" data-model-role="review_model" data-blank="Same as main model"></select>
  <label>Vision model (transcribe page images instead of Tesseract)</label><select id="VisionModel" data-scope="new" data-option="vision_model" data-model-role="vision_model" data-blank="None (use Tesseract OCR)"></select>
  <label>Generation mode (Sanskrit/Telugu verses)</label><select id="GenerationMode" data-scope="new" data-option="generation_mode"><option value="single" selected>Single call per verse — fast (all fields in one reply, per-field fallback)</option><option value="multi">Per-field calls — slower (pratipadartha, tatparyam, vivaranam, bhavam separately)</option></select>
  <label>Quality review</label><select id="ReviewMode" data-scope="new" data-option="review_mode"><option value="flagged" selected>Review flagged only — fast (mechanical quality flags)</option><option value="full">Full review — review every verse/paragraph (slow)</option><option value="none">No review</option></select>
  <label class="check"><input id="Think" data-scope="new" data-option="think" type="checkbox"> Model thinking / reasoning (much slower; may time out)</label>
  <h3>OCR and pages</h3>
  <label class="check"><input id="Ocr" data-scope="new" data-option="ocr" type="checkbox" checked> OCR scanned pages (off = digital text only)</label>
  <label class="check"><input id="Preprocess" data-scope="new" data-option="preprocess" type="checkbox" checked> Scan preprocessing (deskew / denoise / crop)</label>
  <label>Split two-page spreads</label><select id="SplitSpreads" data-scope="new" data-option="split_spreads"><option value="auto" selected>Auto</option><option value="always">Always</option><option value="never">Never</option></select>
  <label>Scan DPI</label><input id="Dpi" data-scope="new" data-option="dpi" type="number" value="300" placeholder="" min="150" max="600">
  <label>OCR languages (blank = automatic)</label><input id="OcrLangs" data-scope="new" data-option="ocr_langs" type="text" value="" placeholder="san+hin / tel / hin / eng" >
  <p class="helptext">Hindi instructions + Sanskrit mantras: leave blank — each page cross-checks hin vs san+hin and keeps the cleaner OCR. Type san+hin only to force it.</p><label>Archive.org OCR text</label><select data-scope="new" data-option="archive_ocr_mode"><option value="auto" selected>Auto — use per page only if cleaner than local OCR</option><option value="prefer">Prefer Archive OCR when usable</option><option value="off">Off — local OCR only</option></select>
  <label class="check"><input id="OcrOnly" data-scope="new" data-option="ocr_only" type="checkbox"> OCR only — save raw OCR text, no translation/book</label>
  <h3>Book content</h3>
  <label>Vivaranam/summary minimum words (blank = automatic)</label><input id="SummaryMinWords" data-scope="new" data-option="summary_min_words" type="number" value="" placeholder="" min="1" max="10000">
  <label class="check"><input id="ShowDevanagari" data-scope="new" data-option="show_devanagari" type="checkbox" checked> Show Devanagari original (Sanskrit mode)</label>
  <label>Telugu font</label><input id="TeluguFont" data-scope="new" data-option="telugu_font" type="text" value="Noto Serif Telugu" placeholder="" >
  <label>Devanagari font</label><input id="DevanagariFont" data-scope="new" data-option="devanagari_font" type="text" value="Noto Serif Devanagari" placeholder="" >
  <h3>Images</h3>
  <label>Image frequency</label><select id="ImageFrequency" data-scope="new" data-option="image_frequency"><option value="scene" selected>Scene images</option><option value="chapter">One per chapter</option><option value="verse">One per verse/paragraph</option><option value="section">One per section</option></select>
  <label>Scene image about every N verses/paragraphs</label><input id="ImageEvery" data-scope="new" data-option="image_every" type="number" value="12" placeholder="" min="1" max="100">
  <label>Local image model preset</label><select id="ImageModel" data-scope="new" data-option="image_model"><option value="Tongyi-MAI/Z-Image-Turbo" selected>High quality (recommended) — Z-Image-Turbo · ~33 GB first download · 9 steps</option><option value="black-forest-labs/FLUX.2-klein-4B">Fast quality — FLUX.2-klein-4B · ~24 GB first download · 4 steps</option><option value="Qwen/Qwen-Image-2512">Best detail, very slow — Qwen-Image-2512 · ~58 GB first download · 50 steps · slow on Mac/MPS</option><option value="stabilityai/stable-diffusion-xl-base-1.0">Balanced/current — SDXL base · smaller download · 40 steps</option><option value="__custom__">Custom model ID…</option></select><label>Custom image model ID (only if Custom selected)</label><input data-custom-image-model="new" type="text" value="" placeholder="owner/model-name"><p class="muted">First use downloads the selected model once; after that it runs locally/offline. Keep the computer awake during the download and image generation. Sample one cover/scene first before a full book.</p>
  <label>Image size</label><input id="ImageSize" data-scope="new" data-option="image_size" type="number" value="1024" placeholder="" min="256" max="2048">
  <label>Image style</label><textarea id="ImageStyle" data-scope="new" data-option="image_style" rows="4" placeholder="">authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark</textarea>
  <h3>Local LLM server</h3>
  <label>Local LLM backend</label><select id="LlmBackend" data-scope="new" data-option="llm_backend"><option value="ollama" selected>Ollama</option><option value="llamacpp">llama.cpp</option></select>
  <label>Local LLM URL (this computer only)</label><input id="LlmUrl" data-scope="new" data-option="llm_url" type="text" value="http://127.0.0.1:11434" placeholder="" >
  <label>LLM timeout (seconds)</label><input id="LlmTimeout" data-scope="new" data-option="llm_timeout" type="number" value="900" placeholder="" min="10" max="7200">
  <label>LLM retries</label><input id="LlmRetries" data-scope="new" data-option="llm_retries" type="number" value="3" placeholder="" min="0" max="10">
  <p class="muted">Model dropdowns list models installed in Ollama. With llama.cpp, choose/type the served model name in the main model dropdown if it is listed; the server must be running locally.</p>
  <h3>Resume behaviour</h3>
  <label class="check"><input id="RetryFailed" data-scope="new" data-option="retry_failed" type="checkbox" checked> Retry failed pages/verses/images</label>
  </details>
  <div class="stickybar"><div class="summarybox" id="startSummary">Your choices will appear here before you start.</div>
  <div class="field-error" id="wizardError" role="alert"></div>
  <p class="muted">Tip: sample a few pages first, check the result, then run the full book. You can stop and Resume later — finished work is kept.</p>
    <button id="process" style="width:100%">▶ Start making my Telugu book</button>
  <div id="uploadProgress" class="muted" style="margin-top:8px"></div></div>
 </div>
</section>
<section class="view narrow" id="view-scanned" data-view="scanned" hidden>
 <div class="card">
  <div class="scan-hero">
   <p>Turn a scanned PDF into a <b>searchable PDF that looks like the original scan</b>, compressed smaller, with text you can select and copy in reading order.</p>
   <div class="scan-badges"><span>Same look</span><span>Smaller file</span><span>Selectable text</span><span>Plain OCR only — no translation</span></div>
  </div>
  <div class="scan-card" style="margin:12px 0;border:2px solid var(--accent,#7c5c00)"><h3 style="margin:0 0 8px">What are you converting?</h3>
   <div class="quality-cards kind-cards" role="radiogroup" aria-label="Printed book, handwritten notes, or mixed">
    <label class="quality-card"><input type="radio" name="scannedSourceKind" value="printed" checked><span><b>Printed book</b><small>Scanned printed pages (current behaviour)</small></span></label>
    <label class="quality-card"><input type="radio" name="scannedSourceKind" value="handwritten"><span><b>Handwritten notes</b><small>Telugu / English / Sanskrit / Hindi handwriting → typed Text PDF</small></span></label>
    <label class="quality-card"><input type="radio" name="scannedSourceKind" value="mixed"><span><b>Mixed printed + handwritten</b><small>Printed pages with handwritten notes/margins</small></span></label>
   </div>
   <p class="helptext" id="scannedKindHelp">Printed book: Surya + Vision voting as before. Handwritten is slower, needs Vision OCR gemma4:26b ticked below, clear handwriting works best — always Sample first (2–5 pages), check [unclear: …] markers, then approve the full run. Script is preserved: Telugu stays Telugu, English stays Latin, Sanskrit/Hindi stays Devanagari. No translation.</p>
  </div>
  <div class="installbox" id="suryaTopCard" style="border:2px solid var(--accent,#7c5c00);margin:12px 0">
   <h3 style="margin:0 0 6px">OCR engine — Surya OCR</h3>
   <p class="muted" style="margin:0">Recommended for Telugu old print. One click installs llama.cpp + surya-ocr + <b>~1.4 GB model</b> and verifies it. Sample gate then compares Surya vs Vision vs Tesseract on pages 1, 2, 5, 51.</p>
   <div class="installprogress"><div class="bar"><i id="suryaTopProgress" style="width:0%"></i></div><span id="suryaTopPercent">0%</span></div>
   <div id="suryaTopStatus" class="muted" role="status">Checking Surya OCR…</div>
   <button id="installSuryaOcrTop" type="button" style="margin-top:10px;font-size:16px;padding:10px 20px">Install Surya OCR</button>
   <pre id="suryaTopLog" aria-label="Surya OCR install log" hidden></pre>
  </div>
  <div id="teluguOcrSetupHint" class="setupbanner" role="status">Checking Telugu OCR (tesseract tel)…</div>
  <h3 style="margin:4px 0 10px;font-size:20px">Convert a new scanned PDF</h3>
  <div class="dropzone" id="scannedDropzone" role="button" tabindex="0" aria-label="Choose or drop a scanned PDF">
   <div class="dz-title">Select new PDF — Drop your scanned PDF here</div>
   <button class="primary" type="button" id="selectNewPdfBtn" style="font-size:18px;padding:14px 26px;margin:10px 0">Select new PDF</button>
   <div class="dz-sub">or click to choose one/multiple PDFs · batch queue · large books are fine</div>
   <input id="scannedPdfFile" type="file" accept="application/pdf,.pdf" multiple hidden><input id="scannedFolder" type="file" accept="application/pdf,.pdf" webkitdirectory multiple hidden><button class="secondary" type="button" id="scannedFolderBtn">Choose folder of PDFs (batch)</button>
  </div>
  <div class="fileinfo" id="scannedFileInfo" role="status"></div>
  <label>Or PDF link</label>
  <input id="scannedPdfUrl" placeholder="Direct PDF link or archive.org book link">
  <p class="helptext">Choose a file <b>or</b> paste a link — not both.</p>
  <section class="scan-library" aria-labelledby="scanLibraryTitle">
   <div class="scan-library-head"><div><h3 id="scanLibraryTitle">Already scanned books</h3><p>Tap a book to select it. Download, Resume or Edit in one click.</p></div><span class="scan-count" id="scannedCount" aria-live="polite"></span></div>
   <div class="scan-library-tools">
    <input id="scannedSearch" type="search" placeholder="Search title or file name…" aria-label="Search already scanned books">
    <label class="scan-sort">Sort <select id="scannedSort" aria-label="Sort already scanned books"><option value="recent">Most recent</option><option value="name">Name A–Z</option><option value="size">Largest output</option></select></label>
   </div>
   <div class="filterchips scan-filters" role="group" aria-label="Filter scanned books by status">
    <button type="button" class="filterchip active" data-scan-filter="all">All</button>
    <button type="button" class="filterchip" data-scan-filter="ready">Ready</button>
    <button type="button" class="filterchip" data-scan-filter="working">Working</button>
    <button type="button" class="filterchip" data-scan-filter="resume">Needs resume</button>
    <button type="button" class="filterchip" data-scan-filter="failed">Failed</button>
   </div>
   <div class="recent-scan scan-book-grid" id="scannedRecent" aria-live="polite"><span class="muted">No scanned conversions yet.</span></div>
  </section>
  <div class="scan-grid">
   <div class="scan-card"><h3>Pages</h3>
    <label>Page range</label><input id="scannedPages" placeholder="1-5 sample · blank = full PDF">
    <p class="helptext">Examples: <b>1-5</b>, <b>1-5,10-12</b>, or blank for the full PDF.</p>
    <label class="check"><input id="scannedSample" type="checkbox"> <b>Sample first</b> — pages 1–5, check text, then run full.</label>
   </div>
   <div class="scan-card"><h3>OCR language</h3>
    <label>Scanned text language</label>
    <select id="scannedOcrLanguage">
     <option value="auto">Auto — detect per page (Telugu / English / Hindi / Sanskrit)</option><option value="telugu" selected>Telugu (Telugu script, default)</option>
     <option value="telugu-english">Telugu + English</option>
     <option value="english">English (Latin script)</option>
     <option value="hindi">Hindi (Devanagari script)</option>
     <option value="sanskrit">Sanskrit (Devanagari script)</option>
    </select>
    <label class="check"><input id="scannedSurya" type="checkbox"> <b>Surya OCR</b> (weighted voting Surya 3 · Vision 2 · Tesseract 0.5 tie-break only; contents + front matter Surya-only — keep Vision ticked too; sample gate pages 1, 2, 5, 51) <span id="suryaSetupHint" class="muted"></span></label>
    <label class="check"><input id="scannedVision" type="checkbox" checked> <b>Vision OCR</b> (default for Telugu old print — reads the page image in horizontal strips with the model below, gemma4:26b)</label>
    <label class="check"><input id="scannedCorrection" type="checkbox" checked> <b>Constrained correction gemma4:31b</b> (validated word edits only, no invention, never on contents pages — keep ticked with Surya + Vision voting)</label>
    <p id="scannedOcrOnlyNote" class="helptext" hidden><b>OCR-only (no Ollama models):</b> Vision OCR and Constrained correction were switched <b>off</b> automatically — they need Ollama. Conversion uses Tesseract (plus Surya if installed) and needs no model. For Vision/correction/translation later, install Ollama + models (Windows <code>.\run.bat</code>, Mac <code>./run.sh</code>) and re-tick them. Handwritten notes need Vision OCR or Surya.</p>
    <label class="check"><input id="scannedSampleGate" type="checkbox" checked> <b>OCR sample quality gate</b> — before a long run, test OCR variants on 5 sample pages, use the best, and stop if the sample is garbage</label>
    <label class="check"><input id="scannedAllowGarbage" type="checkbox"> <b>Convert anyway</b> even if the OCR sample is garbage (not recommended)</label>
    <label class="check"><input id="scannedSampleApproved" type="checkbox"> <b>Sample approved</b> — I checked pages 1–5 (cover/contents/body); allow full book</label>
    <button type="button" id="ocrSampleCheckBtn">Check OCR sample (pages 1, 2, 5, 51)</button>
    <div id="ocrSampleResult" class="helptext" aria-live="polite"></div>
    <div id="scannedCorrectionModelWrap">
     <label>Vision OCR model</label>
     <select id="scannedCorrectionModel" data-model-role="correction_model" data-blank="Choose a model"></select>
     <p class="helptext">Vision OCR model (default gemma4:26b if installed) transcribes page images locally — no translation. Sample gate compares it with Tesseract and uses the cleaner; if the vision model is unavailable the sample stops with the remedy instead of typing junk. Fresh typed PDF is DOCX-first via LibreOffice so Telugu conjuncts shape correctly. Optional Surya OCR (~1.4 GB download) is compared automatically only if already installed — it is never downloaded without your approval.</p>
    </div>
   </div>
  </div>
  <div class="scan-card" style="margin-top:13px"><h3>Output quality / size</h3>
   <div class="quality-cards" role="radiogroup" aria-label="Output quality">
    <label class="quality-card"><input type="radio" name="scannedQuality" value="smaller"><span><b>Smaller file</b><small>Strongest compression · slightly softer pages · best when size matters most</small></span></label>
    <label class="quality-card"><input type="radio" name="scannedQuality" value="balanced" checked><span><b>Balanced (recommended)</b><small>Same look, aims smaller than source · clear readable pages</small></span></label>
    <label class="quality-card"><input type="radio" name="scannedQuality" value="best"><span><b>Best quality</b><small>Sharpest pages · may not be smaller than source</small></span></label>
   </div>
  </div>
  <div class="scan-card" style="margin-top:13px"><h3>Outputs</h3>
   <div class="output-list">
    <label class="check"><input type="checkbox" id="outSearchable" checked disabled> <b>Searchable PDF (original scanned look, smaller)</b> — always included; keeps the scan image look (secondary download)</label>
    <label class="check"><input type="checkbox" id="outTypedPdf" checked> <b>Fresh typed PDF</b> — clean white typed pages, no scanned dots/lines/shadows; original layout, headings, columns and page numbers preserved, images/diagrams/tables kept at original location; same pages, clickable index/bookmarks</label>
    <label class="check"><input type="checkbox" id="outTxt" checked> Plain text (TXT)</label>
    <label class="check"><input type="checkbox" id="outDocx"> Word document (DOCX, optional)</label>
    <label class="check"><input type="checkbox" id="outEpub"> EPUB (optional)</label>
    <label class="check"><input type="checkbox" id="outPlainPdf"> Plain-text PDF (optional — reflowed text, <b>not</b> same look)</label>
    <label class="check"><input type="checkbox" id="outPageImages"> Page images (ZIP, optional)</label>
    <label class="check"><input type="checkbox" id="outMarkdown"> Markdown (optional)</label>
    <label class="check"><input type="checkbox" id="outHtml"> HTML (optional)</label>
    <label class="check"><input type="checkbox" id="outAudio"> Audio narration ZIP (optional, local TTS)</label>
    <label class="check"><input type="checkbox" id="outChapters"> Chapter-wise files ZIP (optional)</label>
   </div>
  </div>
  <details class="scan-card" style="margin-top:13px"><summary><b>Advanced cleanup &amp; detection</b> (optional)</summary>
   <div class="output-list">
    <label class="check"><input type="checkbox" id="scanRemoveBlank"> Remove blank pages</label>
    <label class="check"><input type="checkbox" id="scanRemoveDuplicates"> Remove duplicate pages</label>
    <label class="check"><input type="checkbox" id="scanCrop"> Crop margins</label>
    <label class="check"><input type="checkbox" id="scanDeskew" checked> Auto-rotate / deskew</label>
    <label class="check"><input type="checkbox" id="scanHeaderFooter"> Remove repeated header/footer/watermark lines</label>
    <label class="check"><input type="checkbox" id="scanSpellcheck"> Telugu dictionary spell-check report</label>
    <label class="check"><input type="checkbox" id="scanTables"> Preserve tables / columns in text outputs</label>
    <label class="check"><input type="checkbox" id="scanRename"> Rename download by detected title</label>
    <label class="check"><input type="checkbox" id="scanBookmarks" checked> Add bookmarks / PDF outline from headings</label>
    <label>Scan cleanup</label><select id="scanCleanup"><option value="none" selected>None (same look)</option><option value="enhance">Enhance faded scan</option><option value="bw">Black-and-white cleanup</option></select>
    <button type="button" class="secondary" id="scanPreviewBtn">Preview deskew / crop (first page)</button><div id="scanPreview"></div>
   </div></details>
  <div class="scan-card" style="margin-top:13px"><h3>Editor · PDF tools · Search</h3>
   <div class="tabs" role="tablist"><button type="button" data-scan-tab="editor">Side-by-side editor</button><button type="button" data-scan-tab="tools">PDF tools</button><button type="button" data-scan-tab="search">Search &amp; history</button></div>
   <div id="scanTabEditor"><p class="helptext">Select a finished conversion, load a page, low-confidence words are highlighted. Click a word to correct it, then Resume to rebuild.</p><label>Page</label><input id="scanEditorPage" type="number" value="1" min="1"><button type="button" class="secondary" id="scanEditorLoad">Load page</button><div id="scanEditor" class="scan-editor"></div></div>
   <div id="scanTabTools" hidden><label>Tool</label><select id="scanToolAction"><option value="compress">Compress only</option><option value="split">Split by ranges</option><option value="merge">Merge PDFs</option><option value="extract_pages">Extract pages</option><option value="extract_images">Extract images ZIP</option></select><label>PDF file(s)</label><input id="scanToolFiles" type="file" accept="application/pdf,.pdf" multiple><label>Ranges / pages</label><input id="scanToolRanges" placeholder="1-5,8 · split: 1-5;6-10"><button type="button" class="secondary" id="scanToolRun">Run PDF tool</button><div id="scanToolResult"></div></div>
   <div id="scanTabSearch" hidden><label>Search all converted scanned books</label><input id="scanSearchQ" placeholder="Telugu word or phrase"><button type="button" class="secondary" id="scanSearchBtn">Search</button><div id="scanSearchResults"></div><h4>Family download history (private)</h4><div id="scanHistory"></div></div>
  </div>
  <div class="field-error" id="scannedError" role="alert"></div>
  <button id="startScanned" style="width:100%;margin-top:14px">▶ Start conversion</button>
  <div id="scannedUploadProgress" class="muted" style="margin-top:8px"></div>
  <div id="scannedStatus" class="summarybox" style="margin-top:14px">No conversion selected yet. Finished pages are checkpointed — you can stop and Resume from My Books.</div>
  <div class="row"><button type="button" class="secondary" onclick="showView('log')">View progress / log</button><button type="button" class="secondary" onclick="showView('downloads')">Downloads</button></div>

 </div>
</section>
<section class="view narrow" id="view-video" data-view="video" hidden>
 <div class="card"><h2>🎬 Real Video from Telugu script</h2>
 <p class="muted">Upload a Telugu Word (.docx) script, choose the <b>video length</b>, aspect and subtitles. Scenes are generated as <b>photorealistic real-motion AI video</b> on this computer — not cartoon, no backdrop fallback. First run downloads the Wan AI video model (large, one time); each scene takes minutes.</p>
 <p><a href="/video/?v=__APP_BUILD__" target="_blank" rel="noopener"><button type="button">▶ Open Real Video maker</button></a></p>
 <p class="muted">Opens in a new tab through this same app (started by the same one command). If progress does not appear, quit the launcher, relaunch, and hard-refresh — an old video server must not keep running. Books, Text PDF, My Books, Telemetry, Chat and all other options stay here in this menu — nothing was removed.</p>
 <iframe src="/video/?v=__APP_BUILD__" title="Real Video maker" style="width:100%;height:720px;border:1px solid var(--line2);border-radius:14px;background:#141432"></iframe>
 </div>
</section>
<section class="view" id="view-jobs" data-view="jobs" hidden>
 <div class="card"><div class="jobtools"><input id="jobSearch" type="search" placeholder="Search books / jobs…" aria-label="Search jobs">
  <div class="filterchips" role="group" aria-label="Filter by status">
   <button type="button" class="filterchip active" data-job-filter="all">All<span class="fcount" id="fcAll"></span></button>
   <button type="button" class="filterchip" data-job-filter="running">Running<span class="fcount" id="fcRunning"></span></button>
   <button type="button" class="filterchip" data-job-filter="done">Done<span class="fcount" id="fcDone"></span></button>
   <button type="button" class="filterchip" data-job-filter="interrupted">Interrupted<span class="fcount" id="fcInterrupted"></span></button>
   <button type="button" class="filterchip" data-job-filter="failed">Failed<span class="fcount" id="fcFailed"></span></button>
  </div></div>
  <div id="jobs" class="jobgrid">No jobs yet.</div></div>
 <div class="card">
  <div class="cjsentence" id="jobSentence" style="font-size:19px;line-height:1.55;color:var(--navy);font-weight:650">Select a book above.</div>
  <div id="frontSampleWarning" hidden style="font-size:15px;color:#7a1f1f;background:#fdecec;border:1px solid rgba(180,40,40,.45);border-radius:12px;padding:10px 14px;margin-top:12px;line-height:1.5"></div>
  <div class="cjwaiting" id="jobWaiting" hidden style="font-size:15px;color:#8a6d00;background:var(--goldsoft);border:1px solid rgba(201,162,39,.45);border-radius:12px;padding:10px 14px;margin-top:12px;line-height:1.5"></div>
  <div class="row" style="margin:12px 0"><div class="bar"><i id="progressFill" style="width:0%"></i></div>
  <strong id="progressText" style="flex:0 0 58px;text-align:right">0%</strong></div>
  <div id="tokenUsage" style="margin:4px 0 10px;font-size:16px"></div>
  <div class="row"><button id="resume" disabled>Resume</button>
  <button type="button" class="secondary" id="resumePreferArchive" hidden disabled>Resume with Prefer Archive OCR</button>
  <button id="stopImages" disabled>Stop</button></div>
  <details class="compact" style="margin-top:16px"><summary>Details — stages, log detail, more actions</summary>
  <div id="jobTitle" class="muted"></div>
  <div id="detail"></div><div id="stages" class="stages"></div>
  <div id="stats" class="muted"></div>
  <div class="row">
  <button class="secondary" id="goRegenerateImages" disabled>Regenerate images</button>
  <button class="secondary" id="goRegenerateBhavam" disabled>Regenerate bhavam</button>
  <button class="secondary" id="delete" disabled>Delete job</button>
  <button class="secondary" id="convertTextPdfBtn" disabled>⚡ Convert source to Text PDF only (fast, no translation)</button></div>
  <p class="muted">Fast option: OCR-only searchable Text PDF + TXT from this book's source PDF, reusing finished OCR. No translation/meanings/images. It queues after any running job (one heavy job at a time); stop the running job first if you want this to run now.</p>
  </details>
  <details class="advanced"><summary>Resume / process more pages — settings</summary>
  <label>Process more pages in this same book/job</label>
  <div class="row"><input id="morePages" placeholder="35-39 · blank = full book"></div><p class="helptext">After a body sample (e.g. 5-9), enter <b>1-20</b> here (or blank = full book) and Process more pages — sample checkpoints are reused. If the old sample was front matter 1-5, add <b>5-9</b> first to judge body quality.</p><div class="row">
  <button class="secondary" id="addPages" disabled>Process more pages</button></div>
<label>Processing preset — quality vs speed (sets models below; completed checkpoints reused)</label><select id="moreModelPreset" data-model-preset="more"><option value="quality" selected>Quality — best meanings, slowest (large books can take days)</option><option value="balanced">Balanced — faster MoE translation + quality correction</option><option value="fast">Fast — much faster MoE/small models, lower quality, sample first</option><option value="custom">Custom — my own model choices below</option></select><p class="helptext" id="modelPresetHelpMore"></p><label>Model for resume / new / unfinished pages</label>
  <select id="moreModel" data-scope="more" data-option="model" data-model-role="model"></select>
  <label>Quality model for auto-flagged verses only</label>
  <select id="moreQualityModel" data-scope="more" data-option="quality_model" data-model-role="quality_model" data-blank="None (flag only, no re-run)"></select>
  <label>Parallel workers for resume / new / unfinished pages</label>
  <select id="moreWorkers" data-scope="more" data-option="workers"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>8</option><option>12</option><option>16</option><option>24</option><option>32</option><option>48</option><option>64</option></select>
  <label class="check"><input id="moreForceOcr" data-scope="more" data-option="force_ocr" type="checkbox"> <b>Force OCR</b> — tick for Varuna / damaged Devanagari text layer (ignore digital text, OCR every page)</label>
  <label>Scanned source kind (Text PDF jobs: Printed / Handwritten / Mixed — changing re-OCRs, checkpoints for other kind not reused)</label><select id="moreScannedSourceKind" data-scope="more" data-option="scanned_source_kind"><option value="printed">Printed book</option><option value="handwritten">Handwritten notes (Telugu/English/Sanskrit/Hindi)</option><option value="mixed">Mixed printed + handwritten</option></select>
  <label>Scanned OCR language (Text PDF jobs)</label><select id="moreScannedOcrLanguage" data-scope="more" data-option="scanned_ocr_language"><option value="auto">Auto — per page</option><option value="telugu">Telugu (Telugu script)</option><option value="telugu-english">Telugu + English</option><option value="english">English (Latin)</option><option value="hindi">Hindi (Devanagari)</option><option value="sanskrit">Sanskrit (Devanagari)</option></select>
  <label>Archive.org OCR text</label><select id="moreArchiveOcrMode" data-scope="more" data-option="archive_ocr_mode"><option value="auto" selected>Auto — use per page only if cleaner than local OCR</option><option value="prefer">Prefer Archive OCR when usable</option><option value="off">Off — local OCR only</option></select><p class="helptext">For archive.org books, Prefer uses Archive's OCR when usable; Auto uses it per page only if cleaner.</p>
  <details class="advanced"><summary>Advanced options</summary>
  <p class="muted">Every processing option is here. Defaults are sensible; changing some options on Resume redoes only the affected checkpoints (for example OCR settings redo OCR, model settings redo generation).</p>
  <label>Book title</label><input id="moreTitle" data-scope="more" data-option="title" type="text" value="" placeholder="" >
  <label>Subtitle</label><input id="moreSubtitle" data-scope="more" data-option="subtitle" type="text" value="" placeholder="" >
  <label>Source note</label><input id="moreSourceNote" data-scope="more" data-option="source_note" type="text" value="" placeholder="" >
  <label>Source language (set at job creation)</label><input id="moreSourceLanguage" disabled>
  <label>Conversion mode (set at job creation)</label><input id="moreConversionMode" disabled>
  <label>Output file name (set at job creation)</label><input id="moreOutputName" disabled>
  <label>Pages in this job (Resume only; use Process more pages to add)</label><input id="moreJobPages" data-scope="more" data-option="pages" type="text" value="" placeholder="blank = full book" >
  <label class="check"><input id="moreSample" data-scope="more" data-option="sample" type="checkbox"> Sample mode (keeps this job's Pages selection; blank Pages + Sample keeps existing pages, never expands to full book or 1–5. To add body/full pages use Process more pages above; YouTube: first minutes — untick and Resume for full video)</label>
  <label>Maximum verses / paragraphs (blank = no limit)</label><input id="moreMaxVerses" data-scope="more" data-option="max_verses" type="number" value="" placeholder="e.g. 12 or 28" min="1" max="100000">
  <label>Book introduction (optional; blank = generate locally)</label><textarea id="moreIntroduction" data-scope="more" data-option="introduction" rows="4" placeholder="Leave blank to generate from the processed book"></textarea>
<h3>YouTube</h3>
  <p class="muted">Default: the video <b>audio</b> is fetched and transcribed locally. Captions are only a fast-path option below.</p>
  <label class="check"><input id="moreYoutubeUseCaptions" data-scope="more" data-option="youtube_use_captions" type="checkbox"> <b>Use YouTube captions if available (fast path)</b> — instead of transcribing the audio; falls back to audio transcription if no suitable captions exist</label>
  <label>Transcription engine (local)</label><select id="moreYoutubeTranscriptionEngine" data-scope="more" data-option="youtube_transcription_engine"><option value="auto" selected>Auto — mlx-whisper on Apple Silicon if installed, else faster-whisper, else openai-whisper</option><option value="mlx-whisper">mlx-whisper (Apple Silicon)</option><option value="faster-whisper">faster-whisper</option><option value="openai-whisper">openai-whisper</option></select>
  <label>Transcription model (local Whisper)</label><select id="moreYoutubeTranscriptionModel" data-scope="more" data-option="youtube_transcription_model"><option value="tiny">Tiny — fastest, lowest accuracy · ~75 MB first download</option><option value="base">Base — fast, basic accuracy · ~145 MB first download</option><option value="small">Small — balanced speed/accuracy · ~465 MB first download</option><option value="medium">Medium — slower, better accuracy · ~1.5 GB first download</option><option value="large-v3-turbo">Large v3 Turbo — faster, good for clear speech · ~1.6 GB first download</option><option value="large-v3" selected>Large v3 — recommended for Telugu/Indic, singing &amp; music (slower, best accuracy) · ~3.1 GB first download</option></select>
  <label class="check"><input id="moreYoutubeCleanupTranscript" data-scope="more" data-option="youtube_cleanup_transcript" type="checkbox" checked> Clean up transcript (Telugu: spelling/punctuation proofread only, same length; other languages: while translating)</label>
  <label class="check"><input id="moreYoutubeShowTimestamps" data-scope="more" data-option="youtube_show_timestamps" type="checkbox"> Show timestamps [MM:SS] before paragraphs in PDF/Word/EPUB</label>
  <label>Maximum playlist videos</label><input id="moreYoutubeMaxVideos" data-scope="more" data-option="youtube_max_videos" type="number" value="20" min="1" max="100">
  <label>Time-section length (minutes, when the video has no chapters)</label><input id="moreYoutubeSectionMinutes" data-scope="more" data-option="youtube_section_minutes" type="number" value="10" min="1" max="120">
  <label>Sample minutes (Sample mode = first N minutes)</label><input id="moreYoutubeSampleMinutes" data-scope="more" data-option="youtube_sample_minutes" type="number" value="10" min="1" max="180">
  <h3>Models</h3>
  <label>Correction model (OCR/page/verse correction)</label><select id="moreCorrectionModel" data-scope="more" data-option="correction_model" data-model-role="correction_model" data-blank="Same as main model"></select>
  <label>Review model (cross-check each draft)</label><select id="moreReviewModel" data-scope="more" data-option="review_model" data-model-role="review_model" data-blank="Same as main model"></select>
  <label>Vision model (transcribe page images instead of Tesseract)</label><select id="moreVisionModel" data-scope="more" data-option="vision_model" data-model-role="vision_model" data-blank="None (use Tesseract OCR)"></select>
  <label>Generation mode (Sanskrit/Telugu verses)</label><select id="moreGenerationMode" data-scope="more" data-option="generation_mode"><option value="single" selected>Single call per verse — fast (all fields in one reply, per-field fallback)</option><option value="multi">Per-field calls — slower (pratipadartha, tatparyam, vivaranam, bhavam separately)</option></select>
  <label>Quality review</label><select id="moreReviewMode" data-scope="more" data-option="review_mode"><option value="flagged" selected>Review flagged only — fast (mechanical quality flags)</option><option value="full">Full review — review every verse/paragraph (slow)</option><option value="none">No review</option></select>
  <label class="check"><input id="moreThink" data-scope="more" data-option="think" type="checkbox"> Model thinking / reasoning (much slower; may time out)</label>
  <h3>OCR and pages</h3>
  <label class="check"><input id="moreOcr" data-scope="more" data-option="ocr" type="checkbox" checked> OCR scanned pages (off = digital text only)</label>
  <label class="check"><input id="moreOcrCorrection" data-scope="more" data-option="ocr_correction" type="checkbox" checked> Local-LLM OCR correction</label>
  <label class="check"><input id="morePreprocess" data-scope="more" data-option="preprocess" type="checkbox" checked> Scan preprocessing (deskew / denoise / crop)</label>
  <label>Split two-page spreads</label><select id="moreSplitSpreads" data-scope="more" data-option="split_spreads"><option value="auto" selected>Auto</option><option value="always">Always</option><option value="never">Never</option></select>
  <label>Scan DPI</label><input id="moreDpi" data-scope="more" data-option="dpi" type="number" value="300" placeholder="" min="150" max="600">
  <label>OCR languages (blank = automatic)</label><input id="moreOcrLangs" data-scope="more" data-option="ocr_langs" type="text" value="" placeholder="san+hin / tel / hin / eng" >
  <p class="helptext">Hindi instructions + Sanskrit mantras: leave blank — each page cross-checks hin vs san+hin and keeps the cleaner OCR. Type san+hin only to force it.</p>
  <label class="check"><input id="moreOcrOnly" data-scope="more" data-option="ocr_only" type="checkbox"> OCR only — save raw OCR text, no translation/book</label>
  <h3>Book content</h3>
  <label>Vivaranam/summary minimum words (blank = automatic)</label><input id="moreSummaryMinWords" data-scope="more" data-option="summary_min_words" type="number" value="" placeholder="" min="1" max="10000">
  <label class="check"><input id="moreShowDevanagari" data-scope="more" data-option="show_devanagari" type="checkbox" checked> Show Devanagari original (Sanskrit mode)</label>
  <label>Telugu font</label><input id="moreTeluguFont" data-scope="more" data-option="telugu_font" type="text" value="Noto Serif Telugu" placeholder="" >
  <label>Devanagari font</label><input id="moreDevanagariFont" data-scope="more" data-option="devanagari_font" type="text" value="Noto Serif Devanagari" placeholder="" >
  <h3>Images</h3>
  <label class="check"><input id="moreImages" data-scope="more" data-option="images" type="checkbox" checked> Generate cover + scene images</label>
  <label>Image frequency</label><select id="moreImageFrequency" data-scope="more" data-option="image_frequency"><option value="scene" selected>Scene images</option><option value="chapter">One per chapter</option><option value="verse">One per verse/paragraph</option><option value="section">One per section</option></select>
  <label>Scene image about every N verses/paragraphs</label><input id="moreImageEvery" data-scope="more" data-option="image_every" type="number" value="12" placeholder="" min="1" max="100">
  <label>Local image model preset</label><select id="moreImageModel" data-scope="more" data-option="image_model"><option value="Tongyi-MAI/Z-Image-Turbo" selected>High quality (recommended) — Z-Image-Turbo · ~33 GB first download · 9 steps</option><option value="black-forest-labs/FLUX.2-klein-4B">Fast quality — FLUX.2-klein-4B · ~24 GB first download · 4 steps</option><option value="Qwen/Qwen-Image-2512">Best detail, very slow — Qwen-Image-2512 · ~58 GB first download · 50 steps · slow on Mac/MPS</option><option value="stabilityai/stable-diffusion-xl-base-1.0">Balanced/current — SDXL base · smaller download · 40 steps</option><option value="__custom__">Custom model ID…</option></select><label>Custom image model ID (only if Custom selected)</label><input data-custom-image-model="more" type="text" value="" placeholder="owner/model-name"><p class="muted">First use downloads the selected model once; after that it runs locally/offline. Keep the computer awake during the download and image generation. Sample one cover/scene first before a full book.</p>
  <label>Image size</label><input id="moreImageSize" data-scope="more" data-option="image_size" type="number" value="1024" placeholder="" min="256" max="2048">
  <label>Image style</label><textarea id="moreImageStyle" data-scope="more" data-option="image_style" rows="4" placeholder="">authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark</textarea>
  <h3>Local LLM server</h3>
  <label>Local LLM backend</label><select id="moreLlmBackend" data-scope="more" data-option="llm_backend"><option value="ollama" selected>Ollama</option><option value="llamacpp">llama.cpp</option></select>
  <label>Local LLM URL (this computer only)</label><input id="moreLlmUrl" data-scope="more" data-option="llm_url" type="text" value="http://127.0.0.1:11434" placeholder="" >
  <label>LLM timeout (seconds)</label><input id="moreLlmTimeout" data-scope="more" data-option="llm_timeout" type="number" value="900" placeholder="" min="10" max="7200">
  <label>LLM retries</label><input id="moreLlmRetries" data-scope="more" data-option="llm_retries" type="number" value="3" placeholder="" min="0" max="10">
  <p class="muted">Model dropdowns list models installed in Ollama. With llama.cpp, choose/type the served model name in the main model dropdown if it is listed; the server must be running locally.</p>
  <h3>Resume behaviour</h3>
  <label class="check"><input id="moreRetryFailed" data-scope="more" data-option="retry_failed" type="checkbox" checked> Retry failed pages/verses/images</label>
  <label class="check"><input id="moreFreshRestart" data-scope="more" data-option="fresh_restart" type="checkbox"> Fresh restart on Resume — archive old checkpoints and redo everything</label>
  </details>
  <p class="muted">Already-processed pages and verses are reused from checkpoints, even if you switch the model here; only new or unfinished work uses the settings above. Changing OCR/model/image settings redoes only the affected checkpoints. The Word/PDF and chat are rebuilt for the combined page selection.</p>
   </details>
 </div>
</section>
<section class="view" id="view-log" data-view="log" hidden>
 <div class="panel" id="panel-log"><div class="card">
 <div class="loghead"><span class="big" id="logStatus">No book selected</span><span class="muted" id="logDetail"></span>
 <label class="check" style="margin:0 0 0 auto"><input type="checkbox" id="autoScroll" checked> Auto-scroll</label></div>
 <p class="helptext">Plain status above; detailed log below. You can leave this page — processing continues. Stop/Resume keeps finished work.</p>
 <div id="tokenUsageLog" style="margin:4px 0 10px;font-size:16px"></div>
 <div id="log" style="margin-top:12px">Waiting for a job…</div></div></div>
</section>
<section class="view" id="view-review" data-view="review" hidden>
 <div class="panel" id="panel-review"><div class="card"><div class="muted selectedJobLabel">No job selected</div><p class="muted">Edit any field, tick Reviewed, Save review, then Resume to rebuild Word/PDF with your edits. Draft checkpoints are not overwritten.</p>
  <input id="verseSearch" placeholder="Search verses/paragraphs, meanings, page… (type a flag e.g. placeholder)">
  <div class="row" style="margin-top:10px"><button type="button" class="secondary" id="bookSearchBtn">Search whole book</button><button type="button" class="secondary" id="glossaryBtn">Glossary</button><input id="noteAuthor" placeholder="Your name (for notes)" style="max-width:220px"></div>
  <div id="bookSearchResults" class="muted" style="margin-top:10px"></div>
  <div id="glossaryList" class="muted" style="margin-top:10px"></div>
  <div id="notesList" class="muted" style="margin-top:10px"></div>
  <div id="verses" class="muted" style="margin-top:10px">Verses appear after processing.</div></div></div>
</section>
<section class="view narrow" id="view-chat" data-view="chat" hidden>
 <div class="panel" id="panel-chat"><div class="card"><div class="muted selectedJobLabel" style="margin-bottom:10px">No job selected</div>
 <div id="chat"><div class="msg assistant">Process a PDF, webpage or YouTube video first. Then ask me about its verses/paragraphs, meanings, chapters, pages or timestamps. Answers use only the processed file and show sources.</div></div>
 <label>Your question</label>
 <textarea id="question" rows="3" placeholder="ఈ శ్లోకం తాత్పర్యం ఏమిటి? / What does chapter 3 verse 5 mean?"></textarea>
 <button id="ask" style="width:100%;margin-top:10px" disabled>Ask chatbot</button>
 <div id="chatStatus" class="muted" style="margin-top:8px"></div>
</div></div>
</section>
<section class="view" id="view-downloads" data-view="downloads" hidden>
 <div class="card"><div class="muted selectedJobLabel">No job selected</div><p class="muted" id="downloadsIntro" style="margin-top:6px">Downloads for the selected job appear here when available.</p>
 <div id="sizeCompare" class="summarybox" hidden></div>
 <div id="downloads" style="margin:12px 0"><span class="muted">No downloads yet — select or process a job.</span></div></div>
 <div class="card" id="epubAudioCard"><h2>EPUB &amp; audio narration</h2>
 <p class="muted">EPUB for phone/e-reader (cover, TOC, chapters, images, glossary). Audio is chapter-wise Telugu narration generated <b>locally only</b> (macOS Telugu voice or Piper if installed — never cloud).</p>
 <div class="row"><button type="button" id="makeEpub">Make EPUB</button><button type="button" class="secondary" id="genAudio">Generate audio</button><button type="button" class="secondary" id="stopAudio">Stop audio</button></div>
 <div id="audioList" class="muted" style="margin-top:10px">Select a processed book.</div></div>
 <div class="card" id="regenBhavamCard"><h2>Regenerate bhavam for this processed book</h2>
 <p class="muted">Bhavam is now the <b>detailed description</b> (aim 80–150 words, at least as long as vivaranam), not a short essence. Existing completed verses keep their old bhavam on ordinary Resume until you click here. Regenerating reuses OCR, correction, segmentation, pratipadartha, tatparyam, vivaranam and image checkpoints — <b>only bhavam is regenerated</b> — and Word/PDF are rebuilt. Previous bhavam/book are kept if generation fails. Watch progress in <b>Live Log</b>; Stop keeps completed verses and clicking Regenerate bhavam again resumes the remaining verses. Longer bhavam means more output tokens, so this takes longer per verse than the old short bhavam.</p>
 <label>Model for bhavam regeneration</label><select id="regenBhavamModel" data-model-role="model"></select>
 <label>Parallel workers</label><select id="regenBhavamWorkers"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>8</option></select>
 <div class="row" style="margin-top:12px"><button id="regenAllBhavam" disabled>Regenerate all bhavam</button>
 <button class="secondary" id="stopBhavam" disabled>Stop bhavam regeneration</button></div></div>
 <div class="card" id="regenImagesCard"><h2>Regenerate images for this processed book</h2>
 <p class="muted">Choose an image preset/model, style, frequency and size, then regenerate the cover + scene images. OCR, correction, segmentation and verse/paragraph text checkpoints are reused — <b>no text is regenerated</b> — and Word/PDF are rebuilt. New scene prompts use the Hindu-authenticity instructions for Sanskrit/Telugu scripture. If a new image fails, the previous image and book are kept. Watch progress in <b>Live Log</b>; Stop keeps completed images and clicking Regenerate images again resumes the remaining images.</p>
 <label>Image model preset</label><select id="regenImageModel" data-image-option="image_model"><option value="Tongyi-MAI/Z-Image-Turbo" selected>High quality (recommended) — Z-Image-Turbo · ~33 GB first download · 9 steps</option><option value="black-forest-labs/FLUX.2-klein-4B">Fast quality — FLUX.2-klein-4B · ~24 GB first download · 4 steps</option><option value="Qwen/Qwen-Image-2512">Best detail, very slow — Qwen-Image-2512 · ~58 GB first download · 50 steps · slow on Mac/MPS</option><option value="stabilityai/stable-diffusion-xl-base-1.0">Balanced/current — SDXL base · smaller download · 40 steps</option><option value="__custom__">Custom model ID…</option></select>
 <label>Custom image model ID (only if Custom selected)</label><input data-custom-image-model="regen" type="text" value="" placeholder="owner/model-name">
 <p class="muted">First use downloads the selected model once (sizes in the preset labels); after that it runs locally/offline. Keep the computer awake/plugged in. Test one cover/scene first if unsure.</p>
 <label>Image frequency</label><select id="regenImageFrequency" data-image-option="image_frequency"><option value="scene" selected>Scene images</option><option value="chapter">One per chapter</option><option value="verse">One per verse/paragraph</option><option value="section">One per section</option></select>
 <label>Scene image about every N verses/paragraphs</label><input id="regenImageEvery" data-image-option="image_every" type="number" value="12" min="1" max="100">
 <label>Image size</label><input id="regenImageSize" data-image-option="image_size" type="number" value="1024" min="256" max="2048">
 <label>Image style</label><textarea id="regenImageStyle" data-image-option="image_style" rows="4">authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark</textarea>
 <div class="row" style="margin-top:12px"><button id="regenAllImages" disabled>Regenerate all images</button>
 <button class="secondary" id="regenCoverImage" disabled>Regenerate cover only</button>
 <button class="secondary" id="stopImages2" disabled>Stop image regeneration</button></div>
 <h3>Existing images</h3><div id="imageList" class="muted">Select a processed job to list its cover/scene images.</div></div>
</section>

<section class="view" id="view-telemetry" data-view="telemetry" hidden>
 <div class="card">
  <h2>Telemetry — tokens by book</h2>
  <p class="muted">A separate page for token consumption from <b>web-data/telemetry.db</b>. Each book below is its own section with its translation tokens. No prompt or response text is stored; chat is separate.</p>
  <div id="telStatusLine" class="muted" aria-live="polite">Loading telemetry…</div>
  <div id="telCards" class="tel-cards"></div>
  <div id="telBookDetail"></div>
  <div class="tel-book-toolbar" role="search" aria-label="Find a book section">
   <label>Search books<input id="telBookSearch" type="search" placeholder="Search book title, status, source…"></label>
   <label>Sort book sections<select id="telBookSort"><option value="tokens" selected>Most translation tokens</option><option value="recent">Recently used</option><option value="name">Book name</option></select></label>
   <div class="tel-book-count" id="telBookCount"></div>
  </div>
  <div id="telBookSections" class="tel-book-sections" aria-label="Token consumption by book"></div>
  <details class="compact tel-advanced" id="telAdvancedFilters">
   <summary>Filters, refresh &amp; export</summary>
   <div class="tel-filters" aria-label="Telemetry filters" style="margin-top:14px">
    <label>Date range<select id="telRange"><option value="all" selected>All time</option><option value="today">Today</option><option value="7d">Last 7 days</option><option value="30d">Last 30 days</option><option value="custom">Custom dates</option></select></label>
    <label id="telFromWrap" hidden>From<input id="telFrom" type="date"></label>
    <label id="telToWrap" hidden>To<input id="telTo" type="date"></label>
    <label>Book<select id="telBook"><option value="">All books</option></select></label>
    <label>Model<select id="telModel"><option value="">All models</option></select></label>
    <label>Stage<select id="telStage"><option value="">All stages</option></select></label>
    <label>Category<select id="telCategory"><option value="translation" selected>Translation</option><option value="chat">Chat</option><option value="all">Translation + chat</option></select></label>
    <label>Status<select id="telStatus"><option value="">All statuses</option></select></label>
    <label>Search book / unit<input id="telSearch" type="search" placeholder="Book, verse 1.5, page…"></label>
    <label>Recent calls sort<select id="telSort"><option value="ts">Newest first</option><option value="total_tokens">Most total tokens</option><option value="prompt_tokens">Most prompt tokens</option><option value="output_tokens">Most output tokens</option><option value="duration_seconds">Longest duration</option></select></label>
    <label>Calls per page<select id="telPageSize"><option>10</option><option selected>25</option><option>50</option><option>100</option></select></label>
   </div>
   <div class="tel-actions">
    <button type="button" id="telRefresh">Refresh</button>
    <button type="button" class="secondary" id="telClear">Clear filters</button>
    <label class="check" style="margin:0"><input type="checkbox" id="telAutoRefresh" checked> Auto-refresh every 10s while a job runs</label>
    <span data-editor-only><a class="btn" id="telExportCsv" href="/api/telemetry/export.csv">Export filtered CSV</a>
    <a class="btn" id="telExportJson" href="/api/telemetry/export.json">Export filtered JSON</a></span>
    <span class="muted" data-viewer-only hidden>View-only access can see aggregates; export is editor/admin only.</span>
   </div>
  </details>
 </div>
 <details class="compact tel-detail-tables" id="telDetailTables">
  <summary>Library charts &amp; detailed tables</summary>
  <div class="tel-grid" style="margin-top:14px">
   <div class="card"><h2>Daily tokens</h2><div class="tel-legend"><span><i style="background:var(--blue)"></i>Prompt</span><span><i style="background:var(--gold)"></i>Output</span></div><div id="telDailyChart"></div></div>
   <div class="card"><h2>By model</h2><div id="telModelChart"></div></div>
   <div class="card"><h2>By stage</h2><div id="telStageChart"></div></div>
   <div class="card"><h2>Database</h2><div id="telDbInfo" class="muted"></div></div>
  </div>
  <div class="card"><h2>By book</h2><div id="telBooksTable"></div></div>
  <div class="card"><h2>By model &amp; stage</h2><div class="tel-grid"><div id="telModelsTable"></div><div id="telStagesTable"></div></div></div>
  <div class="card"><h2>Runs</h2><div id="telRunsTable"></div></div>
  <div class="card"><h2>Recent LLM calls</h2><div id="telCallsTable"></div>
   <div class="tel-pager"><button type="button" class="secondary" id="telPrev">← Previous</button><span id="telPageInfo" class="muted"></span><button type="button" class="secondary" id="telNext">Next →</button></div>
  </div>
 </details>
</section>
<section class="view" id="view-settings" data-view="settings" hidden>
 <div class="card"><h2>Telugu Book build</h2>
  <p class="muted">Build: <b id="appBuild">__APP_BUILD__</b>. The same build line is printed first in Live Log at every job start. If Settings or the log shows an older build, the new zip is not installed or the old server is still running — quit the launcher window, install the zip preserving <b>.venv</b>/<b>web-data</b>, relaunch <b>Start Telugu Book.command</b> (Mac) / <b>Start Telugu Book.bat</b> (Windows), hard-refresh.</p></div>
  <div class="settings-tabs" role="tablist" aria-label="Settings sections">
  <button type="button" class="secondary" data-settings-tab="health" aria-selected="true">Health diagnostics</button>
  <button type="button" class="secondary" data-settings-tab="backup" aria-selected="false">Backup &amp; Restore</button>
  <button type="button" class="secondary" data-settings-tab="storage" aria-selected="false">Storage cleanup</button>
  <button type="button" class="secondary" data-settings-tab="models" aria-selected="false">Model manager</button>
  <button type="button" class="secondary" data-settings-tab="telemetry" aria-selected="false">Token telemetry</button>
  <button type="button" class="secondary" data-settings-tab="presets" aria-selected="false">Presets &amp; templates</button>
  <button type="button" class="secondary" data-settings-tab="appearance" aria-selected="false">Appearance &amp; notifications</button>
  <button type="button" class="secondary" data-settings-tab="version" aria-selected="false">Version &amp; updates</button>
 </div>
 <div class="card" data-settings-panel="health"><h2>Health diagnostics</h2>
  <p class="muted">One click checks this computer's local setup (build, tools, models, storage) and shows fix guidance. Nothing is sent to the cloud.</p>
  <button type="button" id="runDiagnostics">Run diagnostics</button>
  <div id="diagnosticsResult" class="muted" style="margin-top:12px" aria-live="polite">Not run yet. Existing <b>Setup status</b> below still installs YouTube/Telugu OCR tools on this computer.</div>
 </div>
 <div class="card" data-settings-panel="backup" hidden><h2>Backup &amp; Restore</h2>
  <p class="muted" data-editor-only>Download a ZIP backup of books, checkpoints and settings, or restore one. Restore replaces current data — stop any running book first. Editor/admin only.</p>
  <p class="muted" data-viewer-only hidden>View-only access cannot download or restore backups. Ask for the editor code on this computer.</p>
  <div data-editor-only>
   <p><a class="btn" href="/api/backup" id="backupDownload">Download backup ZIP</a></p>
   <label for="restoreFile">Restore from backup ZIP</label>
   <input id="restoreFile" type="file" accept=".zip,application/zip">
   <p><button type="button" class="secondary" id="restoreBackup">Restore backup</button></p>
   <div id="restoreResult" class="muted" aria-live="polite"></div>
  </div>
 </div>
 <div class="card" data-settings-panel="storage" hidden><h2>Storage cleanup manager</h2>
  <div id="storageSummary" class="muted">Loading storage…</div>
  <div id="cleanupCandidates" class="muted" style="margin-top:10px">Loading cleanup candidates…</div>
  <p data-editor-only><button type="button" class="secondary" id="runCleanup">Clean selected</button>
  <button type="button" class="secondary" id="refreshStorage">Refresh</button></p>
  <div id="cleanupResult" class="muted" aria-live="polite"></div>
 </div>
 <div class="card" data-settings-panel="models" hidden><h2>Model manager</h2>
  <p class="muted">Models installed in local Ollama on this computer, with sizes and the default used for new books. The New Book dropdowns still list only installed models.</p>
  <div id="modelManagerList" class="muted">Loading models…</div>
  <div data-editor-only>
   <label for="modelTestSelect">Test a model (tiny local request)</label>
   <select id="modelTestSelect"></select>
   <p><button type="button" class="secondary" id="testModel">Test model</button></p>
   <div id="modelTestResult" class="muted" aria-live="polite"></div>
  </div>
 </div>
 <div class="card" data-settings-panel="telemetry" hidden><h2>Token telemetry</h2>
  <p class="muted">Actual local-LLM tokens stored in the local telemetry DB (<b>web-data/telemetry.db</b>). No prompt or response text is stored. Per-book totals also show on My Books cards and Progress; chat tokens are separate.</p>
  <div id="telemetrySummary" class="muted" aria-live="polite">Loading token telemetry…</div>
  <p><button type="button" onclick="showView('telemetry')">Open Telemetry Viewer</button></p>
  <p data-editor-only><a class="btn" href="/api/telemetry/export.csv">Export CSV</a>
  <a class="btn" href="/api/telemetry/export.json">Export JSON</a>
  <button type="button" class="secondary" id="refreshTelemetry">Refresh</button></p>
  <p class="muted" data-viewer-only hidden>View-only access can see totals but cannot export telemetry. Ask for the editor code on this computer.</p>
 </div>
 <div class="card" data-settings-panel="presets" hidden><h2>Presets &amp; templates</h2>
  <p class="muted">Save the current New Book or Scanned PDF settings as a named preset and re-apply them later. Your last-used settings are also remembered on this device automatically.</p>
  <div id="presetList" class="muted">Loading presets…</div>
  <div data-editor-only>
   <label for="presetName">Preset name</label><input id="presetName" placeholder="e.g. Sanskrit sample, Telugu scan balanced">
   <label for="presetKind">Save settings from</label>
   <select id="presetKind"><option value="new">New Book</option><option value="scanned">Scanned PDF → Text PDF</option></select>
   <p><button type="button" class="secondary" id="savePreset">Save current settings as preset</button></p>
  </div>
  <div id="presetResult" class="muted" aria-live="polite"></div>
 </div>
 <div class="card" data-settings-panel="appearance" hidden><h2>Appearance, accessibility &amp; notifications</h2>
  <label for="appearanceTheme">Theme</label>
  <select id="appearanceTheme"><option value="light">Light</option><option value="dark">Dark mode</option><option value="system">Follow system</option></select>
  <label for="appearanceFont">Font size</label>
  <select id="appearanceFont"><option value="normal">Normal</option><option value="large">Large</option><option value="xlarge">Extra large</option></select>
  <label class="check"><input id="appearanceContrast" type="checkbox"> Higher contrast</label>
  <p class="helptext">Saved on this device only (localStorage). Keyboard focus stays visible; layout adapts on phones.</p>
  <h3>Browser notifications</h3>
  <p class="muted">Get a browser notification when a book finishes or fails, in addition to the in-app toast.</p>
  <button type="button" class="secondary" id="enableNotifications">Enable completion notifications</button>
  <span id="notificationStatus" class="muted" aria-live="polite"></span>
 </div>
 <div class="card" data-settings-panel="version" hidden><h2>Version &amp; local update check</h2>
  <p class="muted">Installed build: <b>__APP_BUILD__</b>. This app is fully local, so there is no cloud update check — updates arrive as a zip you install on this computer.</p>
  <button type="button" class="secondary" id="checkBuild">Check installed build</button>
  <div id="buildCheckResult" class="muted" style="margin-top:10px" aria-live="polite"></div>
  <p class="muted">To update: quit the launcher, install everything in the new zip <b>including the src folder</b> while preserving <b>.venv</b> and <b>web-data</b>, relaunch, hard-refresh this page, and confirm the new build above and in the first Live Log line.</p>
 </div>
<div class="card"><h2>Defaults for new books</h2>
  <p class="muted">Local model <b>gemma4:31b</b> (if installed) · Correction model <b>qwen3:32b-q4_K_M</b> (if installed) · Parallel workers <b>4</b> · Quality model None · Vision model None · Review model Same as main · Image model High quality Z-Image-Turbo for new books (existing jobs keep their stored image model until changed). Every option can be changed per book in New Book → Advanced options, and per job in Books / Jobs → Resume settings.</p></div>
 <details class="compact" id="healthDetails"><summary>Setup status</summary><div id="health" class="muted">Checking…</div>
 <button class="secondary" id="refreshHealth" style="margin-top:10px">Recheck</button>
 <div class="installbox" id="youtubeInstallBox">
  <h3>YouTube tools</h3>
  <p class="muted" style="margin:0">One click installs <b>yt-dlp</b> and <b>local Whisper</b> into this app’s environment and <b>ffmpeg</b> through Homebrew (Mac) / winget (Windows) when available. First install downloads packages and can take several minutes; keep the computer awake. This button works only on this computer — family/editor/viewer access cannot install tools. After success, go to <b>My Books</b> and <b>Resume</b> the same failed YouTube job.</p>
  <div class="installprogress"><div class="bar"><i id="youtubeInstallProgress" style="width:0%"></i></div><span id="youtubeInstallPercent">0%</span></div>
  <div id="youtubeInstallStatus" class="muted" role="status">Checking YouTube tools…</div>
  <button id="installYoutubeTools" style="margin-top:12px" disabled>Install YouTube tools</button>
  <pre id="youtubeInstallLog" aria-label="YouTube tools install log" hidden></pre>
 </div>
 <div class="installbox" id="teluguOcrInstallBox">
  <h3>Telugu OCR</h3>
  <p class="muted" style="margin:0">For the <b>Scanned PDF → Text PDF</b> menu: one click installs <b>Tesseract</b> and the <b>Telugu (tel)</b> language pack (<b>tesseract-lang</b>) through Homebrew (Mac) / winget (Windows). This button works only on this computer — family/editor/viewer access cannot install tools. After success, go to <b>My Books</b> and <b>Resume</b> the same job.</p>
  <div class="installprogress"><div class="bar"><i id="teluguOcrInstallProgress" style="width:0%"></i></div><span id="teluguOcrInstallPercent">0%</span></div>
  <div id="teluguOcrInstallStatus" class="muted" role="status">Checking Telugu OCR…</div>
  <button id="installTeluguOcr" style="margin-top:12px" disabled>Install Telugu OCR</button>
  <pre id="teluguOcrInstallLog" aria-label="Telugu OCR install log" hidden></pre>
 </div>
 <div class="installbox" id="suryaInstallBox">
  <h3>Surya OCR</h3>
  <p class="muted" style="margin:0">One click installs <b>llama.cpp</b> automatically (Windows: official release download, no manual step; Mac: Homebrew), <b>surya-ocr</b> into this app .venv, downloads the <b>~1.4 GB</b> Surya model and verifies it. Several minutes; keep the computer awake/online. Localhost/admin only. After verified, Scanned PDF sample gate compares Surya vs Vision vs Tesseract.</p>
  <div class="installprogress"><div class="bar"><i id="suryaInstallProgress" style="width:0%"></i></div><span id="suryaInstallPercent">0%</span></div>
  <div id="suryaInstallStatus" class="muted" role="status">Checking Surya OCR…</div>
  <button id="installSuryaOcr" style="margin-top:12px">Install Surya OCR</button>
  <pre id="suryaInstallLog" aria-label="Surya OCR install log" hidden></pre>
 </div></details>
 <details class="compact" id="accessCard" hidden><summary>Access from other devices</summary>
 <div id="accessInfo" class="muted">Checking…</div>
 <button class="secondary" id="regenCode" style="margin-top:10px">Regenerate editor code (full control)</button>
 <button class="secondary" id="regenViewerCode" style="margin-top:10px">Generate view-only code</button>
 <p class="muted"><b>Family roles:</b> editor code = full control. View-only code = browse, download, search and chat only — cannot start/stop/delete/regenerate/edit. This computer is always admin. Codes are shown only here on this computer, once when generated.</p>
 <div id="roleCodeOut" class="muted"></div>
 <p class="muted"><b>Private access only:</b> do not port-forward or use Tailscale Funnel. Anyone with the editor code has full job control; view-only code cannot change anything. Tailscale sharing can reach other services on this computer unless Tailscale access controls restrict family to this computer on TCP 8765. If the firewall asks about incoming connections, click Allow.</p></details>
</section>
<section class="view" id="view-help" data-view="help" hidden>
 <div class="card"><h2>Getting started</h2>
  <label for="helpSearch">Search help</label><input id="helpSearch" type="search" placeholder="e.g. scanned, resume, backup, keyboard">
  <h3>Onboarding checklist</h3>
  <div class="checklist" id="onboardingChecklist">
   <label><input type="checkbox" data-onboard="setup"> Check Setup status in Settings</label>
   <label><input type="checkbox" data-onboard="sample"> Run a small body sample (tick Sample, Pre-check auto-fills Pages e.g. 5-9) and approve quality</label>
   <label><input type="checkbox" data-onboard="book"> Make your first full book or scanned conversion</label>
   <label><input type="checkbox" data-onboard="library"> Organise it in Tools → Library (favourite, tags, collection)</label>
   <label><input type="checkbox" data-onboard="backup"> Download a backup ZIP from Settings</label>
   <label><input type="checkbox" data-onboard="family"> Share family access privately (Tailscale + role code)</label>
  </div>
  <h3>Keyboard shortcuts</h3>
  <p class="muted"><b>?</b> shortcuts help · <b>/</b> Library search · <b>g</b> then <b>d</b> Home, <b>l</b> Library (Tools), <b>n</b> Telugu Book, <b>s</b> Text PDF only, <b>j</b> My Books, <b>h</b> Help · <b>Esc</b> close dialog.</p>
  <h3>Library, presets, backup</h3>
  <p class="muted">Library lists all books/scanned/website/YouTube jobs with search and filters; duplicates are badged. Presets in Settings save/re-apply New Book or Scanned settings; last settings are remembered on this device. Backup/Restore, cleanup, bulk delete, preset saving and model testing need the editor code (view-only cannot change anything); this computer is admin.</p>
 </div>
 <div class="card"><h2>Make a Telugu book</h2><ol class="helpsteps">
  <li>Open <b>Create → Telugu Book</b> and select a PDF file, paste a PDF / archive.org URL, paste a <b>Website URL</b> (public article page), or paste a <b>YouTube URL</b> (video/playlist; audio is transcribed locally, then translated paragraph-wise into Telugu).</li>
  <li>For a scanned Telugu PDF you only want as text: <b>Create → Text PDF only</b> menu (separate from Telugu Book), choose the PDF file or link, Sample first, Start conversion. The fresh typed PDF (clean typed pages, original layout + preserved images) is the main download and the searchable PDF (original scanned look, smaller) is secondary; TXT is on by default and Word/EPUB/plain-text PDF/page images are optional checkboxes (plain-text PDF is reflowed text, not same look). If the Telugu (tel) OCR pack is missing, use <b>Settings &amp; Access → Setup status → Install Telugu OCR</b> on this computer, then Resume the same job.</li>
  <li>Choose <b>Source language</b>: Sanskrit (Devanagari verses with pratipadartha, tatparyam, vivaranam), Telugu (Telugu-script Sanskrit verses with the same fields, original shown once), Hindi or English (paragraph-wise Telugu translation), or Auto for a website/YouTube. For YouTube every language is paragraph-wise Telugu (Telugu stays Telugu, cleaned).</li>
  <li>For a first test, tick <b>Sample</b>, leave Pages blank and click <b>Pre-check</b> — Pages auto-fills with a 5-page body sample (e.g. 5-9, skipping cover/front matter); verify it, then Process. Or enter explicit body Pages. Blank Pages without Sample means the full book. Website: first 12 paragraphs; YouTube: first minutes.</li>
  <li>YouTube setup: <b>Settings &amp; Access → Setup status → Install YouTube tools</b> (on this computer only) installs yt-dlp, ffmpeg and the local Whisper engine in one click — no command prompt. Watch the install log there; after success, <b>My Books → Resume</b> the same YouTube job. The transcription model downloads once on first use (size shown in New Book → YouTube URL).</li>
  <li>Check model and workers, then click <b>Process</b>.</li>
  <li>Watch progress in <b>Live Log</b>. Select any job in <b>Books / Jobs</b> to see its progress, resume it, or process more pages in the same job.</li>
  <li>Fix any verse/paragraph in <b>Review</b>, save, then Resume in Books / Jobs to rebuild Word/PDF.</li>
  <li>Get the finished PDF/Word from <b>Downloads</b>, and ask questions about the processed file in <b>Chat</b>.</li>
  <li>To make bhavam detailed in an already processed book, select the job, open <b>Downloads → Regenerate bhavam</b>, choose model/workers, then <b>Regenerate all bhavam</b> (or one verse in Review). Other fields/images are reused and Word/PDF are rebuilt.</li>
  <li>To redo pictures only, select the processed job, open <b>Downloads → Regenerate images</b>, choose the image preset/style/frequency/size, then <b>Regenerate all images</b> (or cover only / one scene image). Text checkpoints are reused and Word/PDF are rebuilt.</li></ol></div>
 <div class="card"><h2>Monitor from phone or another device</h2>
  <p class="muted">Open <b>Settings &amp; Access</b> on this computer. For the same Wi-Fi, share the Same Wi-Fi address. For family in another location, install/sign in to Tailscale on this computer and each family device, invite family users or share only this computer in Tailscale admin, then share the Family over internet (Tailscale) address. Keep the computer awake/plugged in and Start Telugu Book running; family opens the Tailscale URL and enters the access code. Do not port-forward or use Funnel. If the computer sleeps, the page is unreachable until it wakes.</p></div>
 <div class="card"><h2>Good to know</h2><p class="muted">Processing is fully local; meanings are machine drafts. Already-processed pages/verses are reused from checkpoints on Resume. Sample a few pages and approve quality before a full book.</p></div>
</section>
</main>
<footer class="muted" style="padding:12px 20px;font-size:12px">Telugu Book build __APP_BUILD__ · fully local processing</footer>
</div>
<nav class="bottomnav" aria-label="Quick menu">
<button type="button" data-go="dashboard"><span class="bicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg></span>Home</button>
<button type="button" data-go="jobs"><span class="bicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V4a2 2 0 0 0-2-2H6.5A2.5 2.5 0 0 0 4 4.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></svg></span>My Books</button>
<button type="button" id="bottomCreate"><span class="bicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/></svg></span>Create</button>
<button type="button" data-go="chat"><span class="bicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 11.5a8.5 8.5 0 0 1-12.4 7.5L3 21l2-5.6A8.5 8.5 0 1 1 21 11.5z"/></svg></span>Chat</button>
<button type="button" id="bottomMore"><span class="bicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg></span>More</button>
</nav>
</div>
<div id="createSheet" class="modal-backdrop" hidden role="dialog" aria-modal="true" aria-labelledby="createSheetTitle">
 <div class="modal createsheet"><h2 id="createSheetTitle">What do you want to create?</h2>
  <div class="bigchoices">
   <button type="button" class="bigchoice" data-go="new">
    <span class="bctitle">1. Telugu Book</span>
    <span class="bcdesc">Full Telugu book with meanings and images.</span>
    <span class="bcspeed">Slow — large books can take days</span></button>
   <button type="button" class="bigchoice fast" data-go="scanned">
    <span class="bctitle">2. Scanned PDF → Text PDF only</span>
    <span class="bcdesc">Searchable text PDF only. No translation, no meanings, no images.</span>
    <span class="bcspeed">Fast — minutes to about an hour</span></button>
   <button type="button" class="bigchoice" data-go="video">
   <span class="bctitle">3. Real Video from Telugu script</span>
   <span class="bcdesc">Telugu Word (.docx) script → photorealistic real-motion AI video. Not cartoon.</span>
   <span class="bcspeed">You choose the video length</span></button>
  </div>
  <button type="button" class="secondary" id="createCancel">Cancel</button>
 </div>
</div>
<div id="shortcutModal" class="modal-backdrop" hidden role="dialog" aria-modal="true" aria-labelledby="shortcutTitle">
 <div class="modal"><h2 id="shortcutTitle">Keyboard shortcuts</h2>
  <p><kbd>?</kbd> this help &nbsp; <kbd>/</kbd> Library search &nbsp; <kbd>Esc</kbd> close</p>
  <p><kbd>g</kbd> then <kbd>d</kbd> Home · <kbd>l</kbd> Library (Tools) · <kbd>n</kbd> Telugu Book · <kbd>s</kbd> Text PDF only · <kbd>j</kbd> My Books · <kbd>h</kbd> Help</p>
  <button type="button" id="shortcutClose">Close</button>
 </div>
</div>
<div id="toast" role="status" aria-live="polite"></div>
<script>
const $=id=>document.getElementById(id);
const VIEWS=['dashboard','library','productivity','studio','new','scanned','video','jobs','log','review','chat','telemetry','downloads','settings','help'];
const VIEW_TITLES={dashboard:'Home',library:'Library',productivity:'Productivity',studio:'Book Studio',new:'New Telugu Book',scanned:'Text PDF only',video:'Real Video',jobs:'My Books',log:'Progress',review:'Review',chat:'Chat',telemetry:'Telemetry',downloads:'Downloads',settings:'Settings & Access',help:'Help'};
const VIEW_SUBS={dashboard:'Telugu Book · Text PDF only · Real Video — all options in one place',library:'All books, scanned PDFs, websites and YouTube jobs — search, tags, collections, duplicates',productivity:'Read, search all books, quality queue, flashcards, inbox and overnight queue',studio:'Book creation & processing: preflight, segmentation, OCR, models, design, print',new:'Select a PDF, webpage or YouTube video, choose language and settings, then Process',scanned:'Scanned PDF → searchable text PDF. Plain OCR only, no translation.',video:'Telugu Word script → photorealistic real-motion AI video (not cartoon)',jobs:'Your books and jobs — tap one to see what to do next',log:'What is happening now, in plain language',review:'Check and edit processed verses / paragraphs',chat:'Chat with the processed file; answers show sources',telemetry:'Each book section with its translation tokens — separate Telemetry page',downloads:'Telugu PDF, Word and source files for the selected job',settings:'Setup health, other-device access and new-book defaults',help:'Everything is done in this Web UI — no command prompt'};
const TOOLS_VIEWS=['library','productivity','studio','downloads'];
function showView(name){if(!VIEWS.includes(name))name='dashboard';
document.querySelectorAll('.view').forEach(v=>v.hidden=v.dataset.view!==name);
document.querySelectorAll('[data-nav]').forEach(b=>b.classList.toggle('active',b.dataset.nav===name));document.querySelectorAll('.bottomnav [data-go]').forEach(b=>b.classList.toggle('active',b.dataset.go===name));$('bottomCreate').classList.toggle('active',name==='new'||name==='scanned'||name==='video');if(TOOLS_VIEWS.includes(name))setToolsOpen(true);$('toolsToggle').classList.toggle('active',TOOLS_VIEWS.includes(name));const activeNav=document.querySelector('.menu [data-nav="'+name+'"]');if(activeNav&&activeNav.scrollIntoView)activeNav.scrollIntoView({block:'nearest'});
$('pageTitle').textContent=VIEW_TITLES[name];$('pageSub').textContent=VIEW_SUBS[name]||'';document.body.classList.remove('nav-open');
if(location.hash!=='#'+name)history.pushState(null,'','#'+name);
if(name==='log'&&$('autoScroll').checked)$('log').scrollTop=$('log').scrollHeight;window.scrollTo(0,0);if(name==='library'&&window.loadLibrary)loadLibrary();if(name==='productivity'&&window.loadProductivity)loadProductivity();if(name==='studio'&&window.loadStudio)loadStudio();if(name==='telemetry'&&window.loadTelemetryViewer)loadTelemetryViewer();if(name==='settings'&&window.loadSettingsEnhancements)loadSettingsEnhancements();if(name==='dashboard'&&window.loadDashboardEnhancements)loadDashboardEnhancements()}
document.querySelectorAll('[data-nav]').forEach(b=>b.onclick=()=>showView(b.dataset.nav));
document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>{closeCreateSheet();showView(b.dataset.go)});
function setToolsOpen(open){$('toolsNav').hidden=!open;$('toolsToggle').setAttribute('aria-expanded',open?'true':'false')}
$('toolsToggle').onclick=()=>setToolsOpen($('toolsNav').hidden);
function openCreateSheet(){$('createSheet').hidden=false}
function closeCreateSheet(){$('createSheet').hidden=true}
$('topCreate').onclick=openCreateSheet;$('bottomCreate').onclick=openCreateSheet;
$('createCancel').onclick=closeCreateSheet;
$('createSheet').addEventListener('click',e=>{if(e.target.id==='createSheet')closeCreateSheet()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeCreateSheet()});
$('bottomMore').onclick=()=>document.body.classList.add('nav-open');
window.addEventListener('hashchange',()=>showView(location.hash.slice(1)||'dashboard'));
$('menuToggle').onclick=()=>{if(window.innerWidth<=900)document.body.classList.toggle('nav-open');else document.body.classList.toggle('nav-collapsed')};
$('scrim').onclick=()=>document.body.classList.remove('nav-open');
function toast(msg){const t=$('toast');t.textContent=msg;t.classList.add('show');clearTimeout(t._h);t._h=setTimeout(()=>t.classList.remove('show'),3400)}
function plainStatus(j){if(!j)return'No book selected';const p=Math.round(j.progress||0);
if(j.status==='queued')return `Waiting to start — ${p}% done so far`;
if(['running','downloading'].includes(j.status))return `Working… ${p}% — ${j.stage_label||j.stage||'processing'}`;
if(j.status==='done')return (j.options||{}).conversion_mode==='telugu-text'?((j.file_sizes||{}).searchable_stale?'Finished — Resume to regenerate the smaller searchable PDF':'Finished ✓ — searchable PDF is ready below'):'Finished ✓ — your Telugu book is ready';
if(j.status==='interrupted')return `Stopped at ${p}% — tap Resume to continue`;
if(['failed','error'].includes(j.status))return 'Something went wrong — see the message below, then Resume';
return `${j.status} · ${p}%`}
function nextStepText(j){if(!j)return'Tap <b>Start a New Book</b> above, or pick a book below.';
if(['running','queued','downloading'].includes(j.status))return'<b>What next:</b> wait, or watch Progress. Keep this computer awake and plugged in.';
if(j.status==='done')return (j.options||{}).conversion_mode==='telugu-text'?(((j.file_sizes||{}).typed_stale||(j.file_sizes||{}).searchable_stale)?'<b>What next:</b> tap Resume to regenerate the fresh typed PDF; the old file is hidden.':'<b>What next:</b> download the fresh typed PDF (clean typed pages, original layout + images).'):'<b>What next:</b> download the Telugu PDF, chat about the book, or regenerate images / detailed bhavam.';
if(j.status==='interrupted')return'<b>What next:</b> tap Resume — finished pages and verses are kept, only unfinished work continues.';
if(['failed','error'].includes(j.status))return'<b>What next:</b> read the error in Progress, fix it if needed, then Resume. Finished work is kept.';
return'<b>What next:</b> open My Books and tap Resume.'}
function badge(st){const k=['queued','running','downloading','done','failed','error','interrupted'].includes(st)?st:'idle';return `<span class="badge ${k}">${esc(st||'idle')}</span>`}

function jobKindLabel(j){return (j.options||{}).conversion_mode==='telugu-text'?'Scanned PDF → Text PDF only':j.source_type==='youtube'?'YouTube → Telugu book':j.source_type==='website'?'Webpage → Telugu book':'Telugu Book'}
function runningJob(){return jobs.find(j=>['running','downloading'].includes(j.status))}
function waitingText(j){if(!j||j.status!=='queued')return'';const run=runningJob();
if(run&&run.id!==j.id)return `Waiting: “${j.title}” starts after “${run.title}” stops or finishes. Only one job runs at a time.`;
return `Waiting: “${j.title}” is next in the queue and starts automatically.`}
function currentJobSentence(j){if(!j)return'No job yet. Choose 1, 2 or 3 above to start.';const p=Math.round(j.progress||0);const kind=jobKindLabel(j);
if(['running','downloading'].includes(j.status))return `${kind}: “${j.title}” is running — ${j.stage_label||'working'}, ${p}% done.`;
if(j.status==='queued')return `${kind}: “${j.title}” is waiting to start (${p}% done so far).`;
if(j.status==='done')return `${kind}: “${j.title}” is finished ✓.`;
if(j.status==='interrupted')return `${kind}: “${j.title}” is stopped at ${p}%. Finished work is saved.`;
if(['failed','error'].includes(j.status))return `${kind}: “${j.title}” stopped with an error at ${p}%. Finished work is saved.`;
return `${kind}: “${j.title}” — ${j.status}, ${p}%.`}
function whatNextText(j){if(!j)return'';
if(['running','downloading'].includes(j.status))return'What happens next: it keeps working until it finishes. Keep this computer awake and plugged in. Press Stop if you want the waiting job to run instead — finished work is saved.';
if(j.status==='queued')return'What happens next: it starts by itself when the running job stops or finishes. Nothing to press.';
if(j.status==='done')return'What happens next: download the PDF below.';
if(j.status==='interrupted')return'What happens next: press Resume to continue from where it stopped.';
if(['failed','error'].includes(j.status))return'What happens next: press Resume to retry; finished work is kept. Details are under Details.';
return''}
function primaryActionHtml(j){if(!j)return'';
const scanned=(j.options||{}).conversion_mode==='telugu-text';
const pdf=scanned?(j.downloads||[]).find(d=>/-searchable-scan\.pdf$/i.test(d.name)):(j.downloads||[]).find(d=>/\.pdf$/i.test(d.name));
if(['running','downloading'].includes(j.status))return `<button type="button" onclick="stopJobById('${j.id}')">Stop</button>`;
if(j.status==='queued')return `<button type="button" class="secondary" onclick="stopJobById('${j.id}')">Cancel waiting job</button>`;
if(j.status==='done'&&pdf)return `<a class="btn" href="/api/jobs/${j.id}/download/${encodeURIComponent(pdf.name)}">↓ Download PDF</a>`;
if(j.status==='done')return `<button type="button" onclick="selectJob('${j.id}');showView('downloads')">↓ Download</button>`;
return `<button type="button" onclick="selectJob('${j.id}');showView('jobs')">Resume</button>`}
window.stopJobById=async id=>{const r=await fetch(`/api/jobs/${id}/stop`,{method:'POST'});const d=await r.json();if(!r.ok){alert(d.error);return}toast('Stopping — finished work is saved');await loadJobs(id)};
function fmtTokens(n){return Number(n||0).toLocaleString('en-US')}
function tokenUsageHtml(j,detail){const u=j.token_usage||{};const scanned=(j.options||{}).conversion_mode==='telugu-text';
const label=scanned?'LLM tokens (OCR correction only)':'Translation tokens';
if(!u.recorded){if(['queued','running','downloading'].includes(j.status))return `<div class="jobtokens"><b>${label}: 0</b> <span class="muted">— counting starts when it runs</span></div>`;
return `<div class="jobtokens"><b>${label}: Not recorded</b> <button type="button" class="tel-link" onclick="event.stopPropagation();openTelemetryForBook('${j.id}')">View telemetry</button> <span class="muted">— processed before token tracking; new work from this build is counted</span></div>`}
const t=u.translation||{};let h=`<div class="jobtokens"><b>${label}: ${fmtTokens(t.total_tokens)}</b> <button type="button" class="tel-link" onclick="event.stopPropagation();openTelemetryForBook('${j.id}')">View telemetry</button>`;
if(!u.history_complete)h+=' <span class="muted">(since tracking started; earlier work not recorded)</span>';
if(detail){h+=`<div class="muted" style="font-size:13px">Prompt ${fmtTokens(t.prompt_tokens)} · Output ${fmtTokens(t.output_tokens)} · ${fmtTokens(t.calls)} LLM calls`;
const models=Object.entries(t.by_model||{});if(models.length)h+='<br>By model: '+models.map(([m,v])=>esc(m)+' '+fmtTokens(v.total_tokens)).join(' · ');
const stages=Object.entries(t.by_stage||{});if(stages.length)h+='<br>By stage: '+stages.map(([m,v])=>esc(m.replaceAll('_',' '))+' '+fmtTokens(v.total_tokens)).join(' · ');
const c=u.chat||{};if(c.total_tokens)h+=`<br>Chat tokens (separate, not in translation total): ${fmtTokens(c.total_tokens)} · ${fmtTokens(c.calls)} calls`;
h+='</div>'}
return h+'</div>'}
function jobCard(j,go){const p=Math.round(j.progress||0);
const scanned=(j.options||{}).conversion_mode==='telugu-text';
const wait=waitingText(j);
const menu=`<details class="jobmenu" onclick="event.stopPropagation()"><summary>More…</summary><div class="menulinks">
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('downloads')">Downloads</button>
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('chat')">Chat</button>
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('log')">Progress / log</button>
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('review')">Review</button>${scanned?'':`<button type="button" class="secondary" onclick="event.stopPropagation();convertTextPdf('${j.id}')">⚡ Convert source to Text PDF only (fast)</button>`}</div></details>`;
return `<div class="job ${j.id===selected?'selected':''}" onclick="selectJob('${j.id}')${go?';showView(\'jobs\')':''}">
<div class="jobtitle" title="${esc(j.title)}">${esc(j.title)}</div>
<div class="jobstatus">${esc(currentJobSentence(j))}</div>
${tokenUsageHtml(j,false)}
${j.front_matter_sample?`<div class="jobstatus" style="color:#7a1f1f">⚠ Selected pages ${esc(j.front_matter_sample.selected_pages)} — front matter, not a body sample. <button type="button" onclick="event.stopPropagation();processBodySample('${j.id}','${esc(j.front_matter_sample.suggested_body_pages)}')">Process body sample ${esc(j.front_matter_sample.suggested_body_pages)}</button></div>`:''}
${wait?`<div class="jobstatus">${esc(wait)}</div>`:''}
<div class="jobbar"><div class="minibar"><i style="width:${p}%"></i></div><span class="jobpct">${p}%</span></div>
<div class="jobactions">${primaryActionHtml(j)}${menu}</div></div>`}
function renderDashboard(){$('dashTotal').textContent=jobs.length;
const sum=k=>jobs.reduce((a,j)=>a+((j.report||{})[k]||0),0);
$('dashUnits').textContent=sum('verses_found');
$('dashFailed').textContent=sum('failed_verses')+sum('quality_flagged_verses');
$('dashImages').textContent=sum('images_generated_or_reused');
const cur=runningJob()||jobs.find(j=>j.status==='queued')||jobs.find(j=>j.id===selected)||jobs[0];
$('dashSelected').textContent=currentJobSentence(cur);
$('dashNext').textContent=whatNextText(cur);
const wait=cur?waitingText(cur):'';
const queued=jobs.filter(j=>j.status==='queued'&&(!cur||j.id!==cur.id));
const waitAll=[wait,...queued.map(q=>waitingText(q))].filter(Boolean).join(' ');
$('dashWaiting').hidden=!waitAll;$('dashWaiting').textContent=waitAll;
const dp=cur?Math.round(cur.progress||0):0;
$('dashProgressFill').style.width=dp+'%';$('dashProgressText').textContent=dp+'%';
$('dashActions').innerHTML=primaryActionHtml(cur);
$('dashJobs').innerHTML=jobs.length?jobs.slice(0,5).map(j=>jobCard(j,true)).join(''):'<div class="empty">No jobs yet. Choose 1 or 2 above.</div>'}
let mode='local',selected=null,jobs=[],stages=[],events=null,verses=[],imagesList=[],moreModelJob=null,imagePanelJob=null,jobFilter='all',jobQuery='';
let scannedQuery='',scannedFilter='all',scannedSort='recent';
let canInstallYoutubeTools=false,youtubeToolsReady=false,youtubeInstallTimer=null;
let canInstallTeluguOcr=false,teluguOcrReady=false,teluguOcrInstallTimer=null;
let canInstallSurya=false,suryaReady=false,suryaInstallTimer=null;
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function fmtSize(n){return n>1e6?(n/1e6).toFixed(1)+' MB':Math.round(n/1024)+' KB'}
const DEFAULT_OPTIONS={title:'',subtitle:'',source_note:'',introduction:'',pages:'',sample:false,sample_reason:'',max_verses:'',output_name:'telugu-book',source_language:'sanskrit',conversion_mode:'book',scanned_pdf_quality:'balanced',scanned_ocr_language:'telugu',scanned_source_kind:'printed',scanned_outputs:'searchable,typed_pdf,txt',model:'',correction_model:'',review_model:'',vision_model:'',quality_model:'',workers:'4',images:true,image_frequency:'scene',image_every:'12',image_model:'Tongyi-MAI/Z-Image-Turbo',image_size:'1024',image_style:'authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark',ocr:true,force_ocr:false,ocr_langs:'',archive_ocr_mode:'auto',ocr_correction:true,preprocess:true,split_spreads:'auto',dpi:'300',ocr_only:false,quality_review:true,generation_mode:'single',review_mode:'flagged',think:false,summary_min_words:'',show_devanagari:true,llm_backend:'ollama',llm_url:'http://127.0.0.1:11434',llm_timeout:'900',llm_retries:'3',telugu_font:'Noto Serif Telugu',devanagari_font:'Noto Serif Devanagari',retry_failed:true,fresh_restart:false,website_crawl:false,website_max_chapters:'60',include_glossary:true,youtube_use_captions:false,youtube_transcription_engine:'auto',youtube_transcription_model:'large-v3',youtube_show_timestamps:false,youtube_cleanup_transcript:true,youtube_max_videos:'20',youtube_section_minutes:'10',youtube_sample_minutes:'10'};
const IMAGE_PRESET_IDS=['Tongyi-MAI/Z-Image-Turbo','black-forest-labs/FLUX.2-klein-4B','Qwen/Qwen-Image-2512','stabilityai/stable-diffusion-xl-base-1.0'];
function collectOptions(scope){const o={};document.querySelectorAll(`[data-scope="${scope}"][data-option]`).forEach(el=>{o[el.dataset.option]=el.type==='checkbox'?el.checked:el.value});if(o.image_model==='__custom__'){const custom=document.querySelector(`[data-custom-image-model="${scope}"]`);o.image_model=custom?custom.value.trim():''}return o}
function ensureOption(el,value){if(el.tagName==='SELECT'&&value&&![...el.options].some(o=>o.value===String(value))){const o=document.createElement('option');o.value=value;o.textContent=value;el.appendChild(o)}}
function setImageModelControl(scope,value){const el=document.querySelector(`[data-scope="${scope}"][data-option="image_model"]`);const custom=document.querySelector(`[data-custom-image-model="${scope}"]`);if(!el)return;if(IMAGE_PRESET_IDS.includes(value)){el.value=value;if(custom)custom.value=''}else{el.value='__custom__';if(custom)custom.value=value||''}}
function setOptions(scope,values){const o={...DEFAULT_OPTIONS,...(values||{})};document.querySelectorAll(`[data-scope="${scope}"][data-option]`).forEach(el=>{const v=o[el.dataset.option];if(el.dataset.option==='image_model')setImageModelControl(scope,v??'');else if(el.type==='checkbox')el.checked=!!v;else{ensureOption(el,v??'');el.value=v??''}});return o}
function collectImageOptions(){const o={images:true};document.querySelectorAll('[data-image-option]').forEach(el=>{o[el.dataset.imageOption]=el.value});if(o.image_model==='__custom__'){const custom=document.querySelector('[data-custom-image-model="regen"]');o.image_model=custom?custom.value.trim():''}return o}
function setImagePanel(job){const o={...DEFAULT_OPTIONS,...(job.options||{})};document.querySelectorAll('[data-image-option]').forEach(el=>{const v=o[el.dataset.imageOption];if(el.dataset.imageOption==='image_model'){const custom=document.querySelector('[data-custom-image-model="regen"]');if(IMAGE_PRESET_IDS.includes(v)){el.value=v;if(custom)custom.value=''}else{el.value='__custom__';if(custom)custom.value=v||''}}else el.value=v??''})}
async function loadImages(){if(!selected)return;try{const r=await fetch(`/api/jobs/${selected}/images`);const d=await r.json();imagesList=d.images||[];renderImages()}catch(e){}}
function renderImages(){const job=jobs.find(j=>j.id===selected);const running=job&&['queued','running','downloading'].includes(job.status);$('imageList').innerHTML=imagesList.length?imagesList.map(img=>`<div class="review-card" style="margin:8px 0"><b>${esc(img.label)}</b>${img.exists?'':' (no image yet)'}${img.caption?`<div class="muted">${esc(img.caption)}</div>`:''}${img.prompt?`<div class="muted">${esc(img.prompt)}</div>`:''}<button class="secondary" ${running?'disabled':''} onclick="regenerateImages('${esc(img.id)}')">Regenerate this image</button></div>`).join(''):'<div class="empty">No cover/scene images yet for this job.</div>'}
window.regenerateImages=async target=>{if(!selected){alert('Select a processed job first');return}const options=collectImageOptions();if(!options.image_model){alert('Choose an image preset or enter a custom image model ID');return}const what=target==='cover'?'the cover image':target?`scene image ${target}`:'the cover + all scene images';if(!confirm(`Regenerate ${what} with ${options.image_model}? First use may download the model (see preset label). Processed text checkpoints are reused; Word/PDF are rebuilt; existing images/book are kept if a new image fails.`))return;const r=await fetch(`/api/jobs/${selected}/regenerate-images`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({options,target:target||null})});const d=await r.json();if(!r.ok){alert(d.error);return}moreModelJob=null;imagePanelJob=null;await selectJob(selected);showView('log')};
window.regenerateBhavam=async target=>{if(!selected){alert('Select a processed job first');return}const options={model:$('regenBhavamModel').value,workers:$('regenBhavamWorkers').value};const what=target?`bhavam for verse ${target}`:'detailed bhavam for all verses';if(!confirm(`Regenerate ${what} with ${options.model}? Only bhavam is regenerated; other fields/images are reused, Word/PDF are rebuilt, and previous bhavam/book are kept if generation fails.`))return;const r=await fetch(`/api/jobs/${selected}/regenerate-bhavam`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({options,target:target||null})});const d=await r.json();if(!r.ok){alert(d.error);return}moreModelJob=null;await selectJob(selected);showView('log')};
async function stopImages(){if(!selected)return;const r=await fetch(`/api/jobs/${selected}/stop`,{method:'POST'});const d=await r.json();if(!r.ok){alert(d.error);return}renderJob(d.job);showView('log')}

function modelClass(name){const n=(name||'').toLowerCase();if(!n)return null;
 if(n.includes('gemma4:26b'))return{cat:'Fast (MoE)',speed:'much faster (~3.8B active/token)',quality:'good Telugu fluency, meanings below 31B in benchmarks',use:'large books / first draft; sample 12 verses first',rank:2};
 const a=n.match(/[-_:]a(\d+(?:\.\d+)?)b\b/);const sizes=[...n.matchAll(/(\d+(?:\.\d+)?)b\b/g)].map(m=>parseFloat(m[1]));const total=sizes.length?Math.max(...sizes):null;
 if(a||n.includes('moe'))return{cat:'Fast (MoE)',speed:'much faster (~'+(a?a[1]:'?')+'B active/token)',quality:'lower than dense 31–32B; benchmark a sample',use:'large books where dense would take days',rank:2};
 if(total>=27)return{cat:'Quality (dense '+total+'B)',speed:'slowest — every parameter runs per token; 700-page/4,000-verse books can take days',quality:'best local meanings/source correction',use:'quality-first books and samples',rank:3};
 if(total>=17)return{cat:'Balanced (dense '+total+'B, estimate)',speed:'medium-slow (estimate from size)',quality:'below 31–32B dense',use:'medium books',rank:2};
 if(total>=9)return{cat:'Fast (dense '+total+'B, estimate)',speed:'fast (estimate from size)',quality:'draft quality; meanings noticeably weaker',use:'drafts, correction, large-book first pass',rank:1};
 if(total)return{cat:'Fastest (dense '+total+'B, estimate)',speed:'fastest (estimate from size)',quality:'lowest; draft only',use:'quick tests/drafts',rank:0};
 return{cat:'Unknown model (estimate)',speed:'speed unknown — test on a sample',quality:'quality unknown',use:'sample first before a full book',rank:1}}
function modelGuidanceText(el){const role=el.dataset.modelRole;const v=el.value;
 if(!v){if(role==='quality_model')return 'None: flagged verses are only marked, not re-run — fastest, no extra quality pass.';
  if(role==='vision_model')return 'None: Tesseract OCR is used — fastest; choose a vision model only if OCR is poor (much slower).';
  return 'Same as main model: one model loaded, no reload delay; speed/quality follow the main model above.'}
 const c=modelClass(v);let t=c.cat+' · Speed: '+c.speed+' · Quality: '+c.quality+' · Best for: '+c.use+'.';
 if(el.id==='moreModel'||el.id==='moreCorrectionModel'||el.id==='moreQualityModel'||el.id==='moreReviewModel'||el.id==='moreVisionModel')t+=' Changing this on Resume affects only unfinished work; completed checkpoints are reused.';
 if(el.id==='regenBhavamModel')t+=' Only bhavam is regenerated; other checkpoints are reused.';
 return t}
function updateModelGuidance(){document.querySelectorAll('select[data-model-role]').forEach(el=>{let h=document.getElementById(el.id+'Guidance');if(!h){h=document.createElement('p');h.id=el.id+'Guidance';h.className='helptext model-guidance';el.insertAdjacentElement('afterend',h)}h.textContent=modelGuidanceText(el)})}
function installedModelNames(){const el=document.getElementById('model')||document.querySelector('select[data-model-role="model"]');return el?[...el.options].map(o=>o.value).filter(Boolean):[]}
function pickModel(models,prefs,fallbackRank){for(const p of prefs)if(models.includes(p))return p;let best='',bestScore=1e9;models.forEach(m=>{const c=modelClass(m);const score=Math.abs((c?c.rank:1)-fallbackRank);if(score<bestScore){bestScore=score;best=m}});return best}
function applyModelPreset(scope,preset){const models=installedModelNames();const help=document.getElementById(scope==='more'?'modelPresetHelpMore':'modelPresetHelpNew');
 const main=document.getElementById(scope==='more'?'moreModel':'model');const corr=document.getElementById(scope==='more'?'moreCorrectionModel':'CorrectionModel');
 if(preset==='custom'){if(help)help.textContent='Custom: choose each model below; guidance text under each selection explains speed/quality.';return}
 if(!models.length){if(help)help.textContent='No Ollama models installed — OCR/Text PDF only still works without Ollama. For translation, install/pull a model in Settings & Access → Model manager, then choose a preset.';return}
 let mainPick='',corrPick='',note='';
 if(preset==='quality'){mainPick=pickModel(models,['gemma4:31b','qwen3:32b-q4_K_M'],3);corrPick=pickModel(models,['qwen3:32b-q4_K_M','gemma4:31b'],3);note='Quality preset: best local meanings, slowest. A 700-page book with ~4,000 verses can take days.'}
 if(preset==='balanced'){mainPick=pickModel(models,['gemma4:26b','qwen3:30b-a3b-instruct-2507-q4_K_M'],2);corrPick=pickModel(models,['qwen3:32b-q4_K_M'],3);note='Balanced preset: faster MoE translation with quality correction. Sample 12 verses and compare meanings before a full book.'}
 if(preset==='fast'){mainPick=pickModel(models,['gemma4:26b','qwen3:30b-a3b-instruct-2507-q4_K_M','translategemma:12b-it-q8_0','gemma3:12b-it-q8_0'],1);corrPick=mainPick;note='Fast preset: much faster, lower quality. Recommended fast models if not listed: gemma4:26b or qwen3:30b-a3b-instruct-2507-q4_K_M — pull via Settings & Access → Model manager. Sample first.'}
 if(main&&mainPick)main.value=mainPick;if(corr&&corrPick)corr.value=corrPick;
 if(help)help.textContent=note+' Selected: translation '+mainPick+', correction '+corrPick+'. You can still change each model below.'+(scope==='more'?' Completed checkpoints are reused; only unfinished work uses the new models.':'');
 updateModelGuidance()}
document.addEventListener('change',e=>{if(e.target.matches&&e.target.matches('select[data-model-role]')){updateModelGuidance();const scope=e.target.dataset.scope;const preset=document.querySelector('select[data-model-preset="'+scope+'"]');if(preset&&scope)preset.value='custom'}
 if(e.target.matches&&e.target.matches('select[data-model-preset]'))applyModelPreset(e.target.dataset.modelPreset,e.target.value)});
let modelDefaultsApplied=false;let ocrOnlyMode=false;let ollamaModelsAvailable=null;
function applyOcrOnlyScannedDefaults(models){ollamaModelsAvailable=!!(models&&models.length);const note=$('scannedOcrOnlyNote');const v=$('scannedVision'),c=$('scannedCorrection');if(!v||!c)return;
if(!ollamaModelsAvailable){for(const el of [v,c]){if(el.checked&&!el.dataset.touched){el.checked=false;el.dataset.autoOff='1'}}if(note)note.hidden=false;const w=$('scannedCorrectionModelWrap');if(w)w.hidden=true}
else{for(const el of [v,c]){if(el.dataset.autoOff&&!el.dataset.touched){el.checked=true;delete el.dataset.autoOff}}if(note)note.hidden=true;const w=$('scannedCorrectionModelWrap');if(w)w.hidden=!(v.checked||c.checked)}}
function populateModels(models,defaultModel){applyOcrOnlyScannedDefaults(models);document.querySelectorAll('select[data-model-role]').forEach(el=>{let cur=el.value;if(!modelDefaultsApplied&&models.length){if(el.id==='model'&&models.includes('gemma4:31b'))cur='gemma4:31b';if(el.id==='CorrectionModel'&&models.includes('qwen3:32b-q4_K_M'))cur='qwen3:32b-q4_K_M';if(el.id==='scannedCorrectionModel'&&models.includes('gemma4:26b'))cur='gemma4:26b'}if(el.id==='model'&&!models.includes(cur))cur=localStorage.getItem('teluguBookModel')||defaultModel||'';const blank=el.dataset.blank?`<option value="">${esc(el.dataset.blank)}</option>`:'';const extra=cur&&!models.includes(cur)?`<option value="${esc(cur)}">${esc(cur)}</option>`:'';el.innerHTML=blank+extra+(models.length?models.map(m=>`<option value="${esc(m)}">${esc(m)}</option>`).join(''):(cur?'':'<option value="">No Ollama models installed</option>'));el.value=cur||''});if(models.length)modelDefaultsApplied=true;updateModelGuidance()}
async function refreshModels(scope){const o=collectOptions(scope);if(o.llm_backend!=='ollama')return;try{const r=await fetch('/api/models?llm_url='+encodeURIComponent(o.llm_url));const d=await r.json();populateModels(d.models||[],d.default_model)}catch(e){}}
$('tabLocal').onclick=()=>setMode('local');$('tabUrl').onclick=()=>setMode('url');$('tabWebsite').onclick=()=>setMode('website');$('tabYoutube').onclick=()=>setMode('youtube');$('tabImport').onclick=()=>setMode('import');
function setMode(m){mode=m;$('localPane').hidden=m!=='local';$('urlPane').hidden=m!=='url';$('websitePane').hidden=m!=='website';$('youtubePane').hidden=m!=='youtube';$('importPane').hidden=m!=='import';
$('tabLocal').classList.toggle('active',m==='local');$('tabUrl').classList.toggle('active',m==='url');$('tabWebsite').classList.toggle('active',m==='website');$('tabYoutube').classList.toggle('active',m==='youtube');$('tabImport').classList.toggle('active',m==='import');
if((m==='website'||m==='youtube'||m==='import')&&$('sourceLanguage').value==='sanskrit')$('sourceLanguage').value='auto'}
function openYoutubeInstall(){showView('settings');$('healthDetails').open=true;setTimeout(()=>{const b=$('installYoutubeTools');if(b){b.scrollIntoView({behavior:'smooth',block:'center'});if(!b.disabled)b.focus()}},80)}
window.openYoutubeInstall=openYoutubeInstall;
function renderYoutubeInstall(state){
 const btn=$('installYoutubeTools'),status=$('youtubeInstallStatus'),log=$('youtubeInstallLog');
 if(!btn||!status)return;
 const s=state||{status:'idle',progress:youtubeToolsReady?100:0,message:youtubeToolsReady?'YouTube tools are installed and ready.':'YouTube tools are not installed yet.',log:[]};
 const p=Math.max(0,Math.min(100,Math.round(s.progress||0)));
 $('youtubeInstallProgress').style.width=p+'%';$('youtubeInstallPercent').textContent=p+'%';
 const next=s.next_step?`<br><b>Next:</b> ${esc(s.next_step)}`:'';
 status.innerHTML=`<span class="${s.status==='succeeded'?'ok':s.status==='failed'?'bad':''}">${esc(s.message||'')}</span>${next}`;
 const lines=s.log||[];log.hidden=!lines.length;log.textContent=lines.join('\n');if(lines.length)log.scrollTop=log.scrollHeight;
 btn.disabled=!canInstallYoutubeTools||!!s.running;
 btn.textContent=s.running?'Installing YouTube tools…':'Install YouTube tools';
 btn.title=canInstallYoutubeTools?'Install yt-dlp, local Whisper and ffmpeg on this computer':'Install YouTube tools can only be started on this computer (localhost)';
 if(s.running&&!youtubeInstallTimer)youtubeInstallTimer=setInterval(pollYoutubeInstall,1500);
 if(!s.running&&youtubeInstallTimer){clearInterval(youtubeInstallTimer);youtubeInstallTimer=null}
}
async function pollYoutubeInstall(){
 try{const r=await fetch('/api/setup/youtube');const d=await r.json();
  if(!r.ok)throw new Error(d.error||'Could not check install status');
  renderYoutubeInstall(d.install);
  if(d.install&&!d.install.running){await health();toast(d.install.status==='succeeded'?'YouTube tools installed — Resume the same YouTube job in My Books':'YouTube tools setup needs attention — see install log')}
 }catch(e){if(youtubeInstallTimer){clearInterval(youtubeInstallTimer);youtubeInstallTimer=null}$('youtubeInstallStatus').innerHTML='<span class="bad">'+esc(e.message)+'</span>'}
}
async function installYoutubeTools(){
 if(!canInstallYoutubeTools){alert('Install YouTube tools can only be started on this computer (localhost).');return}
 if(!confirm('Install YouTube tools on this computer?\n\nThis downloads yt-dlp/local Whisper packages and installs ffmpeg through Homebrew (Mac) / winget (Windows) when available. It can take several minutes; keep the computer awake and do not start a book until it finishes.'))return;
 const btn=$('installYoutubeTools');btn.disabled=true;btn.textContent='Installing YouTube tools…';
 try{const r=await fetch('/api/setup/youtube/install',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();
  if(d.install)renderYoutubeInstall(d.install);
  if(!r.ok)throw new Error(d.error||'Could not start YouTube tools setup');
  toast('Installing YouTube tools — watch the install log');
  if(!youtubeInstallTimer)youtubeInstallTimer=setInterval(pollYoutubeInstall,1500);
 }catch(e){alert(e.message);await health()}
}
$('installYoutubeTools').onclick=installYoutubeTools;
function openTeluguOcrInstall(){showView('settings');$('healthDetails').open=true;setTimeout(()=>{const b=$('installTeluguOcr');if(b){b.scrollIntoView({behavior:'smooth',block:'center'});if(!b.disabled)b.focus()}},80)}
window.openTeluguOcrInstall=openTeluguOcrInstall;
function renderTeluguOcrInstall(state){
 const btn=$('installTeluguOcr'),status=$('teluguOcrInstallStatus'),log=$('teluguOcrInstallLog');
 if(!btn||!status)return;
 const s=state||{status:'idle',progress:teluguOcrReady?100:0,message:teluguOcrReady?'Telugu OCR is installed and ready (tesseract tel).':'Telugu OCR (tesseract tel) is not installed yet.',log:[]};
 const p=Math.max(0,Math.min(100,Math.round(s.progress||0)));
 $('teluguOcrInstallProgress').style.width=p+'%';$('teluguOcrInstallPercent').textContent=p+'%';
 const next=s.next_step?`<br><b>Next:</b> ${esc(s.next_step)}`:'';
 status.innerHTML=`<span class="${s.status==='succeeded'?'ok':s.status==='failed'?'bad':''}">${esc(s.message||'')}</span>${next}`;
 const lines=s.log||[];log.hidden=!lines.length;log.textContent=lines.join('\n');if(lines.length)log.scrollTop=log.scrollHeight;
 btn.disabled=!canInstallTeluguOcr||!!s.running;
 btn.textContent=s.running?'Installing Telugu OCR…':'Install Telugu OCR';
 btn.title=canInstallTeluguOcr?'Install Tesseract + Telugu (tel) pack on this computer':'Install Telugu OCR can only be started on this computer (localhost)';
 if(s.running&&!teluguOcrInstallTimer)teluguOcrInstallTimer=setInterval(pollTeluguOcrInstall,1500);
 if(!s.running&&teluguOcrInstallTimer){clearInterval(teluguOcrInstallTimer);teluguOcrInstallTimer=null}
}
async function pollTeluguOcrInstall(){
 try{const r=await fetch('/api/setup/telugu-ocr');const d=await r.json();
  if(!r.ok)throw new Error(d.error||'Could not check install status');
  renderTeluguOcrInstall(d.install);
  if(d.install&&!d.install.running){await health();toast(d.install.status==='succeeded'?'Telugu OCR installed — Resume the same job in My Books':'Telugu OCR setup needs attention — see install log')}
 }catch(e){if(teluguOcrInstallTimer){clearInterval(teluguOcrInstallTimer);teluguOcrInstallTimer=null}$('teluguOcrInstallStatus').innerHTML='<span class="bad">'+esc(e.message)+'</span>'}
}
async function installTeluguOcr(){
 if(!canInstallTeluguOcr){alert('Install Telugu OCR can only be started on this computer (localhost).');return}
 if(!confirm('Install Telugu OCR on this computer?\n\nThis installs Tesseract and the Telugu (tel) language pack (tesseract-lang) through Homebrew (Mac) / winget (Windows). It can take several minutes; keep the computer awake and do not start a book until it finishes.'))return;
 const btn=$('installTeluguOcr');btn.disabled=true;btn.textContent='Installing Telugu OCR…';
 try{const r=await fetch('/api/setup/telugu-ocr/install',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();
  if(d.install)renderTeluguOcrInstall(d.install);
  if(!r.ok)throw new Error(d.error||'Could not start Telugu OCR setup');
  toast('Installing Telugu OCR — watch the install log');
  if(!teluguOcrInstallTimer)teluguOcrInstallTimer=setInterval(pollTeluguOcrInstall,1500);
 }catch(e){alert(e.message);await health()}
}
$('installTeluguOcr').onclick=installTeluguOcr;
function openSuryaInstall(){showView('settings');$('healthDetails').open=true;setTimeout(()=>{const b=$('installSuryaOcr');if(b){b.scrollIntoView({behavior:'smooth',block:'center'});if(!b.disabled)b.focus()}},80)}
window.openSuryaInstall=openSuryaInstall;
function renderSuryaInstall(state){const btn=$('installSuryaOcr'),status=$('suryaInstallStatus'),log=$('suryaInstallLog');if(!btn||!status)return;const s=state||{status:'idle',progress:suryaReady?100:0,message:suryaReady?'Surya OCR installed and ready.':'Surya OCR is not installed yet.',log:[]};const p=Math.max(0,Math.min(100,Math.round(s.progress||0)));$('suryaInstallProgress').style.width=p+'%';$('suryaInstallPercent').textContent=p+'%';status.innerHTML=`<span class="${s.status==='succeeded'?'ok':s.status==='failed'?'bad':''}">${esc(s.message||'')}</span>${s.next_step?`<br><b>Next:</b> ${esc(s.next_step)}`:''}`;const lines=s.log||[];log.hidden=!lines.length;log.textContent=lines.join('\n');if(lines.length)log.scrollTop=log.scrollHeight;btn.disabled=!!s.running||suryaReady;btn.textContent=s.running?'Installing Surya OCR…':suryaReady?'Surya OCR installed ✓':'Install Surya OCR';const tb=$('installSuryaOcrTop'),ts=$('suryaTopStatus'),tl=$('suryaTopLog');if(tb){tb.disabled=btn.disabled;tb.textContent=btn.textContent}if(ts)ts.innerHTML=status.innerHTML;const tp=$('suryaTopProgress'),tpc=$('suryaTopPercent');if(tp)tp.style.width=p+'%';if(tpc)tpc.textContent=p+'%';if(tl){tl.hidden=log.hidden;tl.textContent=log.textContent;tl.scrollTop=tl.scrollHeight}if(s.running&&!suryaInstallTimer)suryaInstallTimer=setInterval(pollSuryaInstall,1500);if(!s.running&&suryaInstallTimer){clearInterval(suryaInstallTimer);suryaInstallTimer=null}}
async function fetchSuryaStatus(refresh){const c=new AbortController();const t=setTimeout(()=>c.abort(),5000);try{const r=await fetch('/api/setup/surya-ocr'+(refresh?'?refresh=1':''),{signal:c.signal});const d=await r.json().catch(()=>({}));if(!r.ok)throw Error(d.error||('Status check failed ('+r.status+')'));return d}finally{clearTimeout(t)}}
function renderSuryaStatusError(e){const msg=(e&&e.name==='AbortError')?'Surya status check timed out after 5 seconds.':(e&&e.message||'Could not check Surya OCR status');console.warn('Surya OCR status:',msg);const html='<span class="bad">'+esc(msg)+'</span> <button type="button" onclick="checkSuryaStatus(true)">Retry check</button>';for(const id of ['suryaInstallStatus','suryaTopStatus']){const el=$(id);if(el)el.innerHTML=html}for(const id of ['installSuryaOcr','installSuryaOcrTop']){const b=$(id);if(b&&!suryaReady){b.disabled=false;b.textContent='Install Surya OCR'}}}
async function checkSuryaStatus(refresh){try{const d=await fetchSuryaStatus(refresh);canInstallSurya=!!d.can_install;const so=d.surya_ocr||{};suryaReady=!!so.ready;console.info('Surya OCR status',so);const sc=$('scannedSurya');if(sc&&suryaReady&&!sc.dataset.touched){sc.checked=true;const v=$('scannedVision');if(v&&ollamaModelsAvailable!==false)v.checked=true}const sh2=$('suryaSetupHint');if(sh2)sh2.innerHTML=suryaReady?'✓ installed':'— not installed';renderSuryaInstall(d.install&&d.install.status!=='idle'?d.install:null);if(!d.install||d.install.status==='idle'){const html=suryaReady?'<span class="ok">Surya OCR installed and ready.</span>':esc(so.detail||'Surya OCR is not installed yet.');for(const id of ['suryaInstallStatus','suryaTopStatus']){const el=$(id);if(el)el.innerHTML=html}}return d}catch(e){renderSuryaStatusError(e);return null}}
window.checkSuryaStatus=checkSuryaStatus;
async function pollSuryaInstall(){const d=await checkSuryaStatus(false);if(!d){if(suryaInstallTimer){clearInterval(suryaInstallTimer);suryaInstallTimer=null}return}if(d.install&&!d.install.running){await checkSuryaStatus(true);toast(d.install.status==='succeeded'?'Surya OCR installed and verified — run scanned sample':'Surya OCR setup needs attention — see install log');health()}}
async function installSuryaOcr(){if(!confirm('Install Surya OCR on this computer?\n\nDownloads llama.cpp + surya-ocr + ~1.4 GB model automatically, then verifies. Several minutes; keep the computer awake/online and do not start a book until finished.'))return;const btn=$('installSuryaOcr');btn.disabled=true;btn.textContent='Installing Surya OCR…';try{const r=await fetch('/api/setup/surya-ocr/install',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();if(d.install)renderSuryaInstall(d.install);if(!r.ok)throw Error(d.error||'Could not start Surya OCR setup');toast('Installing Surya OCR — watch install log');if(!suryaInstallTimer)suryaInstallTimer=setInterval(pollSuryaInstall,1500)}catch(e){alert(e.message);await checkSuryaStatus(true)}}
$('installSuryaOcr').onclick=installSuryaOcr;$('installSuryaOcrTop').onclick=installSuryaOcr;
async function health(){const o=collectOptions('new');const q=new URLSearchParams({llm_backend:o.llm_backend,llm_url:o.llm_url,model:o.model,source_language:o.source_language,ocr_langs:o.ocr_langs,image_model:o.image_model,conversion_mode:'book'});const r=await fetch('/api/health?'+q);const d=await r.json();
$('healthDetails').open=d.checks.some(c=>!c.ok&&!c.optional);$('health').innerHTML=d.checks.map(c=>`<div class="${c.ok?'ok':c.optional?'muted':'bad'}">${c.ok?'✓':c.optional?'⚠':'✗'} <b>${esc(c.label)}</b>${c.optional?' (optional)':''} · ${esc(c.detail)}${c.ok||c.optional?'':' — fix this before starting; see Help or ask Muse with this line.'}</div>`).join('');
const bad=d.checks.filter(c=>!c.ok&&!c.optional);
const yt=d.youtube||{};canInstallYoutubeTools=!!d.can_install_youtube_tools;youtubeToolsReady=!!yt.audio_ready;
const yh=$('youtubeSetupHint');if(yh){yh.classList.toggle('ready',youtubeToolsReady);yh.innerHTML=youtubeToolsReady?`✓ YouTube setup ready: yt-dlp + ffmpeg + ${esc(yt.engine)} (local transcription).`:`⚠ <b>YouTube tools are not installed yet:</b> yt-dlp ${yt.yt_dlp?'✓':'✗'} · ffmpeg ${yt.ffmpeg?'✓':'✗'} · local Whisper ${yt.engine?esc(yt.engine)+' ✓':'✗'}.<br>${canInstallYoutubeTools?'Install them in one click, then Resume the same YouTube job — do not recreate it.':'Ask on this computer to open Settings &amp; Access → Setup status → Install YouTube tools. Family/editor/viewer access cannot install tools.'}${canInstallYoutubeTools?'<br><button type="button" onclick="openYoutubeInstall()">Open Settings to install YouTube tools</button>':''}`}
renderYoutubeInstall(d.youtube_install);
const to=d.telugu_ocr||{};canInstallTeluguOcr=!!d.can_install_telugu_ocr;teluguOcrReady=!!(to.tesseract&&to.tel);
const th=$('teluguOcrSetupHint');if(th){th.hidden=false;th.classList.toggle('ready',teluguOcrReady);th.innerHTML=teluguOcrReady?'✓ Telugu OCR ready: tesseract + Telugu (tel) pack.':`⚠ <b>Telugu OCR is not installed yet:</b> tesseract ${to.tesseract?'✓':'✗'} · Telugu (tel) ${to.tel?'✓':'✗'}.<br>${canInstallTeluguOcr?'Install it in one click, then start/Resume the same job — do not recreate it.':'Ask on this computer to open Settings &amp; Access → Setup status → Install Telugu OCR. Family/editor/viewer access cannot install tools.'}${canInstallTeluguOcr?'<br><button type="button" onclick="openTeluguOcrInstall()">Open Settings to install Telugu OCR</button>':''}`}
renderTeluguOcrInstall(d.telugu_ocr_install);
const so=d.surya_ocr||{};canInstallSurya=!!d.can_install_surya_ocr;suryaReady=!!so.ready;const sc=$('scannedSurya');if(sc&&suryaReady&&!sc.dataset.touched){sc.checked=true;const v=$('scannedVision');if(v&&ollamaModelsAvailable!==false)v.checked=true}const sh2=$('suryaSetupHint');if(sh2)sh2.innerHTML=suryaReady?'✓ installed':'— not installed; <button type="button" onclick="openSuryaInstall()">Install Surya OCR</button>';renderSuryaInstall(d.surya_install);
ocrOnlyMode=!!d.ocr_only;const sh=$('sideHealth');if(sh){sh.textContent=bad.length?'Setup needs attention':ocrOnlyMode?'OCR-only ready · no Ollama':'Setup ready · local';sh.classList.toggle('bad',!!bad.length)}
const dh=$('dashHealth');if(dh)dh.innerHTML=bad.length?`⚠ Setup needs attention: ${bad.map(c=>esc(c.label)).join(', ')} — open <b>Settings &amp; Access → Setup status</b>.`:ocrOnlyMode?'✓ OCR-only setup ready — Text PDF only works without Ollama (translation/chat need Ollama + models).':'✓ Setup looks ready on this computer.'}
$('refreshHealth').onclick=health;$('ImageModel').onchange=health;
$('model').onchange=()=>localStorage.setItem('teluguBookModel',$('model').value);
for(const scope of ['new','more']){const backend=document.querySelector(`[data-scope="${scope}"][data-option="llm_backend"]`);const url=document.querySelector(`[data-scope="${scope}"][data-option="llm_url"]`);backend.onchange=()=>{if(backend.value==='llamacpp'&&url.value==='http://127.0.0.1:11434')url.value='http://127.0.0.1:8080';if(backend.value==='ollama'&&url.value==='http://127.0.0.1:8080')url.value='http://127.0.0.1:11434';refreshModels(scope);if(scope==='new')health()};url.onchange=()=>{refreshModels(scope);if(scope==='new')health()}}
$('sourceLanguage').onchange=()=>{const langs={sanskrit:'san+hin',telugu:'tel',hindi:'hin',english:'eng',auto:'automatic'};$('ocrLangs').placeholder='blank = automatic ('+langs[$('sourceLanguage').value]+')';health()};
function jobMatches(j){const st=j.status;
if(jobFilter==='running'&&!['queued','running','downloading'].includes(st))return false;
if(jobFilter==='done'&&st!=='done')return false;
if(jobFilter==='interrupted'&&st!=='interrupted')return false;
if(jobFilter==='failed'&&!['failed','error'].includes(st))return false;
if(jobQuery){const o=j.options||{};const hay=(j.title+' '+st+' '+j.stage+' '+(o.model||'')+' '+(o.source_language||'')).toLowerCase();
if(!hay.includes(jobQuery))return false}
return true}
function renderJobs(){const counts={all:jobs.length,
running:jobs.filter(j=>['queued','running','downloading'].includes(j.status)).length,
done:jobs.filter(j=>j.status==='done').length,
interrupted:jobs.filter(j=>j.status==='interrupted').length,
failed:jobs.filter(j=>['failed','error'].includes(j.status)).length};
$('fcAll').textContent=counts.all;$('fcRunning').textContent=counts.running;$('fcDone').textContent=counts.done;
$('fcInterrupted').textContent=counts.interrupted;$('fcFailed').textContent=counts.failed;
document.querySelectorAll('[data-job-filter]').forEach(b=>b.classList.toggle('active',b.dataset.jobFilter===jobFilter));
const list=jobs.filter(jobMatches);
$('jobs').innerHTML=list.length?list.map(j=>jobCard(j,false)).join(''):
(jobs.length?'<div class="empty">No jobs match this search / filter.</div>':'<div class="empty">No jobs yet.<br>Start with <b>New Book</b>.</div>')}
document.querySelectorAll('[data-job-filter]').forEach(b=>b.onclick=()=>{jobFilter=b.dataset.jobFilter;renderJobs()});
$('jobSearch').oninput=e=>{jobQuery=e.target.value.trim().toLowerCase();renderJobs()};
$('scannedSearch').oninput=e=>{scannedQuery=e.target.value.trim().toLowerCase();renderScannedRecent()};
$('scannedSort').onchange=e=>{scannedSort=e.target.value;renderScannedRecent()};
document.querySelectorAll('[data-scan-filter]').forEach(b=>b.onclick=()=>{scannedFilter=b.dataset.scanFilter;renderScannedRecent()});
async function loadJobs(selectId){const r=await fetch('/api/jobs');const d=await r.json();jobs=d.jobs;stages=d.stages;if(window.detectJobTransitions)detectJobTransitions(jobs);
populateModels(d.models||[],d.default_model);renderDashboard();if(window.loadDashboardEnhancements)loadDashboardEnhancements();renderJobs();renderScannedRecent();loadQueue();
if(selectId)selectJob(selectId);else if(selected)renderJob(jobs.find(j=>j.id===selected));else if(jobs.length){const remembered=localStorage.getItem('teluguBookLastScannedJob');selectJob(jobs.some(j=>j.id===remembered)?remembered:jobs[0].id)}}
window.selectJob=async id=>{selected=id;const known=(jobs||[]).find(j=>j.id===id);if(known&&isScannedJob(known))localStorage.setItem('teluguBookLastScannedJob',id);const r=await fetch('/api/jobs/'+id);const d=await r.json();if(d.job&&isScannedJob(d.job))localStorage.setItem('teluguBookLastScannedJob',id);
renderJob(d.job);renderLog(d.events);renderChat(d.chat);loadVerses();loadImages();loadAudio();loadNotes();connectEvents(id);loadJobs()};
function isScannedJob(j){return !!j&&(j.options||{}).conversion_mode==='telugu-text'}
function sizeCompareText(j){const fs=j.file_sizes||{};const primary=fs.searchable_scan_pdf_bytes;if(!fs.input_pdf_bytes||primary==null)return '';const pct=fs.size_reduction_percent;if(pct==null)return `Searchable PDF (original scanned look) ${fmtSize(primary)} — sample/partial pages, so no % against the full scanned PDF`;const change=pct>0?`${pct}% smaller`:pct<0?`${Math.abs(pct)}% larger`:'same size';const base=fs.is_partial&&fs.comparison_input_bytes?`Scanned share for ${fs.processed_pages}/${fs.total_pages} pages ~${fmtSize(fs.comparison_input_bytes)}`:`Scanned PDF ${fmtSize(fs.input_pdf_bytes)}`;return `${base} → Searchable PDF (original scanned look) ${fmtSize(primary)} (${change})`}
window.resumeScannedJob=async id=>{const options=(id===selected)?collectOptions('more'):{};if(options.pages&&!confirm(`Resume with Pages ${options.pages}${options.sample?' (Sample mode ON)':''}? Cancel = check Pages/Sample in Resume settings first.`))return;selected=id;const r=await fetch(`/api/jobs/${id}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({options})});let d={};try{d=await r.json()}catch(e){}if(!r.ok){alert(d.error||'Resume failed');return}toast('Resumed — regenerating the searchable PDF; finished OCR is reused');moreModelJob=null;await selectJob(id);showView('scanned')};
window.resumeTypedPdf=async id=>{const job=jobs.find(x=>x.id===id);const cur=((job&&job.options&&job.options.scanned_outputs)||'searchable,txt');const list=Array.isArray(cur)?cur:String(cur).split(',');if(!list.includes('typed_pdf'))list.push('typed_pdf');const options=(id===selected)?collectOptions('more'):{};options.scanned_outputs=list;if(options.pages&&!confirm(`Resume fresh typed PDF with Pages ${options.pages}${options.sample?' (Sample mode ON)':''}? Cancel = check Pages/Sample in Resume settings first.`))return;selected=id;const r=await fetch(`/api/jobs/${id}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({options})});let d={};try{d=await r.json()}catch(e){}if(!r.ok){alert(d.error||'Resume failed');return}toast('Resumed — regenerating fresh typed PDF (renderer v27); checkpoints reused except voting-fingerprint re-OCR');moreModelJob=null;await selectJob(id);showView('scanned')};
function scannedDownloadHtml(j){const searchable=(j.downloads||[]).find(d=>/-searchable-scan\.pdf$/i.test(d.name));const typed=(j.downloads||[]).find(d=>/-fresh-typed\.pdf$/i.test(d.name));const others=(j.downloads||[]).filter(d=>d!==searchable&&d!==typed);const running=['running','queued','downloading'].includes(j.status);
const typedHtml=typed?`<a class="primary-download" href="/api/jobs/${j.id}/download/${encodeURIComponent(typed.name)}"><span class="dlicon" aria-hidden="true">↓</span><span>Download fresh typed PDF<br><small>Clean typed pages — original layout + preserved images · no scanned dots/lines · same pages · clickable index · ${esc(typed.name)}</small></span><span class="dlsize">${fmtSize(typed.size)}</span></a>`:(running?'':`<div class="download-error"><b>${(j.file_sizes||{}).typed_stale?'Old fresh typed PDF hidden — renderer v27 restores missing lines on fragment pages (rendered much less than checkpoint OCR), uses the script title in the running header when the job title is a filename slug, never blanks a readable page: chart/table body pages keep their best OCR text, [OCR unclear] only on truly garbage/empty pages, and still removes duplicate OCR versions, joins split Telugu words and keeps cover/front/contents clean. Resume regenerates it reusing checkpoints (only pages whose stored OCR is unreadable are re-OCRd).':'Fresh typed PDF not generated yet.'}</b> Resume this job to create the clean typed PDF; finished checkpoints are reused except OCR whose voting fingerprint changed.<br><button type="button" onclick="resumeTypedPdf('${j.id}')">Resume to generate fresh typed PDF</button></div>`);
const searchableHtml=searchable?`<div><a class="small-download" href="/api/jobs/${j.id}/download/${encodeURIComponent(searchable.name)}">↓ Download searchable PDF (original scanned look, smaller) (${fmtSize(searchable.size)})</a>${sizeCompareText(j)?`<br><small class="muted">${esc(sizeCompareText(j))} — this one keeps the scan image look; text is selectable/copyable</small>`:''}</div>`:((j.file_sizes||{}).searchable_stale&&!running?`<div class="download-error"><b>Old searchable PDF hidden.</b> It was built before the smaller same-look fix. <button type="button" onclick="resumeScannedJob('${j.id}')">Resume to regenerate searchable PDF</button></div>`:'');
const othersHtml=others.length?'<div>'+others.map(d=>`<a class="small-download" href="/api/jobs/${j.id}/download/${encodeURIComponent(d.name)}">↓ ${esc(d.label)} (${fmtSize(d.size)})</a>`).join(' · ')+'</div>':'';
if(running&&!typed&&!searchable)return `<div class="scanned-download"><span class="muted">Converting… the fresh typed PDF will appear here when ready.</span>${othersHtml}</div>`;
return `<div class="scanned-download">${typedHtml}${searchableHtml}${othersHtml}</div>`}
function scannedStatusHtml(j){const pct=Math.round(j.progress||0);const r=j.report||{};const fs=j.file_sizes||{};
let html=`<b>${esc(j.title)}</b> · ${esc(j.status)} · ${pct}%<div class="scan-progress"><i style="width:${pct}%"></i></div>${esc(j.detail||'')}`;
const pages=r.page_status||[];if(pages.length)html+=`<div class="pagechips">${pages.map(pg=>`<span class="pagechip ${pg.status==='unreadable'?'unreadable':''}">p${pg.page} ${pg.status==='unreadable'?'unreadable':'✓'}</span>`).join('')}</div>`;
if(fs.input_pdf_bytes&&fs.searchable_scan_pdf_bytes){const base=fs.comparison_input_bytes||fs.input_pdf_bytes;const w=Math.max(3,Math.min(100,Math.round(fs.searchable_scan_pdf_bytes/base*100)));html+=`<div class="sizecards"><div class="sizecard"><small>Scanned PDF${fs.is_partial?' (processed share)':''}</small><b>${fmtSize(base)}</b><div class="sizebar"><i style="width:100%"></i></div></div><div class="sizecard"><small>Searchable PDF (original scanned look)</small><b>${fmtSize(fs.searchable_scan_pdf_bytes)}</b><div class="sizebar"><i style="width:${w}%"></i></div><small>${esc(sizeCompareText(j))}</small></div></div>`}
if(r.preview_text)html+=`<div class="previewbox"><b>First page text preview</b>\n${esc(r.preview_text)}</div>`;
return html+scannedDownloadHtml(j)}
function scannedStatusGroup(j){if(['queued','running','downloading'].includes(j.status))return'working';if(['failed','error'].includes(j.status))return'failed';if(j.status==='done'&&(j.downloads||[]).some(d=>/-fresh-typed\.pdf$/i.test(d.name)||/-searchable-scan\.pdf$/i.test(d.name)))return'ready';return'resume'}
function scannedDate(j){const d=new Date(j.created_at||j.updated_at||'');return isNaN(d)?'':d.toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'})}
window.convertTextPdf=async id=>{if(!confirm('Convert only the source PDF to a searchable Text PDF?\n\nFast OCR only — no translation, no meanings, no images. The original book job is untouched; finished OCR is reused. If another job is running, this queues after it (stop that job first to run this now).'))return;const r=await fetch(`/api/jobs/${id}/convert-text-pdf`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});let d={};try{d=await r.json()}catch(e){}if(!r.ok){alert(d.error||'Could not start Text PDF conversion');return}toast('Text PDF only conversion queued — watch it in Scanned PDF → Text PDF');await loadJobs(d.job.id);showView('scanned')};
window.selectScannedBook=async(id,action)=>{await selectJob(id);showView('scanned');if(action==='edit'){document.querySelector('[data-scan-tab="editor"]')?.click();$('scanEditorPage').value=1;$('scanEditorLoad').click()}else if(action==='open'){$('scannedStatus')?.scrollIntoView({behavior:'smooth',block:'center'})}};
window.clearScannedSearch=()=>{scannedQuery='';scannedFilter='all';const q=$('scannedSearch');if(q)q.value='';renderScannedRecent()};
function renderScannedRecent(){const box=$('scannedRecent');if(!box)return;const all=(jobs||[]).filter(isScannedJob);const count=$('scannedCount');if(count)count.textContent=all.length+(all.length===1?' book':' books');
document.querySelectorAll('[data-scan-filter]').forEach(b=>b.classList.toggle('active',b.dataset.scanFilter===scannedFilter));
let list=all.filter(j=>{if(scannedFilter!=='all'&&scannedStatusGroup(j)!==scannedFilter)return false;if(!scannedQuery)return true;const hay=[j.title,j.source_name,j.source_url,j.status,scannedDate(j)].join(' ').toLowerCase();return scannedQuery.split(/\s+/).every(w=>hay.includes(w))});
list.sort((a,b)=>scannedSort==='name'?String(a.title||'').localeCompare(String(b.title||'')):scannedSort==='size'?(((b.file_sizes||{}).searchable_scan_pdf_bytes||(b.file_sizes||{}).input_pdf_bytes||0)-((a.file_sizes||{}).searchable_scan_pdf_bytes||(a.file_sizes||{}).input_pdf_bytes||0)):String(b.created_at||'').localeCompare(String(a.created_at||'')));
if(!all.length){box.innerHTML='<div class="scan-empty"><b>No scanned books yet.</b><br>Drop a scanned PDF below to convert your first book.</div>';return}
if(!list.length){box.innerHTML='<div class="scan-empty"><b>No books match.</b><br>Try another search or filter.<br><button type="button" class="secondary" onclick="clearScannedSearch()">Clear search &amp; filters</button></div>';return}
box.innerHTML=list.map(j=>{const primary=(j.downloads||[]).find(d=>/-searchable-scan\.pdf$/i.test(d.name));const fs=j.file_sizes||{};const r=j.report||{};const pages=fs.total_pages||r.total_pages;const processed=fs.processed_pages||r.processed_page_count;const pageText=pages?(processed&&processed<pages?processed+' of '+pages+' pages':pages+' pages'):'';const sizeText=fs.input_pdf_bytes?(fmtSize(fs.input_pdf_bytes)+(fs.searchable_scan_pdf_bytes?' → '+fmtSize(fs.searchable_scan_pdf_bytes):'')):'';const initial=esc((j.title||'B').trim().charAt(0).toUpperCase()||'B');const isSel=j.id===selected;const group=scannedStatusGroup(j);
const thumb=j.scanned_thumbnail_url?`<img src="${esc(j.scanned_thumbnail_url)}" alt="" loading="lazy" onerror="this.remove()">`:initial;
const resumeBtn=group==='resume'||group==='failed'?`<button type="button" onclick="event.stopPropagation();resumeScannedJob('${j.id}')">Resume</button>`:'';
return `<article class="scan-book-card ${isSel?'selected':''}" tabindex="0" role="button" aria-pressed="${isSel}" aria-label="Select ${esc(j.title)}" onclick="selectScannedBook('${j.id}')" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();selectScannedBook('${j.id}')}">
<div class="scan-thumb" aria-hidden="true">${thumb}</div>
<div class="scan-book-main">${isSel?'<span class="scan-selected-badge">✓ Selected</span>':''}<div class="scan-book-title">${esc(j.title)}</div>${j.source_name&&j.source_name!==j.title?`<div class="scan-book-file" title="${esc(j.source_name)}">${esc(j.source_name)}</div>`:''}
<div class="scan-book-meta">${badge(j.status)}${scannedDate(j)?`<span class="chip">${esc(scannedDate(j))}</span>`:''}${pageText?`<span class="chip">${esc(pageText)}</span>`:''}${sizeText?`<span class="chip">${esc(sizeText)}</span>`:''}<span class="chip">${Math.round(j.progress||0)}%</span></div>
${sizeCompareText(j)?`<div class="muted" style="font-size:12.5px;margin-top:6px">${esc(sizeCompareText(j))}</div>`:''}</div>
<div class="scan-book-actions"><button type="button" class="${isSel?'':'secondary'}" onclick="event.stopPropagation();selectScannedBook('${j.id}','open')">${isSel?'✓ Selected':'Select / Open'}</button>${primary?`<a class="btn" href="/api/jobs/${j.id}/download/${encodeURIComponent(primary.name)}" onclick="event.stopPropagation()">↓ Searchable PDF</a>`:''}${resumeBtn}<button type="button" class="secondary" onclick="event.stopPropagation();selectScannedBook('${j.id}','edit')">Edit text</button></div></article>`}).join('')}
function renderSizeCompare
(j){const scanned=isScannedJob(j);const text=scanned?'':sizeCompareText(j);const box=$('sizeCompare');if(box){box.hidden=!text;box.innerHTML=text?`<b>File size:</b> ${esc(text)} — text is selectable/copyable.`:''}const st=$('scannedStatus');if(st&&scanned)st.innerHTML=scannedStatusHtml(j);renderScannedRecent()}
function renderJob(j){if(!j)return;renderJobs();document.querySelectorAll('.selectedJobLabel').forEach(el=>el.textContent=j.title+' · '+j.status+' · '+Math.round(j.progress||0)+'%');renderDashboard();$('jobTitle').innerHTML=`<b>${esc(j.title)}</b> · ${esc(j.source_type)} · ${esc(j.source_name||j.source_url)}`;
$('jobSentence').textContent=currentJobSentence(j)+' '+whatNextText(j);const _jw=waitingText(j);$('jobWaiting').hidden=!_jw;$('jobWaiting').textContent=_jw;
const _fs=j.front_matter_sample;const _fw=$('frontSampleWarning');if(_fw){_fw.hidden=!_fs;_fw.innerHTML=_fs?`⚠ <b>Selected pages ${esc(_fs.selected_pages)} of ${esc(_fs.total_pages||'?')} — front matter, not a body sample.</b> ${esc((_fs.warnings||[]).join(' '))} <button type="button" onclick="processBodySample('${j.id}','${esc(_fs.suggested_body_pages)}')">Process body sample ${esc(_fs.suggested_body_pages)}</button>`:''}
const p=Math.round(j.progress||0);$('progressFill').style.width=p+'%';$('progressText').textContent=p+'%';
const _tu=tokenUsageHtml(j,true);if($('tokenUsage'))$('tokenUsage').innerHTML=_tu;if($('tokenUsageLog'))$('tokenUsageLog').innerHTML=_tu;
$('logStatus').textContent=j.title+' — '+plainStatus(j);$('logDetail').textContent=j.detail||'';
const tp=$('topJobPill');tp.style.display='flex';tp.innerHTML=badge(j.status)+`<span>${esc(j.title)} · ${Math.round(j.progress||0)}%</span>`;
$('detail').innerHTML=badge(j.status)+` <span class="pill">${esc(j.stage_label||j.stage)}</span> ${esc(j.detail||'')}`+
(j.error?`<div class="bad">${esc(j.error)}</div>`:'');
const jobStages=(j.stages&&j.stages.length)?j.stages:stages;
const idx=jobStages.findIndex(s=>s[0]===j.stage);
$('stages').innerHTML=jobStages.map((s,i)=>`<div class="stage ${i<idx||j.status==='done'?'done':i===idx?'active':''}">${i<idx||j.status==='done'?'✓ ':''}${esc(s[1])}</div>`).join('');
const r=j.report;$('stats').innerHTML=r?(r.source_type==='youtube'?`YouTube ${(r.youtube&&r.youtube.videos||[]).length} video(s) · transcript: ${esc(r.youtube?r.youtube.transcript_source||'audio':'audio')} · language ${esc(r.source_language||'')} · `:`Pages ${esc((r.pages_processed||[]).join(', '))} ·`)+` Chapters ${r.chapters} · Verses/paragraphs ${r.verses_found} · Unreadable ${r.unreadable_verses} · Failed ${r.failed_verses} · Quality-flagged ${r.quality_flagged_verses??0} · Images ${r.images_generated_or_reused} generated/reused${r.images_regenerated?`, ${r.images_regenerated} regenerated`:''}, ${r.images_skipped} skipped${r.image_warning?' · '+esc(r.image_warning):''}${r.bhavam_regenerated?` · Bhavam ${r.bhavam_regenerated} regenerated`:''}${r.bhavam_warning?' · '+esc(r.bhavam_warning):''}`:'';
renderSizeCompare(j);
const scannedJob=isScannedJob(j);['epubAudioCard','regenBhavamCard','regenImagesCard'].forEach(id=>{const el=$(id);if(el)el.hidden=scannedJob});const dlIntro=$('downloadsIntro');if(dlIntro)dlIntro.textContent=scannedJob?'Main download: fresh typed PDF (clean typed pages, original layout + preserved images, same pages, clickable index). Secondary: searchable PDF (original scanned look, smaller). Optional outputs are below.':'Telugu PDF, Word document, report and source files appear here when available.';
$('downloads').innerHTML=scannedJob?scannedDownloadHtml(j):((j.downloads||[]).length?(j.downloads||[]).map(d=>`<a href="/api/jobs/${j.id}/download/${encodeURIComponent(d.name)}"><span class="dlicon" aria-hidden="true">↓</span><span>${esc(d.label)}</span><span class="dlsize">${fmtSize(d.size)}</span></a>`).join(''):'<div class="empty">No downloads yet for this job.</div>');
$('ask').disabled=j.status!=='done';$('resume').disabled=['queued','running','downloading'].includes(j.status);
const _pa=$('resumePreferArchive');if(_pa){_pa.hidden=!j.is_archive_source;_pa.disabled=!j.is_archive_source||['queued','running','downloading'].includes(j.status);_pa.title=_pa.disabled?'Already running':'Resume this archive.org book preferring Archive OCR when usable'}
$('delete').disabled=['queued','running','downloading'].includes(j.status);
$('addPages').disabled=['queued','running','downloading'].includes(j.status)||!j.options.pages||['website','youtube'].includes(j.source_type);
const runningJob=['queued','running','downloading'].includes(j.status);
$('goRegenerateImages').disabled=runningJob;$('regenAllImages').disabled=runningJob;$('regenCoverImage').disabled=runningJob;
$('goRegenerateBhavam').disabled=runningJob;$('regenAllBhavam').disabled=runningJob;
$('stopImages').disabled=!runningJob;$('stopImages2').disabled=!(runningJob&&j.operation==='regenerate-images');$('stopBhavam').disabled=!(runningJob&&j.operation==='regenerate-bhavam');
const _ctb=$('convertTextPdfBtn');if(_ctb){_ctb.disabled=isScannedJob(j)||['website','youtube','import'].includes(j.source_type);_ctb.onclick=()=>convertTextPdf(j.id)}
if(j.options&&j.options.model&&[...$('regenBhavamModel').options].some(o=>o.value===j.options.model))$('regenBhavamModel').value=j.options.model;
if(j.options&&j.options.workers)$('regenBhavamWorkers').value=String(j.options.workers);
document.querySelectorAll('[data-scope="more"]').forEach(el=>el.disabled=$('resume').disabled);
document.querySelectorAll('[data-image-option],[data-custom-image-model="regen"]').forEach(el=>el.disabled=runningJob);
if(imagePanelJob!==j.id){imagePanelJob=j.id;setImagePanel(j)}renderImages();
// Populate this job's stored options once per selected job, without
// resetting settings the user then changes before Resume/Process-more.
if(moreModelJob!==j.id){moreModelJob=j.id;setOptions('more',j.options);$('moreSourceLanguage').value=j.options.source_language||'sanskrit';$('moreConversionMode').value=j.options.conversion_mode==='telugu-text'?'Telugu scanned PDF → Text PDF':'Telugu book';$('moreOutputName').value=j.options.output_name||'telugu-book'}
$('resume').title=$('resume').disabled?'Already running':'Continue from checkpoints';
$('delete').title=$('delete').disabled?'Stop the job before deleting':'Delete this job and its outputs';
$('ask').title=$('ask').disabled?'Chat unlocks when processing completes':'Ask about this processed book';
$('chatStatus').textContent=j.status==='done'?'Chat ready — grounded in this processed file.':'Chat unlocks when processing completes.'}
function logLine(e){const m=String(e.message||'');const cls=/failed|error|✗/i.test(m)?'logline-error':/done|complete|✓/i.test(m)?'logline-ok':'';
return `<div class="${cls}">[${new Date(e.time*1000).toLocaleTimeString()}] ${esc(m)}</div>`}
function renderLog(list){$('log').innerHTML=(list||[]).map(logLine).join('')||'No events yet.';
if($('autoScroll').checked)$('log').scrollTop=$('log').scrollHeight}
function appendLog(e){if($('log').textContent.startsWith('Waiting')||$('log').textContent==='No events yet.')$('log').innerHTML='';
$('log').innerHTML+=logLine(e);
if($('autoScroll').checked)$('log').scrollTop=$('log').scrollHeight}
function connectEvents(id){if(events)events.close();events=new EventSource('/api/jobs/'+id+'/events');
events.onmessage=ev=>{const d=JSON.parse(ev.data);renderJob(d.job);if(d.event.kind!=='status')appendLog(d.event);
if(d.job.status==='done'){loadVerses();loadImages();loadJobs();loadAudio();if(window.Notification&&Notification.permission==='granted')new Notification('Telugu book ready',{body:d.job.title})}}}
async function loadVerses(){if(!selected)return;const r=await fetch(`/api/jobs/${selected}/verses`);
verses=(await r.json()).verses||[];renderVerses()}
function renderVerses(){const q=$('verseSearch').value.toLowerCase();
const list=verses.filter(v=>!q||(v.label+' '+v.text+' '+(v.quality_flags||[]).join(' ')).toLowerCase().includes(q));
$('verses').innerHTML=list.length?list.map(v=>{const f=v.fields||{};const ta=(k,label)=>`<label>${label}</label><textarea data-v="${esc(v.id)}" data-k="${k}" rows="3" style="width:100%">${esc(f[k]||'')}</textarea>`;const prose=f.kind==='paragraph'||!!f.timestamp_label;const teluguSource=!prose&&f.source_language==='telugu';const proseFields=prose||f.translation||f.source_language==='hindi'||f.source_language==='english';const teluguText=f.source_language==='telugu-text';const fields=teluguSource?`${ta('source_text','Original Telugu verse')}${ta('pratipadartha','Pratipadartha (word = meaning; …)')}${ta('tatparyam','Tatparyam')}${ta('summary','Vivaranam')}${ta('bhavam','Bhavam')}${ta('note','Note')}`:proseFields?`${ta('source_text','Original paragraph')}${ta('translation',teluguText?'Telugu text (edit here, then Resume)':'Telugu translation')}${ta('note','Note')}`:`${ta('devanagari','Devanagari')}${ta('telugu','Telugu lipi')}${ta('pratipadartha','Pratipadartha (word = meaning; …)')}${ta('tatparyam','Tatparyam')}${ta('summary','Vivaranam')}${ta('bhavam','Bhavam')}${ta('note','Note')}`;return `<details class="review-card"><summary>${esc(v.label)}${v.reviewed?' ✓ reviewed':''}${(v.quality_flags||[]).length?' ⚠ '+esc(v.quality_flags.join(', ')):''}</summary>${fields}<label class="check"><input type="checkbox" data-v="${esc(v.id)}" data-k="reviewed" ${v.reviewed?'checked':''}> Reviewed</label><button class="secondary" onclick="saveReview('${esc(v.id)}')">Save review</button> ${teluguText?'':`<button class="secondary" onclick="regenerateImages('${esc(v.id)}')">Regenerate this image</button>`}${proseFields?'':` <button class="secondary" onclick="regenerateBhavam('${esc(v.id)}')">Regenerate this bhavam</button>`} <span class="muted" id="saved-${esc(v.id)}"></span><div class="row" style="margin-top:8px"><input id="note-${esc(v.id)}" placeholder="Add a note / comment…"><button class="secondary" onclick="addNote('${esc(v.id)}')">Add note</button><button class="secondary" onclick="toggleBookmark('${esc(v.id)}')">Bookmark</button></div></details>`}).join(''):'<div class="empty">No processed verses/paragraphs yet.</div>'}
window.saveReview=async id=>{const payload={verse_id:id};document.querySelectorAll(`[data-v="${id}"]`).forEach(el=>payload[el.dataset.k]=el.type==='checkbox'?el.checked:el.value);const r=await fetch(`/api/jobs/${selected}/review`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const d=await r.json();if(!r.ok)throw new Error(d.error||'save failed');$('saved-'+id).textContent='Saved — Resume to rebuild book.';toast('Review saved — Resume to rebuild the book');loadVerses()}
$('verseSearch').oninput=renderVerses;
function options(){return collectOptions('new')}
function updateSummary(){const o=options();const src=mode==='local'?($('pdfFile').files[0]?$('pdfFile').files[0].name:'choose a PDF file'):mode==='url'?($('pdfUrl').value.trim()||'paste a PDF link'):mode==='youtube'?($('youtubeUrl').value.trim()||'paste a YouTube link'):mode==='import'?($('importFile').files[0]?$('importFile').files[0].name:'choose an EPUB/DOCX/text file'):($('websiteUrl').value.trim()||'paste a webpage link');
const lang=($('sourceLanguage').selectedOptions[0]?.textContent.split('—')[0].trim()||o.source_language);
const scope=o.sample?(mode==='youtube'?`sample first ${o.youtube_sample_minutes} minutes`:'sample pages '+(o.pages||'(run Pre-check to auto-fill body pages)')):(mode==='website'?'webpage paragraphs':mode==='youtube'?'full video/playlist':'pages '+(o.pages||'full book'));
const yt=mode==='youtube'?` · transcription ${esc(o.youtube_transcription_model)}${o.youtube_use_captions?' · captions fast path':' · audio transcription'}`:'';
$('startSummary').innerHTML=`<b>Ready to start:</b> ${esc(src)} · ${esc(lang)} · ${scope} · model ${esc(o.model||'none installed')} · workers ${esc(o.workers)} · images ${o.images?'on':'off'}${o.force_ocr&&mode!=='youtube'?' · Force OCR on':''}${yt}.<br><span class="muted">Finished work is checkpointed; you can stop and Resume.</span>`}
document.querySelectorAll('#view-new input,#view-new select,#view-new textarea').forEach(el=>{el.addEventListener('input',updateSummary);el.addEventListener('change',updateSummary)});
const _setMode=setMode;setMode=function(m){_setMode(m);updateSummary()};
$('process').onclick=()=>{const o=options();const err=$('wizardError');err.style.display='none';
const fail=msg=>{err.textContent=msg;err.style.display='block';err.scrollIntoView({behavior:'smooth',block:'center'})};
if(mode==='local'&&!$('pdfFile').files[0])return fail('Step 1: choose a PDF file first.');
if(mode==='url'&&!$('pdfUrl').value.trim())return fail('Step 1: paste a PDF / archive.org link, or choose Webpage for a normal webpage.');
if(mode==='website'&&!$('websiteUrl').value.trim())return fail('Step 1: paste the webpage link.');
if(mode==='youtube'&&!$('youtubeUrl').value.trim())return fail('Step 1: paste the YouTube video or playlist link.');
if(mode==='import'&&!$('importFile').files[0])return fail('Step 1: choose an EPUB, DOCX, TXT, Markdown or HTML file.');
if(mode!=='youtube'&&mode!=='website'&&mode!=='import'&&o.pages&&!/^\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*$/.test(o.pages.trim()))return fail('Step 2: Pages should look like 5-9 or 5-9,12-14 — or leave blank for the full book.');
if((mode==='local'||mode==='url')&&o.sample&&!o.pages.trim())return fail('Step 2: Sample is ticked but Pages is blank. Click Pre-check first — it auto-fills Pages with a 5-page body sample (e.g. 5-9) to verify — or enter explicit body Pages. Sample no longer silently means pages 1-5 front matter.');
if(!o.model)return fail('Step 3: no local model is installed/selected. Open Settings & Access → Setup status.');
$('process').disabled=true;$('process').textContent='Starting…';toast('Starting your Telugu book…');
if(mode==='url'||mode==='website'||mode==='youtube'){fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({...o,conversion_mode:'book',source_type:mode,url:mode==='website'?$('websiteUrl').value:mode==='youtube'?$('youtubeUrl').value:$('pdfUrl').value})}).then(async r=>{const d=await r.json();
if(!r.ok)throw Error(d.error);await loadJobs(d.job.id);toast('Book started — watch Progress');showView('log')}).catch(e=>alert(e.message)).finally(()=>{$('process').disabled=false;$('process').textContent='▶ Start making my Telugu book'});return}
const file=mode==='import'?$('importFile').files[0]:$('pdfFile').files[0];
o.conversion_mode='book';const fd=new FormData();fd.append(mode==='import'?'import_file':'pdf',file);Object.entries(o).forEach(([k,v])=>fd.append(k,v===true?'1':v===false?'0':v));
const xhr=new XMLHttpRequest();xhr.open('POST','/api/jobs');
xhr.upload.onprogress=e=>{if(e.lengthComputable)$('uploadProgress').textContent=
`Uploading ${fmtSize(e.loaded)} / ${fmtSize(e.total)} (${Math.round(e.loaded/e.total*100)}%)`};
xhr.onload=async()=>{const d=JSON.parse(xhr.responseText);$('process').disabled=false;
if(xhr.status>=300){alert(d.error);return}$('uploadProgress').textContent='Upload complete.';
await loadJobs(d.job.id);toast('Upload complete — book started');showView('log')};xhr.onerror=()=>{$('process').disabled=false;$('process').textContent='▶ Start making my Telugu book';alert('Upload failed')};xhr.send(fd)};
const scannedDz=$('scannedDropzone'),scannedFile=$('scannedPdfFile');
async function scannedFileInfo(file){const box=$('scannedFileInfo');if(!file){box.className='fileinfo';box.innerHTML='';return}let pages='';try{const buf=await file.slice(0,Math.min(file.size,8000000)).arrayBuffer();const txt=new TextDecoder('latin1').decode(buf);const counts=[...txt.matchAll(/\/Count\s+(\d+)/g)].map(m=>+m[1]);if(counts.length)pages=' · ~'+Math.max(...counts)+' pages'}catch(e){}box.className='fileinfo show';box.innerHTML=`<b>${esc(file.name)}</b> · ${fmtSize(file.size)}${pages}`}
scannedDz.onclick=()=>scannedFile.click();$('selectNewPdfBtn').onclick=e=>{e.stopPropagation();scannedFile.click()};scannedDz.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();scannedFile.click()}};
scannedFile.onchange=()=>{const fs=[...scannedFile.files];scannedFileInfo(fs[0]);if(fs.length>1)$('scannedFileInfo').innerHTML+=` · <b>${fs.length} PDFs queued in batch</b>`};
['dragenter','dragover'].forEach(ev=>scannedDz.addEventListener(ev,e=>{e.preventDefault();scannedDz.classList.add('dragover')}));
['dragleave','drop'].forEach(ev=>scannedDz.addEventListener(ev,e=>{e.preventDefault();scannedDz.classList.remove('dragover')}));
scannedDz.addEventListener('drop',e=>{const files=[...e.dataTransfer.files].filter(f=>/\.pdf$/i.test(f.name)||f.type==='application/pdf');if(!files.length){alert('Please drop PDF file(s).');return}try{const dt=new DataTransfer();files.forEach(f=>dt.items.add(f));scannedFile.files=dt.files}catch(err){}scannedFileInfo(files[0]);if(files.length>1)$('scannedFileInfo').innerHTML+=` · <b>${files.length} PDFs queued in batch</b>`});
const scannedKind=()=>document.querySelector('input[name=scannedSourceKind]:checked')?.value||'printed';
document.querySelectorAll('input[name=scannedSourceKind]').forEach(r=>r.onchange=()=>{const k=scannedKind();if(k!=='printed'){if(ollamaModelsAvailable!==false)$('scannedVision').checked=true;$('scannedSample').checked=true;$('scannedKindHelp').innerHTML='<b>'+(k==='handwritten'?'Handwritten notes':'Mixed printed + handwritten')+':</b> slower; Vision OCR gemma4:26b is primary (keep ticked), Surya cross-checks, Tesseract tie-break only. Choose language below (Telugu / English / Sanskrit / Hindi / Auto per page). Sample first 2–5 pages, check [unclear: …] count, then tick Sample approved for full. Clear handwriting works best; script preserved, no translation.'}else{$('scannedKindHelp').textContent='Printed book: Surya + Vision voting as before.'}});
$('ocrSampleCheckBtn').onclick=async()=>{const f=$('scannedPdfFile').files[0];const box=$('ocrSampleResult');if(!f){box.textContent='Choose a scanned PDF file first, then check the OCR sample.';return}box.textContent='Checking Surya vs Vision vs Tesseract on pages 1, 2, 5, 51 — this can take a few minutes on old print…';const fd=new FormData();fd.append('pdf',f);fd.append('scanned_ocr_language',$('scannedOcrLanguage').value);fd.append('scanned_source_kind',scannedKind());if($('scannedVision').checked)fd.append('vision_model',$('scannedCorrectionModel').value||'gemma4:26b');if($('scannedSurya').checked)fd.append('surya_ocr','1');if($('scannedCorrection').checked)fd.append('correction_model','gemma4:31b');try{const r=await fetch('/api/ocr-sample-check',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw Error(d.error);box.innerHTML=`<b>${esc(d.summary)}</b><br>`+d.variants.map(v=>`${esc(v.label)}: garbage ${Math.round(v.mean_garbage*100)}%${v.seconds_per_page?`, ${v.seconds_per_page}s/page`:''}`).join('<br>')+(d.verdict==='pass'?'':'<br>'+esc(d.remedy))}catch(e){box.textContent='OCR sample check failed: '+e.message}};
$('scannedCorrection').onchange=$('scannedVision').onchange=e=>{e.target.dataset.touched='1';delete e.target.dataset.autoOff;$('scannedCorrectionModelWrap').hidden=!($('scannedCorrection').checked||$('scannedVision').checked)};
$('startScanned').onclick=()=>{const files=[...$('scannedPdfFile').files];const file=files[0];const url=$('scannedPdfUrl').value.trim();let pages=$('scannedPages').value.trim();if($('scannedSample').checked&&!pages){pages='1-5';$('scannedPages').value=pages}const err=$('scannedError');err.style.display='none';
const fail=msg=>{err.textContent=msg;err.style.display='block';err.scrollIntoView({behavior:'smooth',block:'center'})};
if(file&&url)return fail('Choose a PDF file or paste a PDF link — not both.');
if(!file&&!url)return fail('Choose a scanned PDF file, or paste a PDF link.');
if(pages&&!/^\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*$/.test(pages))return fail('Pages should look like 1-5 or 1-5,10-12 — or leave blank for the full PDF.');
if(!$('scannedSample').checked&&!$('scannedSampleApproved').checked&&!$('scannedAllowGarbage').checked&&(!pages||pages.includes('-')))return fail(scannedKind()!=='printed'?'Handwritten sample first: tick Sample first for 2–5 pages, check typed text and [unclear: …] markers, then tick Sample approved for the full notes (or Convert anyway to override).':'Sample first: tick Sample first for pages 1–5, check cover/contents/body, then tick Sample approved for the full book (or Convert anyway to override).');const correction=$('scannedCorrection').checked;const correctionModel=correction?'gemma4:31b':'';
const vision=$('scannedVision').checked;const visionModel=vision?$('scannedCorrectionModel').value:'';if(vision&&!$('scannedCorrectionModel').value)return fail('Choose a Vision OCR model (gemma4:26b), or untick Vision OCR.');
const outputs=['searchable'];if($('outTypedPdf').checked)outputs.push('typed_pdf');if($('outTxt').checked)outputs.push('txt');if($('outDocx').checked)outputs.push('docx');if($('outEpub').checked)outputs.push('epub');if($('outPlainPdf').checked)outputs.push('plain_pdf');if($('outPageImages').checked)outputs.push('page_images');if($('outMarkdown').checked)outputs.push('markdown');if($('outHtml').checked)outputs.push('html');if($('outAudio').checked)outputs.push('audio');if($('outChapters').checked)outputs.push('chapters');
const quality=document.querySelector('input[name=scannedQuality]:checked')?.value||'balanced';
const options={conversion_mode:'telugu-text',scanned_pdf_quality:quality,scanned_ocr_language:$('scannedOcrLanguage').value,scanned_source_kind:scannedKind(),scanned_outputs:outputs,source_language:'telugu',pages,sample:$('scannedSample').checked,ocr_correction:correction,images:false,include_glossary:false,model:visionModel||correctionModel,quality_model:'',review_model:'',vision_model:visionModel,surya_ocr:$('scannedSurya').checked,correction_model:correctionModel,scanned_cleanup:$('scanCleanup').value,scanned_remove_blank:$('scanRemoveBlank').checked,scanned_remove_duplicates:$('scanRemoveDuplicates').checked,scanned_crop_margins:$('scanCrop').checked,scanned_deskew:$('scanDeskew').checked,scanned_remove_header_footer:$('scanHeaderFooter').checked,scanned_spellcheck:$('scanSpellcheck').checked,scanned_preserve_tables:$('scanTables').checked,scanned_rename_by_title:$('scanRename').checked,scanned_bookmarks:$('scanBookmarks').checked,scanned_sample_gate:$('scannedSampleGate').checked,scanned_allow_garbage:$('scannedAllowGarbage').checked,scanned_sample_approved:$('scannedSampleApproved').checked};
const btn=$('startScanned');btn.disabled=true;btn.textContent='Starting…';
const done=async job=>{await loadJobs(job.id);toast('Conversion started — watch progress here');showView('scanned')};
if(url){fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...options,source_type:'url',url})}).then(async r=>{const d=await r.json();if(!r.ok)throw Error(d.error);await done(d.job)}).catch(e=>alert(e.message)).finally(()=>{btn.disabled=false;btn.textContent='▶ Start conversion'});return}
const fd=new FormData();files.forEach((f,i)=>fd.append(i?'pdf_'+i:'pdf',f));Object.entries(options).forEach(([k,v])=>fd.append(k,v===true?'1':v===false?'0':Array.isArray(v)?v.join(','):v));
const xhr=new XMLHttpRequest();xhr.open('POST','/api/jobs');
xhr.upload.onprogress=e=>{if(e.lengthComputable)$('scannedUploadProgress').textContent=`Uploading ${fmtSize(e.loaded)} / ${fmtSize(e.total)} (${Math.round(e.loaded/e.total*100)}%)`};
xhr.onload=async()=>{btn.disabled=false;btn.textContent='▶ Start conversion';let d;try{d=JSON.parse(xhr.responseText)}catch(e){alert('Upload failed');return}if(xhr.status>=300){alert(d.error);return}$('scannedUploadProgress').textContent='Upload complete.';await done(d.jobs?d.jobs[0]:d.job)};
xhr.onerror=()=>{btn.disabled=false;btn.textContent='▶ Start conversion';alert('Upload failed')};xhr.send(fd)};

document.querySelectorAll('[data-scan-tab]').forEach(b=>b.onclick=()=>{['editor','tools','search'].forEach(t=>$('scanTab'+t[0].toUpperCase()+t.slice(1)).hidden=t!==b.dataset.scanTab);if(b.dataset.scanTab==='search')loadScanHistory()});
async function loadScanHistory(){try{const r=await fetch('/api/download-history');const d=await r.json();$('scanHistory').innerHTML=(d.history||[]).length?d.history.map(h=>`<div>${esc(h.time)} · ${esc(h.role)} · ${esc(h.title)} · ${esc(h.file)}</div>`).join(''):'<span class="muted">No downloads yet.</span>'}catch(e){}}
$('scanSearchBtn').onclick=async()=>{const q=$('scanSearchQ').value.trim();if(!q)return;const r=await fetch('/api/scanned-search?q='+encodeURIComponent(q));const d=await r.json();$('scanSearchResults').innerHTML=(d.results||[]).length?d.results.map(x=>`<div><b>${esc(x.title)}</b> page ${x.page}: ${esc(x.snippet)}</div>`).join(''):'No matches.';loadScanHistory()};
$('scanToolRun').onclick=async()=>{const files=[...$('scanToolFiles').files];if(!files.length)return alert('Choose PDF file(s)');const fd=new FormData();files.forEach((f,i)=>fd.append('pdf_'+i,f));fd.append('action',$('scanToolAction').value);fd.append('ranges',$('scanToolRanges').value);fd.append('quality',document.querySelector('input[name=scannedQuality]:checked')?.value||'balanced');const r=await fetch('/api/scanned-tools',{method:'POST',body:fd});const d=await r.json();if(!r.ok)return alert(d.error);$('scanToolResult').innerHTML=(d.files||[]).map(f=>`<a href="${f.url}">↓ ${esc(f.name)} (${fmtSize(f.size)})</a>`).join('<br>')};
$('scanPreviewBtn').onclick=async()=>{const f=$('scannedPdfFile').files[0];if(!f)return alert('Choose a PDF first');const fd=new FormData();fd.append('pdf',f);const r=await fetch('/api/scanned-preview',{method:'POST',body:fd});const d=await r.json();if(!r.ok)return alert(d.error);$('scanPreview').innerHTML=`<p>Rotation/deskew angle: ${esc(d.angle)}° · crop box: ${esc(JSON.stringify(d.crop_box))}</p><img style="max-width:100%" src="${d.image}">`};
$('scanEditorLoad').onclick=async()=>{if(!selected)return alert('Select a finished scanned conversion first');const page=$('scanEditorPage').value;const r=await fetch(`/api/jobs/${selected}/scanned-page?page=${page}`);const d=await r.json();if(!r.ok)return alert(d.error);const words=(d.lines||[]).flatMap(l=>l.words&&l.words.length?l.words:[l]);$('scanEditor').innerHTML=`<div><img src="${d.image}"></div><div>${words.map(w=>`<span class="scan-word ${w.confidence<60?'conf-low':w.confidence<85?'conf-mid':''}" title="confidence ${esc(w.confidence)}" data-word="${esc(w.text)}">${esc(w.text)}</span>`).join(' ')}<p class="muted">Spell-check: ${esc((d.spellcheck||[]).map(x=>x.word+(x.suggestions&&x.suggestions.length?' → '+x.suggestions.map(y=>y.word||y).join('/'):'')).join(', ')||'no flags')}</p></div>`;document.querySelectorAll('.scan-word').forEach(el=>el.onclick=async()=>{const corrected=prompt('Correct word',el.dataset.word);if(!corrected||corrected===el.dataset.word)return;const rr=await fetch(`/api/jobs/${selected}/scanned-correct`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({page:+page,old:el.dataset.word,new:corrected})});const dd=await rr.json();if(!rr.ok)return alert(dd.error);el.textContent=corrected;toast('Correction saved — Resume to rebuild')})};
function renderChat(list){if(!list||!list.length)return;$('chat').innerHTML=list.map(m=>
`<div class="msg ${m.role}">${esc(m.content)}${m.sources?`<div class="sources">Sources: ${m.sources.map(s=>esc(s.label)).join(' · ')}</div>`:''}</div>`).join('');
$('chat').scrollTop=$('chat').scrollHeight}
$('ask').onclick=async()=>{const q=$('question').value.trim();if(!q||!selected)return;
$('chat').innerHTML+=`<div class="msg user">${esc(q)}</div>`;$('question').value='';
$('ask').disabled=true;$('chatStatus').textContent='Searching processed file and asking local model…';
try{const r=await fetch(`/api/jobs/${selected}/chat`,{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({question:q})});const d=await r.json();if(!r.ok)throw Error(d.error);
$('chat').innerHTML+=`<div class="msg assistant">${esc(d.answer)}<div class="sources">Sources: ${d.sources.map(s=>esc(s.label)).join(' · ')}</div></div>`;
$('chatStatus').textContent=d.timing?`Answer ready in ${d.timing.total_seconds}s (search ${d.timing.search_seconds}s, model ${d.timing.model_seconds}s${d.timing.tokens_per_second?`, ${d.timing.output_tokens} output tokens at ${d.timing.tokens_per_second} tokens/sec`:''}).`:'Answer ready.'}catch(e){$('chatStatus').textContent=e.message}
$('ask').disabled=false;$('chat').scrollTop=$('chat').scrollHeight};
window.processBodySample=async(id,pages)=>{if(!confirm(`Process body sample ${pages} in this same job? Checkpoints for already-processed pages are reused; front-matter pages stay excluded from the body.`))return;const options=(id===selected)?collectOptions('more'):{};const r=await fetch(`/api/jobs/${id}/add-pages`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pages,options})});const d=await r.json();if(!r.ok){alert(d.error);return}moreModelJob=null;await selectJob(id);showView('log')};
async function resumeSelectedJob(forcePreferArchive){if(forcePreferArchive){const _sel=document.querySelector('[data-scope="more"][data-option="archive_ocr_mode"]');if(_sel)_sel.value='prefer'}const options=collectOptions('more');if(forcePreferArchive)options.archive_ocr_mode='prefer';const _cur=(jobs||[]).find(x=>x.id===selected);if(_cur&&_cur.front_matter_sample&&String(options.pages||'')===String(_cur.front_matter_sample.selected_pages||'')){if(!confirm(_cur.front_matter_sample.warning+'\n\nResume reruns the same front-matter pages. OK = rerun front matter anyway; Cancel = use the Process body sample button instead.'))return;options.confirm_front_matter_sample=true}if(options.fresh_restart&&!confirm('Fresh restart will archive old checkpoints and redo everything. Continue?'))return;
const r=await fetch(`/api/jobs/${selected}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({options})});
const d=await r.json();if(!r.ok){alert(d.error);return}moreModelJob=null;toast(forcePreferArchive?'Resumed with Prefer Archive OCR — finished work is kept where checkpoints still match':'Resumed — finished work is kept');selectJob(selected);showView('log')}
$('resume').onclick=()=>resumeSelectedJob(false);
$('resumePreferArchive').onclick=()=>resumeSelectedJob(true);
$('addPages').onclick=async()=>{const pages=$('morePages').value.trim();const options=collectOptions('more');
if(!confirm(`Add pages ${pages||'full book'} to this same job using ${options.model} for new/unfinished pages? Completed checkpoints are kept.`))return;
const r=await fetch(`/api/jobs/${selected}/add-pages`,{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({pages,options})});const d=await r.json();if(!r.ok){alert(d.error);return}
$('morePages').value='';moreModelJob=null;selectJob(selected);showView('log')};
$('goRegenerateImages').onclick=()=>showView('downloads');$('goRegenerateBhavam').onclick=()=>showView('downloads');$('regenAllBhavam').onclick=()=>regenerateBhavam(null);$('stopBhavam').onclick=stopImages;$('regenAllImages').onclick=()=>regenerateImages(null);$('regenCoverImage').onclick=()=>regenerateImages('cover');$('stopImages').onclick=stopImages;$('stopImages2').onclick=stopImages;
$('delete').onclick=async()=>{if(!confirm('Delete this job and its outputs?'))return;
await fetch(`/api/jobs/${selected}/delete`,{method:'POST'});selected=null;toast('Job deleted');loadJobs()};
async function loadAccess(){try{const r=await fetch('/api/access');const d=await r.json();if(window.setCurrentRole)setCurrentRole(d.role);
if(!d.local||!d.code)return;$('accessCard').hidden=false;
const lan=d.urls||[],ts=d.tailscale_urls||[];
const links=list=>list.map(u=>`<div class="copyrow"><a href="${esc(u)}">${esc(u)}</a><button type="button" class="secondary" onclick="navigator.clipboard.writeText('${esc(u)}');toast('Address copied')">Copy</button></div>`).join('');
$('accessInfo').innerHTML=
`<h3 style="margin:8px 0 6px">Same Wi-Fi</h3>`+
(lan.length?links(lan):'<div>No LAN address found — check Wi-Fi.</div>')+
`<h3 style="margin:16px 0 6px">Family over internet (Tailscale)</h3>`+
(ts.length?links(ts)+'<div style="margin-top:6px">Share this private Tailscale address with family after they join Tailscale; they enter the access code below.</div>'
:'<ol style="margin:6px 0 0 20px;padding:0"><li>Install Tailscale on this computer and each family device, and sign in.</li><li>Invite family users or share only this computer in Tailscale admin.</li><li>Keep the computer awake/plugged in and Start Telugu Book running.</li><li>Reopen this page; family opens the Tailscale URL shown here and enters the access code.</li></ol>')+
`<div class="copyrow" style="margin-top:14px">Access code: <b style="font-size:18px;letter-spacing:2px">${esc(d.code)}</b><button type="button" class="secondary" onclick="navigator.clipboard.writeText('${esc(d.code)}');toast('Access code copied')">Copy code</button></div>`}catch(e){}}
$('regenCode').onclick=async()=>{if(!confirm('Regenerate access code? Other devices must enter the new code.'))return;
await fetch('/api/access/regenerate',{method:'POST'});loadAccess()};

// -- Enhancements: queue, pre-check, search/glossary/notes, EPUB/audio, roles --
async function loadQueue(){try{const r=await fetch('/api/queue');const d=await r.json();const q=d.queued||[];
$('queueList').innerHTML=q.length?q.map((id,i)=>{const j=jobs.find(x=>x.id===id);return `<div class="copyrow"><span>${i+1}. ${esc(j?j.title:id)} ${d.running===id?'(running)':''}</span><button type="button" class="secondary" onclick="queueMove('${id}',-1)">↑</button><button type="button" class="secondary" onclick="queueMove('${id}',1)">↓</button><button type="button" class="secondary" onclick="queueCancel('${id}')">Remove</button></div>`}).join(''):'Queue is empty. New books you start will wait here if another book is running.'}catch(e){}}
window.queueMove=async(id,dir)=>{await fetch(`/api/queue/${id}/move`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({direction:dir})});loadQueue();loadJobs()};
window.queueCancel=async id=>{const r=await fetch(`/api/queue/${id}/cancel`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();if(!r.ok)alert(d.error);loadQueue();loadJobs()};
$('precheckBtn').onclick=async()=>{const o=options();const out=$('precheckResult');out.textContent='Pre-checking (no generation)…';
try{let d;if(mode==='youtube'){if(!$('youtubeUrl').value.trim()){out.textContent='Paste a YouTube URL first.';return}const r=await fetch('/api/precheck/youtube',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...o,url:$('youtubeUrl').value.trim()})});d=await r.json();if(!r.ok)throw Error(d.error)}
else if(mode==='website'){const r=await fetch('/api/precheck/website',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:$('websiteUrl').value.trim(),website_crawl:o.website_crawl,website_max_chapters:o.website_max_chapters,model:o.model,workers:o.workers})});d=await r.json();if(!r.ok)throw Error(d.error)}
else if(mode==='local'&&$('pdfFile').files[0]){const fd=new FormData();fd.append('pdf',$('pdfFile').files[0]);fd.append('pages',o.pages||'');fd.append('model',o.model||'');fd.append('workers',o.workers);fd.append('conversion_mode','book');const r=await fetch('/api/precheck/pdf',{method:'POST',body:fd});d=await r.json();if(!r.ok)throw Error(d.error)}
else if(mode==='url'&&$('pdfUrl').value.trim()){const r=await fetch('/api/precheck/pdf-url',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:$('pdfUrl').value.trim()})});d=await r.json();if(!r.ok)throw Error(d.error);const a=(d.precheck||{}).archive||{};if(a.title&&!$('title').value)$('title').value=a.title;if(a.language_hint&&$('sourceLanguage').value==='sanskrit'){$('sourceLanguage').value=a.language_hint;$('sourceLanguage').dispatchEvent(new Event('change'))}}
else{out.textContent='Pre-check works for a PDF file, PDF/archive.org link, Webpage or YouTube source.';return}
const p=d.precheck||{};const rec=p.sample_recommendation||{};let filled='';const _stale15=['1-5','1 - 5','1,2,3,4,5'].includes($('pages').value.trim());if((mode==='local'||mode==='url')&&$('sample').checked&&(!$('pages').value.trim()||(_stale15&&rec.page_spec&&rec.page_spec!=='1-5'))&&rec.page_spec){$('pages').value=rec.page_spec;$('sampleReason').value=rec.reason||'';filled=`<br><b>Pages ${ _stale15?'stale 1-5 replaced with body sample':'auto-filled'}: ${esc(rec.page_spec)}</b> — verify/edit before Process. ${esc(rec.reason||'')}`;updateSummary()}const t=p.time_estimate||{};const chapters=(p.chapters_preview||[]).map(c=>esc(c.title||c.url)).join(' · ');
const ytInfo=p.kind==='youtube'||p.video_count?`${esc(p.title||'')} · ${esc(p.video_count)} video(s) · duration ${esc(p.duration_label||'?')} · captions: ${esc((p.caption_languages||[]).join(', ')||'none listed')} · transcription ${esc(p.transcription?p.transcription.model+' ('+p.transcription.engine+')':'')} · `:'';
out.innerHTML=`<b>Pre-check:</b> ${ytInfo}${p.page_count?esc(p.page_count)+' pages · ':''}${p.chapter_count?esc(p.chapter_count)+' chapters · ':''}about ${esc(p.estimated_units??'?')} verses/paragraphs · estimated ${esc(t.minutes_low??'?')}–${esc(t.minutes_high??'?')} minutes${p.text_layer?' · text layer: '+esc(p.text_layer):''}${p.needs_ocr?' · OCR needed':''}<br>${(p.warnings||[]).map(esc).join('<br>')}${p.sample_recommendation?'<br>Sample: '+esc(p.sample_recommendation.page_spec||'')+' '+esc(p.sample_recommendation.reason||''):''}${filled}${chapters?'<br>Chapters: '+chapters:''}`}catch(e){out.textContent='Pre-check failed: '+e.message}};
$('bookSearchBtn').onclick=async()=>{if(!selected)return;const q=$('verseSearch').value.trim();const r=await fetch(`/api/jobs/${selected}/search?q=${encodeURIComponent(q)}`);const d=await r.json();
$('bookSearchResults').innerHTML=r.ok?((d.results||[]).length?d.results.map(x=>`<div><b>${esc(x.label||x.verse_id)}</b> · ${esc(x.field_label||x.field)} — ${esc(x.snippet||'')}</div>`).join(''):'No matches.'):'Search failed: '+esc(d.error||'')};
$('glossaryBtn').onclick=async()=>{if(!selected)return;const r=await fetch(`/api/jobs/${selected}/glossary`);const d=await r.json();
$('glossaryList').innerHTML=r.ok?('<b>Glossary ('+(d.glossary||[]).length+')</b><br>'+(d.glossary||[]).slice(0,300).map(g=>`${esc(g.word)} = ${esc(g.meaning)} (${esc(g.count)})`).join('<br>')):'Glossary failed: '+esc(d.error||'')};
async function loadNotes(){if(!selected)return;try{const r=await fetch(`/api/jobs/${selected}/notes`);const d=await r.json();
$('notesList').innerHTML=(d.notes||[]).length?'<b>Notes & bookmarks</b><br>'+d.notes.map(n=>`${n.bookmark?'🔖 ':''}<b>${esc(n.author)}</b> · ${esc(n.verse_id)} — ${esc(n.text||'')}`).join('<br>'):''}catch(e){}}
window.addNote=async verseId=>{const text=$('note-'+verseId).value.trim();if(!text)return;const author=$('noteAuthor').value.trim()||localStorage.getItem('noteAuthor')||'Family';localStorage.setItem('noteAuthor',author);
const r=await fetch(`/api/jobs/${selected}/notes`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'add',verse_id:verseId,text,author})});const d=await r.json();if(!r.ok){alert(d.error);return}toast('Note saved');loadNotes()};
window.toggleBookmark=async verseId=>{const author=$('noteAuthor').value.trim()||'Family';const r=await fetch(`/api/jobs/${selected}/notes`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'bookmark',verse_id:verseId,bookmark:true,author})});const d=await r.json();if(!r.ok){alert(d.error);return}toast('Bookmarked');loadNotes()};
$('makeEpub').onclick=async()=>{if(!selected){alert('Select a processed book first');return}const r=await fetch(`/api/jobs/${selected}/epub`,{method:'POST'});const d=await r.json();if(!r.ok){alert(d.error);return}toast('EPUB ready in Downloads');loadJobs()};
async function loadAudio(){if(!selected)return;try{const r=await fetch(`/api/jobs/${selected}/audio`);const d=await r.json();const t=d.tts||{};
$('audioList').innerHTML=(t.available?`Local Telugu voice ready (${esc(t.engine)}).`:'No local Telugu voice found. '+esc(t.setup_hint||''))+'<br>'+((d.files||[]).length?d.files.map(f=>`<div>${esc(f.name)} <audio controls preload="none" src="${esc(f.url)}"></audio> <a href="${esc(f.url)}" download>Download</a></div>`).join(''):'No audio chapters yet.')}catch(e){}}
$('genAudio').onclick=async()=>{if(!selected)return;if(window.Notification&&Notification.permission==='default')Notification.requestPermission();const r=await fetch(`/api/jobs/${selected}/audio/generate`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();if(!r.ok){alert(d.error);return}toast('Generating audio locally…');loadAudio()};
$('stopAudio').onclick=async()=>{if(!selected)return;const r=await fetch(`/api/jobs/${selected}/audio/stop`,{method:'POST'});const d=await r.json();if(!r.ok)alert(d.error);else toast('Stopping audio after current chapter')};
$('regenViewerCode').onclick=async()=>{if(!confirm('Generate a view-only code? Family with it can browse/download/chat but cannot change anything.'))return;
const r=await fetch('/api/access/regenerate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({role:'viewer'})});const d=await r.json();
$('roleCodeOut').innerHTML=r.ok?`View-only code: <b style="letter-spacing:2px">${esc(d.code)}</b> — share privately with family.`:'Failed: '+esc(d.error||'')};

// -- Overall enhancements: Library, analytics, settings, appearance --
// Viewer is read-only in the UI too; the server enforces every mutation.
let currentRole='admin',libraryItems=[],libraryDuplicates=[],libraryViewMode=localStorage.getItem('teluguBookLibraryView')||'cards';
let librarySelected=new Set(),dashEnhAt=0,prevJobStatus={},jobStatusSeeded=false;
function isViewer(){return currentRole==='viewer'}
function setCurrentRole(role){if(role)currentRole=role;document.querySelectorAll('[data-editor-only]').forEach(el=>{el.hidden=isViewer()});document.querySelectorAll('[data-viewer-only]').forEach(el=>{el.hidden=!isViewer()})}
function fmtBytes(n){n=Number(n);if(!isFinite(n)||n<0)return'—';if(n<1024)return n+' B';const u=['KB','MB','GB','TB'];let i=-1;do{n/=1024;i++}while(n>=1024&&i<u.length-1);return n.toFixed(n>=100?0:1)+' '+u[i]}
function fmtDate(v){if(!v)return'';const d=new Date(typeof v==='number'&&v<1e12?v*1000:v);return isNaN(d)?String(v):d.toLocaleString(undefined,{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'})}
function scalarRows(obj,skip){if(!obj||typeof obj!=='object')return'';return Object.entries(obj).filter(([k,v])=>!(skip||[]).includes(k)&&['string','number','boolean'].includes(typeof v)).slice(0,14).map(([k,v])=>`<div class="kv"><span>${esc(k.replace(/_/g,' '))}</span><b>${esc(/bytes|size|storage/i.test(k)&&typeof v==='number'?fmtBytes(v):v)}</b></div>`).join('')}
async function enhJson(url,opts){const r=await fetch(url,opts);let d={};try{d=await r.json()}catch(e){}if(!r.ok)throw Error((d.error||'Request failed')+' (HTTP '+r.status+')');return d}
function libField(it,...keys){for(const k of keys){if(it&&it[k]!==undefined&&it[k]!==null&&it[k]!=='')return it[k];if(it&&it.job&&it.job[k]!==undefined&&it.job[k]!==null&&it.job[k]!=='')return it.job[k]}return''}
function libId(it){return String(libField(it,'id','job_id'))}
function libType(it){const t=String(libField(it,'source_type','type','kind','conversion_mode')||'book');return t==='telugu-text'?'scanned':t}
function libTags(it){const t=libField(it,'tags');return Array.isArray(t)?t:(t?String(t).split(',').map(x=>x.trim()).filter(Boolean):[])}
function isDuplicate(it){if(libField(it,'duplicate','is_duplicate','duplicate_group','duplicate_of'))return true;const id=libId(it);return (libraryDuplicates||[]).some(g=>{const ids=Array.isArray(g)?g:(g.ids||g.job_ids||g.items||[]);return ids.map(x=>String(x&&x.id||x)).includes(id)})}
async function loadLibrary(){const list=$('libraryList');if(!list)return;const q=new URLSearchParams();
 const put=(k,v)=>{if(v)q.set(k,v)};put('q',$('librarySearch').value.trim());put('source_type',$('libraryType').value);put('status',$('libraryStatus').value);put('tag',$('libraryTag').value.trim());put('collection',$('libraryCollection').value.trim());if($('libraryFavorite').checked)q.set('favorite','1');
 try{const d=await enhJson('/api/library?'+q);libraryItems=d.items||d.books||d.jobs||[];libraryDuplicates=d.duplicate_groups||d.duplicates||[];
  if(d.role)setCurrentRole(d.role);
  const meta=d.meta||{};const tags=new Set(meta.tags||[]),cols=new Set(meta.collections||[]);
  libraryItems.forEach(it=>{libTags(it).forEach(t=>tags.add(t));const c=libField(it,'collection');if(c)cols.add(c)});
  $('libraryTagList').innerHTML=[...tags].map(t=>`<option value="${esc(t)}">`).join('');$('libraryCollectionList').innerHTML=[...cols].map(t=>`<option value="${esc(t)}">`).join('');
  renderLibrary();
 }catch(e){list.innerHTML='<div class="empty">Library unavailable: '+esc(e.message)+'</div>'}}
function libraryActions(it){const id=libId(it),fav=!!libField(it,'favorite','favourite'),running=['queued','running','downloading'].includes(libField(it,'status'));
 let h=`<button type="button" class="secondary" onclick="openLibraryItem('${id}')">Open</button>`;
 if(!isViewer())h+=`<button type="button" class="secondary fav-btn" aria-pressed="${fav}" onclick="toggleLibraryFavorite('${id}',${fav?'false':'true'})">${fav?'★ Favourite':'☆ Favourite'}</button><button type="button" class="secondary" onclick="editLibraryTags('${id}')">Edit tags</button><button type="button" class="secondary" onclick="editLibraryCollection('${id}')">Collection</button>`;
 if(running)h+=' <span class="muted">running — cannot delete</span>';return h}
function renderLibrary(){const list=$('libraryList');if(!list)return;
 $('libraryViewCards').setAttribute('aria-pressed',libraryViewMode==='cards');$('libraryViewTable').setAttribute('aria-pressed',libraryViewMode==='table');
 const groups=(libraryDuplicates||[]).filter(g=>g&&(Array.isArray(g)?g.length>1:((g.ids||g.job_ids||g.items||[]).length>1)));
 $('libraryDuplicates').innerHTML=groups.length?`<span class="dup-badge">Duplicates</span> ${groups.length} possible duplicate group(s): `+groups.slice(0,6).map(g=>esc(g.title||g.name||((g.ids||g.job_ids||g.items||g).length+' copies'))).join(' · '):'';
 librarySelected=new Set([...librarySelected].filter(id=>libraryItems.some(it=>libId(it)===id)));updateLibrarySelection();
 if(!libraryItems.length){list.className='lib-grid';list.innerHTML='<div class="empty">No books match. Clear filters or start a New Book.</div>';return}
 const meta=it=>{const tags=libTags(it),col=libField(it,'collection');return `<div class="lib-meta">${esc(libType(it))} · ${esc(libField(it,'status')||'')} · ${esc(fmtDate(libField(it,'updated_at','created_at')))}${libField(it,'size_bytes','total_bytes','bytes')?' · '+fmtBytes(libField(it,'size_bytes','total_bytes','bytes')):''}${col?' · Collection: '+esc(col):''}</div>${tags.map(t=>`<span class="tagchip">${esc(t)}</span>`).join('')}${isDuplicate(it)?' <span class="dup-badge">Possible duplicate</span>':''}`};
 if(libraryViewMode==='table'){list.className='lib-tablewrap';list.innerHTML='<table class="lib-table"><thead><tr><th>Select</th><th>Title</th><th>Details</th><th>Actions</th></tr></thead><tbody>'+libraryItems.map(it=>{const id=libId(it);return `<tr><td><input type="checkbox" class="library-check" value="${id}" ${librarySelected.has(id)?'checked':''} aria-label="Select ${esc(libField(it,'title','name'))}"></td><td class="lib-title">${libField(it,'favorite','favourite')?'★ ':''}${esc(libField(it,'title','name')||'Untitled')}</td><td>${meta(it)}</td><td><div class="lib-actions">${libraryActions(it)}</div></td></tr>`}).join('')+'</tbody></table>'}
 else{list.className='lib-grid';list.innerHTML=libraryItems.map(it=>{const id=libId(it);return `<div class="lib-card ${librarySelected.has(id)?'selected':''}"><label class="check"><input type="checkbox" class="library-check" value="${id}" ${librarySelected.has(id)?'checked':''}> Select</label><div class="lib-title">${libField(it,'favorite','favourite')?'★ ':''}${esc(libField(it,'title','name')||'Untitled')}</div>${meta(it)}<div class="lib-actions">${libraryActions(it)}</div></div>`}).join('')}
 list.querySelectorAll('.library-check').forEach(cb=>cb.onchange=()=>{cb.checked?librarySelected.add(cb.value):librarySelected.delete(cb.value);updateLibrarySelection();cb.closest('.lib-card')?.classList.toggle('selected',cb.checked)})}
function updateLibrarySelection(){$('librarySelectedCount').textContent=librarySelected.size+' selected';const all=$('librarySelectAll');if(all)all.checked=!!libraryItems.length&&librarySelected.size===libraryItems.length}
window.openLibraryItem=async id=>{await selectJob(id);const it=libraryItems.find(x=>libId(x)===id);showView(it&&libType(it)==='scanned'?'scanned':'jobs')};
async function updateLibraryEntry(id,patch){try{await enhJson('/api/library/'+id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(patch)});toast('Library updated');loadLibrary()}catch(e){alert(e.message)}}
window.toggleLibraryFavorite=(id,fav)=>updateLibraryEntry(id,{favorite:fav});
window.editLibraryTags=id=>{const it=libraryItems.find(x=>libId(x)===id);const v=prompt('Tags (comma separated)',libTags(it).join(', '));if(v!==null)updateLibraryEntry(id,{tags:v.split(',').map(x=>x.trim()).filter(Boolean)})};
window.editLibraryCollection=id=>{const it=libraryItems.find(x=>libId(x)===id);const v=prompt('Collection (blank = none)',libField(it,'collection')||'');if(v!==null)updateLibraryEntry(id,{collection:v.trim()})};
async function loadDashboardEnhancements(force){const now=Date.now();if(!force&&now-dashEnhAt<15000)return;dashEnhAt=now;
 try{const a=await enhJson('/api/analytics');const src=a.analytics||a;
  const cards=[['Books',src.total_jobs??src.total_books??src.books??jobs.length],['Finished',src.done??src.completed??jobs.filter(j=>j.status==='done').length],['Running / queued',src.running??jobs.filter(j=>['running','queued','downloading'].includes(j.status)).length],['Failed',src.failed??jobs.filter(j=>['failed','error'].includes(j.status)).length],['Verses / paragraphs',src.total_verses??src.verses??src.units],['Favourites',src.favorites??src.favourites]].filter(([,v])=>v!==undefined&&v!==null);
  $('dashAnalytics').innerHTML=cards.map(([k,v])=>`<div class="enh-card"><div class="enh-num">${esc(v)}</div><div class="muted">${esc(k)}</div></div>`).join('')+(scalarRows(src,['recent_activity','activity','recent','history','eta'])?`<div class="enh-card">${scalarRows(src,['recent_activity','activity','recent','history','eta'])}</div>`:'');
  const act=src.recent_activity||src.activity||src.recent||[...jobs].sort((x,y)=>(y.updated_at||0)-(x.updated_at||0)).slice(0,6).map(j=>({title:j.title,status:j.status,time:j.updated_at}));
  $('dashActivity').innerHTML=(Array.isArray(act)&&act.length)?act.slice(0,6).map(x=>`<div class="kv"><span>${esc(x.title||x.name||x.message||x)}</span><b>${esc(x.status||'')}${x.time||x.updated_at?' · '+esc(fmtDate(x.time||x.updated_at)):''}</b></div>`).join(''):'No activity yet.';
  const eta=src.eta||src.etas||src.job_history||src.history;const running=jobs.find(j=>['running','downloading'].includes(j.status));
  const etaHtml=Array.isArray(eta)?eta.map(x=>`<div class="kv"><span>${esc(x.title||x.id||'Job')} · ${Math.round(x.progress||0)}%</span><b>${x.eta_seconds!=null?'ETA ~'+Math.max(1,Math.round(x.eta_seconds/60))+' min':''}${x.eta_at?' · '+esc(fmtDate(x.eta_at)):''}</b></div>`).join(''):(eta?(typeof eta==='object'?scalarRows(eta):esc(eta)):'');
  $('dashEta').innerHTML=etaHtml+(running?`<div class="kv"><span>Now: ${esc(running.title)}</span><b>${Math.round(running.progress||0)}%${running.eta?' · ETA '+esc(running.eta):''}</b></div>`:'<div>No book running now.</div>')+`<div class="muted">${jobs.length} job(s) in history · ${jobs.filter(j=>j.status==='done').length} finished</div>`;
 }catch(e){$('dashAnalytics').innerHTML='<div class="muted">Analytics unavailable: '+esc(e.message)+'</div>'}
 try{const st=await enhJson('/api/storage');const src=st.storage||st;$('dashStorage').innerHTML=scalarRows(src)||esc(JSON.stringify(src).slice(0,300))||'—';
  const sum=$('storageSummary');if(sum)sum.innerHTML=scalarRows(src)||'Storage report loaded.';
 }catch(e){$('dashStorage').textContent='Storage unavailable: '+e.message}}
async function loadCleanup(){try{const d=await enhJson('/api/cleanup');const cats=d.candidates||d.categories||d.items||[];
  const grouped={};(Array.isArray(cats)?cats:[]).forEach(c=>{const id=typeof c==='string'?c:(c.category||c.id||c.name);if(!id)return;const g=grouped[id]=grouped[id]||{id,label:(c.label||id),bytes:0,count:0,reason:c.reason||c.detail||c.description||''};g.bytes+=Number(c.bytes??c.size_bytes??c.size)||0;g.count++});
  const groups=Object.values(grouped);
  $('cleanupCandidates').innerHTML=groups.length?groups.map(g=>`<label class="check" style="display:block;padding:7px 0"><input type="checkbox" class="cleanup-check" value="${esc(g.id)}"> <b>${esc(g.label)}</b> · ${fmtBytes(g.bytes)} · ${g.count} file(s)${g.reason?' — '+esc(g.reason):''}</label>`).join(''):'Nothing to clean up.';
 }catch(e){$('cleanupCandidates').textContent=isViewer()?'View-only access cannot run cleanup.':'Cleanup unavailable: '+e.message}}
async function loadModelManager(){try{const d=await enhJson('/api/models/manager');if(d.role)setCurrentRole(d.role);const models=d.models||d.items||[];
  $('modelManagerList').innerHTML=(models.length?models.map(m=>{const name=typeof m==='string'?m:(m.name||m.model);const size=m.size_bytes??m.size;const def=(m.default||name===d.default_model)?' · <b>default</b>':(m.recommended?' · <b>recommended'+(m.recommended_role?' ('+esc(m.recommended_role)+')':'')+'</b>':'');return `<div class="kv"><span>${esc(name)}${def}</span><b>${size!==undefined&&size!==null?fmtBytes(size):''}</b></div>`}).join(''):'No Ollama models installed yet.')+(d.default_model?`<p class="muted">Default for new books: <b>${esc(d.default_model)}</b></p>`:'');
  $('modelTestSelect').innerHTML=models.map(m=>{const name=typeof m==='string'?m:(m.name||m.model);return `<option value="${esc(name)}">${esc(name)}</option>`}).join('');
 }catch(e){$('modelManagerList').textContent='Model manager unavailable: '+e.message}}
function captureSettings(kind){if(kind==='scanned'){const byId={};document.querySelectorAll('#view-scanned input[id],#view-scanned select[id],#view-scanned textarea[id]').forEach(el=>{if(el.type==='file'||['scannedSearch','scannedPdfUrl','scannedPages','scanEditorPage','scanSearchQ','scanToolRanges'].includes(el.id))return;byId[el.id]=el.type==='checkbox'?el.checked:el.value});
  return{__by_id:byId,__radio:{scannedQuality:document.querySelector('input[name=scannedQuality]:checked')?.value||'balanced'}}}
 const o=collectOptions('new');['title','subtitle','source_note','introduction','pages','sample','max_verses'].forEach(k=>delete o[k]);return o}
function applySettings(kind,settings,quiet){if(!settings||typeof settings!=='object')return;
 if(kind==='scanned'||settings.__by_id){Object.entries(settings.__by_id||{}).forEach(([id,v])=>{const el=$(id);if(!el)return;if(el.type==='checkbox')el.checked=!!v;else{ensureOption(el,v);el.value=v}});
  const q=settings.__radio&&settings.__radio.scannedQuality;if(q)document.querySelectorAll('input[name=scannedQuality]').forEach(r=>r.checked=r.value===q);
  if(!quiet){showView('scanned');toast('Scanned preset applied')}return}
 setOptions('new',settings);if(!quiet){showView('new');toast('Preset applied to New Book')}}
async function loadPresets(){try{const d=await enhJson('/api/presets');if(d.role)setCurrentRole(d.role);const presets=d.presets||[];
  window._presets=presets;
  $('presetList').innerHTML=presets.length?presets.map((p,i)=>`<div class="kv"><span><b>${esc(p.name)}</b> · ${esc(p.kind||'new')}</span><span><button type="button" class="secondary" onclick="applyPreset(${i})">Apply</button> ${isViewer()?'':`<button type="button" class="secondary" onclick="deletePreset(${i})">Delete</button>`}</span></div>`).join(''):'No presets yet.';
 }catch(e){$('presetList').textContent='Presets unavailable: '+e.message}}
window.applyPreset=i=>{const p=(window._presets||[])[i];if(p)applySettings(p.kind||'new',p.settings||p.options||{})};
window.deletePreset=async i=>{const p=(window._presets||[])[i];if(!p||!confirm('Delete preset "'+p.name+'"?'))return;
 try{await enhJson('/api/presets/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:p.name,kind:p.kind||'new'})});toast('Preset deleted');loadPresets()}catch(e){alert(e.message)}};
function rememberLastSettings(){try{localStorage.setItem('teluguBookLastNewSettings',JSON.stringify(captureSettings('new')));localStorage.setItem('teluguBookLastScannedSettings',JSON.stringify(captureSettings('scanned')))}catch(e){}}
function restoreLastSettings(){try{const n=JSON.parse(localStorage.getItem('teluguBookLastNewSettings')||'null');if(n)setOptions('new',n);
 const sc=JSON.parse(localStorage.getItem('teluguBookLastScannedSettings')||'null');if(sc&&sc.__by_id){const keep=libraryViewMode;applySettings('scanned',sc,true)}}catch(e){}}
function applyAppearance(){const theme=localStorage.getItem('teluguBookTheme')||'light',font=localStorage.getItem('teluguBookFontSize')||'normal',contrast=localStorage.getItem('teluguBookContrast')==='1';
 const dark=theme==='dark'||(theme==='system'&&window.matchMedia&&matchMedia('(prefers-color-scheme: dark)').matches);
 document.body.classList.toggle('dark',dark);document.body.classList.toggle('font-large',font==='large');document.body.classList.toggle('font-xlarge',font==='xlarge');document.body.classList.toggle('high-contrast',contrast);
 if($('appearanceTheme')){$('appearanceTheme').value=theme;$('appearanceFont').value=font;$('appearanceContrast').checked=contrast}
 updateNotificationStatus()}
function updateNotificationStatus(){const el=$('notificationStatus');if(!el)return;el.textContent=!window.Notification?' Browser notifications are not supported here.':Notification.permission==='granted'?' Notifications on.':Notification.permission==='denied'?' Blocked in browser settings.':' Not enabled yet.'}
function detectJobTransitions(list){const next={};(list||[]).forEach(j=>{next[j.id]=j.status;const prev=prevJobStatus[j.id];
  if(jobStatusSeeded&&prev&&prev!==j.status&&['done','failed','error'].includes(j.status)){
   const done=j.status==='done';toast((done?'Finished: ':'Failed: ')+j.title);
   // Selected-job completion already notifies via the live event stream.
   if(!(done&&j.id===selected)&&localStorage.getItem('teluguBookNotify')==='1'&&window.Notification&&Notification.permission==='granted')new Notification(done?'Telugu book ready':'Telugu book failed',{body:j.title})}});
 prevJobStatus=next;jobStatusSeeded=true}
async function loadTelemetry(){const el=$('telemetrySummary');if(!el)return;try{const d=await enhJson('/api/telemetry');const t=d.telemetry||{};if(!t.available){el.textContent='Telemetry DB unavailable; per-book token totals still show from token_usage.json.';return}
 const lib=t.library||{},today=t.today||{},tr=lib.translation||{},ch=lib.chat||{},tt=today.translation||{};
 const rows=(list,label)=>list&&list.length?`<h3>${label}</h3>`+list.slice(0,8).map(r=>`<div class="kv"><span>${esc(r.model||r.stage||'')} · ${esc(r.category||'')}</span><b>${Number(r.total_tokens||0).toLocaleString()} tokens · ${Number(r.calls||0).toLocaleString()} calls</b></div>`).join(''):'';
 el.innerHTML=`<div class="kv"><span>Translation tokens (all books)</span><b>${Number(tr.total_tokens||0).toLocaleString()}</b></div>`
 +`<div class="kv"><span>Translation tokens today</span><b>${Number(tt.total_tokens||0).toLocaleString()}</b></div>`
 +`<div class="kv"><span>Chat tokens (separate)</span><b>${Number(ch.total_tokens||0).toLocaleString()}</b></div>`
 +`<div class="kv"><span>Books tracked</span><b>${Number(t.recorded_books||0)} of ${Number(t.books||0)}${t.partial_books?` (${t.partial_books} since tracking started)`:''}</b></div>`
 +`<div class="kv"><span>Telemetry DB size</span><b>${fmtBytes(t.db_size_bytes||0)} · schema v${esc(t.schema_version||'')} · ${t.integrity_ok?'integrity OK':'integrity check failed'}</b></div>`
 +rows(t.by_model,'By model')+rows(t.by_stage,'By stage');
}catch(e){el.textContent='Token telemetry unavailable: '+e.message}}

/* ---------- Telemetry Viewer ---------- */
let telPage=1,telPayload=null,telTimer=null,telPendingBook='';const telExpandedBooks=new Set();
function telParams(){const p=new URLSearchParams();const vals={range:$('telRange').value,from:$('telFrom').value,to:$('telTo').value,book:$('telBook').value,model:$('telModel').value,stage:$('telStage').value,category:$('telCategory').value,status:$('telStatus').value,q:$('telSearch').value.trim(),sort:$('telSort').value,book_sort:$('telBookSort').value,page_size:$('telPageSize').value,page:String(telPage)};
 Object.entries(vals).forEach(([k,v])=>{if(v&&!(k==='range'&&v==='all'))p.set(k,v)});if(vals.range!=='custom'){p.delete('from');p.delete('to')}return p}
function telSetOptions(id,values,allLabel,labelFn){const el=$(id),cur=el.value;el.innerHTML=`<option value="">${esc(allLabel)}</option>`+(values||[]).map(v=>{const val=typeof v==='object'?v.job_id:v;const lab=labelFn?labelFn(v):String(v);return `<option value="${esc(val)}">${esc(lab)}</option>`}).join('');if([...el.options].some(o=>o.value===cur))el.value=cur}
function telCard(label,value,note){return `<div class="tel-card"><small>${esc(label)}</small><b>${esc(value)}</b><span>${esc(note||'')}</span></div>`}
function telTable(headers,rows,empty){if(!rows.length)return `<div class="empty">${esc(empty)}</div>`;
 return `<div class="tel-tablewrap"><table class="tel-table"><thead><tr>${headers.map(h=>`<th${h.num?' class="num"':''}>${esc(h.label)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`}
function telDailySvg(rows){if(!rows.length)return '<div class="empty">No token usage in this filter yet.</div>';
 const max=Math.max(...rows.map(r=>Number(r.total_tokens||0)),1),w=Math.max(640,rows.length*34),h=230,base=195,bw=Math.min(24,(w-50)/rows.length*.62);
 const bars=rows.map((r,i)=>{const x=35+i*((w-50)/rows.length),ph=Number(r.prompt_tokens||0)/max*160,oh=Number(r.output_tokens||0)/max*160;
  return `<g class="tel-bar" tabindex="0" role="button" aria-label="${esc(r.day)} ${fmtTokens(r.total_tokens)} tokens" onclick="telDrillDay('${esc(r.day)}')"><title>${esc(r.day)}: prompt ${fmtTokens(r.prompt_tokens)}, output ${fmtTokens(r.output_tokens)}, total ${fmtTokens(r.total_tokens)}, ${fmtTokens(r.calls)} calls</title><rect x="${x}" y="${base-ph}" width="${bw}" height="${ph}" fill="var(--blue)"></rect><rect x="${x}" y="${base-ph-oh}" width="${bw}" height="${oh}" fill="var(--gold)"></rect><text x="${x+bw/2}" y="${base+16}" text-anchor="middle" font-size="10" fill="currentColor">${esc(String(r.day).slice(5))}</text></g>`}).join('');
 return `<svg class="tel-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Daily prompt and output tokens, stacked bars. Click a day to filter."><line x1="30" y1="${base}" x2="${w-10}" y2="${base}" stroke="currentColor" opacity=".35"/>${bars}</svg>`}
function telHBars(rows,key,drill){if(!rows.length)return '<div class="empty">No data in this filter yet.</div>';
 const max=Math.max(...rows.map(r=>Number(r.total_tokens||0)),1);
 return '<div class="tel-hbars">'+rows.slice(0,12).map(r=>{const name=String(r[key]||'unknown'),pw=Number(r.prompt_tokens||0)/max*100,ow=Number(r.output_tokens||0)/max*100;
  return `<button type="button" class="tel-hbar" title="${esc(name)}: prompt ${fmtTokens(r.prompt_tokens)}, output ${fmtTokens(r.output_tokens)}, total ${fmtTokens(r.total_tokens)}" onclick="${drill}('${esc(name.replaceAll("'","\\'"))}')"><span>${esc(name)}</span><span class="track"><span class="prompt" style="width:${pw}%"></span><span class="output" style="width:${ow}%"></span></span><b>${fmtTokens(r.total_tokens)}</b></button>`}).join('')+'</div>'}
window.telDrillBook=id=>{$('telBook').value=id;telPage=1;loadTelemetryViewer()};
window.telDrillModel=name=>{$('telModel').value=name;telPage=1;loadTelemetryViewer()};
window.telDrillStage=name=>{$('telStage').value=name;telPage=1;loadTelemetryViewer()};
window.telDrillDay=day=>{$('telRange').value='custom';$('telFrom').value=day;$('telTo').value=day;telSyncCustom();telPage=1;loadTelemetryViewer()};
window.openTelemetryForBook=id=>{telPendingBook=id;telPage=1;showView('telemetry');
 if(telPayload&&[...$('telBook').options].some(o=>o.value===id)){$('telBook').value=id;telPendingBook='';loadTelemetryViewer()}};
function telSyncCustom(){const custom=$('telRange').value==='custom';$('telFromWrap').hidden=!custom;$('telToWrap').hidden=!custom}

function telPrettyStage(name){return String(name||'unknown').replaceAll('_',' ')}
function telBookSection(r){
 const tr=r.translation||{},chat=r.chat||{},total=Number(tr.total_tokens||0),prompt=Number(tr.prompt_tokens||0),output=Number(tr.output_tokens||0);
 const title=r.title||r.job_id,initial=esc(String(title).trim().slice(0,1).toUpperCase()||'📖');
 const cover=r.cover_url?`<img src="${esc(r.cover_url)}" alt="" loading="lazy" onerror="this.remove()">`:initial;
 const source=[r.source_type,r.source_language,r.conversion_mode].filter(Boolean).join(' · ');
 const history=r.history_label||(r.recorded?'Complete':'Not recorded');
 const poTotal=Math.max(prompt+output,1),pw=prompt/poTotal*100,ow=output/poTotal*100;
 const stages=(r.by_stage||[]).slice(0,4),stageMax=Math.max(...stages.map(x=>Number(x.total_tokens||0)),1);
 const stageBars=stages.length?stages.map(x=>`<div class="tel-stage-row"><span>${esc(telPrettyStage(x.stage))}</span><span class="track"><span class="prompt" style="width:${Number(x.prompt_tokens||0)/stageMax*100}%"></span><span class="output" style="width:${Number(x.output_tokens||0)/stageMax*100}%"></span></span><b>${fmtTokens(x.total_tokens)}</b></div>`).join(''):'<div class="muted">No stage usage recorded.</div>';
 const models=(r.by_model||[]).slice(0,4);
 const modelChips=models.length?models.map(x=>`<span class="tel-chip" title="${esc(x.backend||'')}">${esc(x.model||'unknown')} · ${fmtTokens(x.total_tokens)}</span>`).join(''):'<span class="muted">No model usage recorded.</span>';
 const daily=(r.daily||[]).slice(-30),dayMax=Math.max(...daily.map(x=>Number(x.total_tokens||0)),1);
 const spark=daily.length?`<div class="tel-spark" role="img" aria-label="Daily translation tokens for ${esc(title)}">${daily.map(x=>`<i title="${esc(x.day)}: ${fmtTokens(x.total_tokens)} tokens" style="height:${Math.max(4,Number(x.total_tokens||0)/dayMax*100)}%"></i>`).join('')}</div><div class="tel-po-labels"><span>${esc(daily[0].day||'')}</span><span>${esc(daily[daily.length-1].day||'')}</span></div>`:'<div class="muted">No daily usage recorded.</div>';
 const runRows=(r.runs||[]).map(x=>`<div><b>${esc(x.operation||'run')}</b> · ${esc(x.status||'')} · ${fmtTokens(x.total_tokens)} tokens · ${fmtTokens(x.calls)} calls<br><span class="muted">${esc(x.started_at||'')} ${x.main_model?'· '+esc(x.main_model):''}</span></div>`).join('')||'<div class="muted">No runs recorded.</div>';
 const callRows=(r.recent_calls||[]).map(x=>`<div><b>${fmtTokens(x.total_tokens)} tokens</b> · ${esc(telPrettyStage(x.stage))}${x.unit_ref?' · '+esc(x.unit_type||'unit')+' '+esc(x.unit_ref):''} · ${esc(x.model||'')}<br><span class="muted">${esc(x.ts||'')} · prompt ${fmtTokens(x.prompt_tokens)} · output ${fmtTokens(x.output_tokens)} · ${esc(x.status||'')}</span></div>`).join('')||'<div class="muted">No recent calls recorded.</div>';
 const expanded=telExpandedBooks.has(r.job_id)?' open':'';
 return `<article class="tel-book-section" data-book-section="${esc(r.job_id)}">
  <div class="tel-book-head"><div class="tel-book-cover" aria-hidden="true">${cover}</div><div>
   <div class="tel-book-title">${esc(title)}</div>
   <div class="tel-book-meta">${r.status?`<span class="tel-chip">${esc(r.status)}</span>`:''}${source?`<span class="tel-chip">${esc(source)}</span>`:''}<span class="tel-chip${history==='Complete'?'':' warn'}">${esc(history)}</span></div>
   <div class="tel-book-total"><small>Translation tokens</small>${r.recorded?fmtTokens(total):'Not recorded'}</div>
  </div></div>
  <div class="tel-share" title="${fmtTokens(r.share_percent||0)}% of filtered translation tokens"><i style="width:${Math.min(100,Number(r.share_percent||0))}%"></i></div>
  <div class="tel-po-labels"><span>${fmtTokens(r.share_percent||0)}% of library translation</span><span>Last used ${esc(tr.last_call_at||r.last_call_at||'—')}</span></div>
  <div class="tel-po-bar" role="img" aria-label="Prompt ${fmtTokens(prompt)} tokens, output ${fmtTokens(output)} tokens"><span class="prompt" style="width:${pw}%"></span><span class="output" style="width:${ow}%"></span></div>
  <div class="tel-po-labels"><span>Prompt ${fmtTokens(prompt)}</span><span>Output ${fmtTokens(output)}</span></div>
  <div class="tel-book-stats">
   <div><small>Calls</small><b>${fmtTokens(tr.calls)}</b></div>
   <div><small>Avg / call</small><b>${fmtTokens(tr.avg_tokens_per_call)}</b></div>
   <div><small>Output speed</small><b>${tr.output_tokens_per_second?fmtTokens(tr.output_tokens_per_second)+' tok/s':'—'}</b></div>
   <div><small>Chat separate</small><b>${fmtTokens(chat.total_tokens)}</b></div>
  </div>
  <div class="tel-mini-title">By stage</div><div class="tel-stage-bars">${stageBars}</div>
  <div class="tel-mini-title">Models</div><div class="tel-model-chips">${modelChips}</div>
  <div class="tel-mini-title">Daily translation tokens</div>${spark}
  <details class="tel-book-expand" data-tel-expand="${esc(r.job_id)}"${expanded} ontoggle="telToggleBook(this)">
   <summary>Book detail — runs &amp; recent calls</summary>
   <div class="tel-mini-title">Recent runs</div><div class="tel-detail-list">${runRows}</div>
   <div class="tel-mini-title">Recent translation calls</div><div class="tel-detail-list">${callRows}</div>
   <button type="button" class="secondary" onclick="telDrillBook('${esc(r.job_id)}')">Open full filtered detail</button>
  </details>
 </article>`}
window.telToggleBook=el=>{if(el.open)telExpandedBooks.add(el.dataset.telExpand);else telExpandedBooks.delete(el.dataset.telExpand)};
function renderTelBookSections(t){
 const q=($('telBookSearch').value||'').trim().toLowerCase(),sort=$('telBookSort').value;
 let rows=[...(t.book_sections||[])];
 if(q)rows=rows.filter(r=>[r.title,r.job_id,r.status,r.source_type,r.source_language,r.conversion_mode,r.history_label].filter(Boolean).join(' ').toLowerCase().includes(q));
 if(sort==='recent')rows.sort((a,b)=>String((b.translation||{}).last_call_at||'').localeCompare(String((a.translation||{}).last_call_at||'')));
 else if(sort==='name')rows.sort((a,b)=>String(a.title||a.job_id).localeCompare(String(b.title||b.job_id)));
 else rows.sort((a,b)=>Number((b.translation||{}).total_tokens||0)-Number((a.translation||{}).total_tokens||0));
 $('telBookCount').textContent=rows.length?`${fmtTokens(rows.length)} book section${rows.length===1?'':'s'}`:'';
 $('telBookSections').innerHTML=rows.length?rows.map(telBookSection).join(''):'<div class="empty">No book sections match. Process or resume a book with this build, or clear the book search/filters.</div>'}
function renderTelemetryViewer(t){telPayload=t;const f=t.facets||{};
 telSetOptions('telBook',f.books||[],'All books',b=>(b.title||b.job_id)+(b.recorded?'':' (Not recorded)'));
 telSetOptions('telModel',f.models||[],'All models');telSetOptions('telStage',f.stages||[],'All stages');telSetOptions('telStatus',f.statuses||[],'All statuses');
 const fl=t.filters||{};if(fl.book)$('telBook').value=fl.book;if(telPendingBook&&[...$('telBook').options].some(o=>o.value===telPendingBook)){$('telBook').value=telPendingBook;telPendingBook='';setTimeout(loadTelemetryViewer,0);return}if(fl.model)$('telModel').value=fl.model;if(fl.stage)$('telStage').value=fl.stage;if(fl.status)$('telStatus').value=fl.status;
 const p=telParams();$('telExportCsv').href='/api/telemetry/export.csv?'+p.toString();$('telExportJson').href='/api/telemetry/export.json?'+p.toString();
 if(!t.available){$('telStatusLine').textContent='Telemetry DB unavailable; per-book totals still show from token_usage.json on My Books.';$('telCards').innerHTML='';$('telBookSections').innerHTML='<div class="empty">Telemetry DB unavailable.</div>';$('telBookCount').textContent='';return}
 const s=t.summary||{},per=t.periods||{},cat=t.category_totals||{},db=t.db||{},meta=t.books_meta||{};
 const catLabel=fl.category==='chat'?'Chat tokens':fl.category==='all'?'Translation + chat tokens':'Translation tokens';
 $('telStatusLine').textContent=s.calls?`Showing ${fmtTokens(s.calls)} calls · ${fmtTokens(s.books)} book(s) · last call ${s.last_call_at||'—'}`:'No token usage matches these filters. Books processed before tracking show Not recorded below.';
 $('telCards').innerHTML=[
  telCard('Translation tokens',fmtTokens((cat.translation||{}).total_tokens),`${fmtTokens((cat.translation||{}).prompt_tokens)} prompt + ${fmtTokens((cat.translation||{}).output_tokens)} output`),
  telCard('LLM calls',fmtTokens(s.calls),`${fmtTokens(s.avg_tokens_per_call)} avg tokens/call`),
  telCard('Today',fmtTokens((per.today||{}).total_tokens),'Same filters, today only'),
  telCard('Last 7 days',fmtTokens((per.last_7_days||{}).total_tokens),'Same filters'),
  telCard('Chat tokens (separate)',fmtTokens((cat.chat||{}).total_tokens),`${fmtTokens((cat.chat||{}).calls)} chat calls`),
  telCard('Books tracked',`${fmtTokens(meta.recorded_books)} of ${fmtTokens(meta.books)}`,meta.partial_books?`${fmtTokens(meta.partial_books)} since tracking started`:'Complete history where recorded'),
 ].join('');
 const detail=t.book_detail;
 $('telBookDetail').innerHTML=detail?`<div class="summarybox"><b>Book detail: ${esc(detail.book.title||detail.book.job_id)}</b> — ${fmtTokens(detail.summary.total_tokens)} tokens · ${fmtTokens(detail.summary.calls)} calls · ${esc(detail.book.history_label)} · last used ${esc(detail.book.last_call_at||'—')}<br><span class="muted">Daily, model, stage, runs and recent calls below are filtered to this book. Clear filters to return to all books.</span></div>`:'';
 renderTelBookSections(t);
 $('telDailyChart').innerHTML=telDailySvg(t.daily||[]);
 $('telModelChart').innerHTML=telHBars(t.by_model||[],'model','telDrillModel');
 $('telStageChart').innerHTML=telHBars(t.by_stage||[],'stage','telDrillStage');
 $('telDbInfo').innerHTML=`<div class="kv"><span>Database</span><b>web-data/telemetry.db</b></div><div class="kv"><span>Size</span><b>${fmtBytes(db.size_bytes||0)}</b></div><div class="kv"><span>Schema / integrity</span><b>v${esc(db.schema_version||'')} · ${db.integrity_ok?'OK':'check failed'}</b></div><div class="kv"><span>Books tracked</span><b>${fmtTokens(meta.recorded_books)} of ${fmtTokens(meta.books)}${meta.partial_books?` (${fmtTokens(meta.partial_books)} since tracking started)`:''}</b></div><p class="muted">Aggregates are read-only for view-only access. Export is editor/admin only. No prompt/response text exists in the DB.</p>`;
 $('telBooksTable').innerHTML=telTable(
  [{label:'Book'},{label:'Total',num:1},{label:'Prompt',num:1},{label:'Output',num:1},{label:'Calls',num:1},{label:'History'},{label:'Last used'}],
  (t.by_book||[]).map(r=>`<tr><td><button type="button" class="tel-link" onclick="telDrillBook('${esc(r.job_id)}')">${esc(r.title||r.job_id)}</button><div class="muted">${esc(r.source_language||'')} ${esc(r.conversion_mode||'')}</div></td><td class="num"><b>${r.recorded?fmtTokens(r.total_tokens):'Not recorded'}</b></td><td class="num">${fmtTokens(r.prompt_tokens)}</td><td class="num">${fmtTokens(r.output_tokens)}</td><td class="num">${fmtTokens(r.calls)}</td><td>${esc(r.history_label||'')}</td><td>${esc(r.last_call_at||'—')}</td></tr>`),
  'No books in telemetry DB yet. Process or resume a book with this build.');
 const groupTable=(rows,key,drill)=>telTable(
  [{label:key==='model'?'Model':'Stage'},{label:'Total',num:1},{label:'Prompt',num:1},{label:'Output',num:1},{label:'Calls',num:1}],
  rows.map(r=>`<tr><td><button type="button" class="tel-link" onclick="${drill}('${esc(String(r[key]||'').replaceAll("'","\\'"))}')">${esc(r[key]||'unknown')}</button>${r.backend?`<div class="muted">${esc(r.backend)}</div>`:''}</td><td class="num"><b>${fmtTokens(r.total_tokens)}</b></td><td class="num">${fmtTokens(r.prompt_tokens)}</td><td class="num">${fmtTokens(r.output_tokens)}</td><td class="num">${fmtTokens(r.calls)}</td></tr>`),
  'No data in this filter yet.');
 $('telModelsTable').innerHTML=groupTable(t.by_model||[],'model','telDrillModel');
 $('telStagesTable').innerHTML=groupTable(t.by_stage||[],'stage','telDrillStage');
 $('telRunsTable').innerHTML=telTable(
  [{label:'Started'},{label:'Book'},{label:'Operation / status'},{label:'Models'},{label:'Total',num:1},{label:'Calls',num:1}],
  (t.runs||[]).map(r=>`<tr><td>${esc(r.started_at||'')}<div class="muted">${esc(r.finished_at||'running / interrupted')}</div></td><td><button type="button" class="tel-link" onclick="telDrillBook('${esc(r.job_id)}')">${esc(r.book_title||r.job_id)}</button></td><td>${esc(r.operation||'')} · ${esc(r.status||'')}<div class="muted">${esc(r.build||'')}</div></td><td>${esc(r.main_model||'')}${r.correction_model?`<div class="muted">correction: ${esc(r.correction_model)}</div>`:''}</td><td class="num"><b>${fmtTokens(r.total_tokens)}</b></td><td class="num">${fmtTokens(r.calls)}</td></tr>`),
  'No runs recorded yet.');
 const calls=t.calls||{items:[],page:1,pages:1,total:0};telPage=calls.page||1;
 $('telCallsTable').innerHTML=telTable(
  [{label:'Time'},{label:'Book'},{label:'Stage / unit'},{label:'Model'},{label:'Prompt',num:1},{label:'Output',num:1},{label:'Total',num:1},{label:'Duration',num:1},{label:'Status'}],
  (calls.items||[]).map(r=>`<tr><td>${esc(r.ts||'')}<div class="muted">${esc(r.category||'')} · ${esc(r.source||'')}</div></td><td><button type="button" class="tel-link" onclick="telDrillBook('${esc(r.job_id)}')">${esc(r.book_title||r.job_id)}</button></td><td>${esc(String(r.stage||'').replaceAll('_',' '))}${r.unit_ref?`<div class="muted">${esc(r.unit_type||'unit')} ${esc(r.unit_ref)}</div>`:''}</td><td>${esc(r.model||'')}<div class="muted">${esc(r.backend||'')}</div></td><td class="num">${fmtTokens(r.prompt_tokens)}</td><td class="num">${fmtTokens(r.output_tokens)}</td><td class="num"><b>${fmtTokens(r.total_tokens)}</b>${r.call_count>1?`<div class="muted">${fmtTokens(r.call_count)} imported calls</div>`:''}</td><td class="num">${r.duration_seconds==null?'—':Number(r.duration_seconds).toFixed(1)+'s'}</td><td>${esc(r.status||'')}</td></tr>`),
  'No LLM calls match these filters.');
 $('telPageInfo').textContent=`Page ${fmtTokens(calls.page)} of ${fmtTokens(calls.pages)} · ${fmtTokens(calls.total)} call rows`;
 $('telPrev').disabled=calls.page<=1;$('telNext').disabled=calls.page>=calls.pages;
 setCurrentRole(currentRole)}
async function loadTelemetryViewer(){const el=$('telStatusLine');if(!el)return;
 try{const d=await enhJson('/api/telemetry/viewer?'+telParams().toString());renderTelemetryViewer(d.viewer||d.telemetry||{})}
 catch(e){el.textContent='Telemetry Viewer unavailable: '+e.message}}
window.loadTelemetryViewer=loadTelemetryViewer;
(function initTelemetryViewer(){let debounce=null;
 const reload=()=>{telPage=1;clearTimeout(debounce);debounce=setTimeout(loadTelemetryViewer,180)};
 ['telRange','telFrom','telTo','telBook','telModel','telStage','telCategory','telStatus','telSort','telPageSize','telBookSort'].forEach(id=>$(id).addEventListener('change',()=>{telSyncCustom();reload()}));
 $('telSearch').addEventListener('input',reload);
 $('telBookSearch').addEventListener('input',()=>{if(telPayload)renderTelBookSections(telPayload)});
 $('telRefresh').onclick=loadTelemetryViewer;
 $('telClear').onclick=()=>{$('telRange').value='all';$('telFrom').value='';$('telTo').value='';$('telBook').value='';$('telModel').value='';$('telStage').value='';$('telCategory').value='translation';$('telStatus').value='';$('telSearch').value='';$('telBookSearch').value='';$('telBookSort').value='tokens';$('telSort').value='ts';telSyncCustom();telPage=1;loadTelemetryViewer()};
 $('telPrev').onclick=()=>{if(telPage>1){telPage--;loadTelemetryViewer()}};
 $('telNext').onclick=()=>{telPage++;loadTelemetryViewer()};
 telTimer=setInterval(()=>{if(!$('view-telemetry').hidden&&$('telAutoRefresh').checked&&jobs.some(j=>['running','downloading'].includes(j.status)))loadTelemetryViewer()},10000);
 telSyncCustom()})();

function loadSettingsEnhancements(){loadCleanup();loadModelManager();loadTelemetry();loadPresets();loadDashboardEnhancements(true);setCurrentRole(currentRole)}
(function initEnhancements(){
 let libTimer=null;const reloadLib=()=>{clearTimeout(libTimer);libTimer=setTimeout(loadLibrary,250)};
 ['librarySearch','libraryTag','libraryCollection'].forEach(id=>$(id).addEventListener('input',reloadLib));
 ['libraryType','libraryStatus','libraryFavorite'].forEach(id=>$(id).addEventListener('change',loadLibrary));
 $('libraryRefresh').onclick=loadLibrary;
 $('librarySelectAll').onchange=e=>{librarySelected=e.target.checked?new Set(libraryItems.map(libId)):new Set();renderLibrary()};
 $('libraryViewCards').onclick=()=>{libraryViewMode='cards';localStorage.setItem('teluguBookLibraryView','cards');renderLibrary()};
 $('libraryViewTable').onclick=()=>{libraryViewMode='table';localStorage.setItem('teluguBookLibraryView','table');renderLibrary()};
 $('libraryBulkExport').onclick=async()=>{if(!librarySelected.size)return alert('Select at least one book first');
  try{const r=await fetch('/api/jobs/bulk-export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:[...librarySelected]})});
   if(!r.ok){const d=await r.json().catch(()=>({}));throw Error(d.error||'Export failed')}
   const a=document.createElement('a');a.href=URL.createObjectURL(await r.blob());a.download='telugu-books-export.zip';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),4000);toast('Bulk export downloaded')}catch(e){alert(e.message)}};
 $('libraryBulkDelete').onclick=async()=>{if(!librarySelected.size)return alert('Select at least one book first');
  if(!confirm('Delete '+librarySelected.size+' selected book(s) and their outputs? Running books are skipped.'))return;
  try{const d=await enhJson('/api/jobs/bulk-delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:[...librarySelected]})});
   toast('Deleted '+(d.deleted||[]).length+' book(s)'+((d.skipped||[]).length?', skipped '+(d.skipped||[]).length+' running/missing':''));librarySelected.clear();loadLibrary();loadJobs()}catch(e){alert(e.message)}};
 document.querySelectorAll('[data-settings-tab]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-settings-tab]').forEach(x=>x.setAttribute('aria-selected',x===b));document.querySelectorAll('[data-settings-panel]').forEach(p=>p.hidden=p.dataset.settingsPanel!==b.dataset.settingsTab)});
 $('runDiagnostics').onclick=async()=>{const out=$('diagnosticsResult');out.textContent='Running diagnostics…';
  try{const d=await enhJson('/api/diagnostics');const checks=d.checks||d.items||[];
   out.innerHTML=(Array.isArray(checks)&&checks.length?checks.map(c=>`<div class="${c.ok?'ok':c.optional?'muted':'bad'}">${c.ok?'✓':c.optional?'⚠':'✗'} <b>${esc(c.label||c.name||'Check')}</b> · ${esc(c.detail||c.message||'')}${!c.ok&&(c.fix||c.guidance||c.hint)?'<br>Fix: '+esc(c.fix||c.guidance||c.hint):''}</div>`).join(''):'')+(scalarRows(d,['checks','items'])?'<div style="margin-top:10px">'+scalarRows(d,['checks','items'])+'</div>':'')||'Diagnostics finished.'}
  catch(e){out.textContent='Diagnostics failed: '+e.message}};
 $('restoreBackup').onclick=async()=>{const f=$('restoreFile').files[0];if(!f)return alert('Choose a backup ZIP first');
  if(!confirm('Restore this backup? Current books/settings will be replaced.'))return;
  const fd=new FormData();fd.append('backup',f);$('restoreResult').textContent='Restoring…';
  try{const d=await enhJson('/api/restore',{method:'POST',body:fd});$('restoreResult').textContent='Restore complete. '+(d.jobs!==undefined?d.jobs+' job(s) now in Library.':'');toast('Backup restored');loadJobs();loadLibrary()}catch(e){$('restoreResult').textContent='Restore failed: '+e.message}};
 $('refreshStorage').onclick=()=>{loadCleanup();loadDashboardEnhancements(true)};
 const rt=$('refreshTelemetry');if(rt)rt.onclick=loadTelemetry;
 $('runCleanup').onclick=async()=>{const cats=[...document.querySelectorAll('.cleanup-check:checked')].map(x=>x.value);
  if(!cats.length)return alert('Choose at least one cleanup category');
  if(!confirm('Clean selected categories? This deletes those files.'))return;
  try{const d=await enhJson('/api/cleanup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({categories:cats})});
   $('cleanupResult').innerHTML='Cleanup done. '+scalarRows(d);toast('Cleanup done');loadCleanup();loadDashboardEnhancements(true)}catch(e){alert(e.message)}};
 $('testModel').onclick=async()=>{const model=$('modelTestSelect').value;if(!model)return alert('No model to test');
  $('modelTestResult').textContent='Testing '+model+' locally (tiny request)…';$('testModel').disabled=true;
  try{const d=await enhJson('/api/models/test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model,timeout:30})});
   $('modelTestResult').textContent=d.ok?`✓ ${d.model} replied "${d.reply||'OK'}" in ${d.seconds}s.`:`✗ ${d.model}: ${d.error||'no reply'} (${d.seconds}s)`}
  catch(e){$('modelTestResult').textContent='Test failed: '+e.message}finally{$('testModel').disabled=false}};
 $('savePreset').onclick=async()=>{const name=$('presetName').value.trim(),kind=$('presetKind').value;
  if(!name)return alert('Give the preset a name');
  try{await enhJson('/api/presets',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,kind,settings:captureSettings(kind)})});
   $('presetResult').textContent='Preset "'+name+'" saved.';toast('Preset saved');loadPresets()}catch(e){alert(e.message)}};
 $('appearanceTheme').onchange=e=>{localStorage.setItem('teluguBookTheme',e.target.value);applyAppearance()};
 $('appearanceFont').onchange=e=>{localStorage.setItem('teluguBookFontSize',e.target.value);applyAppearance()};
 $('appearanceContrast').onchange=e=>{localStorage.setItem('teluguBookContrast',e.target.checked?'1':'0');applyAppearance()};
 $('enableNotifications').onclick=async()=>{if(!window.Notification)return alert('Browser notifications are not supported here');
  const p=await Notification.requestPermission();localStorage.setItem('teluguBookNotify',p==='granted'?'1':'0');updateNotificationStatus();if(p==='granted')toast('Completion notifications on')};
 $('checkBuild').onclick=async()=>{try{const d=await enhJson('/api/diagnostics');$('buildCheckResult').innerHTML='Server build: <b>'+esc(d.build||'unknown')+'</b> · this page: <b>__APP_BUILD__</b>'+(d.build==='__APP_BUILD__'?' — up to date with the installed zip.':' — different: hard-refresh; if it stays different, quit the old launcher and reinstall including src, preserving .venv and web-data.')}
  catch(e){$('buildCheckResult').textContent='Could not check build: '+e.message}};
 document.querySelectorAll('#view-new [data-option],#view-scanned input,#view-scanned select,#view-scanned textarea').forEach(el=>el.addEventListener('change',rememberLastSettings));
 const helpCards=[...document.querySelectorAll('#view-help .card')].filter(c=>!c.querySelector('#helpSearch'));
 $('helpSearch').addEventListener('input',e=>{const q=e.target.value.toLowerCase();helpCards.forEach(c=>c.hidden=!!q&&!c.textContent.toLowerCase().includes(q))});
 document.querySelectorAll('[data-onboard]').forEach(cb=>{cb.checked=localStorage.getItem('teluguBookOnboard-'+cb.dataset.onboard)==='1';
  cb.onchange=()=>localStorage.setItem('teluguBookOnboard-'+cb.dataset.onboard,cb.checked?'1':'0')});
 $('shortcutClose').onclick=()=>{$('shortcutModal').hidden=true};
 $('shortcutModal').addEventListener('click',e=>{if(e.target.id==='shortcutModal')e.target.hidden=true});
 let gPending=false,gTimer=null;
 document.addEventListener('keydown',e=>{const t=e.target,typing=t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable);
  if(e.key==='Escape'){$('shortcutModal').hidden=true;return}
  if(typing||e.metaKey||e.ctrlKey||e.altKey)return;
  if(e.key==='?'){e.preventDefault();$('shortcutModal').hidden=false;$('shortcutClose').focus();return}
  if(e.key==='/'){e.preventDefault();showView('library');setTimeout(()=>$('librarySearch').focus(),60);return}
  if(gPending){gPending=false;clearTimeout(gTimer);const map={d:'dashboard',l:'library',n:'new',s:'scanned',j:'jobs',h:'help'};if(map[e.key]){e.preventDefault();showView(map[e.key])}return}
  if(e.key==='g'){gPending=true;gTimer=setTimeout(()=>gPending=false,900)}});
 applyAppearance();restoreLastSettings();
})();


// -- Productivity pack -----------------------------------------------------
let prodOverview=null,readingData=null,qualityItems=[];
function prodBookOptions(sel,keep){const el=$(sel);if(!el)return;const cur=keep?el.value:(selected||el.value);
 el.innerHTML=jobs.length?jobs.map(j=>`<option value="${j.id}">${esc(j.title)} (${esc(j.status)})</option>`).join(''):'<option value="">No books yet</option>';
 if(cur&&jobs.some(j=>j.id===cur))el.value=cur}
function scalarText(o){if(!o||typeof o!=='object')return esc(o??'');
 return Object.entries(o).filter(([,v])=>v!==null&&v!==undefined&&typeof v!=='object')
  .map(([k,v])=>`<div class="kv"><span>${esc(k.replaceAll('_',' '))}</span><b>${esc(typeof v==='number'?Math.round(v*10)/10:v)}</b></div>`).join('')}
async function loadProductivity(){['readBook','studyBook','compareA','compareB'].forEach(id=>prodBookOptions(id,true));
 if($('compareB').options.length>1&&$('compareA').value===$('compareB').value)$('compareB').selectedIndex=1;
 renderStudyLinks();renderMetaBooks();
 try{prodOverview=await enhJson('/api/productivity/overview');renderProdOverview()}catch(e){$('qualitySummary').textContent='Could not load productivity data: '+e.message}
 if($('readBook').value&&!readingData)loadReading()}
window.loadProductivity=loadProductivity;
document.querySelectorAll('[data-prod-tab]').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('[data-prod-tab]').forEach(x=>x.setAttribute('aria-selected',x===b?'true':'false'));
 document.querySelectorAll('[data-prod-pane]').forEach(p=>p.hidden=p.dataset.prodPane!==b.dataset.prodTab)});
function renderProdOverview(){const d=prodOverview;if(!d)return;
 const sc=(d.smart_collections||{}).collections||{};
 $('smartCollections').innerHTML=Object.values(sc).map(c=>`<div class="enh-card"><h3>${esc(c.label||c.name)}</h3><div class="enh-num">${c.count}</div><div class="muted">${(c.job_ids||[]).map(id=>esc((jobs.find(j=>j.id===id)||{}).title||id)).slice(0,6).join('<br>')||'—'}</div></div>`).join('')||'No books yet.';
 const q=d.quality||{};$('qualitySummary').innerHTML=
  `<b>${q.queue_total??0}</b> item(s) need attention · flagged ${q.unreviewed_flagged_units??0} · failed ${q.failed_units??0} · unreadable ${q.unreadable_units??0} · low-OCR pages ${q.low_ocr_pages??0} · correction progress ${(q.correction_progress||{}).percent??0}%`;
 loadQuality();
 const inbox=d.inbox||{};$('inboxStatus').innerHTML=`Inbox folder: <b>${esc(inbox.folder||'web-data/inbox')}</b><br>${inbox.total??0} PDF(s), <b>${inbox.new_count??0} new</b> waiting.`;
 const gate=d.queue_gate||{};$('queueGate').innerHTML=(gate.can_run?'Queue can run now.':'<b>Queue held:</b> '+esc(gate.reason||'paused/schedule'))+
  (gate.low_disk_warning?`<br><b>⚠ ${esc(gate.low_disk_warning)}</b>`:'')+`<br>Queued: ${((d.queue||{}).queued||[]).length} · Running: ${(d.queue||{}).running?1:0}`;
 renderResources(d.resources);
 const ab=d.autobackup||{};$('abEnabled').checked=!!ab.enabled;$('abHours').value=ab.interval_hours||24;$('abKeep').value=ab.keep||7;
 $('autobackupStatus').innerHTML=`${ab.enabled?'Enabled':'Disabled'} · every ${ab.interval_hours||24}h · keep ${ab.keep||7} · ${(ab.backups||[]).length} backup(s) stored locally.`}
function renderResources(r){if(!r)return;$('resourceStatus').innerHTML=scalarText(r)+
 ((r.ollama&&r.ollama.models)?`<div class="kv"><span>Ollama loaded</span><b>${esc(r.ollama.models.map(m=>m.name||m.model).join(', ')||'none')}</b></div>`:'')+
 (r.low_disk_warning?`<p><b>⚠ ${esc(r.low_disk_warning)}</b></p>`:'')}
async function loadQuality(){try{const d=await enhJson('/api/productivity/quality');qualityItems=d.queue||[];
 $('qualityQueue').innerHTML=qualityItems.length?qualityItems.map((it,i)=>
  `<div class="prod-result"><label class="check"><input type="checkbox" data-quality="${i}"> <b>${esc(it.book_title||'')}</b> ${esc(it.label||'')} ${it.source_page?'· page '+it.source_page:''}</label>
   <div class="muted">${esc((it.flags||[]).join(', ')||it.type||'')} ${it.confidence!=null?'· OCR confidence '+Math.round(it.confidence)+'%':''}</div>
   <div>${esc(it.snippet||'')}</div></div>`).join('')
  :'<div class="empty">Quality queue is empty. 🎉</div>'}catch(e){$('qualityQueue').textContent=e.message}}
function selectedQuality(){return [...document.querySelectorAll('[data-quality]:checked')].map(c=>qualityItems[+c.dataset.quality])}
$('qualityApprove').onclick=async()=>{const items=selectedQuality();if(!items.length)return alert('Tick quality items first');
 try{const d=await enhJson('/api/productivity/quality/action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'approve',items})});
 toast('Approved '+d.approved+' item(s)');loadProductivity()}catch(e){alert(e.message)}};
$('qualityRerun').onclick=async()=>{const items=selectedQuality();if(!items.length)return alert('Tick quality items first');
 if(!confirm('Queue Resume for the selected books? Existing selective quality re-run regenerates flagged verses with the quality model; checkpoints are reused.'))return;
 try{const d=await enhJson('/api/productivity/quality/action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'rerun',items})});
 toast('Queued '+(d.queued||[]).length+' book(s) for quality re-run')}catch(e){alert(e.message)}};
async function loadReading(jumpId){const id=$('readBook').value;if(!id)return;
 try{readingData=await enhJson(`/api/jobs/${id}/reading`)}catch(e){$('readingUnits').innerHTML='<div class="empty">'+esc(e.message)+'</div>';return}
 const ch=$('readChapter');const cur=ch.value;
 ch.innerHTML='<option value="">All chapters</option>'+(readingData.chapters||[]).map(c=>`<option value="${c.index}">Chapter ${c.index} ${esc(c.title||'')}</option>`).join('');
 ch.value=cur;renderReading(jumpId)}
function readingState(id){try{return JSON.parse(localStorage.getItem('teluguBookReading-'+id)||'{}')}catch(e){return{}}}
function saveReadingState(id,st){localStorage.setItem('teluguBookReading-'+id,JSON.stringify(st))}
function renderReading(jumpId){if(!readingData)return;const id=readingData.id;
 const st=readingState(id);const read=new Set(st.read||[]);
 const chapter=$('readChapter').value;
 const units=(readingData.units||[]).filter(u=>!chapter||String(u.chapter_index)===chapter);
 $('readingUnits').style.fontSize=($('readFont').value||18)+'px';
 $('readingUnits').innerHTML=(readingData.introduction?`<div class="read-unit"><h3>Introduction</h3><p>${esc(readingData.introduction)}</p></div>`:'')+
  (units.length?units.map(u=>{const prat=Array.isArray(u.pratipadartha)?u.pratipadartha.map(x=>esc(x.word)+' = '+esc(x.meaning)).join('; '):esc(u.pratipadartha||'');
   return `<article class="read-unit ${st.current===u.id?'current':''}" id="read-${esc(u.id)}">
   <b>${esc(u.label)}</b> <span class="muted">${u.source_page?'page '+u.source_page:''} ${esc(u.timestamp_label||'')}</span>
   ${u.devanagari?`<p>${esc(u.devanagari)}</p>`:''}${u.telugu?`<p>${esc(u.telugu)}</p>`:''}
   ${u.source_text&&u.source_text!==u.devanagari?`<p>${esc(u.source_text)}</p>`:''}
   ${u.translation?`<p>${esc(u.translation)}</p>`:''}
   ${prat?`<p><b>Pratipadartha:</b> ${prat}</p>`:''}
   ${u.tatparyam?`<p><b>Tatparyam:</b> ${esc(u.tatparyam)}</p>`:''}
   ${u.summary?`<p><b>Vivaranam:</b> ${esc(u.summary)}</p>`:''}
   ${u.bhavam?`<p><b>Bhavam:</b> ${esc(u.bhavam)}</p>`:''}
   <div class="lib-actions"><button type="button" class="secondary" onclick="markRead('${esc(u.id)}')">${read.has(u.id)?'✓ Read':'Mark read'}</button>
   <button type="button" class="secondary" onclick="copyCitation('${esc(u.id)}')">Copy citation</button></div></article>`}).join('')
  :'<div class="empty">No verses/paragraphs in this chapter yet.</div>');
 updateReadProgress();
 const target=jumpId||st.current;
 if(target){const el=document.getElementById('read-'+target);if(el)el.scrollIntoView({block:'center'})}}
function updateReadProgress(){if(!readingData)return;const st=readingState(readingData.id);
 const total=readingData.total||0,done=(st.read||[]).length;
 const pct=total?Math.round(done/total*100):0;
 $('readProgressFill').style.width=pct+'%';
 const today=new Date().toISOString().slice(0,10);
 const goal=+$('readGoal').value||10;const todayCount=(st.activity||{})[today]||0;
 let streak=0;const day=new Date();for(;;){const k=day.toISOString().slice(0,10);
  if(((st.activity||{})[k]||0)>=1)streak++;else if(k!==today)break;day.setDate(day.getDate()-1);if(streak>365)break}
 $('readProgress').textContent=`${done}/${total} read (${pct}%) · today ${todayCount}/${goal} · streak ${streak} day(s) · position saved on this device`}
window.markRead=uid=>{if(!readingData)return;const st=readingState(readingData.id);
 st.read=st.read||[];st.activity=st.activity||{};st.current=uid;
 if(!st.read.includes(uid)){st.read.push(uid);const t=new Date().toISOString().slice(0,10);st.activity[t]=(st.activity[t]||0)+1}
 saveReadingState(readingData.id,st);renderReading(uid)};
window.copyCitation=async uid=>{const u=(readingData.units||[]).find(x=>x.id===uid);if(!u)return;
 try{await navigator.clipboard.writeText(u.citation||'');toast('Citation copied')}catch(e){prompt('Copy citation:',u.citation||'')}};
$('readBook').onchange=()=>{readingData=null;$('readChapter').value='';loadReading()};
$('readChapter').onchange=()=>renderReading();
$('readFont').oninput=()=>renderReading();
$('readGoal').onchange=()=>updateReadProgress();
$('readContinue').onclick=()=>{if(!readingData){loadReading();return}
 const st=readingState(readingData.id);renderReading(st.current)};
$('crossSearchBtn').onclick=async()=>{const q=$('crossSearchQ').value.trim();if(!q)return;
 const kind=$('crossSearchKind').value;
 try{const d=await enhJson('/api/productivity/search?q='+encodeURIComponent(q)+(kind?'&kinds='+kind:''));
  $('crossSearchResults').innerHTML=(d.results||[]).length?d.results.map(r=>
   `<div class="prod-result"><button type="button" class="secondary" onclick="openReading('${r.book_id}','${esc(r.verse_id||r.unit_id||'')}')">${esc(r.book_title)} · ${esc(r.label||'')}</button>
    <span class="muted">${r.source_page?'page '+r.source_page:''} · ${esc(r.field_label||r.field||'')}</span><div>${esc(r.snippet||'')}</div></div>`).join('')
   :'No matches in processed books.'}catch(e){alert(e.message)}};
window.openReading=async(bookId,unitId)=>{showView('productivity');
 document.querySelector('[data-prod-tab="read"]').click();
 $('readBook').value=bookId;readingData=null;await loadReading(unitId)};
function renderStudyLinks(){const id=$('studyBook').value;
 $('studyLinks').innerHTML=id?[
  ['Flashcards (Anki CSV)',`/api/jobs/${id}/export/flashcards.csv`],
  ['Annotations MD',`/api/jobs/${id}/export/annotations.md`],
  ['Annotations TXT',`/api/jobs/${id}/export/annotations.txt`],
  ['Chat Q&A MD',`/api/jobs/${id}/export/chat.md`],
  ['Study notes MD',`/api/jobs/${id}/export/study.md`],
  ['Study notes TXT',`/api/jobs/${id}/export/study.txt`]]
  .map(([label,href])=>`<a class="btn secondary" href="${href}">↓ ${label}</a>`).join(''):'Choose a book.'}
$('studyBook').onchange=renderStudyLinks;
function renderMetaBooks(){$('metaBooks').innerHTML=jobs.length?jobs.map(j=>
 `<label class="check" style="display:block"><input type="checkbox" data-meta-book="${j.id}"> ${esc(j.title)} <span class="muted">${esc(j.status)}</span></label>`).join(''):'No books yet.'}
$('metaSave').onclick=async()=>{const ids=[...document.querySelectorAll('[data-meta-book]:checked')].map(c=>c.dataset.metaBook);
 if(!ids.length)return alert('Tick at least one book');
 const payload={ids};const title=$('metaTitle').value.trim(),author=$('metaAuthor').value.trim(),
  tags=$('metaTags').value.trim(),collection=$('metaCollection').value.trim();
 if(title)payload.title=title;if(author)payload.author=author;
 if(tags)payload.tags=tags;if(collection)payload.collection=collection;
 try{await enhJson('/api/productivity/metadata',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
 toast('Metadata saved');loadJobs();loadProductivity()}catch(e){alert(e.message)}};
async function queueAction(payload){try{const d=await enhJson('/api/productivity/queue',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
 toast('Queue updated');loadProductivity()}catch(e){alert(e.message)}}
$('queuePause').onclick=()=>queueAction({action:'pause'});
$('queueResume').onclick=()=>queueAction({action:'resume'});
$('schedSave').onclick=()=>queueAction({action:'schedule',enabled:$('schedEnabled').checked,start:$('schedStart').value,end:$('schedEnd').value});
$('inboxScan').onclick=async()=>{try{const d=await enhJson('/api/productivity/inbox/queue',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
 toast('Queued '+(d.created||[]).length+' inbox PDF(s)');loadJobs();loadProductivity()}catch(e){alert(e.message)}};
$('inboxUpload').onclick=async()=>{const files=$('inboxFiles').files;if(!files.length)return alert('Choose PDF file(s) first');
 const fd=new FormData();[...files].forEach((f,i)=>fd.append('file'+i,f));
 try{const d=await enhJson('/api/productivity/inbox/upload',{method:'POST',body:fd});
 toast('Saved '+(d.saved||[]).length+', queued '+(d.created||[]).length);loadJobs();loadProductivity()}catch(e){alert(e.message)}};
$('resourceRefresh').onclick=async()=>{try{renderResources(await enhJson('/api/productivity/resources'))}catch(e){alert(e.message)}};
async function autobackup(runNow){try{const d=await enhJson('/api/productivity/autobackup',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({enabled:$('abEnabled').checked,interval_hours:+$('abHours').value,keep:+$('abKeep').value,run_now:!!runNow})});
 toast(d.created?'Backup created: '+d.created:'Auto-backup saved');loadProductivity()}catch(e){alert(e.message)}}
$('abSave').onclick=()=>autobackup(false);$('abRun').onclick=()=>autobackup(true);
$('compareBtn').onclick=async()=>{try{const d=await enhJson('/api/productivity/compare',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({left:$('compareA').value,right:$('compareB').value})});
  $('compareResult').innerHTML=`<p><b>Similarity ${Math.round((d.similarity||0)*100)}%</b> · changed ${d.changed_units??0} · only A ${d.only_left??0} · only B ${d.only_right??0} · unchanged ${d.unchanged_units??0}</p>`+
   ((d.changes||[]).slice(0,50).map(c=>`<div class="prod-result"><b>${esc(c.label||c.key||'')}</b> <span class="muted">${esc((c.fields_changed||[]).join(', '))}</span>
    ${Object.entries(c.field_diffs||{}).map(([f,v])=>`<div><b>${esc(f)} A:</b> ${esc(String(v.left||'').slice(0,300))}<br><b>${esc(f)} B:</b> ${esc(String(v.right||'').slice(0,300))}</div>`).join('')}</div>`).join('')||'<p>No differences.</p>');
 }catch(e){alert(e.message)}};


// -- Book Studio: creation & processing ---------------------------------
let studioData=null, ocrEdits=[];
function studioBookOptions(){const opts=jobs.length?jobs.map(j=>`<option value="${j.id}">${esc(j.title)} · ${esc(j.status)}</option>`).join(''):'<option value="">No books yet</option>';
 ['studioBook','studioBookB'].forEach(id=>{const el=$(id);if(el){const v=el.value;el.innerHTML=opts;if(v)el.value=v}})}
async function studioAction(action,payload={}){const id=$('studioBook').value;if(!id)throw Error('Choose a processed book first');
 return enhJson('/api/studio/action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({job_id:id,action,payload})})}
async function loadStudio(){studioBookOptions();const id=$('studioBook').value;if(!id){$('studioStatus').textContent='No books yet.';return}
 try{studioData=await enhJson('/api/studio/overview?job_id='+encodeURIComponent(id));renderStudio()}catch(e){$('studioStatus').textContent='Book Studio could not load: '+e.message+' — the running job is unaffected; retry later.'}}
window.loadStudio=loadStudio;
function renderStudio(){const d=studioData;if(!d)return;$('studioStatus').textContent=d.job.title+' · '+d.job.status+((d.status&&d.status.message)?' — '+d.status.message:'');
 const gate=d.sample_gate||{},seg=(d.preflight||{}).segmentation||{};
 $('studioPreflight').innerHTML=`<p><img alt="First page thumbnail" style="max-width:220px;border:1px solid var(--line);border-radius:10px" src="${esc(d.preflight.thumbnail_url)}" onerror="this.remove()"></p>
 <p><b>Sample gate:</b> ${esc(gate.status||'')} — ${esc(gate.reason||'')} ${gate.approved_at?'Approved: '+esc(gate.approved_at):''}</p>
 <p><b>Segmentation preview:</b> ${seg.chapter_count??seg.chapters??'?'} chapter(s), ${seg.verse_count??seg.verses??seg.total_verses??'?'} verse(s)/paragraph(s)</p>
 <pre style="white-space:pre-wrap">${esc(JSON.stringify(seg,null,1).slice(0,2500))}</pre>
 <h3>OCR quality per page</h3>`+((d.preflight.pages||[]).map(p=>`<div class="prod-result">Page ${p.page}: score ${esc(p.quality.score??p.quality.grade??'')} ${esc(p.quality.grade||'')} · raw ${p.raw_chars} chars · corrected ${p.corrected_chars} chars ${esc((p.quality.issues||[]).map(i=>i.message||i).join('; '))}</div>`).join('')||'<p>No OCR page text yet (website/YouTube/digital book).</p>');
 $('studioChapters').innerHTML=(d.chapters||[]).map((c,ci)=>`<div class="prod-result"><b>[${ci}] Chapter ${esc(c.index)} ${esc(c.title)}</b> · ${c.verse_count??(c.verses||[]).length} verse(s)<br>`+(c.verses||[]).slice(0,30).map((v,vi)=>`<span class="tagchip">[${vi}] ${esc(v.number)} ${esc(v.text.slice(0,60))}</span>`).join('')+'</div>').join('')||'No segmentation yet.';
 $('studioConsistency').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(d.consistency,null,1).slice(0,6000))+'</pre>';
 $('tmStatus').textContent='Translation memory entries: '+(d.translation_memory.entries||0)+' · glossary overrides: '+JSON.stringify(d.translation_memory.glossary_overrides||{});
 const cover=d.cover||{};$('coverPreview').innerHTML=`<div style="background:${esc((cover.colors||{}).background||'#0b3556')};color:${esc((cover.colors||{}).accent||'#f6c453')};border-radius:16px;padding:28px;text-align:center"><h3>${esc(cover.title||d.job.title)}</h3><p>${esc(cover.subtitle||'')}</p></div>`;
 const imgs=(d.images&&d.images.images)||d.images||[];
 $('studioImages').innerHTML=imgs.length?imgs.map(im=>`<div class="prod-result"><b>${esc(im.label||im.id)}</b> · ${esc(im.status||'pending')}
  <button type="button" class="secondary" onclick="studioImage('${esc(im.id)}','image_approve')">Approve</button>
  <button type="button" class="secondary" onclick="studioImage('${esc(im.id)}','image_reject')">Reject</button>
  <button type="button" class="secondary" onclick="studioImage('${esc(im.id)}','image_regenerate')">Mark regenerate</button></div>`).join(''):'No images yet. Regenerate from Downloads.';
 $('studioIndex').innerHTML='<h3>Index</h3><pre style="white-space:pre-wrap">'+esc(JSON.stringify(d.index,null,1).slice(0,4000))+'</pre><h3>Bibliography</h3><pre style="white-space:pre-wrap">'+esc(JSON.stringify(d.bibliography,null,1).slice(0,2000))+'</pre><h3>Footnotes from notes</h3><pre style="white-space:pre-wrap">'+esc(JSON.stringify(d.footnotes,null,1).slice(0,2000))+'</pre><h3>Multi-volume split</h3><pre style="white-space:pre-wrap">'+esc(JSON.stringify(d.volumes,null,1).slice(0,2000))+'</pre>';
 $('printResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify({print:d.print,pdf_metadata:d.pdf_metadata,accessibility:d.accessibility},null,1).slice(0,4000))+'</pre>';
 const ed=d.editorial||{},wf=ed.workflow||{};
 $('editorialStatus').innerHTML='<b>Status:</b> '+esc(wf.status||'draft')+' · assignee '+esc(wf.assignee||'—')+' · open comments '+esc(((ed.summary||{}).comments||{}).open??0)+' · versions '+esc((ed.versions||[]).length);
 $('versionSelect').innerHTML=(ed.versions||[]).map(v=>`<option value="${esc(v.id)}">${esc(v.label)} · ${esc(v.created_at||'')}</option>`).join('')||'<option value="">No versions yet</option>';
 $('workflowComments').innerHTML=((wf.comments||[]).map(c=>`<div class="prod-result"><b>${esc(c.author||'')}</b> ${esc(c.target||'')} · ${esc(c.status)}<br>${esc(c.text)} ${c.status==='open'?`<button type="button" class="secondary" onclick="resolveComment('${esc(c.id)}')">Resolve</button>`:''}</div>`).join('')||'No comments.');
 const fb=d.front_back||{},sec=fb.sections||{};
 const secText=k=>{const v=sec[k];return typeof v==='string'?v:(v&&v.text)||''};
 $('matterDedication').value=secText('dedication');$('matterAck').value=secText('acknowledgements');$('matterColophon').value=secText('colophon');
 if(d.export_profile)$('exportProfile').value=d.export_profile;
 $('imagePromptConsistency').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(d.image_prompt_consistency,null,1).slice(0,3000))+'</pre>';
 if(d.preferred_model)$('preferredModel').value=d.preferred_model;
 const s3=d.studio3||{};$('s3Overview').innerHTML=Object.keys(s3).length?'<h3>At a glance</h3><pre style="white-space:pre-wrap">'+esc(JSON.stringify(s3,null,1).slice(0,3000))+'</pre>':'';}
window.studioImage=async(id,action)=>{try{const r=await studioAction(action,{image_id:id});toast(r.message||'Saved');loadStudio()}catch(e){alert(e.message)}};
document.querySelectorAll('[data-studio-tab]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-studio-tab]').forEach(x=>x.setAttribute('aria-selected',x===b));document.querySelectorAll('[data-studio-pane]').forEach(p=>p.hidden=p.dataset.studioPane!==b.dataset.studioTab)});
$('studioLoad').onclick=loadStudio;$('studioBook').onchange=loadStudio;
$('studioApproveSample').onclick=async()=>{try{await studioAction('approve_sample');toast('Sample approved — full book may run');loadStudio()}catch(e){alert(e.message)}};
document.querySelectorAll('[data-seg]').forEach(b=>b.onclick=async()=>{try{const r=await studioAction(b.dataset.seg,{chapter_pos:+$('segChapter').value,verse_pos:+$('segVerse').value,to_chapter_pos:+$('segToChapter').value,marker:$('segMarker').value||null,title:$('segTitle').value});toast(r.message||'Segmentation saved');loadStudio()}catch(e){alert(e.message)}});
$('ocrDiffBtn').onclick=async()=>{try{const d=await studioAction('ocr_diff',{page:+$('ocrPage').value});ocrEdits=d.edits||[];
 $('ocrDiff').innerHTML=`<div class="enh-grid"><div class="enh-card"><h3>Raw OCR</h3><pre style="white-space:pre-wrap">${esc(d.raw.slice(0,4000))}</pre></div><div class="enh-card"><h3>Corrected</h3><pre style="white-space:pre-wrap">${esc(d.corrected.slice(0,4000))}</pre></div></div><h3>Edits — tick to accept</h3>`+(ocrEdits.map((e,i)=>`<label class="check" style="display:block"><input type="checkbox" data-ocr-edit="${esc(e.id||i)}" checked> ${esc(e.raw||e.before||'')} → ${esc(e.corrected||e.after||'')}</label>`).join('')||'No differences.')}catch(e){alert(e.message)}};
$('ocrAcceptBtn').onclick=async()=>{try{const ids=[...document.querySelectorAll('[data-ocr-edit]:checked')].map(c=>c.dataset.ocrEdit);const r=await studioAction('ocr_accept',{page:+$('ocrPage').value,accepted_ids:ids});toast(r.message||'Saved')}catch(e){alert(e.message)}};
$('dictImport').onclick=async()=>{try{const r=await studioAction('dict_import',{text:$('dictText').value});$('dictResult').textContent='Imported '+r.count+' dictionary entries.';loadStudio()}catch(e){alert(e.message)}};
$('dictExport').onclick=async()=>{try{const r=await studioAction('dict_export',{format:'csv'});$('dictText').value=r.text||''}catch(e){alert(e.message)}};
$('terminologyBtn').onclick=async()=>{try{const r=await studioAction('terminology');$('dictResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1).slice(0,4000))+'</pre>'}catch(e){alert(e.message)}};
$('modelCompareBtn').onclick=async()=>{try{const r=await studioAction('compare_models',{other_job_id:$('studioBookB').value});
 $('modelCompare').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1).slice(0,6000))+'</pre>'}catch(e){alert(e.message)}};
$('chooseModelBtn').onclick=async()=>{try{const r=await studioAction('choose_model',{model:$('preferredModel').value});toast(r.message)}catch(e){alert(e.message)}};
$('tmAdd').onclick=async()=>{try{await studioAction('tm_add',{source:$('tmSource').value,target:$('tmTarget').value,kind:'glossary'});toast('Saved to translation memory');loadStudio()}catch(e){alert(e.message)}};
$('tmExtract').onclick=async()=>{try{const r=await studioAction('tm_extract');toast(r.message);loadStudio()}catch(e){alert(e.message)}};
$('glossOverride').onclick=async()=>{try{await studioAction('glossary_override',{term:$('glossTerm').value,replacement:$('glossReplacement').value});toast('Glossary override saved');loadStudio()}catch(e){alert(e.message)}};
$('designSave').onclick=async()=>{try{const design={template:$('designTemplate').value,colors:{cover_background:$('designCoverColor').value,cover_accent:$('designAccentColor').value},header_footer:{style:$('designHeaderFooter').value},front_back_matter:{preface:{enabled:!!$('designPreface').value.trim(),text:$('designPreface').value},index:{enabled:$('designIndex').checked},bibliography:{enabled:$('designBibliography').checked}}};
 const r=await studioAction('design_save',{design,author:$('designAuthor').value});toast(r.message);loadStudio()}catch(e){alert(e.message)}};
$('incPlan').onclick=async()=>{try{const r=await studioAction('incremental_plan',{chapter_range:[$('incChapter').value,$('incChapter').value],verse_range:[$('incStart').value,$('incEnd').value]});
 $('incResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1).slice(0,4000))+'</pre>'}catch(e){alert(e.message)}};
$('incReprocess').onclick=async()=>{if(!confirm('Reprocess only this verse range? Other checkpoints are reused.'))return;try{const r=await studioAction('reprocess_range',{chapter:+$('incChapter').value,start:+$('incStart').value,end:+$('incEnd').value});toast(r.message);showView('log')}catch(e){alert(e.message)}};
$('printSave').onclick=async()=>{try{const m=+$('printMargin').value;const r=await studioAction('print_save',{print:{page_size:$('printSize').value,margins_mm:{top:m,bottom:m,left:m,right:m},bleed_mm:+$('printBleed').value,grayscale:$('printGray').checked}});
 $('printResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1))+'</pre>';toast('Print options saved — Resume/rebuild to apply')}catch(e){alert(e.message)}};

window.resolveComment=async id=>{try{await studioAction('comment_resolve',{comment_id:id,actor:$('editorialActor').value});loadStudio()}catch(e){alert(e.message)}};
const showEd=r=>{$('editorialResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1).slice(0,6000))+'</pre>'};
$('versionSnapshot').onclick=async()=>{try{showEd(await studioAction('version_snapshot',{label:$('versionLabel').value,actor:$('editorialActor').value,mark_build:$('versionMarkBuild').checked}));loadStudio()}catch(e){alert(e.message)}};
$('versionDiff').onclick=async()=>{try{showEd(await studioAction('version_diff',{version_id:$('versionSelect').value}))}catch(e){alert(e.message)}};
$('versionRestore').onclick=async()=>{if(!confirm('Restore this version? Resume/rebuild afterwards.'))return;try{const r=await studioAction('version_restore',{version_id:$('versionSelect').value});toast(r.message);loadStudio()}catch(e){alert(e.message)}};
$('workflowTransition').onclick=async()=>{try{showEd(await studioAction('workflow_transition',{status:$('workflowStatus').value,actor:$('editorialActor').value}));loadStudio()}catch(e){alert(e.message)}};
$('workflowAssign').onclick=async()=>{try{await studioAction('workflow_assign',{assignee:$('workflowAssignee').value,actor:$('editorialActor').value});loadStudio()}catch(e){alert(e.message)}};
$('commentAdd').onclick=async()=>{try{await studioAction('comment_add',{target:$('commentTarget').value,text:$('commentText').value,actor:$('editorialActor').value});loadStudio()}catch(e){alert(e.message)}};
$('annotationsExport').onclick=async()=>{try{const r=await studioAction('annotations_export',{format:'json'});$('annotationsText').value=r.text||''}catch(e){alert(e.message)}};
$('annotationsImport').onclick=async()=>{try{showEd(await studioAction('annotations_import',{text:$('annotationsText').value}));loadStudio()}catch(e){alert(e.message)}};
$('changeListBtn').onclick=async()=>{try{showEd(await studioAction('change_list'))}catch(e){alert(e.message)}};
const showAn=r=>{$('analysisResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1).slice(0,8000))+'</pre>'};
$('proofreadBtn').onclick=async()=>{try{showAn(await studioAction('proofread'))}catch(e){alert(e.message)}};
$('sanskritBtn').onclick=async()=>{try{showAn(await studioAction('sanskrit_analysis'))}catch(e){alert(e.message)}};
$('parallelMd').onclick=async()=>{try{const r=await studioAction('parallel_export',{format:'markdown'});$('parallelText').value=r.text||''}catch(e){alert(e.message)}};
$('parallelHtml').onclick=async()=>{try{const r=await studioAction('parallel_export',{format:'html'});$('parallelText').value=r.text||''}catch(e){alert(e.message)}};
$('matterSave').onclick=async()=>{try{const r=await studioAction('front_back_save',{front_back:{dedication:$('matterDedication').value,acknowledgements:$('matterAck').value,colophon:$('matterColophon').value,copyright_holder:$('matterHolder').value,copyright_year:$('matterYear').value?+$('matterYear').value:null,publisher:$('matterPublisher').value,isbn:$('matterIsbn').value}});$('matterResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1).slice(0,4000))+'</pre>';toast(r.message)}catch(e){alert(e.message)}};
$('exportProfileApply').onclick=async()=>{try{const r=await studioAction('export_profile_apply',{profile:$('exportProfile').value});$('matterResult').innerHTML='<pre style="white-space:pre-wrap">'+esc(JSON.stringify(r,null,1).slice(0,4000))+'</pre>';toast(r.message)}catch(e){alert(e.message)}};
$('imagePromptSave').onclick=async()=>{try{const r=await studioAction('image_prompt_save',{image_id:$('imagePromptId').value,prompt:$('imagePromptText').value});toast(r.message);loadStudio()}catch(e){alert(e.message)}};
$('imageReplaceBtn').onclick=async()=>{const f=$('imageReplaceFile').files[0];if(!f){alert('Choose an image file');return}try{const buf=await f.arrayBuffer();let bin='';const bytes=new Uint8Array(buf);for(let i=0;i<bytes.length;i+=8192)bin+=String.fromCharCode(...bytes.subarray(i,i+8192));const r=await studioAction('image_replace_upload',{image_id:$('imagePromptId').value,data_base64:btoa(bin)});toast(r.message);loadStudio()}catch(e){alert(e.message)}};


// -- Book Studio studio3 reports (read-only except separation override) --
function showS3(id,r){const el=$(id);if(!el)return;const body=(r&&typeof r.text==='string'&&r.text)?r.text:JSON.stringify(r,null,1);
 el.innerHTML='<pre style="white-space:pre-wrap">'+esc(String(body??'').slice(0,12000))+'</pre>'}
async function runS3(id,action,payload={}){try{showS3(id,await studioAction(action,payload))}catch(e){alert(e.message)}}
document.querySelectorAll('[data-s3]').forEach(b=>b.onclick=()=>runS3(b.dataset.s3Target,b.dataset.s3));
$('s3RepairBtn').onclick=()=>runS3('s3ConfidenceResult','repair_plan',{threshold:+$('s3RepairThreshold').value||70});
$('s3OcrCompareBtn').onclick=()=>runS3('s3OcrCompareResult','ocr_compare',{page:$('s3OcrPage').value?+$('s3OcrPage').value:null,vision_text:$('s3VisionText').value});
$('s3SepOverrideBtn').onclick=async()=>{try{const r=await studioAction('separation_override',{verse_id:$('s3SepVerseId').value,kind:$('s3SepKind').value,speaker:$('s3SepSpeaker').value});toast(r.message||'Separation override saved');showS3('s3SeparationResult',r.separation||r);loadStudio()}catch(e){alert(e.message)}};
$('s3QuestionsBtn').onclick=()=>runS3('s3SummariesResult','study_questions',{per_chapter:+$('s3PerChapter').value||5});
$('s3QuizExportBtn').onclick=()=>runS3('s3SummariesResult','study_questions',{per_chapter:+$('s3PerChapter').value||5,format:$('s3QuizFormat').value});
$('s3TranslitBtn').onclick=()=>runS3('s3TranslitResult','transliteration',{text:$('s3TranslitText').value});
$('s3TranslitExportBtn').onclick=()=>runS3('s3TranslitResult','transliteration',{export:true,scheme:$('s3TranslitScheme').value,format:$('s3TranslitFormat').value});
$('s3DuplicatesBtn').onclick=()=>runS3('s3DuplicatesResult','duplicates',{threshold:+$('s3DupThreshold').value||0.85});

showView(location.hash.slice(1)||'dashboard');
updateSummary();checkSuryaStatus(false);health();loadJobs();loadAccess();
</script></body></html>
"""
INDEX_HTML = INDEX_HTML.replace("__APP_BUILD__", APP_BUILD)


if __name__ == "__main__":
    raise SystemExit(main())
