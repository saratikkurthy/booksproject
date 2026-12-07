"""Local web interface + chatbot for the Telugu book pipeline.

Stdlib only (no Flask/FastAPI dependency): a ThreadingHTTPServer bound to
0.0.0.0 by default so other devices on the same Wi-Fi can monitor jobs,
protected by a persistent access code (localhost needs no code). The browser UI is the control room for everything:

- select a PDF from local files (upload) or by URL (direct PDF link or an
  archive.org item link, resolved to its PDF through the Archive metadata)
- watch all progress live: upload/download bytes, OCR page by page, LLM
  correction, segmentation, per-verse pratipadartha/tatparyam/summary,
  images, DOCX/PDF build, full log, report, failures
- browse processed verses, download DOCX/PDF/report/text outputs
- chat about the processed file; answers come from the local LLM grounded
  in retrieved verses/pages, with sources shown

The LLM stays local (Ollama/llama.cpp on localhost). The only outbound
network use is downloading a PDF URL the user explicitly pasted.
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
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import Config, normalize_source_language
from .llm import LocalLLM, generate_local
from .pipeline import run_pipeline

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
STAGES = [
    ("queued", "Queued"),
    ("download", "Download / upload"),
    ("ocr", "OCR pages"),
    ("correction", "LLM OCR correction"),
    ("segmentation", "Segmentation"),
    ("generation", "Telugu generation / translation"),
    ("images", "Local images"),
    ("book", "Word + PDF build"),
    ("done", "Done — chat ready"),
]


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


def _assert_public_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must start with http:// or https://")
    host = parsed.hostname.lower()
    if host in {"localhost"} or host.endswith(".local"):
        raise ValueError("Refusing to download from a local address")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve host {host}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("Refusing to download from a private/local address")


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
        title = (metadata.get("metadata") or {}).get("title") or identifier
        return {"download_url": download_url, "filename": _safe_filename(filename),
                "title": str(title), "page_hint": page_hint,
                "size": int(chosen.get("size") or 0) or None}
    filename = _safe_filename(Path(urllib.parse.urlparse(url).path).name or "book.pdf")
    return {"download_url": url, "filename": filename,
            "title": Path(filename).stem, "page_hint": page_hint, "size": None}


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
                        "devanagari": v.get("devanagari", ""),
                        "telugu": v.get("telugu", ""),
                        "source_text": v.get("source_text", ""),
                        "translation": v.get("translation", ""),
                        "pratipadartha": pratipadartha,
                        "tatparyam": v.get("tatparyam", ""),
                        "summary": v.get("summary", ""),
                        "bhavam": v.get("bhavam", ""),
                        "note": v.get("note", ""),
                    },
                    "id": v.get("id", path.stem),
                    "quality_flags": v.get("quality_flags") or [],
                    "label": (
                        f"Paragraph {v.get('global_index') or v.get('number')} "
                        f"(PDF page {v.get('source_page')})"
                        if v.get('kind') == 'paragraph'
                        or v.get('source_language') in {'hindi', 'english'}
                        else f"Verse {v.get('number') or v.get('global_index')} "
                        f"(PDF page {v.get('source_page')})"),
                    "text": text,
                })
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
IMMUTABLE_JOB_OPTIONS = ("source_language", "output_name")


def _default_web_options() -> dict:
    cfg = Config()
    return {
        "title": None,
        "subtitle": None,
        "source_note": None,
        "introduction": None,
        "pages": None,
        "sample": False,
        "max_verses": None,
        "output_name": cfg.output_name,
        "source_language": cfg.source_language,
        "model": None,  # filled from installed Ollama models
        "correction_model": None,
        "review_model": None,
        "vision_model": None,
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
        "ocr_correction": cfg.ocr_correction,
        "preprocess": cfg.preprocess,
        "split_spreads": cfg.split_spreads,
        "dpi": cfg.dpi,
        "ocr_only": cfg.ocr_only,
        "quality_review": cfg.quality_review,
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

    options = {
        "title": _text_from(merged["title"], "Book title"),
        "subtitle": _text_from(merged["subtitle"], "Subtitle"),
        "source_note": _text_from(merged["source_note"], "Source note", 2000),
        "introduction": _text_from(
            merged["introduction"], "Introduction", 20000),
        "pages": _text_from(merged["pages"], "Pages", 200),
        "sample": _bool_from(merged["sample"], "Sample mode"),
        "max_verses": _optional_int_from(
            merged["max_verses"], "Maximum verses/paragraphs", 1, 100000),
        "output_name": _text_from(
            merged["output_name"], "Output file name", 80) or "telugu-book",
        "source_language": normalize_source_language(
            merged["source_language"]),
        "model": _model_from(merged["model"], "Local model")
                 or default_model(),
        "correction_model": _model_from(
            merged["correction_model"], "Correction model"),
        "review_model": _model_from(merged["review_model"], "Review model"),
        "vision_model": _model_from(merged["vision_model"], "Vision model"),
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
    }
    if options["pages"]:
        _page_set(options["pages"])  # raises a clear message if invalid
    if options["sample"] and not options["pages"]:
        options["pages"] = "1-5"
    if options["sample"] and options["output_name"] == "telugu-book":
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
        source_language=options["source_language"],
        ocr_langs=options["ocr_langs"],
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
        vision_model=options["vision_model"],
        review_model=options["review_model"],
        split_spreads=options["split_spreads"],
    ).validate()
    return options


def _config_from_options(job: dict, job_dir: Path) -> Config:
    """Build the pipeline Config from a job's stored web options."""
    options = _options_from({}, existing=job.get("options") or {})
    return Config(
        input_pdf=job_dir / "input.pdf",
        output_dir=job_dir / "output",
        output_name=options["output_name"],
        title=options["title"] or job.get("title"),
        subtitle=options["subtitle"],
        source_note=options["source_note"],
        introduction=options["introduction"],
        pages=options["pages"],
        dpi=options["dpi"],
        source_language=options["source_language"],
        ocr=options["ocr"],
        force_ocr=options["force_ocr"],
        ocr_langs=options["ocr_langs"],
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
        quality_review=options["quality_review"],
        quality_model=options["quality_model"],
        correction_model=options["correction_model"],
        think=options["think"],
        vision_model=options["vision_model"],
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
    )


class JobManager:
    def __init__(self, data_dir: Path, pipeline_runner=None, llm_factory=None):
        self.data_dir = Path(data_dir)
        self.jobs_dir = self.data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline_runner = pipeline_runner or run_pipeline
        # None = build the chat LLM from the job's stored backend/URL/model.
        self.llm_factory = llm_factory
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()  # one heavy job at a time (RAM)
        self.jobs: dict[str, dict] = {}
        self._subscribers: dict[str, list[queue.Queue]] = {}
        self._load_existing()

    # -- persistence -------------------------------------------------------
    def job_dir(self, job_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{12}", job_id or ""):
            raise KeyError(job_id)
        return self.jobs_dir / job_id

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
            if job.get("status") in {"queued", "running", "downloading"}:
                job["status"] = "interrupted"
                job["detail"] = ("Server restarted during processing. "
                                 "Press Resume to continue from checkpoints.")
            self.jobs[job["id"]] = job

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
        return out

    def _downloads(self, job: dict) -> list[dict]:
        output = self.job_dir(job["id"]) / "output"
        name = (job.get("options") or {}).get("output_name") or "telugu-book"
        candidates = [
            ("Telugu book (PDF)", f"{name}.pdf"),
            ("Telugu book (Word)", f"{name}.docx"),
            ("Run report", f"{name}.report.json"),
            ("Quality flags", "quality-flags.json"),
            ("Corrected text", f"{name}.corrected.txt"),
            ("Raw OCR text", f"{name}.raw-ocr.txt"),
            ("Source PDF", "../input.pdf"),
        ]
        downloads = []
        for label, name in candidates:
            path = (output / name).resolve()
            if path.is_file():
                downloads.append({"label": label, "name": Path(name).name,
                                  "size": path.stat().st_size})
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
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "title": options.get("title") or source.get("title") or "Telugu Book",
            "source_type": source["type"],          # upload | url
            "source_name": source.get("name", ""),
            "source_url": source.get("url", ""),
            "resolved_url": source.get("resolved_url", ""),
            "status": "queued",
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
        return job

    def start(self, job: dict, uploaded_bytes: bytes | None = None) -> None:
        thread = threading.Thread(
            target=self._process, args=(job, uploaded_bytes), daemon=True)
        thread.start()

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
        model_note = self._apply_updates(
            job, options, model, workers, quality_model)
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
        job["status"] = "queued"
        job["error"] = ""
        self.emit(job, "status",
                  f"Added pages {pages}; combined selection is now "
                  f"{merged_pages or 'full book'} (checkpoints will be reused); "
                  f"{model_note}; parallel workers "
                  f"{job['options'].get('workers', 8)}",
                  stage="queued", progress=job.get("progress", 0))
        self.start(job)

    def _process(self, job: dict, uploaded_bytes: bytes | None) -> None:
        job_dir = self.job_dir(job["id"])
        input_pdf = job_dir / "input.pdf"
        try:
            with self._run_lock:
                if uploaded_bytes is not None:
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
                self.emit(job, "progress", "PDF ready; starting processing",
                          stage="ocr", progress=10)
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
                if options.get("fresh_restart"):
                    # One-shot: consumed now that Config captured it.
                    job["options"]["fresh_restart"] = False
                    self._save(job)
                report = self.pipeline_runner(
                    config, progress_callback=lambda msg: self._pipeline_event(job, msg))
                job["report"] = report
                job["status"] = "done"
                self.emit(job, "done",
                          "Processing complete. You can now chat about this file.",
                          stage="done", progress=100)
        except Exception as exc:  # surfaced in UI, never swallowed
            job["status"] = "failed"
            job["error"] = str(exc)
            self.emit(job, "error", f"Failed: {exc}", stage=job.get("stage", "queued"))

    def _pipeline_event(self, job: dict, message: str) -> None:
        stage, progress = parse_progress(
            message, images=bool(job["options"].get("images", True)))
        self.emit(job, "log", message, stage=stage, progress=progress)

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
        result = answer_question(job, self.job_dir(job["id"]), question, llm)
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


def parse_progress(message: str, images: bool = True) -> tuple[str, float | None]:
    """Map a pipeline log line to (stage, overall percent)."""
    text = message.lower()
    match = re.search(r"page (\d+)/(\d+).*?(rendering/ocr|ocr checkpoint)", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        return "ocr", 10 + 25 * done / max(total, 1)
    match = re.search(r"page (\d+)/(\d+): correction complete", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        return "correction", 35 + 15 * done / max(total, 1)
    match = re.search(r"page (\d+)/(\d+): (ocr correction|correction checkpoint)", text)
    if match:
        # Parallel pages finish out of order; a start/reuse line must not
        # move the bar backwards or claim later pages are already done.
        return "correction", None
    if text.startswith("segmentation:"):
        return "segmentation", 52
    match = re.search(r"\((\d+)/(\d+) generation complete", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        end = 82 if images else 94
        return "generation", 52 + (end - 52) * done / max(total, 1)
    match = re.search(r"verse (\d+)/(\d+)", text)
    if match and ("pratipadartha" in text or "done" in text
                  or "previously failed" in text):
        return "generation", None
    if "generating local image" in text or "image checkpoint" in text \
            or "image skipped" in text or text.startswith("images skipped"):
        return "images", 88
    if "word book written" in text:
        return "book", 96
    if "pdf book written" in text or "toc page numbers" in text:
        return "book", 98
    if text.startswith("done:"):
        return "done", 100
    if "ollama reachable" in text or "llama.cpp" in text:
        return "ocr", 10
    return "ocr", None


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


# -- LAN access code ------------------------------------------------------
ACCESS_COOKIE = "telugu_book_access"
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no look-alike chars


def _new_access_code() -> str:
    return "-".join("".join(secrets.choice(_CODE_ALPHABET) for _ in range(4))
                    for _ in range(2))


def _cookie_token(code: str) -> str:
    # Derived from the code, so regenerating the code invalidates old cookies.
    return hmac.new(code.encode(), b"telugu-book-lan-v1",
                    hashlib.sha256).hexdigest()


def _is_loopback(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return False


def lan_urls(port: int) -> list[str]:
    """URLs other devices on the same Wi-Fi can use (hostname + LAN IP)."""
    urls: list[str] = []
    host = socket.gethostname().split(".")[0]
    if host:
        urls.append(f"http://{host}.local:{port}")
    ips: set[str] = set()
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
    for ip in sorted(ips):
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if addr.is_private and not addr.is_loopback:
            url = f"http://{ip}:{port}"
            if url not in urls:
                urls.append(url)
    return urls


LOGIN_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Telugu Book — access code</title>
<style>body{font-family:system-ui,sans-serif;margin:40px auto;max-width:360px;
padding:0 20px}input{width:100%;padding:12px;font-size:18px;text-align:center;
letter-spacing:2px;text-transform:uppercase;box-sizing:border-box}
button{width:100%;padding:12px;margin-top:12px;font-size:16px;cursor:pointer}
.bad{color:#b3261e}</style></head><body>
<h2>Telugu Book</h2>
<p>Enter the access code shown in the Web UI on the Mac
(“Access from other devices” card).</p>
__ERROR__
<form method="post" action="/login">
<input name="code" autocomplete="one-time-code" autocapitalize="characters"
 placeholder="XXXX-XXXX" autofocus>
<button type="submit">Open</button></form>
<p>Same Wi-Fi only. Do not share this code outside your home network.</p>
</body></html>"""


class WebApp:
    def __init__(self, data_dir: Path = Path("web-data"), **manager_kwargs):
        self.manager = JobManager(Path(data_dir), **manager_kwargs)
        self.port = 8765
        self._client_ip_override: str | None = None  # tests simulate LAN
        self._code_lock = threading.Lock()
        self._access_code = self._load_or_create_code()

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

    def regenerate_code(self) -> str:
        with self._code_lock:
            self._access_code = self._save_code(_new_access_code())
            return self._access_code

    def check_code(self, supplied: str) -> bool:
        supplied = re.sub(r"[^A-Za-z0-9]", "", supplied or "").upper()
        expected = re.sub(r"[^A-Za-z0-9]", "", self.access_code).upper()
        return bool(supplied) and hmac.compare_digest(supplied, expected)

    def authorized(self, client_ip: str, cookie_header: str | None) -> bool:
        if _is_loopback(client_ip):
            return True
        token = ""
        for part in (cookie_header or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == ACCESS_COOKIE:
                token = value
        return bool(token) and hmac.compare_digest(
            token, _cookie_token(self.access_code))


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

            def send_login(self, status=200, error=""):
                body = LOGIN_HTML.replace(
                    "__ERROR__",
                    f'<p class="bad">{error}</p>' if error else ""
                ).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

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
                    if path == "/api/access":
                        port = self.server.server_address[1]
                        payload = {"local": self.is_local,
                                   "urls": lan_urls(port)}
                        if self.is_local:  # code only ever shown on the Mac
                            payload["code"] = app.access_code
                        self.send_json(payload)
                    elif path == "/":
                        body = INDEX_HTML.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    elif path == "/api/health":
                        query = urllib.parse.parse_qs(parsed.query)
                        self.send_json(health(
                            backend=(query.get("llm_backend") or ["ollama"])[0],
                            llm_url=(query.get("llm_url") or
                                     ["http://127.0.0.1:11434"])[0],
                            model=(query.get("model") or [""])[0],
                            source_language=(query.get("source_language")
                                             or ["sanskrit"])[0],
                            ocr_langs=(query.get("ocr_langs") or [""])[0]))
                    elif path == "/api/models":
                        query = urllib.parse.parse_qs(parsed.query)
                        url = (query.get("llm_url") or
                               ["http://127.0.0.1:11434"])[0]
                        models = available_models(url)
                        self.send_json({"models": models,
                                        "default_model": default_model(models)})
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
                path = job_dir / "input.pdf" if name == "input.pdf" \
                    else job_dir / "output" / name
                body = path.read_bytes()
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
                        if app.check_code((form.get("code") or [""])[0]):
                            self.send_response(302)
                            self.send_header("Location", "/")
                            self.send_header(
                                "Set-Cookie",
                                f"{ACCESS_COOKIE}="
                                f"{_cookie_token(app.access_code)}; "
                                "Path=/; HttpOnly; SameSite=Lax; "
                                "Max-Age=2592000")
                            self.end_headers()
                        else:
                            self.send_login(401, "Wrong access code.")
                        return
                    if not self.require_auth():
                        return
                    if not self.csrf_ok():
                        self.send_json({"error": "Cross-site request "
                                                 "blocked"}, 403)
                        return
                    if path == "/api/access/regenerate":
                        if not self.is_local:
                            self.send_json({"error": "Only on the Mac"}, 403)
                            return
                        self.send_json({"code": app.regenerate_code()})
                    elif path == "/api/jobs":
                        self.create_job()
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/chat", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            result = manager.chat(job, payload.get("question", ""))
                            self.send_json(result)
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/review", path):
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
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            manager.resume(
                                job, payload.get("model"),
                                payload.get("workers"),
                                payload.get("quality_model"),
                                options=payload.get("options") or payload)
                            self.send_json({"job": manager.public(job)})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/delete", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            if job["status"] in {"queued", "running", "downloading"}:
                                raise ValueError("Cannot delete a running job")
                            manager.jobs.pop(job["id"], None)
                            shutil.rmtree(manager.job_dir(job["id"]),
                                          ignore_errors=True)
                            self.send_json({"deleted": job["id"]})
                    else:
                        self.send_json({"error": "Not found"}, 404)
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, 400)
                except Exception as exc:
                    self.send_json({"error": str(exc)}, 500)

            def create_job(self):
                content_type = self.headers.get("Content-Type", "")
                body = self.read_body()
                if content_type.startswith("multipart/form-data"):
                    fields, files = parse_multipart(body, content_type)
                    if "pdf" not in files:
                        raise ValueError("Choose a local PDF file first")
                    filename, data = files["pdf"]
                    if not data.startswith(b"%PDF-"):
                        raise ValueError("Selected file is not a PDF")
                    options = _options_from(fields)
                    job = manager.create_job(options, {
                        "type": "upload", "name": _safe_filename(filename),
                        "title": Path(filename).stem})
                    manager.emit(job, "progress",
                                 f"Uploaded {filename} ({len(data) / 1e6:.1f} MB)",
                                 stage="download", progress=5)
                    manager.start(job, uploaded_bytes=data)
                else:
                    payload = json.loads(body or b"{}")
                    url = (payload.get("url") or "").strip()
                    if not url:
                        raise ValueError("Paste a PDF or archive.org URL first")
                    options = _options_from(payload)
                    job = manager.create_job(options, {
                        "type": "url", "url": url, "name": url,
                        "title": options.get("title") or "Telugu Book"})
                    manager.emit(job, "progress", f"URL received: {url}",
                                 stage="download", progress=1)
                    manager.start(job)
                self.send_json({"job": manager.public(job)}, 201)

        return Handler

    def serve(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        self.port = port
        server = ThreadingHTTPServer((host, port), self.handler_class())
        print(f"Telugu Book web UI on this Mac: http://127.0.0.1:{port}")
        if host not in {"127.0.0.1", "localhost", "::1"}:
            for url in lan_urls(port):
                print(f"From other devices on the same Wi-Fi: {url}")
            print(f"Access code for other devices: {self.access_code}")
            print("Same Wi-Fi only. Do not port-forward / expose to the "
                  "internet. If macOS asks, click Allow for incoming "
                  "connections.")
        print("Leave this window open. Press Ctrl+C only to stop.")
        print(f"Jobs and outputs are stored under: {self.manager.data_dir.resolve()}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


def health(backend: str = "ollama",
           llm_url: str = "http://127.0.0.1:11434",
           model: str = "", source_language: str = "sanskrit",
           ocr_langs: str = "") -> dict:
    """Setup status for the Web UI (the in-browser equivalent of --check)."""
    checks = []
    for label, command in [("Tesseract", "tesseract"),
                           ("LibreOffice", "soffice")]:
        found = shutil.which(command) or (
            "/Applications/LibreOffice.app/Contents/MacOS/soffice"
            if command == "soffice" and Path(
                "/Applications/LibreOffice.app/Contents/MacOS/soffice").exists()
            else None)
        checks.append({"label": label, "ok": bool(found),
                       "detail": found or "not found"})
    # OCR language packs needed for the selected source language.
    try:
        wanted = ocr_langs or Config(
            source_language=source_language).ocr_langs
    except Exception:
        wanted = ocr_langs or "san+hin"
    tesseract = shutil.which("tesseract")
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
    backend = backend if backend in {"ollama", "llamacpp"} else "ollama"
    label = "Ollama" if backend == "ollama" else "llama.cpp"
    try:
        llm = LocalLLM(backend, model or default_model(), llm_url,
                       timeout=5, retries=1)
        ok, detail = llm.health()
        checks.append({"label": label, "ok": ok, "detail": detail})
        if backend == "ollama":
            models = available_models(llm_url)
            checks.append({
                "label": "Installed Ollama models", "ok": bool(models),
                "detail": ", ".join(models) or "none pulled yet"})
    except Exception as exc:
        checks.append({"label": label, "ok": False, "detail": str(exc)})
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
        checks.append({"label": "Local images", "ok": True,
                       "detail": "diffusers + torch available"})
    except Exception:
        checks.append({"label": "Local images", "ok": False,
                       "detail": "image packages not installed "
                                 "(images will be skipped)"})
    return {"checks": checks}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="telugu-book-web",
        description="Local web UI + chatbot for the Telugu book pipeline")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Bind address (default LAN, access-code "
                             "protected; 127.0.0.1 = this Mac only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path("web-data"))
    args = parser.parse_args(argv)
    WebApp(args.data_dir).serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Telugu Book — Local Web UI + Chatbot</title>
<style>
:root{color-scheme:light;--navy:#12264a;--navy2:#1b3a6b;--gold:#c9a227;--gold2:#e7c65a;
--bg:#f4f1ea;--card:#fff;--ink:#1d2735;--muted:#687386;--line:#e3e0d8;--bad:#b3261e;--ok:#177245;
--radius:16px;--shadow:0 2px 14px rgba(18,38,74,.08)}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI","Noto Sans Telugu",sans-serif;background:var(--bg);color:var(--ink);line-height:1.45}
header{background:linear-gradient(135deg,var(--navy),var(--navy2));color:#fff;padding:22px 28px;border-bottom:4px solid var(--gold)}
header h1{margin:0;font-size:30px;letter-spacing:.2px}header h1 .gold{color:var(--gold2)}
.sub{color:#cdd9ee;margin-top:5px;font-size:14px;max-width:900px}
main{display:grid;grid-template-columns:390px minmax(0,1fr);gap:18px;padding:20px 24px 32px;align-items:start;max-width:1500px;margin:0 auto}
.col{min-width:0}.card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:18px;margin-bottom:16px;box-shadow:var(--shadow)}
h2{font-size:18px;margin:0 0 6px;color:var(--navy)}.step{display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;border-radius:50%;background:var(--gold);color:var(--navy);font-size:13px;font-weight:800;margin-right:8px;vertical-align:2px}
.stephead{font-weight:700;color:var(--navy);margin:16px 0 4px;font-size:15px}.stephead:first-of-type{margin-top:8px}
label{display:block;font-size:13px;font-weight:600;color:#45536a;margin:12px 0 5px}
input,select,textarea{width:100%;padding:10px 12px;border:1px solid #cfd4de;border-radius:10px;background:#fff;color:var(--ink);font:inherit;min-height:42px}
input:focus,select:focus,textarea:focus{outline:2px solid var(--gold2);border-color:var(--gold)}
button{background:var(--navy);color:#fff;border:0;border-radius:10px;padding:11px 16px;font:inherit;font-weight:700;cursor:pointer;min-height:42px}
button:hover{background:var(--navy2)}button.secondary{background:#fff;color:var(--navy);border:1px solid #b9c4d8}
button.secondary:hover{border-color:var(--navy)}button:disabled{opacity:.45;cursor:not-allowed}
#process{width:100%;background:linear-gradient(135deg,var(--gold),var(--gold2));color:var(--navy);font-size:17px;padding:14px;margin-top:16px}
.row{display:flex;gap:10px;align-items:end}.row>*{flex:1;min-width:0}
.check{display:flex;gap:9px;align-items:center;margin-top:12px;color:var(--ink);font-size:14px;font-weight:500}
.check input{width:18px;height:18px;min-height:0;accent-color:var(--navy);flex:0 0 auto}
.tabs{display:flex;gap:6px;background:#eef1f6;border-radius:12px;padding:5px;margin:10px 0}
.tabs button{flex:1;background:transparent;color:var(--muted);border:0;padding:9px 6px;min-height:38px}
.tabs button.active{background:#fff;color:var(--navy);box-shadow:0 1px 5px rgba(18,38,74,.15)}
.bar{height:14px;background:#e8ebf1;border-radius:99px;overflow:hidden;flex:1}
.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--navy2),var(--gold));transition:width .4s}
.stages{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
.stage{border:1px solid var(--line);border-radius:99px;padding:5px 11px;font-size:12px;color:var(--muted);background:#fafbfc}
.stage.active{border-color:var(--gold);color:var(--navy);font-weight:800;background:#fdf6dd}
.stage.done{border-color:#bfe3cf;color:var(--ok);background:#f0faf4}
#log{height:320px;overflow:auto;background:#0e1a30;color:#e8eefb;border-radius:12px;padding:13px;font:12.5px/1.6 ui-monospace,SFMono-Regular,monospace;white-space:pre-wrap;word-break:break-word}
.job{border:1px solid var(--line);border-radius:12px;padding:11px 13px;margin:8px 0;cursor:pointer;background:#fff}
.job:hover{border-color:var(--gold)}.job.selected{border-color:var(--navy);background:#f2f5fb;box-shadow:inset 3px 0 0 var(--gold)}
.muted{color:var(--muted);font-size:13px}.bad{color:var(--bad)}.ok{color:var(--ok)}
#chat{height:380px;overflow:auto;display:flex;flex-direction:column;gap:10px;padding:4px 2px}
.msg{padding:11px 13px;border-radius:14px;max-width:92%;white-space:pre-wrap;line-height:1.55}
.msg.user{align-self:flex-end;background:var(--navy);color:#fff}.msg.assistant{align-self:flex-start;background:#f2f5fb;border:1px solid var(--line)}
.sources{font-size:12px;color:var(--muted);margin-top:7px}a{color:var(--navy2);font-weight:600}
details{border-top:1px solid var(--line);padding:9px 0}summary{cursor:pointer;font-weight:650;color:var(--navy)}
details.advanced,details.compact{border:1px solid var(--line);border-radius:12px;padding:10px 14px;margin-top:14px;background:#fcfcfa}
details.advanced h3{font-size:14px;margin:16px 0 2px;color:var(--navy2)}
details.compact{margin:0 0 12px;background:var(--card);box-shadow:var(--shadow)}
.verse{white-space:pre-wrap;line-height:1.65}
.pill{display:inline-block;background:#eef1f6;border-radius:99px;padding:2px 10px;font-size:12px;font-weight:700;color:var(--navy);margin-right:5px}
#downloads a{display:inline-block;background:#f2f5fb;border:1px solid var(--line);border-radius:99px;padding:6px 13px;margin:0 6px 8px 0;text-decoration:none}
.panel[hidden]{display:none}
@media(max-width:980px){main{grid-template-columns:1fr;padding:14px 12px 26px}header{padding:18px 16px}header h1{font-size:25px}
.card{padding:15px}#chat{height:300px}#log{height:260px}.row{flex-wrap:wrap}.row>*{flex:1 1 140px}}
</style></head><body>
<header><h1>Telugu <span class="gold">Book</span></h1><div class="sub">Sanskrit, Hindi or English PDF → Telugu book with images and chatbot. Everything runs locally on this Mac.</div></header>
<main>
<section class="col">
 <div class="card"><h2>New book</h2><div class="stephead"><span class="step">1</span>Select PDF</div>
  <div class="tabs"><button id="tabLocal" class="active">Local file</button>
  <button id="tabUrl">URL / archive.org</button></div>
  <div id="localPane"><label>PDF from this computer</label>
   <input id="pdfFile" type="file" accept="application/pdf,.pdf"></div>
  <div id="urlPane" hidden><label>Direct PDF URL or archive.org item link</label>
   <input id="pdfUrl" placeholder="https://archive.org/details/gita-ananda-bhashya-tika/page/n106/mode/1up"></div>
<div class="stephead"><span class="step">2</span>Book details</div><label>Book title (optional)</label><input id="title" data-scope="new" data-option="title" placeholder="వారుణోపపురాణం">
  <label>Subtitle (optional)</label><input id="subtitle" data-scope="new" data-option="subtitle" placeholder="అష్టాదశ ఉపపురాణాలలో ఒకటి">
  <label>Source note (optional)</label><input id="sourceNote" data-scope="new" data-option="source_note" placeholder="మూల ప్రతి / manuscript / collection details">
  <div class="stephead"><span class="step">3</span>Language &amp; settings</div><label>Source language</label><select id="sourceLanguage" data-scope="new" data-option="source_language">
   <option value="sanskrit" selected>Sanskrit — verses, pratipadartha, tatparyam, vivaranam</option>
   <option value="hindi">Hindi — paragraph-wise Telugu translation</option>
   <option value="english">English — paragraph-wise Telugu translation</option></select>
  <div class="row"><div><label>Pages</label><input id="pages" data-scope="new" data-option="pages" placeholder="1-2 sample · blank = full book"></div>
  <div><label>Maximum verses / paragraphs</label><input id="maxVerses" data-scope="new" data-option="max_verses" type="number" min="1" max="100000" placeholder="blank = no limit"></div></div>
  <label class="check"><input id="sample" data-scope="new" data-option="sample" type="checkbox"> Sample mode — pages 1–5 if no pages chosen</label>
  <label>Local model (new jobs only)</label><select id="model" data-scope="new" data-option="model" data-model-role="model"></select>
  <label>Quality model for auto-flagged verses only (optional)</label><select id="qualityModel" data-scope="new" data-option="quality_model" data-model-role="quality_model" data-blank="None (flag only, no re-run)"></select>
  <label>Parallel workers</label><select id="workers" data-scope="new" data-option="workers"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>8</option><option>12</option><option>16</option><option>24</option><option>32</option><option>48</option><option>64</option></select>
  <label class="check"><input id="images" data-scope="new" data-option="images" type="checkbox" checked> Generate cover + scene images</label>
  <label class="check"><input id="correction" data-scope="new" data-option="ocr_correction" type="checkbox" checked> Local-LLM OCR correction</label>
  <details class="advanced"><summary>Advanced options</summary>
  <p class="muted">Every processing option is here. Defaults are sensible; changing some options on Resume redoes only the affected checkpoints (for example OCR settings redo OCR, model settings redo generation).</p>
  <label>Output file name</label><input id="OutputName" data-scope="new" data-option="output_name" type="text" value="telugu-book" placeholder="telugu-book" >
  <label>Book introduction (optional; blank = generate locally)</label><textarea id="Introduction" data-scope="new" data-option="introduction" rows="4" placeholder="Leave blank to generate from the processed book"></textarea>
  <h3>Models</h3>
  <label>Correction model (OCR/page/verse correction)</label><select id="CorrectionModel" data-scope="new" data-option="correction_model" data-model-role="correction_model" data-blank="Same as main model"></select>
  <label>Review model (cross-check each draft)</label><select id="ReviewModel" data-scope="new" data-option="review_model" data-model-role="review_model" data-blank="Same as main model"></select>
  <label>Vision model (transcribe page images instead of Tesseract)</label><select id="VisionModel" data-scope="new" data-option="vision_model" data-model-role="vision_model" data-blank="None (use Tesseract OCR)"></select>
  <label class="check"><input id="QualityReview" data-scope="new" data-option="quality_review" type="checkbox" checked> Quality review — draft, review and revise each verse/paragraph</label>
  <label class="check"><input id="Think" data-scope="new" data-option="think" type="checkbox"> Model thinking / reasoning (much slower; may time out)</label>
  <h3>OCR and pages</h3>
  <label class="check"><input id="Ocr" data-scope="new" data-option="ocr" type="checkbox" checked> OCR scanned pages (off = digital text only)</label>
  <label class="check"><input id="ForceOcr" data-scope="new" data-option="force_ocr" type="checkbox"> Force OCR — ignore digital text layer (use when extraction damages Devanagari)</label>
  <label class="check"><input id="Preprocess" data-scope="new" data-option="preprocess" type="checkbox" checked> Scan preprocessing (deskew / denoise / crop)</label>
  <label>Split two-page spreads</label><select id="SplitSpreads" data-scope="new" data-option="split_spreads"><option value="auto" selected>Auto</option><option value="always">Always</option><option value="never">Never</option></select>
  <label>Scan DPI</label><input id="Dpi" data-scope="new" data-option="dpi" type="number" value="300" placeholder="" min="150" max="600">
  <label>OCR languages (blank = automatic)</label><input id="OcrLangs" data-scope="new" data-option="ocr_langs" type="text" value="" placeholder="san+hin / hin / eng" >
  <label class="check"><input id="OcrOnly" data-scope="new" data-option="ocr_only" type="checkbox"> OCR only — save raw OCR text, no translation/book</label>
  <h3>Book content</h3>
  <label>Vivaranam/summary minimum words (blank = automatic)</label><input id="SummaryMinWords" data-scope="new" data-option="summary_min_words" type="number" value="" placeholder="" min="1" max="10000">
  <label class="check"><input id="ShowDevanagari" data-scope="new" data-option="show_devanagari" type="checkbox" checked> Show Devanagari original (Sanskrit mode)</label>
  <label>Telugu font</label><input id="TeluguFont" data-scope="new" data-option="telugu_font" type="text" value="Noto Serif Telugu" placeholder="" >
  <label>Devanagari font</label><input id="DevanagariFont" data-scope="new" data-option="devanagari_font" type="text" value="Noto Serif Devanagari" placeholder="" >
  <h3>Images</h3>
  <label>Image frequency</label><select id="ImageFrequency" data-scope="new" data-option="image_frequency"><option value="scene" selected>Scene images</option><option value="chapter">One per chapter</option><option value="verse">One per verse/paragraph</option><option value="section">One per section</option></select>
  <label>Scene image about every N verses/paragraphs</label><input id="ImageEvery" data-scope="new" data-option="image_every" type="number" value="12" placeholder="" min="1" max="100">
  <label>Local image model</label><input id="ImageModel" data-scope="new" data-option="image_model" type="text" value="stabilityai/stable-diffusion-xl-base-1.0" placeholder="" >
  <label>Image size</label><input id="ImageSize" data-scope="new" data-option="image_size" type="number" value="1024" placeholder="" min="256" max="2048">
  <label>Image style</label><textarea id="ImageStyle" data-scope="new" data-option="image_style" rows="4" placeholder="">traditional Indian miniature devotional painting, rich natural colour, fine detailed faces and hands, authentic ancient Indian clothing and setting, ornate floral border, serene sacred atmosphere, no text, no letters, no watermark</textarea>
  <h3>Local LLM server</h3>
  <label>Local LLM backend</label><select id="LlmBackend" data-scope="new" data-option="llm_backend"><option value="ollama" selected>Ollama</option><option value="llamacpp">llama.cpp</option></select>
  <label>Local LLM URL (this Mac only)</label><input id="LlmUrl" data-scope="new" data-option="llm_url" type="text" value="http://127.0.0.1:11434" placeholder="" >
  <label>LLM timeout (seconds)</label><input id="LlmTimeout" data-scope="new" data-option="llm_timeout" type="number" value="900" placeholder="" min="10" max="7200">
  <label>LLM retries</label><input id="LlmRetries" data-scope="new" data-option="llm_retries" type="number" value="3" placeholder="" min="0" max="10">
  <p class="muted">Model dropdowns list models installed in Ollama. With llama.cpp, choose/type the served model name in the main model dropdown if it is listed; the server must be running locally.</p>
  <h3>Resume behaviour</h3>
  <label class="check"><input id="RetryFailed" data-scope="new" data-option="retry_failed" type="checkbox" checked> Retry failed pages/verses/images</label>
  </details>
  <p class="muted">Tip: sample a few pages first, check the result, then run the full book.</p>
    <button id="process" style="width:100%">Process PDF</button>
  <div id="uploadProgress" class="muted" style="margin-top:8px"></div>
 </div>
 <details class="compact" id="healthDetails"><summary>Setup status</summary><div id="health" class="muted">Checking…</div>
 <button class="secondary" id="refreshHealth" style="margin-top:10px">Recheck</button></details>
 <details class="compact" id="accessCard" hidden><summary>Access from other devices</summary>
 <div id="accessInfo" class="muted">Checking…</div>
 <button class="secondary" id="regenCode" style="margin-top:10px">Regenerate access code</button>
 <p class="muted">Open the address on a phone/tablet/laptop on the same Wi-Fi and enter the code once. Same Wi-Fi only — do not port-forward or share the code outside your home network. If macOS asks about incoming connections, click Allow.</p></details>
</section>
<section class="col">
 <div class="card"><h2>Books / jobs</h2><div id="jobs" class="muted">No jobs yet.</div></div>
 <div class="card"><h2>All progress</h2>
  <div id="jobTitle" class="muted">Select or start a job.</div>
  <div class="row" style="margin:12px 0"><div class="bar"><i id="progressFill" style="width:0%"></i></div>
  <strong id="progressText" style="flex:0 0 58px;text-align:right">0%</strong></div>
  <div id="detail"></div><div id="stages" class="stages"></div>
  <div id="stats" class="muted"></div><div id="downloads" style="margin:12px 0"></div>
  <div class="row"><button class="secondary" id="resume" disabled>Resume</button>
  <button class="secondary" id="delete" disabled>Delete job</button></div>
  <details class="advanced"><summary>Resume / process more pages — settings</summary>
  <label>Process more pages in this same book/job</label>
  <div class="row"><input id="morePages" placeholder="35-39 · blank = full book">
  <button class="secondary" id="addPages" disabled>Process more pages</button></div>
<label>Model for resume / new / unfinished pages</label>
  <select id="moreModel" data-scope="more" data-option="model" data-model-role="model"></select>
  <label>Quality model for auto-flagged verses only</label>
  <select id="moreQualityModel" data-scope="more" data-option="quality_model" data-model-role="quality_model" data-blank="None (flag only, no re-run)"></select>
  <label>Parallel workers for resume / new / unfinished pages</label>
  <select id="moreWorkers" data-scope="more" data-option="workers"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>8</option><option>12</option><option>16</option><option>24</option><option>32</option><option>48</option><option>64</option></select>
  <details class="advanced"><summary>Advanced options</summary>
  <p class="muted">Every processing option is here. Defaults are sensible; changing some options on Resume redoes only the affected checkpoints (for example OCR settings redo OCR, model settings redo generation).</p>
  <label>Book title</label><input id="moreTitle" data-scope="more" data-option="title" type="text" value="" placeholder="" >
  <label>Subtitle</label><input id="moreSubtitle" data-scope="more" data-option="subtitle" type="text" value="" placeholder="" >
  <label>Source note</label><input id="moreSourceNote" data-scope="more" data-option="source_note" type="text" value="" placeholder="" >
  <label>Source language (set at job creation)</label><input id="moreSourceLanguage" disabled>
  <label>Output file name (set at job creation)</label><input id="moreOutputName" disabled>
  <label>Pages in this job (Resume only; use Process more pages to add)</label><input id="moreJobPages" data-scope="more" data-option="pages" type="text" value="" placeholder="blank = full book" >
  <label class="check"><input id="moreSample" data-scope="more" data-option="sample" type="checkbox"> Sample mode (pages 1–5 if no pages chosen)</label>
  <label>Maximum verses / paragraphs (blank = no limit)</label><input id="moreMaxVerses" data-scope="more" data-option="max_verses" type="number" value="" placeholder="e.g. 12 or 28" min="1" max="100000">
  <label>Book introduction (optional; blank = generate locally)</label><textarea id="moreIntroduction" data-scope="more" data-option="introduction" rows="4" placeholder="Leave blank to generate from the processed book"></textarea>
  <h3>Models</h3>
  <label>Correction model (OCR/page/verse correction)</label><select id="moreCorrectionModel" data-scope="more" data-option="correction_model" data-model-role="correction_model" data-blank="Same as main model"></select>
  <label>Review model (cross-check each draft)</label><select id="moreReviewModel" data-scope="more" data-option="review_model" data-model-role="review_model" data-blank="Same as main model"></select>
  <label>Vision model (transcribe page images instead of Tesseract)</label><select id="moreVisionModel" data-scope="more" data-option="vision_model" data-model-role="vision_model" data-blank="None (use Tesseract OCR)"></select>
  <label class="check"><input id="moreQualityReview" data-scope="more" data-option="quality_review" type="checkbox" checked> Quality review — draft, review and revise each verse/paragraph</label>
  <label class="check"><input id="moreThink" data-scope="more" data-option="think" type="checkbox"> Model thinking / reasoning (much slower; may time out)</label>
  <h3>OCR and pages</h3>
  <label class="check"><input id="moreOcr" data-scope="more" data-option="ocr" type="checkbox" checked> OCR scanned pages (off = digital text only)</label>
  <label class="check"><input id="moreForceOcr" data-scope="more" data-option="force_ocr" type="checkbox"> Force OCR — ignore digital text layer (use when extraction damages Devanagari)</label>
  <label class="check"><input id="moreOcrCorrection" data-scope="more" data-option="ocr_correction" type="checkbox" checked> Local-LLM OCR correction</label>
  <label class="check"><input id="morePreprocess" data-scope="more" data-option="preprocess" type="checkbox" checked> Scan preprocessing (deskew / denoise / crop)</label>
  <label>Split two-page spreads</label><select id="moreSplitSpreads" data-scope="more" data-option="split_spreads"><option value="auto" selected>Auto</option><option value="always">Always</option><option value="never">Never</option></select>
  <label>Scan DPI</label><input id="moreDpi" data-scope="more" data-option="dpi" type="number" value="300" placeholder="" min="150" max="600">
  <label>OCR languages (blank = automatic)</label><input id="moreOcrLangs" data-scope="more" data-option="ocr_langs" type="text" value="" placeholder="san+hin / hin / eng" >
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
  <label>Local image model</label><input id="moreImageModel" data-scope="more" data-option="image_model" type="text" value="stabilityai/stable-diffusion-xl-base-1.0" placeholder="" >
  <label>Image size</label><input id="moreImageSize" data-scope="more" data-option="image_size" type="number" value="1024" placeholder="" min="256" max="2048">
  <label>Image style</label><textarea id="moreImageStyle" data-scope="more" data-option="image_style" rows="4" placeholder="">traditional Indian miniature devotional painting, rich natural colour, fine detailed faces and hands, authentic ancient Indian clothing and setting, ornate floral border, serene sacred atmosphere, no text, no letters, no watermark</textarea>
  <h3>Local LLM server</h3>
  <label>Local LLM backend</label><select id="moreLlmBackend" data-scope="more" data-option="llm_backend"><option value="ollama" selected>Ollama</option><option value="llamacpp">llama.cpp</option></select>
  <label>Local LLM URL (this Mac only)</label><input id="moreLlmUrl" data-scope="more" data-option="llm_url" type="text" value="http://127.0.0.1:11434" placeholder="" >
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
 <div class="tabs" role="tablist"><button type="button" class="active" data-tab="log">Live log</button><button type="button" data-tab="review">Review</button><button type="button" data-tab="chat">Chat</button></div>
 <div class="panel" id="panel-log"><div class="card"><h2>Live log</h2><div id="log">Waiting for a job…</div></div></div>
 <div class="panel" id="panel-review" hidden><div class="card"><h2>Human review — processed verses / paragraphs</h2><p class="muted">Edit any field, tick Reviewed, Save review, then Resume to rebuild Word/PDF with your edits. Draft checkpoints are not overwritten.</p>
  <input id="verseSearch" placeholder="Search verses/paragraphs, meanings, page… (type a flag e.g. placeholder)">
  <div id="verses" class="muted" style="margin-top:10px">Verses appear after processing.</div></div></div>
 <div class="panel" id="panel-chat" hidden><div class="card"><h2>Chat with the processed file</h2>
 <div id="chat"><div class="msg assistant">Process a PDF first. Then ask me about its verses/paragraphs, meanings, chapters or pages. Answers use only the processed file and show sources.</div></div>
 <label>Your question</label>
 <textarea id="question" rows="3" placeholder="ఈ శ్లోకం తాత్పర్యం ఏమిటి? / What does chapter 3 verse 5 mean?"></textarea>
 <button id="ask" style="width:100%;margin-top:10px" disabled>Ask chatbot</button>
 <div id="chatStatus" class="muted" style="margin-top:8px"></div>
</div></div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);let mode='local',selected=null,jobs=[],stages=[],events=null,verses=[],moreModelJob=null;
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function fmtSize(n){return n>1e6?(n/1e6).toFixed(1)+' MB':Math.round(n/1024)+' KB'}
const DEFAULT_OPTIONS={title:'',subtitle:'',source_note:'',introduction:'',pages:'',sample:false,max_verses:'',output_name:'telugu-book',source_language:'sanskrit',model:'',correction_model:'',review_model:'',vision_model:'',quality_model:'',workers:'4',images:true,image_frequency:'scene',image_every:'12',image_model:'stabilityai/stable-diffusion-xl-base-1.0',image_size:'1024',image_style:'traditional Indian miniature devotional painting, rich natural colour, fine detailed faces and hands, authentic ancient Indian clothing and setting, ornate floral border, serene sacred atmosphere, no text, no letters, no watermark',ocr:true,force_ocr:false,ocr_langs:'',ocr_correction:true,preprocess:true,split_spreads:'auto',dpi:'300',ocr_only:false,quality_review:true,think:false,summary_min_words:'',show_devanagari:true,llm_backend:'ollama',llm_url:'http://127.0.0.1:11434',llm_timeout:'900',llm_retries:'3',telugu_font:'Noto Serif Telugu',devanagari_font:'Noto Serif Devanagari',retry_failed:true,fresh_restart:false};
function collectOptions(scope){const o={};document.querySelectorAll(`[data-scope="${scope}"][data-option]`).forEach(el=>{o[el.dataset.option]=el.type==='checkbox'?el.checked:el.value});return o}
function ensureOption(el,value){if(value&&![...el.options].some(o=>o.value===String(value))){const o=document.createElement('option');o.value=value;o.textContent=value;el.appendChild(o)}}
function setOptions(scope,values){const o={...DEFAULT_OPTIONS,...(values||{})};document.querySelectorAll(`[data-scope="${scope}"][data-option]`).forEach(el=>{const v=o[el.dataset.option];if(el.type==='checkbox')el.checked=!!v;else{ensureOption(el,v??'');el.value=v??''}});return o}
let modelDefaultsApplied=false;function populateModels(models,defaultModel){document.querySelectorAll('select[data-model-role]').forEach(el=>{let cur=el.value;if(!modelDefaultsApplied&&models.length){if(el.id==='model'&&models.includes('gemma4:31b'))cur='gemma4:31b';if(el.id==='CorrectionModel'&&models.includes('qwen3:32b-q4_K_M'))cur='qwen3:32b-q4_K_M'}if(el.id==='model'&&!models.includes(cur))cur=localStorage.getItem('teluguBookModel')||defaultModel||'';const blank=el.dataset.blank?`<option value="">${esc(el.dataset.blank)}</option>`:'';const extra=cur&&!models.includes(cur)?`<option value="${esc(cur)}">${esc(cur)}</option>`:'';el.innerHTML=blank+extra+(models.length?models.map(m=>`<option value="${esc(m)}">${esc(m)}</option>`).join(''):(cur?'':'<option value="">No Ollama models installed</option>'));el.value=cur||''});if(models.length)modelDefaultsApplied=true}
async function refreshModels(scope){const o=collectOptions(scope);if(o.llm_backend!=='ollama')return;try{const r=await fetch('/api/models?llm_url='+encodeURIComponent(o.llm_url));const d=await r.json();populateModels(d.models||[],d.default_model)}catch(e){}}
$('tabLocal').onclick=()=>setMode('local');$('tabUrl').onclick=()=>setMode('url');
function setMode(m){mode=m;$('localPane').hidden=m!=='local';$('urlPane').hidden=m!=='url';
$('tabLocal').classList.toggle('active',m==='local');$('tabUrl').classList.toggle('active',m==='url')}
async function health(){const o=collectOptions('new');const q=new URLSearchParams({llm_backend:o.llm_backend,llm_url:o.llm_url,model:o.model,source_language:o.source_language,ocr_langs:o.ocr_langs});const r=await fetch('/api/health?'+q);const d=await r.json();
$('healthDetails').open=d.checks.some(c=>!c.ok);$('health').innerHTML=d.checks.map(c=>`<div class="${c.ok?'ok':'bad'}">${c.ok?'✓':'✗'} <b>${esc(c.label)}</b> · ${esc(c.detail)}</div>`).join('')}
$('refreshHealth').onclick=health;
$('model').onchange=()=>localStorage.setItem('teluguBookModel',$('model').value);
for(const scope of ['new','more']){const backend=document.querySelector(`[data-scope="${scope}"][data-option="llm_backend"]`);const url=document.querySelector(`[data-scope="${scope}"][data-option="llm_url"]`);backend.onchange=()=>{if(backend.value==='llamacpp'&&url.value==='http://127.0.0.1:11434')url.value='http://127.0.0.1:8080';if(backend.value==='ollama'&&url.value==='http://127.0.0.1:8080')url.value='http://127.0.0.1:11434';refreshModels(scope);if(scope==='new')health()};url.onchange=()=>{refreshModels(scope);if(scope==='new')health()}}
$('sourceLanguage').onchange=()=>{const langs={sanskrit:'san+hin',hindi:'hin',english:'eng'};$('ocrLangs').placeholder='blank = automatic ('+langs[$('sourceLanguage').value]+')';health()};
async function loadJobs(selectId){const r=await fetch('/api/jobs');const d=await r.json();jobs=d.jobs;stages=d.stages;
populateModels(d.models||[],d.default_model);
$('jobs').innerHTML=jobs.length?jobs.map(j=>`<div class="job ${j.id===selected?'selected':''}" onclick="selectJob('${j.id}')">
<b>${esc(j.title)}</b><br><span class="muted">${esc(j.status)} · ${esc(j.stage)} · ${Math.round(j.progress||0)}% · ${esc(j.options.model||'')} · ${esc(j.options.source_language||'sanskrit')} · pages ${esc(j.options.pages||'full book')} · workers ${esc(j.options.workers||4)}</span></div>`).join(''):'No jobs yet.';
if(selectId)selectJob(selectId);else if(selected)renderJob(jobs.find(j=>j.id===selected));else if(jobs.length)selectJob(jobs[0].id)}
window.selectJob=async id=>{selected=id;const r=await fetch('/api/jobs/'+id);const d=await r.json();
renderJob(d.job);renderLog(d.events);renderChat(d.chat);loadVerses();connectEvents(id);loadJobs()};
function renderJob(j){if(!j)return;$('jobTitle').innerHTML=`<b>${esc(j.title)}</b> · ${esc(j.source_type)} · ${esc(j.source_name||j.source_url)}`;
const p=Math.round(j.progress||0);$('progressFill').style.width=p+'%';$('progressText').textContent=p+'%';
$('detail').innerHTML=`<span class="pill">${esc(j.status)}</span><span class="pill">${esc(j.stage)}</span> ${esc(j.detail||'')}`+
(j.error?`<div class="bad">${esc(j.error)}</div>`:'');
const idx=stages.findIndex(s=>s[0]===j.stage);
$('stages').innerHTML=stages.map((s,i)=>`<div class="stage ${i<idx||j.status==='done'?'done':i===idx?'active':''}">${i<idx||j.status==='done'?'✓ ':''}${esc(s[1])}</div>`).join('');
const r=j.report;$('stats').innerHTML=r?`Pages ${esc((r.pages_processed||[]).join(', '))} · Chapters ${r.chapters} · Verses/paragraphs ${r.verses_found} · Unreadable ${r.unreadable_verses} · Failed ${r.failed_verses} · Quality-flagged ${r.quality_flagged_verses??0} · Images ${r.images_generated_or_reused} generated/reused, ${r.images_skipped} skipped`:'';
$('downloads').innerHTML=(j.downloads||[]).map(d=>`<div><a href="/api/jobs/${j.id}/download/${encodeURIComponent(d.name)}">⬇ ${esc(d.label)}</a> <span class="muted">${fmtSize(d.size)}</span></div>`).join('');
$('ask').disabled=j.status!=='done';$('resume').disabled=['queued','running','downloading'].includes(j.status);
$('delete').disabled=['queued','running','downloading'].includes(j.status);
$('addPages').disabled=['queued','running','downloading'].includes(j.status)||!j.options.pages;
document.querySelectorAll('[data-scope="more"]').forEach(el=>el.disabled=$('resume').disabled);
// Populate this job's stored options once per selected job, without
// resetting settings the user then changes before Resume/Process-more.
if(moreModelJob!==j.id){moreModelJob=j.id;setOptions('more',j.options);$('moreSourceLanguage').value=j.options.source_language||'sanskrit';$('moreOutputName').value=j.options.output_name||'telugu-book'}
$('chatStatus').textContent=j.status==='done'?'Chat ready — grounded in this processed file.':'Chat unlocks when processing completes.'}
function renderLog(list){$('log').textContent=(list||[]).map(e=>`[${new Date(e.time*1000).toLocaleTimeString()}] ${e.message}`).join('\n')||'No events yet.';
$('log').scrollTop=$('log').scrollHeight}
function appendLog(e){if($('log').textContent.startsWith('Waiting')||$('log').textContent==='No events yet.')$('log').textContent='';
$('log').textContent+=($('log').textContent?'\n':'')+`[${new Date(e.time*1000).toLocaleTimeString()}] ${e.message}`;
$('log').scrollTop=$('log').scrollHeight}
function connectEvents(id){if(events)events.close();events=new EventSource('/api/jobs/'+id+'/events');
events.onmessage=ev=>{const d=JSON.parse(ev.data);renderJob(d.job);if(d.event.kind!=='status')appendLog(d.event);
if(d.job.status==='done'){loadVerses();loadJobs()}}}
async function loadVerses(){if(!selected)return;const r=await fetch(`/api/jobs/${selected}/verses`);
verses=(await r.json()).verses||[];renderVerses()}
function renderVerses(){const q=$('verseSearch').value.toLowerCase();
const list=verses.filter(v=>!q||(v.label+' '+v.text+' '+(v.quality_flags||[]).join(' ')).toLowerCase().includes(q));
$('verses').innerHTML=list.length?list.map(v=>{const f=v.fields||{};const ta=(k,label)=>`<label>${label}</label><textarea data-v="${esc(v.id)}" data-k="${k}" rows="3" style="width:100%">${esc(f[k]||'')}</textarea>`;const prose=(f.source_text||f.translation);const fields=prose?`${ta('source_text','Original paragraph')}${ta('translation','Telugu translation')}${ta('note','Note')}`:`${ta('devanagari','Devanagari')}${ta('telugu','Telugu lipi')}${ta('pratipadartha','Pratipadartha (word = meaning; …)')}${ta('tatparyam','Tatparyam')}${ta('summary','Vivaranam')}${ta('bhavam','Bhavam')}${ta('note','Note')}`;return `<details><summary>${esc(v.label)}${v.reviewed?' ✓ reviewed':''}${(v.quality_flags||[]).length?' ⚠ '+esc(v.quality_flags.join(', ')):''}</summary>${fields}<label class="check"><input type="checkbox" data-v="${esc(v.id)}" data-k="reviewed" ${v.reviewed?'checked':''}> Reviewed</label><button class="secondary" onclick="saveReview('${esc(v.id)}')">Save review</button> <span class="muted" id="saved-${esc(v.id)}"></span></details>`}).join(''):'No processed verses/paragraphs yet.'}
window.saveReview=async id=>{const payload={verse_id:id};document.querySelectorAll(`[data-v="${id}"]`).forEach(el=>payload[el.dataset.k]=el.type==='checkbox'?el.checked:el.value);const r=await fetch(`/api/jobs/${selected}/review`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const d=await r.json();if(!r.ok)throw new Error(d.error||'save failed');$('saved-'+id).textContent='Saved — Resume to rebuild book.';loadVerses()}
$('verseSearch').oninput=renderVerses;
function options(){return collectOptions('new')}
$('process').onclick=()=>{const o=options();$('process').disabled=true;
if(mode==='url'){fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({...o,url:$('pdfUrl').value})}).then(async r=>{const d=await r.json();
if(!r.ok)throw Error(d.error);await loadJobs(d.job.id)}).catch(e=>alert(e.message)).finally(()=>$('process').disabled=false);return}
const file=$('pdfFile').files[0];if(!file){alert('Choose a local PDF first');$('process').disabled=false;return}
const fd=new FormData();fd.append('pdf',file);Object.entries(o).forEach(([k,v])=>fd.append(k,v===true?'1':v===false?'0':v));
const xhr=new XMLHttpRequest();xhr.open('POST','/api/jobs');
xhr.upload.onprogress=e=>{if(e.lengthComputable)$('uploadProgress').textContent=
`Uploading ${fmtSize(e.loaded)} / ${fmtSize(e.total)} (${Math.round(e.loaded/e.total*100)}%)`};
xhr.onload=async()=>{const d=JSON.parse(xhr.responseText);$('process').disabled=false;
if(xhr.status>=300){alert(d.error);return}$('uploadProgress').textContent='Upload complete.';
await loadJobs(d.job.id)};xhr.onerror=()=>{$('process').disabled=false;alert('Upload failed')};xhr.send(fd)};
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
$('resume').onclick=async()=>{const options=collectOptions('more');if(options.fresh_restart&&!confirm('Fresh restart will archive old checkpoints and redo everything. Continue?'))return;
const r=await fetch(`/api/jobs/${selected}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({options})});
const d=await r.json();if(!r.ok){alert(d.error);return}moreModelJob=null;selectJob(selected)};
$('addPages').onclick=async()=>{const pages=$('morePages').value.trim();const options=collectOptions('more');
if(!confirm(`Add pages ${pages||'full book'} to this same job using ${options.model} for new/unfinished pages? Completed checkpoints are kept.`))return;
const r=await fetch(`/api/jobs/${selected}/add-pages`,{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({pages,options})});const d=await r.json();if(!r.ok){alert(d.error);return}
$('morePages').value='';moreModelJob=null;selectJob(selected)};
$('delete').onclick=async()=>{if(!confirm('Delete this job and its outputs?'))return;
await fetch(`/api/jobs/${selected}/delete`,{method:'POST'});selected=null;loadJobs()};
async function loadAccess(){try{const r=await fetch('/api/access');const d=await r.json();
if(!d.local||!d.code)return;$('accessCard').hidden=false;
$('accessInfo').innerHTML=(d.urls.length?d.urls.map(u=>`<div><a href="${esc(u)}">${esc(u)}</a></div>`).join(''):'<div>No LAN address found — check Wi-Fi.</div>')+`<div style="margin-top:8px">Access code: <b style="font-size:18px;letter-spacing:2px">${esc(d.code)}</b></div>`}catch(e){}}
$('regenCode').onclick=async()=>{if(!confirm('Regenerate access code? Other devices must enter the new code.'))return;
await fetch('/api/access/regenerate',{method:'POST'});loadAccess()};
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-tab]').forEach(x=>x.classList.toggle('active',x===b));['log','review','chat'].forEach(t=>$('panel-'+t).hidden=t!==b.dataset.tab)});
health();loadJobs();loadAccess();
</script></body></html>
"""
