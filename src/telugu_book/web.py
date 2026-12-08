"""Local web interface + chatbot for the Telugu book pipeline.

Stdlib only (no Flask/FastAPI dependency): a ThreadingHTTPServer bound to
0.0.0.0 by default so other devices on the same Wi-Fi or the family's
private Tailscale network can monitor jobs, protected by a persistent
access code (localhost needs no code). It must not be exposed publicly by
port-forwarding, Tailscale Funnel, ngrok, or a similar tunnel. The browser UI is the control room for everything:

- select a PDF from local files (upload), by PDF URL (direct PDF link or
  an archive.org item link), or by Website URL (public page fetched with
  an SSRF guard; readable headings/paragraphs extracted)
- watch all progress live: upload/download bytes, OCR page by page, LLM
  correction, segmentation, per-verse pratipadartha/tatparyam/summary,
  images, DOCX/PDF build, full log, report, failures
- browse processed verses, download DOCX/PDF/report/text outputs
- chat about the processed file; answers come from the local LLM grounded
  in retrieved verses/pages, with sources shown

The LLM stays local (Ollama/llama.cpp on localhost). The only outbound
network use is downloading a PDF/website URL the user explicitly pasted.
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import (
    DEFAULT_IMAGE_STYLE, IMAGE_MODEL_PRESETS, LEGACY_IMAGE_STYLE, Config,
    normalize_source_language)
from .images import image_backend_available, image_model_settings
from .llm import LocalLLM, generate_local
from .pipeline import PipelineCancelled, run_pipeline
from .website import assert_public_url, extract_readable, fetch_website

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
    }
    # Legacy jobs stored only quality_review: False meant no review.
    # New UI sends review_mode; keep the bool in sync either way.
    if "review_mode" not in fields and not options["quality_review"]:
        options["review_mode"] = "none"
    options["quality_review"] = options["review_mode"] != "none"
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
        # Auto resolves after website extraction; validate as Sanskrit.
        source_language=("sanskrit" if options["source_language"] == "auto"
                         else options["source_language"]),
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
        generation_mode=options["generation_mode"],
        review_mode=options["review_mode"],
        quality_review=options["quality_review"],
    ).validate()
    return options


def _config_from_options(job: dict, job_dir: Path) -> Config:
    """Build the pipeline Config from a job's stored web options."""
    options = _options_from({}, existing=job.get("options") or {})
    is_website = job.get("source_type") == "website"
    return Config(
        input_pdf=None if is_website else job_dir / "input.pdf",
        input_website=(job_dir / "website.json") if is_website else None,
        website_url=job.get("source_url") if is_website else None,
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
        generation_mode=options["generation_mode"],
        review_mode=options["review_mode"],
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
        self._stop_events: dict[str, threading.Event] = {}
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
            job.setdefault("operation", "process")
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
            ("Extracted website text", f"{name}.extracted.txt"),
            ("Source PDF", "../input.pdf"),
            ("Source website (HTML)", "../source.html"),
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
            "source_type": source["type"],          # upload | url | website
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
        """Cooperative stop for image/bhavam regeneration."""
        if job["status"] not in {"queued", "running", "downloading"}:
            raise ValueError("Job is not running")
        if job.get("operation") not in {
                "regenerate-images", "regenerate-bhavam"}:
            raise ValueError(
                "Stop is available during Regenerate images/bhavam; "
                "for a processing job, close/restart the server and "
                "Resume from checkpoints")
        event = self._stop_events.get(job["id"])
        if event is None:
            event = self._stop_events[job["id"]] = threading.Event()
        event.set()
        bhavam = job.get("operation") == "regenerate-bhavam"
        self.emit(job, "status",
                  ("Stopping bhavam regeneration after the current "
                   "verse; completed bhavam and the previous book are kept"
                   if bhavam else
                   "Stopping image regeneration after the current image; "
                   "completed images and the previous book are kept"),
                  stage="generation" if bhavam else "images",
                  progress=job.get("progress", 5))

    def _process(self, job: dict, uploaded_bytes: bytes | None) -> None:
        job_dir = self.job_dir(job["id"])
        input_pdf = job_dir / "input.pdf"
        try:
            with self._run_lock:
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
                if job.get("source_type") == "website":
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
                    if checkpoint_usable:
                        self.emit(job, "progress",
                                  "Website extraction reused from "
                                  "checkpoint (page not fetched again)",
                                  stage="download", progress=8)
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
                          "Website text ready; starting processing"
                          if job.get("source_type") == "website"
                          else "PDF ready; starting processing",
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
        except PipelineCancelled as exc:
            job["status"] = "interrupted"
            job["error"] = ""
            self.emit(job, "status", str(exc),
                      stage=("generation" if job.get("operation")
                             == "regenerate-bhavam" else "images"),
                      progress=job.get("progress", 5))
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
    match = re.search(r"regenerate bhavam (\d+)/(\d+)", text)
    if match:
        done, total = int(match.group(1)), int(match.group(2))
        return "generation", 10 + 80 * max(done - 1, 0) / max(total, 1)
    if text.startswith("regenerate bhavam"):
        return "generation", 8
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
<style>body{font-family:system-ui,sans-serif;margin:40px auto;max-width:360px;
padding:0 20px}input{width:100%;padding:12px;font-size:18px;text-align:center;
letter-spacing:2px;text-transform:uppercase;box-sizing:border-box}
button{width:100%;padding:12px;margin-top:12px;font-size:16px;cursor:pointer}
.bad{color:#b3261e}
</style></head>
<h2>Telugu Book</h2>
<p>Enter the access code shown in Settings &amp; Access in the Web UI
on the Mac.</p>
__ERROR__
<form method="post" action="/login">
<input name="code" autocomplete="one-time-code" autocapitalize="characters"
 placeholder="XXXX-XXXX-XXXX" autofocus>
<button type="submit">Open</button></form>
<p>Use only on the same Wi-Fi or your family's private Tailscale network.
Do not share this code publicly.</p>
</body></html>"""


class WebApp:
    def __init__(self, data_dir: Path = Path("web-data"), **manager_kwargs):
        self.manager = JobManager(Path(data_dir), **manager_kwargs)
        self.port = 8765
        self._client_ip_override: str | None = None  # tests simulate LAN
        self._code_lock = threading.Lock()
        self._login_lock = threading.Lock()
        # client IP -> {"failures": int, "locked_until": monotonic seconds}
        self._login_failures: dict[str, dict[str, float]] = {}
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
                                   **access_urls(port)}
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
                            ocr_langs=(query.get("ocr_langs") or [""])[0],
                            image_model=(query.get("image_model")
                                         or [""])[0]))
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
                            r"/api/jobs/([a-f0-9]{12})/images", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            self.send_json({"images": manager.images(job)})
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
                        elif app.check_code((form.get("code") or [""])[0]):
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
                                f"{_cookie_token(app.access_code)}; "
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
                    elif match := re.fullmatch(
                            r"/api/jobs/([a-f0-9]{12})/regenerate-images",
                            path):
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
                        job = self.job_or_404(match.group(1))
                        if job:
                            manager.stop(job)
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
                    if options["source_language"] == "auto":
                        raise ValueError(
                            "Source language Auto is for Website URL "
                            "sources; choose Sanskrit, Telugu, Hindi or "
                            "English for a PDF")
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
                    source_type = (payload.get("source_type") or "url")
                    if source_type not in {"url", "website"}:
                        raise ValueError("Unknown source type")
                    if not url:
                        raise ValueError(
                            "Paste a website URL first"
                            if source_type == "website" else
                            "Paste a PDF or archive.org URL first")
                    assert_public_url(url)
                    options = _options_from(payload)
                    if source_type == "website":
                        # Pages do not apply; sample = first paragraphs.
                        options["pages"] = None
                        if options["sample"] and not options["max_verses"]:
                            options["max_verses"] = 12
                    elif options["source_language"] == "auto":
                        raise ValueError(
                            "Source language Auto is for Website URL "
                            "sources; choose Sanskrit, Telugu, Hindi or "
                            "English for a PDF")
                    job = manager.create_job(options, {
                        "type": source_type, "url": url, "name": url,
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
            urls = access_urls(port)
            for url in urls["urls"]:
                print(f"From other devices on the same Wi-Fi: {url}")
            for url in urls["tailscale_urls"]:
                print("Family over internet (private Tailscale): "
                      f"{url}")
            if not urls["tailscale_urls"]:
                print("Family over internet: install/sign in to "
                      "Tailscale on this Mac, then restart this server "
                      "to see the private Tailscale address.")
            print(f"Access code for other devices: {self.access_code}")
            print("Private access only: same Wi-Fi or Tailscale. Do not "
                  "port-forward, use Tailscale Funnel, or otherwise "
                  "expose this publicly. Anyone with the code has full "
                  "job control. If macOS asks, click Allow for "
                  "incoming connections.")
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
           ocr_langs: str = "", image_model: str = "") -> dict:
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
    ok, detail = image_backend_available(image_model or None)
    checks.append({"label": "Local images", "ok": ok, "detail": detail})
    return {"checks": checks}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="telugu-book-web",
        description="Local web UI + chatbot for the Telugu book pipeline")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Bind address (default LAN/private Tailscale, access-code "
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
:root{color-scheme:light;--navy:#10233f;--navy2:#1c3d6e;--navy3:#2a5298;--gold:#c9a227;--gold2:#ecd27a;--goldsoft:#fdf6dd;
--bg:#f5f2ea;--card:#fffdf8;--ink:#1b2637;--muted:#6b7689;--line:#e6e0d2;--line2:#d8d2c2;--bad:#b3261e;--ok:#177245;--warn:#9a6a00;
--radius:18px;--radius-s:12px;--shadow:0 1px 2px rgba(16,35,63,.05),0 10px 30px -12px rgba(16,35,63,.16);
--shadow-lift:0 2px 4px rgba(16,35,63,.06),0 18px 40px -14px rgba(16,35,63,.25)}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI","Noto Sans Telugu","Noto Sans",sans-serif;background:radial-gradient(1100px 500px at 85% -10%,#efe3bd33,transparent 60%),var(--bg);color:var(--ink);line-height:1.55;font-size:15.5px;-webkit-font-smoothing:antialiased}
h1,h2,h3{letter-spacing:-.01em}button,input,select,textarea{font:inherit}
::selection{background:var(--gold2)}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:22px;margin-bottom:16px;box-shadow:var(--shadow)}
h2{font-size:18px;margin:0 0 8px;color:var(--navy);font-weight:750}
.step{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,var(--gold),var(--gold2));color:var(--navy);font-size:13px;font-weight:800;margin-right:9px;vertical-align:-6px;box-shadow:0 3px 8px -2px rgba(201,162,39,.7)}
.stephead{font-weight:750;color:var(--navy);margin:22px 0 6px;font-size:15.5px;display:flex;align-items:center}
.stephead:first-of-type{margin-top:10px}
label{display:block;font-size:12.5px;font-weight:650;letter-spacing:.02em;color:#4a5872;margin:14px 0 6px}
input,select,textarea{width:100%;padding:11px 13px;border:1.5px solid var(--line2);border-radius:var(--radius-s);background:#fff;color:var(--ink);min-height:44px;transition:border-color .15s,box-shadow .15s}
input::placeholder,textarea::placeholder{color:#a3abbc}
input:hover,select:hover,textarea:hover{border-color:#c4bda6}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--gold);box-shadow:0 0 0 3px rgba(201,162,39,.22)}
input[type=file]{padding:9px 12px;background:#fbf9f2}
input:disabled,select:disabled,textarea:disabled{background:#f1eee4;color:var(--muted)}
button{background:linear-gradient(180deg,var(--navy2),var(--navy));color:#fff;border:0;border-radius:var(--radius-s);padding:11px 18px;font-weight:700;cursor:pointer;min-height:44px;box-shadow:0 6px 16px -8px rgba(16,35,63,.65);transition:transform .12s,box-shadow .12s,filter .12s}
button:hover{filter:brightness(1.14);transform:translateY(-1px)}button:active{transform:translateY(0)}
button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid rgba(201,162,39,.55);outline-offset:2px}
button.secondary{background:#fff;color:var(--navy);border:1.5px solid #c3cddd;box-shadow:none}
button.secondary:hover{border-color:var(--navy2);background:#f4f7fc;filter:none}
button:disabled{opacity:.42;cursor:not-allowed;transform:none;box-shadow:none}
#process{width:100%;background:linear-gradient(135deg,#b98f14,var(--gold) 45%,var(--gold2));color:var(--navy);font-size:17px;font-weight:800;padding:15px;margin-top:18px;border-radius:14px;box-shadow:0 12px 26px -10px rgba(201,162,39,.85)}
.row{display:flex;gap:12px;align-items:end}.row>*{flex:1;min-width:0}
.check{display:flex;gap:10px;align-items:center;margin-top:13px;color:var(--ink);font-size:14px;font-weight:550;cursor:pointer}
.check input{width:19px;height:19px;min-height:0;accent-color:var(--navy2);flex:0 0 auto;cursor:pointer}
.tabs{display:flex;gap:6px;background:#ece8db;border-radius:14px;padding:5px;margin:12px 0}
.tabs button{flex:1;background:transparent;color:var(--muted);border:0;padding:10px 6px;min-height:40px;box-shadow:none}
.tabs button:hover{transform:none;color:var(--navy)}
.tabs button.active{background:#fff;color:var(--navy);box-shadow:0 2px 8px rgba(16,35,63,.14)}
.bar{height:13px;background:#e9e4d4;border-radius:99px;overflow:hidden;flex:1;box-shadow:inset 0 1px 3px rgba(16,35,63,.12)}
.bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--navy2),var(--navy3) 55%,var(--gold));transition:width .45s ease}
.minibar{height:6px;background:#e9e4d4;border-radius:99px;overflow:hidden;margin-top:9px}
.minibar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--navy2),var(--gold))}
.stages{display:flex;flex-wrap:wrap;gap:7px;margin:14px 0}
.stage{border:1px solid var(--line);border-radius:99px;padding:5px 12px;font-size:12px;font-weight:600;color:var(--muted);background:#fbf9f2}
.stage.active{border-color:var(--gold);color:var(--navy);font-weight:800;background:var(--goldsoft);box-shadow:0 0 0 3px rgba(201,162,39,.16)}
.stage.done{border-color:#bfe3cf;color:var(--ok);background:#f0faf4}
#log{overflow:auto;background:linear-gradient(180deg,#0d1c33,#0a1628);color:#dbe7fa;border:1px solid #1d3357;border-radius:14px;padding:16px 18px;font:12.5px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;word-break:break-word;box-shadow:inset 0 2px 14px rgba(0,0,0,.35)}
.jobgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(340px,100%),1fr));gap:12px}
.jobgrid .empty{grid-column:1/-1}
.job{border:1.5px solid var(--line);border-radius:14px;padding:13px 15px;cursor:pointer;background:#fff;transition:border-color .15s,box-shadow .15s,transform .12s;min-width:0}
.job:hover{border-color:var(--gold);box-shadow:var(--shadow);transform:translateY(-1px)}
.job.selected{border-color:var(--gold);background:linear-gradient(180deg,#fdf8e7,#fbf3d9);box-shadow:inset 4px 0 0 var(--gold),0 0 0 1px var(--gold),var(--shadow)}
.jobhead{display:flex;align-items:center;gap:9px}
.jobtitle{flex:1;min-width:0;color:var(--navy);font-size:15.5px;font-weight:750;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.jobpct{flex:0 0 auto;font-weight:800;color:var(--navy);font-size:13px;min-width:40px;text-align:right}
.jobmeta{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{display:inline-flex;align-items:center;max-width:100%;background:#f0ecdd;color:#5b6577;border:1px solid #e6dfc9;border-radius:99px;padding:2px 9px;font-size:11.5px;font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chip.model{max-width:190px;background:#e9eef7;border-color:#d5deee;color:var(--navy2)}
.jobbar{display:flex;align-items:center;gap:10px;margin-top:11px}
.jobbar .minibar{flex:1;margin-top:0}
.jobtools{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:14px}
.jobtools input[type=search]{flex:1 1 220px;margin:0}
.filterchips{display:flex;flex-wrap:wrap;gap:6px}
.filterchip{background:#fff;color:var(--muted);border:1.5px solid var(--line2);border-radius:99px;padding:6px 13px;font-size:12.5px;font-weight:700;box-shadow:none}
.filterchip:hover{border-color:var(--gold);color:var(--navy);transform:none;filter:none}
.filterchip.active{background:linear-gradient(145deg,var(--gold2),var(--gold));border-color:var(--gold);color:var(--navy)}
.filterchip .fcount{opacity:.65;font-weight:800;margin-left:4px}
.badge{flex:0 0 auto;display:inline-flex;align-items:center;gap:6px;border-radius:99px;padding:2px 11px;font-size:11.5px;font-weight:750;letter-spacing:.02em;text-transform:capitalize}
.badge::before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor}
.badge.running,.badge.queued,.badge.downloading{background:#e3ecfd;color:var(--navy2)}
.badge.running::before{animation:pulse 1.2s ease-in-out infinite}
.badge.done{background:#e2f4e9;color:var(--ok)}.badge.failed,.badge.error{background:#fde8e6;color:var(--bad)}.badge.interrupted{background:#fdf0d3;color:#92600a}
.badge.idle{background:#efece2;color:var(--muted)}
@keyframes pulse{50%{opacity:.25}}
.muted{color:var(--muted);font-size:13.5px}.bad{color:var(--bad)}.ok{color:var(--ok)}
.empty{border:1.5px dashed var(--line2);border-radius:14px;padding:26px 18px;text-align:center;color:var(--muted);background:#fbf9f2}
#chat{overflow:auto;display:flex;flex-direction:column;gap:12px;padding:6px 2px}
.msg{padding:12px 15px;border-radius:16px;max-width:90%;white-space:pre-wrap;line-height:1.6;box-shadow:0 2px 8px -4px rgba(16,35,63,.18)}
.msg.user{align-self:flex-end;background:linear-gradient(180deg,var(--navy2),var(--navy));color:#fff;border-bottom-right-radius:5px}
.msg.assistant{align-self:flex-start;background:#fff;border:1px solid var(--line);border-bottom-left-radius:5px}
.sources{font-size:12px;color:var(--muted);margin-top:8px;padding-top:7px;border-top:1px solid var(--line)}
a{color:var(--navy2);font-weight:650}
details{border-top:1px solid var(--line);padding:10px 0}summary{cursor:pointer;font-weight:700;color:var(--navy);padding:2px 0}
details.advanced,details.compact{border:1px solid var(--line);border-radius:14px;padding:12px 16px;margin-top:16px;background:#fcfaf3}
details.advanced h3{font-size:13px;letter-spacing:.06em;text-transform:uppercase;margin:20px 0 2px;color:var(--navy2)}
details.compact{margin:0 0 14px;background:var(--card);box-shadow:var(--shadow)}
details.review-card{border:1px solid var(--line);border-radius:14px;padding:12px 16px;margin:10px 0;background:#fff;transition:border-color .15s,box-shadow .15s}
details.review-card:hover{border-color:var(--gold);box-shadow:var(--shadow)}
details.review-card[open]{border-color:#c3cddd;box-shadow:var(--shadow)}
.verse{white-space:pre-wrap;line-height:1.7}
.pill{display:inline-block;background:#e9eef7;border-radius:99px;padding:3px 11px;font-size:12px;font-weight:700;color:var(--navy);margin-right:6px}
#downloads{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(240px,100%),1fr));gap:12px}
#downloads a{display:flex;align-items:center;gap:10px;background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;text-decoration:none;color:var(--navy);box-shadow:var(--shadow);transition:border-color .15s,transform .12s}
#downloads a:hover{border-color:var(--gold);transform:translateY(-1px)}
#downloads .dlsize{margin-left:auto;color:var(--muted);font-size:12.5px;font-weight:600;white-space:nowrap}
.panel[hidden]{display:none}
.app{min-height:100vh}
.sidebar{position:fixed;inset:0 auto 0 0;width:262px;background:linear-gradient(185deg,#16294b,var(--navy) 45%,#0a1830);color:#fff;display:flex;flex-direction:column;padding:22px 14px 16px;z-index:40;transition:width .2s,transform .25s;box-shadow:6px 0 30px -18px rgba(10,24,48,.8)}
.brand{display:flex;gap:13px;align-items:center;padding:2px 8px 20px;border-bottom:1px solid rgba(255,255,255,.13);margin-bottom:16px}
.brandmark{width:50px;height:50px;flex:0 0 auto;border-radius:15px;background:linear-gradient(145deg,var(--gold2),var(--gold) 60%,#a87f10);color:var(--navy);display:flex;align-items:center;justify-content:center;box-shadow:0 10px 22px -8px rgba(201,162,39,.9),inset 0 1px 0 rgba(255,255,255,.55)}
.brand h1{margin:0;font-size:22px;font-weight:800}.brand .gold{color:var(--gold2)}
.brandsub{color:#a9bddd;font-size:11.5px;margin-top:3px;letter-spacing:.05em;text-transform:uppercase;font-weight:650}
.menu{display:flex;flex-direction:column;gap:4px}
.navitem{display:flex;align-items:center;gap:12px;width:100%;text-align:left;background:transparent;color:#c9d6ee;border:0;border-radius:12px;padding:11px 12px;font-weight:600;box-shadow:none;position:relative}
.navitem:hover{background:rgba(255,255,255,.08);color:#fff;transform:none;filter:none}
.navitem.active{background:linear-gradient(135deg,rgba(201,162,39,.28),rgba(201,162,39,.14));color:#ffe9a8;box-shadow:inset 3px 0 0 var(--gold)}
.navicon{width:24px;height:24px;flex:0 0 auto;display:flex;align-items:center;justify-content:center;font-size:15px;border-radius:8px;background:rgba(255,255,255,.08)}
.navitem.active .navicon{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}
.sidefoot{margin-top:auto;color:#8fa3c6;font-size:12px;line-height:1.65;padding:14px 10px 2px;border-top:1px solid rgba(255,255,255,.13)}
.content{margin-left:262px;transition:margin .2s;min-height:100vh}
.topbar{position:sticky;top:0;z-index:30;display:flex;align-items:center;gap:14px;background:rgba(245,242,234,.88);backdrop-filter:blur(10px);padding:13px 26px;border-bottom:1px solid var(--line)}
#menuToggle{background:#fff;color:var(--navy);border:1.5px solid var(--line2);width:44px;padding:9px 0;font-size:17px;box-shadow:none;flex:0 0 auto}
#pageTitle{font-size:21px;font-weight:800;color:var(--navy);line-height:1.15}
.topsub{color:var(--muted);font-size:12.5px;margin-top:1px}
#topJobPill{margin-left:auto;display:none;align-items:center;gap:8px;background:#fff;border:1px solid var(--line);border-radius:99px;padding:6px 14px 6px 10px;font-size:12.5px;font-weight:650;color:var(--navy);box-shadow:var(--shadow);max-width:46vw;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
main{display:block;max-width:1160px;margin:0 auto;padding:26px 26px 44px}
.view[hidden]{display:none}.view.narrow{max-width:800px;margin:0 auto}
.viewhead{margin:0 0 16px}.viewhead p{margin:0;font-size:14.5px}
.statgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:16px}
.stat{position:relative;overflow:hidden;background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:20px;transition:transform .12s,box-shadow .12s}
.stat:hover{transform:translateY(-2px);box-shadow:var(--shadow-lift)}
.stat::before{content:"";position:absolute;inset:0 auto 0 0;width:5px;background:linear-gradient(180deg,var(--navy2),var(--gold))}
.stat .staticon{position:absolute;top:14px;right:16px;width:38px;height:38px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:17px;background:#eef2f9;color:var(--navy2)}
.stat span{display:block;font-size:36px;font-weight:850;color:var(--navy);line-height:1}
.stat label{margin:8px 0 0;font-size:12.5px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}
.helpsteps{line-height:1.8;padding-left:22px;margin:8px 0}
#log{height:calc(100vh - 300px);min-height:340px}
#chat{height:calc(100vh - 445px);min-height:280px}
.scrim{display:none}
body.nav-collapsed .sidebar{width:82px}body.nav-collapsed .content{margin-left:82px}
body.nav-collapsed .brandtext,body.nav-collapsed .navlabel,body.nav-collapsed .sidefoot{display:none}
body.nav-collapsed .navitem{justify-content:center;padding:11px 0}body.nav-collapsed .brand{justify-content:center;padding-left:0;padding-right:0}
@media(max-width:900px){.sidebar{transform:translateX(-106%);width:272px;box-shadow:0 0 50px rgba(0,0,0,.4)}
body.nav-open .sidebar{transform:none}.content{margin-left:0!important}
body.nav-open .scrim{display:block;position:fixed;inset:0;background:rgba(10,20,40,.5);z-index:35;backdrop-filter:blur(2px)}
main{padding:18px 13px 96px}.topbar{padding:11px 14px}.statgrid{grid-template-columns:repeat(2,1fr);gap:11px}
.card{padding:17px}#topJobPill{display:none!important}.row{flex-wrap:wrap}.row>*{flex:1 1 140px}
#log{height:calc(100vh - 300px);min-height:300px}#chat{height:320px}.msg{max-width:94%}
.bottomnav{display:flex!important}}
.bottomnav{display:none;position:fixed;left:10px;right:10px;bottom:10px;z-index:45;background:rgba(16,35,63,.96);backdrop-filter:blur(10px);border-radius:20px;padding:7px;box-shadow:0 18px 40px -12px rgba(10,24,48,.65)}
.bottomnav button{flex:1;background:transparent;color:#c9d6ee;border:0;box-shadow:none;border-radius:14px;padding:8px 2px;min-height:52px;font-size:10.5px;font-weight:700;display:flex;flex-direction:column;align-items:center;gap:3px}
.bottomnav button .bicon{font-size:17px;line-height:1}
.bottomnav button:hover{transform:none;filter:none;color:#fff}
.bottomnav button.active{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy)}

.hero{background:linear-gradient(135deg,#10233f,#1d3a68 60%,#7a5c08);color:#fff;border-radius:20px;padding:26px;margin-bottom:16px;box-shadow:var(--shadow-lift)}
.hero h2{color:#fff;font-size:27px;margin:0 0 6px}.hero p{color:#d7e2f4;margin:0 0 18px;max-width:640px;line-height:1.55}
.hero .primary{background:linear-gradient(145deg,var(--gold2),var(--gold));color:var(--navy);font-size:16px;padding:14px 26px;border-radius:14px}
.nextstep{background:#fdf8e7;border:1.5px solid #e8d9a0;border-radius:14px;padding:14px 16px;margin-top:12px;line-height:1.55}
.helptext{color:var(--muted);font-size:13px;line-height:1.55;margin:6px 0 0}
.field-error{display:none;background:#fde8e6;color:var(--bad);border-radius:12px;padding:12px 14px;margin-top:14px;font-weight:650}
.summarybox{background:#f4f7fc;border:1.5px solid #d5deee;border-radius:14px;padding:14px 16px;margin-top:16px;line-height:1.65}
.summarybox b{color:var(--navy)}
.sourcecards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;background:none;padding:0}
.sourcecards button{background:#fff;border:2px solid var(--line2);border-radius:16px;padding:16px 12px;text-align:left;color:var(--ink);min-height:96px}
.sourcecards button .srctitle{display:block;font-size:16px;font-weight:800;color:var(--navy);margin-bottom:5px}
.sourcecards button .srcdesc{display:block;font-size:12.5px;color:var(--muted);line-height:1.45;font-weight:550}
.sourcecards button.active{border-color:var(--gold);background:#fdf8e7;box-shadow:0 0 0 3px rgba(201,162,39,.2)}
.wizardsteps{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 6px}
.wizardsteps span{background:#ece8db;color:var(--muted);border-radius:99px;padding:7px 14px;font-size:13px;font-weight:750}
.wizardsteps span b{color:var(--navy)}
.jobactions{display:flex;gap:8px;align-items:center;margin-top:12px;flex-wrap:wrap}
.jobactions button,.jobactions a.btn{min-height:42px;padding:9px 15px;border-radius:11px;font-weight:750;text-decoration:none;display:inline-flex;align-items:center}
.jobactions a.btn{background:linear-gradient(180deg,var(--navy2),var(--navy));color:#fff}
.jobmenu{border:0;padding:0;margin-left:auto}.jobmenu summary{list-style:none;background:#fff;border:1.5px solid #c3cddd;border-radius:11px;padding:9px 14px;min-height:42px}
.jobmenu .menulinks{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
.jobmenu .menulinks button{min-height:38px;padding:7px 12px;font-size:13px}
.loghead{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.loghead .big{font-size:19px;font-weight:800;color:var(--navy)}
.logline-error{color:#ffb4ab;font-weight:700}.logline-ok{color:#9fe8bb}
.copyrow{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0}
.copyrow button{min-height:38px;padding:7px 13px;font-size:13px}
#toast{position:fixed;left:50%;bottom:96px;transform:translateX(-50%) translateY(20px);background:var(--navy);color:#fff;border-radius:14px;padding:13px 20px;font-weight:700;box-shadow:0 18px 40px -12px rgba(0,0,0,.5);opacity:0;pointer-events:none;transition:.25s;z-index:80;max-width:92vw;text-align:center}
#toast.show{opacity:1;transform:translateX(-50%)}
@media(max-width:700px){.sourcecards{grid-template-columns:1fr}.sourcecards button{min-height:0}.hero{padding:20px}.hero h2{font-size:23px}.statgrid{grid-template-columns:repeat(2,1fr)}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style></head><body>
<div class="app">
<aside class="sidebar" id="sidebar">
 <div class="brand"><div class="brandmark" aria-hidden="true"><svg width="27" height="27" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 6c-1.8-1.5-4.2-2.2-7-2.2v13.2c2.8 0 5.2.7 7 2.2 1.8-1.5 4.2-2.2 7-2.2V3.8c-2.8 0-5.2.7-7 2.2z"/><path d="M12 6v13.2"/></svg></div><div class="brandtext"><h1>Telugu <span class="gold">Book</span></h1><div class="brandsub">Local book studio</div></div></div>
 <nav class="menu" aria-label="Main menu">
  <button type="button" class="navitem active" data-nav="dashboard"><span class="navicon">▦</span><span class="navlabel">Dashboard</span></button>
  <button type="button" class="navitem" data-nav="new"><span class="navicon">＋</span><span class="navlabel">New Book</span></button>
  <button type="button" class="navitem" data-nav="jobs"><span class="navicon">▤</span><span class="navlabel">My Books</span></button>
  <button type="button" class="navitem" data-nav="log"><span class="navicon">☰</span><span class="navlabel">Progress</span></button>
  <button type="button" class="navitem" data-nav="review"><span class="navicon">✎</span><span class="navlabel">Review</span></button>
  <button type="button" class="navitem" data-nav="chat"><span class="navicon">◐</span><span class="navlabel">Chat</span></button>
  <button type="button" class="navitem" data-nav="downloads"><span class="navicon">↓</span><span class="navlabel">Downloads</span></button>
  <button type="button" class="navitem" data-nav="settings"><span class="navicon">⚙</span><span class="navlabel">Settings &amp; Access</span></button>
  <button type="button" class="navitem" data-nav="help"><span class="navicon">?</span><span class="navlabel">Help</span></button>
 </nav>
 <div class="sidefoot">Runs locally on this Mac.<br>Same Wi-Fi / private Tailscale access in Settings.</div>
</aside>
<div class="scrim" id="scrim"></div>
<div class="content">
 <div class="topbar"><button type="button" id="menuToggle" aria-label="Toggle menu">☰</button>
  <div><div id="pageTitle">Dashboard</div><div class="topsub" id="pageSub">Sanskrit · Telugu · Hindi · English → Telugu book</div></div><div id="topJobPill"></div></div>
<main>
<section class="view" id="view-dashboard" data-view="dashboard">
 <div class="hero"><h2>Make a Telugu book</h2>
 <p>Choose a Sanskrit, Telugu, Hindi or English book or webpage. Everything runs locally on this Mac — just follow the three steps.</p>
 <button type="button" class="primary" data-go="new">＋ Start a New Book</button></div>
 <div class="statgrid">
  <div class="stat"><div class="staticon" aria-hidden="true">▤</div><span id="dashTotal">0</span><label>Total jobs</label></div>
  <div class="stat"><div class="staticon" aria-hidden="true">▶</div><span id="dashRunning">0</span><label>Running</label></div>
  <div class="stat"><div class="staticon" aria-hidden="true">✓</div><span id="dashDone">0</span><label>Done</label></div>
  <div class="stat"><div class="staticon" aria-hidden="true">!</div><span id="dashFailed">0</span><label>Failed</label></div>
 </div>
 <div class="card"><h2>Your current book</h2><div id="dashSelected" class="muted">No book selected yet.</div>
  <div id="dashNext" class="nextstep">Tap <b>Start a New Book</b> above, or pick a book below.</div>
  <div class="row" style="margin-top:14px" id="dashActions"></div>
  <p class="helptext" id="dashHealth">Checking setup…</p></div>
 <div class="card"><h2>Recent books</h2><div id="dashJobs" class="jobgrid">No jobs yet. Start with New Book.</div></div>
</section>
<section class="view narrow" id="view-new" data-view="new" hidden>
 <div class="card">
  <div class="wizardsteps" aria-label="Three steps"><span><b>1</b> Choose source</span><span><b>2</b> Language &amp; pages</span><span><b>3</b> Model, images &amp; start</span></div>
  <div class="stephead" style="margin-top:0"><span class="step">1</span>Where is your book?</div>
  <div class="tabs sourcecards" role="group" aria-label="Choose source type"><button id="tabLocal" class="active"><span class="srctitle">📄 PDF file</span><span class="srcdesc">A book PDF saved on this computer</span></button>
  <button id="tabUrl"><span class="srctitle">🔗 PDF link</span><span class="srcdesc">Direct PDF link or archive.org book link</span></button>
  <button id="tabWebsite"><span class="srctitle">🌐 Webpage</span><span class="srcdesc">An article/webpage — English, Hindi, Sanskrit or Telugu</span></button></div>
  <div id="localPane"><label>PDF from this computer</label><p class="helptext">Scanned or digital PDF. Large books are fine.</p>
   <input id="pdfFile" type="file" accept="application/pdf,.pdf"></div>
  <div id="urlPane" hidden><label>Direct PDF URL or archive.org item link</label><p class="helptext">Use this for a PDF link — not a normal webpage. For a webpage, choose Webpage above.</p>
   <input id="pdfUrl" placeholder="https://archive.org/details/gita-ananda-bhashya-tika/page/n106/mode/1up"></div>
  <div id="websitePane" hidden><label>Public website / article URL</label>
   <input id="websiteUrl" placeholder="https://example.com/article">
   <p class="muted">Headings become chapters, paragraphs become Telugu paragraphs. Choose Source language <b>Auto</b> (Telugu-script page → Telugu verse mode, Devanagari page → Hindi, otherwise English), Hindi/English, Sanskrit for Devanagari verse mode, or Telugu for Telugu-script Sanskrit verses. Pages are ignored; use Maximum verses/paragraphs / Sample mode.</p></div>
<div class="stephead"><span class="step">2</span>Language &amp; pages</div>
<label>Source language</label><select id="sourceLanguage" data-scope="new" data-option="source_language">
   <option value="sanskrit" selected>Sanskrit — Devanagari verses, pratipadartha, tatparyam, vivaranam</option>
   <option value="telugu">Telugu — Telugu-script Sanskrit verses, pratipadartha, tatparyam, vivaranam</option>
   <option value="auto">Auto — website only (Telugu script → Telugu, Devanagari → Hindi, else English)</option>
   <option value="hindi">Hindi — paragraph-wise Telugu translation</option>
   <option value="english">English — paragraph-wise Telugu translation</option></select>
  <div class="row"><div><label>Pages</label><p class="helptext">Examples: <b>1-5</b> for a sample, <b>10-20</b> for a section, or leave blank for the full book.</p><input id="pages" data-scope="new" data-option="pages" placeholder="1-2 sample · blank = full book"></div>
  <div><label>Maximum verses / paragraphs</label><input id="maxVerses" data-scope="new" data-option="max_verses" type="number" min="1" max="100000" placeholder="blank = no limit"></div></div>
  <label class="check"><input id="sample" data-scope="new" data-option="sample" type="checkbox"> <b>Sample first (recommended)</b> — pages 1–5 (PDF) or first 12 paragraphs (webpage). Check quality before the full book.</label>
<label>Book title (optional)</label><input id="title" data-scope="new" data-option="title" placeholder="వారుణోపపురాణం">
  <label>Subtitle (optional)</label><input id="subtitle" data-scope="new" data-option="subtitle" placeholder="అష్టాదశ ఉపపురాణాలలో ఒకటి">
  <label>Source note (optional)</label><input id="sourceNote" data-scope="new" data-option="source_note" placeholder="మూల ప్రతి / manuscript / collection details">
<div class="stephead"><span class="step">3</span>Model, images &amp; start</div>
  <label>Local model (new jobs only) — translation model</label><p class="helptext">Recommended: <b>gemma4:31b</b> if installed. Only models installed on this Mac are listed.</p><select id="model" data-scope="new" data-option="model" data-model-role="model"></select>
  <label>Quality model for auto-flagged verses only (optional)</label><select id="qualityModel" data-scope="new" data-option="quality_model" data-model-role="quality_model" data-blank="None (flag only, no re-run)"></select>
  <label>Speed (parallel workers)</label><p class="helptext">Recommended: <b>4</b>. Higher is not always faster and can overload the model.</p><select id="workers" data-scope="new" data-option="workers"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>8</option><option>12</option><option>16</option><option>24</option><option>32</option><option>48</option><option>64</option></select>
  <label class="check"><input id="images" data-scope="new" data-option="images" type="checkbox" checked> Generate cover + scene images</label>
  <label class="check"><input id="correction" data-scope="new" data-option="ocr_correction" type="checkbox" checked> Local-LLM OCR correction</label>
  <label class="check"><input id="ForceOcr" data-scope="new" data-option="force_ocr" type="checkbox"> <b>Force OCR</b> — tick for Varuna / damaged Devanagari text layer (ignore digital text, OCR every page)</label>
  <details class="advanced"><summary>Advanced options</summary>
  <p class="muted">Every processing option is here. Defaults are sensible; changing some options on Resume redoes only the affected checkpoints (for example OCR settings redo OCR, model settings redo generation).</p>
  <label>Output file name</label><input id="OutputName" data-scope="new" data-option="output_name" type="text" value="telugu-book" placeholder="telugu-book" >
  <label>Book introduction (optional; blank = generate locally)</label><textarea id="Introduction" data-scope="new" data-option="introduction" rows="4" placeholder="Leave blank to generate from the processed book"></textarea>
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
  <label class="check"><input id="OcrOnly" data-scope="new" data-option="ocr_only" type="checkbox"> OCR only — save raw OCR text, no translation/book</label>
  <h3>Book content</h3>
  <label>Vivaranam/summary minimum words (blank = automatic)</label><input id="SummaryMinWords" data-scope="new" data-option="summary_min_words" type="number" value="" placeholder="" min="1" max="10000">
  <label class="check"><input id="ShowDevanagari" data-scope="new" data-option="show_devanagari" type="checkbox" checked> Show Devanagari original (Sanskrit mode)</label>
  <label>Telugu font</label><input id="TeluguFont" data-scope="new" data-option="telugu_font" type="text" value="Noto Serif Telugu" placeholder="" >
  <label>Devanagari font</label><input id="DevanagariFont" data-scope="new" data-option="devanagari_font" type="text" value="Noto Serif Devanagari" placeholder="" >
  <h3>Images</h3>
  <label>Image frequency</label><select id="ImageFrequency" data-scope="new" data-option="image_frequency"><option value="scene" selected>Scene images</option><option value="chapter">One per chapter</option><option value="verse">One per verse/paragraph</option><option value="section">One per section</option></select>
  <label>Scene image about every N verses/paragraphs</label><input id="ImageEvery" data-scope="new" data-option="image_every" type="number" value="12" placeholder="" min="1" max="100">
  <label>Local image model preset</label><select id="ImageModel" data-scope="new" data-option="image_model"><option value="Tongyi-MAI/Z-Image-Turbo" selected>High quality (recommended) — Z-Image-Turbo · ~33 GB first download · 9 steps</option><option value="black-forest-labs/FLUX.2-klein-4B">Fast quality — FLUX.2-klein-4B · ~24 GB first download · 4 steps</option><option value="Qwen/Qwen-Image-2512">Best detail, very slow — Qwen-Image-2512 · ~58 GB first download · 50 steps · slow on Mac/MPS</option><option value="stabilityai/stable-diffusion-xl-base-1.0">Balanced/current — SDXL base · smaller download · 40 steps</option><option value="__custom__">Custom model ID…</option></select><label>Custom image model ID (only if Custom selected)</label><input data-custom-image-model="new" type="text" value="" placeholder="owner/model-name"><p class="muted">First use downloads the selected model once; after that it runs locally/offline. Keep the Mac awake during the download and image generation. Sample one cover/scene first before a full book.</p>
  <label>Image size</label><input id="ImageSize" data-scope="new" data-option="image_size" type="number" value="1024" placeholder="" min="256" max="2048">
  <label>Image style</label><textarea id="ImageStyle" data-scope="new" data-option="image_style" rows="4" placeholder="">authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark</textarea>
  <h3>Local LLM server</h3>
  <label>Local LLM backend</label><select id="LlmBackend" data-scope="new" data-option="llm_backend"><option value="ollama" selected>Ollama</option><option value="llamacpp">llama.cpp</option></select>
  <label>Local LLM URL (this Mac only)</label><input id="LlmUrl" data-scope="new" data-option="llm_url" type="text" value="http://127.0.0.1:11434" placeholder="" >
  <label>LLM timeout (seconds)</label><input id="LlmTimeout" data-scope="new" data-option="llm_timeout" type="number" value="900" placeholder="" min="10" max="7200">
  <label>LLM retries</label><input id="LlmRetries" data-scope="new" data-option="llm_retries" type="number" value="3" placeholder="" min="0" max="10">
  <p class="muted">Model dropdowns list models installed in Ollama. With llama.cpp, choose/type the served model name in the main model dropdown if it is listed; the server must be running locally.</p>
  <h3>Resume behaviour</h3>
  <label class="check"><input id="RetryFailed" data-scope="new" data-option="retry_failed" type="checkbox" checked> Retry failed pages/verses/images</label>
  </details>
  <div class="summarybox" id="startSummary">Your choices will appear here before you start.</div>
  <div class="field-error" id="wizardError" role="alert"></div>
  <p class="muted">Tip: sample a few pages first, check the result, then run the full book. You can stop and Resume later — finished work is kept.</p>
    <button id="process" style="width:100%">▶ Start making my Telugu book</button>
  <div id="uploadProgress" class="muted" style="margin-top:8px"></div>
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
 <div class="card"><h2>Selected job progress</h2>
  <div id="jobTitle" class="muted">Select or start a job.</div>
  <div class="row" style="margin:12px 0"><div class="bar"><i id="progressFill" style="width:0%"></i></div>
  <strong id="progressText" style="flex:0 0 58px;text-align:right">0%</strong></div>
  <div id="detail"></div><div id="stages" class="stages"></div>
  <div id="stats" class="muted"></div>
  <div class="row"><button class="secondary" id="resume" disabled>Resume</button>
  <button class="secondary" id="goRegenerateImages" disabled>Regenerate images</button>
  <button class="secondary" id="goRegenerateBhavam" disabled>Regenerate bhavam</button>
  <button class="secondary" id="stopImages" disabled>Stop regeneration</button>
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
  <label class="check"><input id="moreForceOcr" data-scope="more" data-option="force_ocr" type="checkbox"> <b>Force OCR</b> — tick for Varuna / damaged Devanagari text layer (ignore digital text, OCR every page)</label>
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
  <label>Local image model preset</label><select id="moreImageModel" data-scope="more" data-option="image_model"><option value="Tongyi-MAI/Z-Image-Turbo" selected>High quality (recommended) — Z-Image-Turbo · ~33 GB first download · 9 steps</option><option value="black-forest-labs/FLUX.2-klein-4B">Fast quality — FLUX.2-klein-4B · ~24 GB first download · 4 steps</option><option value="Qwen/Qwen-Image-2512">Best detail, very slow — Qwen-Image-2512 · ~58 GB first download · 50 steps · slow on Mac/MPS</option><option value="stabilityai/stable-diffusion-xl-base-1.0">Balanced/current — SDXL base · smaller download · 40 steps</option><option value="__custom__">Custom model ID…</option></select><label>Custom image model ID (only if Custom selected)</label><input data-custom-image-model="more" type="text" value="" placeholder="owner/model-name"><p class="muted">First use downloads the selected model once; after that it runs locally/offline. Keep the Mac awake during the download and image generation. Sample one cover/scene first before a full book.</p>
  <label>Image size</label><input id="moreImageSize" data-scope="more" data-option="image_size" type="number" value="1024" placeholder="" min="256" max="2048">
  <label>Image style</label><textarea id="moreImageStyle" data-scope="more" data-option="image_style" rows="4" placeholder="">authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark</textarea>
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
</section>
<section class="view" id="view-log" data-view="log" hidden>
 <div class="panel" id="panel-log"><div class="card">
 <div class="loghead"><span class="big" id="logStatus">No book selected</span><span class="muted" id="logDetail"></span>
 <label class="check" style="margin:0 0 0 auto"><input type="checkbox" id="autoScroll" checked> Auto-scroll</label></div>
 <p class="helptext">Plain status above; detailed log below. You can leave this page — processing continues. Stop/Resume keeps finished work.</p>
 <div id="log" style="margin-top:12px">Waiting for a job…</div></div></div>
</section>
<section class="view" id="view-review" data-view="review" hidden>
 <div class="panel" id="panel-review"><div class="card"><div class="muted selectedJobLabel">No job selected</div><p class="muted">Edit any field, tick Reviewed, Save review, then Resume to rebuild Word/PDF with your edits. Draft checkpoints are not overwritten.</p>
  <input id="verseSearch" placeholder="Search verses/paragraphs, meanings, page… (type a flag e.g. placeholder)">
  <div id="verses" class="muted" style="margin-top:10px">Verses appear after processing.</div></div></div>
</section>
<section class="view narrow" id="view-chat" data-view="chat" hidden>
 <div class="panel" id="panel-chat"><div class="card"><div class="muted selectedJobLabel" style="margin-bottom:10px">No job selected</div>
 <div id="chat"><div class="msg assistant">Process a PDF or website first. Then ask me about its verses/paragraphs, meanings, chapters or pages. Answers use only the processed file and show sources.</div></div>
 <label>Your question</label>
 <textarea id="question" rows="3" placeholder="ఈ శ్లోకం తాత్పర్యం ఏమిటి? / What does chapter 3 verse 5 mean?"></textarea>
 <button id="ask" style="width:100%;margin-top:10px" disabled>Ask chatbot</button>
 <div id="chatStatus" class="muted" style="margin-top:8px"></div>
</div></div>
</section>
<section class="view" id="view-downloads" data-view="downloads" hidden>
 <div class="card"><div class="muted selectedJobLabel">No job selected</div><p class="muted" style="margin-top:6px">Telugu PDF, Word document, report and source files appear here when available.</p>
 <div id="downloads" style="margin:12px 0"><span class="muted">No downloads yet — select or process a job.</span></div></div>
 <div class="card"><h2>Regenerate bhavam for this processed book</h2>
 <p class="muted">Bhavam is now the <b>detailed description</b> (aim 80–150 words, at least as long as vivaranam), not a short essence. Existing completed verses keep their old bhavam on ordinary Resume until you click here. Regenerating reuses OCR, correction, segmentation, pratipadartha, tatparyam, vivaranam and image checkpoints — <b>only bhavam is regenerated</b> — and Word/PDF are rebuilt. Previous bhavam/book are kept if generation fails. Watch progress in <b>Live Log</b>; Stop keeps completed verses and clicking Regenerate bhavam again resumes the remaining verses. Longer bhavam means more output tokens, so this takes longer per verse than the old short bhavam.</p>
 <label>Model for bhavam regeneration</label><select id="regenBhavamModel" data-model-role="model"></select>
 <label>Parallel workers</label><select id="regenBhavamWorkers"><option>1</option><option>2</option><option selected>4</option><option>6</option><option>8</option></select>
 <div class="row" style="margin-top:12px"><button id="regenAllBhavam" disabled>Regenerate all bhavam</button>
 <button class="secondary" id="stopBhavam" disabled>Stop bhavam regeneration</button></div></div>
 <div class="card"><h2>Regenerate images for this processed book</h2>
 <p class="muted">Choose an image preset/model, style, frequency and size, then regenerate the cover + scene images. OCR, correction, segmentation and verse/paragraph text checkpoints are reused — <b>no text is regenerated</b> — and Word/PDF are rebuilt. New scene prompts use the Hindu-authenticity instructions for Sanskrit/Telugu scripture. If a new image fails, the previous image and book are kept. Watch progress in <b>Live Log</b>; Stop keeps completed images and clicking Regenerate images again resumes the remaining images.</p>
 <label>Image model preset</label><select id="regenImageModel" data-image-option="image_model"><option value="Tongyi-MAI/Z-Image-Turbo" selected>High quality (recommended) — Z-Image-Turbo · ~33 GB first download · 9 steps</option><option value="black-forest-labs/FLUX.2-klein-4B">Fast quality — FLUX.2-klein-4B · ~24 GB first download · 4 steps</option><option value="Qwen/Qwen-Image-2512">Best detail, very slow — Qwen-Image-2512 · ~58 GB first download · 50 steps · slow on Mac/MPS</option><option value="stabilityai/stable-diffusion-xl-base-1.0">Balanced/current — SDXL base · smaller download · 40 steps</option><option value="__custom__">Custom model ID…</option></select>
 <label>Custom image model ID (only if Custom selected)</label><input data-custom-image-model="regen" type="text" value="" placeholder="owner/model-name">
 <p class="muted">First use downloads the selected model once (sizes in the preset labels); after that it runs locally/offline. Keep the Mac awake/plugged in. Test one cover/scene first if unsure.</p>
 <label>Image frequency</label><select id="regenImageFrequency" data-image-option="image_frequency"><option value="scene" selected>Scene images</option><option value="chapter">One per chapter</option><option value="verse">One per verse/paragraph</option><option value="section">One per section</option></select>
 <label>Scene image about every N verses/paragraphs</label><input id="regenImageEvery" data-image-option="image_every" type="number" value="12" min="1" max="100">
 <label>Image size</label><input id="regenImageSize" data-image-option="image_size" type="number" value="1024" min="256" max="2048">
 <label>Image style</label><textarea id="regenImageStyle" data-image-option="image_style" rows="4">authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark</textarea>
 <div class="row" style="margin-top:12px"><button id="regenAllImages" disabled>Regenerate all images</button>
 <button class="secondary" id="regenCoverImage" disabled>Regenerate cover only</button>
 <button class="secondary" id="stopImages2" disabled>Stop image regeneration</button></div>
 <h3>Existing images</h3><div id="imageList" class="muted">Select a processed job to list its cover/scene images.</div></div>
</section>
<section class="view" id="view-settings" data-view="settings" hidden>
 <div class="card"><h2>Defaults for new books</h2>
  <p class="muted">Local model <b>gemma4:31b</b> (if installed) · Correction model <b>qwen3:32b-q4_K_M</b> (if installed) · Parallel workers <b>4</b> · Quality model None · Vision model None · Review model Same as main · Image model High quality Z-Image-Turbo for new books (existing jobs keep their stored image model until changed). Every option can be changed per book in New Book → Advanced options, and per job in Books / Jobs → Resume settings.</p></div>
 <details class="compact" id="healthDetails"><summary>Setup status</summary><div id="health" class="muted">Checking…</div>
 <button class="secondary" id="refreshHealth" style="margin-top:10px">Recheck</button></details>
 <details class="compact" id="accessCard" hidden><summary>Access from other devices</summary>
 <div id="accessInfo" class="muted">Checking…</div>
 <button class="secondary" id="regenCode" style="margin-top:10px">Regenerate access code</button>
 <p class="muted"><b>Private access only:</b> do not port-forward or use Tailscale Funnel. Anyone with the access code has full job control. Tailscale sharing can reach other services on this Mac unless Tailscale access controls restrict family to this Mac on TCP 8765. If macOS asks about incoming connections, click Allow.</p></details>
</section>
<section class="view" id="view-help" data-view="help" hidden>
 <div class="card"><h2>Make a Telugu book</h2><ol class="helpsteps">
  <li>Open <b>New Book</b> and select a PDF file, paste a PDF / archive.org URL, or paste a <b>Website URL</b> (public article page).</li>
  <li>Choose <b>Source language</b>: Sanskrit (Devanagari verses with pratipadartha, tatparyam, vivaranam), Telugu (Telugu-script Sanskrit verses with the same fields, original shown once), Hindi or English (paragraph-wise Telugu translation), or Auto for a website.</li>
  <li>For a first test, enter Pages <b>1-5</b> or tick Sample mode (website: first 12 paragraphs). Blank Pages means the full book.</li>
  <li>Check model and workers, then click <b>Process</b>.</li>
  <li>Watch progress in <b>Live Log</b>. Select any job in <b>Books / Jobs</b> to see its progress, resume it, or process more pages in the same job.</li>
  <li>Fix any verse/paragraph in <b>Review</b>, save, then Resume in Books / Jobs to rebuild Word/PDF.</li>
  <li>Get the finished PDF/Word from <b>Downloads</b>, and ask questions about the processed file in <b>Chat</b>.</li>
  <li>To make bhavam detailed in an already processed book, select the job, open <b>Downloads → Regenerate bhavam</b>, choose model/workers, then <b>Regenerate all bhavam</b> (or one verse in Review). Other fields/images are reused and Word/PDF are rebuilt.</li>
  <li>To redo pictures only, select the processed job, open <b>Downloads → Regenerate images</b>, choose the image preset/style/frequency/size, then <b>Regenerate all images</b> (or cover only / one scene image). Text checkpoints are reused and Word/PDF are rebuilt.</li></ol></div>
 <div class="card"><h2>Monitor from phone or another device</h2>
  <p class="muted">Open <b>Settings &amp; Access</b> on this Mac. For the same Wi-Fi, share the Same Wi-Fi address. For family in another location, install/sign in to Tailscale on this Mac and each family device, invite family users or share only this Mac in Tailscale admin, then share the Family over internet (Tailscale) address. Keep the Mac awake/plugged in and Start Telugu Book running; family opens the Tailscale URL and enters the access code. Do not port-forward or use Funnel. If the Mac sleeps, the page is unreachable until it wakes.</p></div>
 <div class="card"><h2>Good to know</h2><p class="muted">Processing is fully local; meanings are machine drafts. Already-processed pages/verses are reused from checkpoints on Resume. Sample a few pages and approve quality before a full book.</p></div>
</section>
</main>
</div>
<nav class="bottomnav" aria-label="Quick menu">
<button type="button" data-go="dashboard"><span class="bicon">▦</span>Home</button>
<button type="button" data-go="new"><span class="bicon">＋</span>New</button>
<button type="button" data-go="jobs"><span class="bicon">▤</span>Jobs</button>
<button type="button" data-go="log"><span class="bicon">☰</span>Log</button>
<button type="button" data-go="chat"><span class="bicon">◐</span>Chat</button>
</nav>
</div>
</div>
<div id="toast" role="status" aria-live="polite"></div>
<script>
const $=id=>document.getElementById(id);
const VIEWS=['dashboard','new','jobs','log','review','chat','downloads','settings','help'];
const VIEW_TITLES={dashboard:'Dashboard',new:'New Book',jobs:'My Books',log:'Progress',review:'Review',chat:'Chat',downloads:'Downloads',settings:'Settings & Access',help:'Help'};
const VIEW_SUBS={dashboard:'Sanskrit · Telugu · Hindi · English → Telugu book',new:'Select a PDF or website, choose language and settings, then Process',jobs:'Your books and jobs — tap one to see what to do next',log:'What is happening now, in plain language',review:'Check and edit processed verses / paragraphs',chat:'Chat with the processed file; answers show sources',downloads:'Telugu PDF, Word and source files for the selected job',settings:'Setup health, other-device access and new-book defaults',help:'Everything is done in this Web UI — no command prompt'};
function showView(name){if(!VIEWS.includes(name))name='dashboard';
document.querySelectorAll('.view').forEach(v=>v.hidden=v.dataset.view!==name);
document.querySelectorAll('[data-nav]').forEach(b=>b.classList.toggle('active',b.dataset.nav===name));document.querySelectorAll('.bottomnav [data-go]').forEach(b=>b.classList.toggle('active',b.dataset.go===name));
$('pageTitle').textContent=VIEW_TITLES[name];$('pageSub').textContent=VIEW_SUBS[name]||'';document.body.classList.remove('nav-open');
if(location.hash!=='#'+name)history.pushState(null,'','#'+name);
if(name==='log'&&$('autoScroll').checked)$('log').scrollTop=$('log').scrollHeight;window.scrollTo(0,0)}
document.querySelectorAll('[data-nav]').forEach(b=>b.onclick=()=>showView(b.dataset.nav));
document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>showView(b.dataset.go));
window.addEventListener('hashchange',()=>showView(location.hash.slice(1)||'dashboard'));
$('menuToggle').onclick=()=>{if(window.innerWidth<=900)document.body.classList.toggle('nav-open');else document.body.classList.toggle('nav-collapsed')};
$('scrim').onclick=()=>document.body.classList.remove('nav-open');
function toast(msg){const t=$('toast');t.textContent=msg;t.classList.add('show');clearTimeout(t._h);t._h=setTimeout(()=>t.classList.remove('show'),3400)}
function plainStatus(j){if(!j)return'No book selected';const p=Math.round(j.progress||0);
if(['running','queued','downloading'].includes(j.status))return `Working… ${p}% — ${j.stage||'processing'}`;
if(j.status==='done')return 'Finished ✓ — your Telugu book is ready';
if(j.status==='interrupted')return `Stopped at ${p}% — tap Resume to continue`;
if(['failed','error'].includes(j.status))return 'Something went wrong — see the message below, then Resume';
return `${j.status} · ${p}%`}
function nextStepText(j){if(!j)return'Tap <b>Start a New Book</b> above, or pick a book below.';
if(['running','queued','downloading'].includes(j.status))return'<b>What next:</b> wait, or watch Progress. Keep this Mac awake and plugged in.';
if(j.status==='done')return'<b>What next:</b> download the Telugu PDF, chat about the book, or regenerate images / detailed bhavam.';
if(j.status==='interrupted')return'<b>What next:</b> tap Resume — finished pages and verses are kept, only unfinished work continues.';
if(['failed','error'].includes(j.status))return'<b>What next:</b> read the error in Progress, fix it if needed, then Resume. Finished work is kept.';
return'<b>What next:</b> open My Books and tap Resume.'}
function badge(st){const k=['queued','running','downloading','done','failed','error','interrupted'].includes(st)?st:'idle';return `<span class="badge ${k}">${esc(st||'idle')}</span>`}
function jobCard(j,go){const p=Math.round(j.progress||0);const o=j.options||{};const model=o.model||'';
const lang=(o.source_language||'sanskrit');const chip=(t,cls,title)=>t?`<span class="chip ${cls||''}"${title?` title="${esc(title)}"`:''}>${esc(t)}</span>`:'';
const r=j.report||{};const counts=r.verses_found?chip(`${r.verses_found} verses/paragraphs`)+chip(r.failed_verses?`${r.failed_verses} failed`:'0 failed')+chip(r.quality_flagged_verses?`${r.quality_flagged_verses} flagged`:''):'';
const pdf=(j.downloads||[]).find(d=>/\.pdf$/i.test(d.name));
let primary='';
if(j.status==='done'&&pdf)primary=`<a class="btn" href="/api/jobs/${j.id}/download/${encodeURIComponent(pdf.name)}" onclick="event.stopPropagation()">⬇ Download PDF</a>`;
else if(['running','queued','downloading'].includes(j.status))primary=`<button type="button" onclick="event.stopPropagation();selectJob('${j.id}');showView('log')">View progress</button>`;
else if(['interrupted','failed','error'].includes(j.status))primary=`<button type="button" onclick="event.stopPropagation();selectJob('${j.id}');showView('jobs')">Resume…</button>`;
else primary=`<button type="button" class="secondary" onclick="event.stopPropagation();selectJob('${j.id}');showView('jobs')">Open</button>`;
const menu=`<details class="jobmenu" onclick="event.stopPropagation()"><summary>More…</summary><div class="menulinks">
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('downloads')">Downloads</button>
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('chat')">Chat</button>
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('downloads')">Regenerate images / bhavam</button>
<button type="button" class="secondary" onclick="selectJob('${j.id}');showView('review')">Review</button></div></details>`;
return `<div class="job ${j.id===selected?'selected':''}" onclick="selectJob('${j.id}')${go?';showView(\'jobs\')':''}">
<div class="jobhead"><span class="jobtitle" title="${esc(j.title)}">${esc(j.title)}</span>${badge(j.status)}</div>
<div class="helptext">${esc(plainStatus(j))}</div>
<div class="jobbar"><div class="minibar"><i style="width:${p}%"></i></div><span class="jobpct">${p}%</span></div>
<div class="jobmeta">${chip(j.stage)}${chip(lang.charAt(0).toUpperCase()+lang.slice(1))}${chip(j.source_type==='website'?'webpage':'pages '+(o.pages||'full book'))}${counts}${chip(model,'model',model)}</div>
<div class="jobactions">${primary}${menu}</div></div>`}
function renderDashboard(){const running=jobs.filter(j=>['queued','running','downloading'].includes(j.status)).length;
$('dashTotal').textContent=jobs.length;$('dashRunning').textContent=running;
$('dashDone').textContent=jobs.filter(j=>j.status==='done').length;
$('dashFailed').textContent=jobs.filter(j=>['failed','error','interrupted'].includes(j.status)).length;
const sel=jobs.find(j=>j.id===selected);
$('dashSelected').innerHTML=sel?`<b>${esc(sel.title)}</b> — ${esc(plainStatus(sel))}${sel.detail?' · '+esc(sel.detail):''}`:'No book selected yet.';
$('dashNext').innerHTML=nextStepText(sel);
$('dashActions').innerHTML=sel?(
 ['running','queued','downloading'].includes(sel.status)?'<button type="button" data-go="log">View progress</button><button type="button" class="secondary" data-go="jobs">My Books</button>':
 sel.status==='done'?'<button type="button" data-go="downloads">⬇ Download book</button><button type="button" class="secondary" data-go="chat">Chat about this book</button><button type="button" class="secondary" data-go="jobs">My Books</button>':
 '<button type="button" data-go="jobs">Resume this book…</button><button type="button" class="secondary" data-go="log">View progress</button>')
 :'<button type="button" data-go="new">＋ New Book</button>';
document.querySelectorAll('#dashActions [data-go]').forEach(b=>b.onclick=()=>showView(b.dataset.go));
$('dashJobs').innerHTML=jobs.length?jobs.slice(0,5).map(j=>jobCard(j,true)).join(''):'<div class="empty">No jobs yet.<br>Start with <b>New Book</b>.</div>'}
let mode='local',selected=null,jobs=[],stages=[],events=null,verses=[],imagesList=[],moreModelJob=null,imagePanelJob=null,jobFilter='all',jobQuery='';
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function fmtSize(n){return n>1e6?(n/1e6).toFixed(1)+' MB':Math.round(n/1024)+' KB'}
const DEFAULT_OPTIONS={title:'',subtitle:'',source_note:'',introduction:'',pages:'',sample:false,max_verses:'',output_name:'telugu-book',source_language:'sanskrit',model:'',correction_model:'',review_model:'',vision_model:'',quality_model:'',workers:'4',images:true,image_frequency:'scene',image_every:'12',image_model:'Tongyi-MAI/Z-Image-Turbo',image_size:'1024',image_style:'authentic Hindu devotional miniature painting, Pahari/Rajput miniature style, sacred serene spiritual atmosphere, ancient India, accurate Hindu iconography for the named deity including correct attributes, vahana, weapons and clothing, rishis and devotees in dhoti, angavastram or saree with tilak, sacred thread and rudraksha where appropriate, Hindu temple shikhara or gopuram, diya, lotus, conch and kamandalu only when scene-appropriate, rich natural colour, fine detailed faces and hands, ornate floral border, no text, no letters, no watermark',ocr:true,force_ocr:false,ocr_langs:'',ocr_correction:true,preprocess:true,split_spreads:'auto',dpi:'300',ocr_only:false,quality_review:true,generation_mode:'single',review_mode:'flagged',think:false,summary_min_words:'',show_devanagari:true,llm_backend:'ollama',llm_url:'http://127.0.0.1:11434',llm_timeout:'900',llm_retries:'3',telugu_font:'Noto Serif Telugu',devanagari_font:'Noto Serif Devanagari',retry_failed:true,fresh_restart:false};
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
let modelDefaultsApplied=false;function populateModels(models,defaultModel){document.querySelectorAll('select[data-model-role]').forEach(el=>{let cur=el.value;if(!modelDefaultsApplied&&models.length){if(el.id==='model'&&models.includes('gemma4:31b'))cur='gemma4:31b';if(el.id==='CorrectionModel'&&models.includes('qwen3:32b-q4_K_M'))cur='qwen3:32b-q4_K_M'}if(el.id==='model'&&!models.includes(cur))cur=localStorage.getItem('teluguBookModel')||defaultModel||'';const blank=el.dataset.blank?`<option value="">${esc(el.dataset.blank)}</option>`:'';const extra=cur&&!models.includes(cur)?`<option value="${esc(cur)}">${esc(cur)}</option>`:'';el.innerHTML=blank+extra+(models.length?models.map(m=>`<option value="${esc(m)}">${esc(m)}</option>`).join(''):(cur?'':'<option value="">No Ollama models installed</option>'));el.value=cur||''});if(models.length)modelDefaultsApplied=true}
async function refreshModels(scope){const o=collectOptions(scope);if(o.llm_backend!=='ollama')return;try{const r=await fetch('/api/models?llm_url='+encodeURIComponent(o.llm_url));const d=await r.json();populateModels(d.models||[],d.default_model)}catch(e){}}
$('tabLocal').onclick=()=>setMode('local');$('tabUrl').onclick=()=>setMode('url');$('tabWebsite').onclick=()=>setMode('website');
function setMode(m){mode=m;$('localPane').hidden=m!=='local';$('urlPane').hidden=m!=='url';$('websitePane').hidden=m!=='website';
$('tabLocal').classList.toggle('active',m==='local');$('tabUrl').classList.toggle('active',m==='url');$('tabWebsite').classList.toggle('active',m==='website');
if(m==='website'&&$('sourceLanguage').value==='sanskrit')$('sourceLanguage').value='auto'}
async function health(){const o=collectOptions('new');const q=new URLSearchParams({llm_backend:o.llm_backend,llm_url:o.llm_url,model:o.model,source_language:o.source_language,ocr_langs:o.ocr_langs,image_model:o.image_model});const r=await fetch('/api/health?'+q);const d=await r.json();
$('healthDetails').open=d.checks.some(c=>!c.ok);$('health').innerHTML=d.checks.map(c=>`<div class="${c.ok?'ok':'bad'}">${c.ok?'✓':'✗'} <b>${esc(c.label)}</b> · ${esc(c.detail)}${c.ok?'':' — fix this before starting; see Help or ask Muse with this line.'}</div>`).join('');
const bad=d.checks.filter(c=>!c.ok);const dh=$('dashHealth');if(dh)dh.innerHTML=bad.length?`⚠ Setup needs attention: ${bad.map(c=>esc(c.label)).join(', ')} — open <b>Settings &amp; Access → Setup status</b>.`:'✓ Setup looks ready on this Mac.'}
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
async function loadJobs(selectId){const r=await fetch('/api/jobs');const d=await r.json();jobs=d.jobs;stages=d.stages;
populateModels(d.models||[],d.default_model);renderDashboard();renderJobs();
if(selectId)selectJob(selectId);else if(selected)renderJob(jobs.find(j=>j.id===selected));else if(jobs.length)selectJob(jobs[0].id)}
window.selectJob=async id=>{selected=id;const r=await fetch('/api/jobs/'+id);const d=await r.json();
renderJob(d.job);renderLog(d.events);renderChat(d.chat);loadVerses();loadImages();connectEvents(id);loadJobs()};
function renderJob(j){if(!j)return;renderJobs();document.querySelectorAll('.selectedJobLabel').forEach(el=>el.textContent=j.title+' · '+j.status+' · '+Math.round(j.progress||0)+'%');renderDashboard();$('jobTitle').innerHTML=`<b>${esc(j.title)}</b> · ${esc(j.source_type)} · ${esc(j.source_name||j.source_url)}`;
const p=Math.round(j.progress||0);$('progressFill').style.width=p+'%';$('progressText').textContent=p+'%';
$('logStatus').textContent=j.title+' — '+plainStatus(j);$('logDetail').textContent=j.detail||'';
const tp=$('topJobPill');tp.style.display='flex';tp.innerHTML=badge(j.status)+`<span>${esc(j.title)} · ${Math.round(j.progress||0)}%</span>`;
$('detail').innerHTML=badge(j.status)+` <span class="pill">${esc(j.stage)}</span> ${esc(j.detail||'')}`+
(j.error?`<div class="bad">${esc(j.error)}</div>`:'');
const idx=stages.findIndex(s=>s[0]===j.stage);
$('stages').innerHTML=stages.map((s,i)=>`<div class="stage ${i<idx||j.status==='done'?'done':i===idx?'active':''}">${i<idx||j.status==='done'?'✓ ':''}${esc(s[1])}</div>`).join('');
const r=j.report;$('stats').innerHTML=r?`Pages ${esc((r.pages_processed||[]).join(', '))} · Chapters ${r.chapters} · Verses/paragraphs ${r.verses_found} · Unreadable ${r.unreadable_verses} · Failed ${r.failed_verses} · Quality-flagged ${r.quality_flagged_verses??0} · Images ${r.images_generated_or_reused} generated/reused${r.images_regenerated?`, ${r.images_regenerated} regenerated`:''}, ${r.images_skipped} skipped${r.image_warning?' · '+esc(r.image_warning):''}${r.bhavam_regenerated?` · Bhavam ${r.bhavam_regenerated} regenerated`:''}${r.bhavam_warning?' · '+esc(r.bhavam_warning):''}`:'';
$('downloads').innerHTML=(j.downloads||[]).length?(j.downloads||[]).map(d=>`<a href="/api/jobs/${j.id}/download/${encodeURIComponent(d.name)}"><span aria-hidden="true">⬇</span><span>${esc(d.label)}</span><span class="dlsize">${fmtSize(d.size)}</span></a>`).join(''):'<div class="empty">No downloads yet for this job.</div>';
$('ask').disabled=j.status!=='done';$('resume').disabled=['queued','running','downloading'].includes(j.status);
$('delete').disabled=['queued','running','downloading'].includes(j.status);
$('addPages').disabled=['queued','running','downloading'].includes(j.status)||!j.options.pages;
const runningJob=['queued','running','downloading'].includes(j.status);
$('goRegenerateImages').disabled=runningJob;$('regenAllImages').disabled=runningJob;$('regenCoverImage').disabled=runningJob;
$('goRegenerateBhavam').disabled=runningJob;$('regenAllBhavam').disabled=runningJob;
$('stopImages').disabled=!(runningJob&&['regenerate-images','regenerate-bhavam'].includes(j.operation));$('stopImages2').disabled=!(runningJob&&j.operation==='regenerate-images');$('stopBhavam').disabled=!(runningJob&&j.operation==='regenerate-bhavam');
if(j.options&&j.options.model&&[...$('regenBhavamModel').options].some(o=>o.value===j.options.model))$('regenBhavamModel').value=j.options.model;
if(j.options&&j.options.workers)$('regenBhavamWorkers').value=String(j.options.workers);
document.querySelectorAll('[data-scope="more"]').forEach(el=>el.disabled=$('resume').disabled);
document.querySelectorAll('[data-image-option],[data-custom-image-model="regen"]').forEach(el=>el.disabled=runningJob);
if(imagePanelJob!==j.id){imagePanelJob=j.id;setImagePanel(j)}renderImages();
// Populate this job's stored options once per selected job, without
// resetting settings the user then changes before Resume/Process-more.
if(moreModelJob!==j.id){moreModelJob=j.id;setOptions('more',j.options);$('moreSourceLanguage').value=j.options.source_language||'sanskrit';$('moreOutputName').value=j.options.output_name||'telugu-book'}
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
if(d.job.status==='done'){loadVerses();loadImages();loadJobs()}}}
async function loadVerses(){if(!selected)return;const r=await fetch(`/api/jobs/${selected}/verses`);
verses=(await r.json()).verses||[];renderVerses()}
function renderVerses(){const q=$('verseSearch').value.toLowerCase();
const list=verses.filter(v=>!q||(v.label+' '+v.text+' '+(v.quality_flags||[]).join(' ')).toLowerCase().includes(q));
$('verses').innerHTML=list.length?list.map(v=>{const f=v.fields||{};const ta=(k,label)=>`<label>${label}</label><textarea data-v="${esc(v.id)}" data-k="${k}" rows="3" style="width:100%">${esc(f[k]||'')}</textarea>`;const teluguSource=f.source_language==='telugu';const prose=!teluguSource&&(f.translation||f.kind==='paragraph'||f.source_language==='hindi'||f.source_language==='english');const fields=teluguSource?`${ta('source_text','Original Telugu verse')}${ta('pratipadartha','Pratipadartha (word = meaning; …)')}${ta('tatparyam','Tatparyam')}${ta('summary','Vivaranam')}${ta('bhavam','Bhavam')}${ta('note','Note')}`:prose?`${ta('source_text','Original paragraph')}${ta('translation','Telugu translation')}${ta('note','Note')}`:`${ta('devanagari','Devanagari')}${ta('telugu','Telugu lipi')}${ta('pratipadartha','Pratipadartha (word = meaning; …)')}${ta('tatparyam','Tatparyam')}${ta('summary','Vivaranam')}${ta('bhavam','Bhavam')}${ta('note','Note')}`;return `<details class="review-card"><summary>${esc(v.label)}${v.reviewed?' ✓ reviewed':''}${(v.quality_flags||[]).length?' ⚠ '+esc(v.quality_flags.join(', ')):''}</summary>${fields}<label class="check"><input type="checkbox" data-v="${esc(v.id)}" data-k="reviewed" ${v.reviewed?'checked':''}> Reviewed</label><button class="secondary" onclick="saveReview('${esc(v.id)}')">Save review</button> <button class="secondary" onclick="regenerateImages('${esc(v.id)}')">Regenerate this image</button>${prose?'':` <button class="secondary" onclick="regenerateBhavam('${esc(v.id)}')">Regenerate this bhavam</button>`} <span class="muted" id="saved-${esc(v.id)}"></span></details>`}).join(''):'<div class="empty">No processed verses/paragraphs yet.</div>'}
window.saveReview=async id=>{const payload={verse_id:id};document.querySelectorAll(`[data-v="${id}"]`).forEach(el=>payload[el.dataset.k]=el.type==='checkbox'?el.checked:el.value);const r=await fetch(`/api/jobs/${selected}/review`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const d=await r.json();if(!r.ok)throw new Error(d.error||'save failed');$('saved-'+id).textContent='Saved — Resume to rebuild book.';toast('Review saved — Resume to rebuild the book');loadVerses()}
$('verseSearch').oninput=renderVerses;
function options(){return collectOptions('new')}
function updateSummary(){const o=options();const src=mode==='local'?($('pdfFile').files[0]?$('pdfFile').files[0].name:'choose a PDF file'):mode==='url'?($('pdfUrl').value.trim()||'paste a PDF link'):($('websiteUrl').value.trim()||'paste a webpage link');
const lang=$('sourceLanguage').selectedOptions[0]?.textContent.split('—')[0].trim()||o.source_language;
$('startSummary').innerHTML=`<b>Ready to start:</b> ${esc(src)} · ${esc(lang)} · ${o.sample?'sample first':(mode==='website'?'webpage paragraphs':'pages '+(o.pages||'full book'))} · model ${esc(o.model||'none installed')} · workers ${esc(o.workers)} · images ${o.images?'on':'off'}${o.force_ocr?' · Force OCR on':''}.<br><span class="muted">Finished work is checkpointed; you can stop and Resume.</span>`}
document.querySelectorAll('#view-new input,#view-new select,#view-new textarea').forEach(el=>{el.addEventListener('input',updateSummary);el.addEventListener('change',updateSummary)});
const _setMode=setMode;setMode=function(m){_setMode(m);updateSummary()};
$('process').onclick=()=>{const o=options();const err=$('wizardError');err.style.display='none';
const fail=msg=>{err.textContent=msg;err.style.display='block';err.scrollIntoView({behavior:'smooth',block:'center'})};
if(mode==='local'&&!$('pdfFile').files[0])return fail('Step 1: choose a PDF file first.');
if(mode==='url'&&!$('pdfUrl').value.trim())return fail('Step 1: paste a PDF / archive.org link, or choose Webpage for a normal webpage.');
if(mode==='website'&&!$('websiteUrl').value.trim())return fail('Step 1: paste the webpage link.');
if(o.pages&&!/^\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*$/.test(o.pages.trim()))return fail('Step 2: Pages should look like 1-5 or 1-5,10-12 — or leave blank for the full book.');
if(!o.model)return fail('Step 3: no translation model is installed/selected. Open Settings & Access → Setup status.');
$('process').disabled=true;$('process').textContent='Starting…';toast('Starting your Telugu book…');
if(mode==='url'||mode==='website'){fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({...o,source_type:mode==='website'?'website':'url',url:mode==='website'?$('websiteUrl').value:$('pdfUrl').value})}).then(async r=>{const d=await r.json();
if(!r.ok)throw Error(d.error);await loadJobs(d.job.id);toast('Book started — watch Progress');showView('log')}).catch(e=>alert(e.message)).finally(()=>{$('process').disabled=false;$('process').textContent='▶ Start making my Telugu book'});return}
const file=$('pdfFile').files[0];
const fd=new FormData();fd.append('pdf',file);Object.entries(o).forEach(([k,v])=>fd.append(k,v===true?'1':v===false?'0':v));
const xhr=new XMLHttpRequest();xhr.open('POST','/api/jobs');
xhr.upload.onprogress=e=>{if(e.lengthComputable)$('uploadProgress').textContent=
`Uploading ${fmtSize(e.loaded)} / ${fmtSize(e.total)} (${Math.round(e.loaded/e.total*100)}%)`};
xhr.onload=async()=>{const d=JSON.parse(xhr.responseText);$('process').disabled=false;
if(xhr.status>=300){alert(d.error);return}$('uploadProgress').textContent='Upload complete.';
await loadJobs(d.job.id);toast('Upload complete — book started');showView('log')};xhr.onerror=()=>{$('process').disabled=false;$('process').textContent='▶ Start making my Telugu book';alert('Upload failed')};xhr.send(fd)};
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
const d=await r.json();if(!r.ok){alert(d.error);return}moreModelJob=null;toast('Resumed — finished work is kept');selectJob(selected);showView('log')};
$('addPages').onclick=async()=>{const pages=$('morePages').value.trim();const options=collectOptions('more');
if(!confirm(`Add pages ${pages||'full book'} to this same job using ${options.model} for new/unfinished pages? Completed checkpoints are kept.`))return;
const r=await fetch(`/api/jobs/${selected}/add-pages`,{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({pages,options})});const d=await r.json();if(!r.ok){alert(d.error);return}
$('morePages').value='';moreModelJob=null;selectJob(selected);showView('log')};
$('goRegenerateImages').onclick=()=>showView('downloads');$('goRegenerateBhavam').onclick=()=>showView('downloads');$('regenAllBhavam').onclick=()=>regenerateBhavam(null);$('stopBhavam').onclick=stopImages;$('regenAllImages').onclick=()=>regenerateImages(null);$('regenCoverImage').onclick=()=>regenerateImages('cover');$('stopImages').onclick=stopImages;$('stopImages2').onclick=stopImages;
$('delete').onclick=async()=>{if(!confirm('Delete this job and its outputs?'))return;
await fetch(`/api/jobs/${selected}/delete`,{method:'POST'});selected=null;toast('Job deleted');loadJobs()};
async function loadAccess(){try{const r=await fetch('/api/access');const d=await r.json();
if(!d.local||!d.code)return;$('accessCard').hidden=false;
const lan=d.urls||[],ts=d.tailscale_urls||[];
const links=list=>list.map(u=>`<div class="copyrow"><a href="${esc(u)}">${esc(u)}</a><button type="button" class="secondary" onclick="navigator.clipboard.writeText('${esc(u)}');toast('Address copied')">Copy</button></div>`).join('');
$('accessInfo').innerHTML=
`<h3 style="margin:8px 0 6px">Same Wi-Fi</h3>`+
(lan.length?links(lan):'<div>No LAN address found — check Wi-Fi.</div>')+
`<h3 style="margin:16px 0 6px">Family over internet (Tailscale)</h3>`+
(ts.length?links(ts)+'<div style="margin-top:6px">Share this private Tailscale address with family after they join Tailscale; they enter the access code below.</div>'
:'<ol style="margin:6px 0 0 20px;padding:0"><li>Install Tailscale on this Mac and each family device, and sign in.</li><li>Invite family users or share only this Mac in Tailscale admin.</li><li>Keep the Mac awake/plugged in and Start Telugu Book running.</li><li>Reopen this page; family opens the Tailscale URL shown here and enters the access code.</li></ol>')+
`<div class="copyrow" style="margin-top:14px">Access code: <b style="font-size:18px;letter-spacing:2px">${esc(d.code)}</b><button type="button" class="secondary" onclick="navigator.clipboard.writeText('${esc(d.code)}');toast('Access code copied')">Copy code</button></div>`}catch(e){}}
$('regenCode').onclick=async()=>{if(!confirm('Regenerate access code? Other devices must enter the new code.'))return;
await fetch('/api/access/regenerate',{method:'POST'});loadAccess()};
showView(location.hash.slice(1)||'dashboard');
updateSummary();health();loadJobs();loadAccess();
</script></body></html>
"""
