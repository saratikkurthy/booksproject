"""Local web interface + chatbot for the Telugu book pipeline.

Stdlib only (no Flask/FastAPI dependency): a ThreadingHTTPServer bound to
127.0.0.1 by default. The browser UI is the control room for everything:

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

import ipaddress
import json
import mimetypes
import queue
import re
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

from .config import Config
from .llm import LocalLLM, generate_local
from .pipeline import run_pipeline

MAX_UPLOAD_BYTES = 2 * 1024 ** 3
MAX_DOWNLOAD_BYTES = 2 * 1024 ** 3
def available_models() -> list[str]:
    """Every model installed in local Ollama; no hardcoded model list."""
    models: list[str] = []
    try:
        with urllib.request.urlopen(
                "http://127.0.0.1:11434/api/tags", timeout=1) as response:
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
    ("segmentation", "Verse segmentation"),
    ("generation", "Pratipadartha · Tatparyam · Vivaranam"),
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
                 "summary", "bhavam", "note")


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


def load_processed_chunks(job_dir: Path) -> list[dict]:
    """Verses + corrected page text from a finished job, as chat sources."""
    chunks: list[dict] = []
    output = job_dir / "output"
    checkpoint = output / ".checkpoint-telugu-book"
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
            text = "\n".join(x for x in [
                v.get("devanagari", ""), v.get("telugu", ""), pratipadartha,
                v.get("tatparyam", ""), v.get("summary", ""), v.get("bhavam", ""), v.get("note", ""),
            ] if x)
            if text.strip():
                chunks.append({
                    "fields": {
                        "devanagari": v.get("devanagari", ""),
                        "telugu": v.get("telugu", ""),
                        "pratipadartha": pratipadartha,
                        "tatparyam": v.get("tatparyam", ""),
                        "summary": v.get("summary", ""),
                        "bhavam": v.get("bhavam", ""),
                        "note": v.get("note", ""),
                    },
                    "id": v.get("id", path.stem),
                    "quality_flags": v.get("quality_flags") or [],
                    "label": (f"Verse {v.get('number') or v.get('global_index')}"
                              f" (PDF page {v.get('source_page')})"),
                    "text": text,
                })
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
    chunks = load_processed_chunks(job_dir)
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
        "(PDF page 107)]. If the excerpts do not contain the answer, say so "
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


class JobManager:
    def __init__(self, data_dir: Path, pipeline_runner=None, llm_factory=None):
        self.data_dir = Path(data_dir)
        self.jobs_dir = self.data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline_runner = pipeline_runner or run_pipeline
        self.llm_factory = llm_factory or (
            lambda model: LocalLLM("ollama", model, "http://127.0.0.1:11434"))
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
        out["chat_messages"] = len(job.get("chat", []))
        out["downloads"] = self._downloads(job)
        return out

    def _downloads(self, job: dict) -> list[dict]:
        output = self.job_dir(job["id"]) / "output"
        candidates = [
            ("Telugu book (PDF)", "telugu-book.pdf"),
            ("Telugu book (Word)", "telugu-book.docx"),
            ("Run report", "telugu-book.report.json"),
            ("Quality flags", "quality-flags.json"),
            ("Corrected text", "telugu-book.corrected.txt"),
            ("Raw OCR text", "telugu-book.raw-ocr.txt"),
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

    def resume(self, job: dict, model: str | None = None,
               workers: int | None = None,
               quality_model: str | None = None) -> None:
        if job["status"] in {"queued", "running", "downloading"}:
            raise ValueError("Job is already running")
        if workers is not None:
            job["options"]["workers"] = max(1, min(64, int(workers)))
        model_note = self._switch_model(job, model)
        if quality_model is not None:
            job["options"]["quality_model"] = quality_model.strip() or None
        job["status"] = "queued"
        job["error"] = ""
        self.emit(
            job, "status",
            f"Resume queued (checkpoints will be reused); {model_note}; "
            f"parallel workers {job['options'].get('workers', 8)}",
            stage="queued", progress=job.get("progress", 0))
        self.start(job)

    def add_pages(self, job: dict, pages: str | None,
                  model: str | None = None,
                  workers: int | None = None,
                  quality_model: str | None = None) -> None:
        if job["status"] in {"queued", "running", "downloading"}:
            raise ValueError("Job is already running")
        existing = job["options"].get("pages")
        if not existing:
            raise ValueError("This job already covers the full book")
        merged = merge_page_specs(existing, pages)
        if merged == merge_page_specs(existing, existing):
            raise ValueError("Those pages are already included in this job")
        job["options"]["pages"] = merged
        if workers is not None:
            job["options"]["workers"] = max(1, min(64, int(workers)))
        # Optional model switch for new/unfinished work only; completed
        # checkpoints from the previous model are kept.
        model_note = self._switch_model(job, model)
        if quality_model is not None:
            job["options"]["quality_model"] = quality_model.strip() or None
        job["status"] = "queued"
        job["error"] = ""
        self.emit(job, "status",
                  f"Added pages {pages}; combined selection is now "
                  f"{merged or 'full book'} (checkpoints will be reused); "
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
                options = job["options"]
                config = Config(
                    input_pdf=input_pdf,
                    output_dir=job_dir / "output",
                    output_name="telugu-book",
                    title=job["title"],
                    subtitle=options.get("subtitle") or None,
                    source_note=options.get("source_note") or None,
                    pages=options.get("pages") or None,
                    llm_model=options.get("model") or default_model(),
                    quality_model=options.get("quality_model") or None,
                    keep_completed_on_model_change=bool(
                        options.get("keep_completed_on_model_change")),
                    previous_llm_models=tuple(
                        options.get("checkpoint_models") or []),
                    workers=max(1, min(64, int(options.get("workers") or 8))),
                    images=bool(options.get("images", True)),
                    ocr_correction=bool(options.get("ocr_correction", True)),
                    resume=True,
                    retry_failed=True,
                )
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
        llm = self.llm_factory(job["options"].get("model") or default_model())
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


def _options_from(fields: dict) -> dict:
    return {
        "title": (fields.get("title") or "").strip() or None,
        "subtitle": (fields.get("subtitle") or "").strip() or None,
        "source_note": (fields.get("source_note") or "").strip() or None,
        "pages": (fields.get("pages") or "").strip() or None,
        "model": (fields.get("model") or default_model()).strip(),
        "quality_model": (fields.get("quality_model") or "").strip() or None,
        "workers": _workers_from(fields.get("workers")),
        "images": fields.get("images") in {"1", "true", "on", True},
        "ocr_correction": fields.get("ocr_correction") in {"1", "true", "on", True},
    }


class WebApp:
    def __init__(self, data_dir: Path = Path("web-data"), **manager_kwargs):
        self.manager = JobManager(Path(data_dir), **manager_kwargs)

    def handler_class(self):
        manager = self.manager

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

            # -- GET ---------------------------------------------------------
            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                try:
                    if path == "/":
                        body = INDEX_HTML.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    elif path == "/api/health":
                        self.send_json(health())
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
                            chunks = load_processed_chunks(job_dir)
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
                    if path == "/api/jobs":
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
                            manager.add_pages(job, payload.get("pages"),
                                              payload.get("model"),
                                              payload.get("workers"),
                                              payload.get("quality_model"))
                            self.send_json({"job": manager.public(job)})
                    elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{12})/resume", path):
                        job = self.job_or_404(match.group(1))
                        if job:
                            payload = json.loads(self.read_body() or b"{}")
                            manager.resume(job, payload.get("model"),
                                           payload.get("workers"),
                                           payload.get("quality_model"))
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

    def serve(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        server = ThreadingHTTPServer((host, port), self.handler_class())
        print(f"Telugu Book web UI: http://{host}:{port}  (Ctrl+C to stop)")
        print(f"Jobs and outputs are stored under: {self.manager.data_dir.resolve()}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


def health() -> dict:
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
    try:
        models = LocalLLM(timeout=5, retries=1).list_models()
        checks.append({"label": "Ollama", "ok": True,
                       "detail": ", ".join(models) or "running, no models pulled"})
    except Exception as exc:
        checks.append({"label": "Ollama", "ok": False, "detail": str(exc)})
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
        checks.append({"label": "Local images", "ok": True,
                       "detail": "diffusers + torch available"})
    except Exception:
        checks.append({"label": "Local images", "ok": False,
                       "detail": "pip install -r requirements-images.txt"})
    return {"checks": checks}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="telugu-book-web",
        description="Local web UI + chatbot for the Telugu book pipeline")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address (default local only)")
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
:root{color-scheme:light dark;--bg:#f6f1e7;--card:#fffdf8;--ink:#2b2118;--muted:#77685a;
--accent:#9a3b12;--accent2:#146356;--line:#e2d5c3;--bad:#b3261e;--ok:#146356}
@media(prefers-color-scheme:dark){:root{--bg:#171310;--card:#221c17;--ink:#f3e9dc;
--muted:#b8a894;--line:#40342a;--accent:#e08a5a;--accent2:#5fc7b2}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Noto Sans Telugu",sans-serif;
background:var(--bg);color:var(--ink)}header{padding:20px 28px 8px}h1{margin:0;font-size:28px}
.sub{color:var(--muted);margin-top:4px}main{display:grid;grid-template-columns:400px 1fr 420px;
gap:16px;padding:16px 28px 28px;align-items:start}@media(max-width:1200px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;margin-bottom:16px}
h2{font-size:17px;margin:0 0 12px}label{display:block;font-size:13px;color:var(--muted);margin:12px 0 5px}
input,select,textarea{width:100%;padding:10px;border:1px solid var(--line);border-radius:9px;
background:transparent;color:var(--ink);font:inherit}button{background:var(--accent);color:#fff;border:0;
border-radius:9px;padding:11px 16px;font:inherit;font-weight:650;cursor:pointer}button.secondary{
background:transparent;color:var(--accent);border:1px solid var(--accent)}button:disabled{opacity:.45}
.row{display:flex;gap:10px;align-items:center}.row>*{flex:1}.check{display:flex;gap:8px;align-items:center;
margin-top:12px;color:var(--ink);font-size:14px}.check input{width:auto}.tabs{display:flex;gap:8px}
.tabs button{flex:1;background:transparent;color:var(--muted);border:1px solid var(--line)}
.tabs button.active{color:var(--accent);border-color:var(--accent)}
.bar{height:14px;background:var(--line);border-radius:99px;overflow:hidden}.bar i{display:block;
height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));transition:width .4s}
.stages{display:grid;grid-template-columns:repeat(auto-fit,minmax(105px,1fr));gap:7px;margin:12px 0}
.stage{border:1px solid var(--line);border-radius:9px;padding:8px;font-size:12px;color:var(--muted)}
.stage.active{border-color:var(--accent);color:var(--accent);font-weight:700}.stage.done{
border-color:var(--ok);color:var(--ok)}#log{height:300px;overflow:auto;background:#120e0b;color:#f5e8d5;
border-radius:10px;padding:12px;font:12px/1.55 ui-monospace,monospace;white-space:pre-wrap}
.job{border:1px solid var(--line);border-radius:10px;padding:10px;margin:8px 0;cursor:pointer}
.job.selected{border-color:var(--accent)}.muted{color:var(--muted);font-size:13px}.bad{color:var(--bad)}
.ok{color:var(--ok)}#chat{height:430px;overflow:auto;display:flex;flex-direction:column;gap:10px}
.msg{padding:11px 13px;border-radius:13px;max-width:92%;white-space:pre-wrap;line-height:1.55}
.msg.user{align-self:flex-end;background:var(--accent);color:#fff}.msg.assistant{align-self:flex-start;
border:1px solid var(--line)}.sources{font-size:12px;color:var(--muted);margin-top:7px}
a{color:var(--accent2)}details{border-top:1px solid var(--line);padding:9px 0}summary{cursor:pointer}
.verse{white-space:pre-wrap;line-height:1.65}.pill{display:inline-block;border:1px solid var(--line);
border-radius:99px;padding:2px 9px;font-size:12px;margin-right:5px}
</style></head><body>
<header><h1>Telugu Book</h1><div class="sub">Local web interface + chatbot · Sanskrit/Hindi scanned PDF → Telugu lipi, pratipadartha, tatparyam, vivaranam, images · everything runs on this Mac</div></header>
<main>
<section>
 <div class="card"><h2>1 · Select PDF</h2>
  <div class="tabs"><button id="tabLocal" class="active">Local file</button>
  <button id="tabUrl">URL / archive.org</button></div>
  <div id="localPane"><label>PDF from this computer</label>
   <input id="pdfFile" type="file" accept="application/pdf,.pdf"></div>
  <div id="urlPane" hidden><label>Direct PDF URL or archive.org item link</label>
   <input id="pdfUrl" placeholder="https://archive.org/details/gita-ananda-bhashya-tika/page/n106/mode/1up"></div>
  <label>Book title (optional)</label><input id="title" placeholder="వారుణోపపురాణం">
  <label>Subtitle (optional)</label><input id="subtitle" placeholder="అష్టాదశ ఉపపురాణాలలో ఒకటి">
  <label>Source note (optional)</label><input id="sourceNote" placeholder="మూల ప్రతి / manuscript / collection details">
  <div class="row"><div><label>Pages</label><input id="pages" placeholder="107-111 sample · blank = full book"></div>
  <div><label>Local model (new jobs only)</label><select id="model"></select></div></div>
  <label>Quality model for auto-flagged verses only (optional)</label><select id="qualityModel"></select>
  <p class="muted">Fast model drafts all verses; only auto-flagged verses (placeholder, tautology, word-list, copied vivaranam, missing fields) are re-run with this denser model, keeping the version with fewer flags.</p>
  <label>Parallel workers</label><select id="workers">
   <option>1</option><option>2</option><option>4</option><option>6</option>
   <option selected>8</option><option>12</option><option>16</option><option>24</option><option>32</option><option>48</option><option>64</option></select>
  <p class="muted">Effective concurrency is capped at 8: real-book prompts made Ollama return HTTP 500 at 16/64 workers. Start Ollama with OLLAMA_NUM_PARALLEL=8.</p>
  <label class="check"><input id="images" type="checkbox" checked> Generate Muse-style cover + scene images about every 12 verses</label>
  <label class="check"><input id="correction" type="checkbox" checked> Local-LLM OCR correction</label>
  <p class="muted">Sample first: process a few verse pages, inspect everything here, then run the full book.</p>
  <button id="process" style="width:100%">Process PDF</button>
  <div id="uploadProgress" class="muted" style="margin-top:8px"></div>
 </div>
 <div class="card"><h2>Setup status</h2><div id="health" class="muted">Checking…</div>
 <button class="secondary" id="refreshHealth" style="margin-top:10px">Recheck</button></div>
 <div class="card"><h2>Books / jobs</h2><div id="jobs" class="muted">No jobs yet.</div></div>
</section>
<section>
 <div class="card"><h2>2 · All progress</h2>
  <div id="jobTitle" class="muted">Select or start a job.</div>
  <div class="row" style="margin:12px 0"><div class="bar"><i id="progressFill" style="width:0%"></i></div>
  <strong id="progressText" style="flex:0 0 58px;text-align:right">0%</strong></div>
  <div id="detail"></div><div id="stages" class="stages"></div>
  <div id="stats" class="muted"></div><div id="downloads" style="margin:12px 0"></div>
  <div class="row"><button class="secondary" id="resume" disabled>Resume</button>
  <button class="secondary" id="delete" disabled>Delete job</button></div>
  <label>Process more pages in this same book/job</label>
  <div class="row"><input id="morePages" placeholder="35-39 · blank = full book">
  <button class="secondary" id="addPages" disabled>Process more pages</button></div>
  <label>Model for resume / new / unfinished pages</label>
  <select id="moreModel"></select>
  <label>Quality model for auto-flagged verses only</label>
  <select id="moreQualityModel"></select>
  <label>Parallel workers for resume / new / unfinished pages</label>
  <select id="moreWorkers"><option>1</option><option>2</option><option>4</option><option>6</option><option selected>8</option><option>12</option><option>16</option><option>24</option><option>32</option><option>48</option><option>64</option></select>
  <p class="muted">Already-processed pages and verses are reused from checkpoints, even if you switch the model here; only new or unfinished work uses the model selected above. The model dropdown in “Select PDF” applies to new jobs only. The Word/PDF and chat are rebuilt for the combined page selection.</p>
 </div>
 <div class="card"><h2>Live log</h2><div id="log">Waiting for a job…</div></div>
 <div class="card"><h2>Human review — processed verses</h2><p class="muted">Edit any field, tick Reviewed, Save review, then Resume to rebuild Word/PDF with your edits. Draft checkpoints are not overwritten.</p>
  <input id="verseSearch" placeholder="Search verses, meanings, page… (type a flag e.g. placeholder)">
  <div id="verses" class="muted" style="margin-top:10px">Verses appear after processing.</div></div>
</section>
<section><div class="card"><h2>3 · Chat with the processed file</h2>
 <div id="chat"><div class="msg assistant">Process a PDF first. Then ask me about its verses, meanings, chapters or pages. Answers use only the processed file and show sources.</div></div>
 <label>Your question</label>
 <textarea id="question" rows="3" placeholder="ఈ శ్లోకం తాత్పర్యం ఏమిటి? / What does chapter 3 verse 5 mean?"></textarea>
 <button id="ask" style="width:100%;margin-top:10px" disabled>Ask chatbot</button>
 <div id="chatStatus" class="muted" style="margin-top:8px"></div>
</div></section>
</main>
<script>
const $=id=>document.getElementById(id);let mode='local',selected=null,jobs=[],stages=[],events=null,verses=[],moreModelJob=null;
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function fmtSize(n){return n>1e6?(n/1e6).toFixed(1)+' MB':Math.round(n/1024)+' KB'}
$('tabLocal').onclick=()=>setMode('local');$('tabUrl').onclick=()=>setMode('url');
function setMode(m){mode=m;$('localPane').hidden=m!=='local';$('urlPane').hidden=m!=='url';
$('tabLocal').classList.toggle('active',m==='local');$('tabUrl').classList.toggle('active',m==='url')}
async function health(){const r=await fetch('/api/health');const d=await r.json();
$('health').innerHTML=d.checks.map(c=>`<div class="${c.ok?'ok':'bad'}">${c.ok?'✓':'✗'} <b>${esc(c.label)}</b> · ${esc(c.detail)}</div>`).join('')}
$('refreshHealth').onclick=health;
$('model').onchange=()=>localStorage.setItem('teluguBookModel',$('model').value);
async function loadJobs(selectId){const r=await fetch('/api/jobs');const d=await r.json();jobs=d.jobs;stages=d.stages;
if(d.models.length){for(const id of ['model','moreModel','qualityModel','moreQualityModel']){const el=$(id);let cur=el.value;if(id==='model'&&!d.models.includes(cur))cur=localStorage.getItem('teluguBookModel')||d.default_model||'';const blank=id.includes('uality')?'<option value="">None (flag only, no re-run)</option>':'';el.innerHTML=blank+d.models.map(m=>`<option>${esc(m)}</option>`).join('');if(d.models.includes(cur))el.value=cur}}else if(!$('model').options.length){for(const id of ['model','moreModel','qualityModel','moreQualityModel']){$(id).innerHTML='<option value="">No Ollama models installed</option>'}}
$('jobs').innerHTML=jobs.length?jobs.map(j=>`<div class="job ${j.id===selected?'selected':''}" onclick="selectJob('${j.id}')">
<b>${esc(j.title)}</b><br><span class="muted">${esc(j.status)} · ${esc(j.stage)} · ${Math.round(j.progress||0)}% · ${esc(j.options.model||'')} · pages ${esc(j.options.pages||'full book')} · workers ${esc(j.options.workers||8)}</span></div>`).join(''):'No jobs yet.';
if(selectId)selectJob(selectId);else if(selected)renderJob(jobs.find(j=>j.id===selected))}
window.selectJob=async id=>{selected=id;const r=await fetch('/api/jobs/'+id);const d=await r.json();
renderJob(d.job);renderLog(d.events);renderChat(d.chat);loadVerses();connectEvents(id);loadJobs()};
function renderJob(j){if(!j)return;$('jobTitle').innerHTML=`<b>${esc(j.title)}</b> · ${esc(j.source_type)} · ${esc(j.source_name||j.source_url)}`;
const p=Math.round(j.progress||0);$('progressFill').style.width=p+'%';$('progressText').textContent=p+'%';
$('detail').innerHTML=`<span class="pill">${esc(j.status)}</span><span class="pill">${esc(j.stage)}</span> ${esc(j.detail||'')}`+
(j.error?`<div class="bad">${esc(j.error)}</div>`:'');
const idx=stages.findIndex(s=>s[0]===j.stage);
$('stages').innerHTML=stages.map((s,i)=>`<div class="stage ${i<idx||j.status==='done'?'done':i===idx?'active':''}">${i<idx||j.status==='done'?'✓ ':''}${esc(s[1])}</div>`).join('');
const r=j.report;$('stats').innerHTML=r?`Pages ${esc((r.pages_processed||[]).join(', '))} · Chapters ${r.chapters} · Verses ${r.verses_found} · Unreadable ${r.unreadable_verses} · Failed ${r.failed_verses} · Quality-flagged ${r.quality_flagged_verses??0} · Images ${r.images_generated_or_reused} generated/reused, ${r.images_skipped} skipped`:'';
$('downloads').innerHTML=(j.downloads||[]).map(d=>`<div><a href="/api/jobs/${j.id}/download/${encodeURIComponent(d.name)}">⬇ ${esc(d.label)}</a> <span class="muted">${fmtSize(d.size)}</span></div>`).join('');
$('ask').disabled=j.status!=='done';$('resume').disabled=['queued','running','downloading'].includes(j.status);
$('delete').disabled=['queued','running','downloading'].includes(j.status);
$('addPages').disabled=['queued','running','downloading'].includes(j.status)||!j.options.pages;
$('moreModel').disabled=$('resume').disabled;$('moreWorkers').disabled=$('resume').disabled;$('moreQualityModel').disabled=$('resume').disabled;
// Default the new-pages model to this job's model once per selected job,
// without resetting a model the user then chooses in that dropdown.
if(moreModelJob!==j.id){moreModelJob=j.id;if(j.options.model)$('moreModel').value=j.options.model;$('moreQualityModel').value=j.options.quality_model||'';$('moreWorkers').value=String(j.options.workers||8)}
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
$('verses').innerHTML=list.length?list.map(v=>{const f=v.fields||{};const ta=(k,label)=>`<label>${label}</label><textarea data-v="${esc(v.id)}" data-k="${k}" rows="3" style="width:100%">${esc(f[k]||'')}</textarea>`;return `<details><summary>${esc(v.label)}${v.reviewed?' ✓ reviewed':''}${(v.quality_flags||[]).length?' ⚠ '+esc(v.quality_flags.join(', ')):''}</summary>${ta('devanagari','Devanagari')}${ta('telugu','Telugu lipi')}${ta('pratipadartha','Pratipadartha (word = meaning; …)')}${ta('tatparyam','Tatparyam')}${ta('summary','Vivaranam')}${ta('bhavam','Bhavam')}${ta('note','Note')}<label class="check"><input type="checkbox" data-v="${esc(v.id)}" data-k="reviewed" ${v.reviewed?'checked':''}> Reviewed</label><button class="secondary" onclick="saveReview('${esc(v.id)}')">Save review</button> <span class="muted" id="saved-${esc(v.id)}"></span></details>`}).join(''):'No processed verses yet.'}
window.saveReview=async id=>{const payload={verse_id:id};document.querySelectorAll(`[data-v="${id}"]`).forEach(el=>payload[el.dataset.k]=el.type==='checkbox'?el.checked:el.value);const r=await fetch(`/api/jobs/${selected}/review`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const d=await r.json();if(!r.ok)throw new Error(d.error||'save failed');$('saved-'+id).textContent='Saved — Resume to rebuild book.';loadVerses()}
$('verseSearch').oninput=renderVerses;
function options(){return{title:$('title').value,subtitle:$('subtitle').value,source_note:$('sourceNote').value,pages:$('pages').value,model:$('model').value,quality_model:$('qualityModel').value,workers:$('workers').value,
images:$('images').checked,ocr_correction:$('correction').checked}}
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
$('resume').onclick=async()=>{const model=$('moreModel').value;const workers=$('moreWorkers').value;const quality_model=$('moreQualityModel').value;
const r=await fetch(`/api/jobs/${selected}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model,workers,quality_model})});
const d=await r.json();if(!r.ok){alert(d.error);return}selectJob(selected)};
$('addPages').onclick=async()=>{const pages=$('morePages').value.trim();const model=$('moreModel').value;const workers=$('moreWorkers').value;const quality_model=$('moreQualityModel').value;
if(!confirm(`Add pages ${pages||'full book'} to this same job using ${model} for new/unfinished pages? Completed checkpoints are kept.`))return;
const r=await fetch(`/api/jobs/${selected}/add-pages`,{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({pages,model,workers,quality_model})});const d=await r.json();if(!r.ok){alert(d.error);return}
$('morePages').value='';selectJob(selected)};
$('delete').onclick=async()=>{if(!confirm('Delete this job and its outputs?'))return;
await fetch(`/api/jobs/${selected}/delete`,{method:'POST'});selected=null;loadJobs()};
health();loadJobs();
</script></body></html>
"""
