"""Vision OCR: transcribe a rendered page image with a local
multimodal model (Ollama image input, e.g. gemma4:26b).

Why: on Sarat's old Telugu print, Tesseract (every PSM/preprocess
variant) types garbage and text-only LLM correction then corrupts it
further (.18 sample: cover junk lines, page-2 title destroyed).
A multimodal model reads the page image itself, so it is the default
OCR engine for scanned Telugu; Tesseract remains the comparison in
the sample gate and the fallback when the user unticks Vision OCR.

Local only: the caller passes a LocalLLM (localhost enforced there).
"""
from __future__ import annotations

import base64
import io
import re
from pathlib import Path

DEFAULT_VISION_MODEL = "gemma4:26b"

_LANGUAGE_NAMES = {
    "telugu": "Telugu", "telugu-english": "Telugu and English",
    "hindi": "Hindi (Devanagari)", "sanskrit": "Sanskrit (Devanagari)",
    "english": "English", "auto": "the printed language",
}


def vision_prompt(language: str = "telugu") -> tuple[str, str]:
    name = _LANGUAGE_NAMES.get((language or "telugu").lower(), language)
    system = (f"You transcribe printed {name} book pages exactly. "
              "You never translate, summarise, correct, modernise or "
              "invent text.")
    prompt = (
        f"Transcribe every line of printed {name} text in this page "
        "image exactly as printed, in reading order.\n"
        "Layout rules:\n"
        "- Headings and invocations on their own line.\n"
        "- Blank line between paragraphs; keep verse/mantras line "
        "by line.\n"
        "- Contents/index entries: one entry per line, entry text "
        "then its printed page number at the end of the same line "
        "(no dotted leaders).\n"
        "- Keep printed page numbers, numbers and punctuation.\n"
        "- On a cover/title page transcribe only the title, subtitle "
        "and author lines; ignore the illustration.\n"
        "- If a word is truly unreadable write [unclear] for that "
        "word only; never guess a different word.\n"
        "Output only the transcription, no explanation.")
    return system, prompt


def clean_vision_text(text: str) -> str:
    """Strip code fences / model preamble, keep the transcription."""
    out = (text or "").strip()
    out = re.sub(r"^```[a-zA-Z]*\s*", "", out)
    out = re.sub(r"\s*```$", "", out)
    lines = out.splitlines()
    # Drop a leading English preamble line ("Here is the transcription:")
    while lines and re.match(
            r"(?i)^(here is|here's|the transcription|transcription)\b.*:\s*$",
            lines[0].strip()):
        lines.pop(0)
    return "\n".join(lines).strip()


def _strip_prompt(language: str, index: int, total: int) -> tuple[str, str]:
    name = _LANGUAGE_NAMES.get((language or "telugu").lower(), language)
    system = (f"You transcribe printed {name} book pages exactly. "
              "You never translate, summarise, correct, modernise or "
              "invent text.")
    prompt = (
        f"This image is horizontal strip {index + 1} of {total} of "
        f"one printed {name} book page (strips overlap slightly).\n"
        "Transcribe ONLY the complete printed lines visible in this "
        "strip, in reading order, ONE printed line per output line.\n"
        "Rules:\n"
        "- Never merge two printed lines into one output line; "
        "never split one printed line into two.\n"
        "- Contents/index: each entry is its own output line, entry "
        "text then its page number at the end of the same line. "
        "Transcribe EVERY entry in the strip.\n"
        "- Headings/invocations on their own line; blank line "
        "between paragraphs.\n"
        "- Keep numbers and punctuation exactly. If a word is truly "
        "unreadable write [unclear] for that word only; never guess "
        "a different word, never invent lines.\n"
        "- Ignore illustrations, rules/borders and page furniture.\n"
        "Output only the transcription lines, no explanation.")
    return system, prompt


def _norm_line(line: str) -> str:
    return re.sub(r"[^\w\u0c00-\u0c7f\u0900-\u097f]", "",
                  (line or "").lower())


def _dedupe_strip(previous: list[str], current: list[str]) -> list[str]:
    """Drop leading lines repeated from the overlap with the
    previous strip (exact or near-identical normalised text)."""
    prev_norm = [_norm_line(l) for l in previous if _norm_line(l)]
    out = list(current)
    while out and prev_norm:
        head = _norm_line(out[0])
        if not head:
            out.pop(0)
            continue
        tail = prev_norm[-3:]
        if head in tail or any(
                head[:24] and (head[:24] in t or t[:24] in head)
                for t in tail if len(t) >= 12):
            out.pop(0)
            continue
        break
    return out


def transcribe_image(llm, image, language: str = "telugu",
                     max_width: int = 1600, strips: int = 6) -> str:
    """One page image (PIL) -> exact transcription text.

    .19 sent the whole page in one call: the model collapsed the
    contents page to 6 merged entries and hallucinated words.
    v8 transcribes horizontal strips (overlap + dedupe) so each
    call sees only a few printed lines at full resolution.
    """
    img = image.convert("RGB")
    if img.width > max_width:
        img = img.resize(
            (max_width, max(1, int(img.height * max_width / img.width))))
    if img.height < 700:
        strips = 1
    strip_h = img.height / strips
    overlap = int(strip_h * 0.22)
    all_lines: list[str] = []
    for index in range(strips):
        y0 = max(0, int(index * strip_h) - (overlap if index else 0))
        y1 = min(img.height,
                 int((index + 1) * strip_h) + (overlap if index < strips - 1 else 0))
        part = img.crop((0, y0, img.width, y1))
        buf = io.BytesIO()
        part.save(buf, format="JPEG", quality=92)
        system, prompt = _strip_prompt(language, index, strips)
        text = llm.generate(
            system, prompt, temperature=0.0, max_tokens=1400,
            images=[base64.b64encode(buf.getvalue()).decode()])
        lines = [l.rstrip() for l in clean_vision_text(text).splitlines()]
        lines = _dedupe_strip(all_lines, lines)
        # Collapse blank runs at strip joins.
        for line in lines:
            if not line.strip() and (not all_lines
                                     or not all_lines[-1].strip()):
                continue
            all_lines.append(line)
    return "\n".join(all_lines).strip()


def transcribe_page(llm, input_pdf, page_no: int, dpi: int = 300,
                    split_spreads: str = "auto",
                    language: str = "telugu") -> str:
    from .pdf_pages import preprocess, render_page
    image = render_page(input_pdf, page_no, dpi)
    # Vision reads the whole page; only split a genuine two-page
    # spread (preprocess with preprocessing off still splits spreads).
    parts = preprocess(image, split_spreads, False)
    return "\n\n".join(
        transcribe_image(llm, part, language) for part in parts).strip()


def vision_remedy(model: str, detail: str = "") -> str:
    return (
        f"Vision OCR model {model} is unavailable"
        + (f" ({detail})" if detail else "")
        + ". Remedy: start Ollama on this Mac and make sure the "
        f"model is installed (ollama pull {model}), keep Vision OCR "
        "ticked with that model, then run the 5-page sample again. "
        "The sample was stopped instead of typing Tesseract junk; "
        "only untick Vision OCR / tick Convert anyway if you "
        "explicitly accept raw OCR text.")


# --- Surya OCR engine (Sarat approved download 2026-12-20) ----------
SURYA_DOWNLOAD_NOTE = (
    "Surya OCR is not installed yet. Remedy: Settings & Access -> "
    "Setup status -> Install Surya OCR (one click, ~1.4 GB model "
    "download), wait for verified, then run the sample again.")

def _find_surya_cli():
    import shutil, sys
    cand = Path(sys.executable).parent / "surya_ocr"
    return str(cand) if cand.exists() else shutil.which("surya_ocr")

def _find_llama_server():
    import os, shutil, sys
    found = shutil.which("llama-server")
    if found: return found
    for cand in (Path(sys.executable).parent/"llama-server",
                 Path("/opt/homebrew/bin/llama-server"),
                 Path("/usr/local/bin/llama-server"),
                 Path.home()/".local/bin/llama-server"):
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        except Exception:
            continue
    return None

_SURYA_STATUS_CACHE = {"at": 0.0, "value": None}
_SURYA_STATUS_TTL = 30.0

def _surya_model_cached() -> bool:
    """Known paths only, shallow globs — never rglob the HF cache
    (huge/symlinked caches made 'Checking Surya OCR…' hang)."""
    import os
    hubs = []
    for env in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        if os.environ.get(env): hubs.append(Path(os.environ[env]))
    if os.environ.get("HF_HOME"):
        hubs.append(Path(os.environ["HF_HOME"]) / "hub")
    hubs += [Path.home()/".cache/huggingface/hub",
             Path.home()/"Library/Caches/huggingface/hub"]
    checks = [(hub, "models--datalab-to--surya-ocr-2.5/snapshots/*/*.gguf")
              for hub in hubs]
    checks += [(Path.home()/".cache"/"surya", "*.gguf"),
               (Path.home()/".cache"/"surya", "*/*.gguf")]
    for root, pattern in checks:
        try:
            if root.is_dir() and any(f.is_file()
                                     for f in root.glob(pattern)):
                return True
        except Exception:
            continue
    return False

def surya_status(force: bool = False) -> dict:
    """Instant status: known paths only, cached 30 s."""
    import time
    now = time.monotonic()
    cached_value = _SURYA_STATUS_CACHE["value"]
    if (not force and cached_value is not None
            and now - _SURYA_STATUS_CACHE["at"] < _SURYA_STATUS_TTL):
        return dict(cached_value)
    started = time.monotonic()
    cli, llama = _find_surya_cli(), _find_llama_server()
    cached = _surya_model_cached()
    ready = bool(cli and llama and cached)
    value = {"surya_cli": bool(cli), "llama_server": bool(llama),
            "model_cached": cached, "ready": ready,
            "installed": bool(cli and llama),
            "detail": "Surya OCR ready (model cached)" if ready else
                      "Surya OCR installed; model downloads on first run"
                      if cli and llama else "Surya OCR not installed",
            "checked_ms": round((time.monotonic() - started) * 1000)}
    _SURYA_STATUS_CACHE.update(at=now, value=dict(value))
    print(f"Surya OCR status: cli={bool(cli)} llama={bool(llama)} "
          f"model_cached={cached} ready={ready} "
          f"({value['checked_ms']} ms)", flush=True)
    return value

def invalidate_surya_status() -> None:
    _SURYA_STATUS_CACHE.update(at=0.0, value=None)

def surya_available() -> bool:
    # Runnable = cli + llama-server; first run downloads the model.
    # "ready" additionally requires the model already cached.
    st = surya_status()
    return bool(st.get("installed") or st.get("ready"))

def _surya_text_from_json(data) -> str:
    texts = []
    def walk(node):
        if isinstance(node, dict):
            blocks = node.get("blocks")
            if isinstance(blocks, list):
                for b in sorted(blocks, key=lambda x: x.get(
                        "reading_order", 0) if isinstance(x, dict) else 0):
                    if isinstance(b, dict) and not b.get("skipped"):
                        v = b.get("html") or b.get("text") or b.get("markdown") or ""
                        if isinstance(v, str) and v.strip():
                            texts.append(re.sub(r"<[^>]+>", "\n", v))
                return
            for k in ("html", "text", "markdown", "content"):
                v = node.get(k)
                if isinstance(v, str) and v.strip() and k != "text" or (
                        k == "text" and isinstance(v, str) and len(v.strip()) > 1):
                    texts.append(re.sub(r"<[^>]+>", "\n", v))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(data)
    return clean_vision_text("\n".join(texts))

def _parse_surya_results(root) -> str:
    """Surya 2.5 CLI writes results/surya/<stem>/ (results.json,
    page.html/md) under cwd — not ./results.json.  Accept any of
    those; a force-killed llama-server after writing results is
    success, not failure."""
    import json
    root = Path(root)
    candidates = []
    for pat in ("results/**/results.json", "results/**/*.json",
                "results.json", "**/results.json"):
        candidates += [c for c in root.glob(pat) if c.is_file()]
    seen = set()
    for c in candidates:
        if c in seen: continue
        seen.add(c)
        try:
            text = _surya_text_from_json(
                json.loads(c.read_text(encoding="utf-8", errors="replace")))
        except Exception:
            continue
        if text.strip():
            return text
    for pat in ("results/**/*.md", "results/**/*.html",
                "results/**/*.txt", "**/*.md", "**/*.html"):
        for c in sorted(root.glob(pat)):
            if not c.is_file(): continue
            try:
                raw = c.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            text = clean_vision_text(re.sub(r"<[^>]+>", "\n", raw))
            if text.strip():
                return text
    return ""

def surya_transcribe_image(image, timeout=1800, on_line=None) -> str:
    import os, subprocess, tempfile
    if not surya_available():
        raise RuntimeError(SURYA_DOWNLOAD_NOTE)
    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "page.png"
        image.convert("RGB").save(img_path)
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join(
            [str(Path(_find_surya_cli()).parent),
             str(Path(_find_llama_server()).parent),
             env.get("PATH", "")])
        env.setdefault("SURYA_INFERENCE_BACKEND", "llamacpp")
        proc = subprocess.Popen(
            [_find_surya_cli(), str(img_path)], cwd=tmp, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace")
        out = []
        try:
            for line in proc.stdout:
                out.append(line.rstrip())
                if on_line:
                    on_line(line.rstrip())
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            text = _parse_surya_results(tmp)
            if text.strip():
                return text
            raise RuntimeError("Surya OCR timed out")
        text = _parse_surya_results(tmp)
        if text.strip():
            # Results written = success even if Surya force-killed
            # its llama-server and exited nonzero afterwards.
            return text
        raise RuntimeError("Surya OCR failed (exit "
                           f"{proc.returncode}, no results file): "
                           + "\n".join(out)[-500:])

def surya_transcribe_page(input_pdf, page_no: int, dpi: int = 300) -> str:
    from .pdf_pages import render_page
    return surya_transcribe_image(render_page(input_pdf, page_no, dpi))
