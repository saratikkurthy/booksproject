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
# Bump when stored OCR text cleaning/dedupe changes.  Resume accepts
# legacy checkpoints and applies the current dedupe at render time,
# so a version bump alone never forces a costly re-OCR.
OCR_TEXT_VERSION = 3

_LANGUAGE_NAMES = {
    "telugu": "Telugu", "telugu-english": "Telugu and English",
    "hindi": "Hindi (Devanagari)", "sanskrit": "Sanskrit (Devanagari)",
    "english": "English", "auto": "the language on the page",
}


def vision_prompt(language: str = "telugu",
                  source_kind: str = "printed") -> tuple[str, str]:
    name = _LANGUAGE_NAMES.get((language or "telugu").lower(), language)
    hw = source_kind in ("handwritten", "mixed")
    kind = ("handwritten notes" if source_kind == "handwritten"
            else "mixed printed and handwritten text" if hw
            else f"printed {name} book pages")
    system = (f"You transcribe {kind} in {name} exactly. "
              "You never translate, summarise, correct, modernise or "
              "invent text.")
    prompt = (
        f"Transcribe every line of {kind} ({name}) in this page "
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
        "- Preserve line breaks, headings, lists, numbering and "
        "indentation exactly. Tables: one row per line, cells "
        "separated by ' | '. Diagrams/figures: write [diagram] on "
        "its own line (the image is kept in the PDF).\n"
        "- If a word is uncertain write [unclear: best-guess] for "
        "that word only, or [unclear] if no guess is possible; "
        "never silently guess or invent a different word.\n"
        "Preserve the original script exactly (Telugu script stays "
        "Telugu, English stays Latin, Hindi/Sanskrit stays "
        "Devanagari); never transliterate or translate.\n"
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


def _strip_prompt(language: str, index: int, total: int,
                  source_kind: str = "printed") -> tuple[str, str]:
    name = _LANGUAGE_NAMES.get((language or "telugu").lower(), language)
    hw = source_kind in ("handwritten", "mixed")
    kind = ("handwritten notes" if source_kind == "handwritten"
            else "mixed printed and handwritten text" if hw
            else f"printed {name} book pages")
    system = (f"You transcribe {kind} in {name} exactly. "
              "You never translate, summarise, correct, modernise or "
              "invent text.")
    prompt = (
        f"This image is horizontal strip {index + 1} of {total} of "
        f"one {name} page (strips overlap slightly).\n"
        "Transcribe ONLY the complete lines visible in this "
        "strip, in reading order, ONE printed line per output line.\n"
        "Rules:\n"
        "- Never merge two lines into one output line; "
        "never split one line into two. Preserve headings, lists, "
        "numbering and indentation. Tables: one row per line, "
        "cells separated by ' | '. Diagrams: [diagram] own line.\n"
        "- Contents/index: each entry is its own output line, entry "
        "text then its page number at the end of the same line. "
        "Transcribe EVERY entry in the strip.\n"
        "- Headings/invocations on their own line; blank line "
        "between paragraphs.\n"
        "- Keep numbers and punctuation exactly. If a word is "
        "uncertain write [unclear: best-guess] for that word only, "
        "or [unclear]; never silently guess, never invent lines.\n"
        "- Ignore illustrations, rules/borders and page furniture.\n"
        "Preserve the original script exactly (Telugu/Latin/"
        "Devanagari); never transliterate or translate.\n"
        "Output only the transcription lines, no explanation.")
    return system, prompt


_JUNK_CHARS = "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹�"
_TELUGU_OR_DEVANAGARI = r"[\u0c00-\u0c7f\u0900-\u097f]"

def clean_ocr_junk(line: str) -> str:
    """Remove subscript/superscript/replacement junk and Latin runs
    embedded directly inside Telugu/Devanagari words (``GURU`` in
    శారదాగURUభో, ``ena`` in దీక్షీతena).  Standalone English is kept."""
    out = re.sub(f"[{_JUNK_CHARS}]", "", line or "")
    out = re.sub(rf"(?<={_TELUGU_OR_DEVANAGARI})[A-Za-z]{{2,}}", "", out)
    out = re.sub(rf"[A-Za-z]{{2,}}(?={_TELUGU_OR_DEVANAGARI})", "", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()

def _norm_line(line: str) -> str:
    import unicodedata
    out = unicodedata.normalize("NFKD", clean_ocr_junk(line).lower())
    # For comparison, Latin junk in a Telugu/Devanagari line is noise.
    if re.search(_TELUGU_OR_DEVANAGARI, out):
        out = re.sub(r"[a-z]+", "", out)
    return re.sub(r"[^\w\u0c00-\u0c7f\u0900-\u097f]", "", out)

def _trigrams(text: str) -> set[str]:
    return {text[i:i + 3] for i in range(max(0, len(text) - 2))}

def _fuzzy_dup(a_raw: str, b_raw: str) -> bool:
    import difflib
    junk = bool(re.search(f"[{_JUNK_CHARS}]", a_raw or "")
                or re.search(f"[{_JUNK_CHARS}]", b_raw or "")
                or re.search(rf"{_TELUGU_OR_DEVANAGARI}[A-Za-z]{{2,}}",
                             a_raw or "")
                or re.search(rf"{_TELUGU_OR_DEVANAGARI}[A-Za-z]{{2,}}",
                             b_raw or ""))
    a, b = _norm_line(a_raw), _norm_line(b_raw)
    if not a or not b: return False
    if a == b: return True
    # Contents: same trailing page number + similar title.  Distinct
    # entries can share a page, so title similarity is still required.
    ma = re.search(r'(\d{1,4})$', a); mb = re.search(r'(\d{1,4})$', b)
    if ma and mb and ma.group(1) != mb.group(1):
        return False  # distinct contents/numbered entries
    if ma and mb and ma.group(1) == mb.group(1) and len(a) > 12 and len(b) > 12:
        ta, tb = a[:-len(ma.group(1))], b[:-len(mb.group(1))]
        if difflib.SequenceMatcher(None, ta, tb).ratio() >= 0.62:
            return True
        ga, gb = _trigrams(ta), _trigrams(tb)
        if ga and gb and len(ga & gb) / min(len(ga), len(gb)) >= 0.48:
            return True
    if min(len(a), len(b)) < 10: return False
    # Short clean lines that merely share a template (two-column
    # lines, verse refrains) are legitimate, not OCR duplicates.
    # Fuzzy dedupe of short lines requires junk in one variant.
    if min(len(a), len(b)) < 45 and not junk: return False
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    if ratio >= 0.78: return True
    # One engine's line may contain the other's line plus the next
    # printed fragment (cover author line + author name).
    short, long = sorted((a, b), key=len)
    if len(short) >= 18 and (short in long or
            difflib.SequenceMatcher(None, short,
                                    long[:len(short) + 12]).ratio() >= 0.72):
        return True
    ga, gb = _trigrams(a), _trigrams(b)
    return bool(ga and gb and ratio >= 0.50
                and len(ga & gb) / min(len(ga), len(gb)) >= 0.42)

def _line_quality(line: str) -> float:
    telugu = len(re.findall(_TELUGU_OR_DEVANAGARI, line or ""))
    junk = len(re.findall(f"[{_JUNK_CHARS}]", line or ""))
    latin = len(re.findall(r"[A-Za-z]", line or "")) if telugu else 0
    return telugu - junk * 8 - latin * 2

def dedupe_page_text_with_count(text: str) -> tuple[str, int]:
    """Remove adjacent/nearby duplicate lines; return (text, removed).

    Applied to fresh OCR *and* at render time to any checkpoint text,
    so duplicates stored by older builds are cleaned on Resume
    without re-OCR.  Keeps the cleaner/longer variant: a duplicate
    carrying extra printed text (author name) replaces a shorter one.
    """
    out: list[str] = []
    out_raw: list[str] = []
    removed = 0
    exact_removed: set[str] = set()
    for raw in (text or '').splitlines():
        line = clean_ocr_junk(raw)
        if line:
            dup_index = next(
                (i for i in range(max(0, len(out) - 8), len(out))
                 if out[i].strip() and _fuzzy_dup(raw, out_raw[i])), None)
            # Exact repeats may be printed refrains/mantras: remove
            # only the first extra copy (OCR double-transcription),
            # keep further intentional repeats.  Fuzzy variants
            # (two engines reading one line) always dedupe.
            if dup_index is not None and \
                    _norm_line(line) == _norm_line(out[dup_index]) and \
                    (len(_norm_line(line)) > 90
                     or _norm_line(line) in exact_removed):
                dup_index = None
            if dup_index is not None:
                removed += 1
                if _norm_line(line) == _norm_line(out[dup_index]):
                    exact_removed.add(_norm_line(line))
                prev = out[dup_index]
                # Replace only when the new variant is materially
                # cleaner, or longer with extra content at similar
                # quality (cover author name appended to the line).
                if (_line_quality(line) > _line_quality(prev) + 2
                        or (len(_norm_line(line)) > len(_norm_line(prev)) + 12
                            and _line_quality(line)
                            >= _line_quality(prev) - 4)):
                    out[dup_index] = line
                    out_raw[dup_index] = raw
                continue
        if not line and (not out or not out[-1].strip()):
            continue
        out.append(line)
        out_raw.append(raw)
    return "\n".join(out).strip(), removed

def dedupe_page_text(text: str) -> str:
    return dedupe_page_text_with_count(text)[0]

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
        tail = prev_norm[-6:]
        if head in tail or any(_fuzzy_dup(out[0],p) for p in previous[-6:] if p.strip()):
            out.pop(0)
            continue
        break
    return out


def transcribe_image(llm, image, language: str = "telugu",
                     max_width: int = 1600, strips: int = 6,
                     source_kind: str = "printed") -> str:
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
        system, prompt = _strip_prompt(language, index, strips, source_kind)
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
    return dedupe_page_text("\n".join(all_lines))


def transcribe_page(llm, input_pdf, page_no: int, dpi: int = 300,
                    split_spreads: str = "auto",
                    language: str = "telugu",
                    source_kind: str = "printed") -> str:
    from .pdf_pages import preprocess, render_page
    image = render_page(input_pdf, page_no, dpi)
    # Vision reads the whole page; only split a genuine two-page
    # spread (preprocess with preprocessing off still splits spreads).
    parts = preprocess(image, split_spreads, False)
    return "\n\n".join(
        transcribe_image(llm, part, language, source_kind=source_kind) for part in parts).strip()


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
            # No blocks: take ONE representation only, never html+text
            # (that duplicated every line in .23 sample).
            for k in ("html", "markdown", "text", "content"):
                v = node.get(k)
                if isinstance(v, str) and len(v.strip()) > 1:
                    texts.append(re.sub(r"<[^>]+>", "\n", v)); break
            else:
                for v in node.values(): walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(data)
    return dedupe_page_text(clean_vision_text("\n".join(texts)))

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
            text = dedupe_page_text(clean_vision_text(re.sub(r"<[^>]+>", "\n", raw)))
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
