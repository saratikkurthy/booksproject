"""Pre-flight checks before a long book run: what is this source, how
big is it, and roughly how long will it take?

No LLM and no generation here -- just cheap local inspection so the UI
can warn *before* hours are spent: scanned PDF with no text layer (OCR
needed), damaged digital extraction (see pdf_pages.extraction_damage),
tiny/huge unit counts, and a sample-first recommendation.

All results are plain JSON-serialisable dicts. ``analyze_pdf`` never
raises for a missing file or missing PyMuPDF; it returns ``ok: False``
with the reason in ``error``/``warnings`` so the UI can show it.

Time estimates are deliberately ranges with stated assumptions. The
model heuristics are calibrated only to this project's experience
(dense ~30B models on the M2 Max are slow per verse; MoE models with a
small active-parameter count, e.g. ``qwen3:30b-a3b``, run much faster
per unit than their total size suggests) -- pass ``history_rate`` from
a previous real run whenever one exists.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Union

# A sampled page counts as having a usable text layer at >=40 letters,
# matching pdf_pages.digital_text()'s junk-OCR-layer threshold.
_MIN_LETTERS = 40
_MAX_SAMPLE_PAGES = 12
_SAMPLE_UNITS = 12  # sample-first gate: ~12 verses/paragraphs

_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_TELUGU = re.compile(r"[\u0c00-\u0c7f]")
_LATIN = re.compile(r"[A-Za-z]")
_VERSE_END = re.compile(r"॥|\|\|")
_NUMBERED_END = re.compile(r"[।॥|]\s*\d+\s*[।॥|]?\s*$", re.M)


def _fitz():
    try:
        try:
            import pymupdf as fitz
        except ImportError:  # older PyMuPDF
            import fitz
    except ImportError:
        return None
    return fitz


def _page_text(page) -> str:
    """Digital text for one page, reusing pdf_pages' glyph-order repair."""
    try:
        from .pdf_pages import _rawdict_text
        text = _rawdict_text(page)
        if text:
            return text
    except Exception:
        pass
    try:
        return page.get_text("text", sort=True) or ""
    except Exception:
        return ""


def _resolve_pages(pages, total: int) -> list[int]:
    """Normalise the ``pages`` argument to sorted 1-based page numbers.

    None -> every page; int N -> first N pages; str -> range spec such
    as "1-5,9" (pdf_pages.parse_page_range); iterable -> those pages.
    Out-of-range pages are dropped here (precheck reports, not raises).
    """
    if pages is None:
        return list(range(1, total + 1))
    if isinstance(pages, int):
        return list(range(1, min(pages, total) + 1))
    if isinstance(pages, str):
        try:
            from .pdf_pages import parse_page_range
            return parse_page_range(pages, total)
        except Exception:
            return []
    return sorted({int(p) for p in pages if 1 <= int(p) <= total})


def _sample_of(selected: list[int]) -> list[int]:
    """Up to _MAX_SAMPLE_PAGES pages spread evenly over ``selected``."""
    if len(selected) <= _MAX_SAMPLE_PAGES:
        return list(selected)
    step = len(selected) / _MAX_SAMPLE_PAGES
    return sorted({selected[int(i * step)]
                   for i in range(_MAX_SAMPLE_PAGES)})


def _count_units(text: str) -> tuple[int, int]:
    """(verse-like, paragraph-like) counts in extracted text. Rough."""
    # "॥ 1 ॥" is one verse ending, not two: count numbered pairs first,
    # then any remaining bare double-danda endings.
    numbered = re.findall(r"(?:॥|\|\|)\s*\d+\s*(?:॥|\|\|)", text)
    rest = re.sub(r"(?:॥|\|\|)\s*\d+\s*(?:॥|\|\|)", " ", text)
    verses = len(numbered) + len(_VERSE_END.findall(rest))
    if not verses:
        verses = len(_NUMBERED_END.findall(text))
    paragraphs = len([b for b in re.split(r"\n\s*\n", text)
                      if len(b.strip()) >= 20])
    if not paragraphs and text.strip():
        paragraphs = max(1, len([ln for ln in text.splitlines()
                                 if len(ln.strip()) >= 40]) // 4)
    return verses, paragraphs


def _range(likely: int) -> list[int]:
    return [max(0, int(likely * 0.6)), int(likely * 1.6) + 1]


_FRONT_MATTER_RE = re.compile(
    r"contents|table of contents|index|preface|foreword|"
    r"विषय\s*सूची|विषयसूची|अनुक्रमणिका|भूमिका|प्रस्तावना|"
    r"విషయ\s*సూచిక|ముందుమాట", re.IGNORECASE)


def _is_body_page(text: str, source_language: str = "hindi") -> bool:
    """Dense, clean, non-publisher page text = likely book body."""
    raw = (text or "").strip()
    if len(raw) < 220:
        return False
    letters = (len(_DEVANAGARI.findall(raw)) + len(_TELUGU.findall(raw))
               + len(_LATIN.findall(raw)))
    if letters < 160:
        return False
    # Judge garbage in the page's own dominant script (an English
    # book's Latin text is not Devanagari garbage).
    counts = {"hindi": len(_DEVANAGARI.findall(raw)),
              "telugu": len(_TELUGU.findall(raw)),
              "english": len(_LATIN.findall(raw))}
    lang = max(counts, key=counts.get) if max(counts.values()) else source_language
    try:
        from .prose_text import is_publisher_matter, source_text_quality
        if is_publisher_matter(raw):
            return False
        if source_text_quality(raw, lang)["verdict"] == "bad":
            return False
    except Exception:
        pass
    # A contents/preface page can be dense; only treat it as front
    # matter when the marker is prominent (early in the page).
    if _FRONT_MATTER_RE.search(raw[:240]):
        return False
    lines = [ln for ln in raw.splitlines() if len(ln.strip()) >= 18]
    return len(lines) >= 3 or len(raw) >= 600


def suggest_body_sample(total_pages, page_texts=None, span: int = 5,
                        source_language: str = "hindi",
                        source: str = "page") -> dict:
    """Suggest a visible 5-page *body* sample, never silent pages 1-5.

    ``page_texts`` is a list (index 0 = PDF page 1) or {page: text}
    mapping, e.g. Archive djvu leaves or a local PDF text layer.
    The first dense clean non-publisher page whose following pages
    also look like body starts the sample (Sandhya: leaves 1-4 are
    cover/blank/garbage/publisher, leaf 5 is body -> 5-9).  Without
    usable text, a labelled heuristic starts at page 5 (clamped so
    the span fits), which the UI shows in the Pages field for the
    user to verify/edit before Process.
    """
    total = int(total_pages or 0)
    span = max(1, int(span or 5))
    if total <= 0:
        return {"pages": [], "page_spec": "", "span": span,
                "first_body_page": None, "skipped_pages": [],
                "source": "unknown",
                "reason": "Page count unknown; enter explicit body "
                          "Pages (e.g. 5-9) for the sample."}
    span = min(span, total)
    texts: dict[int, str] = {}
    if isinstance(page_texts, dict):
        texts = {int(k): str(v or "") for k, v in page_texts.items()}
    elif page_texts:
        texts = {i + 1: str(t or "") for i, t in enumerate(page_texts)}
    first_body = None
    if texts:
        limit = min(total, max(texts) if texts else 0, 20)
        for page in range(1, limit + 1):
            if not _is_body_page(texts.get(page, ""), source_language):
                continue
            following = [texts.get(page + d, "") for d in (1, 2)
                         if page + d <= total]
            body_following = sum(
                1 for t in following
                if _is_body_page(t, source_language))
            # Near the end there may be no following pages to check.
            if not following or body_following >= 1:
                first_body = page
                break
    if first_body is not None:
        start = max(1, min(first_body, total - span + 1))
        skipped = list(range(1, first_body))
        reason = (
            f"Auto body sample: skipped likely front matter "
            f"page(s) {skipped[0]}-{skipped[-1]}; first body page "
            f"is {first_body} (from {source} text)."
            if skipped else
            f"Auto body sample: page 1 already looks like body "
            f"text (from {source} text).")
        used_source = source
    else:
        start = max(1, min(5, total - span + 1))
        skipped = list(range(1, start))
        reason = (
            "Auto body sample (heuristic, no usable page text to "
            f"inspect): starting at page {start} to skip likely "
            "cover/front matter. Verify/edit Pages before Process.")
        used_source = "heuristic"
    pages = list(range(start, start + span))
    return {
        "pages": pages,
        "page_spec": (f"{pages[0]}-{pages[-1]}" if len(pages) > 1
                      else str(pages[0])),
        "span": span, "first_body_page": first_body,
        "skipped_pages": skipped, "source": used_source,
        "reason": reason,
        "units": _SAMPLE_UNITS,
    }


def analyze_pdf(path: Union[str, Path], pages=None) -> dict:
    """Inspect a PDF before processing it. See module docstring.

    ``pages`` limits the scope estimates refer to (see _resolve_pages);
    text-layer statistics always come from an even sample of at most
    12 of the selected pages, extrapolated to the selection.
    """
    path = Path(path)
    result = {
        "ok": False, "path": str(path), "error": "", "warnings": [],
        "page_count": None, "selected_pages": [], "sampled_pages": [],
        "text_layer": "unknown", "text_layer_coverage": None,
        "pages_with_text": 0, "avg_chars_per_page": None,
        "needs_ocr": None, "extraction_damage": {},
        "estimated_verses": None, "estimated_paragraphs": None,
        "estimated_units": None, "sample_recommendation": None,
    }
    if not path.is_file():
        result["error"] = f"File not found: {path}"
        result["warnings"].append(result["error"])
        return result
    fitz = _fitz()
    if fitz is None:
        result["error"] = "PyMuPDF is not installed (pip install PyMuPDF)"
        result["warnings"].append(
            "Cannot inspect the PDF without PyMuPDF; page count, text "
            "layer and size estimates are unavailable.")
        return result
    try:
        doc = fitz.open(path)
    except Exception as exc:  # corrupt / not a PDF
        result["error"] = f"Could not open PDF: {exc}"
        result["warnings"].append(result["error"])
        return result

    with doc:
        total = doc.page_count
        selected = _resolve_pages(pages, total)
        sampled = _sample_of(selected)
        texts = {p: _page_text(doc[p - 1]) for p in sampled}
        # First-pages text for the body-sample suggestion (front
        # matter detection); cheap digital extraction only, no OCR.
        first_texts = {p: _page_text(doc[p - 1])
                       for p in range(1, min(total, 20) + 1)}
        landscape = sum(1 for p in sampled
                        if doc[p - 1].rect.width > doc[p - 1].rect.height * 1.12)

    result.update(ok=True, page_count=total, selected_pages=selected,
                  sampled_pages=sampled)
    if not selected:
        result["warnings"].append("No pages selected.")
        return result

    def letters(text: str) -> int:
        return (len(_DEVANAGARI.findall(text)) + len(_TELUGU.findall(text))
                + len(_LATIN.findall(text)))

    with_text = [p for p in sampled if letters(texts[p]) >= _MIN_LETTERS]
    coverage = len(with_text) / len(sampled) if sampled else 0.0
    total_chars = sum(len(t) for t in texts.values())
    avg_chars = total_chars / len(sampled) if sampled else 0
    result.update(
        pages_with_text=len(with_text),
        text_layer_coverage=round(coverage, 3),
        avg_chars_per_page=round(avg_chars, 1),
        total_sample_chars=total_chars,
        avg_devanagari_chars_per_page=round(
            sum(len(_DEVANAGARI.findall(t)) for t in texts.values())
            / max(1, len(sampled)), 1),
        needs_ocr=coverage < 0.5,
        text_layer=("good" if coverage >= 0.8 else
                    "partial" if coverage >= 0.3 else "none"),
    )

    # Extraction damage on the raw sampled text (before normalisation
    # repairs some of it), reusing pdf_pages' detector when importable.
    damage: dict[str, int] = {}
    try:
        from .pdf_pages import extraction_damage
        for text in texts.values():
            for name, count in extraction_damage(text).items():
                damage[name] = damage.get(name, 0) + count
    except Exception:
        pass
    damage_total = sum(damage.values())
    per_1000 = (damage_total * 1000 / total_chars) if total_chars else 0.0
    result["extraction_damage"] = {
        "counts": damage, "total": damage_total,
        "per_1000_chars": round(per_1000, 2),
        "level": ("none" if not damage_total else
                  "low" if per_1000 < 2 else
                  "moderate" if per_1000 < 8 else "high"),
    }

    # Unit estimates: extrapolate the sample to the selected pages.
    scale = len(selected) / len(sampled) if sampled else 0
    sample_verses = sum(_count_units(t)[0] for t in texts.values())
    sample_paras = sum(_count_units(t)[1] for t in texts.values())
    if coverage >= 0.3 and (sample_verses or sample_paras):
        verses = round(sample_verses * scale)
        paragraphs = round(sample_paras * scale)
        basis = "sampled text layer"
    else:
        # Scanned book: no text to count. A printed scripture page holds
        # roughly 4-10 verses; use 6/page as the middle guess.
        verses = round(len(selected) * 6)
        paragraphs = round(len(selected) * 4)
        basis = "page-count guess (no usable text layer to count)"
    result.update(
        estimated_verses=verses, estimated_verses_range=_range(verses),
        estimated_paragraphs=paragraphs,
        estimated_paragraphs_range=_range(paragraphs),
        estimated_units=max(verses, paragraphs),
        estimate_basis=basis,
    )

    result["landscape_sampled_pages"] = landscape
    warnings = result["warnings"]
    if sampled and landscape >= max(1, len(sampled) // 2):
        warnings.append(
            "Most sampled pages are landscape. That may be a true "
            "two-page spread OR one wide small-format page; keep Split "
            "two-page spreads on Auto (it now requires a real centre "
            "gutter), use Never if lines cross the centre, Always only "
            "for a true spread. Run a 5-page Sample and check raw OCR.")
    try:
        from .prose_text import source_text_quality
        joined = "\n".join(texts.values())
        if len(joined.strip()) >= 300:
            quality = source_text_quality(joined, "hindi")
            result["text_quality"] = quality
            if quality["verdict"] == "bad":
                warnings.append(
                    "Sampled text layer looks like OCR garbage ("
                    + "; ".join(quality["reasons"])
                    + "). Tick Force OCR, choose Hindi (hin) for Hindi "
                    "instructions + Sanskrit mantras or Sanskrit "
                    "(san+hin) for verse, DPI 300, Sample first.")
    except Exception:
        pass
    if result["text_layer"] == "none":
        warnings.append(
            "No usable text layer in the sampled pages: this looks like "
            "a scanned PDF, so OCR will run on every page (slower, and "
            "readings need checking).")
    elif result["text_layer"] == "partial":
        warnings.append(
            "Only some sampled pages have a text layer; the rest will "
            "need OCR. Check the page selection covers the book body.")
    if result["extraction_damage"]["level"] in ("moderate", "high"):
        warnings.append(
            "Digital extraction looks damaged (broken Devanagari "
            "sequences); consider Force OCR for cleaner source text.")
    if total > 300:
        warnings.append(
            f"Large book ({total} pages): expect a long run; approve a "
            "sample first and keep checkpoints/resume on.")

    # Visible 5-page body sample: skip cover/publisher/front matter
    # when the text layer shows where the body starts; scanned PDFs
    # get the labelled page-5 heuristic.  The UI auto-fills Pages
    # with this spec so the user verifies it before Process -- a
    # Sample must never silently mean pages 1-5.
    result["sample_recommendation"] = suggest_body_sample(
        total, first_texts, span=5, source="local PDF text layer")
    return result


def analyze_website_blocks(blocks=None, chapters=None) -> dict:
    """Count units in extracted website content before processing.

    ``blocks`` is website.extract_readable()'s block list
    ([{kind: heading|paragraph, level, text}]); a whole extract dict
    ({"blocks": [...], "title": ...}) or plain strings are also
    accepted. ``chapters`` may be _sections()-style dicts
    ({heading, paragraphs}) or objects with heading/title + paragraphs;
    when blocks are empty, paragraphs are derived from chapters.
    """
    if isinstance(blocks, dict):
        chapters = chapters or blocks.get("chapters")
        blocks = blocks.get("blocks") or []
    normalised = []
    for block in blocks or []:
        if isinstance(block, str):
            normalised.append({"kind": "paragraph", "level": 0,
                               "text": block})
        elif isinstance(block, dict):
            normalised.append({
                "kind": block.get("kind") or "paragraph",
                "level": int(block.get("level") or 0),
                "text": block.get("text") or ""})
        else:  # object with kind/text attributes
            normalised.append({
                "kind": getattr(block, "kind", "paragraph"),
                "level": int(getattr(block, "level", 0) or 0),
                "text": getattr(block, "text", "") or ""})

    chapter_count = 0
    if chapters:
        chapter_count = len(list(chapters))
        if not normalised:
            for chapter in chapters:
                if isinstance(chapter, dict):
                    heading = chapter.get("heading") or chapter.get("title")
                    paras = chapter.get("paragraphs") or []
                else:
                    heading = (getattr(chapter, "heading", None)
                               or getattr(chapter, "title", None)
                               or getattr(chapter, "title_source", None))
                    paras = getattr(chapter, "paragraphs", []) or []
                if heading:
                    normalised.append({"kind": "heading", "level": 2,
                                       "text": str(heading)})
                for para in paras:
                    normalised.append({"kind": "paragraph", "level": 0,
                                       "text": str(para)})

    headings = [b for b in normalised if b["kind"] == "heading"]
    paras = [b for b in normalised if b["kind"] != "heading"]
    nonempty = [b for b in paras if b["text"].strip()]
    tiny = [b for b in nonempty if len(b["text"].strip()) < 20]
    total_chars = sum(len(b["text"]) for b in nonempty)
    verses = sum(_count_units(b["text"])[0] for b in nonempty)
    if not chapter_count:
        chapter_count = len([h for h in headings if h["level"] <= 2]) or (
            1 if nonempty else 0)

    warnings = []
    if not nonempty:
        warnings.append("No readable paragraphs found; the page may need "
                        "a different URL or may block extraction.")
    if tiny and len(tiny) > len(nonempty) / 3:
        warnings.append("Many tiny blocks: navigation/chrome text may "
                        "still be mixed into the content.")
    if len(nonempty) > 500:
        warnings.append(f"Large page ({len(nonempty)} paragraphs): "
                        "expect a long run; approve a sample first.")

    return {
        "ok": bool(nonempty), "warnings": warnings,
        "block_count": len(normalised), "heading_count": len(headings),
        "chapter_count": chapter_count,
        "paragraph_count": len(nonempty),
        "tiny_block_count": len(tiny),
        "total_chars": total_chars,
        "avg_chars_per_paragraph": round(
            total_chars / len(nonempty), 1) if nonempty else 0,
        "estimated_verses": verses,
        "estimated_paragraphs": len(nonempty),
        "estimated_units": max(verses, len(nonempty)),
        "sample_recommendation": {
            "units": min(_SAMPLE_UNITS, len(nonempty)),
            "reason": ("Process about 12 verses/paragraphs first, check "
                       "quality, then approve the rest."),
        },
    }


def _model_profile(model: str | None) -> dict:
    """Dense vs MoE and size, parsed from an Ollama-style model name.

    ``qwen3:30b-a3b-...`` is MoE: 30B total, ~3B active per token, so
    speed tracks the active size. A plain ``gemma4:31b``/``qwen3:32b``
    is dense: every parameter runs for every token.
    """
    name = (model or "").lower()
    active = re.search(r"[-_:]a(\d+(?:\.\d+)?)b\b", name)
    sizes = [float(s) for s in re.findall(r"(\d+(?:\.\d+)?)b\b", name)]
    total_b = max(sizes) if sizes else None
    active_b = float(active.group(1)) if active else None
    if "gemma4:26b" in name and active_b is None:
        active_b = 3.8  # Gemma4 26B A4B: ~3.8B active per token
    is_moe = bool(active_b) or any(
        marker in name for marker in ("moe", "mixtral", "deepseek"))
    return {"model": model or "", "kind": "moe" if is_moe else
            "dense" if total_b else "unknown",
            "params_b": total_b,
            "active_params_b": active_b or total_b}


def _minutes_per_unit(profile: dict) -> float:
    """Heuristic minutes per verse/paragraph at one worker.

    A unit means the full pipeline for one verse (correction share +
    pratipadartha/tatparyam/vivaranam/bhavam), not one LLM call.
    """
    size = profile["active_params_b"]
    if size is None:
        return 1.5
    if profile["kind"] == "moe":
        # MoE still pays memory-bandwidth for routing/expert loading.
        return 0.35 + 0.12 * size
    if size <= 8:
        return 0.5
    if size <= 16:
        return 0.9
    if size <= 35:
        return 1.8
    return 1.8 + 0.06 * (size - 35)


def estimate_time(units, model: str | None = None, workers: int = 1,
                  history_rate: float | None = None) -> dict:
    """Rough run time for ``units`` verses/paragraphs, as a range.

    ``history_rate`` is an observed rate in units/minute *per worker*
    from a previous run (total units / minutes / workers used then);
    when given it replaces the model heuristic and narrows the range.
    Worker scaling is sublinear (Ollama contention on one machine):
    effective workers = 1 + 0.75*(workers-1), capped at 8, so more
    workers never makes the estimate worse but gains flatten out.
    """
    units = max(0, int(units or 0))
    workers = max(1, int(workers or 1))
    effective = min(8.0, 1 + 0.75 * (workers - 1))
    profile = _model_profile(model)
    assumptions = [
        "One unit = one verse/paragraph through the full pipeline "
        "(source correction share + all generated fields).",
        "Excludes OCR, image generation, book build and model loading.",
        f"Worker scaling is sublinear: {workers} worker(s) counted as "
        f"{effective:.2f} effective (single-machine Ollama contention).",
    ]
    if history_rate and history_rate > 0:
        per_unit = 1.0 / float(history_rate)
        low_factor, high_factor = 0.8, 1.3
        basis = "history"
        assumptions.append(
            f"Rate from history: {history_rate:g} units/minute/worker.")
    else:
        per_unit = _minutes_per_unit(profile)
        low_factor, high_factor = 0.6, 1.8
        basis = "heuristic"
        if profile["kind"] == "moe":
            assumptions.append(
                f"{model} treated as MoE (~{profile['active_params_b']:g}B "
                f"active of {profile['params_b']:g}B total): speed tracks "
                "active parameters, so it is much faster per unit than a "
                "dense model of the same total size.")
        elif profile["kind"] == "dense":
            assumptions.append(
                f"{model} treated as a dense {profile['params_b']:g}B "
                "model: all parameters run per token, the slowest "
                "option per unit at this size.")
        else:
            assumptions.append(
                "Model size/kind not recognised; assuming a mid-size "
                "local model. Pass history_rate for a grounded estimate.")
        assumptions.append(
            f"Heuristic rate: {per_unit:.2f} minutes/unit/worker; "
            "real speed varies with verse length and machine load.")
    if workers > 8:
        assumptions.append(
            "More than 8 workers rarely helps on one machine and can "
            "overload Ollama; the estimate caps effective workers at 8.")

    likely = units * per_unit / effective
    low, high = likely * low_factor, likely * high_factor
    return {
        "units": units, "model": model or "", "workers": workers,
        "effective_workers": round(effective, 2),
        "model_kind": profile["kind"], "params_b": profile["params_b"],
        "active_params_b": profile["active_params_b"],
        "basis": basis,
        "minutes_per_unit_per_worker": round(per_unit, 3),
        "minutes_low": round(low, 1), "minutes_likely": round(likely, 1),
        "minutes_high": round(high, 1),
        "range_minutes": [round(low, 1), round(high, 1)],
        "hours_likely": round(likely / 60, 2),
        "assumptions": assumptions,
    }


def analyze_youtube_metadata(metadata: dict, *, model: str | None = None,
                             workers: int = 4,
                             transcription_engine: str = "auto",
                             transcription_model: str = "large-v3",
                             use_captions: bool = False,
                             sample_minutes: int = 10,
                             status: dict | None = None) -> dict:
    """Pre-check a YouTube video/playlist from metadata only.

    No audio is downloaded and nothing is transcribed: duration,
    chapters, caption availability and setup readiness come from
    yt-dlp metadata; paragraph/time figures are labelled estimates.
    """
    from .youtube import (TRANSCRIPTION_MODELS,
                          estimate_transcription_minutes, format_duration,
                          youtube_setup_status)
    status = status or youtube_setup_status()
    videos = list((metadata or {}).get("videos") or [])
    playlist = (metadata or {}).get("playlist") or {}
    warnings = []
    total_duration = sum(float(v.get("duration") or 0) for v in videos)
    known_duration = any(v.get("duration") for v in videos)
    chapter_count = sum(len(v.get("chapters") or []) for v in videos)
    captions = []
    for video in videos:
        captions += video.get("subtitle_languages") or []
        captions += video.get("automatic_caption_languages") or []
    captions = sorted(set(captions))
    if not videos:
        warnings.append("No video metadata was returned for that link.")
    if playlist.get("truncated"):
        warnings.append(
            f"Playlist has {playlist.get('total_entries')} videos; only "
            f"the first {playlist.get('max_videos')} will be processed "
            "(Maximum playlist videos in Advanced options).")
    if not known_duration:
        warnings.append(
            "Duration is unknown (live/upcoming video?); time estimates "
            "are unavailable. A finished video works best.")
    if total_duration > 3 * 3600:
        warnings.append(
            f"Long source ({format_duration(total_duration)}): expect a "
            "long transcription + translation run; approve a sample "
            "first and keep the Mac awake/plugged in.")
    engine = status.get("engine") or ""
    if transcription_engine and transcription_engine != "auto":
        engine = transcription_engine
    if not status.get("yt_dlp"):
        warnings.append(
            "yt-dlp is not installed yet, so YouTube audio cannot be "
            "fetched. " + status.get("setup_hint", ""))
    elif not use_captions and not status.get("audio_ready"):
        missing = []
        if not status.get("ffmpeg"):
            missing.append("ffmpeg")
        if not status.get("engine"):
            missing.append("a local Whisper engine")
        warnings.append(
            "YouTube audio setup is incomplete (missing "
            + ", ".join(missing) + "). "
            + status.get("setup_hint", ""))
    if use_captions and not captions:
        warnings.append(
            "No captions were listed for this video; the captions "
            "option will fall back to local audio transcription.")
    # Speech is roughly 700-900 chars/minute and paragraphs merge to
    # about 420-900 chars, so ~1 paragraph per minute is a fair guess.
    estimated_paragraphs = max(1, round(total_duration / 60)) \
        if total_duration else 0
    transcription = estimate_transcription_minutes(
        total_duration, engine, transcription_model) \
        if total_duration and not use_captions else {
            "minutes_low": 0, "minutes_likely": 0, "minutes_high": 0}
    translation = estimate_time(estimated_paragraphs, model, workers)
    model_info = TRANSCRIPTION_MODELS.get(transcription_model, {})
    return {
        "ok": bool(videos), "warnings": warnings,
        "kind": (metadata or {}).get("kind", "video"),
        "title": (metadata or {}).get("title", ""),
        "video_count": len(videos),
        "videos": [{
            "id": v.get("id"), "title": v.get("title"),
            "channel": v.get("channel"),
            "upload_date": v.get("upload_date"),
            "duration": v.get("duration"),
            "duration_label": format_duration(v.get("duration")),
            "chapters": len(v.get("chapters") or []),
            "url": v.get("url"),
        } for v in videos],
        "total_duration": total_duration or None,
        "duration_label": format_duration(total_duration or None),
        "chapter_count": chapter_count,
        "caption_languages": captions,
        "estimated_paragraphs": estimated_paragraphs,
        "estimated_units": estimated_paragraphs,
        "transcription": {
            **transcription, "engine": engine or "not installed",
            "model": transcription_model,
            "model_label": model_info.get("label", transcription_model),
            "first_download_mb": model_info.get("size_mb"),
            "use_captions": bool(use_captions),
        },
        "translation": translation,
        "total_minutes_low": round(
            transcription["minutes_low"] + translation["minutes_low"], 1),
        "total_minutes_likely": round(
            transcription["minutes_likely"]
            + translation["minutes_likely"], 1),
        "total_minutes_high": round(
            transcription["minutes_high"] + translation["minutes_high"], 1),
        "setup": status,
        "sample_recommendation": {
            "minutes": sample_minutes,
            "reason": (f"Process the first {sample_minutes} minutes "
                       "first (Sample mode), check transcript/"
                       "translation quality, then Resume for the rest; "
                       "finished work is reused."),
        },
        "assumptions": [
            "Metadata only: no audio downloaded, nothing transcribed.",
            "Paragraphs estimated at ~1 per minute of speech.",
            "Transcription time is a local-engine heuristic range; "
            "first use also downloads the transcription model once.",
            "Translation time uses the same model/worker heuristic as "
            "PDF/webpage pre-checks; images/book build excluded.",
        ],
    }
