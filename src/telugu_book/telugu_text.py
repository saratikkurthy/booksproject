"""Plain Telugu scanned-PDF -> text conversion helpers.

This is deliberately NOT the verse/translation book mode: a scanned
Telugu PDF is OCR'd page by page (Tesseract ``tel``) and rebuilt as
one searchable PDF that looks like the original scan, plus plain TXT
as a small secondary download.  Page order is preserved,
headings/paragraphs are kept as far as OCR layout allows, and
unreadable pages are marked honestly in place.  No translation,
pratipadartha, introduction or generated images.

Outputs: a Fresh typed PDF (newly typeset clean white book pages,
no scan image, same page count, clickable index) as the primary
download, plus a searchable PDF that looks
like the original scan (page images re-encoded compressed, usually
smaller than the source) with an invisible OCR text layer, and TXT.
"""
from __future__ import annotations

import re
from pathlib import Path

UNREADABLE_PAGE = "[ఈ పేజీ చదవలేకపోయాము / page not readable in source]"
_TELUGU_RE = re.compile(r"[\u0c00-\u0c7f]")
_HEADING_WORDS = (
    "అధ్యాయం", "అధ్యాయము", "భాగం", "భాగము", "ప్రకరణం", "సర్గ",
    "కాండ", "పర్వం", "ఉపోద్ఘాతం", "పీఠిక", "ముందుమాట", "విషయసూచిక",
    "విషయ సూచిక", "అనుబంధం", "chapter", "part",
)


def telugu_letter_count(text: str) -> int:
    return len(_TELUGU_RE.findall(text or ""))


_SCRIPT_RES = {
    "telugu": _TELUGU_RE,
    "telugu-english": re.compile(r"[\u0c00-\u0c7fA-Za-z]"),
    "english": re.compile(r"[A-Za-z]"),
    "hindi": re.compile(r"[\u0900-\u097f]"),
    "sanskrit": re.compile(r"[\u0900-\u097f]"),
}


def script_letter_count(text: str, language: str = "telugu") -> int:
    """Letters in the OCR language's script (readability gate)."""
    lang = (language or "telugu").strip().lower()
    if lang == "auto":
        return sum(len(p.findall(text or ""))
                   for p in {_SCRIPT_RES[k] for k in
                             ("telugu", "hindi", "english")})
    pattern = _SCRIPT_RES.get(lang, _TELUGU_RE)
    return len(pattern.findall(text or ""))


def clean_ocr_text(text: str) -> str:
    """Deterministic cleanup only: no rewriting, no invented words."""
    text = (text or "").replace("\ufffd", "").replace("\x00", "")
    text = "".join(
        ch if ch in "\n\t" or ord(ch) >= 32 else " " for ch in text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(line)
    # Collapse 3+ blank lines to one paragraph break.
    out: list[str] = []
    blank = 0
    for line in lines:
        if line:
            blank = 0
            out.append(line)
        else:
            blank += 1
            if blank == 1 and out:
                out.append("")
    while out and not out[-1]:
        out.pop()
    return "\n".join(out).strip()


def _is_heading(line: str) -> bool:
    text = line.strip()
    if not text or len(text) > 70 or len(text.split()) > 9:
        return False
    low = text.lower()
    if any(word in low for word in _HEADING_WORDS):
        return True
    # Short line, no sentence-ending punctuation, mostly Telugu/letters:
    # a printed heading or title line rather than body prose.
    if text[-1] in ".,;:!?":
        return False
    letters = len(re.findall(r"[^\W\d_]", text, re.UNICODE))
    return letters >= 3 and len(text) <= 45


def split_blocks(page_text: str, language: str = "telugu") -> list[dict]:
    """OCR page text -> [{kind: heading|paragraph|unreadable, text}].

    Blank lines separate paragraphs.  Wrapped prose lines are joined;
    a block of uniformly short lines (verse/poetry/list) keeps its
    line breaks.  A short first line of a block is kept as a heading.
    """
    text = clean_ocr_text(page_text)
    if not text or script_letter_count(text, language) < 3:
        return [{"kind": "unreadable", "text": UNREADABLE_PAGE}]
    blocks: list[dict] = []
    for chunk in re.split(r"\n\s*\n", text):
        lines = [line.strip() for line in chunk.splitlines() if line.strip()]
        if not lines:
            continue
        # Heading line(s) at the top of a block.
        while len(lines) > 1 and _is_heading(lines[0]):
            blocks.append({"kind": "heading", "text": lines.pop(0)})
        if not lines:
            continue
        if len(lines) == 1 and _is_heading(lines[0]):
            blocks.append({"kind": "heading", "text": lines[0]})
            continue
        if all(len(line) <= 48 for line in lines) and len(lines) > 1:
            # Verse / list / dialogue: preserve printed line breaks.
            blocks.append({"kind": "paragraph", "text": "\n".join(lines)})
        else:
            joined = " ".join(lines)
            joined = re.sub(r"\s+", " ", joined).strip()
            blocks.append({"kind": "paragraph", "text": joined})
    return blocks or [{"kind": "unreadable", "text": UNREADABLE_PAGE}]


def plain_text(pages: list[tuple[int, str]],
               language: str = "telugu") -> str:
    """TXT download: page markers + blocks in source page order."""
    parts = []
    for page_no, text in pages:
        blocks = split_blocks(text, language)
        body = "\n\n".join(block["text"] for block in blocks)
        parts.append(f"--- page {page_no} ---\n{body}")
    return "\n\n".join(parts) + "\n"


def build_text_docx(pages: list[tuple[int, str]], output_path: Path,
                    title: str, subtitle: str = "",
                    source_note: str = "",
                    telugu_font: str = "Noto Serif Telugu",
                    language: str = "telugu") -> Path:
    """A4 DOCX with selectable Telugu text, one source page per page.

    DOCX-first (then LibreOffice -> PDF) so Telugu conjunct shaping is
    correct and the PDF text is selectable/searchable.
    """
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    from .docx_book import _add_field, _set_run, telugu_number

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)  # A4
    section.top_margin = section.bottom_margin = Cm(1.9)
    section.left_margin = section.right_margin = Cm(1.8)
    normal = doc.styles["Normal"]
    normal.font.name = telugu_font
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.55
    normal.paragraph_format.space_after = Pt(8)
    for style_name, size in (("Heading 1", 16), ("Heading 2", 13)):
        style = doc.styles[style_name]
        style.font.name = telugu_font
        style.font.size = Pt(size)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.keep_with_next = True
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_field(footer_p, "PAGE", "1")

    def para(text="", size=12, bold=False, italic=False, align=None,
             space_before=None, space_after=8, color=None):
        p = doc.add_paragraph()
        if align is not None:
            p.alignment = align
        if space_before is not None:
            p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.55
        if text:
            _set_run(p.add_run(text), telugu_font, size, bold, italic,
                     color=color)
        return p

    # Title block on the first page (no separate cover/introduction:
    # this is a faithful text conversion, not a generated book).
    para(title, size=20, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
         space_before=18, space_after=8, color="16265C")
    if subtitle:
        para(subtitle, size=13, align=WD_ALIGN_PARAGRAPH.CENTER,
             space_after=8)
    para("స్కాన్ చేసిన తెలుగు PDF నుండి OCR ద్వారా తయారైన పాఠ్యం "
         "(text PDF). OCR తప్పులు ఉండవచ్చు; మూలంతో సరిచూడండి.",
         size=10.5, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER,
         space_after=6)
    if source_note:
        para(source_note, size=11, align=WD_ALIGN_PARAGRAPH.CENTER,
             space_after=12)

    for index, (page_no, text) in enumerate(pages):
        heading = doc.add_heading(level=2)
        if index > 0:
            heading.paragraph_format.page_break_before = True
        heading.paragraph_format.space_before = Pt(6)
        heading.paragraph_format.space_after = Pt(10)
        _set_run(heading.add_run(f"పేజీ {telugu_number(page_no)}"),
                 telugu_font, 13, bold=True, color="6B3410")
        for block in split_blocks(text, language):
            if block["kind"] == "heading":
                h = doc.add_heading(level=1)
                _set_run(h.add_run(block["text"]), telugu_font, 16,
                         bold=True, color="16265C")
            elif block["kind"] == "unreadable":
                para(block["text"], italic=True, color="B3261E")
            else:
                for line in block["text"].splitlines():
                    p = para(line, size=12, space_after=4)
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                para("", size=6, space_after=4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


# Quality presets for the searchable (same-look) PDF: page images are
# re-encoded as JPEG at these DPI/quality settings.  Balanced aims to
# be smaller than the source scan while staying readable; if a build
# still is not smaller than its target, progressively stronger
# compression is tried automatically (see _attempt_sequence).
SEARCHABLE_QUALITY_PRESETS = {
    "smaller": {"dpi": 150, "jpeg_quality": 55},
    "balanced": {"dpi": 200, "jpeg_quality": 72},
    "best": {"dpi": 300, "jpeg_quality": 85},
}


def _attempt_sequence(quality: str) -> list[tuple[int, int]]:
    """(dpi, jpeg_quality) attempts, strongest last.

    "best" never degrades below its preset (the user asked for best
    quality even if larger); balanced/smaller step down until the
    output beats the target size or the floor is reached.
    """
    preset = SEARCHABLE_QUALITY_PRESETS.get(
        quality, SEARCHABLE_QUALITY_PRESETS["balanced"])
    first = (preset["dpi"], preset["jpeg_quality"])
    if quality == "best":
        return [first]
    steps = [(200, 72), (170, 62), (150, 55), (130, 48), (110, 42)]
    return [first] + [step for step in steps
                       if step[0] < first[0]
                       or (step[0] == first[0] and step[1] < first[1])]


def _fallback_lines(text: str, width: float, height: float) -> list[dict]:
    """Line boxes estimated from plain text (no OCR boxes available).

    Lines are spread evenly over the page and later scaled to fit the
    text width, so they never overlap or overflow -- the old overlay
    restarted at the top on overflow and wrapped at a fixed character
    count, which scrambled copy/paste order.
    """
    raw = [line.strip() for line in clean_ocr_text(text).splitlines()
           if line.strip()]
    if not raw or len(re.findall(r"[^\W\d_]", text, re.UNICODE)) < 3:
        return []
    margin_x, top, bottom = width * 0.08, height * 0.06, height * 0.94
    slot = (bottom - top) / max(1, len(raw))
    line_h = min(16.0, max(7.0, slot * 0.8))
    return [{"text": line, "x": margin_x, "y": top + i * slot,
             "w": width - 2 * margin_x, "h": line_h}
            for i, line in enumerate(raw)]


def _lines_match_text(lines: list[dict], text: str) -> bool:
    """True when OCR-box lines still represent the (possibly edited)
    page text; otherwise the caller falls back to estimated lines so
    copied text matches the reviewed text."""
    if not lines:
        return False
    box_words = set(" ".join(l["text"] for l in lines).split())
    text_words = set(clean_ocr_text(text).split())
    if not text_words:
        return False
    return len(box_words & text_words) / len(text_words) >= 0.6


def _is_near_grayscale(image) -> bool:
    """True for black-text-on-paper scans (safe to store as gray JPEG,
    much smaller); colour pages keep colour."""
    small = image.convert("RGB").resize((64, 64))
    pixels = list(small.getdata())
    saturated = sum(1 for r, g, b in pixels
                    if max(r, g, b) - min(r, g, b) > 28)
    return saturated / max(1, len(pixels)) < 0.02


def build_searchable_pdf(input_pdf: Path, pages: list[dict],
                         output_path: Path, quality: str = "balanced",
                         target_bytes: int | None = None,
                         log=None, cleanup: str = "none",
                         crop_margins: bool = False,
                         deskew: bool = True, progress=None) -> dict:
    """Same-look searchable PDF: compressed page images + invisible
    line-positioned Telugu text.

    ``pages`` is [{page_no, text, lines}] where lines are OCR line
    boxes in PDF points ({text,x,y,w,h}); pages without usable lines
    get estimated non-overlapping lines.  Each line is inserted as a
    single string scaled to its printed width, so extraction/copy
    returns the lines in reading order (verified against PyMuPDF
    get_text and pdftotext).  Returns build stats.
    """
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is not available for the searchable PDF") from exc
    import io

    from PIL import Image

    font_path = (Path(__file__).parent / "fonts"
                 / "NotoSerifTelugu-Regular.ttf")
    if not font_path.exists():
        raise RuntimeError("Bundled Telugu font not found for searchable PDF")
    font = fitz.Font(fontfile=str(font_path))
    quality = (quality or "balanced").strip().lower()
    if quality not in SEARCHABLE_QUALITY_PRESETS:
        quality = "balanced"

    def build(dpi: int, jpeg_quality: int) -> tuple[bytes, int]:
        zoom = dpi / 72.0
        gray_pages = 0
        with fitz.open(input_pdf) as src:
            doc = fitz.open()
            try:
                for entry_index, entry in enumerate(pages, 1):
                    if progress:
                        # Heartbeat + Stop: rendering/compressing 713
                        # pages (possibly several size attempts) must
                        # never look stuck with no log line.
                        progress(entry_index, len(pages))
                    page_no = int(entry["page_no"])
                    if page_no < 1 or page_no > src.page_count:
                        continue
                    src_page = src[page_no - 1]
                    rect = src_page.rect
                    pix = src_page.get_pixmap(
                        matrix=fitz.Matrix(zoom, zoom), alpha=False)
                    image = Image.frombytes(
                        "RGB", (pix.width, pix.height), pix.samples)
                    # Optional cleanup changes the look only when the
                    # user selected it; default preserves same look.
                    try:
                        from .scanned_features import cleanup_page_image
                        if cleanup != "none" or crop_margins:
                            image = cleanup_page_image(
                                image, enhance=cleanup == "enhance",
                                binarize=cleanup == "bw",
                                crop=crop_margins, deskew=False)
                            image = image.resize(
                                (pix.width, pix.height))
                    except Exception:
                        if cleanup == "bw":
                            image = image.convert("L").point(
                                lambda v: 255 if v > 180 else 0).convert("RGB")
                        elif cleanup == "enhance":
                            from PIL import ImageEnhance, ImageOps
                            image = ImageEnhance.Contrast(
                                ImageOps.autocontrast(image)).enhance(1.25)
                    if _is_near_grayscale(image):
                        image = image.convert("L")
                        gray_pages += 1
                    buf = io.BytesIO()
                    image.save(buf, format="JPEG",
                               quality=jpeg_quality, optimize=True,
                               progressive=True)
                    page = doc.new_page(width=rect.width,
                                        height=rect.height)
                    page.insert_image(rect, stream=buf.getvalue())
                    text = entry.get("text") or ""
                    lines = entry.get("lines") or []
                    if not _lines_match_text(lines, text):
                        lines = _fallback_lines(text, rect.width,
                                                rect.height)
                    for line in lines:
                        line_text = clean_ocr_text(line["text"])
                        if not line_text:
                            continue
                        x = max(0.0, min(float(line["x"]), rect.width - 4))
                        y = max(0.0, min(float(line["y"]),
                                         rect.height - 4))
                        w = max(8.0, min(float(line["w"]),
                                         rect.width - x))
                        h = max(5.0, min(float(line["h"]),
                                         rect.height - y))
                        fontsize = max(5.0, h * 0.92)
                        text_len = font.text_length(line_text,
                                                    fontsize=fontsize)
                        scale_x = w / text_len if text_len > 0 else 1.0
                        page.insert_text(
                            (x, y + h * 0.85), line_text,
                            fontsize=fontsize,
                            fontname="NotoSerifTelugu",
                            fontfile=str(font_path), render_mode=3,
                            morph=(fitz.Point(x, y),
                                   fitz.Matrix(scale_x, 0, 0, 1, 0, 0)))
                try:
                    doc.subset_fonts()
                except Exception:
                    pass
                data = doc.tobytes(garbage=4, deflate=True,
                                   use_objstms=1)
            finally:
                doc.close()
        return data, gray_pages

    attempts = _attempt_sequence(quality)
    data, gray_pages, used = b"", 0, attempts[0]
    for index, (dpi, jpeg_quality) in enumerate(attempts):
        if log:
            log(f"Working: searchable Text PDF attempt {index + 1}/"
                f"{len(attempts)}: {len(pages)} page(s) at {dpi} DPI "
                "(no model call)")
        data, gray_pages = build(dpi, jpeg_quality)
        used = (dpi, jpeg_quality)
        if log:
            log(f"Searchable PDF attempt {index + 1}: {dpi} DPI, "
                f"JPEG quality {jpeg_quality} -> {len(data)} bytes"
                + (f" (target < {target_bytes})" if target_bytes else ""))
        if not target_bytes or len(data) < target_bytes:
            break
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.pdf")
    tmp.write_bytes(data)
    tmp.replace(output_path)
    return {"bytes": len(data), "dpi": used[0],
            "jpeg_quality": used[1], "quality": quality,
            "grayscale_pages": gray_pages,
            "pages": len(pages),
            "smaller_than_target": bool(
                target_bytes and len(data) < target_bytes)}


def build_searchable_overlay(input_pdf: Path,
                             pages: list[tuple[int, str]],
                             output_path: Path) -> Path:
    """Backward-compatible wrapper (plain page texts, no OCR boxes)."""
    build_searchable_pdf(
        input_pdf,
        [{"page_no": n, "text": t, "lines": []} for n, t in pages],
        output_path)
    return output_path


# --- Fresh typed PDF -------------------------------------------------
# Clean white typed pages (no scanned dots/lines/shadows/texture),
# same page count/size, clickable outline/index and footer nav.
# Renderer v4 balances the verdicts on v1-v3: text blocks keep
# their original page/block locations, alignment and hierarchy
# (headings, paragraphs, verse, columns, page numbers) but are
# re-typeset cleanly inside those blocks with uniform font/leading;
# illustrations, diagrams and tables are detected as non-text
# regions, background-cleaned, and placed at their original
# location/size.  v3 re-typeset from scratch and lost the original
# layout and every image; v1/v2 kept scan positions so literally
# that they still looked scanned.

# v27 (.44): exact page count + running-title strip + density.
# Chandrika full book rendered 482pp for 481 source, body at
# half density, title repeated in body on ~100 pages: one
# overflowing page shrank EVERY page globally (scale .58) and
# the mismatch was silently accepted; header-drop needed OCR
# boxes, so text-fallback pages kept the printed running title
# merged into the first paragraph/heading.  Per-page fit in
# typed_docx, fuzzy running-title strip here.  Voting v12
# re-OCRs voting jobs on Resume (body OCR improvement).
# v26 (.43): completeness guard -- a body page rendering much
# less than its checkpoint OCR (fragment pages where some lines
# survived but chart/table lines were garbage-gated or suppressed
# inside a table crop) gets its missing best-OCR lines restored
# in order, deduped against rendered lines; front matter strict,
# handwritten untouched; running header uses the script title
# from cover/front matter when the job title is a filename slug.
# Render-only: Resume reuses checkpoints, no re-OCR, voting
# fingerprint unchanged.  Stale <26 hidden.
# v25 (.42): never blank a readable page -- chart/table body
# pages keep best OCR, marker only truly garbage/empty; log
# unclear count/pages.  Resume reuses checkpoints (render fix),
# re-OCRs only pages whose checkpoint itself is unreadable.
# v24 (.41): short-page dedupe + split-word joins + heading line.
# v23 (.40): whole-page duplicate-version dedupe at render
# (garbage reading + cleaner reading of same page -> best single
# version, private-use/garbage glyphs stripped).
# v22 (.39): cover front lines not truncated (author[:6] cut
# గ్రంథకర్తృణా); v21 (.38): visual-split/double-colon repairs;
# v20 (.37): joined-variant repairs applied to ALL printed
# text (cover/front/contents/title/chapters) at render.
# v19 (.36): remaining OCR word repairs + render-time dictionary
# defence in typed_docx. v18 (.35): contents split number-driven --
# .34 still merged entries 16-48 because the checkpoint paragraph
# did not end in a digit, so the per-line split never fired.
# Force rebuild whenever page text splits into >=6 numbered
# entries, and split again in typed_docx as a last defence.
# Stale <19 hidden.
TYPED_RENDERER_VERSION = 27

_COVER_PUBLICATION_RE = re.compile(
    r"(సర్వస్వామ్య|సంకలితమ్|copyright|all rights|ఫోన్|phone|"
    r"వెల\s*:|price|ముద్రణ\s*:|ప్రతులు\s*:|సంవత్సర.*\d{4})",
    re.I)


def cover_front_lines(lines):
    """Cover author/front lines, never truncated (.39).

    .38 capped the cover at author[:6], cutting item 2's
    continuation గ్రంథకర్తృణా (present on page 2).  Keep every
    front line up to the place line; stop only at publication
    matter (date/copyright/phone/price/printer), which belongs
    on the title page, not the benchmark cover.  Long lines wrap
    in the DOCX paragraph instead of being cut."""
    out = []
    for line in lines or []:
        line = (line or "").strip()
        if not line:
            continue
        if out and _COVER_PUBLICATION_RE.search(line):
            break
        out.append(line)
    return out


def cover_front_size(count):
    """Author-line size shrinking with count so all cover front
    lines fit one page instead of truncating the list."""
    if count <= 8:
        return 11.5
    if count <= 12:
        return 10.5
    if count <= 16:
        return 9.5
    return 8.5



_OCR_REPAIRS = [
 ("స్తార్తాను","స్మార్తాపర"),("స్తార్తా","స్మార్తా"),("స్మార్తాను","స్మార్తాపర"),
 ("సవావ్యాఖ్యాన","సవ్యాఖ్యాన"),("సవ్యాఖ్యాన","సవ్యాఖ్యాన"),
 ("ప్రాయశ్లైత్త","ప్రాయశ్చిత్త"),("ప్రాయశ్చిత్త","ప్రాయశ్చిత్త"),
 ("ప్రాయశి్చత","ప్రాయశ్చిత్త"),("పా్రయశి్చత","ప్రాయశ్చిత్త"),
 ("మృతస్మ","మృతస్య"),("మృతస్క","మృతస్య"),("పురుషస","పురుషస్య"),
 ("సంపన్నగర్","సంపత్నగర్"),("సంపన్నగర","సంపత్నగర"),
 ("గురుభ్యోనమః","గురుభ్యో నమః"),("గురవేనమః","గురవే నమః"),
 ("సుసం(గ్రధితా","సుసంగ్రథితా"),("సుసంగ్రధితా","సుసంగ్రథితా"),
 ("విషయసూచిక","విషయసూచిక"),("దానమ్.ా","దానమ్"),
]
def repair_telugu_ocr(text, source_kind="printed"):
    if source_kind in ("handwritten", "mixed"):
        # Handwriting (.31): never dictionary-repair into invented
        # words; only normalise whitespace, keep [unclear: ...].
        return "\n".join(re.sub(r"[ \t]{2,}", " ", l).strip()
                          for l in (text or "").splitlines()).strip()
    out=text or ""
    for a,b in _OCR_REPAIRS: out=out.replace(a,b)
    try:
        from .ocr_voting import repair_dictionary_words
        out, _ = repair_dictionary_words(out)
    except Exception:
        pass
    out=re.sub(r"[._]{3,}"," ",out)
    out=re.sub(r"\s+([,.;:!?])",r"\1",out)
    return re.sub(r"[ \t]{2,}"," ",out).strip()
def _unclear_marker(page_no):
    return {"kind": "unreadable",
            "text": "[OCR unclear on this page — see the "
                    f"searchable scan PDF, page {page_no}]",
            "level": 1, "col": 0, "size": 12}


def _script_letters(text: str) -> int:
    return len(re.findall(r"[\u0c00-\u0c7f\u0900-\u097fA-Za-z]",
                          text or ""))


def _is_truly_garbage(text: str) -> bool:
    """Renderer v25 (.42): marker only for truly garbage/empty.

    Jathaka full book: 89/165 body pages blanked with [OCR unclear]
    although the checkpoint OCR was readable -- astrology
    chart/table pages carry many numbers, single-letter cells and
    grid symbols, so garbage_token_ratio > 0.45 (block) and > 0.6
    (every line) discarded the whole page.  A page with substantial
    real script letters is readable however many chart numbers it
    contains; only near-empty or foreign-glyph junk is garbage.
    """
    stripped = (text or "").strip()
    if not stripped or stripped == UNREADABLE_PAGE \
            or "OCR unclear" in stripped:
        return True
    script = _script_letters(stripped)
    if script < 20:
        return True
    foreign = len(re.findall(
        r"[\u0370-\u03ff\u0400-\u04ff\u3040-\u30ff"
        r"\u4e00-\u9fff\ue000-\uf8ff\ufffd]", stripped))
    return foreign > script


def _best_ocr_chunks(text: str) -> list[str]:
    """Best-OCR fallback chunks for a readable chart/table page.

    Keeps lines with real script or table numbers, drops pure
    junk-glyph tokens, never returns [] for a non-garbage page.
    """
    if _is_truly_garbage(text):
        return []
    chunks = []
    for raw in (text or "").splitlines() or [text or ""]:
        line = raw.strip()
        if not line:
            continue
        pieces = (_split_long_typed_line(line)
                  if len(line) > 120 else [line])
        for piece in pieces:
            tokens = [t for t in piece.split()
                      if _script_letters(t) or any(
                          ch.isdigit() for ch in t)]
            kept = " ".join(tokens).strip()
            if kept and (_script_letters(kept) >= 2
                         or sum(ch.isdigit() for ch in kept) >= 3):
                chunks.append(kept)
    if not chunks:  # one merged blob: keep it whole, cleaned
        tokens = [t for t in (text or "").split()
                  if _script_letters(t)
                  or any(ch.isdigit() for ch in t)]
        blob = " ".join(tokens).strip()
        if blob:
            chunks = _split_long_typed_line(blob) or [blob]
    return chunks


def _is_readable_line(line: str, strict: bool = False) -> bool:
    """A line worth typing: real script letters, not mostly junk.

    Renderer v13: readable lines are always kept; the unclear
    marker is only for a truly empty/garbage page.  (.27 replaced
    page 4's merged publication line -- ప్రాప్తి స్థానము / ఫోన్ /
    వెల / ప్రింటర్స్ -- with a marker and lost the details.)
    """
    stripped = (line or "").strip()
    if not stripped or "OCR unclear" in stripped \
            or stripped == UNREADABLE_PAGE:
        return False
    script = len(re.findall(
        r"[\u0c00-\u0c7f\u0900-\u097fA-Za-z]", stripped))
    if script < 2:
        return False
    from .prose_text import source_text_quality
    lang = "telugu" if _TELUGU_RE.search(stripped) else (
        "hindi" if re.search(r"[\u0900-\u097f]", stripped)
        else "english")
    quality = source_text_quality(stripped, lang)
    if strict:  # front matter (.39 cover): old threshold
        return quality["garbage_token_ratio"] <= 0.6
    # v25: chart/table body lines (numbers + short cells) are
    # readable with substantial script even at high garbage ratio.
    return (quality["garbage_token_ratio"] <= 0.6
            or (script >= 10
                and quality["garbage_token_ratio"] <= 0.9))


def _split_long_typed_line(line: str, max_chars: int = 84) -> list[str]:
    """Split a merged OCR line into readable typed lines.

    Surya sometimes merges a whole front-matter page into one long
    line.  Split at sentence ends and before ``label:`` fields
    (ముద్రణ: / ఫోన్: / వెల: ...), then wrap -- keeping every word
    instead of replacing the line with an unclear marker.
    """
    text = re.sub(r"\s+", " ", line or "").strip()
    if not text:
        return []
    parts = []
    for sentence in re.split(r"(?<=[।॥.;])\s+", text):
        # New line before a short label ending in ':' (not at start).
        parts.extend(re.split(
            r"\s+(?=[^\s:]{2,24}:(?:\s|$))", sentence))
    chunks = []
    for part in parts:
        part = part.strip()
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            if cut < max_chars * 0.4:
                cut = max_chars
            chunks.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            chunks.append(part)
    return chunks


def _readable_chunks(text: str) -> list[str]:
    """Readable lines/chunks of a block; garbage lines dropped."""
    chunks = []
    for raw in (text or "").splitlines() or [text or ""]:
        line = raw.strip()
        if not line:
            continue
        pieces = (_split_long_typed_line(line)
                  if len(line) > 120 else [line])
        chunks.extend(piece for piece in pieces
                      if _is_readable_line(piece))
    return chunks


def _block_has_readable(block: dict) -> bool:
    if block.get("kind") == "unreadable":
        return False
    text_b = block.get("text") or "\n".join(block.get("lines") or [])
    if "OCR unclear" in text_b or UNREADABLE_PAGE in text_b \
            or "page not readable in source" in text_b:
        return False
    if len(re.findall(r"[\u0c00-\u0c7f\u0900-\u097fA-Za-z]",
                      text_b)) >= 10:
        return True
    return bool(_readable_chunks(text_b))


def _completeness_count(text: str) -> int:
    """Script letters + digits: chart cells/numbers are content."""
    return _script_letters(text) + len(
        re.findall(r"\d", text or ""))


def _norm_for_dedupe(text: str) -> str:
    return "".join(
        ch.lower() for ch in (text or "")
        if ch.isalnum()
        or "\u0c00" <= ch <= "\u0c7f"
        or "\u0900" <= ch <= "\u097f")


def _block_text(block: dict) -> str:
    return block.get("text") or "\n".join(block.get("lines") or [])


# Completeness guard thresholds (renderer v26, .43).  A body page
# whose rendered script+digit count is under ~55% of its deduped
# checkpoint OCR, with a real absolute shortfall, is a fragment
# page (Jathaka pp.15/44/65/92... rendered 2-4 lines, rest blank,
# while normal body pages are 900-1700 chars).  The absolute
# floors keep genuinely short pages (chapter ends, captions)
# untouched: their checkpoint is short too, so the ratio holds.
# .44: Sarat -- every page only few content.  Audit vs the Muse
# benchmark: median body chars/page was 96% of benchmark (text
# mostly present, rendered tiny/merged), but worst pages were
# 8-48% (truly truncated) and the old 55% guard let pages missing
# up to 45% of checkpoint text pass.  Restore below 85%.
_COMPLETENESS_RATIO = 0.85
_COMPLETENESS_MIN_CHECKPOINT = 120
_COMPLETENESS_MIN_MISSING = 40


def _completeness_restore(blocks, checkpoint_text, page_no,
                          is_contents=False,
                          source_kind="printed",
                          page_height=842.0,
                          exclude_texts=()):
    """Restore missing best-OCR lines on a fragment body page.

    Returns (blocks, restored_line_count, rendered_count,
    checkpoint_count).  Render-only (.43): the checkpoint text is
    the already-stored OCR (deduped here so a duplicate-version
    page cannot restore its garbage twin); no re-OCR, no voting
    fingerprint change.  Front matter (pages 1-4, contents) keeps
    strict behaviour -- Chandrika cover/contents must not regain
    gated junk -- and handwritten/mixed is untouched.  Restored
    lines keep checkpoint order, junk-glyph tokens are stripped
    by _best_ocr_chunks (numbers/chart cells kept), and any line
    already rendered (exact, substring of a merged paragraph, or
    near-identical token set) is skipped so nothing doubles.
    """
    rendered_text = "\n".join(
        _block_text(b) for b in blocks
        if b.get("kind") != "unreadable"
        and "OCR unclear" not in _block_text(b))
    rendered_count = _completeness_count(rendered_text)
    if source_kind in ("handwritten", "mixed") \
            or is_contents or int(page_no or 0) <= 4:
        return blocks, 0, rendered_count, rendered_count
    checkpoint = checkpoint_text or ""
    try:
        # Whole-page duplicate-version dedupe only (.40 garbage
        # twin + cleaner twin): full line dedupe fuzzy-removes
        # legitimately similar chart lines (one per lagna), which
        # is exactly the content this guard must restore.
        from .vision_ocr import dedupe_whole_page_versions
        _deduped, _removed = dedupe_whole_page_versions(
            checkpoint)
        # .44: repetitive mantra/chart pages look like duplicate
        # versions to the deduper and were halved.  Only accept
        # the collapse when the dropped half carried garbage
        # glyphs (true .40 duplicate) or little was removed.
        if _removed and _completeness_count(_deduped) \
                < 0.75 * _completeness_count(checkpoint) \
                and not re.search(
                    r"[\ue000-\uf8ff\ufffd\u0370-\u04ff]",
                    checkpoint):
            pass  # keep full checkpoint, no truncation
        else:
            checkpoint = _deduped
    except Exception:
        pass
    checkpoint_count = _completeness_count(checkpoint)
    if checkpoint_count < _COMPLETENESS_MIN_CHECKPOINT \
            or rendered_count >= checkpoint_count \
            * _COMPLETENESS_RATIO \
            or checkpoint_count - rendered_count \
            < _COMPLETENESS_MIN_MISSING:
        return blocks, 0, rendered_count, checkpoint_count
    if _is_truly_garbage(checkpoint):
        return blocks, 0, rendered_count, checkpoint_count
    rendered_norm = _norm_for_dedupe(rendered_text)
    rendered_tokens = {
        _norm_for_dedupe(tok)
        for tok in rendered_text.split() if _norm_for_dedupe(tok)}
    excluded_norms = {
        _norm_for_dedupe(t) for t in exclude_texts if t}
    excluded_norms.discard("")
    checkpoint_norm = _norm_for_dedupe(checkpoint)
    # Existing blocks keep their relative order; each restored
    # line is inserted before the first existing block that sits
    # after it in the checkpoint (reading order preserved).
    def _position(text, start=0):
        norm = _norm_for_dedupe(text)
        for probe in (norm[:60], norm[:30]):
            if len(probe) >= 8:
                found = checkpoint_norm.find(probe, start)
                if found >= 0:
                    return found
        return None

    existing_positions = []
    for block in blocks:
        pos = _position(_block_text(block))
        if pos is None and block.get("bbox"):
            frac = (block["bbox"].get("y") or 0) \
                / max(1.0, page_height)
            pos = int(frac * max(1, len(checkpoint_norm)))
        existing_positions.append(pos)
    restored = []  # (checkpoint_pos, block)
    search_from = 0
    for chunk in _best_ocr_chunks(checkpoint):
        piece = chunk.strip()
        if _completeness_count(piece) < 3:
            continue
        norm = _norm_for_dedupe(piece)
        if not norm or norm in excluded_norms \
                or norm == str(page_no):
            continue
        if norm in rendered_norm:
            continue  # already typed (maybe inside a paragraph)
        tokens = [_norm_for_dedupe(t) for t in piece.split()
                  if _norm_for_dedupe(t)]
        if len(tokens) >= 4 and sum(
                t in rendered_tokens for t in tokens) \
                >= 0.97 * len(tokens):
            continue  # split/merged variant of rendered text
        pos = _position(piece, search_from)
        if pos is None:
            pos = _position(piece) or len(checkpoint_norm)
        else:
            search_from = pos + max(1, len(norm) // 2)
        frac = pos / max(1, len(checkpoint_norm))
        restored.append((pos, {
            "kind": "verse" if len(piece) <= 90
                    else "paragraph",
            "text": piece, "level": 1, "col": 0, "size": 12,
            "bbox": {"x": 48.0,
                     "y": round(frac * page_height, 1),
                     "w": 499.0, "h": 18.0,
                     "first_x": 48.0, "line_h": 18.0}}))
        # Mark restored text rendered so the same line cannot
        # restore twice; token set stays original-only so a
        # later similar chart line (next lagna) is not skipped
        # for sharing vocabulary with a restored line.
        rendered_norm += norm
    if not restored:
        return blocks, 0, rendered_count, checkpoint_count
    out = list(blocks)
    positions = list(existing_positions)
    for pos, block in restored:
        insert_at = len(out)
        for i, existing_pos in enumerate(positions):
            if existing_pos is not None and existing_pos > pos:
                insert_at = i
                break
        out.insert(insert_at, block)
        positions.insert(insert_at, pos)
    return out, len(restored), rendered_count, checkpoint_count


def clean_book_title(title):
    t=repair_telugu_ocr((title or "").replace("_"," "))
    t=re.sub(r"\b(Enhanced|enhanced|scan|scanned|copy|final|typed|text|pdf)\b\s*\d*"," ",t,flags=re.I)
    t=re.sub(r"\s+—\s*(Fresh typed edition|Text PDF only).*$","",t)
    t=t.replace("స్మార్తాపర అపర","స్మార్తాపర")
    t=re.sub(r"\s{2,}"," ",t).strip(" -—")
    return t
# Generic front-matter headings that are never the book title.
_FRONT_HEADINGS = {
    "అంకితము", "పీఠిక", "విషయసూచిక", "విషయ సూచిక", "ముందుమాట",
    "ప్రస్తావన", "ఉపోద్ఘాతం", "రచయిత", "గ్రంథకర్త", "ప్రచురణ",
    "contents", "index", "preface", "dedication", "introduction",
    "सूची", "विषयसूची", "भूमिका", "समर्पण",
}
_TITLE_LABEL_RE = re.compile(
    r"(రచయిత|గ్రంథకర్త|ప్రచురణ|ముద్రణ|ఫోన్|వెల|ప్రతులు|"
    r"సర్వస్వామ్య|copyright|publisher|printer|price|phone)",
    re.I)


def _is_filename_slug(title: str) -> bool:
    """True for a filename-derived job title, not a real title.

    'Jathaka-Narayaneeyamu-Telugu' / 'my_book_scan' are slugs;
    'Well-Being in India' (spaces) and any script title are real
    user-supplied titles and must never be rewritten (.43).
    """
    t = (title or "").strip()
    if not t or " " in t or "\t" in t:
        return False
    if _TELUGU_RE.search(t) or re.search(r"[\u0900-\u097f]", t):
        return False
    if "-" not in t and "_" not in t:
        return False
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", t):
        return False
    segments = [s for s in re.split(r"[-_]+", t) if s]
    return len(segments) >= 2 and any(
        any(ch.isalpha() for ch in s) for s in segments)


def _detect_script_title(front_pages) -> str:
    """Book title in its own script from cover/front matter.

    ``front_pages`` is [{page_no, text}] (or plain texts) for
    pages 1-4 only -- a body heading must never become the
    running header.  Early, short, few-word script lines win;
    invocation, dedication/preface/contents headings, author and
    publication labels, and prose lines are excluded.
    """
    best, best_score = "", None
    for entry in front_pages or []:
        if isinstance(entry, dict):
            page_no = int(entry.get("page_no") or 0)
            text = entry.get("text") or ""
        else:
            page_no, text = 1, str(entry or "")
        if page_no < 1 or page_no > 4:
            continue
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        for position, line in enumerate(lines[:15]):
            line = line.strip(" -–—|·•*#")
            script = len(re.findall(
                r"[\u0c00-\u0c7f\u0900-\u097f]", line))
            words = line.split()
            if script < 4 or len(line) > 60 or len(words) > 6:
                continue
            if line.lower() in _FRONT_HEADINGS \
                    or _TITLE_LABEL_RE.search(line) \
                    or _COVER_PUBLICATION_RE.search(line):
                continue
            if line.endswith((".", ",", ";")) and len(words) > 3:
                continue  # prose, not a title
            if re.search(r"\d{4}|\d+\s*[-/]\s*\d+", line):
                continue  # date / phone / price line
            score = 100 - (page_no - 1) * 18 - position * 4
            score += 12 if len(words) <= 3 else 6
            if 8 <= len(line) <= 45:
                score += 8
            if best_score is None or score > best_score:
                best, best_score = line, score
    return best


def running_header_title(title, front_pages=(),
                         source_kind="printed") -> str:
    """Fresh-typed running-header / metadata title (.43).

    A filename-slug job title ('Jathaka-Narayaneeyamu-Telugu')
    showed in English on every page while the cover title was
    జాతకనారాయణీయము.  When the job title is a slug and a script
    title is detected from cover/front matter, the header uses
    the script title; with no script title it at least
    de-slugifies (hyphens/underscores to spaces).  Real titles --
    script titles (Chandrika) or spaced Latin titles -- and
    handwritten/mixed jobs keep the existing cleaned title.
    """
    cleaned = repair_telugu_ocr(
        clean_book_title(title), source_kind)
    if source_kind in ("handwritten", "mixed") \
            or not _is_filename_slug(title):
        return cleaned
    script_title = _detect_script_title(front_pages)
    if script_title:
        return repair_telugu_ocr(
            clean_book_title(script_title), source_kind)
    return re.sub(r"\s{2,}", " ",
                  re.sub(r"[-_]+", " ", cleaned)).strip(" -—")



# --- Running-title strip (renderer v27, .44) ---------------------
# The printed running head (book title) is OCR'd into the body on
# text-fallback pages, which have no OCR boxes, so the bbox-based
# header drop never fired: Chandrika p.51 began "శ్రీ యజుర్వేదీయ
# స్మార్తా పర ౬ పర ప్రయోగ చంద్రికా యథాభాగతః ..." under a
# benchmark header already showing the title, and ~100 body pages
# carried a garbled title variant as first line/heading.  Strip a
# fuzzy title prefix from the first blocks of body pages only;
# front matter, contents and handwritten/mixed are untouched, and
# a title mentioned mid-sentence is never removed.

def _title_tokens(text):
    return [t for t in re.split(r"[^\w\u0c00-\u0c7f\u0900-\u097f]+",
                                (text or "").lower()) if t]


def _token_fuzzy(a, b):
    import difflib
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4 and (a in b or b in a):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.55


def _strip_title_prefix(text, title):
    """Remove a (possibly garbled, possibly doubled) running-title
    prefix from ``text``; return (new_text, stripped_bool)."""
    title_toks = _title_tokens(title)
    if not title_toks or not (text or "").strip():
        return text, False
    stripped_any = False
    for _ in range(3):  # p.37 carried the title twice in a row
        toks = (text or "").split()
        # Optional leading printed page number before the title.
        start = 1 if toks and re.fullmatch(
            r"[\d౦-౯०-९]{1,4}[.)]?", toks[0]) and len(toks) > 3 \
            else 0
        cand = [_title_tokens(t)[0] if _title_tokens(t) else ""
                for t in toks]
        if len(title_toks) == 1:
            # Single-word title: only an exact standalone first
            # token/line is a running head, never a sentence start
            # that merely begins with the book's name.
            if start == 0 and cand and cand[0] == title_toks[0] \
                    and (len(toks) == 1 or "\n" in text.split(
                        toks[0], 1)[-1][:2]):
                text = " ".join(toks[1:]).strip(" -–—|")
                stripped_any = True
                continue
            break
        # Match the concatenated title against a token prefix:
        # OCR splits/merges title words freely (స్మార్తా పర ౬ పర
        # for స్మార్తాపర, సెడ్డా ౬వర), so per-token matching
        # fails; concatenated fuzzy ratio does not.
        import difflib
        title_norm = "".join(title_toks)
        best_k, best_ratio = None, 0.0
        for k in range(start + 3, min(len(toks),
                                      start + len(title_toks) + 5) + 1):
            cand_norm = "".join(cand[start:k])
            if not (0.78 * len(title_norm) <= len(cand_norm)
                    <= 1.28 * len(title_norm)):
                continue
            ratio = difflib.SequenceMatcher(
                None, cand_norm, title_norm).ratio()
            if ratio > best_ratio + 0.03:
                best_k, best_ratio = k, ratio
        if best_k is None or best_ratio < 0.78:
            break
        last = best_k - 1
        text = " ".join(toks[last + 1:]).strip(" -–—|")
        stripped_any = True
        if not text:
            break
    return text, stripped_any


def strip_running_title_blocks(prepared, header_title,
                               clean_title="",
                               source_kind="printed"):
    """Strip repeated running title from body-page first blocks.

    Also strips a first line repeated verbatim on many body pages
    (running head even when the title is unknown).  Returns the
    number of pages stripped.  Printed only; pages 1-4 and
    contents pages keep their title lines."""
    if source_kind in ("handwritten", "mixed"):
        return 0
    titles = [t for t in (header_title, clean_title) if t]
    body = [pg for pg in prepared
            if int(pg.get("page_no") or 0) > 4
            and not pg.get("is_contents")]
    # Repeated first-line detection (generic running head).
    from collections import Counter
    first_norms = Counter()
    for pg in body:
        blocks = pg.get("blocks") or []
        if blocks:
            first = _block_text(blocks[0]).splitlines()
            if first:
                norm = _norm_for_dedupe(first[0])
                if len(norm) >= 8:
                    first_norms[norm] += 1
    repeat_threshold = max(5, int(len(body) * 0.08))
    repeated = {n for n, c in first_norms.items()
                if c >= repeat_threshold}
    stripped_pages = 0
    for pg in body:
        blocks = pg.get("blocks") or []
        changed = False
        # Only the first two blocks can carry the running head.
        for block in list(blocks[:2]):
            if block.get("kind") in ("contents", "unreadable"):
                continue
            lines = block.get("lines")
            if lines:
                new_lines, any_stripped = [], False
                for li, line in enumerate(lines):
                    if li == 0:
                        for title in titles:
                            line, did = _strip_title_prefix(
                                line, title)
                            any_stripped = any_stripped or did
                            if did:
                                break
                        if not any_stripped and _norm_for_dedupe(
                                line) in repeated:
                            line, any_stripped = "", True
                    if line.strip():
                        new_lines.append(line)
                if any_stripped:
                    changed = True
                    if new_lines:
                        block["lines"] = new_lines
                        block["text"] = "\n".join(new_lines)
                    else:
                        block["lines"] = []
                        block["text"] = ""
                continue
            text_b = block.get("text") or ""
            if not text_b.strip():
                continue
            first_line, _, rest = text_b.partition("\n")
            new_first, did = first_line, False
            for title in titles:
                new_first, did = _strip_title_prefix(
                    first_line, title)
                if did:
                    break
            if not did and _norm_for_dedupe(first_line) in repeated \
                    and len(_title_tokens(first_line)) <= 8:
                new_first, did = "", True
            if did:
                changed = True
                block["text"] = "\n".join(
                    x for x in (new_first, rest) if x.strip())
        if changed:
            pg["blocks"] = [b for b in blocks
                            if _block_text(b).strip()
                            or b.get("kind") == "unreadable"]
            stripped_pages += 1
    return stripped_pages


def _roman(n):
    vals=[(1000,"m"),(900,"cm"),(500,"d"),(400,"cd"),(100,"c"),(90,"xc"),(50,"l"),(40,"xl"),(10,"x"),(9,"ix"),(5,"v"),(4,"iv"),(1,"i")]
    s=""
    for v,r in vals:
        while n>=v: s+=r; n-=v
    return s

_CONTENTS_WORDS = ("విషయసూచిక", "విషయ సూచిక", "contents", "index",
                   "सूची", "विषयसूची", "विषय सूची")
_DIGITS = {"०": "0", "१": "1", "२": "2", "३": "3", "४": "4", "५": "5",
           "६": "6", "७": "7", "८": "8", "९": "9",
           "౦": "0", "౧": "1", "౨": "2", "౩": "3", "౪": "4", "౫": "5",
           "౬": "6", "౭": "7", "౮": "8", "౯": "9"}


def _ascii_digits(text: str) -> str:
    return "".join(_DIGITS.get(ch, ch) for ch in text or "")


def _line_font_key(text: str) -> str:
    if _TELUGU_RE.search(text or ""):
        return "telugu"
    if re.search(r"[\u0900-\u097f]", text or ""):
        return "devanagari"
    return "latin"


def _snap_size(size: float) -> float:
    return round(size * 2) / 2.0


def _wrap_words(words: list[str], width: float, measure) -> list[str]:
    """Greedy word wrap; measure(text) -> width in points."""
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and measure(trial) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines or [""]


def _detect_columns(lines: list[dict], page_width: float) -> bool:
    """True for a genuine two-column page.

    OCR coordinates are used only for this structural decision (and
    reading order / block grouping).  They never position typed
    text: renderer v4 typesets clean text at original block locations, so the scanned
    page's irregular margins, line positions and spacing cannot
    leak into the output.
    """
    if len(lines) < 8 or page_width < 380:
        return False
    spanning = [l for l in lines if l["w"] > page_width * 0.62]
    rest = [l for l in lines if l not in spanning]
    if len(rest) < 8:
        return False
    left = [l for l in rest if l["x"] + l["w"] / 2 < page_width * 0.48]
    right = [l for l in rest if l["x"] + l["w"] / 2 > page_width * 0.52]
    if len(left) < 3 or len(right) < 3:
        return False
    if min(len(left), len(right)) < len(rest) * 0.25:
        return False
    left_x = sorted(l["x"] for l in left)[len(left) // 2]
    right_x = sorted(l["x"] for l in right)[len(right) // 2]
    if right_x - left_x < page_width * 0.28:
        return False
    # Columns must overlap vertically (side by side), not merely be
    # a short line followed by an indented block lower down.
    overlap = (min(max(l["y"] + l["h"] for l in left),
                   max(l["y"] + l["h"] for l in right))
               - max(min(l["y"] for l in left),
                     min(l["y"] for l in right)))
    return overlap > 48.0


def _reading_order(lines: list[dict], page_width: float,
                   two_columns: bool) -> list[dict]:
    """Order OCR lines for reading; assign ``col`` (-1 spanning)."""
    for line in lines:
        line["col"] = -1
    if not two_columns:
        for line in lines:
            line["col"] = 0
        return sorted(lines, key=lambda l: (round(l["y"] / 4), l["x"]))
    spanning = []
    for line in lines:
        if line["w"] > page_width * 0.62:
            line["col"] = -1
            spanning.append(line)
        elif line["x"] + line["w"] / 2 < page_width / 2:
            line["col"] = 0
        else:
            line["col"] = 1
    spanning.sort(key=lambda l: l["y"])

    def band(line):
        return sum(1 for s in spanning
                   if s["y"] + s["h"] <= line["y"] + 2)

    def key(line):
        if line["col"] == -1:
            # A spanning heading comes before the columns below it,
            # after the columns above it.
            return (band(line), 0, 0, line["y"], line["x"])
        return (band(line), 1, line["col"], line["y"], line["x"])

    return sorted(lines, key=key)


_LIST_RE = re.compile(
    r"^\s*(?:[•·▪◦*\-–—]|\d{1,3}[.)]|[౦-౯]{1,3}[.)]|"
    r"[०-९]{1,3}[.)])\s+")


def _content_blocks(lines: list[dict], text: str, page_width: float,
                    is_contents: bool) -> tuple[list[dict], bool]:
    """OCR lines/text -> typeset blocks, ignoring OCR positions
    except for reading order, columns and paragraph grouping.

    Returns (blocks, two_columns).  Block kinds: heading,
    paragraph, verse, list, contents, unreadable.
    """
    if text.strip() == UNREADABLE_PAGE:
        return [{"kind": "unreadable", "text": UNREADABLE_PAGE,
                 "col": 0}], False
    if not lines:
        blocks = []
        for block in split_blocks(text):
            if block["kind"] == "heading":
                blocks.append({"kind": "heading", "text": block["text"],
                               "level": 1, "col": 0})
            elif block["kind"] == "unreadable":
                blocks.append({"kind": "unreadable",
                               "text": block["text"], "col": 0})
            elif "\n" in block["text"]:
                blocks.append({"kind": "verse",
                               "lines": block["text"].splitlines(),
                               "col": 0})
            else:
                blocks.append({"kind": "paragraph",
                               "text": block["text"], "col": 0})
        return blocks, False

    two_columns = _detect_columns(lines, page_width)
    ordered = _reading_order(lines, page_width, two_columns)
    heights = sorted(l["h"] for l in ordered)
    median_h = heights[len(heights) // 2] or 14.0
    col_left = {}
    for col in (0, 1):
        xs = [l["x"] for l in ordered if l["col"] == col]
        col_left[col] = min(xs) if xs else page_width * 0.1
    col_width = page_width * (0.40 if two_columns else 0.80)

    def is_heading(i, line):
        text_l = line["text"].strip()
        if len(text_l) > 90 or _LIST_RE.match(text_l):
            return False
        low = text_l.lower()
        words = text_l.split()
        # A heading word inside a body sentence is not a heading:
        # require a short line that starts with the heading word
        # (or a chapter pattern), with no sentence punctuation.
        if len(words) <= 6 and not re.search(r"[.,;:!?]\s*$", text_l) \
                and any(re.match(re.escape(word) + r"(?:\s|:|\d|$)",
                                 low)
                        for word in _HEADING_WORDS):
            return True
        # Tall OCR box alone is weak evidence (ragged scan boxes
        # vary): only a short line can be a heading this way.
        if line["h"] >= median_h * 1.45 and len(text_l) <= 55 \
                and len(words) <= 8 \
                and not re.search(r"[.,;:!?।॥]", text_l):
            return True
        # Isolated short line: clear space before/after, no sentence
        # punctuation.  Verse lines are not isolated (small gaps),
        # so they are not promoted to headings.
        if len(text_l) > 38 or len(words) > 5 \
                or re.search(r"[.,;:!?।॥]", text_l) \
                or line["w"] > col_width * 0.62:
            return False
        if re.fullmatch(r"[\d\s.\-–—]+", _ascii_digits(text_l)):
            return False
        prev = ordered[i - 1] if i else None
        nxt = ordered[i + 1] if i + 1 < len(ordered) else None
        gap_before = (line["y"] - (prev["y"] + prev["h"])
                      if prev and prev["col"] == line["col"]
                      else median_h)
        gap_after = (nxt["y"] - (line["y"] + line["h"])
                     if nxt and nxt["col"] == line["col"]
                     else median_h)
        return gap_before > median_h * 1.15 \
            and gap_after > median_h * 0.85

    blocks: list[dict] = []
    current: list[dict] = []

    def bbox_of(group):
        x = min(l["x"] for l in group)
        y = min(l["y"] for l in group)
        return {"x": x, "y": y,
                "w": max(l["x"] + l["w"] for l in group) - x,
                "h": max(l["y"] + l["h"] for l in group) - y,
                "first_x": group[0]["x"],
                "line_h": sorted(l["h"] for l in group)[
                    len(group) // 2]}

    def flush():
        if not current:
            return
        texts = [l["text"].strip() for l in current]
        col = current[0]["col"]
        widths = [l["w"] for l in current]
        verse = (
            len(texts) >= 2
            and sum(1 for w in widths if w < col_width * 0.82)
            >= len(widths) * 0.7
            and sum(len(t) for t in texts) / len(texts) <= 58
            and not is_contents)
        if verse:
            blocks.append({"kind": "verse", "lines": texts, "col": col,
                           "bbox": bbox_of(current),
                           "line_bboxes": [bbox_of([l])
                                           for l in current]})
        else:
            joined = ""
            for t in texts:
                if joined.endswith("-"):
                    joined = joined[:-1] + t
                elif joined:
                    joined += " " + t
                else:
                    joined = t
            blocks.append({"kind": "paragraph",
                           "text": re.sub(r"\s+", " ", joined).strip(),
                           "col": col, "bbox": bbox_of(current)})
        current.clear()

    for i, line in enumerate(ordered):
        text_l = line["text"].strip()
        if is_contents and re.search(r"\d{1,4}\s*$",
                                     _ascii_digits(text_l)) \
                and not any(w in text_l.lower()
                            for w in _CONTENTS_WORDS):
            flush()
            blocks.append({"kind": "contents", "text": text_l,
                           "col": 0, "bbox": bbox_of([line])})
            continue
        if is_heading(i, line) and not (
                is_contents and not any(
                    w in text_l.lower() for w in _CONTENTS_WORDS)):
            flush()
            level = 1 if (line["h"] >= median_h * 1.45 or any(
                w in text_l.lower() for w in _HEADING_WORDS)) else 2
            # Merge a heading wrapped over consecutive heading lines.
            if blocks and blocks[-1]["kind"] == "heading" \
                    and blocks[-1]["col"] == line["col"] \
                    and len(blocks[-1]["text"]) + len(text_l) <= 90:
                blocks[-1]["text"] += " " + text_l
                merged = bbox_of([{"x": blocks[-1]["bbox"]["x"],
                                   "y": blocks[-1]["bbox"]["y"],
                                   "w": blocks[-1]["bbox"]["w"],
                                   "h": blocks[-1]["bbox"]["h"]}, line])
                blocks[-1]["bbox"] = merged
            else:
                blocks.append({"kind": "heading", "text": text_l,
                               "level": level, "col": line["col"],
                               "bbox": bbox_of([line])})
            continue
        if _LIST_RE.match(text_l):
            flush()
            blocks.append({"kind": "list", "text": text_l,
                           "col": line["col"],
                           "bbox": bbox_of([line])})
            continue
        if current:
            prev = current[-1]
            gap = line["y"] - (prev["y"] + prev["h"])
            indent = line["x"] - col_left.get(line["col"], line["x"])
            # Verse lines stay together across their printed
            # line gaps; prose breaks on a blank-line gap or a
            # clear indent after a short last line.  Ragged OCR
            # x/gap jitter alone must not fragment paragraphs.
            verse_like = (prev["w"] < col_width * 0.78
                          and line["w"] < col_width * 0.78)
            new_para = bool(
                line["col"] != prev["col"]
                or gap > median_h * (1.7 if verse_like else 1.05)
                or (not verse_like
                    and prev["w"] < col_width * 0.62
                    and indent > 24))
            if new_para:
                flush()
        current.append(line)
    flush()
    return blocks, two_columns



def _label_components(mask):
    """Connected components of a boolean mask (run-length union-find).

    Returns (labels int32 array, components) where each component is
    {label, x0, y0, x1, y1, area} in mask pixels.  No scipy/OpenCV
    dependency: row runs are unioned with overlapping runs above.
    """
    import numpy as np

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    prev_runs = []  # (x0, x1, label)
    for y in range(height):
        row = mask[y]
        runs = []
        x = 0
        while x < width:
            if row[x]:
                x0 = x
                while x < width and row[x]:
                    x += 1
                label = len(parent)
                parent.append(label)
                runs.append((x0, x, label))
                labels[y, x0:x] = label
            else:
                x += 1
        for x0, x1, label in runs:
            for px0, px1, plabel in prev_runs:
                if px0 <= x1 and x0 <= px1:  # overlap/touch (8-conn)
                    union(label, plabel)
        prev_runs = runs
    comps = {}
    ys, xs = np.nonzero(labels)
    for y, x in zip(ys.tolist(), xs.tolist()):
        root = find(int(labels[y, x]))
        labels[y, x] = root
        comp = comps.get(root)
        if comp is None:
            comps[root] = {"label": root, "x0": x, "y0": y,
                           "x1": x + 1, "y1": y + 1, "area": 1}
        else:
            comp["x0"] = min(comp["x0"], x)
            comp["y0"] = min(comp["y0"], y)
            comp["x1"] = max(comp["x1"], x + 1)
            comp["y1"] = max(comp["y1"], y + 1)
            comp["area"] += 1
    return labels, list(comps.values())


def _clean_image_crop(rgb):
    """White-clean a cropped illustration/diagram (numpy RGB array).

    Near-white paper -> pure white, faint gray scan background ->
    white, tiny speckle components removed; ink/line art and colour
    are kept.  Returns encoded bytes (PNG for line art/gray, JPEG
    for colour/photo-like crops).
    """
    import io

    import numpy as np
    from PIL import Image

    # White-balance against the crop border (aged paper colour):
    # dividing by the paper colour turns the scanned background
    # white while keeping illustration tones/line art.
    border = np.concatenate([
        rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3),
        rgb[:, :3].reshape(-1, 3), rgb[:, -3:].reshape(-1, 3)])
    paper = np.median(border, axis=0)
    scale = np.minimum(2.4, 255.0 / np.maximum(paper, 40.0))
    rgb = np.clip(rgb.astype(np.float32) * scale, 0, 255)\
        .astype(np.uint8)
    arr = rgb.astype(np.int16)
    lum = arr.mean(axis=2)
    sat = arr.max(axis=2) - arr.min(axis=2)
    out = rgb.copy()
    background = (lum > 210) | ((lum > 195) & (sat < 42))
    out[background] = 255
    ink = ~background & (lum < 220)
    if ink.any():
        labels, comps = _label_components(ink)
        small = [c["label"] for c in comps if c["area"] < 30]
        if small:
            out[np.isin(labels, small)] = 255
    image = Image.fromarray(out)
    colour = float((sat > 35).mean()) > 0.01
    buf = io.BytesIO()
    if colour:
        image.save(buf, format="JPEG", quality=88, optimize=True)
    else:
        image.convert("L").point(
            lambda v: 255 if v > 225 else v).save(
                buf, format="PNG", optimize=True)
    return buf.getvalue()


def extract_page_images(src_page, lines, page_width, page_height,
                        dpi=200, front_matter=False):
    """Detect illustration/diagram/table regions on a source page.

    OCR line boxes are masked out; remaining ink components are
    merged when close and kept when large enough to be a picture,
    diagram or table grid -- not speckles, rules or text remnants.
    Each kept region is cropped from the source render, background-
    cleaned, and returned with its original rect in PDF points:
    [{x, y, w, h, kind: image|table, data}].  Pages without OCR
    boxes only yield embedded (non-full-page) image placements,
    since text cannot be told apart from pictures without boxes.
    """
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    import numpy as np

    regions = []
    # .16 lost the cover Shiva image here: cover OCR yields ~1 line,
    # so the <2-lines shortcut returned only embedded images (the
    # full-page scan, rejected) and never ran component detection.
    # Only take the shortcut when a real embedded image exists.
    if len(lines or []) < 2 and any(
            fitz.Rect(info["bbox"]).width < page_width * 0.9
            or fitz.Rect(info["bbox"]).height < page_height * 0.9
            for info in src_page.get_image_info(xrefs=True)):
        try:
            for info in src_page.get_image_info(xrefs=True):
                rect = fitz.Rect(info["bbox"])
                if rect.width < page_width * 0.9 \
                        or rect.height < page_height * 0.9:
                    if rect.width >= 55 and rect.height >= 42 and not (
                            rect.x0 <= 2 or rect.y0 <= 2
                            or rect.x1 >= page_width - 2
                            or rect.y1 >= page_height - 2) and not (
                            front_matter and (rect.width < 90
                                              or rect.height < 90)):
                        pix = src_page.get_pixmap(
                            matrix=fitz.Matrix(dpi / 72, dpi / 72),
                            clip=rect, alpha=False)
                        rgb = np.frombuffer(
                            pix.samples, dtype=np.uint8).reshape(
                                pix.height, pix.width, pix.n)
                        if pix.n == 4:
                            rgb = rgb[:, :, :3]
                        regions.append({
                            "x": rect.x0, "y": rect.y0,
                            "w": rect.width, "h": rect.height,
                            "kind": "image",
                            "data": _clean_image_crop(rgb)})
        except Exception:
            pass
        return regions

    zoom = dpi / 72.0
    pix = src_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom),
                              alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n)
    if pix.n == 4:
        rgb = rgb[:, :, :3]
    arr = rgb.astype(np.int16)
    lum = arr.mean(axis=2)
    sat = arr.max(axis=2) - arr.min(axis=2)
    # Adaptive ink: aged/dark paper (cover) has median luminance
    # far below white, so a fixed threshold marks the whole page.
    median_lum = float(np.median(lum))
    median_sat = float(np.median(sat))
    ink_threshold = max(65.0, min(205.0, median_lum - 32))
    ink = (lum < ink_threshold) | (
        (sat > max(38.0, median_sat + 30))
        & (lum < median_lum + 25))
    # Mask OCR text (expanded a little) so printed text is not
    # mistaken for a picture; diagram labels inside a region are
    # restored from the crop itself.
    for line in lines or []:
        # Mask only plausible text: garbage/low-confidence OCR boxes
        # over a picture must not erase the picture (cover failure).
        conf = line.get("confidence")
        if conf is not None and conf < 25:
            continue
        if line.get("h", 0) > 46:
            continue
        x0 = max(0, int((line["x"] - 3) * zoom))
        y0 = max(0, int((line["y"] - 2) * zoom))
        x1 = min(pix.width, int((line["x"] + line["w"] + 3) * zoom))
        y1 = min(pix.height, int((line["y"] + line["h"] + 2) * zoom))
        ink[y0:y1, x0:x1] = False
    # Detect on a 3x downsampled mask (481-page books must not take
    # minutes in pure-Python labelling); crops use the full render.
    factor = 3
    h_ds = (ink.shape[0] + factor - 1) // factor
    w_ds = (ink.shape[1] + factor - 1) // factor
    padded = np.zeros((h_ds * factor, w_ds * factor), dtype=bool)
    padded[:ink.shape[0], :ink.shape[1]] = ink
    ink_ds = padded.reshape(h_ds, factor, w_ds, factor).any(axis=(1, 3))
    _labels, comps_ds = _label_components(ink_ds)
    comps = [{"x0": c["x0"] * factor, "y0": c["y0"] * factor,
              "x1": c["x1"] * factor, "y1": c["y1"] * factor,
              "area": c["area"] * factor * factor}
             for c in comps_ds]
    kept = []
    for comp in comps:
        w = (comp["x1"] - comp["x0"]) / zoom
        h = (comp["y1"] - comp["y0"]) / zoom
        if w < 14 or h < 10 or comp["area"] < 70:
            continue  # speckle / fragment
        if (h < 7 and w > 60) or (w < 7 and h > 60):
            continue  # standalone rule/border line
        density = comp["area"] / max(
            1, (comp["x1"] - comp["x0"]) * (comp["y1"] - comp["y0"]))
        if w > page_width * 0.82 and h > page_height * 0.82 \
                and density < 0.18:
            continue  # page frame/border enclosing the whole page
        kept.append(comp)
    # Merge nearby components (diagram parts, table grid pieces).
    merged = True
    while merged:
        merged = False
        out = []
        for comp in kept:
            target = None
            for other in out:
                gap_x = max(other["x0"] - comp["x1"],
                            comp["x0"] - other["x1"]) / zoom
                gap_y = max(other["y0"] - comp["y1"],
                            comp["y0"] - other["y1"]) / zoom
                if gap_x < 18 and gap_y < 18:
                    target = other
                    break
            if target is None:
                out.append(dict(comp))
            else:
                target["x0"] = min(target["x0"], comp["x0"])
                target["y0"] = min(target["y0"], comp["y0"])
                target["x1"] = max(target["x1"], comp["x1"])
                target["y1"] = max(target["y1"], comp["y1"])
                target["area"] += comp["area"]
                merged = True
        kept = out
    for comp in kept:
        x = comp["x0"] / zoom
        y = comp["y0"] / zoom
        w = (comp["x1"] - comp["x0"]) / zoom
        h = (comp["y1"] - comp["y0"]) / zoom
        if w < 55 or h < 42:
            continue
        if w > page_width * 0.94 and h > page_height * 0.94:
            continue  # whole-page scan/border, not a picture
        density = comp["area"] / max(1, (comp["x1"] - comp["x0"])
                                     * (comp["y1"] - comp["y0"]))
        if density < 0.012:
            continue
        # v11: true illustrations/diagrams only.  Edge-touching
        # high-density wedges are scan borders/shadows, not art.
        touches_edge = (x <= 3 or y <= 3 or x + w >= page_width - 3
                        or y + h >= page_height - 3)
        if touches_edge and density > 0.30:
            continue
        if touches_edge and (w > page_width * 0.6
                             or h > page_height * 0.6):
            continue
        # Region substantially overlapping OCR text boxes is a
        # scanned text fragment (title/author/publication lines),
        # not an illustration -- typed text already carries it.
        overlap_area = 0.0
        for line in lines or []:
            ox = max(0.0, min(x + w, line["x"] + line["w"])
                     - max(x, line["x"]))
            oy = max(0.0, min(y + h, line["y"] + line["h"])
                     - max(y, line["y"]))
            overlap_area += ox * oy
        text_overlap = overlap_area / max(1.0, w * h)
        # Table grid? Long horizontal + vertical ink runs.
        sub = ink[comp["y0"]:comp["y1"], comp["x0"]:comp["x1"]]
        row_cov = sub.mean(axis=1)
        col_cov = sub.mean(axis=0)
        def bands(cov):
            count, in_band = 0, False
            for value in cov:
                if value > 0.92 and not in_band:
                    count += 1
                    in_band = True
                elif value <= 0.92:
                    in_band = False
            return count
        h_lines = bands(row_cov)
        v_lines = bands(col_cov)
        kind = "table" if h_lines >= 3 and v_lines >= 3 else "image"
        if kind != "table" and text_overlap > 0.22:
            continue
        # Front matter (cover/title/publication): only a large,
        # roughly central illustration survives (cover Shiva);
        # title/author/publication fragments and wedges do not.
        if front_matter and kind != "table":
            cx, cy = x + w / 2, y + h / 2
            if not (w >= 90 and h >= 90 and 0.35 <= w / h <= 2.8
                    and page_width * 0.18 <= cx <= page_width * 0.82
                    and density <= 0.90 and not touches_edge):
                continue
        if kind != "table" and w > page_width * 0.30:
            # Unmasked text (OCR missed lines) forms many thin
            # horizontal bands; illustrations/diagrams do not.
            # Reject so text is not duplicated as a scanned image.
            row_ink = row_cov > 0.02
            bands, in_band, band_h = [], False, 0
            for value in row_ink:
                if value and not in_band:
                    in_band, band_h = True, 1
                elif value:
                    band_h += 1
                elif in_band:
                    bands.append(band_h / zoom)
                    in_band = False
            if in_band:
                bands.append(band_h / zoom)
            thin = [b for b in bands if 3 <= b <= 24]
            if len(thin) >= 3 and len(thin) >= len(bands) * 0.6:
                continue
        # Pad slightly, clamped to the page.
        pad = 4.0
        x = max(0.0, x - pad)
        y = max(0.0, y - pad)
        w = min(page_width - x, w + 2 * pad)
        h = min(page_height - y, h + 2 * pad)
        crop = rgb[int(y * zoom):int((y + h) * zoom),
                   int(x * zoom):int((x + w) * zoom)]
        if crop.size == 0:
            continue
        regions.append({"x": x, "y": y, "w": w, "h": h,
                        "kind": kind,
                        "data": _clean_image_crop(crop)})
    # Drop a wide shallow title-text band when a real picture was
    # also found (unmasked cover title merges into one band).
    regions = [r for r in regions if not (
        r["kind"] != "table" and r["w"] > page_width * 0.5
        and r["h"] < page_height * 0.13)]
    regions.sort(key=lambda r: (r["y"], r["x"]))
    return regions


def _dedupe_render_blocks(blocks):
    """Render-time dedupe of blocks from any checkpoint text.

    Stored OCR from older builds may contain duplicate lines even
    when the current OCR path dedupes; the renderer must clean it
    itself so Resume fixes the PDF without re-OCR.  Returns
    (blocks, removed_count).  Contents entries dedupe by trailing
    page number + fuzzy title; other blocks by fuzzy text nearby.
    """
    from .vision_ocr import (clean_ocr_junk, dedupe_page_text_with_count,
                             _fuzzy_dup)
    out, removed = [], 0
    for block in blocks:
        block = dict(block)
        if block.get("lines"):
            joined, count = dedupe_page_text_with_count(
                "\n".join(block["lines"]))
            removed += count
            block["lines"] = [clean_ocr_junk(l) for l in
                              joined.splitlines() if l.strip()]
            if not block["lines"]:
                continue
            text_b = "\n".join(block["lines"])
        else:
            text_b = clean_ocr_junk(block.get("text") or "")
            block["text"] = text_b
        if not text_b.strip():
            continue
        dup = None
        for prev in out[-10:]:
            # Similar clean body/verse blocks (columns, refrains)
            # are legitimate; line-level dedupe already handled
            # stored duplicate lines.  Block dedupe targets
            # contents/heading/author-style repeats and junk variants.
            if block.get("kind") in ("paragraph", "verse") and \
                    prev.get("kind") in ("paragraph", "verse"):
                from .vision_ocr import _norm_line as _nl
                _prev_text = prev.get("text") or "\n".join(
                    prev.get("lines") or [])
                if _nl(text_b) != _nl(_prev_text) and not any(
                        ch in text_b + _prev_text
                        for ch in "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹�"):
                    continue
            prev_text = prev.get("text") or "\n".join(prev.get("lines") or [])
            # Contents only dedupe against contents; a body line
            # repeating a contents title is legitimate.
            if (block.get("kind") == "contents") != \
                    (prev.get("kind") == "contents"):
                continue
            if _fuzzy_dup(text_b, prev_text):
                from .vision_ocr import _norm_line
                if (_norm_line(text_b) == _norm_line(prev_text)
                        and block.get("kind") in ("paragraph", "verse")
                        and len(text_b) > 90):
                    continue
                dup = prev
                break
        if dup is not None:
            removed += 1
            # Keep the variant with more script letters (cleaner /
            # carries the author name), preserving position/bbox.
            if telugu_letter_count(text_b) > \
                    telugu_letter_count(dup.get("text") or
                                        "\n".join(dup.get("lines") or "")) + 2:
                keep = {k: dup[k] for k in ("bbox", "col", "level", "size")
                        if k in dup}
                dup.update(block)
                dup.update(keep)
            continue
        out.append(block)
    return out, removed


def build_typed_pdf(input_pdf: Path, pages: list[dict],
                    output_path: Path, title: str = "",
                    chapters: list[dict] | None = None,
                    printed_numbers: dict | None = None,
                    log=None, progress=None,
                    source_kind: str = "printed") -> dict:
    """Fresh typed PDF preserving original layout and images.

    ``pages`` is [{page_no, text, lines}] for exactly the selected
    source pages; output has exactly len(pages) pages at the source
    page sizes.  Renderer v4: clean white typed text at the
    original block locations/alignment/hierarchy (uniform font and
    leading inside each block, no scanned dots/lines/shadows/
    texture), with illustrations/diagrams/tables detected from the
    source page, background-cleaned and placed at their original
    location/size.  Clickable outline/index, contents links and
    footer Prev | Index | Next; no extra index pages.  OCR quality
    is reported per page -- garbage pages are flagged, not
    presented as clean.
    """
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is not available for the fresh typed PDF") from exc
    fonts_dir = Path(__file__).parent / "fonts"
    font_files = {
        ("telugu", False): fonts_dir / "NotoSerifTelugu-Regular.ttf",
        ("telugu", True): fonts_dir / "NotoSerifTelugu-Bold.ttf",
        ("devanagari", False):
            fonts_dir / "NotoSerifDevanagari-Regular.ttf",
        ("devanagari", True): fonts_dir / "NotoSerifDevanagari-Bold.ttf",
        ("latin", False): fonts_dir / "NotoSerifTelugu-Regular.ttf",
        ("latin", True): fonts_dir / "NotoSerifTelugu-Bold.ttf",
    }
    for path in set(font_files.values()):
        if not path.exists():
            raise RuntimeError(f"Bundled font not found: {path.name}")
    font_objs = {key: fitz.Font(fontfile=str(path))
                 for key, path in font_files.items()}
    # Bundled Noto Sans Telugu has no Latin glyphs; Latin runs use
    # built-in Helvetica sans (mixed lines split into script runs).
    font_objs[("latin", False)] = fitz.Font("tiro")
    font_objs[("latin", True)] = fitz.Font("tibo")
    font_names = {key: f"Typed-{key[0]}-{'B' if key[1] else 'R'}"
                  for key in font_files}
    font_names[("latin", False)] = "tiro"
    font_names[("latin", True)] = "tibo"
    navy = (0.086, 0.149, 0.361)
    body_color = (0.10, 0.10, 0.10)
    gray = (0.42, 0.42, 0.42)
    link_color = (0.15, 0.25, 0.55)

    def script_runs(text, bold):
        runs = []
        for ch in text:
            if "\u0c00" <= ch <= "\u0c7f":
                script = "telugu"
            elif "\u0900" <= ch <= "\u097f":
                script = "devanagari"
            elif ch.isalpha():
                script = "latin"
            else:
                script = runs[-1][1][0] if runs else "latin"
            if runs and runs[-1][1][0] == script:
                runs[-1][0] += ch
            else:
                runs.append([ch, (script, bold)])
        return [(run, key) for run, key in runs]

    def text_width(text, bold, size):
        return sum(font_objs[k].text_length(run, fontsize=size)
                   for run, k in script_runs(text, bold))

    def insert(pdf_page, x, baseline, text, bold, size, color):
        cursor = x
        for run, run_key in script_runs(text, bold):
            kwargs = {}
            if run_key[0] != "latin":
                kwargs["fontfile"] = str(font_files[run_key])
            pdf_page.insert_text(
                (cursor, baseline), run, fontsize=size,
                fontname=font_names[run_key], color=color, **kwargs)
            cursor += font_objs[run_key].text_length(
                run, fontsize=size)
        return cursor

    def insert_justified(pdf_page, x, baseline, text, size, width):
        """Justified line as one string, gently stretched to width.

        Inserting word by word (v2) made extraction/copy lose the
        spaces between Telugu words and opened huge word gaps.
        A small horizontal morph scale keeps the line a single
        selectable string with its spaces intact.
        """
        natural = text_width(text, False, size)
        if natural <= 0 or len(text.split()) < 3:
            insert(pdf_page, x, baseline, text, False, size,
                   body_color)
            return
        scale = width / natural
        if scale < 1.0 or scale > 1.10:
            insert(pdf_page, x, baseline, text, False, size,
                   body_color)
            return
        cursor = x
        for run, run_key in script_runs(text, False):
            kwargs = {}
            if run_key[0] != "latin":
                kwargs["fontfile"] = str(font_files[run_key])
            pdf_page.insert_text(
                (cursor, baseline), run, fontsize=size,
                fontname=font_names[run_key], color=body_color,
                morph=(fitz.Point(cursor, baseline),
                       fitz.Matrix(scale, 0, 0, 1, 0, 0)), **kwargs)
            cursor += font_objs[run_key].text_length(
                run, fontsize=size) * scale

    def wrap(text, width, bold, size, first_width=None):
        words = text.split()
        if not words:
            return [""]
        lines, current = [], ""
        limit = first_width if first_width else width
        for word in words:
            trial = f"{current} {word}".strip()
            if current and text_width(trial, bold, size) > limit:
                lines.append(current)
                current = word
                limit = width
            else:
                current = trial
        if current:
            lines.append(current)
        return lines

    # --- Prepare content (blocks keep original locations) -------
    sizes = {}
    with fitz.open(input_pdf) as src:
        for entry in pages:
            page_no = int(entry["page_no"])
            if 1 <= page_no <= src.page_count:
                rect = src[page_no - 1].rect
                sizes[page_no] = (rect.width, rect.height)
    prepared = []
    fallback_pages = 0
    dedupe_removed = 0
    from .vision_ocr import dedupe_page_text_with_count as _render_dedupe
    for entry in pages:
        page_no = int(entry["page_no"])
        width, height = sizes.get(page_no, (595.0, 842.0))
        text = repair_telugu_ocr(entry.get("text") or "", source_kind)
        text = "\n".join(l for l in text.splitlines()
                         if "Enhanced" not in l
                         and "Fresh typed edition" not in l
                         and not l.strip().startswith("Page ")
                         and l.strip() not in {str(page_no), f"{page_no} {page_no}"})
        lines = entry.get("lines") or []
        clean_lines = []
        for line in lines:
            line_text = repair_telugu_ocr(clean_ocr_text(line.get("text") or ""), source_kind)
            if line_text:
                clean_lines.append({
                    "text": line_text,
                    "x": float(line.get("x") or 0),
                    "y": float(line.get("y") or 0),
                    "w": float(line.get("w") or width * 0.8),
                    "h": float(line.get("h") or 14),
                    "confidence": line.get("confidence")})
        # Edited text that no longer matches OCR boxes: typeset the
        # edited text itself (structure from blank lines/headings).
        _box_letters = _completeness_count(
            " ".join(l["text"] for l in clean_lines))
        _text_letters = _completeness_count(text)
        # .44: OCR boxes covering only part of the checkpoint
        # text (unique-word overlap can still pass) truncated
        # pages to the boxed lines.  Typeset the full checkpoint
        # text whenever boxes cover <80% of it -- no truncation.
        use_text = bool(text.strip()) and (
            not clean_lines
            or not _lines_match_text(clean_lines, text)
            or (_text_letters >= 200
                and _box_letters < 0.8 * _text_letters))
        if use_text and clean_lines:
            fallback_pages += 1
        elif use_text:
            fallback_pages += 1
        if use_text:
            # Render-time dedupe of stored checkpoint text.  When
            # OCR boxes are used instead, block dedupe below cleans
            # duplicates without breaking line/text matching or
            # two-column detection.
            text, _removed = _render_dedupe(text)
            dedupe_removed += _removed
        numbered = sum(1 for l in clean_lines
                       if re.search(r"\d{1,4}\s*$",
                                    _ascii_digits(l["text"])))
        # A contents word inside a body sentence does not make
        # this a contents page; require a standalone heading line.
        contents_heading = any(
            len(l["text"]) <= 40 and any(
                re.match(re.escape(word) + r"(?:\s|:|$)",
                         l["text"].strip().lower())
                for word in _CONTENTS_WORDS)
            for l in clean_lines) or any(
            len(line.strip()) <= 40 and any(
                re.match(re.escape(word) + r"(?:\s|:|$)",
                         line.strip().lower())
                for word in _CONTENTS_WORDS)
            for line in text.splitlines())
        # Publication pages end lines in years/prices/phone numbers;
        # numbered lines alone must not make contents (dotted
        # leaders on page 4, .25 sample).  Require a contents
        # heading, or many entries with plausible monotonic book
        # page numbers (1-999, mostly increasing).
        _nums = []
        for _l in clean_lines:
            _m = re.search(r"(\d{1,3})\s*$", _ascii_digits(_l["text"]))
            if _m and len(_l["text"]) > 8:
                _nums.append(int(_m.group(1)))
        _mono = sum(1 for a, b in zip(_nums, _nums[1:]) if b >= a)
        _contents_like = (len(_nums) >= 8
                          and _mono >= max(1, (len(_nums) - 1) * 0.7)
                          and max(_nums or [0]) <= 999)
        # .35 force: merged checkpoint paragraphs hide entry
        # numbers mid-text, so line-end detection misses them.
        # If the page text itself splits into many numbered
        # entries, it is a contents page whatever the boxes say.
        _split_probe = []
        if page_no <= 20 and source_kind == "printed":
            from .ocr_voting import split_contents_entries as _sce
            _split_probe = [e for e in _sce(text)
                            if re.search(r"\d{1,3}$",
                                         _ascii_digits(e))]
        is_contents = bool(page_no <= 20 and (contents_heading
                                              or _contents_like
                                              or len(_split_probe) >= 6))
        blocks, two_columns = _content_blocks(
            [] if use_text else clean_lines, text, width, is_contents)
        if is_contents and (use_text or source_kind == "printed"):
            # Vision transcription: one entry per line ending with
            # its page number (prompt rule); tolerate entry and
            # number on separate lines.
            entries, pending = [], ""
            # Vision sometimes collapses several contents entries
            # into one line ("... 16 entry 17 entry 23", .19 sample
            # kept only 6 entries).  Split merged lines back into
            # one entry per trailing page number.
            from .ocr_voting import split_contents_entries
            _block_text = "\n".join(
                b.get("text") or "\n".join(b.get("lines") or [])
                for b in blocks)
            _from_text = split_contents_entries(text)
            _from_blocks = split_contents_entries(_block_text)
            _best = (_from_blocks if len(_from_blocks)
                     > len(_from_text) else _from_text)
            split_lines = [repair_telugu_ocr(l, source_kind)
                           for l in _best]
            for raw_line in split_lines:
                line = raw_line.strip()
                if not line:
                    continue
                _hm = re.match(
                    r"^(విషయసూచిక|విషయ\s*సూచిక|contents|index)"
                    r"\s*[:.-]?\s+(.+)$", line, flags=re.I)
                if _hm and re.search(r"\d{1,4}\s*$",
                                     _ascii_digits(_hm.group(2))):
                    entries.append({"kind": "heading",
                                    "text": "విషయసూచిక",
                                    "level": 1, "col": 0})
                    entries.append({"kind": "contents",
                                    "text": _hm.group(2).strip(),
                                    "col": 0})
                elif any(w in line.lower() for w in _CONTENTS_WORDS) \
                        and len(line) <= 40:
                    entries.append({"kind": "heading", "text": line,
                                    "level": 1, "col": 0})
                elif re.fullmatch(r"\d{1,4}", _ascii_digits(line)) \
                        and pending:
                    entries.append({"kind": "contents",
                                    "text": f"{pending} {line}",
                                    "col": 0})
                    pending = ""
                elif re.search(r"\d{1,4}\s*$",
                               _ascii_digits(line)):
                    entries.append({"kind": "contents",
                                    "text": (f"{pending} {line}"
                                             if pending else line),
                                    "col": 0})
                    pending = ""
                else:
                    pending = f"{pending} {line}".strip()
            if pending:
                entries.append({"kind": "contents", "text": pending,
                                "col": 0})
            if entries:
                blocks = entries
        if use_text and not is_contents and page_no <= 4 \
                and page_no > 1:
            # Title/front page from vision text: each printed line
            # centered, title-sized for the book title line.
            front = []
            _front_lines = text.splitlines()
            if source_kind == "printed":
                from .ocr_voting import split_front_matter_lines
                _front_lines = split_front_matter_lines(
                    repair_telugu_ocr(text))
            for raw_line in _front_lines:
                line = raw_line.strip()
                if not line or line in ("i", "ii", "iii"):
                    continue
                if len(line) > 170:
                    # Surya merged the page into one long line:
                    # split and keep its readable details (v13);
                    # a marker here lost page 4's publication
                    # details in .27.  Garbage chunks are dropped;
                    # the marker sweep below adds a marker only if
                    # no readable line survives on the page.
                    for chunk in _split_long_typed_line(line):
                        if _is_readable_line(chunk, strict=True):
                            front.append({
                                "kind": "verse", "text": chunk.strip(),
                                "level": 1, "col": 0, "size": 12,
                                "align": "center"})
                    continue
                is_title = clean_book_title(line) == \
                    clean_book_title(title) and bool(title)
                front.append({
                    "kind": "heading" if is_title else "verse",
                    "text": line.strip(), "level": 1, "col": 0,
                    "align": "center",
                    "size": 15.5 if is_title else 12})
            if front:
                blocks = front
        if not use_text and not is_contents and 2 <= page_no <= 4:
            # Benchmark front matter: centered printed lines, no
            # justified merged paragraph, no dotted leaders.
            front = []
            _src_blocks = blocks
            if source_kind == "printed" and text.strip():
                # .34: split the whole page text, not per block --
                # merged author/publication lines span OCR blocks.
                _src_blocks = [{"text": text, "bbox": None}]
            for block in _src_blocks:
                _blines = (block.get("lines")
                           or [block.get("text") or ""])
                if source_kind == "printed":
                    from .ocr_voting import split_front_matter_lines
                    _blines = split_front_matter_lines(
                        repair_telugu_ocr("\n".join(_blines)))
                for line in _blines:
                    line = line.strip()
                    if not line:
                        continue
                    if len(line) > 170:
                        for chunk in _split_long_typed_line(line):
                            if _is_readable_line(chunk, strict=True):
                                front.append({
                                    "kind": "verse", "text": chunk.strip(),
                                    "level": 1, "col": 0,
                                    "size": 12, "align": "center",
                                    "bbox": block.get("bbox")})
                    else:
                        front.append({"kind": "verse", "text": line.strip(),
                                      "level": 1, "col": 0,
                                      "size": 12, "align": "center",
                                      "bbox": block.get("bbox")})
            if front:
                blocks = front
        blocks, _removed = _dedupe_render_blocks(blocks)
        dedupe_removed += _removed
        prepared.append({"page_no": page_no, "width": width,
                         "height": height, "text": text,
                         "blocks": blocks, "two_columns": two_columns,
                         "is_contents": is_contents,
                         "clean_lines": clean_lines,
                         "fallback": use_text})
    contents_idx = next((i for i, p in enumerate(prepared)
                         if p["is_contents"]), None)
    index_target = contents_idx if contents_idx is not None else 0
    printed = {}
    for key, value in (printed_numbers or {}).items():
        try:
            printed[int(_ascii_digits(str(value)))] = int(key)
        except (TypeError, ValueError):
            continue
    index_of_page_no = {p["page_no"]: i
                        for i, p in enumerate(prepared)}

    # --- Images/diagrams/tables from the source pages -------------
    # Extract before layout: regions are obstacles for text fitting
    # and are placed back at their original location/size, cleaned
    # to white so no scanned dots/lines/texture return.
    total_images = 0
    total_tables = 0
    images_by_page = {}
    with fitz.open(input_pdf) as src:
        for page in prepared:
            page_no = page["page_no"]
            regions = []
            if 1 <= page_no <= src.page_count:
                try:
                    regions = extract_page_images(
                        src[page_no - 1], page["clean_lines"],
                        page["width"], page["height"],
                        front_matter=bool(page_no <= 4
                                          and not page["is_contents"]))
                except Exception as exc:
                    if log:
                        log(f"  page {page_no}: image/diagram "
                            f"extraction failed ({exc}); typed text "
                            "only for this page")
            page["images"] = regions
            if regions:
                images_by_page[str(page_no)] = len(regions)
                total_images += sum(1 for r in regions
                                    if r["kind"] == "image")
                total_tables += sum(1 for r in regions
                                    if r["kind"] == "table")
                if log:
                    log(f"  page {page_no}: preserved "
                        f"{len(regions)} image/diagram/table "
                        "region(s) at original location")

    # Suppress typed blocks that live inside a preserved table/
    # diagram (their text is in the cleaned crop; typing it again
    # would duplicate/overlap).  Captions outside stay typed.
    suppressed_blocks = 0
    for page in prepared:
        if not page["images"]:
            continue
        kept_blocks = []
        for block in page["blocks"]:
            bbox = block.get("bbox")
            suppress = False
            if bbox:
                cx = bbox["x"] + bbox["w"] / 2
                cy = bbox["y"] + bbox["h"] / 2
                for region in page["images"]:
                    inside = (region["x"] <= cx
                              <= region["x"] + region["w"]
                              and region["y"] <= cy
                              <= region["y"] + region["h"])
                    overlap_w = max(0.0, min(
                        bbox["x"] + bbox["w"],
                        region["x"] + region["w"])
                        - max(bbox["x"], region["x"]))
                    overlap_h = max(0.0, min(
                        bbox["y"] + bbox["h"],
                        region["y"] + region["h"])
                        - max(bbox["y"], region["y"]))
                    overlap = (overlap_w * overlap_h
                               / max(1.0, bbox["w"] * bbox["h"]))
                    if inside and (region["kind"] == "table"
                                   or overlap > 0.8):
                        suppress = True
                        break
            if suppress:
                suppressed_blocks += 1
            else:
                kept_blocks.append(block)
        page["blocks"] = kept_blocks

    # --- OCR quality report (honest, per page) ---------------------
    from .prose_text import source_text_quality
    quality_pages = []
    for page in prepared:
        text = page["text"] or ""
        lang = "telugu" if _TELUGU_RE.search(text) else (
            "hindi" if re.search(r"[\u0900-\u097f]", text)
            else "english")
        quality = source_text_quality(text, lang)
        if text.strip() == UNREADABLE_PAGE:
            quality = {**quality, "verdict": "bad",
                       "reasons": ["page unreadable"]}
        page["quality"] = quality
        if quality["verdict"] != "good":
            quality_pages.append({
                "page_no": page["page_no"],
                "verdict": quality["verdict"],
                "garbage_token_ratio":
                    quality["garbage_token_ratio"],
                "reasons": quality["reasons"]})
    bad_pages = [q["page_no"] for q in quality_pages
                 if q["verdict"] == "bad"]
    warn_pages = [q["page_no"] for q in quality_pages
                  if q["verdict"] == "warn"]
    ocr_quality = {
        "verdict": ("fail" if len(bad_pages) > max(
                        2, len(prepared) * 0.1)
                    else "warn" if quality_pages else "pass"),
        "bad_pages": bad_pages,
        "warn_pages": warn_pages,
        "pages": quality_pages[:200],
        "recommendation": (
            "OCR garbage on listed pages: keep Vision OCR "
            "(gemma4:26b) ticked -- text-only correction corrupts "
            "bad OCR further -- check OCR language, then Resume; "
            "typed text there is not clean."
            if quality_pages else ""),
    }
    if log and quality_pages:
        log(f"OCR quality: {len(bad_pages)} bad page(s) "
            f"{bad_pages[:20]}, {len(warn_pages)} warn page(s) "
            f"{warn_pages[:20]}; {ocr_quality['recommendation']}")

    # Cover v7: ALWAYS benchmark-typeset the cover when page 1 has
    # a large preserved image and a title (filename/page-2 vision).
    # .18 gated this on garbage ratio > 0.15, which Mac OCR lines
    # did not trigger, so junk cover lines typed and title/author
    # vanished.  All cover OCR text is suppressed unconditionally.
    clean_title = repair_telugu_ocr(
        clean_book_title(title), source_kind)
    # .43 running header/metadata title: a filename slug becomes
    # the script title detected from cover/front matter (or is
    # de-slugified).  Kept separate from clean_title so this
    # cannot trigger the benchmark-cover replacement below on a
    # book whose cover already typesets from its own OCR lines.
    header_title = running_header_title(
        title,
        [{"page_no": p["page_no"], "text": p["text"]}
         for p in prepared if p["page_no"] <= 4],
        source_kind=source_kind)
    if log and header_title != clean_title:
        log(f"Running header title: {header_title} "
            f"(job title {title!r} is a filename slug)")
    cover_idx = -1
    _cover_large_image = bool(prepared) and any(
        r.get("kind") == "image"
        and r.get("w", 0) * r.get("h", 0) >= 8000
        for r in prepared[0]["images"])
    if prepared and len(prepared) >= 3 \
            and prepared[0]["page_no"] == 1 \
            and _cover_large_image and clean_title \
            and (_TELUGU_RE.search(clean_title)
                 or re.search(r"[\u0900-\u097f]", clean_title)):
        cover = prepared[0]
        page2_lines = []
        if len(prepared) > 1:
            # Vision text lines first (clean); OCR boxes only if the
            # page text is empty.  Junk box text must not leak in.
            page2_lines = [l.strip() for l in
                           prepared[1]["text"].splitlines() if l.strip()]
            if not page2_lines:
                page2_lines = [l["text"] for l in
                               prepared[1]["clean_lines"]]
        if source_kind == "printed":
            from .ocr_voting import split_front_matter_lines
            page2_lines = split_front_matter_lines(
                repair_telugu_ocr("\n".join(page2_lines)))
        else:
            page2_lines = [repair_telugu_ocr(l, source_kind)
                           for l in page2_lines]
        _joined, _removed = _render_dedupe("\n".join(page2_lines))
        dedupe_removed += _removed
        page2_lines = [l for l in _joined.splitlines() if l.strip()]
        invocation = next((l for l in page2_lines
                           if "గురవే" in l or "గురుభ్యో" in l), "")
        subtitle = next((l for l in page2_lines
                         if l.startswith("(") and len(l) > 15), "")
        def _clean_line(line):
            if len(line) > 130 or telugu_letter_count(line) < 4:
                return False
            q = source_text_quality(line, "telugu")
            return q["garbage_token_ratio"] <= 0.35
        author = []
        seen_subtitle = not subtitle
        for line in page2_lines:
            if subtitle and line == subtitle:
                seen_subtitle = True
                continue
            if not seen_subtitle:
                continue
            if line in (invocation, subtitle, clean_title):
                continue
            if clean_book_title(line) == clean_title:
                continue
            if _clean_line(line):
                author.append(line)
        _joined, _removed = _render_dedupe("\n".join(author))
        dedupe_removed += _removed
        author = [l for l in _joined.splitlines() if l.strip()]
        blocks = []
        y = 56
        def cover_block(text, yy, h=28, kind="heading", size=None):
            return {"kind": kind, "text": text, "level": 1, "col": 0,
                    "size": size,
                    "bbox": {"x": cover["width"] * 0.12, "y": yy,
                             "w": cover["width"] * 0.76, "h": h,
                             "first_x": cover["width"] * 0.12,
                             "line_h": 20}}
        if invocation:
            blocks.append(cover_block(invocation, y, size=13)); y += 42
        blocks.append(cover_block(clean_title, y, 64, size=17)); y += 78
        if subtitle:
            blocks.append(cover_block(subtitle, y, 52, size=12.5)); y += 64
        # Author/front lines below image (~y 540 in source
        # coords).  .39: never truncate (author[:6] cut item 2's
        # గ్రంథకర్తృణా); keep all front lines, shrink size/step
        # with count, long lines wrap in the DOCX paragraph.
        # Handwritten/mixed: keep lines as read, no publication
        # filtering or dictionary repair.
        if source_kind == "printed":
            author = cover_front_lines(author)
        asize = cover_front_size(len(author))
        ay = 510
        for line in author:
            blocks.append(cover_block(
                line, ay, 26, kind="verse", size=asize))
            ay += max(22.0, asize * 2.2)
        cover["blocks"] = blocks
        cover_idx = 0
        if log:
            log("Cover: benchmark typeset (title from filename/"
                "page 2, image centered); cover OCR junk suppressed")
    # v27: strip printed running title from body first blocks
    # (text-fallback pages have no bbox for the drop below).
    running_title_stripped = strip_running_title_blocks(
        prepared, header_title, clean_title,
        source_kind=source_kind)
    # Drop OCR header lines duplicated by the benchmark header.
    for page in prepared[1:]:
        page["blocks"] = [
            b for b in page["blocks"] if not (
                b.get("bbox") and b["bbox"]["y"] < page["height"] * 0.075
                and len(b.get("text") or "") < 90)]
    # Dotted leaders belong to contents pages only.
    for page in prepared:
        if not page["is_contents"]:
            for block in page["blocks"]:
                if block.get("kind") == "contents":
                    block["kind"] = "verse"
                    block.setdefault("size", 12)
    # Never type garbage as clean, but never lose readable text
    # either (v13): a garbage block is reduced to its readable
    # lines; the unclear marker appears only on a page with no
    # readable line at all (truly empty/garbage), and any marker
    # coexisting with readable lines is removed.
    garbage_blocks = 0
    readable_lines_kept = 0
    unclear_markers = 0
    unclear_pages = []
    best_ocr_kept_pages = []
    completeness_restored_pages = []
    completeness_restored_lines = 0
    completeness_details = []
    for page in prepared:
        new_blocks = []
        for block in page["blocks"]:
            text_b = block.get("text") or "\n".join(
                block.get("lines") or [])
            if len(text_b) < 80 or block["kind"] in (
                    "contents", "unreadable"):
                new_blocks.append(block)
                continue
            lang_b = "telugu" if _TELUGU_RE.search(text_b) else (
                "hindi" if re.search(r"[\u0900-\u097f]", text_b)
                else "english")
            q_b = source_text_quality(text_b, lang_b)
            if q_b["garbage_token_ratio"] <= 0.45:
                new_blocks.append(block)
                continue
            garbage_blocks += 1
            chunks = _readable_chunks(text_b)
            if not chunks:
                # v25: readable chart/table page -- keep best OCR
                # instead of blanking it with a marker (.42).
                chunks = _best_ocr_chunks(text_b)
                if chunks and page["page_no"] not in \
                        best_ocr_kept_pages:
                    best_ocr_kept_pages.append(page["page_no"])
            if chunks:
                readable_lines_kept += len(chunks)
                for chunk in chunks:
                    kept = dict(block)
                    kept["kind"] = ("verse" if len(chunk) <= 90
                                    else "paragraph")
                    kept["text"] = chunk
                    kept.pop("lines", None)
                    new_blocks.append(kept)
            else:
                new_blocks.append(_unclear_marker(page["page_no"]))
        if not any(_block_has_readable(b) for b in new_blocks):
            # v25 last defence: blocks suppressed inside a table/
            # chart crop, or an unreadable-kind block, must not
            # blank a page whose checkpoint OCR is readable.
            fallback = _best_ocr_chunks(page.get("text") or "")
            if fallback:
                readable_lines_kept += len(fallback)
                if page["page_no"] not in best_ocr_kept_pages:
                    best_ocr_kept_pages.append(page["page_no"])
                new_blocks = [
                    {"kind": "verse" if len(c) <= 90 else "paragraph",
                     "text": c, "level": 1, "col": 0, "size": 12}
                    for c in fallback]
        # v26 completeness guard (.43): .42's fallback only fired
        # when NO readable block survived, so fragment pages --
        # some lines kept, chart/table lines garbage-gated or
        # suppressed inside a table crop -- stayed truncated with
        # the rest of the page blank.  Restore the missing
        # best-OCR lines from the checkpoint (render-only, no
        # re-OCR); front matter/contents strict, handwritten
        # untouched (enforced inside _completeness_restore).
        new_blocks, _restored, _rendered_n, _checkpoint_n = \
            _completeness_restore(
                new_blocks, page.get("text") or "",
                page["page_no"],
                is_contents=page["is_contents"],
                source_kind=source_kind,
                page_height=page["height"],
                exclude_texts=(header_title, clean_title, title))
        if _restored:
            completeness_restored_pages.append(page["page_no"])
            completeness_restored_lines += _restored
            completeness_details.append({
                "page_no": page["page_no"],
                "rendered_letters": _rendered_n,
                "checkpoint_letters": _checkpoint_n,
                "restored_lines": _restored})
        if any(_block_has_readable(b) for b in new_blocks):
            new_blocks = [
                b for b in new_blocks
                if b.get("kind") != "unreadable"
                and "OCR unclear" not in (b.get("text") or "")
                and UNREADABLE_PAGE not in (b.get("text") or "")]
        elif any((r.get("w") or 0) * (r.get("h") or 0) >= 8000
                 for r in page.get("images") or []):
            # Illustration page with no readable text: keep the
            # preserved image, drop junk text, no marker.  (v16:
            # a small/blank region must not suppress the marker
            # on a garbage-only page cleaned to empty.)
            new_blocks = []
        else:
            # Truly empty/garbage page: one honest marker.
            new_blocks = [_unclear_marker(page["page_no"])]
        unclear_markers += sum(
            1 for b in new_blocks if b.get("kind") == "unreadable")
        if any(b.get("kind") == "unreadable" for b in new_blocks):
            unclear_pages.append(page["page_no"])
        page["blocks"] = new_blocks
    if log:
        log(f"OCR unclear: {unclear_markers} marker(s) on page(s) "
            f"{unclear_pages[:40]}"
            + (f" (+{len(unclear_pages) - 40} more)"
               if len(unclear_pages) > 40 else "")
            + f"; best OCR kept on {len(best_ocr_kept_pages)} "
              f"readable chart/table page(s) "
              f"{best_ocr_kept_pages[:40]}")
        log(f"Completeness restored: "
            f"{len(completeness_restored_pages)} fragment "
            f"page(s) {completeness_restored_pages[:40]}"
            + (f" (+{len(completeness_restored_pages) - 40} more)"
               if len(completeness_restored_pages) > 40 else "")
            + f"; {completeness_restored_lines} missing line(s) "
              "restored from checkpoint OCR "
              "(page: rendered/checkpoint letters, +lines) "
            + ", ".join(
                f"{d['page_no']}: {d['rendered_letters']}/"
                f"{d['checkpoint_letters']}, "
                f"+{d['restored_lines']}"
                for d in completeness_details[:40]))
    # v27 final sweep: completeness-restored lines must not
    # reintroduce the running title.
    running_title_stripped += strip_running_title_blocks(
        prepared, header_title, clean_title,
        source_kind=source_kind)
    if log and running_title_stripped:
        log(f"Running title stripped from body on "
            f"{running_title_stripped} page(s) "
            f"(benchmark header already shows it)")
    # .44 completeness audit: rendered vs checkpoint chars/page.
    _audit = []
    for page in prepared:
        if page["page_no"] <= 4 or page["is_contents"]:
            continue
        _chk = _completeness_count(page.get("text") or "")
        _ren = _completeness_count("\n".join(
            _block_text(b) for b in page["blocks"]
            if b.get("kind") != "unreadable"))
        if _chk >= 120:
            _audit.append({"page_no": page["page_no"],
                           "checkpoint_letters": _chk,
                           "rendered_letters": _ren,
                           "ratio": round(_ren / _chk, 3)})
    _ratios = sorted(a["ratio"] for a in _audit)
    _below = [a for a in _audit if a["ratio"] < 0.85]
    completeness_audit = {
        "pages_audited": len(_audit),
        "median_ratio": (_ratios[len(_ratios) // 2]
                         if _ratios else None),
        "pages_below_85pct": [a["page_no"] for a in _below],
        "worst": sorted(_audit, key=lambda a: a["ratio"])[:20],
    }
    if log and _audit:
        log(f"Completeness audit: median rendered/checkpoint "
            f"{completeness_audit['median_ratio']:.0%} over "
            f"{len(_audit)} body page(s); {len(_below)} page(s) "
            f"below 85% {[a['page_no'] for a in _below[:30]]}"
            + (f" (+{len(_below) - 30} more)"
               if len(_below) > 30 else "")
            + "; worst "
            + ", ".join(
                f"{a['page_no']}: {a['rendered_letters']}/"
                f"{a['checkpoint_letters']} ({a['ratio']:.0%})"
                for a in completeness_audit["worst"][:10]))
    # --- Layout v8: DOCX-first benchmark typeset -----------------
    # v1-v7 drew text with PyMuPDF insert_text, which does NO
    # OpenType shaping: every Telugu conjunct broke apart and the
    # virama showed explicitly (.19 sample junk).  v8 builds a DOCX
    # and converts with LibreOffice -- the same shaping engine as
    # the Muse benchmark and the main Telugu-book PDF.
    from .typed_docx import render_typed_pdf
    for i, page in enumerate(prepared):
        page["idx"] = i
    rendered = render_typed_pdf(
        prepared, output_path, clean_title, chapters, printed,
        index_of_page_no, contents_idx, cover_idx, log=log,
        source_kind=source_kind, header_title=header_title)
    stats = {"bytes": rendered["bytes"],
             "pages": rendered["pages"],
             "renderer_version": TYPED_RENDERER_VERSION,
             "layout": "benchmark-a4-serif-docx-v27",
             "header_title": header_title,
             "running_title_stripped_pages":
                 running_title_stripped,
             "completeness_restored_pages":
                 completeness_restored_pages,
             "completeness_restored_lines":
                 completeness_restored_lines,
             "completeness_details": completeness_details,
             "completeness_audit": completeness_audit,
             "shaping": "libreoffice-docx",
             "garbage_blocks_marked": garbage_blocks,
             "readable_lines_kept": readable_lines_kept,
             "unclear_markers": unclear_markers,
             "unclear_pages": unclear_pages,
             "best_ocr_kept_pages": best_ocr_kept_pages,
             "dedupe_removed": dedupe_removed,
             "images_preserved": total_images,
             "tables_preserved": total_tables,
             "image_pages": len(images_by_page),
             "images_by_page": images_by_page,
             "suppressed_blocks_in_images": suppressed_blocks,
             "ocr_quality": ocr_quality,
             "body_size": 14.0,
             "page_body_sizes": rendered["page_body_sizes"],
             "fit_scale": rendered["fit_scale"],
             "dense_shrink_scale":
                 rendered.get("dense_shrink_scale", 1.0),
             "two_column_pages": sum(1 for p in prepared
                                     if p["two_columns"]),
             "index_entries": rendered["index_entries"],
             "heading_entries": rendered["heading_entries"],
             "contents_links": rendered["contents_links"],
             "contents_page": (prepared[contents_idx]["page_no"]
                               if contents_idx is not None else None),
             "fallback_pages": fallback_pages,
             "page_count_matches": rendered["page_count_matches"]}
    if log:
        log(f"Fresh typed PDF (DOCX-first, LibreOffice Telugu "
            f"shaping, renderer v{TYPED_RENDERER_VERSION}): "
            f"{stats['pages']} A4 page(s), benchmark serif layout, "
            f"{garbage_blocks} garbage block(s) cleaned to "
            f"{readable_lines_kept} readable line(s), "
            f"{unclear_markers} unclear marker(s), "
            f"{len(completeness_restored_pages)} completeness-"
            f"restored fragment page(s), "
            f"{dedupe_removed} duplicate line(s) removed at render, "
            f"{total_images} image/diagram region(s) + "
            f"{total_tables} table region(s) preserved on "
            f"{len(images_by_page)} page(s), "
            f"{stats['index_entries']} clickable index entries, "
            f"{rendered['contents_links']} contents link(s), "
            f"OCR quality {ocr_quality['verdict']} "
            f"({len(bad_pages)} bad, {len(warn_pages)} warn), "
            f"{rendered['bytes']} bytes")
    return stats
