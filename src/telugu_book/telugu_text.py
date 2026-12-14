"""Plain Telugu scanned-PDF -> text conversion helpers.

This is deliberately NOT the verse/translation book mode: a scanned
Telugu PDF is OCR'd page by page (Tesseract ``tel``) and rebuilt as
one searchable PDF that looks like the original scan, plus plain TXT
as a small secondary download.  Page order is preserved,
headings/paragraphs are kept as far as OCR layout allows, and
unreadable pages are marked honestly in place.  No translation,
pratipadartha, introduction or generated images.

The primary output is a searchable PDF that looks like the original
scan (page images re-encoded compressed, so usually smaller than the
source) with an invisible OCR text layer placed on the printed lines
(Tesseract TSV boxes), so selectable Telugu copies in reading order.
There is no secondary plain-text PDF or Word output.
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
