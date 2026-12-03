"""DOCX-first book assembly, then LibreOffice DOCX -> PDF.

Why DOCX first: Word/LibreOffice shape Telugu conjuncts correctly (the
virama is not shown as a separate mark). ReportLab does not shape Telugu
and is deliberately not used anywhere in this project.

Clickable TOC: a real Word TOC field (level 1 = chapters, with hyperlinks)
plus placeholder entries that are internal hyperlinks to chapter bookmarks.
The pipeline does a second pass with real page numbers read from the first
PDF's outline, so TOC page numbers match the actual PDF pages. Headings
also become PDF bookmarks in the LibreOffice conversion.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .models import Chapter, Verse

# Telugu UI labels
LBL_TOC = "విషయసూచిక"
LBL_VERSE = "శ్లోకం"
LBL_PRATIPADARTHA = "ప్రతిపదార్థం"
LBL_TATPARYAM = "తాత్పర్యం"
LBL_SUMMARY = "వివరణం"
LBL_UNREADABLE = "[మూలంలో ఈ శ్లోకం చదవలేకపోయాము / verse text not readable in source]"
LBL_FAILED = "[ఈ శ్లోకం అర్థం తయారుకాలేదు — retry చేయండి / generation failed, please retry]"
LBL_DRAFT = (
    "గమనిక: ఈ పుస్తకంలోని అర్థాలు, వివరణలు స్థానిక కంప్యూటర్ నమూనా "
    "తయారుచేసిన ముసాయిదా (draft). ప్రచురణకు ముందు పండితులచే సరిచూసుకోండి."
)


def _set_run(run, font: str, size_pt: float, bold=False, italic=False, lang="te-IN", color=None):
    from docx.oxml.ns import qn
    from docx.shared import Pt

    run.font.name = font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color:
        from docx.shared import RGBColor
        run.font.color.rgb = RGBColor.from_string(color)
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), font)
    # Complex-script size + language: required for correct Telugu shaping.
    sz_cs = r_pr.find(qn("w:szCs"))
    if sz_cs is None:
        sz_cs = r_pr.makeelement(qn("w:szCs"), {})
        r_pr.append(sz_cs)
    sz_cs.set(qn("w:val"), str(int(size_pt * 2)))
    lang_el = r_pr.find(qn("w:lang"))
    if lang_el is None:
        lang_el = r_pr.makeelement(qn("w:lang"), {})
        r_pr.append(lang_el)
    lang_el.set(qn("w:val"), lang)
    lang_el.set(qn("w:bidi"), lang)
    return run


def _add_field(paragraph, instr: str, placeholder: str = ""):
    """Insert a Word field (TOC, PAGE, ...) with placeholder text."""
    from docx.oxml.ns import qn

    def fld_char(kind):
        run = paragraph.add_run()
        el = run._element.makeelement(qn("w:fldChar"), {qn("w:fldCharType"): kind})
        run._element.append(el)
        return run

    fld_char("begin")
    run = paragraph.add_run()
    instr_el = run._element.makeelement(qn("w:instrText"), {qn("xml:space"): "preserve"})
    instr_el.text = f" {instr} "
    run._element.append(instr_el)
    fld_char("separate")
    if placeholder:
        paragraph.add_run(placeholder)
    fld_char("end")


def _add_bookmark(paragraph, name: str, bookmark_id: int):
    from docx.oxml.ns import qn

    p_el = paragraph._p
    start = p_el.makeelement(
        qn("w:bookmarkStart"), {qn("w:id"): str(bookmark_id), qn("w:name"): name}
    )
    end = p_el.makeelement(qn("w:bookmarkEnd"), {qn("w:id"): str(bookmark_id)})
    p_el.insert(0, start)
    p_el.append(end)


def _add_internal_hyperlink(paragraph, anchor: str, text: str, font: str, size_pt=12):
    from docx.oxml.ns import qn

    hyperlink = paragraph._p.makeelement(qn("w:hyperlink"), {qn("w:anchor"): anchor})
    run_el = paragraph._p.makeelement(qn("w:r"), {})
    hyperlink.append(run_el)
    paragraph._p.append(hyperlink)
    from docx.text.run import Run

    run = Run(run_el, paragraph)
    run.text = text
    _set_run(run, font, size_pt, color="5B2C1A")
    run.font.underline = False
    return run


def _decorate_paragraph(paragraph, bottom_border=False, shading=None):
    from docx.oxml.ns import qn
    p_pr = paragraph._p.get_or_add_pPr()
    if shading:
        shd = p_pr.makeelement(qn("w:shd"), {
            qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): shading})
        p_pr.append(shd)
    if bottom_border:
        borders = p_pr.makeelement(qn("w:pBdr"), {})
        bottom = borders.makeelement(qn("w:bottom"), {
            qn("w:val"): "single", qn("w:sz"): "8",
            qn("w:space"): "4", qn("w:color"): "B7791F"})
        borders.append(bottom)
        p_pr.append(borders)


def chapter_verse_range(chapter: Chapter, verses: list[Verse]) -> str:
    own = [v for v in verses if v.chapter_index == chapter.index]
    if not own:
        return ""
    if len(own) == 1:
        return f" ({LBL_VERSE} {own[0].number})"
    return f" (శ్లోకాలు {own[0].number}–{own[-1].number})"


def build_docx(
    chapters: list[Chapter],
    verses: list[Verse],
    output_path: Path,
    title: str,
    telugu_font: str = "Noto Sans Telugu",
    devanagari_font: str = "Noto Sans Devanagari",
    show_devanagari: bool = False,
    toc_page_numbers: dict[str, int] | None = None,
) -> Path:
    from docx import Document
    from docx.enum.text import (
        WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER)
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)  # A4
    section.top_margin = section.bottom_margin = Cm(2.0)
    section.left_margin = section.right_margin = Cm(2.2)

    # Ask Word/LibreOffice to update fields (TOC + page numbers) on open.
    settings = doc.settings.element
    update = settings.makeelement(qn("w:updateFields"), {qn("w:val"): "true"})
    settings.append(update)

    normal = doc.styles["Normal"]
    normal.font.name = telugu_font
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.45
    normal.paragraph_format.space_after = Pt(8)
    for style_name, size in (("Heading 1", 19), ("Heading 2", 15), ("Heading 3", 12)):
        style = doc.styles[style_name]
        style.font.name = telugu_font
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string("5B2C1A")
        style.paragraph_format.space_before = Pt(16 if size > 15 else 14)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.keep_with_next = True

    # Header + footer page number
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_run(header_p.add_run(title), telugu_font, 9, italic=True, color="777777")
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_field(footer_p, "PAGE", "1")

    def para(text="", size=12, bold=False, italic=False, align=None, font=None,
             lang="te-IN", color=None, space_before=None, space_after=None):
        p = doc.add_paragraph()
        if align is not None:
            p.alignment = align
        if space_before is not None:
            p.paragraph_format.space_before = Pt(space_before)
        if space_after is not None:
            p.paragraph_format.space_after = Pt(space_after)
        if text:
            _set_run(p.add_run(text), font or telugu_font, size, bold, italic,
                     lang, color=color)
        return p

    def section_label(text):
        p = para(text, size=12, bold=True, color="8A4B12",
                 space_before=12, space_after=4)
        p.paragraph_format.keep_with_next = True
        return p

    # Title page
    for _ in range(6):
        para()
    title_p = para(title, size=28, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
                   color="5B2C1A", space_after=14)
    _decorate_paragraph(title_p, bottom_border=True)
    para("తెలుగు లిపి · ప్రతిపదార్థం · తాత్పర్యం · వివరణం",
         size=14, align=WD_ALIGN_PARAGRAPH.CENTER, color="8A4B12",
         space_before=10, space_after=24)
    para(LBL_DRAFT, size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER,
         color="555555")
    unreadable = sum(1 for v in verses if v.is_unreadable)
    para(
        f"మొత్తం శ్లోకాలు: {len(verses)}"
        + (f" · చదవలేనివి: {unreadable}" if unreadable else ""),
        size=11, align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    doc.add_page_break()

    # Table of contents: real TOC field + clickable placeholder entries.
    toc_heading = para(LBL_TOC, size=20, bold=True, color="5B2C1A",
                       space_after=16)
    _decorate_paragraph(toc_heading, bottom_border=True)
    toc_para = doc.add_paragraph()
    _add_field(toc_para, 'TOC \\o "1-1" \\h \\z \\u')
    for chapter in chapters:
        entry = doc.add_paragraph()
        entry.paragraph_format.space_after = Pt(10)
        entry.paragraph_format.line_spacing = 1.3
        entry.paragraph_format.tab_stops.add_tab_stop(
            Cm(16.4), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        label = chapter.title_telugu + chapter_verse_range(chapter, verses)
        _add_internal_hyperlink(entry, chapter.bookmark, label, telugu_font)
        page_no = (toc_page_numbers or {}).get(chapter.bookmark)
        _set_run(entry.add_run(f"\t{page_no if page_no else ''}"), telugu_font, 12)
    doc.add_page_break()

    # Chapters and verses, in the required per-verse order.
    for chapter_pos, chapter in enumerate(chapters):
        heading = doc.add_heading(level=1)
        if chapter_pos:
            heading.paragraph_format.page_break_before = True
        _set_run(
            heading.add_run(chapter.title_telugu + chapter_verse_range(chapter, verses)),
            telugu_font, 19, bold=True, color="5B2C1A",
        )
        _decorate_paragraph(heading, bottom_border=True)
        _add_bookmark(heading, chapter.bookmark, chapter.index)
        if show_devanagari:
            para(chapter.title_devanagari, size=12, italic=True,
                 font=devanagari_font, lang="hi-IN")

        for verse in [v for v in verses if v.chapter_index == chapter.index]:
            v_heading = doc.add_heading(level=2)
            _set_run(v_heading.add_run(f"{LBL_VERSE} {verse.number}"),
                     telugu_font, 15, bold=True, color="5B2C1A")

            if verse.is_unreadable:
                para(LBL_UNREADABLE, italic=True)
                continue

            # 1. Verse in Telugu lipi
            for line in verse.telugu.splitlines():
                if line.strip():
                    verse_p = para(line.strip(), size=14, bold=True,
                                   align=WD_ALIGN_PARAGRAPH.CENTER,
                                   color="3D2B1F", space_before=4, space_after=4)
                    verse_p.paragraph_format.line_spacing = 1.5
                    _decorate_paragraph(verse_p, shading="FBF3E4")
            if show_devanagari:
                for line in verse.devanagari.splitlines():
                    if line.strip():
                        para(line.strip(), size=12, italic=True,
                             align=WD_ALIGN_PARAGRAPH.CENTER,
                             font=devanagari_font, lang="hi-IN")

            if verse.status == "failed" and not verse.tatparyam:
                para(LBL_FAILED, italic=True)
                continue

            # 2. Pratipadartha
            if verse.pratipadartha:
                section_label(LBL_PRATIPADARTHA)
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Cm(0.6)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                for i, wm in enumerate(verse.pratipadartha):
                    _set_run(p.add_run(wm.word), telugu_font, 12, bold=True)
                    sep = "; " if i < len(verse.pratipadartha) - 1 else "."
                    _set_run(p.add_run(f" — {wm.meaning}{sep} "), telugu_font, 12)
            # 3. Tatparyam
            if verse.tatparyam:
                section_label(LBL_TATPARYAM)
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                _set_run(p.add_run(verse.tatparyam), telugu_font, 12)
            # 4. Summary / vivaranam (longer than tatparyam, checked upstream)
            if verse.summary:
                section_label(LBL_SUMMARY)
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                _set_run(p.add_run(verse.summary), telugu_font, 12)
            # 5. Image + Telugu caption
            if verse.image_path and Path(verse.image_path).exists():
                img_p = doc.add_paragraph()
                img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                img_p.paragraph_format.space_before = Pt(14)
                img_p.paragraph_format.space_after = Pt(6)
                img_p.add_run().add_picture(verse.image_path, width=Inches(4.7))
                if verse.image_caption:
                    para(verse.image_caption, size=10, italic=True,
                         align=WD_ALIGN_PARAGRAPH.CENTER, color="555555",
                         space_after=16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def find_libreoffice() -> str | None:
    for candidate in (
        shutil.which("soffice"),
        shutil.which("libreoffice"),
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


TELUGU_FONT_FALLBACKS = (
    "Noto Sans Telugu",
    "Kohinoor Telugu",
    "Telugu Sangam MN",
    "Noto Serif Telugu",
)


def _install_bundled_telugu_fonts() -> None:
    """Install bundled static Noto Sans Telugu fonts where LibreOffice looks.

    The Homebrew/Google Fonts download is a variable font, which
    LibreOffice on macOS may ignore entirely; static Regular/Bold files
    in the user Fonts folder (and LibreOffice's own fonts folder) are
    picked up reliably.
    """
    if sys.platform != "darwin":
        return
    bundled = Path(__file__).parent / "fonts"
    targets = [
        Path.home() / "Library/Fonts",
        Path.home() / "Library/Application Support/LibreOffice/4/user/fonts",
    ]
    # A variable-font download of the same family can shadow the static
    # files in LibreOffice; disable it (rename, never delete).
    user_fonts = Path.home() / "Library/Fonts"
    if user_fonts.exists():
        for variable in user_fonts.glob("NotoSansTelugu*[*]*.ttf"):
            try:
                variable.rename(variable.with_suffix(".ttf.disabled"))
            except OSError:
                pass
    for font in bundled.glob("NotoSansTelugu-*.ttf"):
        for target in targets:
            try:
                target.mkdir(parents=True, exist_ok=True)
                dest = target / font.name
                if not dest.exists() or dest.stat().st_size != font.stat().st_size:
                    shutil.copyfile(font, dest)
            except OSError:
                pass


def _pdf_has_telugu_font(pdf_path: Path) -> bool:
    """True when a Telugu-capable font is embedded in the PDF.

    Without one, LibreOffice substitutes a Latin font and Telugu glyphs
    render invisible (only punctuation shows), even though the DOCX is
    correct in Word.
    """
    try:
        data = pdf_path.read_bytes()
    except OSError:
        return False
    return any(marker in data for marker in (b"Telugu", b"Kohinoor", b"Sangam"))


def _docx_with_font(src: Path, dst: Path, old_font: str, new_font: str) -> Path:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith("word/") and item.filename.endswith(".xml"):
                data = data.replace(old_font.encode(), new_font.encode())
            zout.writestr(item, data)
    return dst


def _run_libreoffice(soffice: str, docx_path: Path, output_pdf: Path) -> Path:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf",
         "--outdir", str(output_pdf.parent), str(docx_path)],
        capture_output=True, text=True, timeout=1800,
    )
    produced = output_pdf.parent / (docx_path.stem + ".pdf")
    if proc.returncode != 0 or not produced.exists():
        raise RuntimeError(
            f"LibreOffice conversion failed: {proc.stdout} {proc.stderr}".strip()[:800]
        )
    if produced != output_pdf:
        produced.replace(output_pdf)
    return output_pdf


def convert_docx_to_pdf(
    docx_path: Path,
    output_pdf: Path,
    telugu_font: str = "Noto Sans Telugu",
) -> Path:
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError(
            "LibreOffice not found (needed for correct Telugu shaping in PDF). "
            "Install it from libreoffice.org or: brew install --cask libreoffice"
        )
    _install_bundled_telugu_fonts()
    _run_libreoffice(soffice, docx_path, output_pdf)
    if _pdf_has_telugu_font(output_pdf):
        return output_pdf
    # LibreOffice could not see the configured Telugu font (Word falls
    # back, LibreOffice substitutes a Latin font and Telugu disappears).
    # Retry the PDF only with other Telugu fonts; the DOCX stays as-is.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for fallback in TELUGU_FONT_FALLBACKS:
            if fallback == telugu_font:
                continue
            alt_docx = _docx_with_font(
                docx_path, tmp_dir / docx_path.name, telugu_font, fallback)
            alt_pdf = tmp_dir / output_pdf.name
            _run_libreoffice(soffice, alt_docx, alt_pdf)
            if _pdf_has_telugu_font(alt_pdf):
                shutil.copyfile(alt_pdf, output_pdf)
                return output_pdf
    raise RuntimeError(
        "LibreOffice cannot see any Telugu font "
        f"({', '.join(TELUGU_FONT_FALLBACKS)}), so Telugu glyphs would be "
        "invisible in the PDF. Install a static Noto Sans Telugu font "
        "(Regular + Bold) in /Library/Fonts, restart LibreOffice, and retry. "
        "The Word document is unaffected."
    )


def pdf_outline_pages(pdf_path: Path) -> dict[str, int]:
    """Heading title -> 1-based page, from the PDF outline (bookmarks)."""
    try:
        import fitz
    except ImportError:
        return {}
    pages: dict[str, int] = {}
    with fitz.open(pdf_path) as doc:
        for _level, title, page in doc.get_toc(simple=True):
            pages.setdefault(title.strip(), page)
    return pages
