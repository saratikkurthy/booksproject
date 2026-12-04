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


def _decorate_paragraph(paragraph, bottom_border=False, shading=None,
                        border_color="B7791F", left_border=False,
                        all_borders=False):
    from docx.oxml.ns import qn
    p_pr = paragraph._p.get_or_add_pPr()
    if shading:
        shd = p_pr.makeelement(qn("w:shd"), {
            qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): shading})
        p_pr.append(shd)
    sides = []
    if all_borders:
        sides = ["top", "left", "bottom", "right"]
    else:
        if bottom_border:
            sides.append("bottom")
        if left_border:
            sides.append("left")
    if sides:
        borders = p_pr.makeelement(qn("w:pBdr"), {})
        for side in sides:
            borders.append(borders.makeelement(qn(f"w:{side}"), {
                qn("w:val"): "single",
                qn("w:sz"): "14" if side == "left" and not all_borders else "8",
                qn("w:space"): "8" if side == "left" else "4",
                qn("w:color"): border_color}))
        p_pr.append(borders)


def _set_cell_shading(cell, color):
    from docx.oxml.ns import qn
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.makeelement(qn("w:shd"), {
        qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): color})
    tc_pr.append(shd)


def _set_cell_borders(cell, color="B7791F", size="8"):
    from docx.oxml.ns import qn
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.makeelement(qn("w:tcBorders"), {})
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(borders.makeelement(qn(f"w:{side}"), {
            qn("w:val"): "single", qn("w:sz"): size,
            qn("w:space"): "0", qn("w:color"): color}))
    tc_pr.append(borders)


def _set_cell_margins(cell, top=100, bottom=100, left=160, right=160):
    from docx.oxml.ns import qn
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.makeelement(qn("w:tcMar"), {})
    for side, value in (("top", top), ("bottom", bottom),
                        ("left", left), ("right", right)):
        margins.append(margins.makeelement(qn(f"w:{side}"), {
            qn("w:w"): str(value), qn("w:type"): "dxa"}))
    tc_pr.append(margins)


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
        WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT,
        WD_TAB_LEADER)
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)  # A4
    section.top_margin = section.bottom_margin = Cm(1.7)
    section.left_margin = section.right_margin = Cm(1.8)
    section.different_first_page_header_footer = True  # clean cover page

    # Ask Word/LibreOffice to update fields (TOC + page numbers) on open.
    settings = doc.settings.element
    update = settings.makeelement(qn("w:updateFields"), {qn("w:val"): "true"})
    settings.append(update)

    normal = doc.styles["Normal"]
    normal.font.name = telugu_font
    normal.font.size = Pt(12.5)
    normal.paragraph_format.line_spacing = 1.55
    normal.paragraph_format.space_after = Pt(9)
    for style_name, size in (("Heading 1", 19), ("Heading 2", 15), ("Heading 3", 12)):
        style = doc.styles[style_name]
        style.font.name = telugu_font
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string("5B2C1A")
        style.paragraph_format.space_before = Pt(16 if size > 15 else 14)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.line_spacing = 1.35

    # Header + footer page number
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_run(header_p.add_run(title), telugu_font, 8.5, italic=True, color="8A4B12")
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_run(footer_p.add_run("—  "), telugu_font, 9, color="8A4B12")
    _add_field(footer_p, "PAGE", "1")
    _set_run(footer_p.add_run("  —"), telugu_font, 9, color="8A4B12")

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

    def section_label(text, shading="F3E2C7", color="6B3410"):
        p = para(text, size=12.5, bold=True, color=color,
                 space_before=14, space_after=6)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.left_indent = Cm(0.25)
        p.paragraph_format.line_spacing = Pt(23)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        _decorate_paragraph(p, shading=shading, left_border=True,
                            border_color="B7791F")
        return p

    # Colourful cover page. A shaded, bordered table renders reliably
    # in both Word and LibreOffice (unlike floating shapes), and the
    # first chapter image becomes the cover art when one is available.
    unreadable = sum(1 for v in verses if v.is_unreadable)
    cover_image = next(
        (v.image_path for v in verses
         if v.image_path and Path(v.image_path).exists()), None)
    cover = doc.add_table(rows=1, cols=1)
    cover.autofit = False
    cover.columns[0].width = Cm(17.4)
    cover.rows[0].height = Cm(24.4)
    cell = cover.cell(0, 0)
    cell.width = Cm(17.4)
    _set_cell_shading(cell, "4A1F16")
    _set_cell_borders(cell, color="D9A441", size="18")
    _set_cell_margins(cell, top=300, bottom=300, left=520, right=520)
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    def cover_para(text="", size=12, bold=False, italic=False,
                   color="FFF7E6", space_before=0, space_after=8):
        p = cell.paragraphs[0] if not cell.paragraphs[0].runs and not text else cell.add_paragraph()
        # The first call reuses the cell's empty paragraph; later calls
        # append. If the first text is empty, still append after it.
        if text and cell.paragraphs[0].runs and p is cell.paragraphs[0]:
            p = cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.35
        if text:
            _set_run(p.add_run(text), telugu_font, size, bold, italic,
                     color=color)
        return p

    cover_para("॥  శ్రీ  ॥", size=16, bold=True, color="F6C453", space_after=18)
    cover_para("సంస్కృతం · హిందీ నుండి తెలుగులోకి", size=12,
               color="F3D9A4", space_after=16)
    cover_para(title, size=30, bold=True, color="FFF7E6", space_after=14)
    cover_para("◆  ◆  ◆", size=12, color="D9A441", space_after=14)
    cover_para("తెలుగు లిపి · ప్రతిపదార్థం · తాత్పర్యం · వివరణం",
               size=15, bold=True, color="F6C453", space_after=20)
    if cover_image:
        image_p = cell.add_paragraph()
        image_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_p.paragraph_format.space_after = Pt(18)
        image_p.add_run().add_picture(cover_image, width=Inches(4.45))
    cover_para(
        f"మొత్తం శ్లోకాలు: {len(verses)}"
        + (f"  ·  చదవలేనివి: {unreadable}" if unreadable else ""),
        size=11.5, color="FFF7E6", space_after=12)
    cover_para(LBL_DRAFT, size=9.5, italic=True, color="EAD9C2",
               space_after=6)

    # Table of contents: real TOC field + clickable placeholder entries.
    toc_heading = para(LBL_TOC, size=21, bold=True, color="FFF7E6",
                       space_after=16)
    toc_heading.paragraph_format.left_indent = Cm(0.3)
    toc_heading.paragraph_format.line_spacing = Pt(36)
    toc_heading.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    toc_heading.paragraph_format.page_break_before = True
    toc_heading.paragraph_format.space_before = Pt(6)
    _decorate_paragraph(toc_heading, shading="6B3410", bottom_border=True,
                        border_color="D9A441")
    toc_para = doc.add_paragraph()
    _add_field(toc_para, 'TOC \\o "1-1" \\h \\z \\u')
    for chapter in chapters:
        entry = doc.add_paragraph()
        entry.paragraph_format.space_after = Pt(11)
        entry.paragraph_format.line_spacing = 1.3
        entry.paragraph_format.tab_stops.add_tab_stop(
            Cm(17.2), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        label = chapter.title_telugu + chapter_verse_range(chapter, verses)
        _add_internal_hyperlink(entry, chapter.bookmark, label, telugu_font)
        page_no = (toc_page_numbers or {}).get(chapter.bookmark)
        _set_run(entry.add_run(f"\t{page_no if page_no else ''}"), telugu_font, 12)
    doc.add_page_break()

    # Chapters and verses, in the required per-verse order.
    for chapter_pos, chapter in enumerate(chapters):
        heading = doc.add_heading(level=1)
        heading.paragraph_format.page_break_before = True
        heading.paragraph_format.space_before = Pt(6)
        heading.paragraph_format.space_after = Pt(16)
        heading.paragraph_format.line_spacing = Pt(36)
        heading.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        heading.paragraph_format.left_indent = Cm(0.3)
        _set_run(
            heading.add_run(chapter.title_telugu + chapter_verse_range(chapter, verses)),
            telugu_font, 20, bold=True, color="FFF7E6",
        )
        _decorate_paragraph(heading, shading="5B2C1A", bottom_border=True,
                            border_color="D9A441")
        _add_bookmark(heading, chapter.bookmark, chapter.index)
        if show_devanagari:
            para(chapter.title_devanagari, size=12, italic=True,
                 font=devanagari_font, lang="hi-IN")

        for verse in [v for v in verses if v.chapter_index == chapter.index]:
            v_heading = doc.add_heading(level=2)
            v_heading.paragraph_format.space_before = Pt(14)
            v_heading.paragraph_format.space_after = Pt(8)
            v_heading.paragraph_format.line_spacing = Pt(28)
            v_heading.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            v_heading.paragraph_format.left_indent = Cm(0.25)
            _set_run(v_heading.add_run(f"{LBL_VERSE} {verse.number}"),
                     telugu_font, 15.5, bold=True, color="5B2C1A")
            _decorate_paragraph(v_heading, shading="F3E2C7",
                                left_border=True, border_color="B7791F")

            if verse.is_unreadable:
                para(LBL_UNREADABLE, italic=True)
                continue

            # 1. Verse in Telugu lipi, as one readable card.
            verse_lines = [line.strip() for line in verse.telugu.splitlines()
                           if line.strip()]
            if verse_lines:
                verse_p = doc.add_paragraph()
                verse_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                verse_p.paragraph_format.space_before = Pt(6)
                verse_p.paragraph_format.space_after = Pt(12)
                verse_p.paragraph_format.line_spacing = 1.6
                verse_p.paragraph_format.keep_together = True
                for index, line in enumerate(verse_lines):
                    if index:
                        verse_p.add_run().add_break()
                    _set_run(verse_p.add_run(line), telugu_font, 14.5,
                             bold=True, color="3D2B1F")
                _decorate_paragraph(verse_p, shading="FBF3E4",
                                    all_borders=True, border_color="D9A441")
            if show_devanagari:
                for line in verse.devanagari.splitlines():
                    if line.strip():
                        para(line.strip(), size=12, italic=True,
                             align=WD_ALIGN_PARAGRAPH.CENTER,
                             font=devanagari_font, lang="hi-IN")

            if verse.status == "failed" and not verse.tatparyam:
                para(LBL_FAILED, italic=True)
                continue

            # 2. Pratipadartha as a two-column table: much easier to
            # scan than a dense semicolon paragraph.
            if verse.pratipadartha:
                section_label(LBL_PRATIPADARTHA)
                table = doc.add_table(rows=1, cols=2)
                table.autofit = False
                table.columns[0].width = Cm(4.4)
                table.columns[1].width = Cm(13.0)
                header = table.rows[0]
                # Repeat the header if the table crosses a page.
                tr_pr = header._tr.get_or_add_trPr()
                tr_pr.append(tr_pr.makeelement(qn("w:tblHeader"), {}))
                for cell, text in zip(header.cells, ("పదం", "అర్థం")):
                    _set_cell_shading(cell, "7A3418")
                    _set_cell_borders(cell, color="D9A441", size="6")
                    _set_cell_margins(cell, top=70, bottom=70)
                    hp = cell.paragraphs[0]
                    hp.paragraph_format.space_after = Pt(2)
                    hp.paragraph_format.line_spacing = 1.3
                    _set_run(hp.add_run(text), telugu_font, 11.5,
                             bold=True, color="FFF7E6")
                for index, wm in enumerate(verse.pratipadartha):
                    row = table.add_row()
                    shade = "FFFAF2" if index % 2 == 0 else "F7EBD7"
                    for cell, text, bold, color in (
                            (row.cells[0], wm.word, True, "5B2C1A"),
                            (row.cells[1], wm.meaning, False, "2B2118")):
                        _set_cell_shading(cell, shade)
                        _set_cell_borders(cell, color="E2C98F", size="4")
                        _set_cell_margins(cell, top=55, bottom=55)
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.space_after = Pt(2)
                        cp.paragraph_format.line_spacing = 1.35
                        _set_run(cp.add_run(text), telugu_font, 12,
                                 bold=bold, color=color)
            # 3. Tatparyam
            if verse.tatparyam:
                section_label(LBL_TATPARYAM, shading="DDEEE8",
                              color="14532D")
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Cm(0.3)
                p.paragraph_format.right_indent = Cm(0.3)
                p.paragraph_format.line_spacing = 1.6
                _set_run(p.add_run(verse.tatparyam), telugu_font, 12.5,
                         color="21312A")
                _decorate_paragraph(p, shading="EFF7F3", left_border=True,
                                    border_color="167A6B")
            # 4. Summary / vivaranam (longer than tatparyam, checked upstream)
            if verse.summary:
                section_label(LBL_SUMMARY, shading="FDEBC8",
                              color="6B3410")
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Cm(0.3)
                p.paragraph_format.right_indent = Cm(0.3)
                p.paragraph_format.line_spacing = 1.6
                _set_run(p.add_run(verse.summary), telugu_font, 12.5,
                         color="332619")
                _decorate_paragraph(p, shading="FFF9EC", left_border=True,
                                    border_color="D9A441")
            # 5. Image + Telugu caption
            if verse.image_path and Path(verse.image_path).exists():
                img_p = doc.add_paragraph()
                img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                img_p.paragraph_format.space_before = Pt(14)
                img_p.paragraph_format.space_after = Pt(6)
                img_p.add_run().add_picture(verse.image_path, width=Inches(5.5))
                if verse.image_caption:
                    caption_p = para(verse.image_caption, size=10.5,
                                     italic=True,
                                     align=WD_ALIGN_PARAGRAPH.CENTER,
                                     color="5B2C1A", space_after=4)
                    caption_p.paragraph_format.line_spacing = 1.3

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
