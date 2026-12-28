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

from . import APP_BUILD
from .models import Chapter, Verse
from .prose_text import is_tiny_noncontent

# Telugu UI labels
LBL_TOC = "విషయ సూచిక"
LBL_INTRO = "పుస్తక పరిచయం"
LBL_VERSE = "శ్లోకం"
LBL_PRATIPADARTHA = "ప్రతిపదార్థం"
LBL_TATPARYAM = "తాత్పర్యం"
LBL_SUMMARY = "వివరణ"
LBL_BHAVAM = "భావం"
LBL_NOTE = "గమనిక"
LBL_GLOSSARY = "పదకోశం (Glossary)"
LBL_UNREADABLE = "[మూలంలో ఈ శ్లోకం చదవలేకపోయాము / verse text not readable in source]"
LBL_FAILED = "[ఈ శ్లోకం అర్థం తయారుకాలేదు — retry చేయండి / generation failed, please retry]"
LBL_DRAFT = (
    "గమనిక: ఈ పుస్తకంలోని అర్థాలు, వివరణలు స్థానిక కంప్యూటర్ నమూనా "
    "తయారుచేసిన ముసాయిదా (draft). ప్రచురణకు ముందు పండితులచే సరిచూసుకోండి."
)
LBL_UNREADABLE_PROSE = "[మూలంలో ఈ భాగం చదవలేకపోయాము / text not readable in source]"
LBL_FAILED_PROSE = "[ఈ భాగం అనువాదం తయారుకాలేదు — retry చేయండి / translation failed, please retry]"
LBL_DRAFT_PROSE = (
    "గమనిక: ఈ తెలుగు అనువాదం స్థానిక కంప్యూటర్ నమూనా తయారుచేసిన "
    "ముసాయిదా (draft). ప్రచురణకు ముందు సరిచూసుకోండి."
)
_TELUGU_DIGITS = str.maketrans("0123456789", "౦౧౨౩౪౫౬౭౮౯")
_ORDINALS = {
    1: "మొదటి", 2: "రెండో", 3: "మూడో", 4: "నాల్గో", 5: "ఐదో",
    6: "ఆరో", 7: "ఏడో", 8: "ఎనిమిదో", 9: "తొమ్మిదో", 10: "పదో",
    11: "పదకొండో", 12: "పన్నెండో", 13: "పదమూడో", 14: "పద్నాలుగో",
    15: "పదిహేనో", 16: "పదహారో", 17: "పదిహేడో", 18: "పద్దెనిమిదో",
}


def telugu_number(value) -> str:
    return str(value).translate(_TELUGU_DIGITS)


def chapter_ordinal(index: int) -> str:
    return _ORDINALS.get(index, f"{telugu_number(index)}వ")


def chapter_label(chapter: Chapter, verses: list[Verse],
                  source_language: str = "sanskrit",
                  prose: bool | None = None) -> str:
    own = [v for v in verses if v.chapter_index == chapter.index]
    label = f"{chapter_ordinal(chapter.index)} అధ్యాయం"
    if prose is None:
        prose = source_language in {"hindi", "english"} or any(
            v.kind == "paragraph" for v in own)
    if prose:
        title = (chapter.title_translation or chapter.title_telugu or "").strip()
        # Drop a leading "Chapter 1:" / "अध्याय १:" prefix; the ordinal
        # already says it. A bare chapter heading adds nothing.
        for separator in (":", "—", "–", "-"):
            if separator in title:
                prefix, suffix = title.split(separator, 1)
                if len(prefix.split()) <= 4 and suffix.strip():
                    title = suffix.strip()
                break
        if title and title.lower().split()[0] not in {
                "chapter", "part", "book", "section", "अध्याय", "भाग",
                "అధ్యాయం", "భాగం"}:
            label += f" — {title}"
        if own:
            label += f" ({len(own)} పేరాలు)"
        return label
    subtitle = chapter.subtitle_telugu
    if source_language == "telugu" and not subtitle:
        title = (chapter.title_telugu or chapter.title_source or "").strip()
        # A meaningful Telugu heading names the chapter; a bare
        # "అధ్యాయం" heading adds nothing beyond the ordinal.
        if title and title not in {"అధ్యాయం", "అధ్యాయము"}:
            subtitle = title
    if subtitle:
        label += f" — {subtitle}"
    if own:
        label += f" ({len(own)} శ్లోకాలు)"
    return label


def chapter_verse_range(chapter: Chapter, verses: list[Verse]) -> str:
    # Kept for compatibility; Muse-style TOC uses verse counts.
    own = [v for v in verses if v.chapter_index == chapter.index]
    return f" ({len(own)} శ్లోకాలు)" if own else ""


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
        qn("w:bookmarkStart"), {qn("w:id"): str(bookmark_id), qn("w:name"): name})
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
    _set_run(run, font, size_pt, color="1F4E79")
    run.font.underline = True
    return run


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


def build_docx(
    chapters: list[Chapter],
    verses: list[Verse],
    output_path: Path,
    title: str,
    telugu_font: str = "Noto Serif Telugu",
    devanagari_font: str = "Noto Serif Devanagari",
    show_devanagari: bool = True,
    toc_page_numbers: dict[str, int] | None = None,
    subtitle: str = "",
    source_note: str = "",
    introduction: str = "",
    cover_image: str = "",
    source_language: str = "sanskrit",
    glossary_entries=None,
    prose: bool | None = None,
    show_timestamps: bool = False,
    design: dict | None = None,
    print_options: dict | None = None,
    index_entries=None,
    bibliography=None,
    footnotes=None,
) -> Path:
    """Muse-style A4 book: cover, title page, introduction, TOC, then
    Devanagari + Telugu lipi + pratipadartha + tatparyam + vivaranam +
    bhavam (+ honesty note) for every verse, pictures at suitable scenes."""
    # Defensive: never emit a TOC entry / blank heading for a chapter
    # whose verses were cut by a page range or verse cap.
    retained_chapters = {v.chapter_index for v in verses}
    chapters = [c for c in chapters if c.index in retained_chapters]
    if prose is None:
        prose = source_language in {"hindi", "english"} or any(
            v.kind == "paragraph" for v in verses)
    telugu_source = source_language == "telugu" and not prose
    _design = design or {}
    _colors = _design.get("colors") or {}
    def _col(key, default):
        v=str(_colors.get(key) or default).lstrip("#")
        return v if len(v)==6 else default
    _cover_bg=_col("cover_background", _col("background","0B3556"))
    _cover_accent=_col("cover_accent", _col("accent","F6C453"))
    _cover_border=_col("cover_border", _col("border","D9A441"))
    _heading_color=_col("heading","6B3410")
    _margins=_design.get("margins_cm") or {}
    _print=(print_options or {}).get("options") or print_options or {}
    _fb=_design.get("front_back_matter") or {}
    _front_back=_fb.get("sections") or _fb
    from docx import Document
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import (
        WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER)
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)  # A4
    _pm=_print.get("margins_mm") or {}
    def _margin_cm(key, default):
        if isinstance(_pm, dict) and _pm.get(key) is not None:
            return Cm(max(0.5, float(_pm[key])/10))
        return Cm(float(_margins.get(key) or default))
    section.top_margin=_margin_cm("top",1.9); section.bottom_margin=_margin_cm("bottom",1.9)
    section.left_margin=_margin_cm("left",1.8); section.right_margin=_margin_cm("right",1.8)
    if _print.get("page_size")=="A5":
        section.page_width, section.page_height = Cm(14.8), Cm(21.0)
    elif _print.get("page_size")=="Letter":
        section.page_width, section.page_height = Cm(21.59), Cm(27.94)
    section.different_first_page_header_footer = True

    settings = doc.settings.element
    update = settings.makeelement(qn("w:updateFields"), {qn("w:val"): "true"})
    settings.append(update)

    normal = doc.styles["Normal"]
    normal.font.name = telugu_font
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.55
    normal.paragraph_format.space_after = Pt(8)
    for style_name, size in (("Heading 1", 17), ("Heading 2", 13), ("Heading 3", 12)):
        style = doc.styles[style_name]
        style.font.name = telugu_font
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(_heading_color)
        style.paragraph_format.space_before = Pt(14)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.line_spacing = 1.35

    _hf=_design.get("header_footer") or {}
    _hf_style=_hf.get("style") or "page_only"
    if _hf_style in {"title_and_page","chapter_and_page"}:
        header_p=section.header.paragraphs[0]
        header_p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        _set_run(header_p.add_run(title), telugu_font, 9, italic=True)
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if _hf_style != "none":
        _add_field(footer_p, "PAGE", "1")

    def para(text="", size=12, bold=False, italic=False, align=None, font=None,
             lang="te-IN", color=None, space_before=None, space_after=8,
             line_spacing=1.55, keep_with_next=False):
        p = doc.add_paragraph()
        if align is not None:
            p.alignment = align
        if space_before is not None:
            p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = line_spacing
        p.paragraph_format.keep_with_next = keep_with_next
        if text:
            _set_run(p.add_run(text), font or telugu_font, size, bold, italic,
                     lang, color=color)
        return p

    def labelled(label, text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.line_spacing = 1.55
        _set_run(p.add_run(f"{label}: "), telugu_font, 12, bold=True)
        _set_run(p.add_run(text), telugu_font, 12)
        return p

    # ---- Cover: navy/gold with dedicated cover art -----------------------
    cover_path = cover_image or next(
        (v.image_path for v in verses
         if v.image_path and Path(v.image_path).exists()), "")
    cover = doc.add_table(rows=1, cols=1)
    cover.autofit = False
    cover.columns[0].width = Cm(17.4)
    cover.rows[0].height = Cm(25.8)
    cell = cover.cell(0, 0)
    cell.width = Cm(17.4)
    _set_cell_shading(cell, _cover_bg)
    _set_cell_borders(cell, color=_cover_border, size="12")
    _set_cell_margins(cell, top=180, bottom=180, left=260, right=260)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    def cover_para(text="", size=12, bold=False, italic=False,
                   color="FFF7E6", space_before=0, space_after=8):
        p = cell.paragraphs[0] if not cell.paragraphs[0].runs else cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.35
        if text:
            _set_run(p.add_run(text), telugu_font, size, bold, italic, color=color)
        return p

    if not prose:
        cover_para("॥ శ్రీగణేశాయ నమః ॥", size=12, bold=True,
                   color=_cover_accent, space_after=10)
    cover_para(title, size=34, bold=True, color=_cover_accent, space_after=8)
    cover_para("తెలుగు అనువాదం" if prose else
               "ప్రతిపదార్థ — తాత్పర్య — వివరణ — భావ సహితం",
               size=12.5, bold=True, space_after=14)
    if cover_path and Path(cover_path).exists():
        image_p = cell.add_paragraph()
        image_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_p.paragraph_format.space_after = Pt(14)
        image_p.add_run().add_picture(cover_path, height=Inches(6.2))
    if subtitle:
        cover_para(subtitle, size=12.5, bold=True, color=_cover_accent, space_after=6)

    # ---- Title page -------------------------------------------------------
    title_p = para(title, size=20, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
                   space_before=72, space_after=14)
    title_p.paragraph_format.page_break_before = True
    if subtitle:
        para(subtitle, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=28)
    para("తెలుగు అనువాదం" if prose else
         "మూలము — ప్రతిపదార్థము — తాత్పర్యము — వివరణ — భావము సహితం",
         size=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=42)
    if source_note:
        para(source_note, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18)
    para(LBL_DRAFT_PROSE if prose else LBL_DRAFT, size=10.5, italic=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

    for _key in ("dedication","preface"):
        _sec=_front_back.get(_key) or {}
        if _sec.get("enabled") and (_sec.get("text") or "").strip():
            _h=doc.add_heading(level=1); _h.paragraph_format.page_break_before=True
            _set_run(_h.add_run(_sec.get("title") or _key.title()), telugu_font,17,bold=True,color=_heading_color)
            for _block in str(_sec["text"]).split("\n\n"):
                if _block.strip(): para(_block.strip(), size=12, space_after=10)
    # ---- Introduction -----------------------------------------------------
    if introduction:
        heading = doc.add_heading(level=1)
        heading.paragraph_format.page_break_before = True
        _set_run(heading.add_run(LBL_INTRO), telugu_font, 17, bold=True,
                 color=_heading_color)
        _add_bookmark(heading, "introduction", 9000)
        for block in introduction.split("\n\n"):
            block = block.strip()
            if block:
                p = para(block, size=12, space_after=10)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # ---- Table of contents ------------------------------------------------
    toc_heading = doc.add_heading(level=1)
    toc_heading.paragraph_format.page_break_before = True
    _set_run(toc_heading.add_run(LBL_TOC), telugu_font, 17, bold=True,
             color=_heading_color)
    toc_para = doc.add_paragraph()
    _add_field(toc_para, 'TOC \\o "1-1" \\h \\z \\u')
    if introduction:
        entry = doc.add_paragraph()
        entry.paragraph_format.space_after = Pt(10)
        entry.paragraph_format.tab_stops.add_tab_stop(
            Cm(17.2), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        _add_internal_hyperlink(entry, "introduction", LBL_INTRO, telugu_font)
        page_no = (toc_page_numbers or {}).get("introduction")
        _set_run(entry.add_run(f"\t{page_no if page_no else ''}"), telugu_font, 12)
    for chapter in chapters:
        entry = doc.add_paragraph()
        entry.paragraph_format.space_after = Pt(10)
        entry.paragraph_format.line_spacing = 1.35
        entry.paragraph_format.tab_stops.add_tab_stop(
            Cm(17.2), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        _add_internal_hyperlink(
            entry, chapter.bookmark,
            chapter_label(chapter, verses, source_language, prose=prose), telugu_font)
        page_no = (toc_page_numbers or {}).get(chapter.bookmark)
        _set_run(entry.add_run(f"\t{page_no if page_no else ''}"), telugu_font, 12)

    # ---- Chapters and verses ----------------------------------------------
    for chapter in chapters:
        heading = doc.add_heading(level=1)
        heading.paragraph_format.page_break_before = True
        heading.paragraph_format.space_before = Pt(6)
        heading.paragraph_format.space_after = Pt(14)
        _set_run(heading.add_run(
            chapter_label(chapter, verses, source_language, prose=prose)),
                 telugu_font, 17, bold=True, color=_heading_color)
        _add_bookmark(heading, chapter.bookmark, chapter.index)
        if telugu_source and chapter.invocation_telugu:
            para(chapter.invocation_telugu, size=12,
                 align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
        elif chapter.invocation_devanagari:
            para(chapter.invocation_devanagari, size=12,
                 align=WD_ALIGN_PARAGRAPH.CENTER, font=devanagari_font,
                 lang="hi-IN", space_after=4)
            para(chapter.invocation_telugu, size=12,
                 align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
        if not prose and not telugu_source and show_devanagari \
                and chapter.title_devanagari:
            para(f"{chapter.title_devanagari} · {chapter.title_telugu}",
                 size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

        for verse in [v for v in verses if v.chapter_index == chapter.index]:
            if prose:
                # Telugu translation only in the book body; the original
                # paragraph stays in checkpoints/report/chat/human review.
                if verse.is_unreadable:
                    para(LBL_UNREADABLE_PROSE, italic=True)
                    continue
                if is_tiny_noncontent(
                        verse.source_text or verse.devanagari):
                    continue  # separator/number block: not book content
                translation = verse.translation or verse.telugu
                if verse.status == "failed" and not translation:
                    para(LBL_FAILED_PROSE, italic=True)
                    continue
                if translation:
                    if show_timestamps and verse.timestamp_label:
                        p = doc.add_paragraph()
                        p.paragraph_format.space_after = Pt(10)
                        p.paragraph_format.line_spacing = 1.55
                        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                        _set_run(p.add_run(f"[{verse.timestamp_label}] "),
                                 telugu_font, 10.5, bold=True,
                                 color=_heading_color)
                        _set_run(p.add_run(translation), telugu_font, 12)
                    else:
                        p = para(translation, size=12, space_after=10)
                        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                        p.paragraph_format.first_line_indent = Cm(0.7)
                if verse.note:
                    labelled(LBL_NOTE, verse.note)
                if verse.image_path and Path(verse.image_path).exists():
                    img_p = doc.add_paragraph()
                    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    img_p.paragraph_format.space_before = Pt(12)
                    img_p.paragraph_format.space_after = Pt(6)
                    portrait = False
                    try:
                        from PIL import Image
                        with Image.open(verse.image_path) as image:
                            portrait = image.height > image.width
                    except Exception:
                        pass
                    if portrait:
                        img_p.add_run().add_picture(
                            verse.image_path, height=Inches(6.8))
                    else:
                        img_p.add_run().add_picture(
                            verse.image_path, width=Inches(6.4))
                    if verse.image_caption:
                        para(verse.image_caption, size=10.5, italic=True,
                             align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
                continue
            v_heading = doc.add_heading(level=2)
            v_heading.paragraph_format.space_before = Pt(14)
            v_heading.paragraph_format.space_after = Pt(8)
            _set_run(
                v_heading.add_run(
                    f"{LBL_VERSE} {telugu_number(chapter.index)}."
                    f"{telugu_number(verse.number)}"),
                telugu_font, 13, bold=True, color=_heading_color)
            if verse.is_unreadable:
                para(LBL_UNREADABLE, italic=True)
                continue
            if telugu_source and (verse.speaker_telugu
                                  or verse.speaker_devanagari):
                para(verse.speaker_telugu or verse.speaker_devanagari,
                     size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
            elif verse.speaker_devanagari:
                para(f"{verse.speaker_devanagari} · {verse.speaker_telugu}",
                     size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
            if show_devanagari and not telugu_source:
                for line in verse.devanagari.splitlines():
                    if line.strip():
                        para(line.strip(), size=12, font=devanagari_font,
                             lang="hi-IN", space_after=2, line_spacing=1.45)
                para("", size=6, space_after=4)
            original = (verse.source_text or verse.telugu) \
                if telugu_source else verse.telugu
            for line in original.splitlines():
                if line.strip():
                    para(line.strip(), size=12, space_after=2, line_spacing=1.45)
            para("", size=6, space_after=4)
            if verse.status == "failed" and not verse.tatparyam:
                para(LBL_FAILED, italic=True)
                continue
            if verse.pratipadartha:
                labelled(LBL_PRATIPADARTHA, "; ".join(
                    f"{w.word} = {w.meaning}" for w in verse.pratipadartha))
            if verse.tatparyam:
                labelled(LBL_TATPARYAM, verse.tatparyam)
            if verse.summary:
                labelled(LBL_SUMMARY, verse.summary)
            if verse.bhavam:
                labelled(LBL_BHAVAM, verse.bhavam)
            if verse.note:
                labelled(LBL_NOTE, verse.note)
            if verse.image_path and Path(verse.image_path).exists():
                img_p = doc.add_paragraph()
                img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                img_p.paragraph_format.space_before = Pt(12)
                img_p.paragraph_format.space_after = Pt(6)
                portrait = False
                try:
                    from PIL import Image
                    with Image.open(verse.image_path) as image:
                        portrait = image.height > image.width
                except Exception:
                    pass
                if portrait:
                    img_p.add_run().add_picture(
                        verse.image_path, height=Inches(6.8))
                else:
                    img_p.add_run().add_picture(
                        verse.image_path, width=Inches(6.4))
                if verse.image_caption:
                    para(verse.image_caption, size=10.5, italic=True,
                         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
        if telugu_source and chapter.colophon_telugu:
            para(chapter.colophon_telugu, size=12,
                 align=WD_ALIGN_PARAGRAPH.CENTER,
                 space_before=18, space_after=4)
        elif not prose and chapter.colophon_devanagari:
            para(chapter.colophon_devanagari, size=12,
                 align=WD_ALIGN_PARAGRAPH.CENTER, font=devanagari_font,
                 lang="hi-IN", space_before=18, space_after=4)
            para(chapter.colophon_telugu, size=12,
                 align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
        if not prose:
            para(f"॥ {chapter_ordinal(chapter.index)} అధ్యాయం సమాప్తం ॥",
                 size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
                 space_before=8, space_after=8)

    entries = []
    for e in (glossary_entries or []):
        if isinstance(e, dict):
            w, m = str(e.get("word") or ""), str(e.get("meaning") or "")
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            w, m = str(e[0]), str(e[1])
        else:
            w, m = str(getattr(e, "word", "")), str(getattr(e, "meaning", ""))
        if w.strip() and m.strip():
            entries.append((w.strip(), m.strip()))
    if entries and not prose:
        doc.add_page_break()
        gh = doc.add_paragraph()
        _set_run(gh.add_run(LBL_GLOSSARY), telugu_font, 17, bold=True,
                 color="16265C")
        para("ప్రతిపదార్థం నుండి స్వయంచాలకంగా తయారైన పదకోశం; "
             "అర్థాలు ముసాయిదా (draft) — సరిచూడండి.",
             size=10.5, italic=True, space_after=10)
        for w, m in entries:
            para(f"{w} = {m}", size=11, space_after=2)
    def _back_section(key, default_title, lines):
        sec=_front_back.get(key) or {}
        custom=(sec.get("text") or "").strip()
        if sec.get("enabled") is False and not custom:
            return
        if not lines and not custom:
            return
        doc.add_page_break()
        h=doc.add_paragraph(); _set_run(h.add_run(sec.get("title") or default_title), telugu_font,17,bold=True,color=_heading_color)
        if custom:
            for block in custom.split("\n\n"):
                if block.strip(): para(block.strip(), size=11, space_after=6)
        for line in lines or []:
            para(str(line), size=11, space_after=2)
    _index_lines=[]
    if isinstance(index_entries, dict) and isinstance(index_entries.get("entries"), list):
        for e in index_entries["entries"][:2000]:
            labels=e.get("labels") or [r.get("label") for r in e.get("refs") or [] if isinstance(r,dict)]
            _index_lines.append(f"{e.get('term','')} — {', '.join(str(x) for x in labels if x)}")
    elif isinstance(index_entries, dict):
        for term, refs in list(index_entries.items())[:2000]:
            if isinstance(refs, dict): refs=refs.get("refs") or refs.get("references") or []
            _index_lines.append(f"{term} — {', '.join(str(r) for r in refs)}")
    _back_section("index","Index",_index_lines)
    _bib_lines=[str(x.get("text") or x) if isinstance(x,dict) else str(x) for x in (bibliography or [])]
    _back_section("bibliography","Bibliography",_bib_lines)
    _fn_lines=[f"{x.get('number','')}. {x.get('text','')}" if isinstance(x,dict) else str(x) for x in (footnotes or [])]
    if _fn_lines:
        doc.add_page_break(); h=doc.add_paragraph(); _set_run(h.add_run("Notes"),telugu_font,17,bold=True,color=_heading_color)
        for line in _fn_lines: para(line,size=11,space_after=4)
    # PDF/DOCX metadata (print/export)
    try:
        core=doc.core_properties; core.title=title; core.subject=subtitle or ""
        core.keywords=f"Telugu book, {APP_BUILD}"; core.comments=((source_note or "")+f" Generated with Telugu Book build {APP_BUILD}.").strip()
    except Exception: pass
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def find_libreoffice() -> str | None:
    from .platform_support import find_tool
    return find_tool("soffice") or find_tool("libreoffice")


TELUGU_FONT_FALLBACKS = (
    "Noto Serif Telugu",
    "Noto Sans Telugu",
    "Kohinoor Telugu",
    "Telugu Sangam MN",
    "Nirmala UI",  # Windows built-in Indic font
    "Gautami",  # older Windows Telugu font
)


def _install_bundled_telugu_fonts() -> None:
    """Install bundled static Noto Sans Telugu fonts where LibreOffice looks.

    The Homebrew/Google Fonts download is a variable font, which
    LibreOffice on macOS may ignore entirely; static Regular/Bold files
    in the user Fonts folder (and LibreOffice's own fonts folder) are
    picked up reliably.
    """
    from .platform_support import user_font_install_dirs
    bundled = Path(__file__).parent / "fonts"
    targets = user_font_install_dirs()
    if not targets:
        return
    # A variable-font download of the same family can shadow the static
    # files in LibreOffice; disable it (rename, never delete).
    user_fonts = targets[0]
    if user_fonts.exists():
        for variable in list(user_fonts.glob("NotoSansTelugu*[*]*.ttf")) + list(user_fonts.glob("NotoSerifTelugu*[*]*.ttf")) + list(user_fonts.glob("NotoSerifDevanagari*[*]*.ttf")):
            try:
                variable.rename(variable.with_suffix(".ttf.disabled"))
            except OSError:
                pass
    for font in bundled.glob("Noto*.ttf"):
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
    return any(marker in data for marker in (b"Telugu", b"Kohinoor", b"Sangam", b"Nirmala", b"Gautami"))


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
    telugu_font: str = "Noto Serif Telugu",
) -> Path:
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError(
            "LibreOffice not found (needed for correct Telugu shaping in PDF). "
            "Install it from libreoffice.org (Mac: brew install --cask "
            "libreoffice; Windows: winget install --id "
            "TheDocumentFoundation.LibreOffice -e, or Install-Windows.bat)"
        )
    _install_bundled_telugu_fonts()
    _run_libreoffice(soffice, docx_path, output_pdf)
    if _pdf_has_telugu_font(output_pdf):
        return output_pdf
    # LibreOffice could not see the configured Telugu font (Word falls
    # back, LibreOffice substitutes a Latin font and Telugu disappears).
    # Retry the PDF only with other Telugu fonts; the DOCX stays as-is.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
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
        "(Regular + Bold) in your user Fonts folder, restart "
        "LibreOffice, and retry. "
        "The Word document is unaffected."
    )


def pdf_outline_pages(pdf_path: Path) -> dict[str, int]:
    """Heading title -> 1-based page, from the PDF outline (bookmarks)."""
    try:
        try:
            import pymupdf as fitz
        except ImportError:  # older PyMuPDF
            import fitz
    except ImportError:
        return {}
    pages: dict[str, int] = {}
    with fitz.open(pdf_path) as doc:
        for _level, title, page in doc.get_toc(simple=True):
            pages.setdefault(title.strip(), page)
    return pages
