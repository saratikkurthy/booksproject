"""Fresh typed PDF via DOCX -> LibreOffice (renderer v27).

Why not PyMuPDF insert_text (v1-v7): it places glyphs codepoint by
codepoint with NO OpenType shaping, so every Telugu conjunct broke
apart and the virama showed explicitly (శ్రీ rendered as శిరీ with a
visible ్).  Sarat's .19 sample was unreadable junk for this reason
alone, however clean the layout.  The Muse benchmark PDF embeds
Noto Serif Telugu shaped by a real text engine (LibreOffice-class),
and the main Telugu-book mode already proved DOCX-first + LibreOffice
shapes Telugu correctly on Sarat's Mac.  So the typed renderer now
builds a DOCX (A4, benchmark margins/typography, preserved images,
contents dotted-leader tab stops, internal bookmark links) and
converts it with headless LibreOffice, then stamps metadata + the
clickable outline with PyMuPDF.

Same page count is enforced by fit-scaling: each source page's
blocks are sized to fit one A4 page, and if LibreOffice still
overflows, only dense pages are rebuilt smaller (v27: never
a global shrink, never a silently accepted extra page).
"""
from __future__ import annotations

import io
import re
import subprocess
import tempfile
from pathlib import Path

A4_W, A4_H, MARGIN = 595.28, 841.89, 48.0
TEXT_W = A4_W - 2 * MARGIN
BODY_SIZE = 14.0
CONTENTS_SIZE = 10.3
FONT = "Noto Serif Telugu"
FONT_DEV = "Noto Serif Devanagari"


def _set_run(run, size, bold=False, italic=False, color=None):
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor
    text = run.text or ""
    font = FONT_DEV if re.search(r"[\u0900-\u097f]", text) \
        and not re.search(r"[\u0c00-\u0c7f]", text) else FONT
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = font
    if color:
        run.font.color.rgb = RGBColor(*color)
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), font)
    # Complex-script size/bold: without w:szCs/w:bCs LibreOffice
    # renders Telugu at the default size/weight.
    from docx.oxml import OxmlElement
    for tag, val in (("w:szCs", str(int(round(size * 2)))),):
        el = OxmlElement(tag)
        el.set(qn("w:val"), val)
        r_pr.append(el)
    if bold:
        r_pr.append(OxmlElement("w:bCs"))
    # Language tag helps LO pick the Telugu shaping engine.
    lang = OxmlElement("w:lang")
    lang.set(qn("w:bidi"), "te-IN")
    r_pr.append(lang)
    return run


def _para(doc, align=None, space_before=0, space_after=0,
          line_spacing=1.5, first_indent=0, outline=None):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = _pt(space_before)
    pf.space_after = _pt(space_after)
    pf.line_spacing = line_spacing
    pf.widow_control = False
    # v16: explicit zero indents -- front matter must centre on the
    # page, never inherit a Normal-style indent shifting it right.
    pf.left_indent = _pt(0); pf.right_indent = _pt(0)
    pf.first_line_indent = _pt(first_indent or 0)
    if align is not None:
        p.alignment = align
    if outline is not None:
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        p_pr = p._p.get_or_add_pPr()
        el = OxmlElement("w:outlineLvl")
        el.set(qn("w:val"), str(outline))
        p_pr.append(el)
    return p


def _pt(value):
    from docx.shared import Pt
    return Pt(value)


def _add_bookmark(paragraph, name, bookmark_id):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bookmark_id))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bookmark_id))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _add_internal_link(paragraph, anchor, text, size, bold=False):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), anchor)
    run_el = OxmlElement("w:r")
    hyperlink.append(run_el)
    paragraph._p.append(hyperlink)
    from docx.text.run import Run
    run = Run(run_el, paragraph)
    run.text = text
    _set_run(run, size, bold=bold, color=(0x1A, 0x1A, 0x1A))
    return run


def _page_field(paragraph, size, bold=True):
    """PAGE field run (LibreOffice fills the number)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    for instr in ("begin", None, "end"):
        run = paragraph.add_run()
        _set_run(run, size, bold=bold)
        if instr is None:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = " PAGE "
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), instr)
        run._r.append(el)


def _header_rule(paragraph):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), "404040")
    borders.append(bottom)
    p_pr.append(borders)


def _section_setup(section, header_kind, title, restart=None,
                   roman=False):
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
    from docx.shared import Mm, Pt
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Pt(54)
    section.bottom_margin = Pt(42)
    section.left_margin = Pt(MARGIN)
    section.right_margin = Pt(MARGIN)
    section.header_distance = Pt(30)
    section.footer_distance = Pt(24)
    if restart is not None or roman:
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        sect_pr = section._sectPr
        pg_num = OxmlElement("w:pgNumType")
        pg_num.set(qn("w:fmt"),
                   "lowerRoman" if roman else "decimal")
        if restart is not None:
            pg_num.set(qn("w:start"), str(restart))
        sect_pr.append(pg_num)
    header = section.header
    header.is_linked_to_previous = False
    if not header.paragraphs:
        return
    p = header.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    if header_kind == "none":
        return
    tabs = p.paragraph_format.tab_stops
    tabs.add_tab_stop(Pt(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    tabs.add_tab_stop(Pt(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    if header_kind == "front":
        _page_field(p, 11)
    elif header_kind == "body":
        _page_field(p, 11.5)
        run = p.add_run("\t")
        _set_run(run, 11.5, bold=True)
        if title:
            _set_run(p.add_run(title), 11.5, bold=True)
        run = p.add_run("\t")
        _set_run(run, 11.5, bold=True)
        _page_field(p, 11.5)
    _header_rule(p)


def _est_lines(text, size, width=TEXT_W):
    if not text:
        return 1
    # Conservative chars/line: Telugu conjuncts are wider than
    # Latin; underestimating lines overflowed dense pages (.44).
    cpl = max(8.0, width / (size * 0.62))
    lines = 0
    for part in str(text).split("\n"):
        lines += max(1, -(-len(part) // int(cpl)))
    return lines


# Usable height: A4 - top/bottom margins - header rule allowance.
_AVAIL_H = A4_H - 54 - 42 - 24


def _est_height(page, size, spacing, page_scale=1.0):
    """Estimated typeset height (pt) of one prepared page."""
    height = 0.0
    for region in page.get("images") or []:
        w = min(TEXT_W, region.get("w") or 200) * page_scale
        h = (region.get("h") or 100) * (
            w / max(1.0, region.get("w") or 200))
        height += min(h, 260 * page_scale) + 8
    for block in page["blocks"]:
        kind = block["kind"]
        if kind == "contents":
            csize = CONTENTS_SIZE * page_scale
            height += _est_lines(block.get("text", ""), csize) \
                * csize * 1.45 + 2
        elif kind == "heading":
            hsize = float(block.get("size") or 15.5) * page_scale
            height += _est_lines(block.get("text", ""), hsize) \
                * hsize * 1.35 + 12 * page_scale
        elif kind == "verse":
            # Estimate at the block's own size (cover front lines
            # shrink with count, .39), scaled by this page's fit.
            vsize = float(block.get("size") or size) * page_scale \
                if block.get("size") else size
            for line in (block.get("lines")
                         or [block.get("text", "")]):
                height += _est_lines(line, vsize) * vsize * spacing
            height += 4
        else:
            height += _est_lines(block.get("text", ""), size) \
                * size * spacing + 4
    return height


def _page_fit(page, scale=1.0):
    """(body_size, line_spacing) fitting THIS page on one A4 page.

    Renderer v27 (.44): fit is per page.  ``scale`` is an extra
    shrink applied ONLY to dense pages (estimated height over
    82% of the page) when LibreOffice still overflows -- the old
    global rebuild shrank every page to 0.58 because one page
    overflowed, halving body density book-wide, and then silently
    accepted 482 pages for 481 source.  Sets page["_fit_scale"]
    (applied to heading/verse/contents/image sizes) and
    page["_est_fill"].  Normal body pages keep 14pt/1.5 (or grow
    slightly to fill a sparse-but-substantial page)."""
    base_height = _est_height(page, BODY_SIZE, 1.5)
    dense = base_height > _AVAIL_H * 0.72
    extra = scale if dense else 1.0
    chars = sum(len(b.get("text") or "")
                + sum(len(l) for l in b.get("lines") or [])
                for b in page["blocks"])
    # Grow sparse substantial body pages toward full density;
    # genuinely short pages (dedication, chapter end) stay 14pt.
    candidates = [(15.5, 1.6), (15.0, 1.55), (14.5, 1.5),
                  (BODY_SIZE, 1.5)]
    if chars < 700 or page.get("is_contents"):
        candidates = [(BODY_SIZE, 1.5)]
    for size, spacing in candidates:
        if extra < 1.0:
            break  # overflow retry: dense shrink below, no grow
        height = _est_height(page, size, spacing)
        if height <= _AVAIL_H * 0.72 and size > BODY_SIZE:
            continue  # still sparse: try the larger size first
        if height <= _AVAIL_H * (0.90 if size > BODY_SIZE else 1.0):
            page["_fit_scale"] = 1.0
            page["_est_fill"] = round(height / _AVAIL_H, 3)
            return size, spacing
    # Dense page: shrink body size/spacing, then page_scale for
    # heading/verse/contents/image blocks, until it fits.
    for size in [BODY_SIZE - 0.5 * i for i in range(0, 15)]:
        for spacing in (1.5, 1.38, 1.26, 1.15, 1.08):
            for page_scale in (1.0, 0.92, 0.84, 0.76, 0.68,
                               0.6, 0.52, 0.45):
                eff_size = round(size * extra, 2)
                eff_scale = page_scale * extra
                height = _est_height(page, eff_size, spacing,
                                     eff_scale)
                if height <= _AVAIL_H:
                    page["_fit_scale"] = round(eff_scale, 3)
                    page["_est_fill"] = round(
                        height / _AVAIL_H, 3)
                    return max(6.5, eff_size), spacing
    page["_fit_scale"] = round(0.4 * extra, 3)
    page["_est_fill"] = 1.0
    return max(6.5, 7.0 * extra), 1.05


def _build_docx(prepared, title, body_start, cover_idx, printed,
                index_of_page_no, scale, docx_path,
                header_title=None):
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, \
        WD_TAB_LEADER
    from docx.shared import Pt

    doc = Document()
    # Normal style: benchmark serif so LO never falls back.
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(BODY_SIZE)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.5

    def section_kind(idx):
        if idx == cover_idx:
            return "none"
        if idx < body_start:
            return "front"
        return "body"

    # First section configured for page 0; later section breaks only
    # where the header kind changes (cover -> front -> body).
    first_kind = section_kind(0)
    _section_setup(doc.sections[0], first_kind,
                   header_title or title,
                   restart=1 if first_kind == "front" else None,
                   roman=first_kind == "front")
    contents_links = 0
    heading_entries = []
    page_sizes = []
    bookmark_id = 0
    for idx, page in enumerate(prepared):
        if idx > 0:
            if section_kind(idx) != section_kind(idx - 1):
                section = doc.add_section(WD_SECTION.NEW_PAGE)
                kind = section_kind(idx)
                restart = None
                if kind == "front":
                    restart = 1
                elif kind == "body":
                    restart = printed.get(page["page_no"],
                                          page["page_no"])
                _section_setup(section, kind, header_title or title,
                               restart=restart,
                               roman=kind == "front")
            else:
                p = doc.add_paragraph()
                run = p.add_run()
                _set_run(run, 1)
                run.add_break(docx_break())
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.line_spacing = 1.0
        size, spacing = _page_fit(page, scale)
        fit_scale = page.get("_fit_scale", 1.0)
        page_sizes.append(size)
        # Flow items: blocks + images in original vertical order.
        items = []
        for order, block in enumerate(page["blocks"]):
            y = (block.get("bbox") or {}).get("y", order * 10)
            items.append((y, order, "block", block))
        for order, region in enumerate(page.get("images") or []):
            items.append((region.get("y", 0), 1000 + order,
                          "image", region))
        items.sort(key=lambda t: (t[0], t[1]))
        first_para_done = False
        for _y, _o, item_kind, item in items:
            if item_kind == "image":
                p = _para(doc, WD_ALIGN_PARAGRAPH.CENTER,
                          space_before=4, space_after=4,
                          line_spacing=1.0)
                if not first_para_done:
                    bookmark_id += 1
                    _add_bookmark(p, f"pg{page['page_no']}",
                                  bookmark_id)
                    first_para_done = True
                w = min(TEXT_W, float(item.get("w") or 200)) \
                    * fit_scale
                if idx == cover_idx:
                    w = min(190.0, max(120.0, w))
                try:
                    p.add_run().add_picture(io.BytesIO(item["data"]),
                                            width=Pt(w))
                except Exception:
                    continue
                continue
            block = item
            kind = block["kind"]
            text = block.get("text") or ""
            if kind == "contents":
                match = re.search(r"^(.*?)[\s.…·-]*(\d{1,4})\s*$",
                                  _ascii(text))
                p = _para(doc, WD_ALIGN_PARAGRAPH.LEFT,
                          line_spacing=1.45)
                p.paragraph_format.tab_stops.add_tab_stop(
                    Pt(TEXT_W), WD_TAB_ALIGNMENT.RIGHT,
                    WD_TAB_LEADER.DOTS)
                if not first_para_done:
                    bookmark_id += 1
                    _add_bookmark(p, f"pg{page['page_no']}",
                                  bookmark_id)
                    first_para_done = True
                csize = round(CONTENTS_SIZE * fit_scale, 2)
                if match and match.group(1).strip():
                    label = re.sub(r"[\s.…·-]*\d{1,4}\s*$", "",
                                   _ascii(text)).strip() or text
                    num = match.group(2)
                    target_no = _printed_target(printed, int(num))
                    if target_no in index_of_page_no \
                            and index_of_page_no[target_no] != idx:
                        _add_internal_link(
                            p, f"pg{target_no}", label, csize)
                        contents_links += 1
                    else:
                        _set_run(p.add_run(label), csize)
                    _set_run(p.add_run("\t"), csize)
                    _set_run(p.add_run(num), csize)
                else:
                    _set_run(p.add_run(text), csize)
                continue
            if kind == "heading":
                hsize = float(block.get("size") or 15.5) * fit_scale
                p = _para(doc, WD_ALIGN_PARAGRAPH.CENTER,
                          space_before=6, space_after=6,
                          line_spacing=1.35, outline=1)
                if not first_para_done:
                    bookmark_id += 1
                    _add_bookmark(p, f"pg{page['page_no']}",
                                  bookmark_id)
                    first_para_done = True
                _set_run(p.add_run(text.strip()), hsize, bold=True)
                if len(text) >= 3 and not page["is_contents"]:
                    heading_entries.append((text[:80], idx))
                continue
            if kind == "verse":
                vsize = float(block.get("size") or size) * (
                    fit_scale if block.get("size") else 1)
                for line in (block.get("lines") or [text]):
                    line = line.strip()  # no leading-space shift
                    p = _para(doc, WD_ALIGN_PARAGRAPH.CENTER,
                              line_spacing=spacing)
                    if not first_para_done:
                        bookmark_id += 1
                        _add_bookmark(p, f"pg{page['page_no']}",
                                      bookmark_id)
                        first_para_done = True
                    _set_run(p.add_run(line), vsize)
                continue
            if kind == "unreadable":
                p = _para(doc, WD_ALIGN_PARAGRAPH.LEFT,
                          space_before=4, space_after=4,
                          line_spacing=spacing)
                if not first_para_done:
                    bookmark_id += 1
                    _add_bookmark(p, f"pg{page['page_no']}",
                                  bookmark_id)
                    first_para_done = True
                _set_run(p.add_run(text), size, italic=True,
                         color=(0x8A, 0x1F, 0x1F))
                continue
            # paragraph / list
            align = WD_ALIGN_PARAGRAPH.JUSTIFY
            indent = 18 if kind == "paragraph" else 0
            for part in text.split("\n"):
                if not part.strip():
                    continue
                p = _para(doc, align, space_after=4,
                          line_spacing=spacing, first_indent=indent)
                if not first_para_done:
                    bookmark_id += 1
                    _add_bookmark(p, f"pg{page['page_no']}",
                                  bookmark_id)
                    first_para_done = True
                _set_run(p.add_run(part), size)
                indent = 0
        if not first_para_done:
            p = _para(doc, line_spacing=1.0)
            bookmark_id += 1
            _add_bookmark(p, f"pg{page['page_no']}", bookmark_id)
    _meta_title = header_title or title
    doc.core_properties.title = (
        f"{_meta_title} — Fresh typed edition" if _meta_title
        else "Fresh typed edition")
    doc.save(str(docx_path))
    return contents_links, heading_entries, page_sizes


def docx_break():
    from docx.enum.text import WD_BREAK
    return WD_BREAK.PAGE


def _ascii(text):
    return "".join(str(ord(ch) - 0x0C66) if "\u0c66" <= ch <= "\u0c6f"
                   else ch for ch in (text or ""))


def _printed_target(printed, num):
    return printed.get(num, num)


def _expand_contents_blocks(prepared):
    """Last defence (.35): no contents block may render merged.

    Any contents block whose text splits into several numbered
    entries becomes one block per entry, each rendered with its
    own dotted-leader tab.  Runs whatever checkpoint/render path
    produced the blocks."""
    from .ocr_voting import split_contents_entries
    for page in prepared:
        if not page.get("is_contents"):
            continue
        expanded = []
        for block in page.get("blocks") or []:
            text = block.get("text") or ""
            if block.get("kind") == "contents" and text:
                parts = [e for e in split_contents_entries(text)
                         if e.strip()]
                numbered = [e for e in parts
                            if re.search(r"\d{1,3}$", _ascii(e))]
                if len(numbered) >= 2:
                    for part in parts:
                        if re.fullmatch(
                                r"(విషయసూచిక|contents|index)",
                                part.strip(), flags=re.I):
                            expanded.append(
                                {"kind": "heading", "text": part,
                                 "level": 1, "col": 0})
                        else:
                            expanded.append(
                                {"kind": "contents", "text": part,
                                 "col": 0})
                    continue
            expanded.append(block)
        page["blocks"] = expanded
    return prepared


def _repair_printed_blocks(prepared, source_kind="printed"):
    """Last defence (.36): dictionary-repair every printed block
    at render time, whatever checkpoint path produced it, so
    known OCR word errors (.35 sample) cannot type as clean text.
    Handwritten/mixed blocks are never dictionary-repaired."""
    if source_kind in ("handwritten", "mixed"):
        return prepared
    from .telugu_text import repair_telugu_ocr
    for page in prepared:
        for block in page.get("blocks") or []:
            if block.get("text"):
                block["text"] = repair_telugu_ocr(
                    block["text"], source_kind)
            if block.get("lines"):
                block["lines"] = [repair_telugu_ocr(l, source_kind)
                                  for l in block["lines"]]
    return prepared


def render_typed_pdf(prepared, output_path, title, chapters,
                     printed, index_of_page_no, contents_idx,
                     cover_idx, log=None, source_kind="printed",
                     header_title=None):
    """DOCX -> LibreOffice -> stamped PDF. Returns render stats."""
    from .docx_book import find_libreoffice
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError(
            "LibreOffice is required for the fresh typed PDF: it "
            "shapes Telugu conjuncts correctly (the previous "
            "renderer broke every conjunct). Install LibreOffice "
            "from libreoffice.org, then Resume.")
    # .37: expand contents first, then repair EVERY printed text
    # (cover/front/contents blocks, title/header, chapter labels)
    # so no path bypasses the dictionary defence.
    prepared = _expand_contents_blocks(prepared)
    prepared = _repair_printed_blocks(prepared, source_kind)
    if source_kind not in ("handwritten", "mixed"):
        from .telugu_text import repair_telugu_ocr
        title = repair_telugu_ocr(title or "", source_kind)
        if header_title:
            header_title = repair_telugu_ocr(
                header_title, source_kind)
        for _ch in chapters or []:
            if _ch.get("title"):
                _ch["title"] = repair_telugu_ocr(
                    _ch["title"], source_kind)
    contents = [i for i, p in enumerate(prepared[:20])
                if p["is_contents"]]
    body_start = (max(contents) + 1) if contents else (
        1 if cover_idx == 0 else 0)
    if body_start <= 0:
        body_start = 1
    import fitz
    last_error = ""
    for scale in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64,
                  0.58, 0.52, 0.46, 0.40):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            docx_path = tmp / "typed.docx"
            links, headings, sizes = _build_docx(
                prepared, title, body_start, cover_idx, printed,
                index_of_page_no, scale, docx_path,
                header_title=header_title)
            proc = subprocess.run(
                [soffice, "--headless", "--norestore",
                 "--convert-to", "pdf", "--outdir", str(tmp),
                 str(docx_path)],
                capture_output=True, text=True, timeout=1800)
            pdf_path = tmp / "typed.pdf"
            if proc.returncode != 0 or not pdf_path.exists():
                last_error = (proc.stderr or proc.stdout or "")[-400:]
                raise RuntimeError(
                    "LibreOffice conversion of the fresh typed PDF "
                    f"failed: {last_error}")
            with fitz.open(pdf_path) as doc:
                page_count = doc.page_count
                if page_count != len(prepared):
                    # v27: never silently accept an extra/missing
                    # page (.44 Chandrika: 482 for 481 at global
                    # scale 0.58).  Retry shrinking DENSE pages
                    # only; normal pages keep full density.
                    if page_count < len(prepared):
                        # .46: shrinking cannot add pages.  Fail
                        # at once instead of 11 futile full-book
                        # LibreOffice conversions, then erroring.
                        raise RuntimeError(
                            "Fresh typed PDF came out with fewer "
                            f"pages ({page_count}) than the source "
                            f"({len(prepared)}); no mismatched PDF "
                            "was written. Resume to retry, and "
                            "send the Live Log if it repeats.")
                    last_error = (
                        f"page count {page_count} != source "
                        f"{len(prepared)} at dense scale {scale}")
                    if log:
                        log(f"Fresh typed layout overflowed to "
                            f"{page_count} pages for "
                            f"{len(prepared)} source pages; "
                            f"rebuilding dense pages smaller "
                            f"(dense scale {scale}, normal pages "
                            f"unchanged)")
                    continue
                # Clickable outline: Index, chapters/headings, Pages.
                toc = [[1, "Index",
                        (contents_idx if contents_idx is not None
                         else 0) + 1]]
                seen = set()
                entries = []
                for chapter in chapters or []:
                    start = chapter.get("start_page")
                    label = (chapter.get("title") or "").strip()
                    if label and start in index_of_page_no:
                        entries.append(
                            (label[:80], index_of_page_no[start]))
                for label, idx in entries + headings:
                    if (label, idx) in seen or idx >= page_count:
                        continue
                    seen.add((label, idx))
                    toc.append([2, label, idx + 1])
                toc.append([1, "Pages", 1])
                for idx, page in enumerate(prepared):
                    if idx < page_count:
                        toc.append([2, f"Page {page['page_no']}",
                                    idx + 1])
                doc.set_toc(toc)
                doc.set_metadata({
                    "title": (f"{header_title or title} — Fresh "
                              "typed edition"
                              if (header_title or title)
                              else "Fresh typed edition"),
                    "keywords": "fresh typed PDF, original layout, "
                                "preserved images, clickable index",
                    "creator": "Telugu Book (local OCR, fresh typed)",
                })
                data = doc.tobytes(garbage=4, deflate=True)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = output_path.with_suffix(".tmp.pdf")
            tmp_out.write_bytes(data)
            tmp_out.replace(output_path)
            return {"bytes": len(data), "pages": page_count,
                    "contents_links": links,
                    "heading_entries": len(seen),
                    "index_entries": len(toc),
                    "page_body_sizes": sizes,
                    "fit_scale": min(
                        (pg.get("_fit_scale", 1.0)
                         for pg in prepared), default=1.0),
                    "dense_shrink_scale": scale,
                    "page_fit_scales": [
                        pg.get("_fit_scale", 1.0)
                        for pg in prepared],
                    "page_count_matches": page_count == len(prepared)}
    raise RuntimeError(
        "Fresh typed PDF page count could not be made to match "
        f"the source ({last_error}); no mismatched PDF was "
        "written. Resume to retry.")
