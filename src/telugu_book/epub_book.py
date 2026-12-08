"""EPUB 3 export for the Telugu book, stdlib only (zipfile + escaping).

Mirrors the DOCX book body (see docx_book.build_docx): cover, title page
with the honest draft note, optional introduction, nav TOC, then per
chapter Devanagari + Telugu lipi + pratipadartha + tatparyam + vivaranam
(summary) + bhavam + note for every verse, scene images embedded where
the file exists, and an optional glossary appendix. Prose modes
(hindi/english) show the Telugu translation only, like the DOCX body.

API
---
    write_epub(chapters, verses, output_path, title="...", subtitle="",
               cover_image="", glossary_entries=None, source_note="",
               introduction="", source_language="sanskrit",
               show_devanagari=True, author="", identifier=None,
               language="te", embed_fonts=True) -> Path

``chapters``/``verses`` are the models.Chapter / models.Verse lists the
pipeline already builds (plain dicts in checkpoint shape are accepted
too). For convenience ``write_epub(chapters, output_path, verses=...)``
also works, and a chapter entry may be a ``(Chapter, [Verse, ...])``
pair. Chapters with no verses are dropped when verses are supplied
(same defensive rule as build_docx); with no verses at all, chapter
headings are still emitted so the file is a valid book.

glossary_entries accepts a {term: meaning} dict, (term, meaning) pairs,
{"term"/"word": ..., "meaning"/"gloss": ...} dicts, or WordMeaning
objects. The bundled Noto Serif Telugu/Devanagari fonts next to this
module are embedded with CSS @font-face when present, so Telugu shaping
does not depend on the reader's fonts.
"""
from __future__ import annotations

import hashlib
import html
import re
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .docx_book import (
    LBL_BHAVAM,
    LBL_DRAFT,
    LBL_DRAFT_PROSE,
    LBL_FAILED,
    LBL_FAILED_PROSE,
    LBL_INTRO,
    LBL_NOTE,
    LBL_PRATIPADARTHA,
    LBL_SUMMARY,
    LBL_TATPARYAM,
    LBL_TOC,
    LBL_UNREADABLE,
    LBL_UNREADABLE_PROSE,
    LBL_VERSE,
    chapter_label,
    chapter_ordinal,
    telugu_number,
)
from .models import Chapter, Verse
from .prose_text import is_tiny_noncontent

LBL_GLOSSARY = "పదకోశం"

_FONTS_DIR = Path(__file__).parent / "fonts"
# (file, family, weight) — only files that exist are embedded.
_BUNDLED_FONTS = (
    ("NotoSerifTelugu-Regular.ttf", "Noto Serif Telugu", "normal"),
    ("NotoSerifTelugu-Bold.ttf", "Noto Serif Telugu", "bold"),
    ("NotoSerifDevanagari-Regular.ttf", "Noto Serif Devanagari", "normal"),
    ("NotoSerifDevanagari-Bold.ttf", "Noto Serif Devanagari", "bold"),
)
# EPUB core media types for images we are willing to embed.
_IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _esc(text) -> str:
    return html.escape(_INVALID_XML.sub("", str(text or "")), quote=True)


def _as_chapter(item) -> Chapter:
    if isinstance(item, Chapter):
        return item
    if isinstance(item, dict):
        return Chapter.from_dict(item)
    return item  # duck-typed object with the same attributes


def _as_verse(item) -> Verse:
    if isinstance(item, Verse):
        return item
    if isinstance(item, dict):
        return Verse.from_dict(item)
    return item


def _normalize_inputs(chapters, verses):
    """Return (chapters, verses) accepting (Chapter, [Verse]) pairs."""
    chapter_list: list[Chapter] = []
    verse_list: list[Verse] = [_as_verse(v) for v in (verses or [])]
    for item in chapters or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            chapter_list.append(_as_chapter(item[0]))
            verse_list.extend(_as_verse(v) for v in (item[1] or []))
        elif isinstance(item, dict) and "chapter" in item:
            chapter_list.append(_as_chapter(item["chapter"]))
            verse_list.extend(_as_verse(v) for v in item.get("verses") or [])
        else:
            chapter_list.append(_as_chapter(item))
    if verse_list:
        retained = {v.chapter_index for v in verse_list}
        chapter_list = [c for c in chapter_list if c.index in retained]
    return chapter_list, verse_list


def _glossary_pairs(entries) -> list[tuple[str, str]]:
    if not entries:
        return []
    if isinstance(entries, dict):
        items = list(entries.items())
    else:
        items = list(entries)
    pairs: list[tuple[str, str]] = []
    for item in items:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            term, meaning = item[0], item[1]
        elif isinstance(item, dict):
            term = next((item.get(k) for k in
                         ("term", "word", "devanagari", "pada") if item.get(k)), "")
            meaning = next((item.get(k) for k in
                            ("meaning", "gloss", "telugu", "artha", "definition")
                            if item.get(k)), "")
        else:  # WordMeaning-like
            term = getattr(item, "word", "") or getattr(item, "term", "")
            meaning = getattr(item, "meaning", "") or getattr(item, "gloss", "")
        term, meaning = str(term or "").strip(), str(meaning or "").strip()
        if term and meaning:
            pairs.append((term, meaning))
    return pairs


class _ImageStore:
    """Embeds each existing image file once, under images/<name>."""

    def __init__(self) -> None:
        self._by_path: dict[str, tuple[str, str, Path]] = {}
        self.items: list[tuple[str, str, str, Path]] = []  # id, href, media, src

    def add(self, source, stem: str) -> str | None:
        """Return the OEBPS-relative href, or None if not embeddable."""
        if not source:
            return None
        path = Path(str(source))
        media = _IMAGE_MEDIA_TYPES.get(path.suffix.lower())
        if media is None or not path.is_file():
            return None
        key = str(path.resolve())
        if key in self._by_path:
            return self._by_path[key][0]
        suffix = ".jpg" if path.suffix.lower() == ".jpeg" else path.suffix.lower()
        href = f"images/{stem}{suffix}"
        item_id = stem.replace("-", "_")
        # Keep ids/hrefs unique if two different files share a stem.
        taken = {item[1] for item in self.items}
        counter = 2
        while href in taken:
            href = f"images/{stem}-{counter}{suffix}"
            item_id = f"{stem.replace('-', '_')}_{counter}"
            counter += 1
        self._by_path[key] = (href, media, path)
        self.items.append((item_id, href, media, path))
        return href


def _xhtml(title: str, body: str, language: str = "te") -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops" '
        f'lang="{_esc(language)}" xml:lang="{_esc(language)}">\n'
        f"<head><title>{_esc(title)}</title>"
        '<link rel="stylesheet" type="text/css" href="style.css"/></head>\n'
        f"<body>\n{body}\n</body>\n</html>\n"
    )


def _paragraphs(text: str, css_class: str = "") -> str:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", str(text or "")) if b.strip()]
    attr = f' class="{css_class}"' if css_class else ""
    return "\n".join(
        f"<p{attr}>{_esc(block).replace(chr(10), '<br/>')}</p>" for block in blocks)


def _labelled(label: str, text: str) -> str:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", str(text or "")) if b.strip()]
    if not blocks:
        return ""
    first = (f'<p class="field"><strong>{_esc(label)}:</strong> '
             f"{_esc(blocks[0]).replace(chr(10), '<br/>')}</p>")
    rest = _paragraphs("\n\n".join(blocks[1:]), "field")
    return first + ("\n" + rest if rest else "")


def _figure(href: str, caption: str) -> str:
    alt = _esc(caption) if caption else ""
    figcaption = f"<figcaption>{_esc(caption)}</figcaption>" if caption else ""
    return (f'<figure class="scene"><img src="{_esc(href)}" alt="{alt}"/>'
            f"{figcaption}</figure>")


def _css(font_faces: list[tuple[str, str, str]]) -> str:
    faces = "\n".join(
        "@font-face { font-family: '%s'; font-weight: %s; "
        "src: url('fonts/%s'); }" % (family, weight, filename)
        for filename, family, weight in font_faces)
    return f"""{faces}
body {{ font-family: 'Noto Serif Telugu', 'Noto Sans Telugu', serif;
       line-height: 1.6; margin: 5%; }}
h1, h2 {{ color: #6b3410; line-height: 1.35; }}
.devanagari {{ font-family: 'Noto Serif Devanagari', serif; }}
.verse-text {{ text-align: center; line-height: 1.55; }}
.speaker, .invocation, .colophon, .chapter-title {{ text-align: center; }}
.field {{ text-align: justify; }}
.note, .draft, .honesty {{ font-style: italic; }}
figure.scene {{ text-align: center; margin: 1em 0; }}
figure.scene img {{ max-width: 100%; }}
figcaption {{ font-style: italic; font-size: 0.9em; }}
.timestamp {{ color: #6b3410; font-weight: bold; font-size: 0.9em; margin-bottom: 0; }}
.cover {{ text-align: center; background: #0b3556; color: #fff7e6;
         border: 3px solid #d9a441; padding: 2em 1em; }}
.cover h1 {{ color: #f6c453; }}
.cover img {{ max-width: 100%; }}
.title-page {{ text-align: center; margin-top: 20%; }}
dt {{ font-weight: bold; margin-top: 0.6em; }}
dd {{ margin-left: 1.2em; }}
"""


def _verse_body(verse: Verse, chapter: Chapter, images: _ImageStore,
                prose: bool, telugu_source: bool, show_devanagari: bool,
                show_timestamps: bool = False) -> str:
    parts: list[str] = []
    if prose:
        if verse.is_unreadable:
            return f'<p class="honesty">{_esc(LBL_UNREADABLE_PROSE)}</p>'
        if is_tiny_noncontent(verse.source_text or verse.devanagari):
            return ""
        translation = verse.translation or verse.telugu
        if verse.status == "failed" and not translation:
            return f'<p class="honesty">{_esc(LBL_FAILED_PROSE)}</p>'
        if translation:
            if show_timestamps and verse.timestamp_label:
                parts.append(
                    f'<p class="timestamp">[{_esc(verse.timestamp_label)}]</p>')
            parts.append(_paragraphs(translation, "translation"))
        if verse.note:
            parts.append(_labelled(LBL_NOTE, verse.note))
        href = images.add(verse.image_path, f"scene-{verse.id or verse.global_index}")
        if href:
            parts.append(_figure(href, verse.image_caption))
        return "\n".join(p for p in parts if p)

    parts.append(
        f"<h2>{_esc(LBL_VERSE)} {_esc(telugu_number(chapter.index))}."
        f"{_esc(telugu_number(verse.number))}</h2>")
    if verse.is_unreadable:
        parts.append(f'<p class="honesty">{_esc(LBL_UNREADABLE)}</p>')
        return "\n".join(parts)
    if telugu_source and (verse.speaker_telugu or verse.speaker_devanagari):
        parts.append(f'<p class="speaker">'
                     f"{_esc(verse.speaker_telugu or verse.speaker_devanagari)}</p>")
    elif verse.speaker_devanagari:
        speaker = verse.speaker_devanagari
        if verse.speaker_telugu:
            speaker += f" · {verse.speaker_telugu}"
        parts.append(f'<p class="speaker">{_esc(speaker)}</p>')
    if show_devanagari and not telugu_source:
        for line in verse.devanagari.splitlines():
            if line.strip():
                parts.append(f'<p class="verse-text devanagari" lang="hi" '
                             f'xml:lang="hi">{_esc(line.strip())}</p>')
    original = (verse.source_text or verse.telugu) if telugu_source else verse.telugu
    for line in (original or "").splitlines():
        if line.strip():
            parts.append(f'<p class="verse-text">{_esc(line.strip())}</p>')
    if verse.status == "failed" and not verse.tatparyam:
        parts.append(f'<p class="honesty">{_esc(LBL_FAILED)}</p>')
        return "\n".join(parts)
    if verse.pratipadartha:
        parts.append(_labelled(LBL_PRATIPADARTHA, "; ".join(
            f"{w.word} = {w.meaning}" for w in verse.pratipadartha)))
    if verse.tatparyam:
        parts.append(_labelled(LBL_TATPARYAM, verse.tatparyam))
    if verse.summary:
        parts.append(_labelled(LBL_SUMMARY, verse.summary))
    if verse.bhavam:
        parts.append(_labelled(LBL_BHAVAM, verse.bhavam))
    if verse.note:
        parts.append(_labelled(LBL_NOTE, verse.note))
    href = images.add(verse.image_path, f"scene-{verse.id or verse.global_index}")
    if href:
        parts.append(_figure(href, verse.image_caption))
    return "\n".join(p for p in parts if p)


def _chapter_body(chapter: Chapter, verses: list[Verse], images: _ImageStore,
                  source_language: str, show_devanagari: bool,
                  prose: bool | None = None,
                  show_timestamps: bool = False) -> str:
    if prose is None:
        prose = source_language in {"hindi", "english"} or any(
            v.kind == "paragraph" for v in verses
            if v.chapter_index == chapter.index)
    telugu_source = source_language == "telugu" and not prose
    parts = [f"<h1>{_esc(chapter_label(chapter, verses, source_language, prose=prose))}</h1>"]
    if telugu_source and chapter.invocation_telugu:
        parts.append(f'<p class="invocation">{_esc(chapter.invocation_telugu)}</p>')
    elif chapter.invocation_devanagari:
        parts.append(f'<p class="invocation devanagari" lang="hi" xml:lang="hi">'
                     f"{_esc(chapter.invocation_devanagari)}</p>")
        if chapter.invocation_telugu:
            parts.append(f'<p class="invocation">{_esc(chapter.invocation_telugu)}</p>')
    if not prose and not telugu_source and show_devanagari \
            and chapter.title_devanagari:
        title_line = chapter.title_devanagari
        if chapter.title_telugu:
            title_line += f" · {chapter.title_telugu}"
        parts.append(f'<p class="chapter-title">{_esc(title_line)}</p>')
    for verse in verses:
        if verse.chapter_index == chapter.index:
            body = _verse_body(verse, chapter, images, prose,
                               telugu_source, show_devanagari,
                               show_timestamps=show_timestamps)
            if body:
                parts.append(body)
    if telugu_source and chapter.colophon_telugu:
        parts.append(f'<p class="colophon">{_esc(chapter.colophon_telugu)}</p>')
    elif not prose and chapter.colophon_devanagari:
        parts.append(f'<p class="colophon devanagari" lang="hi" xml:lang="hi">'
                     f"{_esc(chapter.colophon_devanagari)}</p>")
        if chapter.colophon_telugu:
            parts.append(f'<p class="colophon">{_esc(chapter.colophon_telugu)}</p>')
    if not prose:
        parts.append(f'<p class="colophon"><strong>॥ '
                     f"{_esc(chapter_ordinal(chapter.index))} అధ్యాయం సమాప్తం ॥"
                     "</strong></p>")
    return "\n".join(parts)


def write_epub(chapters, verses_or_output=None, output_path=None, *,
               verses=None, title="Telugu Book",
               subtitle="", cover_image="", glossary_entries=None,
               source_note="", introduction="", source_language="sanskrit",
               show_devanagari=True, author="", identifier=None,
               language="te", embed_fonts=True, prose=None,
               show_timestamps=False) -> Path:
    """Write a valid EPUB 3 file and return its Path. See module docstring.

    ``write_epub(chapters, verses, output_path, ...)`` is the primary
    form; ``write_epub(chapters, output_path, verses=verses, ...)`` is
    accepted too. A missing/unreadable cover or scene image is skipped,
    never fatal (same rule as the DOCX builder).
    """
    # Allow write_epub(chapters, output_path, verses=...) call shape.
    if isinstance(verses_or_output, (str, Path)):
        if output_path is None:
            output_path = verses_or_output
    elif verses is None:
        verses = verses_or_output
    if output_path is None:
        raise TypeError("write_epub requires an output_path")
    output_path = Path(output_path)
    title = str(title or "Telugu Book").strip() or "Telugu Book"
    chapter_list, verse_list = _normalize_inputs(chapters, verses)
    if prose is None:
        prose = source_language in {"hindi", "english"} or any(
            v.kind == "paragraph" for v in verse_list)
    glossary = _glossary_pairs(glossary_entries)

    images = _ImageStore()
    cover_href = images.add(cover_image, "cover") if cover_image else None
    if cover_href is None and not cover_image:
        # Match build_docx: fall back to the first scene image as cover art.
        for verse in verse_list:
            cover_href = images.add(verse.image_path, "cover")
            if cover_href:
                break

    # Build chapter documents first so scene images register in the store
    # before the manifest is written.
    documents: list[tuple[str, str, str]] = []  # id, href, xhtml
    toc_entries: list[tuple[str, str]] = []  # href, label

    cover_parts = ['<section class="cover">']
    if not prose:
        cover_parts.append("<p>॥ శ్రీగణేశాయ నమః ॥</p>")
    cover_parts.append(f"<h1>{_esc(title)}</h1>")
    cover_parts.append("<p>" + _esc(
        "తెలుగు అనువాదం" if prose else
        "ప్రతిపదార్థ — తాత్పర్య — వివరణ — భావ సహితం") + "</p>")
    if cover_href:
        cover_parts.append(f'<img src="{_esc(cover_href)}" alt="{_esc(title)}"/>')
    if subtitle:
        cover_parts.append(f"<p>{_esc(subtitle)}</p>")
    cover_parts.append("</section>")
    documents.append(("cover", "cover.xhtml",
                      _xhtml(title, "\n".join(cover_parts), language)))

    title_parts = ['<section class="title-page">', f"<h1>{_esc(title)}</h1>"]
    if subtitle:
        title_parts.append(f"<p>{_esc(subtitle)}</p>")
    title_parts.append("<p>" + _esc(
        "తెలుగు అనువాదం" if prose else
        "మూలము — ప్రతిపదార్థము — తాత్పర్యము — వివరణ — భావము సహితం") + "</p>")
    if source_note:
        title_parts.append(f"<p>{_esc(source_note)}</p>")
    title_parts.append(
        f'<p class="draft">{_esc(LBL_DRAFT_PROSE if prose else LBL_DRAFT)}</p>')
    title_parts.append("</section>")
    documents.append(("titlepage", "titlepage.xhtml",
                      _xhtml(title, "\n".join(title_parts), language)))

    if introduction and introduction.strip():
        body = f"<h1>{_esc(LBL_INTRO)}</h1>\n" + _paragraphs(introduction)
        documents.append(("introduction", "introduction.xhtml",
                          _xhtml(LBL_INTRO, body, language)))
        toc_entries.append(("introduction.xhtml", LBL_INTRO))

    for position, chapter in enumerate(chapter_list, start=1):
        href = f"chapter-{position:04d}.xhtml"
        label = chapter_label(chapter, verse_list, source_language,
                              prose=prose)
        body = _chapter_body(chapter, verse_list, images,
                             source_language, show_devanagari, prose=prose,
                             show_timestamps=show_timestamps)
        documents.append((f"chapter_{position:04d}", href,
                          _xhtml(label, body, language)))
        toc_entries.append((href, label))

    if glossary:
        rows = "\n".join(
            f"<dt>{_esc(term)}</dt><dd>{_esc(meaning)}</dd>"
            for term, meaning in glossary)
        body = f"<h1>{_esc(LBL_GLOSSARY)}</h1>\n<dl>\n{rows}\n</dl>"
        documents.append(("glossary", "glossary.xhtml",
                          _xhtml(LBL_GLOSSARY, body, language)))
        toc_entries.append(("glossary.xhtml", LBL_GLOSSARY))

    nav_items = "\n".join(
        f'<li><a href="{_esc(href)}">{_esc(label)}</a></li>'
        for href, label in toc_entries)
    nav_body = (f'<nav epub:type="toc" id="toc"><h1>{_esc(LBL_TOC)}</h1>'
                f"<ol>\n{nav_items}\n</ol></nav>")
    nav_xhtml = _xhtml(LBL_TOC, nav_body, language)

    fonts: list[tuple[str, str, str, Path]] = []
    if embed_fonts:
        for filename, family, weight in _BUNDLED_FONTS:
            path = _FONTS_DIR / filename
            if path.is_file():
                fonts.append((filename, family, weight, path))
    css = _css([(f[0], f[1], f[2]) for f in fonts])

    if identifier:
        book_id = str(identifier)
    else:
        seed = hashlib.sha256(
            f"{title}\n{subtitle}\n{len(chapter_list)}\n{len(verse_list)}"
            .encode("utf-8")).hexdigest()
        book_id = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, seed)}"
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest = ['<item id="nav" href="nav.xhtml" '
                'media-type="application/xhtml+xml" properties="nav"/>',
                '<item id="css" href="style.css" media-type="text/css"/>']
    for doc_id, href, _ in documents:
        manifest.append(f'<item id="{doc_id}" href="{href}" '
                        'media-type="application/xhtml+xml"/>')
    for filename, _family, _weight, _path in fonts:
        font_id = "font_" + re.sub(r"[^A-Za-z0-9]+", "_", filename)
        manifest.append(f'<item id="{font_id}" href="fonts/{filename}" '
                        'media-type="font/ttf"/>')
    for item_id, href, media, _path in images.items:
        properties = ' properties="cover-image"' if href == cover_href else ""
        manifest.append(f'<item id="{item_id}" href="{href}" '
                        f'media-type="{media}"{properties}/>')

    spine = ['<itemref idref="nav" linear="no"/>']
    spine += [f'<itemref idref="{doc_id}"/>' for doc_id, _href, _ in documents]

    creator = (f"<dc:creator>{_esc(author)}</dc:creator>\n    " if author else "")
    cover_meta = ""
    if cover_href:
        cover_id = next(i for i, href, _m, _p in images.items if href == cover_href)
        cover_meta = f'\n    <meta name="cover" content="{cover_id}"/>'
    opf = f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0"
         unique-identifier="bookid" xml:lang="{_esc(language)}">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">{_esc(book_id)}</dc:identifier>
    <dc:title>{_esc(title)}</dc:title>
    <dc:language>{_esc(language)}</dc:language>
    {creator}<meta property="dcterms:modified">{modified}</meta>{cover_meta}
  </metadata>
  <manifest>
    {chr(10).join("    " + item for item in manifest).strip()}
  </manifest>
  <spine>
    {chr(10).join("    " + item for item in spine).strip()}
  </spine>
</package>
"""
    container = """<?xml version="1.0" encoding="utf-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf"
              media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w") as archive:
        # EPUB rule: mimetype first, stored uncompressed, no extra field.
        info = zipfile.ZipInfo("mimetype")
        info.compress_type = zipfile.ZIP_STORED
        archive.writestr(info, "application/epub+zip")
        archive.writestr("META-INF/container.xml", container,
                         compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("OEBPS/content.opf", opf,
                         compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("OEBPS/nav.xhtml", nav_xhtml,
                         compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("OEBPS/style.css", css,
                         compress_type=zipfile.ZIP_DEFLATED)
        for _doc_id, href, xhtml in documents:
            archive.writestr(f"OEBPS/{href}", xhtml,
                             compress_type=zipfile.ZIP_DEFLATED)
        for filename, _family, _weight, path in fonts:
            archive.write(path, f"OEBPS/fonts/{filename}",
                          compress_type=zipfile.ZIP_DEFLATED)
        for _item_id, href, _media, path in images.items:
            archive.write(path, f"OEBPS/{href}",
                          compress_type=zipfile.ZIP_DEFLATED)
    return output_path


# Friendly alias for callers that think in build_* terms (cf. build_docx).
build_epub = write_epub

__all__ = ["write_epub", "build_epub", "LBL_GLOSSARY"]
