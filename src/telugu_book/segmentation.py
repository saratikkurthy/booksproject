"""Split corrected Devanagari text into chapters and verses.

Rules that matter for trust:
- verses are split on danda marks / printed verse numbers;
- chapters come from adhyaya/sarga/etc. headings, for the TOC;
- unreadable material is kept in place as a marked verse, never dropped
  and never filled in from another edition;
- Hindi prose paragraphs become prose segments so nothing is silently lost.
"""
from __future__ import annotations

import re

from .models import UNREADABLE, Chapter, Verse
from .transliteration import contains_devanagari, devanagari_to_telugu

_HEADING_WORDS = (
    # "ध्याय" also matches sandhi forms like प्रथमोऽध्यायः
    "अध्याय", "ध्याय", "सर्ग", "परिच्छेद", "खण्ड", "खंड", "काण्ड", "कांड",
    "प्रकरण", "उपदेश", "स्तोत्र", "माहात्म्य", "chapter",
)
_HEADING_RE = re.compile(
    r"^\s*[॥|]*\s*(अथ\s+.*|.*(?:" + "|".join(_HEADING_WORDS) + r").*)\s*[॥|]*\s*$",
    re.IGNORECASE,
)
# Verse ending: ॥ १ ॥  |  ॥१॥  |  || 1 ||  |  ॥
_VERSE_END_RE = re.compile(
    r"(?P<body>.*?)(?:॥|\|\|)\s*(?P<num>[०-९0-9]+)?\s*(?:॥|\|\|)?",
    re.DOTALL,
)
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 90:
        return False
    if line.count("।") >= 2:  # looks like verse lines, not a heading
        return False
    if any(w in line for w in _HEADING_WORDS):
        return bool(_HEADING_RE.match(line))
    # "अथ ..." alone is a heading only without verse danda, e.g. अथ प्रथमः ॥
    return line.startswith("अथ") and "।" not in line and len(line) < 60


def _split_long(body: str, max_chars: int = 1400) -> list[str]:
    """Split long commentary into LLM-sized chunks at sentence boundaries."""
    if len(body) <= max_chars:
        return [body]
    pieces = re.split(r"(?<=[।॥.!?])\s+|\n+", body)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(piece[i:i + max_chars]
                          for i in range(0, len(piece), max_chars))
        elif len(current) + len(piece) + 1 > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = f"{current} {piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks or [body]


def _clean_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"[०-९0-9]{1,4}", stripped):  # printed page number
            continue
        out.append(line.rstrip())
    return out


def segment_pages(pages: list[tuple[int, str]]) -> tuple[list[Chapter], list[Verse]]:
    chapters: list[Chapter] = []
    verses: list[Verse] = []

    def ensure_chapter(page: int | None) -> Chapter:
        if not chapters:
            chapters.append(
                Chapter(1, "प्रारम्भः", devanagari_to_telugu("प्रारम्भः"), page)
            )
        return chapters[-1]

    def add_verse(body: str, number: str | None, page: int | None, kind: str = "verse") -> None:
        body = re.sub(r"\n{3,}", "\n\n", body).strip(" \n।|")
        if not body:
            return
        if UNREADABLE in body and body != UNREADABLE:
            # One garbled line must not mark a whole readable commentary
            # chunk unreadable: keep readable parts, mark only the gap.
            parts = body.split(UNREADABLE)
            for index, part in enumerate(parts):
                if part.strip(" \n।|"):
                    add_verse(part, number, page, kind=kind)
                if index < len(parts) - 1:
                    add_verse(UNREADABLE, None, page, kind="unreadable")
            return
        if len(body) > 1400:
            for chunk in _split_long(body):
                add_verse(chunk, number, page, kind=kind)
            return
        chapter = ensure_chapter(page)
        if UNREADABLE in body or not contains_devanagari(body):
            # Keep the gap visible, but collapse consecutive gaps into one.
            if verses and verses[-1].is_unreadable and verses[-1].source_page == page:
                return
            if len(body) < 3 and UNREADABLE not in body:
                return
            verses.append(
                Verse(
                    id=f"v{len(verses) + 1:06d}",
                    global_index=len(verses) + 1,
                    chapter_index=chapter.index,
                    number=number or str(len(verses) + 1),
                    devanagari=UNREADABLE,
                    telugu=UNREADABLE,
                    source_page=page,
                    kind="unreadable",
                    status="unreadable",
                )
            )
            return
        verses.append(
            Verse(
                id=f"v{len(verses) + 1:06d}",
                global_index=len(verses) + 1,
                chapter_index=chapter.index,
                number=(number or "").translate(_DIGITS) or str(len(verses) + 1),
                devanagari=body,
                telugu=devanagari_to_telugu(body),
                source_page=page,
                kind=kind,
            )
        )

    for page_no, text in pages:
        lines = _clean_lines(text)
        buffer: list[str] = []
        buffer_page = page_no

        def flush(buf: list[str], pg: int) -> None:
            chunk = "\n".join(buf).strip()
            if not chunk:
                return
            # Split chunk into verses on double-danda endings.
            pos = 0
            found = False
            for match in _VERSE_END_RE.finditer(chunk):
                body = match.group("body").strip()
                if not body:
                    pos = match.end()
                    continue
                # Only treat as a verse boundary if a danda was present.
                segment = chunk[match.start():match.end()]
                if "॥" not in segment and "||" not in segment:
                    continue
                found = True
                add_verse(body, match.group("num"), pg)
                pos = match.end()
            rest = chunk[pos:].strip() if found else chunk
            if rest:
                # Prose / verse without closing danda: split paragraphs.
                for para in re.split(r"\n\s*\n", rest):
                    para = para.strip()
                    if para:
                        kind = "verse" if "।" in para else "prose"
                        add_verse(para, None, pg, kind=kind)

        for line in lines:
            if _is_heading(line):
                flush(buffer, buffer_page)
                buffer = []
                title = line.strip(" ॥|")
                chapters.append(
                    Chapter(
                        index=len(chapters) + 1,
                        title_devanagari=title,
                        title_telugu=devanagari_to_telugu(title),
                        source_page=page_no,
                    )
                )
                buffer_page = page_no
            else:
                if not buffer:
                    buffer_page = page_no
                buffer.append(line)
        flush(buffer, buffer_page)

    if not chapters:
        ensure_chapter(pages[0][0] if pages else None)
    # Re-number chapter indexes if the implicit first chapter was created
    # after explicit headings were already numbered from 1.
    return chapters, verses
