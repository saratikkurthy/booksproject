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
    line = line.strip(" ।॥|")
    words = line.split()
    if not line or len(line) > 90 or len(words) > 7:
        return False
    if re.search(r"[०-९0-9]$", line):
        return False  # numbered verse line, even if it contains ध्याय
    # Chapter headings end with the heading word (…ऽध्यायः, …सर्गः);
    # verse lines merely containing ध्याय/माहात्म्य are not headings.
    if re.search(r"(?:अध्याय|ऽध्याय|सर्ग|परिच्छेद|खण्ड|खंड|काण्ड|कांड|प्रकरण|उपदेश)ः?$", line):
        return True
    return line.startswith("अथ") and len(words) <= 3 and any(w in line for w in ("अध्याय", "सर्ग", "प्रकरण"))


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


_SPEAKERS = {
    "ऋषयः", "मुनयः", "देवाः", "वरुणः", "शिवः", "ब्रह्मा", "विष्णुः",
    "सञ्जयः", "धृतराष्ट्रः", "अर्जुनः", "कृष्णः", "श्रीभगवान्",
}
_HEADER_HINTS = (
    "maharishi university", "vedic literature collection", "upapurāṇa",
    "upapurana", "government oriental manuscripts library",
)
_VERSE_NUMBER_RE = re.compile(
    r"^(?P<body>.*\S)\s+(?:॥\s*)?(?P<num>[०-९0-9]{1,4})(?:\s*॥)?\s*$")
_COMBINING_RE = re.compile(r"\s+([\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962\u0963])")


def _normalize_line(line: str) -> str:
    line = line.replace("\u00a0", " ").replace("\u200c", "").replace("\u200d", "").strip()
    # Digital typeset PDFs often split conjuncts with spaces:
    # "वारुणोपपुराणम ्", "भस्मत्रिपुड्र ं", "कृ तोदकाः".
    line = _COMBINING_RE.sub(r"\1", line)
    line = re.sub(r"([\u0900-\u097f]ृ)\s+([\u0900-\u097f])", r"\1\2", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def _is_running_header(line: str) -> bool:
    # Devanagari running titles such as "वारुणोपपुराणम्" / "उपपुराण"
    # appear at page tops and must never become part of a verse.
    if re.fullmatch(r"[\u0900-\u097f ]*(?:उपपुराणम्|उपपुराण|पुराणम्)", line.strip()):
        return True
    lower = line.lower()
    if any(hint in lower for hint in _HEADER_HINTS):
        return True
    if re.fullmatch(r"[\ue000-\uf8ff\s]+", line):
        return True
    latin = len(re.findall(r"[A-Za-zĀ-ž]", line))
    devanagari = len(re.findall(r"[\u0900-\u097f]", line))
    if latin >= 8 and latin > devanagari * 2:
        return True
    # OCR-mangled running headers: brackets/carets plus digit clusters.
    symbols = len(re.findall(r"[\[\]{}()<>^@#%*+=~]", line))
    digits = len(re.findall(r"[0-9०-९]", line))
    return symbols >= 3 and digits >= 3


def _clean_lines(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        line = _normalize_line(raw)
        if not line or (line != UNREADABLE and _is_running_header(line)):
            continue
        # If correction collapsed several numbered verses into one long
        # line, split after each inline verse number so segmentation can
        # still separate them.
        if len(line) > 180:
            parts = re.split(r"(\s[०-९0-9]{1,3})\s+(?=[\u0900-\u097f])", line)
            parts = ["".join(parts[i:i + 2]).strip()
                     for i in range(0, len(parts), 2)]
            if len(parts) >= 2:
                out.extend(part.strip() for part in parts if part.strip())
                continue
        out.append(line)
    return out


def _is_speaker(line: str) -> bool:
    text = line.strip(" ।॥|")
    words = text.split()
    if not words or len(words) > 4:
        return False
    if text in _SPEAKERS:
        return True
    if words[-1] in {"उवाच", "ऊचुः", "उवाचः"}:
        return True
    return len(words) == 1 and text.endswith("ः") and len(text) <= 24


def _colophon_subtitle(line: str) -> str:
    text = line.strip(" ।॥|")
    text = re.sub(r"^(?:इति|इत्य)\S*\s+", "", text)
    text = re.sub(r"\s+\S*ऽ?ध्यायः$", "", text)
    text = re.sub(r"\s+\S*अध्यायः$", "", text)
    words = text.split()
    # Drop the book-name word (…पुराणे / …ग्रन्थे); what remains, if
    # anything, is the chapter subtitle, e.g. आख्यानकथनं.
    words = [w for w in words if not w.endswith(("पुराणे", "ग्रन्थे", "ग्रंथे", "वारुणे"))]
    subtitle = " ".join(words).strip()
    subtitle = re.sub(r"\s+नाम$", "", subtitle)
    subtitle = re.sub(r"र्नाम$", "ः", subtitle)
    subtitle = re.sub(r"चरिते$", "चरितं", subtitle)
    subtitle = re.sub(r"प्रवेशो$", "प्रवेशं", subtitle)
    return subtitle


def segment_pages(pages: list[tuple[int, str]]) -> tuple[list[Chapter], list[Verse]]:
    chapters: list[Chapter] = []
    verses: list[Verse] = []
    buffer: list[str] = []
    buffer_page: int | None = None
    pending_speaker = ""
    expected_number: int | None = None

    def ensure_chapter(page: int | None) -> Chapter:
        if not chapters:
            chapters.append(
                Chapter(1, "प्रारम्भः", devanagari_to_telugu("प्रारम्भः"), page))
        return chapters[-1]

    def add_verse(body: str, number: str | None, page: int | None,
                  kind: str = "verse", speaker: str = "") -> None:
        body = re.sub(r"\n{3,}", "\n\n", body).strip(" \n।|")
        if not body:
            return
        if UNREADABLE in body and body != UNREADABLE:
            parts = body.split(UNREADABLE)
            for index, part in enumerate(parts):
                if part.strip(" \n।|"):
                    add_verse(part, number, page, kind=kind, speaker=speaker)
                if index < len(parts) - 1:
                    add_verse(UNREADABLE, None, page, kind="unreadable")
            return
        if len(body) > 1400:
            for chunk in _split_long(body):
                add_verse(chunk, number, page, kind=kind, speaker=speaker)
                speaker = ""
            return
        chapter = ensure_chapter(page)
        if UNREADABLE in body or not contains_devanagari(body):
            if verses and verses[-1].is_unreadable and verses[-1].source_page == page:
                return
            if len(body) < 3 and UNREADABLE not in body:
                return
            verses.append(Verse(
                id=f"v{len(verses) + 1:06d}",
                global_index=len(verses) + 1,
                chapter_index=chapter.index,
                number=number or str(len(verses) + 1),
                devanagari=UNREADABLE, telugu=UNREADABLE,
                source_page=page, kind="unreadable", status="unreadable"))
            return
        verses.append(Verse(
            id=f"v{len(verses) + 1:06d}",
            global_index=len(verses) + 1,
            chapter_index=chapter.index,
            number=(number or "").translate(_DIGITS) or str(len(verses) + 1),
            devanagari=body,
            telugu=devanagari_to_telugu(body),
            speaker_devanagari=speaker,
            speaker_telugu=devanagari_to_telugu(speaker) if speaker else "",
            source_page=page, kind=kind))

    def flush_buffer() -> None:
        nonlocal buffer, pending_speaker
        if not buffer:
            return
        chunk = "\n".join(buffer).strip()
        buffer = []
        if not chunk:
            return
        # Remaining text is prose/commentary or an unnumbered verse.
        for para in re.split(r"\n\s*\n", chunk):
            para = para.strip()
            if para:
                kind = "verse" if "।" in para else "prose"
                add_verse(para, None, buffer_page, kind=kind,
                          speaker=pending_speaker)
                pending_speaker = ""

    for page_no, text in pages:
        for line in _clean_lines(text):
            stripped = line.strip(" ।॥|")
            # Invocation at the start of a chapter.
            if stripped in {"श्री गणेशाय नमः", "श्रीगणेशाय नमः",
                            "श्री गखेशाय नमः"} and not buffer:
                chapter = ensure_chapter(page_no)
                if not any(v.chapter_index == chapter.index for v in verses):
                    chapter.invocation_devanagari = stripped
                    chapter.invocation_telugu = devanagari_to_telugu(stripped)
                    continue
            # Chapter colophon: belongs to the chapter just finished.
            if re.match(r"^(?:इति|इत्य)\S*\s+.*(?:अध्याय|ध्याय)ः?$", stripped):
                flush_buffer()
                chapter = ensure_chapter(page_no)
                chapter.colophon_devanagari = stripped
                chapter.colophon_telugu = devanagari_to_telugu(stripped)
                subtitle = _colophon_subtitle(stripped)
                if subtitle:
                    chapter.subtitle_devanagari = subtitle
                    chapter.subtitle_telugu = devanagari_to_telugu(subtitle)
                expected_number = None
                continue
            if _is_heading(line):
                flush_buffer()
                title = stripped
                current = ensure_chapter(page_no)
                has_verses = any(v.chapter_index == current.index for v in verses)
                if has_verses or current.colophon_devanagari:
                    chapters.append(Chapter(
                        index=len(chapters) + 1,
                        title_devanagari=title,
                        title_telugu=devanagari_to_telugu(title),
                        source_page=page_no))
                else:
                    current.title_devanagari = title
                    current.title_telugu = devanagari_to_telugu(title)
                    current.source_page = page_no
                expected_number = 1
                pending_speaker = ""
                continue
            if not verses and not buffer and re.fullmatch(
                    r"[\u0900-\u097f ]+(?:पुराणम्|पुराणं|ग्रन्थः|ग्रंथः)", stripped):
                continue  # book title line on the first page
            if not buffer and _is_speaker(line):
                pending_speaker = stripped
                continue
            if line == UNREADABLE:
                flush_buffer()
                add_verse(UNREADABLE, None, page_no, kind="unreadable")
                continue
            if buffer and re.fullmatch(r"[०-९0-9]{1,4}", line):
                number = int(line.translate(_DIGITS))
                if expected_number is None or abs(number - expected_number) <= 1:
                    add_verse("\n".join(buffer), str(number),
                              buffer_page or page_no, speaker=pending_speaker)
                    buffer = []
                    pending_speaker = ""
                    expected_number = number + 1
                    continue
            # Numbered verse ending (typeset books often have no danda:
            # "... भजे १"). Accept only plausible sequential numbers so
            # commentary lines ending in a number are not split wrongly.
            match = _VERSE_NUMBER_RE.match(line)
            if match:
                number = int(match.group("num").translate(_DIGITS))
                plausible = (
                    expected_number is None
                    or number == expected_number
                    or (expected_number == 1 and number <= 3)
                    or abs(number - expected_number) <= 1
                    or (buffer and expected_number < number
                        <= expected_number + 3
                        and len(" ".join(buffer)) > 80))
                if plausible and contains_devanagari(match.group("body")):
                    buffer.append(match.group("body").strip())
                    if (expected_number and number > expected_number
                            and len(buffer) >= 4):
                        # Several two-line verses merged because their
                        # printed numbers were lost in OCR/correction.
                        start = expected_number
                        lines = [item for item in buffer
                                 if not _is_speaker(item)]
                        for offset in range(0, len(lines), 2):
                            add_verse("\n".join(lines[offset:offset + 2]),
                                      str(start + offset // 2),
                                      buffer_page or page_no,
                                      speaker=pending_speaker)
                            pending_speaker = ""
                    else:
                        add_verse("\n".join(buffer), str(number),
                                  buffer_page or page_no,
                                  speaker=pending_speaker)
                    buffer = []
                    pending_speaker = ""
                    expected_number = number + 1
                    continue
            if "॥" in line or "||" in line:
                buffer.append(line)
                chunk = "\n".join(buffer)
                buffer = []
                pos = 0
                found = False
                for verse_match in _VERSE_END_RE.finditer(chunk):
                    body = verse_match.group("body").strip()
                    segment = chunk[verse_match.start():verse_match.end()]
                    if not body or ("॥" not in segment and "||" not in segment):
                        continue
                    found = True
                    add_verse(body, verse_match.group("num"),
                              buffer_page or page_no, speaker=pending_speaker)
                    pending_speaker = ""
                    pos = verse_match.end()
                rest = chunk[pos:].strip() if found else chunk
                if rest:
                    buffer = [rest]
                continue
            if not buffer:
                buffer_page = page_no
            buffer.append(line)
    flush_buffer()
    if not chapters:
        ensure_chapter(pages[0][0] if pages else None)
    return chapters, verses
