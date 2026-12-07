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


# No book-specific speaker/header lists: speakers and running headers are
# recognised by generic shape/repetition so the same code works for any
# Sanskrit/Hindi book.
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
    # Short Devanagari running titles (book/section name at a page top)
    # must never become part of a verse, whatever the book is.
    if re.fullmatch(
            r"[\u0900-\u097f ]{0,40}?"
            r"(?:पुराणम्|उपनिषद्|संहिता|ग्रन्थः|ग्रंथः|काण्डम्|माहात्म्यम्)",
            line.strip()):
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
    if words[-1] in {"उवाच", "ऊचुः", "उवाचः", "आह", "प्राह"}:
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
    words = [w for w in words if not w.endswith(
        ("पुराणे", "ग्रन्थे", "ग्रंथे", "निषदि", "संहितायाम्", "काण्डे"))]
    subtitle = " ".join(words).strip()
    subtitle = re.sub(r"\s+नाम$", "", subtitle)
    subtitle = re.sub(r"र्नाम$", "ः", subtitle)
    return subtitle


def segment_pages(pages: list[tuple[int, str]],
                  source_language: str = "sanskrit") -> tuple[list[Chapter], list[Verse]]:
    if source_language in {"hindi", "english"}:
        return segment_prose_pages(pages, source_language)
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

    # Generic running-header detection for any book: a short line repeated
    # on many pages is a header/footer, not verse text.
    repeated_headers: set[str] = set()
    if len(pages) >= 3:
        page_counts: dict[str, int] = {}
        for _page_no, text in pages:
            for line in set(_clean_lines(text)):
                if (len(line) <= 80 and not _VERSE_NUMBER_RE.match(line)
                        and not _is_speaker(line) and not _is_heading(line)):
                    page_counts[line] = page_counts.get(line, 0) + 1
        repeated_headers = {
            line for line, count in page_counts.items()
            if count >= 3 and count >= len(pages) * 0.4}

    for page_no, text in pages:
        for line in _clean_lines(text):
            if line in repeated_headers:
                continue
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
            if _is_speaker(line):
                # A speaker heading is a hard boundary even when the
                # previous verse's printed number was lost. Previously it
                # was merged into that verse (Varuna 1.7 + वरुण उवाच +
                # 1.8), shifting every following meaning.
                if buffer:
                    if expected_number is not None and len(buffer) <= 2:
                        add_verse("\n".join(buffer), str(expected_number),
                                  buffer_page or page_no,
                                  speaker=pending_speaker)
                        buffer = []
                        expected_number += 1
                    else:
                        flush_buffer()
                pending_speaker = stripped
                continue
            if line == UNREADABLE:
                flush_buffer()
                add_verse(UNREADABLE, None, page_no, kind="unreadable")
                continue
            if re.fullmatch(r"[०-९0-9]{1,4}", line):
                number = int(line.translate(_DIGITS))
                if buffer and (expected_number is None
                               or abs(number - expected_number) <= 1):
                    add_verse("\n".join(buffer), str(number),
                              buffer_page or page_no, speaker=pending_speaker)
                    buffer = []
                    pending_speaker = ""
                    expected_number = number + 1
                # Otherwise it is a printed page number / OCR fragment;
                # never let it become part of a verse.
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
    # OCR/correction can lose or duplicate a printed verse number. If a
    # chapter's numbers are not strictly increasing, renumber that chapter
    # sequentially from its first printed number instead of showing
    # duplicate headings such as 1.7, 1.7, 1.8.
    for chapter in chapters:
        chapter_verses = [v for v in verses
                          if v.chapter_index == chapter.index
                          and not v.is_unreadable]
        numbers = []
        for verse in chapter_verses:
            try:
                numbers.append(int(verse.number))
            except (TypeError, ValueError):
                numbers.append(None)
        # A restart at 1 after many verses is a genuine subsection in some
        # books; only isolated duplicates/out-of-order numbers are repaired.
        isolated = any(
            b <= a and not (b == 1 and a > 5)
            for a, b in zip(numbers, numbers[1:]))
        if (len(numbers) > 1 and all(number is not None for number in numbers)
                and isolated):
            start = numbers[0]
            for offset, verse in enumerate(chapter_verses):
                verse.number = str(start + offset)
    return chapters, verses


# ---------------------------------------------------------------------------
# Hindi / English prose segmentation
# ---------------------------------------------------------------------------

_ENGLISH_NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    "thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    "twenty[- ]one|twenty[- ]two|twenty[- ]three|twenty[- ]four|"
    "twenty[- ]five|twenty[- ]six|twenty[- ]seven|twenty[- ]eight|"
    "twenty[- ]nine|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred")
_ENGLISH_CHAPTER_RE = re.compile(
    r"^(?:chapter|part|book|section)\s+"
    r"(?:\d{1,3}|[ivxlcdm]{1,8}|" + _ENGLISH_NUMBER_WORDS + r")"
    r"(?:\s*[:.\-–—]\s*.*)?$",
    re.IGNORECASE)
_ENGLISH_NUMBERED_HEADING_RE = re.compile(
    r"^\d{1,3}[.)]\s+[A-Z][^.!?]{2,80}$")
_HINDI_CHAPTER_RE = re.compile(
    r"^(?:अध्याय|भाग|खण्ड|खंड|परिच्छेद|प्रकरण)\s*"
    r"(?:[०-९0-9]{1,3}|पहला|दूसरा|तीसरा|चौथा|पाँचवाँ|छठा|सातवाँ|आठवाँ|नौवाँ|दसवाँ)?"
    r"(?:\s*[:.\-–—]\s*.*)?$")
_HINDI_NUMBERED_HEADING_RE = re.compile(
    r"^[०-९0-9]{1,3}[.)]\s+[\u0900-\u097f][^।.!?]{2,80}$")


def _is_prose_heading(line: str, source_language: str) -> bool:
    text = line.strip(" \t")
    if not text or len(text) > 110:
        return False
    if source_language == "english":
        if _ENGLISH_CHAPTER_RE.match(text):
            return True
        # Numbered title-case headings, e.g. "1. The Beginning".
        if _ENGLISH_NUMBERED_HEADING_RE.match(text):
            words = text.split()[1:]
            return bool(words) and sum(
                1 for w in words if w[:1].isupper()) >= max(1, len(words) // 2)
        return False
    return bool(_HINDI_CHAPTER_RE.match(text)
                or _HINDI_NUMBERED_HEADING_RE.match(text))


def _join_wrapped(lines: list[str]) -> str:
    text = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not text:
            text = line
        elif text.endswith("-") and line[:1].islower():
            text = text[:-1] + line  # hyphenated word split across lines
        else:
            text = f"{text} {line}"
    return re.sub(r"\s+", " ", text).strip()


def segment_prose_pages(
        pages: list[tuple[int, str]],
        source_language: str) -> tuple[list[Chapter], list[Verse]]:
    """Segment Hindi/English prose into chapters and paragraphs.

    Paragraph breaks come from blank lines where present; for digital/OCR
    text without blank lines, a short final wrapped line ending in
    sentence punctuation is treated as the paragraph end. Long paragraphs
    are split at sentence boundaries so each local-LLM translation call
    stays bounded. Unreadable markers stay in place.
    """
    chapters: list[Chapter] = []
    verses: list[Verse] = []
    buffer: list[str] = []
    buffer_page: int | None = None

    def ensure_chapter(page: int | None) -> Chapter:
        if not chapters:
            chapters.append(Chapter(
                index=1, title_devanagari="", title_telugu="",
                source_page=page))
        return chapters[-1]

    def add_paragraph(text: str, page: int | None) -> None:
        text = text.strip()
        if not text:
            return
        if UNREADABLE in text and text != UNREADABLE:
            parts = text.split(UNREADABLE)
            for index, part in enumerate(parts):
                if part.strip():
                    add_paragraph(part, page)
                if index < len(parts) - 1:
                    add_paragraph(UNREADABLE, page)
            return
        if len(text) > 1600:
            for chunk in _split_long(text, max_chars=1600):
                add_paragraph(chunk, page)
            return
        chapter = ensure_chapter(page)
        own = sum(1 for v in verses if v.chapter_index == chapter.index)
        unreadable = text == UNREADABLE
        verses.append(Verse(
            id=f"v{len(verses) + 1:06d}",
            global_index=len(verses) + 1,
            chapter_index=chapter.index,
            number=str(own + 1),
            devanagari=text,
            telugu=UNREADABLE if unreadable else "",
            source_text=text,
            translation="",
            source_language=source_language,
            source_page=page,
            kind="unreadable" if unreadable else "paragraph",
            status="unreadable" if unreadable else "pending"))

    def flush() -> None:
        nonlocal buffer, buffer_page
        if buffer:
            add_paragraph(_join_wrapped(buffer), buffer_page)
        buffer = []
        buffer_page = None

    # Repeated short lines across pages are running headers/footers.
    repeated: set[str] = set()
    if len(pages) >= 3:
        counts: dict[str, int] = {}
        for _page_no, text in pages:
            for line in {ln.strip() for ln in text.splitlines() if ln.strip()}:
                if len(line) <= 80 and not _is_prose_heading(
                        line, source_language):
                    counts[line] = counts.get(line, 0) + 1
        repeated = {line for line, count in counts.items()
                    if count >= 3 and count >= len(pages) * 0.4}

    for page_no, text in pages:
        raw_lines = text.splitlines()
        lengths = sorted(len(ln.strip()) for ln in raw_lines
                         if len(ln.strip()) >= 30)
        typical = lengths[int(len(lengths) * 0.75)] if lengths else 0
        previous_line = ""
        for raw in raw_lines:
            line = re.sub(r"\s+", " ", raw.replace("\u00a0", " ")).strip()
            if not line:
                flush()
                previous_line = ""
                continue
            if line in repeated:
                continue
            if re.fullmatch(r"[0-9०-९]{1,4}", line):
                continue  # printed page number
            if _is_prose_heading(line, source_language):
                flush()
                current = ensure_chapter(page_no)
                has_paragraphs = any(
                    v.chapter_index == current.index for v in verses)
                title_telugu = (devanagari_to_telugu(line)
                                if source_language == "hindi" else line)
                if has_paragraphs:
                    chapters.append(Chapter(
                        index=len(chapters) + 1,
                        title_devanagari=line,
                        title_telugu=title_telugu,
                        source_page=page_no,
                        title_source=line,
                        title_translation=title_telugu))
                else:
                    current.title_devanagari = line
                    current.title_telugu = title_telugu
                    current.source_page = page_no
                    current.title_source = line
                    current.title_translation = title_telugu
                previous_line = ""
                continue
            if line == UNREADABLE:
                flush()
                add_paragraph(UNREADABLE, page_no)
                previous_line = ""
                continue
            # No blank line: previous wrapped line was short and ended a
            # sentence, so this line starts a new paragraph.
            if (buffer and previous_line
                    and re.search(r"[.!?।॥][\"'”’)]?$", previous_line)
                    and typical >= 55
                    and len(previous_line) < typical * 0.78
                    and (len(buffer) >= 2
                         or len(_join_wrapped(buffer)) > typical * 1.2)):
                flush()
            if not buffer:
                buffer_page = page_no
            buffer.append(line)
            previous_line = line
        # Page end: keep an unfinished paragraph open for the next page
        # (no terminal punctuation), otherwise close it.
        if buffer and re.search(r"[.!?।॥][\"'”’)]?$",
                                _join_wrapped(buffer)):
            flush()
    flush()
    if not chapters:
        ensure_chapter(pages[0][0] if pages else None)
    return chapters, verses
