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
from .prose_text import (dedupe_adjacent_sentences, is_garbage_source,
                         source_text_quality,
                         is_plausible_heading, is_publisher_matter,
                         is_separator_block, is_tiny_noncontent,
                         normalize_om_misreads, publisher_matter_score)
from .transliteration import (
    contains_devanagari, contains_telugu, devanagari_to_telugu)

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


# OCR/correction variants of chapter words: अध्याय is routinely read as
# अद्याय/अघ्याय/अध्यायम्, सर्ग as सग, परिच्छेद as परिछेद, etc. Headings are
# recognised by an ordinal next to a heading word, a heading word at the
# end of a short line, or अथ + heading word -- never by a heading word
# merely occurring inside a verse line.
_HEADING_WORD_RE = (
    r"(?:अध्याय|अद्याय|अघ्याय|ऽध्याय|ध्याय|सर्ग|सग|परिच्छेद|परिछेद|"
    r"खण्ड|खंड|काण्ड|कांड|प्रकरण|प्रकरन|उपदेश)")
_ORDINAL_RE = (
    r"(?:प्रथम|द्वितीय|तृतीय|चतुर्थ|पञ्चम|पंचम|षष्ठ|सप्तम|अष्टम|नवम|"
    r"दशम|एकादश|द्वादश|त्रयोदश|चतुर्दश|पञ्चदश|पंचदश|षोडश|सप्तदश|"
    r"अष्टादश|एकोनविंश|विंश|एकविंश|द्वाविंश|त्रयोविंश|चतुर्विंश|"
    r"पञ्चविंश|षड्विंश|सप्तविंश|अष्टाविंश|एकोनत्रिंश|त्रिंश)")


def _is_heading(line: str) -> bool:
    line = line.strip(" ।॥|")
    words = line.split()
    if not line or len(line) > 100 or len(words) > 9:
        return False
    compact = re.sub(r"[\s।॥|]", "", line)
    # "अध्यायः ६" / "अध्याय 6" is a heading; a verse line ending in its
    # printed number is not, even if it contains ध्याय.
    if re.search(r"[०-९0-9]$", line):
        return bool(re.fullmatch(
            _HEADING_WORD_RE + r"[ःम्]*[०-९0-9]{1,3}", compact)
            or re.fullmatch(
                r"[०-९0-9]{1,3}" + _HEADING_WORD_RE + r"[ःम्]*", compact))
    # Ordinal + heading word, allowing a short subtitle after it:
    # षष्ठोऽध्यायः, षष्ठो अध्यायः दक्षचरितम्, अथ सप्तमः सर्गः.
    if re.search(_ORDINAL_RE + r"[ोःम्]*" + _HEADING_WORD_RE, compact):
        return True
    # Heading word at the end of a short line: …ऽध्यायः, …सर्गः, अध्यायम्.
    if len(words) <= 6 and re.search(
            _HEADING_WORD_RE + r"[ःम्]*$", compact):
        return True
    return bool(line.startswith("अथ") and len(words) <= 5
                and re.search(_HEADING_WORD_RE, compact))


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
# OCR often merges the printed verse number with a following syllable
# fragment at the line end: "... सः ११येव", "... पिनाकिनः ३िर्म".
# The digits are still the printed number when sequentially plausible.
_VERSE_NUMBER_SUFFIX_RE = re.compile(
    r"^(?P<body>.*\S)\s+(?P<num>[०-९0-9]{1,4})"
    r"(?P<suffix>[\u0900-\u097f]{1,5})\s*$")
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
        if len(line) > 100:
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
    # OCR often merges a speaker heading into one token, e.g.
    # श्रीसत्युवाच / प्रजापतिरुवाच / सन्तुष्टोवाच. A short line of at most
    # two tokens ending in उवाच/ऊचुः is a speaker heading, not a verse;
    # a full verse line merely ending in उवाच has more words.
    if len(words) <= 2 and len(text) <= 32 and re.search(
            r"(?:उवाच|ऊचुः|उवाचः|[यर]ुवाच|ोवाच)$", text):
        return True
    return len(words) == 1 and text.endswith("ः") and len(text) <= 24


def _is_invocation(line: str) -> bool:
    """Short opening invocation, e.g. ॥ श्रीगणेशाय नमः ॥ / ॐ नमः शिवाय."""
    text = line.strip(" ।॥|")
    words = text.split()
    if not words or len(words) > 5 or len(text) > 48:
        return False
    if text in {"श्री गणेशाय नमः", "श्रीगणेशाय नमः", "श्री गखेशाय नमः"}:
        return True
    if re.fullmatch(r"ॐ\s+नमः\s+[\u0900-\u097f]{2,24}", text):
        return True
    return bool(re.fullmatch(
        r"(?:ॐ\s*)?(?:श्री\s*)?[\u0900-\u097f]{2,24}(?:\s+[\u0900-\u097f]{2,24})?"
        r"\s*नमः", text))


# Book-name locative markers in a colophon: इति श्री<book>पुराणे <subtitle> …
_BOOK_LOCATIVE_MARKERS = (
    "पुराणे", "ग्रन्थे", "ग्रंथे", "संहितायाम्", "काण्डे", "कांडे",
    "निषदि", "माहात्म्ये", "स्तोत्रे", "कथायाम्",
)


def _is_colophon(line: str) -> bool:
    """Chapter colophon, including OCR-merged forms with no spaces.

    Examples: इति श्रीवारुणोपपुराणे आख्यानकथनं प्रथमोऽध्यायः,
    इतयुपपुराणेवारुणेलिङ्गानकथनं नाम तृतीयोऽध्यायः (merged, no space
    after इति), इति …कथनं नाम, इति … समाप्तम्.
    """
    text = line.strip(" ।॥|")
    if not text or len(text) > 140:
        return False
    if not re.match(r"^(?:इति|इत्य|इतय|इती|इतिः)", text):
        return False
    compact = re.sub(r"\s+", "", text)
    if re.search(_HEADING_WORD_RE + r"[ःम्]*$", compact):
        return True
    if re.search(r"(?:समाप्तम्|समाप्तः|समाप्ता|समापतम्|समाप्त)$", compact):
        return True
    # इति <book>पुराणे <subtitle> नाम  (no chapter ordinal printed)
    return bool(re.search(r"नाम$", text)
                and any(marker in text for marker in _BOOK_LOCATIVE_MARKERS))


def _colophon_subtitle(line: str) -> str:
    text = line.strip(" ।॥|")
    # Strip the इति/इत्य/इतय prefix even when OCR merged it with the
    # following book name (इतयुपपुराणे…), without eating the subtitle.
    text = re.sub(r"^(?:इति|इत्य|इतय)", "", text).strip()
    kept: list[str] = []
    for word in text.split():
        word = word.strip(" ।॥|")
        if not word:
            continue
        # Drop everything up to and including a book-name locative
        # marker, keeping any merged subtitle after it:
        # वारणोपपुराणेकालहरणंनाम -> कालहरणंनाम,
        # श्रीवारुणोपपुराणेएकादशोऽध्यायः -> एकादशोऽध्यायः (dropped below).
        from_book_phrase = False
        for marker in _BOOK_LOCATIVE_MARKERS:
            if marker in word:
                word = word.split(marker, 1)[1]
                from_book_phrase = True
                break
        if not word:
            continue
        if from_book_phrase:
            # A second merged book-adjective locative may precede the
            # subtitle: …पुराणेवारुणेकालहरणंनाम -> कालहरणंनाम.
            word = re.sub(r"^[^\sे]{2,14}े(?=[\u0900-\u097f]{4,})",
                          "", word, count=1)
        word = re.sub(r"^श्री", "", word)
        # Chapter ordinal / heading words are not a subtitle.
        if re.search(_HEADING_WORD_RE + r"[ःम्]*$", word):
            continue
        if word in {"नाम", "समाप्तम्", "समाप्तः", "समाप्ता"}:
            continue
        # …कथनंनाम / …हरणंनाम: the trailing नाम is colophon boilerplate.
        word = re.sub(r"(?<=ं)नाम$", "", word)
        word = re.sub(r"र्नाम$", "ः", word)
        if word:
            kept.append(word)
    return " ".join(kept).strip()


def _fragment_lines(verse: Verse) -> list[str]:
    return [line for line in verse.devanagari.splitlines() if line.strip()]


def _is_short_fragment(verse: Verse) -> bool:
    return (not verse.is_unreadable
            and len(_fragment_lines(verse)) <= 2
            and len(verse.devanagari) <= 120)


def _is_tiny_fragment(verse: Verse, median_len: float = 0) -> bool:
    """A half-verse-sized fragment (one short line).

    Shortness is relative to the chapter's typical verse length, so a
    book of genuinely short verses does not have full verses merged.
    """
    threshold = min(65.0, median_len * 0.75) if median_len else 65.0
    return (not verse.is_unreadable
            and len(_fragment_lines(verse)) == 1
            and len(verse.devanagari) <= threshold)


def _merge_fragment(fragment: Verse, target: Verse, prepend: bool) -> None:
    if prepend:
        target.devanagari = fragment.devanagari + "\n" + target.devanagari
    else:
        target.devanagari = target.devanagari + "\n" + fragment.devanagari
    target.telugu = devanagari_to_telugu(target.devanagari)
    speakers = []
    for speaker in ((fragment.speaker_devanagari, target.speaker_devanagari)
                    if prepend else
                    (target.speaker_devanagari, fragment.speaker_devanagari)):
        if speaker and speaker not in speakers:
            speakers.append(speaker)
    if speakers:
        target.speaker_devanagari = " / ".join(speakers)
        target.speaker_telugu = devanagari_to_telugu(target.speaker_devanagari)
    if fragment.source_page is not None and (
            target.source_page is None
            or fragment.source_page < target.source_page):
        target.source_page = fragment.source_page


def _merge_numbered_fragments(
        chapters: list[Chapter], verses: list[Verse],
        explicit_numbers: list[int | None]) -> list[Verse]:
    """Let reliable printed verse numbers govern the verse count.

    In typeset numbered books a speaker heading can fall in the middle
    of a verse, and OCR can split a verse into an unnumbered half plus a
    numbered half. Counting both halves inflates the book (337 segments
    for a 319-verse book). When a chapter's printed numbers are present
    and mostly sequential, an unnumbered short fragment between
    consecutive printed numbers belongs to the following numbered verse;
    a fragment filling a gap in the printed sequence is kept as that
    missing verse; a tiny trailing fragment belongs to the last verse.
    Chapters without reliable printed numbers are left untouched, so
    unnumbered/commentary books keep their existing behaviour.
    """
    if len(explicit_numbers) != len(verses):
        return verses
    result: list[Verse] = []
    by_chapter: dict[int, list] = {}
    for verse, explicit in zip(verses, explicit_numbers):
        by_chapter.setdefault(verse.chapter_index, []).append(
            [verse, explicit])
    for chapter in chapters:
        items = by_chapter.get(chapter.index, [])
        if not items:
            continue
        explicit_values = [exp for _verse, exp in items if exp is not None]
        reliable = False
        if ((len(explicit_values) >= 4
                and len(explicit_values) >= len(items) * 0.25)
                or (len(explicit_values) >= 3
                    and len(explicit_values) >= len(items) * 0.5)):
            pairs = list(zip(explicit_values, explicit_values[1:]))
            good = sum(1 for a, b in pairs if 0 <= b - a <= 5)
            reliable = bool(pairs) and good >= len(pairs) * 0.7
        if not reliable:
            result.extend(verse for verse, _exp in items)
            continue
        lengths = sorted(len(verse.devanagari) for verse, _exp in items
                         if not verse.is_unreadable)
        median_len = lengths[len(lengths) // 2] if lengths else 0
        output: list[list] = []
        index = 0
        while index < len(items):
            verse, explicit = items[index]
            if explicit is not None:
                if output and output[-1][1] is not None \
                        and explicit <= output[-1][1]:
                    prev_verse, prev_explicit = output[-1]
                    if explicit == prev_explicit and (
                            _is_tiny_fragment(verse, median_len)
                            or _is_tiny_fragment(prev_verse, median_len)):
                        _merge_fragment(verse, prev_verse, prepend=False)
                        index += 1
                        continue
                    if explicit < prev_explicit and _is_tiny_fragment(verse, median_len):
                        _merge_fragment(verse, prev_verse, prepend=False)
                        index += 1
                        continue
                verse.number = str(explicit)
                output.append([verse, explicit])
                index += 1
                continue
            if verse.is_unreadable or not _is_short_fragment(verse):
                output.append([verse, None])
                index += 1
                continue
            group = [verse]
            look = index + 1
            while look < len(items) and items[look][1] is None \
                    and _is_short_fragment(items[look][0]):
                group.append(items[look][0])
                look += 1
            next_explicit = items[look][1] if look < len(items) else None
            prev = output[-1] if output and output[-1][1] is not None else None
            if next_explicit is not None and prev is not None \
                    and next_explicit in (prev[1], prev[1] + 1):
                # Between consecutive printed numbers (or a duplicate):
                # the fragment is the first half of the numbered verse
                # that follows, e.g. a speaker heading mid-verse.
                for fragment in reversed(group):
                    _merge_fragment(fragment, items[look][0], prepend=True)
            elif next_explicit is not None and prev is None:
                # Leading fragment before the first numbered verse.
                for fragment in reversed(group):
                    _merge_fragment(fragment, items[look][0], prepend=True)
            elif next_explicit is not None and prev is not None \
                    and next_explicit > prev[1] + 1:
                # Gap in printed numbers: fragments are the missing
                # verse(s); any excess belongs to the following verse.
                gap = next_explicit - prev[1] - 1
                for offset, fragment in enumerate(group[:gap]):
                    fragment.number = str(prev[1] + 1 + offset)
                    output.append([fragment, prev[1] + 1 + offset])
                for fragment in reversed(group[gap:]):
                    _merge_fragment(fragment, items[look][0], prepend=True)
            elif next_explicit is None and prev is not None:
                # Trailing fragment(s): tiny halves belong to the last
                # numbered verse; a fuller unnumbered verse is kept
                # (its printed number may simply have been lost).
                for fragment in group:
                    if _is_tiny_fragment(fragment, median_len):
                        _merge_fragment(fragment, prev[0], prepend=False)
                    else:
                        output.append([fragment, None])
            else:
                for fragment in group:
                    output.append([fragment, None])
            index = look
        result.extend(verse for verse, _exp in output)
    # Verses in chapters not listed (should not happen) keep their place.
    if len(result) < len(verses):
        seen = {id(verse) for verse in result}
        # Merged fragments are intentionally absent; only re-add verses
        # whose chapter was missing from `chapters`.
        chapter_indexes = {chapter.index for chapter in chapters}
        result.extend(verse for verse in verses
                      if id(verse) not in seen
                      and verse.chapter_index not in chapter_indexes)
    for position, verse in enumerate(result, 1):
        verse.id = f"v{position:06d}"
        verse.global_index = position
    return result


def segment_pages(pages: list[tuple[int, str]],
                  source_language: str = "sanskrit",
                  progress=None,
                  stats: dict | None = None) -> tuple[list[Chapter], list[Verse]]:
    """Segment pages; ``progress(page_index, total_pages, units)`` is
    called periodically so callers can log a heartbeat and honour Stop
    during a large book instead of looking stuck with no log line."""
    if source_language in {"hindi", "english"}:
        return segment_prose_pages(pages, source_language,
                                   progress=progress, stats=stats)
    if source_language == "telugu":
        return segment_telugu_pages(pages, progress=progress)
    chapters: list[Chapter] = []
    verses: list[Verse] = []
    # Printed verse number per verse (None when inferred/unnumbered),
    # parallel to `verses`. Used after the scan to let reliable printed
    # numbers govern the count: unnumbered fragments between consecutive
    # printed numbers are halves of a numbered verse, not extra verses.
    explicit_numbers: list[int | None] = []
    buffer: list[str] = []
    buffer_page: int | None = None
    pending_speaker = ""
    expected_number: int | None = None
    # A colophon closes its chapter. The next content starts a new
    # chapter even when that chapter's heading was missed by OCR --
    # previously those verses silently continued the finished chapter,
    # merging later chapters and shifting every count after them.
    chapter_closed = False
    # O(1) per-chapter verse counts.  Counting by scanning `verses`
    # for every unnumbered verse / heading / invocation made
    # segmentation quadratic on a 4,137-verse book.
    chapter_counts: dict[int, int] = {}

    def ensure_chapter(page: int | None) -> Chapter:
        if not chapters:
            chapters.append(
                Chapter(1, "प्रारम्भः", devanagari_to_telugu("प्रारम्भः"), page))
        return chapters[-1]

    def start_new_chapter(page: int | None,
                          title: str | None = None) -> Chapter:
        nonlocal chapter_closed, expected_number
        index = len(chapters) + 1
        if title is None:
            digits = str(index).translate(
                str.maketrans("0123456789", "०१२३४५६७८९"))
            title = f"अध्यायः {digits}"
        chapter = Chapter(index=index, title_devanagari=title,
                          title_telugu=devanagari_to_telugu(title),
                          source_page=page)
        chapters.append(chapter)
        chapter_closed = False
        expected_number = 1
        return chapter

    def ensure_open_chapter(page: int | None) -> Chapter:
        chapter = ensure_chapter(page)
        if chapter_closed and chapter_counts.get(chapter.index, 0):
            return start_new_chapter(page)
        return chapter

    def maybe_numbering_restart(number: int, page: int | None) -> bool:
        # Printed numbering restarting at 1 (or 2 when verse 1's number
        # was lost) after several verses is a chapter boundary even if
        # both the heading and the previous colophon were missed.
        nonlocal chapter_closed
        if chapter_closed or number > 2:
            return False
        chapter = ensure_chapter(page)
        count = chapter_counts.get(chapter.index, 0)
        if count >= 3 and (expected_number is None or expected_number > 3):
            start_new_chapter(page)
            return True
        return False

    def chapter_local_number(chapter: Chapter) -> str:
        return str(chapter_counts.get(chapter.index, 0) + 1)

    def add_verse(body: str, number: str | None, page: int | None,
                  kind: str = "verse", speaker: str = "",
                  explicit: bool = False) -> None:
        nonlocal pending_speaker, chapter_closed, expected_number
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
        joined = re.sub(r"\s+", " ", body).strip()
        # Speaker / invocation / colophon lines are never verses, even
        # when they reach here through a buffer flush.
        if "\n" not in body and _is_speaker(body):
            pending_speaker = body.strip(" ।॥|")
            return
        if _is_colophon(joined):
            chapter.colophon_devanagari = joined
            chapter.colophon_telugu = devanagari_to_telugu(joined)
            subtitle = _colophon_subtitle(joined)
            if subtitle:
                chapter.subtitle_devanagari = subtitle
                chapter.subtitle_telugu = devanagari_to_telugu(subtitle)
            chapter_closed = True
            expected_number = None
            return
        # First content after a colophon belongs to the next chapter.
        chapter = ensure_open_chapter(page)
        if (_is_invocation(joined)
                and not chapter_counts.get(chapter.index, 0)):
            chapter.invocation_devanagari = joined
            chapter.invocation_telugu = devanagari_to_telugu(joined)
            return
        explicit_value: int | None = None
        if explicit and number:
            try:
                explicit_value = int(str(number).translate(_DIGITS))
            except ValueError:
                explicit_value = None
        if UNREADABLE in body or not contains_devanagari(body):
            if verses and verses[-1].is_unreadable and verses[-1].source_page == page:
                return
            if len(body) < 3 and UNREADABLE not in body:
                return
            verses.append(Verse(
                id=f"v{len(verses) + 1:06d}",
                global_index=len(verses) + 1,
                chapter_index=chapter.index,
                number=(number or "").translate(_DIGITS)
                or chapter_local_number(chapter),
                devanagari=UNREADABLE, telugu=UNREADABLE,
                source_page=page, kind="unreadable", status="unreadable"))
            explicit_numbers.append(explicit_value)
            chapter_counts[chapter.index] = \
                chapter_counts.get(chapter.index, 0) + 1
            return
        verses.append(Verse(
            id=f"v{len(verses) + 1:06d}",
            global_index=len(verses) + 1,
            chapter_index=chapter.index,
            number=(number or "").translate(_DIGITS)
            or chapter_local_number(chapter),
            devanagari=body,
            telugu=devanagari_to_telugu(body),
            speaker_devanagari=speaker,
            speaker_telugu=devanagari_to_telugu(speaker) if speaker else "",
            source_page=page, kind=kind))
        explicit_numbers.append(explicit_value)
        chapter_counts[chapter.index] = \
            chapter_counts.get(chapter.index, 0) + 1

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

    for page_index, (page_no, text) in enumerate(pages, 1):
        if progress and (page_index == 1 or page_index % 25 == 0
                         or page_index == len(pages)):
            progress(page_index, len(pages), len(verses))
        for line in _clean_lines(text):
            if line in repeated_headers:
                continue
            stripped = line.strip(" ।॥|")
            # Invocation at the start of a chapter: never a verse.
            if _is_invocation(stripped) and not buffer:
                chapter = ensure_open_chapter(page_no)
                if not chapter_counts.get(chapter.index, 0):
                    chapter.invocation_devanagari = stripped
                    chapter.invocation_telugu = devanagari_to_telugu(stripped)
                    continue
            # Chapter colophon: belongs to the chapter just finished.
            if _is_colophon(stripped):
                flush_buffer()
                chapter = ensure_chapter(page_no)
                chapter.colophon_devanagari = stripped
                chapter.colophon_telugu = devanagari_to_telugu(stripped)
                subtitle = _colophon_subtitle(stripped)
                if subtitle:
                    chapter.subtitle_devanagari = subtitle
                    chapter.subtitle_telugu = devanagari_to_telugu(subtitle)
                expected_number = None
                chapter_closed = True
                continue
            if _is_heading(line):
                flush_buffer()
                title = stripped
                current = ensure_chapter(page_no)
                has_verses = bool(chapter_counts.get(current.index, 0))
                if has_verses:
                    start_new_chapter(page_no, title)
                else:
                    current.title_devanagari = title
                    current.title_telugu = devanagari_to_telugu(title)
                    current.source_page = page_no
                    chapter_closed = False
                expected_number = 1
                pending_speaker = ""
                continue
            if not verses and not buffer and re.fullmatch(
                    r"[\u0900-\u097f ]+(?:पुराणम्|पुराणं|ग्रन्थः|ग्रंथः)", stripped):
                continue  # book title line on the first page
            if _is_speaker(line):
                if not buffer:
                    ensure_open_chapter(page_no)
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
                               or abs(number - expected_number) <= 1
                               or (len(buffer) >= 2 and number <= 2)
                               or (len(buffer) >= 2
                                   and expected_number < number
                                   <= expected_number + 12)):
                    maybe_numbering_restart(number, buffer_page or page_no)
                    add_verse("\n".join(buffer), str(number),
                              buffer_page or page_no, speaker=pending_speaker,
                              explicit=True)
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
            body_line = match.group("body").strip() if match else ""
            if not match:
                # Printed number merged with the last word: "... भजे१".
                nospace = re.match(
                    r"^(?P<body>.*[\u0900-\u097f])"
                    r"(?P<num>[०-९0-9]{1,3})\s*$", line)
                if nospace and expected_number is not None and int(
                        nospace.group("num").translate(_DIGITS)) in (
                        expected_number, 1, 2):
                    match = nospace
                    body_line = nospace.group("body").strip()
            if not match:
                suffix_match = _VERSE_NUMBER_SUFFIX_RE.match(line)
                if suffix_match:
                    match = suffix_match
                    # Keep the syllable fragment as text; only the
                    # merged printed digits are removed.
                    body_line = (suffix_match.group("body").strip() + " "
                                 + suffix_match.group("suffix"))
            if match:
                number = int(match.group("num").translate(_DIGITS))
                # Accept printed-number jumps: rejecting a jump (several
                # verses merged, intermediate numbers lost) used to make
                # every following number implausible too, merging a whole
                # run of verses into one segment. A jump is split below.
                plausible = (
                    expected_number is None
                    or number == expected_number
                    or (expected_number == 1 and number <= 3)
                    or abs(number - expected_number) <= 1
                    or number <= 2
                    or (expected_number < number <= expected_number + 12)
                    or (buffer and len(buffer) >= 4
                        and expected_number < number
                        <= expected_number + len(buffer)))
                if plausible and contains_devanagari(body_line):
                    if not buffer:
                        buffer_page = page_no
                    buffer.append(body_line)
                    maybe_numbering_restart(number, buffer_page or page_no)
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
                                      speaker=pending_speaker,
                                      explicit=(offset + 2 >= len(lines)
                                                and number
                                                == start + offset // 2))
                            pending_speaker = ""
                    else:
                        add_verse("\n".join(buffer), str(number),
                                  buffer_page or page_no,
                                  speaker=pending_speaker, explicit=True)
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
                    if verse_match.group("num"):
                        printed = int(verse_match.group("num").translate(
                            _DIGITS))
                        maybe_numbering_restart(
                            printed, buffer_page or page_no)
                    add_verse(body, verse_match.group("num"),
                              buffer_page or page_no, speaker=pending_speaker,
                              explicit=bool(verse_match.group("num")))
                    if verse_match.group("num"):
                        expected_number = printed + 1
                    pending_speaker = ""
                    pos = verse_match.end()
                rest = chunk[pos:].strip() if found else chunk
                if rest:
                    buffer = [rest]
                continue
            if buffer and line == buffer[-1] and len(line) >= 25:
                continue  # adjacent duplicate OCR line
            if not buffer:
                buffer_page = page_no
            buffer.append(line)
    flush_buffer()
    if not chapters:
        ensure_chapter(pages[0][0] if pages else None)
    verses = _merge_numbered_fragments(chapters, verses, explicit_numbers)
    # OCR/correction can lose or duplicate a printed verse number. If a
    # chapter's numbers are not strictly increasing, renumber that chapter
    # sequentially from its first printed number instead of showing
    # duplicate headings such as 1.7, 1.7, 1.8.
    verses_by_chapter: dict[int, list[Verse]] = {}
    for verse in verses:
        if not verse.is_unreadable:
            verses_by_chapter.setdefault(
                verse.chapter_index, []).append(verse)
    for chapter in chapters:
        chapter_verses = verses_by_chapter.get(chapter.index, [])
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
    if not is_plausible_heading(text, source_language):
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
    if _HINDI_CHAPTER_RE.match(text) or _HINDI_NUMBERED_HEADING_RE.match(text):
        return True
    # Ritual/prose section headings are often parenthesised, e.g.
    # "(प्रातःकालका विनियोग और मन्त्र)" -- a real section, not a paragraph.
    if re.fullmatch(r"\([^।.!?]{4,80}\)", text):
        return True
    return False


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
        source_language: str,
        progress=None,
        stats: dict | None = None) -> tuple[list[Chapter], list[Verse]]:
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
    chapter_counts: dict[int, int] = {}
    if stats is not None:
        stats.setdefault("excluded_pages", [])
        stats.setdefault("excluded_paragraphs", [])
        stats.setdefault("excluded_publisher_lines", 0)

    def ensure_chapter(page: int | None) -> Chapter:
        if not chapters:
            chapters.append(Chapter(
                index=1, title_devanagari="", title_telugu="",
                source_page=page))
        return chapters[-1]

    def add_paragraph(text: str, page: int | None) -> None:
        text = dedupe_adjacent_sentences(normalize_om_misreads(text.strip()))
        if not text or is_tiny_noncontent(text):
            # Separators / standalone numbers / punctuation-only blocks
            # are not paragraphs; short real words are kept.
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
        if verses and text != UNREADABLE:
            prev = re.sub(r"[^\w\u0900-\u097f]+", "",
                          (verses[-1].source_text or "").lower())
            cur = re.sub(r"[^\w\u0900-\u097f]+", "", text.lower())
            if len(cur) >= 20 and cur == prev:
                return  # adjacent duplicate paragraph (OCR/correction)
        chapter = ensure_chapter(page)
        own = chapter_counts.get(chapter.index, 0)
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
        chapter_counts[chapter.index] = own + 1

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

    for page_index, (page_no, text) in enumerate(pages, 1):
        if progress and (page_index == 1 or page_index % 25 == 0
                         or page_index == len(pages)):
            progress(page_index, len(pages), len(verses))
        # Publisher/printer/price/shop-ad pages at the very front/back
        # are front/back matter, not body chapters.  Only the first/
        # last three selected pages can be excluded this way, and only
        # with several independent publisher signals.
        edge = page_index <= 5 or page_index > len(pages) - 3
        if edge and len(pages) >= 5 and publisher_matter_score(text) >= 3:
            flush()
            if stats is not None:
                stats["excluded_pages"].append({
                    "page": page_no,
                    "reason": "publisher/shop front/back matter",
                    "chars": len(text)})
            continue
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
            if re.search(r"CC-0\b.*Digitized by|Digitized by\s+\S+.*Collection",
                         line, re.IGNORECASE):
                continue  # digitizer watermark, not book content
            if re.fullmatch(r"[0-9०-९]{1,4}", line):
                continue  # printed page number
            if is_separator_block(line):
                flush()  # *** / --- ends the paragraph; not content
                previous_line = ""
                continue
            if is_tiny_noncontent(line):
                continue  # punctuation/number fragment, not a paragraph
            if is_publisher_matter(line):
                flush()
                if stats is not None:
                    stats["excluded_publisher_lines"] += 1
                previous_line = ""
                continue  # shop/publisher ad line, never a chapter/body
            if _is_prose_heading(line, source_language):
                flush()
                current = ensure_chapter(page_no)
                has_paragraphs = bool(
                    chapter_counts.get(current.index, 0))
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
            if buffer and line == buffer[-1] and len(line) >= 25:
                continue  # adjacent duplicate OCR line
            if not buffer:
                buffer_page = page_no
            buffer.append(line)
            previous_line = line
            # A mantra/verse block ending in double danda is its own
            # paragraph: keep it separate from the following Hindi
            # instruction so translation preserves it as a mantra.
            if line.rstrip().endswith("॥") and len(_join_wrapped(buffer)) >= 30:
                flush()
                previous_line = ""
        # Page end: keep an unfinished paragraph open for the next page
        # (no terminal punctuation), otherwise close it.
        if buffer and re.search(r"[.!?।॥][\"'”’)]?$",
                                _join_wrapped(buffer)):
            flush()
    flush()
    # Leading cover/front-matter garbage (selection starts at PDF page 1,
    # garbage paragraphs before the first real body paragraph, on earlier
    # pages than the body) is excluded front matter with a recorded
    # reason -- not unreadable body blocks.  Body Sandhya/mantras and
    # garbage after body starts are never excluded this way.
    if pages and pages[0][0] == 1 and verses:
        def _is_body(v):
            q = source_text_quality(v.source_text or "", source_language)
            return (not v.is_unreadable
                    and len(v.source_text or "") >= 60
                    and q["expected_ratio"] >= 0.75
                    and q["garbage_token_ratio"] < 0.3)
        first_body = next(
            (i for i, v in enumerate(verses) if _is_body(v)), None)
        if first_body:
            body_page = verses[first_body].source_page or pages[0][0]
            kept = []
            for i, v in enumerate(verses):
                _q = source_text_quality(v.source_text or "",
                                         source_language)
                if (i < first_body
                        and (v.source_page or 0) < body_page
                        and (v.is_unreadable
                             or is_garbage_source(v.source_text or "",
                                                  source_language)
                             or _q["expected_ratio"] < 0.75
                             or _q["garbage_token_ratio"] >= 0.3
                             or len(v.source_text or "") < 60)):
                    if stats is not None:
                        stats["excluded_paragraphs"].append({
                            "page": v.source_page,
                            "reason": "cover/front-matter OCR garbage "
                                      "before first body page",
                            "chars": len(v.source_text or ""),
                            "preview": (v.source_text or "")[:80]})
                    continue
                kept.append(v)
            if len(kept) != len(verses):
                verses = kept
                chapter_counts = {}
                for i, v in enumerate(verses, 1):
                    v.global_index = i
                    v.id = f"v{i:06d}"
                    own = chapter_counts.get(v.chapter_index, 0)
                    v.number = str(own + 1)
                    chapter_counts[v.chapter_index] = own + 1
    if stats is not None:
        stats["segmented_paragraphs"] = len(verses)
    if not chapters:
        ensure_chapter(pages[0][0] if pages else None)
    return chapters, verses


# ---------------------------------------------------------------------------
# Telugu-script Sanskrit segmentation (website div/br text and PDF text)
# ---------------------------------------------------------------------------

_TELUGU_DIGITS = str.maketrans("౦౧౨౩౪౫౬౭౮౯", "0123456789")
# Verse ending: ॥ 1 ॥ | ॥౧॥ | ॥ 32,33 ॥ | || 1 || | ॥
_TELUGU_VERSE_END_RE = re.compile(
    r"(?P<body>.*?)(?:॥|\|\|)\s*"
    r"(?P<num>[0-9౦-౯]+(?:\s*,\s*[0-9౦-౯]+)?)?\s*(?:॥|\|\|)?",
    re.DOTALL)
_TELUGU_HEADING_RE = re.compile(
    r"(?:అధ్యాయ|సర్గ|పరిచ్ఛేద|ఖండ|కాండ|ప్రకరణ|ఉపదేశ|స్తోత్ర|మాహాత్మ్య|"
    r"ప్రపాఠక|అనువాక)")
_TELUGU_SPEAKER_ENDINGS = ("ఉవాచ", "ఊచుః", "ఉవాచః", "ఆహ", "ప్రాహ")


def _telugu_number_value(raw: str | None) -> str | None:
    if not raw:
        return None
    first = raw.split(",")[0].strip().translate(_TELUGU_DIGITS)
    return first or None


def _is_telugu_heading(line: str) -> bool:
    text = line.strip(" ।॥|()")
    words = text.split()
    if not text or len(text) > 100 or len(words) > 9:
        return False
    if re.search(r"[0-9౦-౯]$", text):
        return False
    # Heading word at/near the end (…అధ్యాయః, …ప్రపాఠకః), or a short
    # "అథ …" opening line naming a section.
    if re.search(
            r"(?:అధ్యాయ|ఽధ్యాయ|సర్గ|పరిచ్ఛేద|ఖండ|కాండ|ప్రకరణ|ఉపదేశ|"
            r"ప్రపాఠక|అనువాక)[ఃం]?$", text):
        return True
    return bool(text.startswith("అథ") and len(words) <= 5
                and _TELUGU_HEADING_RE.search(text))


def _is_telugu_speaker(line: str) -> bool:
    text = line.strip(" ।॥|")
    words = text.split()
    if not words or len(words) > 4:
        return False
    if words[-1] in _TELUGU_SPEAKER_ENDINGS:
        return True
    return len(words) <= 2 and len(text) <= 40 and text.endswith(
        _TELUGU_SPEAKER_ENDINGS)


def _is_telugu_invocation(line: str) -> bool:
    text = line.strip(" ।॥|")
    words = text.split()
    if not words or len(words) > 6 or len(text) > 60:
        return False
    return bool(re.fullmatch(
        r"(?:ఓం\s*)?(?:శ్రీ\s*)?[\u0c00-\u0c7f]{2,30}"
        r"(?:\s+[\u0c00-\u0c7f]{2,30})?\s*నమః", text))


def _is_telugu_colophon(line: str) -> bool:
    text = line.strip(" ।॥|")
    if not text or len(text) > 140:
        return False
    if not re.match(r"^(?:ఇతి|ఇత్య)", text):
        return False
    return bool(re.search(
        r"(?:అధ్యాయ|సర్గ|పరిచ్ఛేద|కాండ|సమాప్తం|సమాప్తః|సమాప్తా)[ఃం]?$",
        text) or text.endswith("నామ"))


def segment_telugu_pages(
        pages: list[tuple[int, str]],
        progress=None) -> tuple[list[Chapter], list[Verse]]:
    """Segment Telugu-script Sanskrit into chapters and verse/paragraph units.

    Units end at a double danda (with or without a printed number,
    including combined numbers such as ॥ 32,33 ॥), at a numbered
    single-danda ending, or at a blank line (paragraph). The original
    Telugu text is kept exactly in source_text/telugu (devanagari mirrors
    it for checkpoint compatibility); generation produces pratipadartha /
    tatparyam / vivaranam / bhavam from it, and the book shows the
    original once -- there is no Devanagari transliteration duplicate.
    """
    chapters: list[Chapter] = []
    verses: list[Verse] = []
    buffer: list[str] = []
    buffer_page: int | None = None
    pending_speaker = ""
    chapter_counts: dict[int, int] = {}

    def ensure_chapter(page: int | None) -> Chapter:
        if not chapters:
            chapters.append(Chapter(
                index=1, title_devanagari="", title_telugu="",
                source_page=page, title_source="", title_translation=""))
        return chapters[-1]

    def chapter_local_number(chapter: Chapter) -> str:
        return str(chapter_counts.get(chapter.index, 0) + 1)

    def add_unit(body: str, number: str | None, page: int | None,
                 kind: str = "verse", speaker: str = "") -> None:
        nonlocal pending_speaker
        body = re.sub(r"\n{3,}", "\n\n", body or "").strip(" \n")
        # Strip a trailing verse-ending marker left by numbered endings;
        # keep single dandas inside the verse.
        body = re.sub(r"\s*(?:॥|\|\|)\s*$", "", body).strip()
        if not body:
            return
        if UNREADABLE in body and body != UNREADABLE:
            parts = body.split(UNREADABLE)
            for index, part in enumerate(parts):
                if part.strip():
                    add_unit(part, number, page, kind=kind, speaker=speaker)
                    speaker = ""
                if index < len(parts) - 1:
                    add_unit(UNREADABLE, None, page, kind="unreadable")
            return
        if len(body) > 1400:
            for chunk in _split_long(body):
                add_unit(chunk, number, page, kind=kind, speaker=speaker)
                speaker = ""
            return
        chapter = ensure_chapter(page)
        joined = re.sub(r"\s+", " ", body).strip()
        if "\n" not in body and _is_telugu_speaker(body):
            pending_speaker = body.strip(" ।॥|")
            return
        if _is_telugu_colophon(joined):
            chapter.colophon_telugu = joined
            chapter.colophon_devanagari = ""
            return
        if (_is_telugu_invocation(joined)
                and not chapter_counts.get(chapter.index, 0)):
            chapter.invocation_telugu = joined
            chapter.invocation_devanagari = ""
            return
        if body == UNREADABLE or not contains_telugu(body):
            if verses and verses[-1].is_unreadable \
                    and verses[-1].source_page == page:
                return
            if len(body) < 3 and UNREADABLE not in body:
                return
            verses.append(Verse(
                id=f"v{len(verses) + 1:06d}",
                global_index=len(verses) + 1,
                chapter_index=chapter.index,
                number=_telugu_number_value(number)
                or chapter_local_number(chapter),
                devanagari=UNREADABLE, telugu=UNREADABLE,
                source_text=UNREADABLE, source_language="telugu",
                source_page=page, kind="unreadable", status="unreadable"))
            chapter_counts[chapter.index] = \
                chapter_counts.get(chapter.index, 0) + 1
            return
        verses.append(Verse(
            id=f"v{len(verses) + 1:06d}",
            global_index=len(verses) + 1,
            chapter_index=chapter.index,
            number=_telugu_number_value(number)
            or chapter_local_number(chapter),
            # devanagari mirrors the Telugu original for checkpoint /
            # generation compatibility; source_text is the canonical
            # original and the book prints it once (see docx_book).
            devanagari=body, telugu=body, source_text=body,
            source_language="telugu",
            speaker_devanagari=speaker, speaker_telugu=speaker,
            source_page=page, kind=kind, status="pending"))
        chapter_counts[chapter.index] = \
            chapter_counts.get(chapter.index, 0) + 1

    def flush_buffer(kind: str = "prose") -> None:
        nonlocal buffer, pending_speaker
        if not buffer:
            return
        chunk = "\n".join(buffer).strip()
        buffer = []
        if not chunk:
            return
        for para in re.split(r"\n\s*\n", chunk):
            para = para.strip()
            if para:
                add_unit(para, None, buffer_page,
                         kind="verse" if "।" in para else kind,
                         speaker=pending_speaker)
                pending_speaker = ""

    # Repeated short lines across pages are running headers/footers.
    repeated: set[str] = set()
    if len(pages) >= 3:
        counts: dict[str, int] = {}
        for _page_no, text in pages:
            for line in {ln.strip() for ln in text.splitlines()
                         if ln.strip()}:
                if len(line) <= 80 and not _is_telugu_heading(line) \
                        and not _is_telugu_speaker(line):
                    counts[line] = counts.get(line, 0) + 1
        repeated = {line for line, count in counts.items()
                    if count >= 3 and count >= len(pages) * 0.4}

    for page_index, (page_no, text) in enumerate(pages, 1):
        if progress and (page_index == 1 or page_index % 25 == 0
                         or page_index == len(pages)):
            progress(page_index, len(pages), len(verses))
        for raw in (text or "").splitlines():
            line = re.sub(r"[ \t]+", " ",
                          raw.replace("\u00a0", " ")).strip()
            if not line:
                flush_buffer()
                continue
            if line in repeated:
                continue
            stripped = line.strip(" ।॥|")
            if _is_telugu_invocation(stripped) and not buffer:
                chapter = ensure_chapter(page_no)
                if not chapter_counts.get(chapter.index, 0):
                    chapter.invocation_telugu = stripped
                    chapter.invocation_devanagari = ""
                    continue
            if _is_telugu_colophon(stripped):
                flush_buffer()
                chapter = ensure_chapter(page_no)
                chapter.colophon_telugu = stripped
                chapter.colophon_devanagari = ""
                continue
            if _is_telugu_heading(line):
                flush_buffer()
                current = ensure_chapter(page_no)
                has_units = bool(chapter_counts.get(current.index, 0))
                if has_units or current.colophon_telugu:
                    chapters.append(Chapter(
                        index=len(chapters) + 1,
                        title_devanagari=stripped, title_telugu=stripped,
                        source_page=page_no, title_source=stripped,
                        title_translation=stripped))
                else:
                    current.title_devanagari = stripped
                    current.title_telugu = stripped
                    current.title_source = stripped
                    current.title_translation = stripped
                    current.source_page = page_no
                pending_speaker = ""
                continue
            if _is_telugu_speaker(line):
                flush_buffer()
                pending_speaker = stripped
                continue
            if line == UNREADABLE:
                flush_buffer()
                add_unit(UNREADABLE, None, page_no, kind="unreadable")
                continue
            if re.fullmatch(r"[0-9౦-౯]{1,4}", line):
                # Standalone printed verse number closing the buffer,
                # otherwise a page number: never part of a verse.
                if buffer:
                    add_unit("\n".join(buffer), line,
                             buffer_page or page_no,
                             speaker=pending_speaker)
                    buffer = []
                    pending_speaker = ""
                continue
            if buffer and line == buffer[-1] and len(line) >= 25:
                continue  # adjacent duplicate OCR line
            if not buffer:
                buffer_page = page_no
            buffer.append(line)
            chunk = "\n".join(buffer)
            if "॥" in line or "||" in line:
                buffer = []
                pos = 0
                found = False
                for match in _TELUGU_VERSE_END_RE.finditer(chunk):
                    body = match.group("body").strip()
                    segment = chunk[match.start():match.end()]
                    if not body or ("॥" not in segment
                                    and "||" not in segment):
                        continue
                    found = True
                    add_unit(body, match.group("num"),
                             buffer_page or page_no,
                             speaker=pending_speaker)
                    pending_speaker = ""
                    pos = match.end()
                rest = chunk[pos:].strip() if found else chunk
                if rest:
                    buffer = [rest]
                    buffer_page = page_no
                continue
            # Numbered single-danda ending: "... । 1" / "... । ౧"
            numbered = re.match(
                r"^(?P<body>.*[।|])\s*(?P<num>[0-9౦-౯]{1,4})\s*$",
                line)
            if numbered and contains_telugu(numbered.group("body")):
                buffer[-1] = numbered.group("body").strip()
                add_unit("\n".join(buffer), numbered.group("num"),
                         buffer_page or page_no, speaker=pending_speaker)
                buffer = []
                pending_speaker = ""
                continue
    flush_buffer()
    if not chapters:
        ensure_chapter(pages[0][0] if pages else None)
    # Printed numbers can repeat (e.g. anuvaka count lines ॥ 1 ॥ after
    # verse 1). Duplicate/out-of-order headings are renumbered
    # sequentially within the chapter; a genuine restart at 1 after
    # many verses is kept.
    for chapter in chapters:
        chapter_units = [v for v in verses
                         if v.chapter_index == chapter.index
                         and not v.is_unreadable]
        numbers = []
        for verse in chapter_units:
            try:
                numbers.append(int(verse.number))
            except (TypeError, ValueError):
                numbers.append(None)
        isolated = any(
            b <= a and not (b == 1 and a > 5)
            for a, b in zip(numbers, numbers[1:]))
        if (len(numbers) > 1
                and all(number is not None for number in numbers)
                and isolated):
            start = numbers[0]
            for offset, verse in enumerate(chapter_units):
                verse.number = str(start + offset)
    return chapters, verses
