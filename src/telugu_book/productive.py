"""Productive-reading helpers: progress, exports, flashcards, search,
quality queue, comparison and citations.

Pure standard library and side-effect free: every function takes plain
data the web layer already has (or checkpoint JSON loaded into dicts)
and returns JSON-compatible dicts / lists / strings, so the UI can wire
these to any endpoint without this module touching disk, jobs or models.

Accepted input shapes (all fields optional unless noted; missing or
malformed fields are skipped, never raised on, except for an unknown
``format``/``style`` argument):

* **Book / job dict** -- ``{"id"|"job_id", "title"|"name", "status",
  "chapters": [...], "verses"|"paragraphs"|"units": [...],
  "notes": [...], "chat": [...], "report": {...},
  "review_overrides": {verse_id: {..., "reviewed": bool}}}``.
  A chapter dict may carry its own ``"verses"`` list, and verses may
  instead be grouped as ``[(chapter, [verse, ...]), ...]`` inside
  ``"chapters"``.  A bare list of verses, or a mapping
  ``book_id -> book``, is accepted where a book/books argument is taken.
* **Verse / paragraph dict** -- the checkpoint shape from
  :mod:`telugu_book.models`: ``id, global_index, chapter_index, number,
  devanagari, telugu, source_text, translation, pratipadartha``
  (``[{"word", "meaning"}]``), ``tatparyam, summary`` (vivaranam),
  ``bhavam, note, source_page, timestamp_label, kind, status,
  quality_flags``.  Objects with the same attributes (``Verse`` /
  ``Chapter`` dataclasses) work too.  Prose paragraphs may use plain
  ``text``/``content``/``body`` and ``page`` instead.
* **Note / highlight dict** -- ``book_tools`` notes
  (``{id, verse_id, author, text, bookmark, created_at}``) and/or
  highlights (``{quote|highlight|selected_text, note|annotation|comment,
  verse_id, label, chapter_index, source_page|page, color, tags}``).
* **Chat** -- a job's ``chat`` list
  (``[{"role": "user"|"assistant", "content", "sources":
  [{"id", "label"}], "time"}]``) or Q&A dicts
  (``{"question", "answer", "sources"}``).
* **OCR pages** -- ``report["page_status"]`` entries
  (``{page, mean_confidence, low_confidence_lines, status}``), scanned
  page dicts (``{page, text, lines: [{text, confidence, words:
  [{text, confidence}]}]}``), or a verse carrying
  ``ocr_confidence``/``confidence``.  Confidence may be 0-100
  (Tesseract, as stored) or 0-1; it is normalised to percent.  The
  existing UI/pipeline treat < 60 as low confidence, so that is the
  default threshold here.
* **Reading activity** -- a mapping ``{"2026-12-09": 12}``, a list of
  dates / ISO strings / datetimes (one unit each), or a list of dicts
  ``{"date"|"day"|"created_at"|"time", "count"|"units"|"verses"|
  "paragraphs"|"pages"|"minutes"}``.

All text is NFC-normalised (Telugu/Devanagari combining marks stay
attached; search snippets never start or end inside a combining
sequence).  Percents are rounded to one decimal, fractions to four.
"""
from __future__ import annotations

import csv
import difflib
import html
import io
import re
import unicodedata
from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "FIELD_LABELS",
    "LOW_OCR_CONFIDENCE",
    "compare_books",
    "compare_texts",
    "correction_progress",
    "daily_goal_progress",
    "export_annotations",
    "export_chat",
    "export_study_notes",
    "flashcards_from_pratipadartha",
    "flashcards_to_anki_csv",
    "format_citation",
    "page_copy_text",
    "quality_queue",
    "quality_summary",
    "reading_position",
    "reading_progress",
    "reading_streak",
    "search_books",
    "verse_copy_text",
]

#: Existing pipeline/UI low-confidence cut-off (Tesseract percent).
LOW_OCR_CONFIDENCE = 60.0

FIELD_LABELS = {
    "devanagari": "Devanagari",
    "telugu": "Telugu lipi",
    "source_text": "Source text",
    "translation": "Translation",
    "text": "Text",
    "pratipadartha": "Pratipadartha",
    "tatparyam": "Tatparyam",
    "summary": "Vivaranam",
    "bhavam": "Bhavam",
    "note": "Note",
    "user_note": "Family note",
    "highlight": "Highlight",
    "title": "Title",
}

# Canonical searchable/copyable verse fields, in book order.  Prose modes
# mirror source_text/translation into devanagari/telugu, so exact
# duplicate texts are dropped per unit (see _unit_fields).
_UNIT_FIELDS = (
    "devanagari", "telugu", "source_text", "translation", "text",
    "pratipadartha", "tatparyam", "summary", "bhavam", "note",
)
_PROSE_FIELDS = (
    "source_text", "translation", "text", "pratipadartha",
    "tatparyam", "summary", "bhavam", "note", "devanagari", "telugu",
)
_PLACEHOLDER = "అర్థం తయారుకాలేదు"  # quality.PLACEHOLDER
# Flags about the source itself (quality.SOURCE_FLAGS) weigh more in the
# queue: only a human can fix them.
_SOURCE_FLAGS = {
    "unreadable source", "source extraction damage",
    "doubtful reading note", "source repetition loop",
    "garbled transcript source",
}


# ---------------------------------------------------------------------------
# Generic access helpers (dicts or dataclass-like objects)
# ---------------------------------------------------------------------------

def _get(obj: Any, name: str, default: Any = "") -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


def _first(obj: Any, names: Sequence[str], default: Any = "") -> Any:
    for name in names:
        value = _get(obj, name, None)
        if value not in (None, "", [], {}):
            return value
    return default


def _nfc(value: Any) -> str:
    return unicodedata.normalize("NFC", "" if value is None else str(value))


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", _nfc(value)).strip()


def _num(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, bool):
        return default
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int | None = None) -> int | None:
    number = _num(value)
    return default if number is None else int(number)


def _percent(part: float, whole: float) -> float:
    if whole <= 0:
        return 0.0
    return round(min(100.0, max(0.0, 100.0 * part / whole)), 1)


def _fraction(part: float, whole: float) -> float:
    if whole <= 0:
        return 0.0
    return round(min(1.0, max(0.0, part / whole)), 4)


def _is_unit(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        return bool(obj.get("id")) and any(
            key in obj for key in
            ("devanagari", "source_text", "telugu", "translation", "text",
             "content", "pratipadartha", "tatparyam", "quality_flags"))
    return hasattr(obj, "devanagari") and hasattr(obj, "chapter_index")


def _is_chapter(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        return "index" in obj and any(
            key in obj for key in
            ("title_devanagari", "title_telugu", "title_source",
             "title_translation", "title", "verses", "paragraphs"))
    return hasattr(obj, "title_devanagari") and hasattr(obj, "index")


def _chapter_title(chapter: Any) -> str:
    return _clean(_first(chapter, ("title_telugu", "title_translation",
                                   "title", "title_devanagari",
                                   "title_source", "name")))


def _book_id(book: Any) -> str:
    return _clean(_first(book, ("id", "job_id", "book_id")))


def _book_title(book: Any) -> str:
    return _clean(_first(book, ("title", "name", "book_title")))


def _unit_label(chapter: Any, unit: Any) -> tuple[str, Any, str]:
    """(label, chapter_index, number); label like ``1.2`` / ``Paragraph 5``."""
    chapter_index = _get(unit, "chapter_index", None)
    if chapter_index in (None, ""):
        chapter_index = _get(chapter, "index", None)
    number = _clean(_first(unit, ("number", "verse_number")))
    if not number:
        global_index = _get(unit, "global_index", None)
        number = "" if global_index in (None, "") else str(global_index)
    kind = _clean(_get(unit, "kind")).casefold()
    if kind in {"paragraph", "prose"}:
        label = f"Paragraph {number}" if number else "Paragraph"
    elif chapter_index not in (None, "") and number:
        label = f"{chapter_index}.{number}"
    else:
        label = number or _clean(_get(unit, "id"))
    timestamp = _clean(_get(unit, "timestamp_label"))
    if timestamp:
        label = f"{label} [{timestamp}]" if label else f"[{timestamp}]"
    return label, chapter_index, number


def _unit_page(unit: Any) -> Any:
    page = _first(unit, ("source_page", "page", "page_number"), None)
    return _int(page, page if page not in ("", None) else None)


def _iter_units(book: Any) -> list[tuple[Any, Any]]:
    """Normalise a book / grouped chapters / flat unit list to
    ``[(chapter|None, unit)]`` in book order, de-duplicated by unit id."""
    pairs: list[tuple[Any, Any]] = []
    chapters_by_index: dict[Any, Any] = {}
    flat: list[Any] = []

    def note_chapter(chapter: Any) -> None:
        index = _get(chapter, "index", None)
        if index is not None:
            chapters_by_index.setdefault(index, chapter)

    def add_group(chapter: Any, units: Any) -> None:
        if chapter is not None:
            note_chapter(chapter)
        for unit in units or []:
            if _is_unit(unit):
                pairs.append((chapter, unit))

    def walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, Mapping):
            if "chapter" in node:
                add_group(node.get("chapter"),
                          node.get("verses") or node.get("paragraphs")
                          or node.get("units"))
                return
            if _is_unit(node) and not any(
                    key in node for key in ("chapters", "verses",
                                            "paragraphs", "units")):
                flat.append(node)
                return
            if _is_chapter(node) and "chapters" not in node:
                add_group(node, node.get("verses") or node.get("paragraphs")
                          or node.get("units"))
                return
            walk(node.get("chapters"))
            for key in ("verses", "paragraphs", "units"):
                for unit in node.get(key) or []:
                    if _is_unit(unit):
                        flat.append(unit)
            return
        if _is_unit(node):
            flat.append(node)
            return
        if _is_chapter(node):
            note_chapter(node)
            return
        if isinstance(node, (list, tuple)):
            if (len(node) == 2 and _is_chapter(node[0])
                    and isinstance(node[1], (list, tuple))):
                add_group(node[0], node[1])
                return
            for item in node:
                walk(item)

    walk(book)
    seen = {_clean(_get(unit, "id")) for _, unit in pairs}
    for unit in flat:
        unit_id = _clean(_get(unit, "id"))
        if unit_id and unit_id in seen:
            continue
        seen.add(unit_id)
        pairs.append((chapters_by_index.get(
            _get(unit, "chapter_index", None)), unit))
    return pairs


def _book_list(books: Any) -> list[Any]:
    """Accept one book, a list of books, or ``{book_id: book}``."""
    if books is None:
        return []
    if isinstance(books, Mapping):
        # A single book dict has book-ish keys; otherwise it is a mapping
        # of id -> book (as app_enhancements accepts for jobs).
        if any(key in books for key in
               ("chapters", "verses", "paragraphs", "units", "title",
                "name", "chat", "report", "notes")) or _is_unit(books):
            return [books]
        result = []
        for book_id, book in books.items():
            if isinstance(book, Mapping):
                book = dict(book)
                book.setdefault("id", book_id)
            result.append(book)
        return result
    if isinstance(books, (list, tuple)):
        # A flat list of verses is one anonymous book, not many books.
        if books and all(_is_unit(item) for item in books):
            return [{"verses": list(books)}]
        return list(books)
    return [books]


def _pratipadartha_pairs(value: Any) -> list[tuple[str, str]]:
    """``(word, meaning)`` pairs from list-of-dicts / objects / tuples /
    the rendered ``"word = meaning; ..."`` text.  Malformed or
    placeholder entries are skipped."""
    pairs: list[tuple[str, str]] = []
    if value is None:
        return pairs
    entries: list[Any]
    if isinstance(value, str):
        entries = re.split(r"[;\n]", value)
    elif isinstance(value, (list, tuple)):
        entries = list(value)
    else:
        entries = [value]
    for entry in entries:
        word = meaning = ""
        if isinstance(entry, Mapping):
            word = _first(entry, ("word", "word_telugu", "pada", "shabda",
                                  "term", "front"))
            meaning = _first(entry, ("meaning", "meaning_telugu", "artha",
                                     "gloss", "definition", "back"))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            if len(entry) >= 3 and isinstance(entry[0], int):
                word, meaning = entry[1], entry[2]
            else:
                word, meaning = entry[0], entry[1]
        elif isinstance(entry, str):
            text = entry.strip()
            for separator in ("=", "≈"):
                if separator in text:
                    word, _, meaning = text.partition(separator)
                    break
            else:
                if " : " in text:
                    word, _, meaning = text.partition(" : ")
        else:  # WordMeaning-like object
            word = _get(entry, "word")
            meaning = _get(entry, "meaning")
        word, meaning = _clean(word), _clean(meaning)
        word = re.sub(r"^\d+\s*[.)]\s*", "", word).strip(
            " \"'“”‘’()[]{}<>|।॥.,;:!?-–—")
        meaning = meaning.strip(" \"'“”‘’।॥;.").strip()
        if (word and meaning and meaning != _PLACEHOLDER
                and meaning not in {"-", "—", "?", "..."}
                and "=" not in word and ";" not in word):
            pairs.append((word, meaning))
    return pairs


def _pratipadartha_text(unit: Any) -> str:
    return "; ".join(f"{word} = {meaning}" for word, meaning in
                     _pratipadartha_pairs(_get(unit, "pratipadartha", [])))


def _unit_field_text(unit: Any, field: str) -> str:
    if field == "pratipadartha":
        return _pratipadartha_text(unit)
    if field == "text":
        return _nfc(_first(unit, ("text", "content", "body")))
    return _nfc(_get(unit, field))


def _unit_fields(unit: Any,
                 fields: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """(field, NFC text) pairs, exact mirror duplicates removed."""
    kind = _clean(_get(unit, "kind")).casefold()
    language = _clean(_get(unit, "source_language")).casefold()
    prose = kind in {"prose", "paragraph"} or language in {
        "english", "hindi", "telugu", "telugu-text"}
    names = tuple(fields) if fields else (
        _PROSE_FIELDS if prose else _UNIT_FIELDS)
    result: list[tuple[str, str]] = []
    seen_texts: set[str] = set()
    for name in names:
        text = _unit_field_text(unit, name)
        if not text.strip() or text in seen_texts:
            continue
        seen_texts.add(text)
        result.append((name, text))
    return result


def _tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw = re.split(r"[,\s]+", value)
    elif isinstance(value, Iterable):
        raw = [str(item) for item in value]
    else:
        raw = [str(value)]
    tags: list[str] = []
    for tag in raw:
        tag = _clean(tag).strip("#")
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def _format_name(format: str | None) -> str:
    name = _clean(format or "markdown").casefold()
    if name in {"md", "markdown"}:
        return "markdown"
    if name in {"txt", "text", "plain"}:
        return "txt"
    raise ValueError(f"Unsupported format: {format!r} "
                     "(use 'markdown' or 'txt')")


def _md_escape(text: str) -> str:
    """Escape Markdown punctuation in short labels (titles, authors)."""
    return re.sub(r"([\\`*_\[\]<>#])", r"\\\1", _clean(text))


# ---------------------------------------------------------------------------
# Reading progress / position / daily goal / streak
# ---------------------------------------------------------------------------

def reading_progress(total: Any, completed: Any = None, *,
                     read_ids: Iterable[Any] | None = None) -> dict:
    """Progress through a book.

    ``total`` is a unit count or a book / unit list (its units are
    counted); ``completed`` is a count of units read, or omit it and
    pass ``read_ids`` (verse/paragraph ids read -- unknown ids and
    duplicates are ignored when ``total`` is a book).  Counts are
    clamped to ``[0, total]``.

    Returns ``{total, completed, remaining, percent, fraction,
    is_complete, is_started}``.
    """
    units = _iter_units(total) if not isinstance(total, (int, float)) else []
    if units or isinstance(total, (Mapping, list, tuple)):
        total_count = len(units)
    else:
        total_count = max(0, _int(total, 0) or 0)
    if completed is None and read_ids is not None:
        wanted = {_clean(item) for item in read_ids if _clean(item)}
        if units:
            known = {_clean(_get(unit, "id")) for _, unit in units}
            done = len(wanted & known) if known - {""} else min(
                len(wanted), total_count)
        else:
            done = min(len(wanted), total_count)
    else:
        done = _int(completed, 0) or 0
    done = min(total_count, max(0, done))
    return {
        "total": total_count,
        "completed": done,
        "remaining": total_count - done,
        "percent": _percent(done, total_count),
        "fraction": _fraction(done, total_count),
        "is_complete": total_count > 0 and done >= total_count,
        "is_started": done > 0,
    }


def reading_position(book: Any, current_id: Any = None, *,
                     current_index: int | None = None) -> dict:
    """Where the reader is in a book (for resume / "continue reading").

    ``book`` is a book dict or unit list.  Identify the current unit by
    ``current_id`` (verse/paragraph id) or 0-based ``current_index``;
    with neither, the first unit is current.  An unknown id falls back
    to the first unit and sets ``found=False``.

    Returns ``{found, unit_id, index (0-based), position (1-based),
    total, percent, remaining, label, chapter_index, chapter_title,
    verse_number, source_page, previous_id, next_id, is_first,
    is_last}``; an empty book gives ``index=-1, position=0``.
    """
    pairs = _iter_units(book)
    total = len(pairs)
    empty = {
        "found": False, "unit_id": "", "index": -1, "position": 0,
        "total": 0, "percent": 0.0, "remaining": 0, "label": "",
        "chapter_index": None, "chapter_title": "", "verse_number": "",
        "source_page": None, "previous_id": None, "next_id": None,
        "is_first": False, "is_last": False,
    }
    if not total:
        return empty
    index, found = 0, True
    if current_id not in (None, ""):
        wanted = _clean(current_id)
        matches = [i for i, (_, unit) in enumerate(pairs)
                   if _clean(_get(unit, "id")) == wanted]
        if matches:
            index = matches[0]
        else:
            found = False
    elif current_index is not None:
        index = min(total - 1, max(0, _int(current_index, 0) or 0))
    chapter, unit = pairs[index]
    label, chapter_index, number = _unit_label(chapter, unit)
    ids = [_clean(_get(item, "id")) for _, item in pairs]
    return {
        "found": found,
        "unit_id": ids[index],
        "index": index,
        "position": index + 1,
        "total": total,
        "percent": _percent(index + 1, total),
        "remaining": total - index - 1,
        "label": label,
        "chapter_index": chapter_index,
        "chapter_title": _chapter_title(chapter),
        "verse_number": number,
        "source_page": _unit_page(unit),
        "previous_id": ids[index - 1] if index > 0 else None,
        "next_id": ids[index + 1] if index + 1 < total else None,
        "is_first": index == 0,
        "is_last": index == total - 1,
    }


def _parse_day(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:  # epoch seconds (or milliseconds)
            seconds = float(value) / 1000.0 if abs(float(value)) > 1e10 \
                else float(value)
            return datetime.fromtimestamp(seconds).date()
        except (OSError, OverflowError, ValueError):
            return None
    text = _clean(value)
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _activity_by_day(activity: Any) -> dict[date, float]:
    """Normalise any accepted activity shape to ``{date: count}``."""
    by_day: dict[date, float] = {}

    def add(day: Any, count: Any = 1) -> None:
        parsed = _parse_day(day)
        amount = _num(count, 1)
        if parsed is not None and amount is not None and amount > 0:
            by_day[parsed] = by_day.get(parsed, 0.0) + amount

    if activity is None:
        return by_day
    if isinstance(activity, Mapping):
        for day, count in activity.items():
            if isinstance(count, Mapping):
                count = _first(count, ("count", "units", "verses",
                                       "paragraphs", "pages", "minutes"), 1)
            add(day, count)
        return by_day
    if isinstance(activity, (str, date, datetime, int, float)):
        add(activity)
        return by_day
    for item in activity if isinstance(activity, Iterable) else []:
        if isinstance(item, Mapping):
            day = _first(item, ("date", "day", "created_at", "time",
                                "timestamp", "updated_at"), None)
            count = _first(item, ("count", "units", "verses", "paragraphs",
                                  "pages", "minutes", "amount"), 1)
            add(day, count)
        else:
            add(item)
    return by_day


def _count_value(value: float) -> int | float:
    return int(value) if float(value).is_integer() else round(value, 2)


def reading_streak(activity: Any, *, today: Any = None,
                   daily_goal: float = 1) -> dict:
    """Current/longest reading streak from daily activity.

    A day counts when its total reaches ``daily_goal`` (default 1 unit).
    The current streak is not broken until a whole day is missed: if
    today has not met the goal yet but yesterday did, the streak
    through yesterday is still current.  Future-dated activity is
    ignored.

    Returns ``{current_streak, longest_streak, active_days,
    goal_days, total_units, today, today_count, daily_goal,
    goal_met_today, last_active_date}`` (dates as ISO strings).
    """
    goal = max(0.0, _num(daily_goal, 1) or 0.0)
    today_date = _parse_day(today) or date.today()
    by_day = {day: count for day, count in _activity_by_day(activity).items()
              if day <= today_date}
    goal_days = sorted(day for day, count in by_day.items()
                       if count >= goal and goal > 0) if goal else \
        sorted(by_day)
    goal_set = set(goal_days)
    longest = run = 0
    previous: date | None = None
    for day in goal_days:
        run = run + 1 if previous is not None \
            and day - previous == timedelta(days=1) else 1
        longest = max(longest, run)
        previous = day
    current = 0
    cursor = today_date if today_date in goal_set \
        else today_date - timedelta(days=1)
    while cursor in goal_set:
        current += 1
        cursor -= timedelta(days=1)
    today_count = by_day.get(today_date, 0.0)
    return {
        "current_streak": current,
        "longest_streak": longest,
        "active_days": len(by_day),
        "goal_days": len(goal_days),
        "total_units": _count_value(sum(by_day.values())),
        "today": today_date.isoformat(),
        "today_count": _count_value(today_count),
        "daily_goal": _count_value(goal),
        "goal_met_today": goal > 0 and today_count >= goal,
        "last_active_date": max(by_day).isoformat() if by_day else None,
    }


def daily_goal_progress(activity: Any, daily_goal: float, *,
                        today: Any = None) -> dict:
    """Today's progress towards a daily goal, plus the streak.

    Returns ``{date, goal, completed, remaining, percent, fraction,
    met, current_streak, longest_streak}``.  A goal of 0/None is
    treated as already met (no goal set).
    """
    goal = max(0.0, _num(daily_goal, 0) or 0.0)
    streak = reading_streak(activity, today=today,
                            daily_goal=goal if goal > 0 else 1)
    completed = float(streak["today_count"])
    return {
        "date": streak["today"],
        "goal": _count_value(goal),
        "completed": _count_value(completed),
        "remaining": _count_value(max(0.0, goal - completed)),
        "percent": 100.0 if goal <= 0 else _percent(completed, goal),
        "fraction": 1.0 if goal <= 0 else _fraction(completed, goal),
        "met": goal <= 0 or completed >= goal,
        "current_streak": streak["current_streak"],
        "longest_streak": streak["longest_streak"],
    }


# ---------------------------------------------------------------------------
# Highlights / annotations + chat Q&A export (Markdown / TXT)
# ---------------------------------------------------------------------------

def _annotation_parts(item: Any) -> dict | None:
    if isinstance(item, str):
        item = {"text": item}
    if not isinstance(item, Mapping):
        return None
    quote = _nfc(_first(item, ("quote", "highlight", "selected_text",
                               "excerpt"))).strip()
    note = _nfc(_first(item, ("note", "annotation", "comment", "text",
                              "body"))).strip()
    # A book_tools note's "text" is the annotation; if the same text was
    # also supplied as the quote, show it once.
    if quote and note == quote:
        note = ""
    bookmark = item.get("bookmark")
    bookmark = bookmark.strip().casefold() in {"1", "true", "yes", "on"} \
        if isinstance(bookmark, str) else bool(bookmark)
    if not quote and not note and not bookmark:
        return None
    label = _clean(_first(item, ("label", "verse_label", "location")))
    if not label:
        chapter_index = _get(item, "chapter_index", None)
        number = _clean(_first(item, ("number", "verse_number")))
        if chapter_index not in (None, "") and number:
            label = f"{chapter_index}.{number}"
        elif _clean(_get(item, "verse_id")):
            label = _clean(_get(item, "verse_id"))
    page = _first(item, ("source_page", "page", "page_number"), None)
    return {
        "quote": quote, "note": note, "bookmark": bookmark,
        "label": label, "page": _int(page, page),
        "book_title": _clean(_first(item, ("book_title", "title"))),
        "author": _clean(_get(item, "author")),
        "color": _clean(_get(item, "color")),
        "tags": _tags(item.get("tags")),
        "created_at": _clean(_first(item, ("created_at", "time",
                                           "timestamp", "date"))),
    }


def _annotation_list(annotations: Any) -> list[dict]:
    if annotations is None:
        return []
    if isinstance(annotations, Mapping):
        # notes.json shape {"notes": [...]} or verse_id -> note(s).
        if isinstance(annotations.get("notes"), list):
            items: list[Any] = list(annotations["notes"])
        else:
            items = []
            for verse_id, value in annotations.items():
                values = value if isinstance(value, (list, tuple)) else [value]
                for entry in values:
                    if isinstance(entry, Mapping):
                        entry = dict(entry)
                        entry.setdefault("verse_id", verse_id)
                    items.append(entry)
    elif isinstance(annotations, (list, tuple)):
        items = list(annotations)
    else:
        items = [annotations]
    return [part for part in (_annotation_parts(item) for item in items)
            if part]


def export_annotations(annotations: Any, *, title: str = "",
                       book_title: str = "",
                       format: str = "markdown") -> str:
    """Export highlights/annotations (incl. ``book_tools`` notes and
    bookmarks) as Markdown or plain text, in input order.

    Each entry shows its location (verse label / page), the highlighted
    quote as a blockquote, then the annotation, author, colour, tags
    and date when present.  Empty input still returns a titled document
    saying there are none.
    """
    fmt = _format_name(format)
    entries = _annotation_list(annotations)
    heading = _clean(title) or "Highlights and annotations"
    lines: list[str] = []
    if fmt == "markdown":
        lines.append(f"# {_md_escape(heading)}")
        if _clean(book_title):
            lines += ["", f"Book: {_md_escape(book_title)}"]
    else:
        lines.append(heading)
        lines.append("=" * len(heading))
        if _clean(book_title):
            lines.append(f"Book: {_clean(book_title)}")
    if not entries:
        lines += ["", "No highlights or annotations."]
        return "\n".join(lines) + "\n"
    for entry in entries:
        location = entry["label"]
        if entry["page"] not in (None, ""):
            page_text = f"page {entry['page']}"
            location = f"{location} ({page_text})" if location else page_text
        if entry["book_title"] and entry["book_title"] != _clean(book_title):
            location = (f"{entry['book_title']} — {location}"
                        if location else entry["book_title"])
        if entry["bookmark"] and not entry["quote"] and not entry["note"]:
            location = f"{location} (bookmark)" if location else "Bookmark"
        lines.append("")
        if fmt == "markdown":
            lines.append(f"## {_md_escape(location or 'Annotation')}")
        else:
            lines.append(location or "Annotation")
            lines.append("-" * len(location or "Annotation"))
        if entry["quote"]:
            lines.append("")
            if fmt == "markdown":
                lines += [f"> {line}" if line else ">"
                          for line in entry["quote"].splitlines()]
            else:
                lines += [f'"{entry["quote"]}"']
        if entry["note"]:
            lines += ["", entry["note"]]
        meta = []
        if entry["author"]:
            meta.append(f"by {entry['author']}")
        if entry["color"]:
            meta.append(f"colour: {entry['color']}")
        if entry["tags"]:
            meta.append("tags: " + ", ".join(entry["tags"]))
        if entry["created_at"]:
            meta.append(entry["created_at"])
        if meta:
            lines += ["", ("_" + " · ".join(_md_escape(m) for m in meta) + "_"
                            if fmt == "markdown" else " · ".join(meta))]
    return "\n".join(lines) + "\n"


def _chat_pairs(chat: Any, *, include_system: bool = False) -> list[dict]:
    """Normalise chat messages / Q&A dicts to question/answer pairs."""
    if chat is None:
        return []
    if isinstance(chat, Mapping):
        messages = chat.get("chat") or chat.get("messages") or [chat]
    elif isinstance(chat, (list, tuple)):
        messages = list(chat)
    else:
        return []
    pairs: list[dict] = []
    pending: dict | None = None

    def sources_of(item: Mapping) -> list[str]:
        labels = []
        for source in item.get("sources") or []:
            if isinstance(source, Mapping):
                label = _clean(_first(source, ("label", "id", "title")))
            else:
                label = _clean(source)
            if label and label not in labels:
                labels.append(label)
        return labels

    for item in messages:
        if not isinstance(item, Mapping):
            continue
        if "question" in item or "answer" in item:
            if pending:
                pairs.append(pending)
                pending = None
            pairs.append({
                "question": _nfc(item.get("question")).strip(),
                "answer": _nfc(item.get("answer")).strip(),
                "sources": sources_of(item),
                "time": _clean(_first(item, ("time", "created_at", "date"))),
            })
            continue
        role = _clean(item.get("role")).casefold()
        content = _nfc(_first(item, ("content", "text", "message"))).strip()
        if not content:
            continue
        if role in {"user", "human", "question"}:
            if pending:
                pairs.append(pending)
            pending = {"question": content, "answer": "", "sources": [],
                       "time": _clean(_first(item, ("time", "created_at")))}
        elif role in {"assistant", "ai", "answer", "model"}:
            if pending is None:
                pending = {"question": "", "answer": "", "sources": [],
                           "time": ""}
            pending["answer"] = content
            pending["sources"] = sources_of(item)
            pairs.append(pending)
            pending = None
        elif role == "system" and include_system:
            if pending:
                pairs.append(pending)
                pending = None
            pairs.append({"question": "", "answer": content, "sources": [],
                          "time": "", "system": True})
    if pending:
        pairs.append(pending)
    return [pair for pair in pairs if pair["question"] or pair["answer"]]


def export_chat(chat: Any, *, title: str = "", book_title: str = "",
                format: str = "markdown",
                include_system: bool = False) -> str:
    """Export chat Q&A (a job's ``chat`` list or Q&A dicts) as Markdown
    or plain text, keeping each answer's source labels."""
    fmt = _format_name(format)
    pairs = _chat_pairs(chat, include_system=include_system)
    heading = _clean(title) or "Chat Q&A"
    lines: list[str] = []
    if fmt == "markdown":
        lines.append(f"# {_md_escape(heading)}")
        if _clean(book_title):
            lines += ["", f"Book: {_md_escape(book_title)}"]
    else:
        lines += [heading, "=" * len(heading)]
        if _clean(book_title):
            lines.append(f"Book: {_clean(book_title)}")
    if not pairs:
        lines += ["", "No chat questions or answers."]
        return "\n".join(lines) + "\n"
    for number, pair in enumerate(pairs, 1):
        lines.append("")
        if fmt == "markdown":
            lines.append(f"## Q{number}")
        else:
            lines += [f"Q{number}", "-" * len(f"Q{number}")]
        if pair["question"]:
            lines += ["", pair["question"]]
        if pair["answer"]:
            lines += ["", ("**Answer:**" if fmt == "markdown" else "Answer:"),
                      "", pair["answer"]]
        if pair["sources"]:
            joined = " · ".join(pair["sources"])
            lines += ["", (f"_Sources: {_md_escape(joined)}_"
                            if fmt == "markdown" else f"Sources: {joined}")]
    return "\n".join(lines) + "\n"


def export_study_notes(annotations: Any = None, chat: Any = None, *,
                       title: str = "", book_title: str = "",
                       format: str = "markdown") -> str:
    """Combined highlights/annotations + chat Q&A export (one document).

    Either part may be omitted/empty; the other is still exported.
    """
    fmt = _format_name(format)
    heading = _clean(title) or "Study notes"
    parts = []
    if _annotation_list(annotations):
        parts.append(export_annotations(
            annotations, title="Highlights and annotations",
            format=fmt).rstrip())
    if _chat_pairs(chat):
        parts.append(export_chat(chat, title="Chat Q&A",
                                 format=fmt).rstrip())
    if fmt == "markdown":
        head = f"# {_md_escape(heading)}"
        if _clean(book_title):
            head += f"\n\nBook: {_md_escape(book_title)}"
        # Demote the section documents' headings one level.
        body = "\n\n".join(
            re.sub(r"(?m)^(#{1,5}) ", r"#\1 ", part) for part in parts)
    else:
        head = heading + "\n" + "=" * len(heading)
        if _clean(book_title):
            head += f"\nBook: {_clean(book_title)}"
        body = "\n\n".join(parts)
    if not body:
        body = "No highlights, annotations or chat Q&A."
    return f"{head}\n\n{body}\n"


# ---------------------------------------------------------------------------
# Flashcards from pratipadartha + Anki CSV
# ---------------------------------------------------------------------------

def _flashcard_tag(text: str) -> str:
    return re.sub(r"\s+", "_", _clean(text)).strip("_")


def flashcards_from_pratipadartha(
        source: Any, *, book_title: str = "", dedupe: bool = True,
        reverse: bool = False, include_context: bool = False,
        tags: Iterable[str] | str | None = None,
        limit: int | None = None) -> list[dict]:
    """Build vocabulary flashcards from pratipadartha entries.

    ``source`` may be a book dict, a verse/paragraph (dict or object), a
    list of verses, a ``build_glossary`` entry list
    (``{word, meaning, count, verse_ids}``), a raw pratipadartha list,
    or its rendered ``"word = meaning; ..."`` text.  Placeholder/empty
    meanings are skipped.

    Each card: ``{front, back, word, meaning, verse_id, verse_ids,
    label, chapter_index, verse_number, source_page, book_title,
    context, occurrences, tags}``.  With ``dedupe`` (default) repeated
    ``(word, meaning)`` pairs merge, keeping the first location and
    counting ``occurrences``.  ``reverse`` swaps front/back (meaning ->
    word).  ``include_context`` appends the verse text to the back.
    """
    base_tags = [_flashcard_tag(tag) for tag in _tags(tags)]
    base_tags = [tag for tag in base_tags if tag]
    raw: list[dict] = []

    def add(word: str, meaning: str, *, verse_id: str = "",
            verse_ids: Sequence[str] = (), label: str = "",
            chapter_index: Any = None, number: str = "",
            page: Any = None, title: str = "", context: str = "",
            occurrences: int = 1) -> None:
        card_tags = list(base_tags)
        for candidate in (title, f"chapter-{chapter_index}"
                          if chapter_index not in (None, "") else ""):
            tag = _flashcard_tag(candidate)
            if tag and tag not in card_tags:
                card_tags.append(tag)
        raw.append({
            "word": word, "meaning": meaning, "verse_id": verse_id,
            "verse_ids": [v for v in verse_ids if v] or
                         ([verse_id] if verse_id else []),
            "label": label, "chapter_index": chapter_index,
            "verse_number": number, "source_page": page,
            "book_title": title or _clean(book_title),
            "context": _clean(context), "occurrences": occurrences,
            "tags": card_tags,
        })

    def add_unit(chapter: Any, unit: Any, title: str) -> None:
        label, chapter_index, number = _unit_label(chapter, unit)
        context = _clean(_first(unit, ("telugu", "devanagari",
                                       "source_text", "translation",
                                       "text")))
        for word, meaning in _pratipadartha_pairs(
                _get(unit, "pratipadartha", [])):
            add(word, meaning, verse_id=_clean(_get(unit, "id")),
                label=label, chapter_index=chapter_index, number=number,
                page=_unit_page(unit), title=title, context=context)

    if isinstance(source, str) or (
            isinstance(source, (list, tuple)) and source and all(
                isinstance(item, (str, list, tuple)) or
                (isinstance(item, Mapping) and "word" in item
                 and "pratipadartha" not in item
                 and "devanagari" not in item) or
                (hasattr(item, "word") and hasattr(item, "meaning"))
                for item in source)):
        # Raw pratipadartha text/list or glossary entries.
        entries = [source] if isinstance(source, str) else list(source)
        for entry in entries:
            if isinstance(entry, Mapping) and "verse_ids" in entry:
                for word, meaning in _pratipadartha_pairs([entry]):
                    verse_ids = [_clean(v) for v in
                                 entry.get("verse_ids") or []]
                    add(word, meaning,
                        verse_id=verse_ids[0] if verse_ids else "",
                        verse_ids=verse_ids,
                        occurrences=max(1, _int(entry.get("count"), 1) or 1))
            else:
                for word, meaning in _pratipadartha_pairs(
                        entry if isinstance(entry, str) else [entry]):
                    add(word, meaning)
    else:
        for book in _book_list(source):
            title = _book_title(book) or _clean(book_title)
            pairs = _iter_units(book)
            if pairs:
                for chapter, unit in pairs:
                    add_unit(chapter, unit, title)
            elif _is_unit(book):
                add_unit(None, book, title)

    cards: list[dict] = []
    by_key: dict[tuple[str, str], dict] = {}
    for card in raw:
        key = (card["word"].casefold(), card["meaning"].casefold())
        existing = by_key.get(key) if dedupe else None
        if existing is not None:
            existing["occurrences"] += card["occurrences"]
            for verse_id in card["verse_ids"]:
                if verse_id not in existing["verse_ids"]:
                    existing["verse_ids"].append(verse_id)
            for tag in card["tags"]:
                if tag not in existing["tags"]:
                    existing["tags"].append(tag)
            continue
        by_key[key] = card
        cards.append(card)

    for card in cards:
        front, back = (card["meaning"], card["word"]) if reverse \
            else (card["word"], card["meaning"])
        if include_context and card["context"]:
            back = f"{back}\n\n{card['context']}"
        card["front"], card["back"] = front, back
    if limit is not None:
        cards = cards[:max(0, _int(limit, 0) or 0)]
    return cards


def flashcards_to_anki_csv(cards: Iterable[Mapping] | None, *,
                           include_tags: bool = True,
                           include_header: bool = True,
                           html_breaks: bool = True) -> str:
    """Serialise flashcards as Anki-importable CSV (UTF-8 text).

    Columns are ``Front,Back,Tags`` (tags space-separated, as Anki
    expects).  Plain ``{front, back}`` / ``{word, meaning}`` dicts are
    accepted as well as cards from
    :func:`flashcards_from_pratipadartha`.  With ``html_breaks``
    (default) field text is HTML-escaped and newlines become ``<br>``,
    which is how Anki renders multi-line fields; turn it off for a
    plain-text CSV.  Empty cards are skipped.
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    if include_header:
        writer.writerow(["Front", "Back", "Tags"] if include_tags
                        else ["Front", "Back"])
    for card in cards or []:
        if not isinstance(card, Mapping):
            continue
        front = _nfc(_first(card, ("front", "word"))).strip()
        back = _nfc(_first(card, ("back", "meaning"))).strip()
        if not front or not back:
            continue
        if html_breaks:
            front = html.escape(front).replace("\n", "<br>")
            back = html.escape(back).replace("\n", "<br>")
        row = [front, back]
        if include_tags:
            row.append(" ".join(_flashcard_tag(tag)
                                for tag in _tags(card.get("tags"))
                                if _flashcard_tag(tag)))
        writer.writerow(row)
    return output.getvalue()


# ---------------------------------------------------------------------------
# Cross-book full-text search
# ---------------------------------------------------------------------------

def _snippet(text: str, matches: list[dict],
             snippet_chars: int) -> tuple[str, int, list[dict]]:
    first = matches[0]
    start = max(0, first["start"] - snippet_chars // 3)
    end = min(len(text), start + snippet_chars)
    if end - start < snippet_chars:
        start = max(0, end - snippet_chars)
    if first["end"] > end:
        end = min(len(text), first["end"])
    # Never split a combining sequence (Telugu/Devanagari matras, ZWJ).
    while start > 0 and (unicodedata.combining(text[start])
                         or text[start] in "‌‍"):
        start -= 1
    while end < len(text) and (unicodedata.combining(text[end])
                               or text[end] in "‌‍"):
        end += 1
    snippet_matches = [{
        "term": m["term"], "start": m["start"], "end": m["end"],
        "snippet_start": m["start"] - start,
        "snippet_end": m["end"] - start,
    } for m in matches if start <= m["start"] and m["end"] <= end]
    return text[start:end], start, snippet_matches


def search_books(books: Any, query: str, *, fields: Sequence[str] | None = None,
                 book_ids: Iterable[str] | None = None,
                 kinds: Iterable[str] | None = None,
                 source_languages: Iterable[str] | None = None,
                 chapter_index: Any = None,
                 min_page: int | None = None, max_page: int | None = None,
                 match_all_terms: bool = True,
                 limit: int | None = 50,
                 snippet_chars: int = 160) -> list[dict]:
    """Full-text search across several processed books.

    Case-insensitive NFC substring search (no word boundaries, so
    inflected Telugu/Devanagari forms match).  Multi-word queries are
    ANDed at unit level by default (every term somewhere in the verse,
    any field, including family notes); set ``match_all_terms=False``
    for OR.  One result per matching field, in book then book order.

    Filters: ``fields`` (e.g. ``["tatparyam", "bhavam"]``), ``book_ids``,
    ``kinds`` (``verse``/``paragraph``/...), ``source_languages``,
    ``chapter_index``, ``min_page``/``max_page`` (source PDF page).

    Each result: ``{book_id, book_title, verse_id, unit_id, label,
    chapter_index, chapter_title, verse_number, global_index,
    source_page, field, field_label, snippet, snippet_start,
    snippet_truncated_start/end, match_start, match_end, matches
    (offsets into the field text and into the snippet), matched_terms,
    match_count, query_terms}``.  Empty query returns ``[]``.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for term in _nfc(query).split():
        if term.casefold() not in seen:
            seen.add(term.casefold())
            terms.append(term)
    if not terms or (limit is not None and limit <= 0):
        return []
    snippet_chars = max(20, _int(snippet_chars, 160) or 160)
    patterns = [(term, re.compile(re.escape(term), re.IGNORECASE))
                for term in terms]
    wanted_books = {_clean(b) for b in book_ids} if book_ids else None
    wanted_kinds = {_clean(k).casefold() for k in kinds} if kinds else None
    wanted_languages = ({_clean(lang).casefold()
                         for lang in source_languages}
                        if source_languages else None)
    results: list[dict] = []

    def emit(result: dict) -> bool:
        results.append(result)
        return limit is None or len(results) < limit

    for book in _book_list(books):
        book_id, book_title = _book_id(book), _book_title(book)
        if wanted_books is not None and book_id not in wanted_books:
            continue
        notes_by_verse: dict[str, list[dict]] = {}
        if isinstance(book, Mapping):
            raw_notes = book.get("notes")
            if isinstance(raw_notes, Mapping) and isinstance(
                    raw_notes.get("notes"), list):
                raw_notes = raw_notes["notes"]
            for note in raw_notes or []:
                if isinstance(note, Mapping) and _clean(note.get("text")):
                    notes_by_verse.setdefault(
                        _clean(note.get("verse_id")), []).append(note)
        for chapter, unit in _iter_units(book):
            kind = _clean(_get(unit, "kind") or "verse").casefold()
            if wanted_kinds is not None and kind not in wanted_kinds:
                continue
            language = _clean(_get(unit, "source_language")).casefold()
            if wanted_languages is not None \
                    and language not in wanted_languages:
                continue
            label, unit_chapter, number = _unit_label(chapter, unit)
            if chapter_index is not None \
                    and str(unit_chapter) != str(chapter_index):
                continue
            page = _unit_page(unit)
            if min_page is not None and (not isinstance(page, int)
                                         or page < min_page):
                continue
            if max_page is not None and (not isinstance(page, int)
                                         or page > max_page):
                continue
            unit_id = _clean(_get(unit, "id"))
            field_texts = _unit_fields(unit, fields)
            if fields is None or "user_note" in fields:
                for note in notes_by_verse.get(unit_id, []):
                    field_texts.append(
                        ("user_note", _nfc(note.get("text"))))
            hits: list[tuple[str, str, list[dict]]] = []
            found: set[str] = set()
            for field, text in field_texts:
                matches = []
                for term, pattern in patterns:
                    matches += [{"term": term, "start": hit.start(),
                                 "end": hit.end()}
                                for hit in pattern.finditer(text)]
                if matches:
                    matches.sort(key=lambda m: (m["start"], m["end"]))
                    found.update(m["term"].casefold() for m in matches)
                    hits.append((field, text, matches))
            if match_all_terms and len(found) < len(terms):
                continue
            if not hits:
                continue
            for field, text, matches in hits:
                snippet, snippet_start, snippet_matches = _snippet(
                    text, matches, snippet_chars)
                if not emit({
                        "book_id": book_id, "book_title": book_title,
                        "verse_id": unit_id, "unit_id": unit_id,
                        "label": label, "chapter_index": unit_chapter,
                        "chapter_title": _chapter_title(chapter),
                        "verse_number": number,
                        "global_index": _get(unit, "global_index", None),
                        "source_page": page, "field": field,
                        "field_label": FIELD_LABELS.get(field, field),
                        "snippet": snippet,
                        "snippet_start": snippet_start,
                        "snippet_truncated_start": snippet_start > 0,
                        "snippet_truncated_end":
                            snippet_start + len(snippet) < len(text),
                        "match_start": matches[0]["start"],
                        "match_end": matches[0]["end"],
                        "matches": snippet_matches,
                        "matched_terms": sorted(
                            {m["term"] for m in matches},
                            key=terms.index),
                        "match_count": len(matches),
                        "query_terms": list(terms)}):
                    return results
    return results


# ---------------------------------------------------------------------------
# Quality queue aggregation + correction progress
# ---------------------------------------------------------------------------

def _confidence_percent(value: Any) -> float | None:
    number = _num(value)
    if number is None:
        return None
    if 0.0 <= number <= 1.0:
        number *= 100.0
    return round(min(100.0, max(0.0, number)), 1)


def _threshold_percent(value: float) -> float:
    number = _num(value, LOW_OCR_CONFIDENCE)
    if number is None:
        return LOW_OCR_CONFIDENCE
    return number * 100.0 if 0.0 < number <= 1.0 else number


def _reviewed_ids(book: Any, overrides: Any = None) -> set[str]:
    reviewed: set[str] = set()
    sources = [overrides]
    if isinstance(book, Mapping):
        sources += [book.get("review_overrides"), book.get("overrides"),
                    (book.get("report") or {}).get("review_overrides")
                    if isinstance(book.get("report"), Mapping) else None]
    for source in sources:
        if isinstance(source, Mapping):
            for verse_id, edit in source.items():
                if isinstance(edit, Mapping) and edit.get("reviewed"):
                    reviewed.add(_clean(verse_id))
                elif edit is True:
                    reviewed.add(_clean(verse_id))
    return reviewed


def _flags_of(unit: Any) -> list[str]:
    flags = _get(unit, "quality_flags", []) or _get(unit, "flags", [])
    if isinstance(flags, str):
        flags = [flags]
    result: list[str] = []
    for flag in flags if isinstance(flags, Iterable) else []:
        flag = _clean(flag)
        if flag and flag not in result:
            result.append(flag)
    return result


def _ocr_pages_of(book: Any) -> list[dict]:
    """OCR page records from a book dict (report.page_status, ocr_pages,
    pages) normalised to {page, mean_confidence, low_confidence_lines,
    low_words, text, reviewed}."""
    raw: list[Any] = []
    if isinstance(book, Mapping):
        report = book.get("report") if isinstance(
            book.get("report"), Mapping) else {}
        for candidate in (book.get("ocr_pages"), book.get("page_status"),
                          report.get("page_status"), book.get("pages")):
            if isinstance(candidate, list) and candidate:
                raw = candidate
                break
    pages = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        # Only treat "pages" entries as OCR records when they carry
        # confidence data (a book's pages may be plain text).
        lines = entry.get("lines") if isinstance(
            entry.get("lines"), list) else []
        confidences: list[float] = []
        low_words: list[dict] = []
        line_texts: list[str] = []
        for line in lines:
            if not isinstance(line, Mapping):
                continue
            if _clean(line.get("text")):
                line_texts.append(_clean(line.get("text")))
            line_conf = _confidence_percent(line.get("confidence"))
            if line_conf is not None:
                confidences.append(line_conf)
            for word in line.get("words") or []:
                if not isinstance(word, Mapping):
                    continue
                word_conf = _confidence_percent(word.get("confidence"))
                if word_conf is not None:
                    low_words.append({"text": _clean(word.get("text")),
                                      "confidence": word_conf})
        mean = _confidence_percent(_first(
            entry, ("mean_confidence", "ocr_confidence", "confidence"),
            None))
        if mean is None and confidences:
            mean = round(sum(confidences) / len(confidences), 1)
        low_lines = _int(entry.get("low_confidence_lines"), None)
        if low_lines is None:
            low_lines = sum(1 for conf in confidences
                            if conf < LOW_OCR_CONFIDENCE)
        if mean is None and not low_lines and not low_words:
            continue
        pages.append({
            "page": _int(_first(entry, ("page", "page_number",
                                        "source_page"), None), None),
            "mean_confidence": mean,
            "low_confidence_lines": low_lines or 0,
            "words": low_words,
            "text": _clean(_first(entry, ("text", "preview_text"))) or
                    " ".join(line_texts),
            "reviewed": bool(entry.get("reviewed")
                             or entry.get("corrected")),
            "status": _clean(entry.get("status")),
        })
    return pages


def _quality_items(source: Any, *, ocr_threshold: float,
                   include_reviewed: bool,
                   review_overrides: Any = None) -> tuple[list[dict], dict]:
    """(queue items sorted by severity, raw counts) for books/units."""
    threshold = _threshold_percent(ocr_threshold)
    items: list[dict] = []
    counts = {
        "total_units": 0, "flagged_units": 0, "reviewed_units": 0,
        "failed_units": 0, "unreadable_units": 0,
        "flag_counts": Counter(), "ocr_pages": 0, "low_ocr_pages": 0,
        "low_ocr_lines": 0, "reviewed_ocr_pages": 0,
    }
    # A bare quality-flags.json list: entries carry id+flags, no text.
    if isinstance(source, (list, tuple)) and source and all(
            isinstance(item, Mapping) and "flags" in item
            and not _is_unit(item) for item in source):
        source = [{"verses": [dict(item, id=item.get("id") or "",
                                   chapter_index=item.get("chapter"),
                                   quality_flags=item.get("flags") or [])
                              for item in source]}]
    order = 0
    for book in _book_list(source):
        book_id, book_title = _book_id(book), _book_title(book)
        reviewed = _reviewed_ids(book, review_overrides)
        for chapter, unit in _iter_units(book):
            order += 1
            counts["total_units"] += 1
            unit_id = _clean(_get(unit, "id"))
            is_reviewed = unit_id in reviewed or bool(
                _get(unit, "reviewed", False))
            if is_reviewed:
                counts["reviewed_units"] += 1
            flags = _flags_of(unit)
            status = _clean(_get(unit, "status")).casefold()
            kind = _clean(_get(unit, "kind")).casefold()
            if status == "failed":
                counts["failed_units"] += 1
                if "generation failed" not in flags:
                    flags = flags + ["generation failed"]
            if kind == "unreadable" or status == "unreadable":
                counts["unreadable_units"] += 1
                if "unreadable source" not in flags:
                    flags = flags + ["unreadable source"]
            confidence = _confidence_percent(_first(
                unit, ("ocr_confidence", "confidence"), None))
            low_ocr = confidence is not None and confidence < threshold
            if flags:
                counts["flagged_units"] += 1
                counts["flag_counts"].update(flags)
            if not flags and not low_ocr:
                continue
            if is_reviewed and not include_reviewed:
                continue
            label, chapter_index, number = _unit_label(chapter, unit)
            severity = len(flags) * 10
            severity += sum(15 for flag in flags if flag in _SOURCE_FLAGS)
            if status == "failed":
                severity += 20
            if low_ocr:
                severity += round(threshold - confidence)  # type: ignore[operator]
            snippet = ""
            for _field, text in _unit_fields(unit):
                snippet = _clean(text)[:200]
                break
            items.append({
                "type": "low_ocr_confidence" if low_ocr and not flags
                        else "quality_flag",
                "book_id": book_id, "book_title": book_title,
                "verse_id": unit_id, "unit_id": unit_id, "label": label,
                "chapter_index": chapter_index,
                "chapter_title": _chapter_title(chapter),
                "verse_number": number,
                "global_index": _get(unit, "global_index", None),
                "source_page": _unit_page(unit), "page": _unit_page(unit),
                "flags": flags, "status": status or None,
                "kind": kind or None, "reviewed": is_reviewed,
                "confidence": confidence, "mean_confidence": confidence,
                "low_confidence_lines": 0, "severity": severity,
                "snippet": snippet, "_order": order,
            })
        for page in _ocr_pages_of(book):
            order += 1
            counts["ocr_pages"] += 1
            counts["low_ocr_lines"] += page["low_confidence_lines"]
            if page["reviewed"]:
                counts["reviewed_ocr_pages"] += 1
            mean = page["mean_confidence"]
            low_words = [w for w in page["words"]
                         if w["confidence"] < threshold]
            is_low = (mean is not None and mean < threshold) \
                or page["low_confidence_lines"] > 0 or bool(low_words)
            if not is_low:
                continue
            counts["low_ocr_pages"] += 1
            if page["reviewed"] and not include_reviewed:
                continue
            severity = page["low_confidence_lines"] * 2 + len(low_words)
            if mean is not None and mean < threshold:
                severity += round(threshold - mean)
            items.append({
                "type": "low_ocr_confidence",
                "book_id": book_id, "book_title": book_title,
                "verse_id": "", "unit_id": "",
                "label": f"Page {page['page']}" if page["page"]
                         else "Page",
                "chapter_index": None, "chapter_title": "",
                "verse_number": "", "global_index": None,
                "source_page": page["page"], "page": page["page"],
                "flags": ["low OCR confidence"],
                "status": page["status"] or None, "kind": "page",
                "reviewed": page["reviewed"],
                "confidence": mean, "mean_confidence": mean,
                "low_confidence_lines": page["low_confidence_lines"],
                "low_confidence_words": low_words[:20],
                "severity": severity,
                "snippet": page["text"][:200], "_order": order,
            })
    items.sort(key=lambda item: (-item["severity"], item["_order"]))
    for item in items:
        del item["_order"]
    return items, counts


def quality_queue(source: Any, *,
                  ocr_threshold: float = LOW_OCR_CONFIDENCE,
                  include_reviewed: bool = False,
                  review_overrides: Any = None,
                  limit: int | None = None) -> list[dict]:
    """Aggregated correction queue: flagged verses/paragraphs plus
    low-OCR-confidence pages, worst first.

    ``source`` is a book dict, a list of books, a flat verse list, or a
    ``quality-flags.json`` list.  Reviewed units (``reviewed`` flag or
    ``review_overrides`` / the book's own overrides) are excluded
    unless ``include_reviewed``.  ``ocr_threshold`` is a percent
    (default 60, the existing UI cut-off) or a 0-1 fraction.

    Each item: ``{type ("quality_flag"|"low_ocr_confidence"), book_id,
    book_title, verse_id, unit_id, label, chapter_index,
    chapter_title, verse_number, global_index, source_page, page,
    flags, status, kind, reviewed, confidence, mean_confidence,
    low_confidence_lines, severity, snippet}`` (OCR page items also
    carry ``low_confidence_words``).
    """
    items, _counts = _quality_items(
        source, ocr_threshold=ocr_threshold,
        include_reviewed=include_reviewed,
        review_overrides=review_overrides)
    if limit is not None:
        items = items[:max(0, _int(limit, 0) or 0)]
    return items


def correction_progress(source: Any, *,
                        ocr_threshold: float = LOW_OCR_CONFIDENCE,
                        review_overrides: Any = None) -> dict:
    """How much of the correction work is done.

    ``corrected`` counts reviewed units/pages; ``remaining`` is the
    open quality queue; ``total`` is the two together (a reviewed unit
    whose flags were cleared on rebuild still counts as corrected
    work).  Returns ``{total, corrected, remaining, percent, fraction,
    is_complete, total_units, reviewed_units, flagged_units,
    low_ocr_pages}``.
    """
    items, counts = _quality_items(
        source, ocr_threshold=ocr_threshold, include_reviewed=False,
        review_overrides=review_overrides)
    corrected = counts["reviewed_units"] + counts["reviewed_ocr_pages"]
    remaining = len(items)
    total = corrected + remaining
    return {
        "total": total,
        "corrected": corrected,
        "remaining": remaining,
        "percent": 100.0 if total == 0 else _percent(corrected, total),
        "fraction": 1.0 if total == 0 else _fraction(corrected, total),
        "is_complete": remaining == 0,
        "total_units": counts["total_units"],
        "reviewed_units": counts["reviewed_units"],
        "flagged_units": counts["flagged_units"],
        "low_ocr_pages": counts["low_ocr_pages"],
    }


def quality_summary(source: Any, *,
                    ocr_threshold: float = LOW_OCR_CONFIDENCE,
                    review_overrides: Any = None) -> dict:
    """Aggregate quality counts across books/units (see
    :func:`quality_queue` for accepted shapes).

    Returns ``{total_units, flagged_units, unreviewed_flagged_units,
    reviewed_units, failed_units, unreadable_units, flag_counts
    (flag -> count, most common first), ocr_pages, low_ocr_pages,
    low_ocr_lines, queue_total, correction_progress}``.
    """
    items, counts = _quality_items(
        source, ocr_threshold=ocr_threshold, include_reviewed=False,
        review_overrides=review_overrides)
    all_items, _ = _quality_items(
        source, ocr_threshold=ocr_threshold, include_reviewed=True,
        review_overrides=review_overrides)
    unreviewed_flagged = sum(
        1 for item in items if item["type"] == "quality_flag")
    return {
        "total_units": counts["total_units"],
        "flagged_units": counts["flagged_units"],
        "unreviewed_flagged_units": unreviewed_flagged,
        "reviewed_units": counts["reviewed_units"],
        "failed_units": counts["failed_units"],
        "unreadable_units": counts["unreadable_units"],
        "flag_counts": dict(counts["flag_counts"].most_common()),
        "ocr_pages": counts["ocr_pages"],
        "low_ocr_pages": counts["low_ocr_pages"],
        "low_ocr_lines": counts["low_ocr_lines"],
        "queue_total": len(items),
        "queue_total_including_reviewed": len(all_items),
        "correction_progress": correction_progress(
            source, ocr_threshold=ocr_threshold,
            review_overrides=review_overrides),
    }


# ---------------------------------------------------------------------------
# Compare two texts / books
# ---------------------------------------------------------------------------

def _word_list(text: str) -> list[str]:
    return _nfc(text).split()


def compare_texts(left: Any, right: Any, *, left_label: str = "Left",
                  right_label: str = "Right", max_changes: int = 20,
                  include_diff: bool = False) -> dict:
    """Diff summary of two texts (e.g. two OCR/correction versions).

    Returns ``{identical, similarity (0-1), left_label, right_label,
    left/right: {chars, words, lines}, added_lines, removed_lines,
    changed_lines, added_words, removed_words, changes: [{type
    ("added"|"removed"|"changed"), left_line, right_line, left,
    right}]}`` and, with ``include_diff``, a capped ``unified_diff``.
    Line numbers are 1-based; ``None`` on the side that has no line.
    """
    left_text, right_text = _nfc(left), _nfc(right)
    left_lines, right_lines = left_text.splitlines(), right_text.splitlines()
    matcher = difflib.SequenceMatcher(None, left_lines, right_lines,
                                      autojunk=False)
    changes: list[dict] = []
    added = removed = changed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        left_block, right_block = left_lines[i1:i2], right_lines[j1:j2]
        paired = min(len(left_block), len(right_block))
        changed += paired
        removed += len(left_block) - paired
        added += len(right_block) - paired
        for offset in range(max(len(left_block), len(right_block))):
            if len(changes) >= max(0, max_changes):
                break
            has_left = offset < len(left_block)
            has_right = offset < len(right_block)
            changes.append({
                "type": "changed" if has_left and has_right else
                        "removed" if has_left else "added",
                "left_line": i1 + offset + 1 if has_left else None,
                "right_line": j1 + offset + 1 if has_right else None,
                "left": left_block[offset] if has_left else "",
                "right": right_block[offset] if has_right else "",
            })
    left_words, right_words = Counter(_word_list(left_text)), \
        Counter(_word_list(right_text))
    result = {
        "identical": left_text == right_text,
        "similarity": round(difflib.SequenceMatcher(
            None, left_text, right_text, autojunk=False).ratio(), 4),
        "left_label": left_label, "right_label": right_label,
        "left": {"chars": len(left_text), "words": sum(left_words.values()),
                 "lines": len(left_lines)},
        "right": {"chars": len(right_text),
                  "words": sum(right_words.values()),
                  "lines": len(right_lines)},
        "added_lines": added, "removed_lines": removed,
        "changed_lines": changed,
        "added_words": sum((right_words - left_words).values()),
        "removed_words": sum((left_words - right_words).values()),
        "changes": changes,
    }
    if include_diff:
        diff = list(difflib.unified_diff(
            left_lines, right_lines, fromfile=left_label,
            tofile=right_label, lineterm=""))
        result["unified_diff"] = "\n".join(diff[:200])
    return result


def _unit_key(chapter: Any, unit: Any, index: int, mode: str) -> str:
    if mode == "id":
        return _clean(_get(unit, "id")) or f"#{index}"
    if mode == "label":
        label, _chapter, _number = _unit_label(chapter, unit)
        return label or f"#{index}"
    return f"#{index}"


def compare_books(left: Any, right: Any, *,
                  fields: Sequence[str] | None = None,
                  max_changes: int = 50,
                  max_text_chars: int = 500) -> dict:
    """Compare two versions of a book (e.g. before/after correction, or
    two model runs), unit by unit.

    Units align by id when both books share ids, else by chapter.verse
    label, else by order.  ``fields`` defaults to the canonical verse
    fields.  Returns ``{identical, similarity, left_title, right_title,
    left_units, right_units, common_units, only_left, only_right,
    changed_units, unchanged_units, field_change_counts, changes:
    [{key, verse_id, label, chapter_index, verse_number, source_page,
    fields_changed, field_diffs: {field: {left, right,
    similarity}}}]}``; diff texts are truncated to ``max_text_chars``.
    """
    def units_of(book: Any) -> list[tuple[Any, Any]]:
        if isinstance(book, str):
            return [(None, {"id": "text", "text": book})]
        pairs: list[tuple[Any, Any]] = []
        for single in _book_list(book):
            pairs += _iter_units(single)
        return pairs

    left_pairs, right_pairs = units_of(left), units_of(right)
    left_ids = {_clean(_get(unit, "id")) for _, unit in left_pairs} - {""}
    right_ids = {_clean(_get(unit, "id")) for _, unit in right_pairs} - {""}
    if left_ids & right_ids:
        mode = "id"
    else:
        left_labels = {_unit_label(ch, unit)[0]
                       for ch, unit in left_pairs} - {""}
        right_labels = {_unit_label(ch, unit)[0]
                        for ch, unit in right_pairs} - {""}
        mode = "label" if left_labels & right_labels else "order"

    def indexed(pairs: list[tuple[Any, Any]]) -> dict[str, tuple[Any, Any]]:
        result: dict[str, tuple[Any, Any]] = {}
        for index, (chapter, unit) in enumerate(pairs):
            result.setdefault(_unit_key(chapter, unit, index, mode),
                              (chapter, unit))
        return result

    left_map, right_map = indexed(left_pairs), indexed(right_pairs)
    field_names = tuple(fields) if fields else _UNIT_FIELDS
    changes: list[dict] = []
    field_counts: Counter = Counter()
    changed_units = unchanged_units = 0
    left_texts: list[str] = []
    right_texts: list[str] = []
    for key in left_map:
        if key not in right_map:
            continue
        left_chapter, left_unit = left_map[key]
        _right_chapter, right_unit = right_map[key]
        diffs: dict[str, dict] = {}
        for field in field_names:
            left_value = _unit_field_text(left_unit, field)
            right_value = _unit_field_text(right_unit, field)
            left_texts.append(left_value)
            right_texts.append(right_value)
            if left_value == right_value:
                continue
            field_counts[field] += 1
            diffs[field] = {
                "left": left_value[:max_text_chars],
                "right": right_value[:max_text_chars],
                "similarity": round(difflib.SequenceMatcher(
                    None, left_value, right_value, autojunk=False).ratio(), 4),
            }
        if diffs:
            changed_units += 1
            if len(changes) < max(0, max_changes):
                label, chapter_index, number = _unit_label(
                    left_chapter, left_unit)
                changes.append({
                    "key": key,
                    "verse_id": _clean(_get(left_unit, "id")),
                    "label": label, "chapter_index": chapter_index,
                    "verse_number": number,
                    "source_page": _unit_page(left_unit),
                    "fields_changed": list(diffs),
                    "field_diffs": diffs,
                })
        else:
            unchanged_units += 1
    only_left = [key for key in left_map if key not in right_map]
    only_right = [key for key in right_map if key not in left_map]
    similarity = round(difflib.SequenceMatcher(
        None, "\n".join(left_texts), "\n".join(right_texts),
        autojunk=False).ratio(), 4) if (left_texts or right_texts) else 1.0
    return {
        "identical": not (changed_units or only_left or only_right),
        "similarity": similarity,
        "left_title": _book_title(left) if not isinstance(left, str) else "",
        "right_title": _book_title(right)
                       if not isinstance(right, str) else "",
        "left_units": len(left_pairs), "right_units": len(right_pairs),
        "common_units": len(left_map) - len(only_left),
        "only_left": only_left, "only_right": only_right,
        "changed_units": changed_units,
        "unchanged_units": unchanged_units,
        "field_change_counts": dict(field_counts.most_common()),
        "changes": changes,
    }


# ---------------------------------------------------------------------------
# Citation formatting / copy text
# ---------------------------------------------------------------------------

def format_citation(book: Any = None, verse: Any = None, *,
                    chapter: Any = None, page: Any = None,
                    style: str = "plain", include_quote: bool = False,
                    quote_field: str | None = None) -> str:
    """Format a citation for a verse/paragraph/page, for copy-paste.

    ``book`` is a job/book dict or a title string; ``verse`` a verse
    dict/object (or ``None`` for a whole-book/page citation);
    ``chapter``/``page`` override the verse's own values.  Styles:
    ``plain`` -- ``Title, Chapter 1 (…), Verse 1.2 (PDF page 3)``;
    ``markdown`` -- title italicised; ``short`` -- ``Title 1.2``.
    ``include_quote`` prepends the verse text (``quote_field``, else
    Telugu lipi / translation / source) in quotation marks.
    """
    style_name = _clean(style or "plain").casefold()
    if style_name not in {"plain", "markdown", "short"}:
        raise ValueError(f"Unsupported citation style: {style!r} "
                         "(use 'plain', 'markdown' or 'short')")
    title = _clean(book) if isinstance(book, str) else _book_title(book)
    author = "" if isinstance(book, str) else _clean(_get(book, "author"))
    year = "" if isinstance(book, str) else _clean(
        _first(book, ("year", "published_year")))
    label, chapter_index, number = ("", None, "")
    kind = ""
    if verse is not None:
        label, chapter_index, number = _unit_label(chapter, verse)
        kind = _clean(_get(verse, "kind")).casefold()
        if page is None:
            page = _unit_page(verse)
    if chapter is not None:
        chapter_index = _get(chapter, "index", chapter_index)
    chapter_title = _chapter_title(chapter)
    if style_name == "short":
        parts = [title, label]
        citation = " ".join(part for part in parts if part)
        if page not in (None, ""):
            citation += f" (p. {page})" if citation else f"p. {page}"
    else:
        parts = []
        if author:
            parts.append(author)
        if title:
            parts.append(f"*{_md_escape(title)}*"
                         if style_name == "markdown" else title)
        if year:
            parts.append(f"({year})")
        if chapter_index not in (None, ""):
            chapter_text = f"Chapter {chapter_index}"
            if chapter_title:
                chapter_text += f" ({chapter_title})"
            parts.append(chapter_text)
        elif chapter_title:
            parts.append(chapter_title)
        if label:
            if kind in {"paragraph", "prose"} or label.startswith("Paragraph"):
                parts.append(label)
            elif number:
                parts.append(f"Verse {label}")
            else:
                parts.append(label)
        citation = ", ".join(parts)
        if page not in (None, ""):
            page_text = f"PDF page {page}"
            citation = f"{citation} ({page_text})" if citation else page_text
    if include_quote and verse is not None:
        quote = ""
        if quote_field:
            quote = _clean(_unit_field_text(verse, quote_field))
        else:
            for field in ("telugu", "translation", "source_text",
                          "devanagari", "text"):
                quote = _clean(_unit_field_text(verse, field))
                if quote:
                    break
        if quote:
            citation = f'"{quote}"' + (f" — {citation}" if citation else "")
    return citation


def verse_copy_text(verse: Any, *, book: Any = None, book_title: str = "",
                    chapter: Any = None,
                    fields: Sequence[str] | None = None,
                    include_citation: bool = True,
                    format: str = "plain") -> str:
    """Copy-ready text for one verse/paragraph: its fields in book
    order with labels, plus a citation footer.  ``format`` is
    ``plain``/``txt`` or ``markdown``."""
    fmt = _format_name("markdown" if _clean(format).casefold() == "markdown"
                       else "txt")
    label, _chapter_index, _number = _unit_label(chapter, verse)
    title = _clean(book_title) or (
        _clean(book) if isinstance(book, str) else _book_title(book))
    heading = " — ".join(part for part in (title, label) if part)
    lines: list[str] = []
    if heading:
        lines.append(f"## {_md_escape(heading)}" if fmt == "markdown"
                     else heading)
    for field, text in _unit_fields(verse, fields):
        field_label = FIELD_LABELS.get(field, field)
        lines.append("")
        if fmt == "markdown":
            lines += [f"**{field_label}:**", "", text.strip()]
        else:
            lines += [f"{field_label}:", text.strip()]
    if include_citation:
        citation = format_citation(book if book is not None else title,
                                   verse, chapter=chapter)
        if citation:
            lines += ["", f"— {citation}"]
    return "\n".join(lines).strip() + "\n" if lines else ""


def page_copy_text(page: Any, *, book: Any = None, book_title: str = "",
                   page_number: Any = None, include_citation: bool = True,
                   format: str = "plain") -> str:
    """Copy-ready text for one scanned/OCR page.

    ``page`` is raw text or a page dict (``{page, text}`` or
    ``{page, lines: [{text, ...}]}`` as checkpointed for the searchable
    PDF).  A citation footer (``Title (PDF page N)``) is appended
    unless ``include_citation=False``.
    """
    fmt = _format_name("markdown" if _clean(format).casefold() == "markdown"
                       else "txt")
    if isinstance(page, Mapping):
        text = _nfc(_first(page, ("text", "content", "body"))).strip()
        if not text and isinstance(page.get("lines"), list):
            text = "\n".join(
                _nfc(_get(line, "text")).strip()
                if isinstance(line, Mapping) else _nfc(line).strip()
                for line in page["lines"]).strip()
        if page_number is None:
            page_number = _first(page, ("page", "page_number",
                                        "source_page"), None)
    else:
        text = _nfc(page).strip()
    title = _clean(book_title) or (
        _clean(book) if isinstance(book, str) else _book_title(book))
    lines = [text] if text else []
    if include_citation:
        citation = format_citation(book if book is not None else title,
                                   None, page=page_number,
                                   style="markdown" if fmt == "markdown"
                                   else "plain")
        if citation:
            lines += ["", f"— {citation}"]
    return "\n".join(lines).strip() + "\n" if lines else ""
