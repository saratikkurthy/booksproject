"""Book search, auto-glossary and family notes/bookmarks.

Core helpers for the web UI, kept independent of ``web.py``/``pipeline.py``
so the coordinator can wire them to any endpoint.  Everything here is
local and offline: plain text search over already-processed verses, a
glossary aggregated from pratipadartha, and a per-job ``notes.json``.

Input shapes
------------
The pipeline keeps ``chapters: list[Chapter]`` and ``verses: list[Verse]``
as separate lists (a :class:`~telugu_book.models.Chapter` has no verses),
while a UI naturally groups verses under their chapter.  ``search_book``
and ``build_glossary`` therefore accept any of:

* grouped: ``[(chapter, [verse, ...]), ...]`` or
  ``[{"chapter": chapter, "verses": [...]}, ...]`` (a chapter dict may
  also carry its own ``"verses"`` key);
* the pipeline shape: ``search_book(chapters, query, verses=verses)``;
* a flat ``[verse, ...]`` list;
* ``{"chapters": [...], "verses": [...]}``;
* chapters/verses as plain dicts (checkpoint JSON) instead of
  ``Chapter``/``Verse`` objects.

Search semantics
----------------
* Case-insensitive substring search (no word boundaries, so Telugu /
  Devanagari inflected forms and compounds still match), NFC-normalised.
* Multi-word queries are ANDed at *verse* level: every term must occur
  somewhere in the verse (any field, including family notes), and one
  result is returned per field that contains at least one term.
* ``match_start``/``match_end`` and each entry in ``matches`` are offsets
  into the NFC-normalised field text; ``snippet_start``/``snippet_end``
  inside ``matches`` are offsets into the returned ``snippet`` so the UI
  can highlight without recomputing anything.
"""
from __future__ import annotations

import copy
import json
import re
import shutil
import threading
import unicodedata
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .checkpoint import atomic_write_json
from .models import Chapter, Verse, WordMeaning

__all__ = [
    "DEFAULT_AUTHOR",
    "FIELD_LABELS",
    "MAX_AUTHOR_CHARS",
    "MAX_NOTE_TEXT_CHARS",
    "NotesStore",
    "add_note",
    "build_glossary",
    "delete_note",
    "list_notes",
    "load_notes",
    "parse_pratipadartha",
    "save_notes",
    "search_book",
    "update_note",
]

DEFAULT_AUTHOR = "Family"
MAX_NOTE_TEXT_CHARS = 5000
MAX_AUTHOR_CHARS = 80
NOTES_FILENAME = "notes.json"
_NOTES_VERSION = 1
_VERSE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

FIELD_LABELS = {
    "devanagari": "Devanagari",
    "telugu": "Telugu lipi",
    "pratipadartha": "Pratipadartha",
    "tatparyam": "Tatparyam",
    "summary": "Vivaranam",
    "bhavam": "Bhavam",
    "note": "Note",
    "source_text": "Source text",
    "translation": "Translation",
    "timestamp_label": "YouTube timestamp",
    "user_note": "Family note",
}

# Canonical field order for results.  ``summary`` is the model field that
# holds the vivaranam; ``note`` is the generated verse note, while family
# notes are reported separately as ``user_note``.
_SEARCH_FIELDS = (
    "devanagari", "telugu", "pratipadartha", "tatparyam", "summary",
    "bhavam", "note", "source_text", "translation",
)
# Prose modes mirror source_text/translation into devanagari/telugu, so
# prefer the real field names there (exact duplicates are skipped anyway).
_PROSE_SEARCH_FIELDS = (
    "source_text", "translation", "timestamp_label", "pratipadartha",
    "tatparyam", "summary", "bhavam", "note", "devanagari", "telugu",
)


# ---------------------------------------------------------------------------
# Generic chapter/verse access (objects or checkpoint dicts)
# ---------------------------------------------------------------------------

def _get(obj: Any, name: str, default: Any = "") -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


def _is_verse(obj: Any) -> bool:
    if isinstance(obj, Verse):
        return True
    if isinstance(obj, Mapping):
        return bool(obj.get("id")) and any(
            key in obj for key in
            ("devanagari", "source_text", "telugu", "translation",
             "pratipadartha", "tatparyam"))
    return hasattr(obj, "devanagari") and hasattr(obj, "chapter_index")


def _is_chapter(obj: Any) -> bool:
    if isinstance(obj, Chapter):
        return True
    if isinstance(obj, Mapping):
        return "index" in obj and any(
            key in obj for key in
            ("title_devanagari", "title_telugu", "title_source",
             "title_translation", "verses"))
    return hasattr(obj, "title_devanagari") and hasattr(obj, "index")


def _iter_book(chapters: Any, verses: Any = None) -> list[tuple[Any, Any]]:
    """Normalise any accepted input shape to ``[(chapter|None, verse)]``."""
    pairs: list[tuple[Any, Any]] = []
    chapter_by_index: dict[Any, Any] = {}
    flat_verses: list[Any] = []

    def note_chapter(chapter: Any) -> None:
        index = _get(chapter, "index", None)
        if index is not None:
            chapter_by_index.setdefault(index, chapter)

    def add_group(chapter: Any, group_verses: Iterable[Any]) -> None:
        if chapter is not None:
            note_chapter(chapter)
        for verse in group_verses or []:
            if _is_verse(verse):
                pairs.append((chapter, verse))

    def walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, Mapping):
            if "chapter" in node:
                add_group(node.get("chapter"), node.get("verses") or [])
                return
            if "chapters" in node or "verses" in node and not _is_verse(node):
                # {"chapters": [...], "verses": [...]} book dict, or a
                # chapter dict carrying its own verses.
                if _is_chapter(node) and "chapters" not in node:
                    add_group(node, node.get("verses") or [])
                    return
                walk(node.get("chapters"))
                for verse in node.get("verses") or []:
                    if _is_verse(verse):
                        flat_verses.append(verse)
                return
            if _is_verse(node):
                flat_verses.append(node)
                return
            if _is_chapter(node):
                note_chapter(node)
                return
            # Mapping of chapter_index -> [verse, ...].
            for key, value in node.items():
                if isinstance(value, (list, tuple)):
                    add_group({"index": key}, value)
            return
        if _is_verse(node):
            flat_verses.append(node)
            return
        if _is_chapter(node):
            note_chapter(node)
            return
        if isinstance(node, (list, tuple)):
            # A single (chapter, [verses]) pair.
            if (len(node) == 2 and _is_chapter(node[0])
                    and isinstance(node[1], (list, tuple))):
                add_group(node[0], node[1])
                return
            for item in node:
                walk(item)

    walk(chapters)
    for verse in verses or []:
        if _is_verse(verse):
            flat_verses.append(verse)

    seen_ids = {str(_get(verse, "id")) for _, verse in pairs}
    for verse in flat_verses:
        verse_id = str(_get(verse, "id"))
        if verse_id and verse_id in seen_ids:
            continue
        seen_ids.add(verse_id)
        chapter = chapter_by_index.get(_get(verse, "chapter_index", None))
        pairs.append((chapter, verse))
    return pairs


def _chapter_title(chapter: Any) -> str:
    for name in ("title_telugu", "title_translation",
                 "title_devanagari", "title_source"):
        title = str(_get(chapter, name) or "").strip()
        if title:
            return title
    return ""


def _verse_label(chapter: Any, verse: Any) -> tuple[str, Any, str]:
    chapter_index = _get(verse, "chapter_index", None)
    if chapter_index in (None, ""):
        chapter_index = _get(chapter, "index", None)
    number = str(_get(verse, "number") or "").strip()
    if not number:
        global_index = _get(verse, "global_index", "")
        number = str(global_index) if global_index not in (None, "") else ""
    if chapter_index not in (None, "") and number:
        label = f"{chapter_index}.{number}"
    else:
        label = number or str(_get(verse, "id") or "")
    timestamp = str(_get(verse, "timestamp_label") or "").strip()
    if timestamp:
        label = f"{label} [{timestamp}]" if label else f"[{timestamp}]"
    return label, chapter_index, number


# ---------------------------------------------------------------------------
# Pratipadartha parsing (shared by search text and the glossary)
# ---------------------------------------------------------------------------

_WORD_STRIP = " \t\r\n\"'“”‘’()[]{}<>|।॥.,;:!?-–—"
_MEANING_STRIP = " \t\r\n\"'“”‘’।॥;."
_LEADING_NUMBER_RE = re.compile(r"^\d+\s*[.)]\s*")
# Existing format (generation.pratipadartha_text / docx_book): entries
# joined by "; ", each "word = meaning".  Review parsing splits the same
# way.  "≈" (glossary hints) and " : " are accepted as fallbacks.
_ENTRY_SEPARATORS = ("=", "≈")


def _clean_word(word: str) -> str:
    word = unicodedata.normalize("NFC", str(word or ""))
    word = _LEADING_NUMBER_RE.sub("", word.strip())
    word = re.sub(r"\s+", " ", word).strip(_WORD_STRIP)
    return word


def _clean_meaning(meaning: str) -> str:
    meaning = unicodedata.normalize("NFC", str(meaning or ""))
    meaning = re.sub(r"\s+", " ", meaning).strip()
    return meaning.strip(_MEANING_STRIP).strip()


def _pair_from_entry(entry: Any) -> tuple[str, str] | None:
    """One pratipadartha entry -> (word, meaning), or None if malformed."""
    word = meaning = ""
    if isinstance(entry, WordMeaning):
        word, meaning = entry.word, entry.meaning
    elif isinstance(entry, Mapping):
        parsed = WordMeaning.from_dict(dict(entry))
        word, meaning = parsed.word, parsed.meaning
    elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
        # [word, meaning] or indexed [token_number, word, meaning].
        if len(entry) >= 3 and isinstance(entry[0], int):
            word, meaning = str(entry[1]), str(entry[2])
        else:
            word, meaning = str(entry[0]), str(entry[1])
    elif isinstance(entry, str):
        text = entry.strip()
        for separator in _ENTRY_SEPARATORS:
            if separator in text:
                word, _, meaning = text.partition(separator)
                break
        else:
            if " : " in text:
                word, _, meaning = text.partition(" : ")
    word, meaning = _clean_word(word), _clean_meaning(meaning)
    if not word or not meaning:
        return None
    if len(word) > 100 or len(meaning) > 500:
        return None
    if any(ch in word for ch in "=;") or meaning in {"-", "—", "?", "..."}:
        return None
    return word, meaning


def parse_pratipadartha(value: Any) -> list[tuple[str, str]]:
    """Parse pratipadartha in any stored form into ``(word, meaning)``.

    Accepts ``list[WordMeaning]``, ``list[dict]``, ``list[str]`` and the
    rendered text form ``"word = meaning; word = meaning"`` (entries may
    also be newline-separated).  Malformed entries are skipped, never
    raised on.
    """
    pairs: list[tuple[str, str]] = []
    if value is None:
        return pairs
    if isinstance(value, str):
        entries: list[Any] = re.split(r"[;\n]", value)
    elif isinstance(value, (list, tuple)):
        entries = list(value)
    else:
        entries = [value]
    for entry in entries:
        pair = _pair_from_entry(entry)
        if pair:
            pairs.append(pair)
    return pairs


def _pratipadartha_text(verse: Any) -> str:
    return "; ".join(
        f"{word} = {meaning}"
        for word, meaning in parse_pratipadartha(_get(verse, "pratipadartha", [])))


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def _verse_fields(verse: Any) -> list[tuple[str, str]]:
    """(field, NFC text) for a verse, exact mirror duplicates removed."""
    kind = str(_get(verse, "kind") or "")
    language = str(_get(verse, "source_language") or "sanskrit")
    prose = kind in {"prose", "paragraph"} or language in {
        "english", "hindi", "telugu"}
    names = _PROSE_SEARCH_FIELDS if prose else _SEARCH_FIELDS
    fields: list[tuple[str, str]] = []
    seen_texts: set[str] = set()
    for name in names:
        if name == "pratipadartha":
            text = _pratipadartha_text(verse)
        else:
            text = str(_get(verse, name) or "")
        text = unicodedata.normalize("NFC", text)
        if not text.strip() or text in seen_texts:
            continue
        seen_texts.add(text)
        fields.append((name, text))
    return fields


def _notes_by_verse(notes: Any) -> dict[str, list[dict]]:
    """Normalise the ``notes`` argument to ``{verse_id: [note, ...]}``.

    Accepts the list returned by :meth:`NotesStore.list_notes`, or a
    mapping ``verse_id -> note | [note, ...] | "text"``.
    """
    grouped: dict[str, list[dict]] = {}
    if not notes:
        return grouped
    items: list[tuple[str, Any]] = []
    if isinstance(notes, Mapping):
        for verse_id, value in notes.items():
            if isinstance(value, (list, tuple)):
                items.extend((str(verse_id), item) for item in value)
            else:
                items.append((str(verse_id), value))
    elif isinstance(notes, (list, tuple)):
        items = [(str(_get(note, "verse_id") or ""), note) for note in notes]
    for verse_id, note in items:
        if isinstance(note, str):
            note = {"verse_id": verse_id, "text": note}
        elif isinstance(note, Mapping):
            note = dict(note)
            note.setdefault("verse_id", verse_id)
        else:
            continue
        verse_id = str(note.get("verse_id") or verse_id)
        if verse_id and str(note.get("text") or "").strip():
            grouped.setdefault(verse_id, []).append(note)
    return grouped


def _find_terms(text: str, patterns: Sequence[tuple[str, re.Pattern]]):
    """All matches of any query term in ``text`` (offsets into ``text``)."""
    matches = []
    for term, pattern in patterns:
        for hit in pattern.finditer(text):
            matches.append({"term": term, "start": hit.start(),
                            "end": hit.end()})
    matches.sort(key=lambda m: (m["start"], m["end"]))
    return matches


def _make_result(*, verse: Any, chapter: Any, field: str, text: str,
                 matches: list[dict], query_terms: list[str],
                 snippet_chars: int, note: dict | None = None) -> dict:
    first = matches[0]
    # Window centred on the first match, widened to cover later matches
    # that already fall inside it; offsets stay exact (no ellipsis chars
    # are inserted into the snippet itself).
    start = max(0, first["start"] - snippet_chars // 3)
    end = min(len(text), start + snippet_chars)
    if end - start < snippet_chars:
        start = max(0, end - snippet_chars)
    if first["end"] > end:  # a single term longer than the window
        end = min(len(text), first["end"])
    snippet = text[start:end]
    label, chapter_index, number = _verse_label(chapter, verse)
    result_matches = [{
        "term": m["term"],
        "start": m["start"],
        "end": m["end"],
        "snippet_start": m["start"] - start,
        "snippet_end": m["end"] - start,
    } for m in matches if start <= m["start"] and m["end"] <= end]
    return {
        "verse_id": str(_get(verse, "id") or (note or {}).get("verse_id") or ""),
        "label": label,
        "chapter_index": chapter_index,
        "chapter_title": _chapter_title(chapter),
        "verse_number": number,
        "global_index": _get(verse, "global_index", None),
        "source_page": _get(verse, "source_page", None),
        "field": field,
        "field_label": FIELD_LABELS.get(field, field),
        "snippet": snippet,
        "snippet_start": start,
        "snippet_truncated_start": start > 0,
        "snippet_truncated_end": end < len(text),
        "match_start": first["start"],
        "match_end": first["end"],
        "matches": result_matches,
        "matched_terms": sorted({m["term"] for m in matches},
                                key=query_terms.index),
        "query_terms": list(query_terms),
        "note_id": (note or {}).get("id"),
        "author": (note or {}).get("author"),
        "bookmark": bool((note or {}).get("bookmark")),
    }


def search_book(chapters: Any, query: str, notes: Any = None, *,
                verses: Any = None, limit: int | None = 50,
                snippet_chars: int = 160) -> list[dict]:
    """Search a processed book; see module docstring for input shapes.

    ``notes`` is the family-notes list (``NotesStore.list_notes()``);
    note text is searched as field ``user_note`` and counts towards the
    multi-word AND for its verse.  Results are in book order, then field
    order, capped at ``limit`` (``None`` = no cap).  An empty query
    returns ``[]``.
    """
    query_text = unicodedata.normalize("NFC", str(query or ""))
    terms: list[str] = []
    seen: set[str] = set()
    for term in query_text.split():
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(term)
    if not terms or (limit is not None and limit <= 0):
        return []
    snippet_chars = max(20, int(snippet_chars or 160))
    patterns = [(term, re.compile(re.escape(term), re.IGNORECASE))
                for term in terms]
    notes_map = _notes_by_verse(notes)
    pairs = _iter_book(chapters, verses)
    known_verse_ids = {str(_get(verse, "id") or "") for _, verse in pairs}

    results: list[dict] = []

    def emit(result: dict) -> bool:
        results.append(result)
        return limit is None or len(results) < limit

    for chapter, verse in pairs:
        verse_id = str(_get(verse, "id") or "")
        field_hits: list[tuple[str, str, list[dict], dict | None]] = []
        found_terms: set[str] = set()
        for field, text in _verse_fields(verse):
            matches = _find_terms(text, patterns)
            if matches:
                found_terms.update(m["term"].casefold() for m in matches)
                field_hits.append((field, text, matches, None))
        for note in notes_map.get(verse_id, []):
            text = unicodedata.normalize(
                "NFC", str(note.get("text") or ""))
            matches = _find_terms(text, patterns)
            if matches:
                found_terms.update(m["term"].casefold() for m in matches)
                field_hits.append(("user_note", text, matches, note))
        if len(found_terms) < len(terms):
            continue  # multi-word AND: not every term is in this verse
        for field, text, matches, note in field_hits:
            if not emit(_make_result(
                    verse=verse, chapter=chapter, field=field, text=text,
                    matches=matches, query_terms=terms,
                    snippet_chars=snippet_chars, note=note)):
                return results

    # Notes pointing at verses no longer in the book are still findable.
    for verse_id, verse_notes in notes_map.items():
        if verse_id in known_verse_ids:
            continue
        hits = []
        found_terms = set()
        for note in verse_notes:
            text = unicodedata.normalize(
                "NFC", str(note.get("text") or ""))
            matches = _find_terms(text, patterns)
            if matches:
                found_terms.update(m["term"].casefold() for m in matches)
                hits.append((text, matches, note))
        if len(found_terms) < len(terms):
            continue
        for text, matches, note in hits:
            if not emit(_make_result(
                    verse={"id": verse_id}, chapter=None, field="user_note",
                    text=text, matches=matches, query_terms=terms,
                    snippet_chars=snippet_chars, note=note)):
                return results
    return results


# ---------------------------------------------------------------------------
# Auto-glossary
# ---------------------------------------------------------------------------

def build_glossary(chapters: Any, verses: Any = None, *,
                   limit: int | None = None, min_count: int = 1,
                   sort: str = "word") -> list[dict]:
    """Aggregate pratipadartha into a deduplicated glossary.

    One entry per normalised ``(word, meaning)`` pair, so a word glossed
    differently in different verses keeps both meanings::

        {"word": ..., "meaning": ..., "count": occurrences,
         "verse_ids": [unique, in book order]}

    Normalisation is NFC + whitespace collapsing + surrounding
    punctuation stripped, deduplicated case-insensitively; the first-seen
    display form is kept.  ``sort="word"`` (default) is alphabetical by
    word, then most frequent meaning first; ``sort="count"`` is most
    frequent first.  Malformed pratipadartha entries are skipped.
    """
    entries: dict[tuple[str, str], dict] = {}
    for _chapter, verse in _iter_book(chapters, verses):
        verse_id = str(_get(verse, "id") or "")
        for word, meaning in parse_pratipadartha(
                _get(verse, "pratipadartha", [])):
            key = (word.casefold(), meaning.casefold())
            entry = entries.get(key)
            if entry is None:
                entry = entries[key] = {
                    "word": word, "meaning": meaning, "count": 0,
                    "verse_ids": [], "_seen_verses": set(),
                }
            entry["count"] += 1
            if verse_id and verse_id not in entry["_seen_verses"]:
                entry["_seen_verses"].add(verse_id)
                entry["verse_ids"].append(verse_id)

    glossary = []
    for entry in entries.values():
        if entry["count"] < max(1, int(min_count or 1)):
            continue
        glossary.append({key: entry[key] for key in
                         ("word", "meaning", "count", "verse_ids")})
    if sort == "count":
        glossary.sort(key=lambda e: (-e["count"], e["word"].casefold(),
                                     e["meaning"].casefold()))
    else:
        glossary.sort(key=lambda e: (e["word"].casefold(), -e["count"],
                                     e["meaning"].casefold()))
    if limit is not None:
        glossary = glossary[:max(0, int(limit))]
    return glossary


# ---------------------------------------------------------------------------
# Family notes / bookmarks store (notes.json per job dir)
# ---------------------------------------------------------------------------

# One lock per notes file, shared across store instances in this process
# (the web layer may construct a store per request).  Every mutation
# reloads from disk under the lock, so concurrent instances cannot lose
# each other's notes.  This is not a cross-process lock.
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def _now_iso(after: str = "") -> str:
    now = datetime.now(timezone.utc)
    if after:
        try:
            previous = datetime.fromisoformat(after.replace("Z", "+00:00"))
        except ValueError:
            previous = None
        if previous is not None and now <= previous:
            now = previous + timedelta(microseconds=1)
    return now.isoformat().replace("+00:00", "Z")


def _validate_verse_id(verse_id: Any) -> str:
    verse_id = str(verse_id or "").strip()
    if not _VERSE_ID_RE.fullmatch(verse_id):
        raise ValueError("Invalid verse id")
    return verse_id


def _validate_author(author: Any) -> str:
    author = re.sub(r"\s+", " ", str(author or "")).strip()
    if not author:
        return DEFAULT_AUTHOR
    if len(author) > MAX_AUTHOR_CHARS:
        raise ValueError(
            f"Author is too long (maximum {MAX_AUTHOR_CHARS} characters)")
    return author


def _validate_text(text: Any, bookmark: bool) -> str:
    text = str(text or "").strip()
    if len(text) > MAX_NOTE_TEXT_CHARS:
        raise ValueError(
            f"Note is too long (maximum {MAX_NOTE_TEXT_CHARS} characters)")
    if not text and not bookmark:
        raise ValueError("Note text is empty (tick bookmark for a "
                         "bookmark-only note)")
    return text


def _coerce_bookmark(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "on"}
    return bool(value)


def _normalise_note(raw: Any, *, strict: bool) -> dict | None:
    """Validate/normalise one note dict; ``None`` = skip (lenient load)."""
    if not isinstance(raw, Mapping):
        if strict:
            raise ValueError("Note must be an object")
        return None
    try:
        verse_id = _validate_verse_id(raw.get("verse_id"))
        bookmark = _coerce_bookmark(raw.get("bookmark", False))
        text = _validate_text(raw.get("text", ""), bookmark)
        author = _validate_author(raw.get("author", ""))
    except ValueError:
        if strict:
            raise
        return None
    created = str(raw.get("created_at") or "").strip() or _now_iso()
    updated = str(raw.get("updated_at") or "").strip() or created
    return {
        "id": str(raw.get("id") or "").strip() or uuid.uuid4().hex,
        "verse_id": verse_id,
        "author": author,
        "text": text,
        "bookmark": bookmark,
        "created_at": created,
        "updated_at": updated,
    }


class NotesStore:
    """Family notes/bookmarks for one job, stored as ``notes.json``.

    ``job_dir`` is the job directory (the file is ``<job_dir>/notes.json``);
    passing a path ending in ``.json`` uses that file directly.  Writes
    are atomic (temp file + ``os.replace``, via
    :func:`telugu_book.checkpoint.atomic_write_json`).  The on-disk format
    is ``{"version": 1, "notes": [...]}``; a bare list is also accepted
    on load.  A corrupt file reads as empty, and is copied aside to
    ``notes.json.corrupt-<timestamp>`` before the next write overwrites it.

    A note is ``{id, verse_id, author, text, bookmark, created_at,
    updated_at}`` with ISO-8601 UTC timestamps.  Bookmark-only notes may
    have empty text; other notes must have text (max
    ``MAX_NOTE_TEXT_CHARS``).  Author defaults to ``"Family"``.
    """

    def __init__(self, job_dir: str | Path):
        path = Path(job_dir)
        self.path = path if path.suffix == ".json" else path / NOTES_FILENAME
        self._lock = _lock_for(self.path)

    # -- persistence ---------------------------------------------------
    def _load_locked(self, *, backup_corrupt: bool = False) -> list[dict]:
        try:
            raw_text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except OSError:
            return []
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, Mapping):
            raw_notes = data.get("notes")
        else:
            raw_notes = data
        if not isinstance(raw_notes, list):
            if backup_corrupt and raw_text.strip():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
                backup = self.path.with_name(
                    f"{self.path.name}.corrupt-{stamp}")
                try:
                    shutil.copyfile(self.path, backup)
                except OSError:
                    pass
            return []
        notes = []
        seen_ids: set[str] = set()
        for raw in raw_notes:
            note = _normalise_note(raw, strict=False)
            if note is None or note["id"] in seen_ids:
                continue
            seen_ids.add(note["id"])
            notes.append(note)
        return notes

    def _save_locked(self, notes: list[dict]) -> None:
        atomic_write_json(self.path,
                          {"version": _NOTES_VERSION, "notes": notes})

    def load(self) -> list[dict]:
        """All notes, in insertion order (copies; safe to mutate)."""
        with self._lock:
            return copy.deepcopy(self._load_locked())

    def save(self, notes: Sequence[Mapping]) -> list[dict]:
        """Replace all notes (validated); returns the stored notes."""
        normalised = []
        seen_ids: set[str] = set()
        for raw in notes or []:
            note = _normalise_note(raw, strict=True)
            assert note is not None
            if note["id"] in seen_ids:
                raise ValueError(f"Duplicate note id: {note['id']}")
            seen_ids.add(note["id"])
            normalised.append(note)
        with self._lock:
            self._load_locked(backup_corrupt=True)
            self._save_locked(normalised)
        return copy.deepcopy(normalised)

    # -- CRUD ----------------------------------------------------------
    def list_notes(self, verse_id: str | None = None, *,
                   bookmark: bool | None = None,
                   author: str | None = None) -> list[dict]:
        notes = self.load()
        if verse_id is not None:
            notes = [n for n in notes if n["verse_id"] == verse_id]
        if bookmark is not None:
            notes = [n for n in notes if n["bookmark"] is bool(bookmark)]
        if author is not None:
            notes = [n for n in notes if n["author"] == author]
        return notes

    def get_note(self, note_id: str) -> dict | None:
        note_id = str(note_id or "").strip()
        for note in self.load():
            if note["id"] == note_id:
                return note
        return None

    def add_note(self, verse_id: str, text: str = "",
                 author: str = DEFAULT_AUTHOR,
                 bookmark: bool = False) -> dict:
        bookmark = _coerce_bookmark(bookmark)
        note = {
            "id": uuid.uuid4().hex,
            "verse_id": _validate_verse_id(verse_id),
            "author": _validate_author(author),
            "text": _validate_text(text, bookmark),
            "bookmark": bookmark,
            "created_at": _now_iso(),
        }
        note["updated_at"] = note["created_at"]
        with self._lock:
            notes = self._load_locked(backup_corrupt=True)
            notes.append(note)
            self._save_locked(notes)
        return dict(note)

    def update_note(self, note_id: str, *, text: str | None = None,
                    author: str | None = None,
                    bookmark: bool | None = None,
                    verse_id: str | None = None) -> dict:
        """Update fields of one note.  Raises ``KeyError`` if unknown,
        ``ValueError`` on invalid values (e.g. clearing the text of a
        non-bookmark note, or un-bookmarking an empty bookmark note)."""
        note_id = str(note_id or "").strip()
        with self._lock:
            notes = self._load_locked(backup_corrupt=True)
            for note in notes:
                if note["id"] != note_id:
                    continue
                updated = dict(note)
                if verse_id is not None:
                    updated["verse_id"] = _validate_verse_id(verse_id)
                if author is not None:
                    updated["author"] = _validate_author(author)
                if bookmark is not None:
                    updated["bookmark"] = _coerce_bookmark(bookmark)
                if text is not None:
                    updated["text"] = str(text).strip()
                updated["text"] = _validate_text(
                    updated["text"], updated["bookmark"])
                updated["updated_at"] = _now_iso(after=note["updated_at"])
                note.update(updated)
                self._save_locked(notes)
                return dict(note)
        raise KeyError(f"Unknown note id: {note_id}")

    def delete_note(self, note_id: str) -> bool:
        note_id = str(note_id or "").strip()
        with self._lock:
            notes = self._load_locked(backup_corrupt=True)
            kept = [n for n in notes if n["id"] != note_id]
            if len(kept) == len(notes):
                return False
            self._save_locked(kept)
            return True

    def set_bookmark(self, verse_id: str, bookmark: bool = True,
                     author: str = DEFAULT_AUTHOR) -> dict | None:
        """Bookmark/un-bookmark a verse (one tap in the UI).

        Setting a bookmark reuses an existing bookmarked note for the
        verse if there is one, else creates a bookmark-only note.
        Clearing removes the flag from the verse's notes and deletes
        bookmark-only (empty-text) notes.  Returns the bookmark note,
        or ``None`` when clearing.
        """
        verse_id = _validate_verse_id(verse_id)
        author = _validate_author(author)
        with self._lock:
            notes = self._load_locked(backup_corrupt=True)
            if bookmark:
                for note in notes:
                    if note["verse_id"] == verse_id and note["bookmark"]:
                        return dict(note)
                now = _now_iso()
                note = {"id": uuid.uuid4().hex, "verse_id": verse_id,
                        "author": author, "text": "", "bookmark": True,
                        "created_at": now, "updated_at": now}
                notes.append(note)
                self._save_locked(notes)
                return dict(note)
            kept = []
            changed = False
            for note in notes:
                if note["verse_id"] == verse_id and note["bookmark"]:
                    changed = True
                    if not note["text"]:
                        continue  # bookmark-only note: delete it
                    note = dict(note, bookmark=False,
                                updated_at=_now_iso(after=note["updated_at"]))
                kept.append(note)
            if changed:
                self._save_locked(kept)
            return None


# Module-level convenience wrappers (job_dir first), for callers that do
# not want to hold a store instance.

def load_notes(job_dir: str | Path) -> list[dict]:
    return NotesStore(job_dir).load()


def save_notes(job_dir: str | Path, notes: Sequence[Mapping]) -> list[dict]:
    return NotesStore(job_dir).save(notes)


def list_notes(job_dir: str | Path, verse_id: str | None = None, *,
               bookmark: bool | None = None,
               author: str | None = None) -> list[dict]:
    return NotesStore(job_dir).list_notes(
        verse_id, bookmark=bookmark, author=author)


def add_note(job_dir: str | Path, verse_id: str, text: str = "",
             author: str = DEFAULT_AUTHOR, bookmark: bool = False) -> dict:
    return NotesStore(job_dir).add_note(
        verse_id, text, author=author, bookmark=bookmark)


def update_note(job_dir: str | Path, note_id: str, **fields: Any) -> dict:
    return NotesStore(job_dir).update_note(note_id, **fields)


def delete_note(job_dir: str | Path, note_id: str) -> bool:
    return NotesStore(job_dir).delete_note(note_id)
