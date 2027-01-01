"""Pure, testable book-processing helpers (no I/O, no web, no LLM).

Covers five feature groups for the local Telugu book tool:

4.  Model A/B comparison -- :func:`score_verse_output`,
    :func:`compare_model_samples`.
5.  Translation memory -- :class:`TranslationMemory`, ``tm_*`` functions,
    :func:`apply_glossary_overrides`,
    :func:`extract_approved_pratipadartha`.
8.  Index / bibliography / footnotes / multi-volume splitting.
9.  Incremental processing plans and verse-range selection.
10. Print options, PDF metadata and accessibility checks.

Conventions
-----------
* Everything returned is JSON-serializable (plain dicts/lists/str/num/bool).
* Inputs may be checkpoint dicts or model objects (``Chapter``/``Verse``/
  ``WordMeaning``); field names follow ``models.py``: ``pratipadartha``
  (list of ``{word, meaning}``), ``tatparyam``, ``summary`` (the vivaranam),
  ``bhavam``, ``telugu`` (Telugu lipi), ``devanagari``, ``source_text`` /
  ``translation`` for prose modes, ``chapter_index``, ``number``,
  ``source_page``, ``image_path`` / ``image_caption``.
* "Chapters" arguments accept the shapes used elsewhere in the tool:
  grouped ``[(chapter, [verse, ...]), ...]`` or
  ``[{"chapter": c, "verses": [...]}, ...]``, the pipeline shape
  ``(chapters, verses=verses)``, a flat ``[verse, ...]`` list, a
  ``{"chapters": [...], "verses": [...]}`` book dict, or plain chapter
  dicts/objects (a chapter dict may carry its own ``"verses"`` key).

Scores here are *mechanical* heuristics (completeness, script, length,
placeholders).  They cannot judge whether a meaning is correct; an
unflagged verse can still be wrong.  Callers must present them that way.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any, Iterable, Mapping

__all__ = [
    # 4. Model A/B compare
    "score_verse_output", "compare_model_samples",
    # 5. Translation memory
    "TranslationMemory", "tm_add", "tm_lookup", "tm_export", "tm_import",
    "apply_glossary_overrides", "apply_glossary_overrides_to_hints",
    "merge_glossary_overrides", "extract_approved_pratipadartha",
    "approved_pratipadartha_to_tm",
    # 8. Index / bibliography / footnotes / volumes
    "build_index", "bibliography_entries", "footnotes_from_notes",
    "multi_volume_split",
    # 9. Incremental
    "plan_incremental", "select_verse_range",
    # 10. Print / export
    "print_options", "validate_print_options", "pdf_metadata",
    "accessibility_check", "PAGE_SIZES_MM",
]

PLACEHOLDER_MARKERS = (
    "అర్థం తయారుకాలేదు",  # quality.PLACEHOLDER
    "[verse text not readable in source]",
    "placeholder", "todo", "tbd", "lorem ipsum",
    "not generated", "generation failed", "అర్థం లేదు",
)

# ---------------------------------------------------------------------------
# Generic access helpers (objects or checkpoint dicts)
# ---------------------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = "") -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value))).strip()


def _word_count(text: Any) -> int:
    return len([w for w in re.split(r"\s+", _clean(text)) if w])


def _is_verse(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        return bool(obj.get("id")) and any(
            key in obj for key in
            ("devanagari", "source_text", "telugu", "translation",
             "pratipadartha", "tatparyam"))
    return hasattr(obj, "devanagari") and hasattr(obj, "chapter_index")


def _is_chapter(obj: Any) -> bool:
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
            if "chapters" in node or ("verses" in node and not _is_verse(node)):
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


def _chapter_list(chapters: Any, verses: Any = None) -> list[dict]:
    """Ordered plain-dict chapters with verse counts, from any shape."""
    pairs = _iter_book(chapters, verses)
    ordered: list[dict] = []
    by_index: dict[Any, dict] = {}

    def ensure(chapter: Any, fallback_index: Any = None) -> dict | None:
        index = _get(chapter, "index", None) if chapter is not None else None
        if index is None:
            index = fallback_index
        if index is None:
            return None
        try:
            index = int(index)
        except (TypeError, ValueError):
            pass
        entry = by_index.get(index)
        if entry is None:
            entry = {
                "index": index,
                "title_devanagari": _clean(_get(chapter, "title_devanagari")),
                "title_telugu": _clean(_get(chapter, "title_telugu")),
                "title_source": _clean(_get(chapter, "title_source")),
                "title_translation": _clean(_get(chapter, "title_translation")),
                "verse_count": 0,
            }
            entry["title"] = (entry["title_telugu"]
                              or entry["title_translation"]
                              or entry["title_devanagari"]
                              or entry["title_source"])
            by_index[index] = entry
            ordered.append(entry)
        else:
            # Fill titles a later, richer chapter object may carry.
            for key in ("title_devanagari", "title_telugu", "title_source",
                        "title_translation"):
                if not entry[key]:
                    entry[key] = _clean(_get(chapter, key))
            entry["title"] = (entry["title_telugu"]
                              or entry["title_translation"]
                              or entry["title_devanagari"]
                              or entry["title_source"])
        return entry

    # Chapters with no verses still count (e.g. multi-volume planning).
    def walk_chapters(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, Mapping):
            if "chapter" in node:
                ensure(node.get("chapter"))
                return
            if "chapters" in node:
                walk_chapters(node.get("chapters"))
                return
            if _is_chapter(node):
                ensure(node)
            return
        if _is_chapter(node):
            ensure(node)
            return
        if isinstance(node, (list, tuple)):
            if (len(node) == 2 and _is_chapter(node[0])
                    and isinstance(node[1], (list, tuple))):
                ensure(node[0])
                return
            for item in node:
                walk_chapters(item)

    walk_chapters(chapters)
    for chapter, verse in pairs:
        entry = ensure(chapter, _get(verse, "chapter_index", None))
        if entry is not None:
            entry["verse_count"] += 1
    ordered.sort(key=lambda e: (0, e["index"]) if isinstance(e["index"], int)
                 else (1, str(e["index"])))
    return ordered


def _label(verse: Any) -> str:
    chapter = _get(verse, "chapter_index", "")
    number = _clean(_get(verse, "number"))
    if chapter not in ("", None) and number:
        return f"{chapter}.{number}"
    return number or str(_get(verse, "id") or "")


def _pratipadartha_pairs(value: Any) -> list[tuple[str, str]]:
    """``[(word, meaning)]`` from list-of-dict/object/tuple or text form."""
    pairs: list[tuple[str, str]] = []
    if not value:
        return pairs
    if isinstance(value, str):
        for chunk in re.split(r"[;\n]+", value):
            if "=" in chunk:
                word, meaning = chunk.split("=", 1)
                if _clean(word) and _clean(meaning):
                    pairs.append((_clean(word), _clean(meaning)))
        return pairs
    if isinstance(value, Mapping):
        value = [value]
    for item in value or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            word, meaning = item[0], item[1]
        elif isinstance(item, str):
            parsed = _pratipadartha_pairs(item)
            pairs.extend(parsed)
            continue
        else:
            word = next((_get(item, k) for k in
                         ("word", "word_telugu", "pada", "shabda", "term",
                          "source") if _get(item, k)), "")
            meaning = next((_get(item, k) for k in
                            ("meaning", "meaning_telugu", "artha", "gloss",
                             "definition", "target") if _get(item, k)), "")
        if _clean(word) and _clean(meaning):
            pairs.append((_clean(word), _clean(meaning)))
    return pairs


def _verse_plain(verse: Any) -> dict:
    """JSON-serializable dict copy of a verse dict/object."""
    if isinstance(verse, Mapping):
        data = {str(k): v for k, v in verse.items()}
    elif hasattr(verse, "to_dict"):
        data = dict(verse.to_dict())
    else:
        data = {name: getattr(verse, name) for name in dir(verse)
                if not name.startswith("_")
                and not callable(getattr(verse, name, None))}
    # Normalise nested pratipadartha objects to plain dicts.
    if "pratipadartha" in data:
        data["pratipadartha"] = [
            {"word": w, "meaning": m}
            for w, m in _pratipadartha_pairs(data.get("pratipadartha"))]
    for key, value in list(data.items()):
        if isinstance(value, (str, int, float, bool)) or value is None:
            continue
        if isinstance(value, (list, tuple)):
            data[key] = [v if isinstance(v, (str, int, float, bool, dict))
                         or v is None else str(v) for v in value]
        elif isinstance(value, Mapping):
            data[key] = {str(k): v for k, v in value.items()}
        else:
            data[key] = str(value)
    return data


# ---------------------------------------------------------------------------
# 4. Model A/B compare
# ---------------------------------------------------------------------------

_TELUGU = (0x0C00, 0x0C7F)
_DEVANAGARI = (0x0900, 0x097F)


def _script_counts(text: str) -> dict[str, int]:
    counts = {"telugu": 0, "devanagari": 0, "latin": 0, "other_letters": 0}
    for char in text or "":
        code = ord(char)
        if _TELUGU[0] <= code <= _TELUGU[1]:
            counts["telugu"] += 1
        elif _DEVANAGARI[0] <= code <= _DEVANAGARI[1]:
            counts["devanagari"] += 1
        elif char.isalpha() and code < 0x0250:
            counts["latin"] += 1
        elif char.isalpha():
            counts["other_letters"] += 1
    return counts


def _has_placeholder(text: str) -> bool:
    lowered = _clean(text).casefold()
    return any(marker.casefold() in lowered for marker in PLACEHOLDER_MARKERS)


def _is_prose(verse: Any) -> bool:
    return (_clean(_get(verse, "kind")) == "paragraph"
            or _clean(_get(verse, "source_language")) in {"hindi", "english"})


def score_verse_output(verse: Any, source_text: str | None = None) -> dict:
    """Mechanical 0-100 score for one generated verse/paragraph.

    Breakdown (sums to 100): completeness 40, script 25, length 20,
    no-placeholder 15.  Verse mode expects Telugu lipi, pratipadartha,
    tatparyam, vivaranam (``summary``) and detailed bhavam; prose mode
    (``kind="paragraph"`` or Hindi/English) expects only ``translation``.
    Length rewards a vivaranam longer than the tatparyam and a bhavam at
    the detailed floor used by ``quality.bhavam_min_words`` (at least 40
    words, 1.8x tatparyam, at least the vivaranam), with partial credit.
    This says nothing about whether meanings are *correct*.
    """
    if verse is None:
        verse = {}
    source = _clean(source_text) or _clean(_get(verse, "source_text")) \
        or _clean(_get(verse, "devanagari"))
    source_words = _word_count(source)
    prose = _is_prose(verse)
    pairs = _pratipadartha_pairs(_get(verse, "pratipadartha", []))
    fields = {
        "telugu_lipi": _clean(_get(verse, "telugu")),
        "pratipadartha": "; ".join(f"{w} = {m}" for w, m in pairs),
        "tatparyam": _clean(_get(verse, "tatparyam")),
        "vivaranam": _clean(_get(verse, "summary"))
        or _clean(_get(verse, "vivaranam")),
        "bhavam": _clean(_get(verse, "bhavam")),
        "translation": _clean(_get(verse, "translation"))
        or _clean(_get(verse, "telugu")),
    }
    expected = (["translation"] if prose else
                ["telugu_lipi", "pratipadartha", "tatparyam",
                 "vivaranam", "bhavam"])
    present = [name for name in expected if fields[name]]
    missing = [name for name in expected if not fields[name]]
    completeness = 40.0 * len(present) / len(expected)

    # Script: Telugu share of letters in the Telugu-facing fields.
    # Pratipadartha words are Telugu lipi, meanings Telugu; both count.
    script_text = " ".join(fields[name] for name in expected)
    counts = _script_counts(script_text)
    letters = sum(counts.values())
    telugu_ratio = counts["telugu"] / letters if letters else 0.0
    script = 25.0 * telugu_ratio

    issues: list[str] = [f"missing {name}" for name in missing]
    if letters and telugu_ratio < 0.9:
        issues.append("mixed or non-Telugu script in Telugu fields")
    if not letters:
        issues.append("no Telugu text")

    # Length (partial credit, capped).
    tat_words = _word_count(fields["tatparyam"])
    viv_words = _word_count(fields["vivaranam"])
    bhavam_words = _word_count(fields["bhavam"])
    if prose:
        trans_words = _word_count(fields["translation"])
        if not trans_words:
            length = 0.0
        elif not source_words:
            length = 20.0 if trans_words >= 3 else 10.0
        else:
            ratio = trans_words / source_words
            # Full credit for a plausible 0.4x-2.5x rendering.
            length = 20.0 * min(1.0, ratio / 0.4) if ratio < 0.4 else \
                20.0 * min(1.0, 2.5 / ratio) if ratio > 2.5 else 20.0
            if ratio < 0.4 or ratio > 2.5:
                issues.append("translation length implausible vs source")
    else:
        tat_target = max(4.0, 0.6 * source_words) if source_words else 6.0
        length = 5.0 * min(1.0, tat_words / tat_target)
        viv_target = max(tat_words + 1, math.ceil(tat_words * 1.6), 8)
        length += 5.0 * min(1.0, viv_words / viv_target) if viv_words else 0.0
        if viv_words and tat_words and viv_words <= tat_words:
            issues.append("vivaranam not longer than tatparyam")
        bhavam_min = max(40, math.ceil(tat_words * 1.8), viv_words)
        length += 5.0 * min(1.0, bhavam_words / bhavam_min) \
            if bhavam_words else 0.0
        if bhavam_words and bhavam_words < bhavam_min:
            issues.append("bhavam below detailed-length floor")
        if source_words:
            length += 5.0 * min(1.0, len(pairs) / source_words)
            if pairs and len(pairs) < source_words:
                issues.append("pratipadartha covers fewer words than source")
        else:
            length += 5.0 * min(1.0, len(pairs) / 3) if pairs else 0.0

    placeholder_fields = [name for name in expected
                          if fields[name] and _has_placeholder(fields[name])]
    placeholder = max(0.0, 15.0 - 5.0 * len(placeholder_fields))
    if placeholder_fields:
        issues.append("placeholder text in " + ", ".join(placeholder_fields))
    tautologies = [w for w, m in pairs
                   if re.sub(r"[^ఀ-౿]", "", w)
                   and re.sub(r"[^ఀ-౿]", "", w)
                   == re.sub(r"[^ఀ-౿]", "", m)]
    if tautologies:
        issues.append("pratipadartha tautology: " + ", ".join(tautologies[:5]))

    total = round(completeness + script + length + placeholder, 2)
    return {
        "total": total,
        "score": total,
        "grade": ("A" if total >= 85 else "B" if total >= 70 else
                  "C" if total >= 50 else "D" if total >= 30 else "F"),
        "breakdown": {
            "completeness": round(completeness, 2),
            "script": round(script, 2),
            "length": round(length, 2),
            "placeholder": round(placeholder, 2),
        },
        "max_breakdown": {"completeness": 40, "script": 25,
                          "length": 20, "placeholder": 15},
        "present_fields": present,
        "missing_fields": missing,
        "placeholder_fields": placeholder_fields,
        "word_counts": {
            "source": source_words,
            "pratipadartha_entries": len(pairs),
            "tatparyam": tat_words,
            "vivaranam": viv_words,
            "bhavam": bhavam_words,
            "translation": _word_count(fields["translation"]),
        },
        "script_counts": counts,
        "telugu_ratio": round(telugu_ratio, 4),
        "issues": issues,
        "mode": "prose" if prose else "verse",
        "note": "Mechanical score only; it cannot judge meaning correctness.",
    }


def _sample_list(samples: Any) -> tuple[str, list[Any]]:
    """(label, [verse, ...]) from a list, id->verse dict, or wrapper."""
    if samples is None:
        return "", []
    if isinstance(samples, Mapping):
        label = _clean(samples.get("label") or samples.get("model")
                       or samples.get("name"))
        for key in ("samples", "verses", "outputs", "results"):
            if isinstance(samples.get(key), (list, tuple)):
                return label, list(samples[key])
        # id -> verse mapping (values look like verses).
        values = [v for v in samples.values()
                  if isinstance(v, Mapping) or _is_verse(v)]
        if values and not _is_verse(samples):
            return label, values
        return label, [samples]
    if isinstance(samples, (list, tuple)):
        return "", list(samples)
    return "", [samples]


def _sample_key(verse: Any, position: int) -> tuple[str, bool]:
    """(key, key_is_a_real_id).  Label/positional keys are weaker: they
    may pair positionally with a real id from the other model."""
    verse_id = _clean(_get(verse, "id"))
    if verse_id:
        return verse_id, True
    label = _label(verse)
    if label:
        return label, False
    return f"#{position + 1}", False


def compare_model_samples(samples_a: Any, samples_b: Any, *,
                          label_a: str = "A", label_b: str = "B",
                          source_texts: Any = None) -> dict:
    """Side-by-side mechanical comparison of two models' sample outputs.

    Samples are aligned by verse ``id`` (else ``chapter.number`` label,
    else position).  ``source_texts`` may be a list aligned with the rows
    or a ``{key: source}`` dict; otherwise each verse's own
    ``source_text``/``devanagari`` is used.  The recommended winner needs
    a mean margin of at least 2 points, else the result is an honest
    ``"tie"`` -- small mechanical differences do not prove better meanings.
    """
    wrapped_a, list_a = _sample_list(samples_a)
    wrapped_b, list_b = _sample_list(samples_b)
    label_a = wrapped_a or label_a or "A"
    label_b = wrapped_b or label_b or "B"

    def indexed(samples: list[Any]):
        keys: list[str] = []
        strong: list[bool] = []
        by_key: dict[str, Any] = {}
        for position, verse in enumerate(samples):
            key, is_id = _sample_key(verse, position)
            strong.append(is_id)
            base, suffix = key, 2
            while key in by_key:
                key = f"{base}#{suffix}"
                suffix += 1
            keys.append(key)
            by_key[key] = verse
        return keys, strong, by_key

    keys_a, strong_a, by_a = indexed(list_a)
    keys_b, strong_b, by_b = indexed(list_b)
    # Positional fallback: a sample without a real id (label/positional
    # key) pairs with the other model's id at the same position.  Two
    # different real ids never pair -- they are different verses.
    if len(list_a) == len(list_b):
        for pos, (key_a, key_b) in enumerate(zip(keys_a, keys_b)):
            if key_a == key_b:
                continue
            if not strong_a[pos] and strong_b[pos] and key_b not in by_a:
                by_a[key_b] = by_a.pop(key_a)
                keys_a[pos] = key_b
            elif not strong_b[pos] and strong_a[pos] and key_a not in by_b:
                by_b[key_a] = by_b.pop(key_b)
                keys_b[pos] = key_a
    ordered_keys = list(keys_a) + [k for k in keys_b if k not in by_a]

    rows: list[dict] = []
    for position, key in enumerate(ordered_keys):
        verse_a, verse_b = by_a.get(key), by_b.get(key)
        source = ""
        if isinstance(source_texts, Mapping):
            source = _clean(source_texts.get(key))
        elif isinstance(source_texts, (list, tuple)) \
                and position < len(source_texts):
            source = _clean(source_texts[position])
        if not source:
            for verse in (verse_a, verse_b):
                source = _clean(_get(verse, "source_text")) \
                    or _clean(_get(verse, "devanagari"))
                if source:
                    break
        score_a = score_verse_output(verse_a, source) if verse_a is not None \
            else None
        score_b = score_verse_output(verse_b, source) if verse_b is not None \
            else None
        total_a = score_a["total"] if score_a else None
        total_b = score_b["total"] if score_b else None
        if total_a is None or total_b is None:
            winner = "A" if total_b is None and total_a is not None else \
                "B" if total_a is None and total_b is not None else "tie"
            delta = None
        else:
            delta = round(total_a - total_b, 2)
            winner = "A" if delta > 0 else "B" if delta < 0 else "tie"
        rows.append({
            "key": key,
            "label": _label(verse_a or verse_b) or key,
            "source_text": source,
            "a": score_a, "b": score_b,
            "total_a": total_a, "total_b": total_b,
            "delta": delta, "winner": winner,
        })

    def totals(side: str) -> dict:
        scores = [row[side] for row in rows if row[side] is not None]
        count = len(scores)
        mean = (lambda values: round(sum(values) / len(values), 2)
                if values else 0.0)
        return {
            "count": count,
            "mean_total": mean([s["total"] for s in scores]),
            "min_total": min((s["total"] for s in scores), default=0.0),
            "max_total": max((s["total"] for s in scores), default=0.0),
            "mean_breakdown": {
                part: mean([s["breakdown"][part] for s in scores])
                for part in ("completeness", "script", "length",
                             "placeholder")},
            "complete_count": sum(1 for s in scores
                                  if not s["missing_fields"]),
            "placeholder_count": sum(1 for s in scores
                                     if s["placeholder_fields"]),
            "wins": sum(1 for row in rows
                        if row["winner"] == side.upper()),
        }

    totals_a, totals_b = totals("a"), totals("b")
    ties = sum(1 for row in rows if row["winner"] == "tie")
    margin = round(totals_a["mean_total"] - totals_b["mean_total"], 2)
    if not rows or (not totals_a["count"] and not totals_b["count"]):
        recommended = None
    elif abs(margin) < 2.0:
        recommended = "tie"
    else:
        recommended = "A" if margin > 0 else "B"
    return {
        "label_a": label_a, "label_b": label_b,
        "rows": rows,
        "totals": {"a": totals_a, "b": totals_b, "ties": ties,
                   "row_count": len(rows)},
        "mean_margin_a_minus_b": margin,
        "recommended_winner": recommended,
        "recommended_label": (label_a if recommended == "A" else
                              label_b if recommended == "B" else
                              "tie" if recommended == "tie" else None),
        "note": ("Heuristic only (completeness/script/length/placeholder); "
                 "it cannot judge whether meanings are correct. "
                 "A mean margin under 2 points is reported as a tie."),
    }


# ---------------------------------------------------------------------------
# 5. Translation memory + glossary overrides
# ---------------------------------------------------------------------------

_TM_VERSION = 1


def _tm_key(source: Any) -> str:
    text = _clean(source).casefold()
    return text.strip("।॥.,;:!?\"'“”‘’()[]{}<>|/\\-–—")


def _empty_tm() -> dict:
    return {"version": _TM_VERSION, "entries": []}


def _tm_entries(tm: Any) -> list[dict]:
    """Live entry list for a TM dict / list / TranslationMemory."""
    if tm is None:
        return []
    if isinstance(tm, TranslationMemory):
        return tm._data["entries"]
    if isinstance(tm, list):
        return tm
    if isinstance(tm, Mapping):
        entries = tm.get("entries")
        if isinstance(entries, list):
            return entries
        # Plain {source: target} mapping, read-only view as entries.
        return [{"source": str(k), "target": str(v), "kind": "general"}
                for k, v in tm.items() if k != "version"]
    raise ValueError("translation memory must be a dict, list or "
                     "TranslationMemory")


class TranslationMemory:
    """Thin wrapper over the plain-dict TM format used by ``tm_*``.

    Serialised form: ``{"version": 1, "entries": [{"source", "target",
    "kind", "count"}, ...]}``.
    """

    def __init__(self, data: Any = None):
        self._data = tm_import(data) if data is not None else _empty_tm()

    def add(self, source: str, target: str,
            kind: str = "pratipadartha") -> dict:
        return tm_add(self, source, target, kind)

    def lookup(self, source: str, kind: str | None = None) -> dict | None:
        return tm_lookup(self, source, kind)

    def to_dict(self) -> dict:
        return json.loads(tm_export(self))

    def export_json(self) -> str:
        return tm_export(self)

    to_json = export_json

    @classmethod
    def from_json(cls, data: Any) -> "TranslationMemory":
        return cls(tm_import(data))

    import_json = from_json

    def __len__(self) -> int:
        return len(self._data["entries"])

    def __iter__(self):
        return iter([dict(e) for e in self._data["entries"]])


def tm_add(tm: Any, source: str, target: str,
           kind: str = "pratipadartha") -> dict:
    """Add/update one TM entry in place; returns the stored entry copy.

    Dedupe is by normalised ``(source, kind)``: re-adding updates the
    target and increments ``count`` instead of duplicating the entry.
    ``tm`` may be a TM dict (``{"version", "entries"}``), a bare entry
    list, or a :class:`TranslationMemory`.
    """
    if tm is None:
        raise ValueError("tm_add needs an existing translation memory "
                         "(dict, list or TranslationMemory)")
    source_text, target_text = _clean(source), _clean(target)
    if not source_text or not target_text:
        raise ValueError("translation memory source and target must be "
                         "non-empty")
    kind_text = _clean(kind).casefold() or "general"
    entries = _tm_entries(tm)
    if isinstance(tm, Mapping) and "entries" not in tm:
        raise ValueError("tm_add needs a TM dict with an 'entries' list "
                         "(see tm_import), not a plain source->target map")
    key = _tm_key(source_text)
    for entry in entries:
        if _tm_key(_get(entry, "source")) == key \
                and _clean(_get(entry, "kind")).casefold() == kind_text:
            entry["source"] = source_text
            entry["target"] = target_text
            entry["kind"] = kind_text
            entry["count"] = int(entry.get("count") or 1) + 1
            return dict(entry)
    entry = {"source": source_text, "target": target_text,
             "kind": kind_text, "count": 1}
    entries.append(entry)
    return dict(entry)


def tm_lookup(tm: Any, source: str, kind: str | None = None) -> dict | None:
    """Exact (normalised) TM lookup; returns an entry copy or ``None``.

    Normalisation is NFC + whitespace collapsing + surrounding
    punctuation stripped + casefold -- no fuzzy/stem matching, so a hit
    is safe to reuse verbatim.  ``kind=None`` matches any kind.
    """
    key = _tm_key(source)
    if not key:
        return None
    kind_text = _clean(kind).casefold() if kind else None
    for entry in _tm_entries(tm):
        if _tm_key(_get(entry, "source")) != key:
            continue
        if kind_text and _clean(_get(entry, "kind")).casefold() != kind_text:
            continue
        result = {"source": _clean(_get(entry, "source")),
                  "target": _clean(_get(entry, "target")),
                  "kind": _clean(_get(entry, "kind")) or "general",
                  "count": int(_get(entry, "count", 1) or 1)}
        return result
    return None


def tm_export(tm: Any) -> str:
    """Serialise a TM to a JSON string (Telugu/Devanagari kept readable)."""
    entries = []
    for entry in _tm_entries(tm):
        source, target = _clean(_get(entry, "source")), \
            _clean(_get(entry, "target"))
        if source and target:
            entries.append({
                "source": source, "target": target,
                "kind": _clean(_get(entry, "kind")) or "general",
                "count": int(_get(entry, "count", 1) or 1)})
    entries.sort(key=lambda e: (e["kind"], e["source"].casefold()))
    return json.dumps({"version": _TM_VERSION, "entries": entries},
                      ensure_ascii=False, indent=2, sort_keys=True)


def tm_import(data: Any) -> dict:
    """Parse TM JSON text / dict / entry list / {source: target} map.

    Always returns a fresh plain TM dict; malformed entries are skipped,
    duplicates collapse through :func:`tm_add` semantics.
    """
    if data is None or data == "":
        return _empty_tm()
    if isinstance(data, TranslationMemory):
        data = data.to_dict()
    if isinstance(data, (str, bytes)):
        data = json.loads(data)
    tm = _empty_tm()
    if isinstance(data, Mapping) and isinstance(data.get("entries"), list):
        raw_entries = data["entries"]
    elif isinstance(data, Mapping):
        raw_entries = [{"source": k, "target": v, "kind": "general"}
                       for k, v in data.items() if k != "version"]
    elif isinstance(data, (list, tuple)):
        raw_entries = list(data)
    else:
        raise ValueError("cannot import translation memory from "
                         f"{type(data).__name__}")
    for entry in raw_entries:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            source, target = entry[0], entry[1]
            kind = entry[2] if len(entry) > 2 else "general"
        else:
            source = _get(entry, "source") or _get(entry, "word") \
                or _get(entry, "term")
            target = _get(entry, "target") or _get(entry, "meaning") \
                or _get(entry, "gloss")
            kind = _get(entry, "kind") or "general"
        if _clean(source) and _clean(target):
            stored = tm_add(tm, str(source), str(target), str(kind))
            count = _get(entry, "count", None) \
                if not isinstance(entry, (list, tuple)) else None
            if count:
                for item in tm["entries"]:
                    if item["source"] == stored["source"] \
                            and item["kind"] == stored["kind"]:
                        item["count"] = max(int(count), item["count"])
    return tm


def _override_map(overrides: Any) -> dict[str, str]:
    """Exact term->replacement map from dict / pairs / entry list / TM."""
    result: dict[str, str] = {}
    if not overrides:
        return result
    if isinstance(overrides, (TranslationMemory,)) \
            or (isinstance(overrides, Mapping)
                and isinstance(overrides.get("entries"), list)):
        for entry in _tm_entries(overrides):
            if _clean(_get(entry, "source")):
                result[_clean(_get(entry, "source"))] = \
                    _clean(_get(entry, "target"))
        return result
    if isinstance(overrides, Mapping):
        return {_clean(k): _clean(v) for k, v in overrides.items()
                if _clean(k)}
    for item in overrides or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            result[_clean(item[0])] = _clean(item[1])
        else:
            term = _get(item, "term") or _get(item, "word") \
                or _get(item, "source")
            replacement = _get(item, "replacement") or _get(item, "meaning") \
                or _get(item, "gloss") or _get(item, "target")
            if _clean(term):
                result[_clean(term)] = _clean(replacement)
    return result


def _apply_overrides_text(text: str, overrides: dict[str, str]) -> str:
    # Longest term first so a longer exact term wins over its prefix.
    # Boundaries reject matches inside a longer word/compound: the
    # neighbouring character must not be a letter or combining mark.
    for term in sorted(overrides, key=len, reverse=True):
        if not term:
            continue
        pattern = re.compile(
            r"(?<![\w\u0900-\u097f\u0c00-\u0c7f])" + re.escape(term)
            + r"(?![\w\u0900-\u097f\u0c00-\u0c7f])")
        text = pattern.sub(lambda _m, rep=overrides[term]: rep, text)
    return text


def apply_glossary_overrides(text: Any, overrides: Any) -> Any:
    """Apply exact term replacements to text, hints, a list, or a dict.

    ``overrides`` is a ``{term: replacement}`` map (or entry list / TM).
    Only whole-term occurrences are replaced -- a term inside a longer
    compound word is left alone.  Works on a hint string such as
    ``"धर्मः ≈ ధర్మము"`` (either side may be overridden), a list of hint
    lines, or a glossary dict (keys and values).  Input type is preserved
    (tuple becomes list); empty overrides return the input unchanged.
    """
    mapping = _override_map(overrides)
    if not mapping or text is None:
        return text
    if isinstance(text, Mapping):
        return {_apply_overrides_text(str(k), mapping):
                _apply_overrides_text(str(v), mapping)
                for k, v in text.items()}
    if isinstance(text, (list, tuple)):
        return [apply_glossary_overrides(item, mapping) for item in text]
    return _apply_overrides_text(str(text), mapping)


# Hint lines are just text; the alias documents intent at call sites.
apply_glossary_overrides_to_hints = apply_glossary_overrides


def merge_glossary_overrides(base: Any, overrides: Any) -> dict:
    """Glossary dict with override terms replacing/adding entries."""
    merged = {_clean(k): _clean(v) for k, v in _override_map(base).items()}
    merged.update(_override_map(overrides))
    return merged


def _approved_ids(review_overrides: Any, approved_ids: Any) -> set[str]:
    approved = {str(v) for v in (approved_ids or [])}
    overrides = review_overrides
    if isinstance(overrides, Mapping) \
            and isinstance(overrides.get("review_overrides"), Mapping):
        overrides = overrides["review_overrides"]
    if isinstance(overrides, Mapping):
        for verse_id, edit in overrides.items():
            if isinstance(edit, Mapping) and (
                    edit.get("reviewed") or edit.get("approved")):
                approved.add(str(verse_id))
            elif edit is True:
                approved.add(str(verse_id))
    return approved


def extract_approved_pratipadartha(chapters: Any, verses: Any = None, *,
                                   review_overrides: Any = None,
                                   approved_ids: Any = None) -> list[dict]:
    """Pratipadartha entries from human-approved verses only.

    A verse counts as approved when it carries ``reviewed``/``approved``
    true, its id is in ``approved_ids``, or ``review_overrides`` (the
    ``{verse_id: {"reviewed": bool, ...}}`` review file shape, optionally
    wrapped as ``{"review_overrides": {...}}``) marks it reviewed.  An
    override's own ``pratipadartha`` replaces the verse's.  Unapproved
    verses contribute nothing -- reuse must not launder draft meanings.
    Entries are deduplicated by ``(word, meaning)`` with all verse refs.
    """
    approved = _approved_ids(review_overrides, approved_ids)
    overrides = review_overrides
    if isinstance(overrides, Mapping) \
            and isinstance(overrides.get("review_overrides"), Mapping):
        overrides = overrides["review_overrides"]
    entries: dict[tuple[str, str], dict] = {}
    for _chapter, verse in _iter_book(chapters, verses):
        verse_id = str(_get(verse, "id") or "")
        edit = overrides.get(verse_id) if isinstance(overrides, Mapping) \
            else None
        is_approved = verse_id in approved or bool(
            _get(verse, "reviewed", False) or _get(verse, "approved", False))
        if not is_approved:
            continue
        raw = None
        if isinstance(edit, Mapping) and edit.get("pratipadartha"):
            raw = edit["pratipadartha"]
        else:
            raw = _get(verse, "pratipadartha", [])
        for word, meaning in _pratipadartha_pairs(raw):
            if _has_placeholder(meaning):
                continue
            key = (word.casefold(), meaning.casefold())
            entry = entries.get(key)
            if entry is None:
                entry = entries[key] = {
                    "source": word, "target": meaning,
                    "word": word, "meaning": meaning,
                    "kind": "pratipadartha", "count": 0,
                    "verse_ids": [], "labels": []}
            entry["count"] += 1
            if verse_id and verse_id not in entry["verse_ids"]:
                entry["verse_ids"].append(verse_id)
            label = _label(verse)
            if label and label not in entry["labels"]:
                entry["labels"].append(label)
    return sorted(entries.values(),
                  key=lambda e: (e["word"].casefold(), e["meaning"].casefold()))


def approved_pratipadartha_to_tm(chapters: Any, verses: Any = None, *,
                                 tm: Any = None,
                                 review_overrides: Any = None,
                                 approved_ids: Any = None) -> Any:
    """Add approved pratipadartha entries to a TM (new dict if omitted)."""
    if tm is None:
        tm = _empty_tm()
    for entry in extract_approved_pratipadartha(
            chapters, verses, review_overrides=review_overrides,
            approved_ids=approved_ids):
        tm_add(tm, entry["source"], entry["target"], "pratipadartha")
    return tm


# ---------------------------------------------------------------------------
# 8. Index / bibliography / footnotes / multi-volume
# ---------------------------------------------------------------------------

_INDEX_FIELDS = ("devanagari", "telugu", "pratipadartha", "tatparyam",
                 "summary", "bhavam", "source_text", "translation", "note")


def _verse_field_text(verse: Any, field: str) -> str:
    if field == "pratipadartha":
        return "; ".join(f"{w} = {m}" for w, m in
                         _pratipadartha_pairs(_get(verse, "pratipadartha", [])))
    if field == "summary":
        return _clean(_get(verse, "summary")) or _clean(_get(verse, "vivaranam"))
    return _clean(_get(verse, field))


def _glossary_terms(glossary: Any) -> list[tuple[str, str]]:
    """(term, meaning) pairs from dict / build_glossary list / TM."""
    terms: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(term: Any, meaning: Any) -> None:
        term_text, meaning_text = _clean(term), _clean(meaning)
        key = (term_text.casefold(), meaning_text.casefold())
        if term_text and key not in seen:
            seen.add(key)
            terms.append((term_text, meaning_text))

    if glossary is None:
        return terms
    if isinstance(glossary, TranslationMemory) or (
            isinstance(glossary, Mapping)
            and isinstance(glossary.get("entries"), list)):
        for entry in _tm_entries(glossary):
            add(_get(entry, "source"), _get(entry, "target"))
    elif isinstance(glossary, Mapping):
        for term, meaning in glossary.items():
            add(term, meaning)
    else:
        for item in glossary or []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                add(item[0], item[1])
            elif isinstance(item, str):
                add(item, "")
            else:
                add(_get(item, "term") or _get(item, "word")
                    or _get(item, "source"),
                    _get(item, "meaning") or _get(item, "gloss")
                    or _get(item, "target"))
    return terms


def build_index(chapters: Any, glossary: Any = None, verses: Any = None, *,
                max_refs_per_term: int | None = None) -> dict:
    """Back-of-book index: term -> verse references.

    Terms come from ``glossary`` (dict, ``build_glossary`` list, or TM);
    without a glossary they are the pratipadartha words themselves.  A
    verse is referenced when the term occurs (NFC, case-insensitive
    substring, so inflected forms match) in any verse field; each ref
    lists the fields it matched in.  Terms with no occurrence are kept
    with empty ``refs`` so callers can see glossary/index drift.
    """
    pairs = _iter_book(chapters, verses)
    terms = _glossary_terms(glossary)
    if not terms:
        collected: dict[str, str] = {}
        for _chapter, verse in pairs:
            for word, meaning in _pratipadartha_pairs(
                    _get(verse, "pratipadartha", [])):
                collected.setdefault(word, meaning)
        terms = sorted(collected.items(), key=lambda kv: kv[0].casefold())

    # Pre-normalise field text once per verse.
    verse_texts = []
    for _chapter, verse in pairs:
        verse_texts.append((verse, {
            field: unicodedata.normalize(
                "NFC", _verse_field_text(verse, field)).casefold()
            for field in _INDEX_FIELDS}))

    entries = []
    total_refs = 0
    for term, meaning in terms:
        needle = unicodedata.normalize("NFC", term).casefold()
        refs = []
        for verse, texts in verse_texts:
            matched = [field for field in _INDEX_FIELDS
                       if needle and needle in texts[field]]
            if not matched:
                continue
            chapter_index = _get(verse, "chapter_index", None)
            refs.append({
                "verse_id": str(_get(verse, "id") or ""),
                "chapter_index": chapter_index,
                "number": _clean(_get(verse, "number")),
                "label": _label(verse),
                "fields": matched,
            })
            if max_refs_per_term and len(refs) >= max_refs_per_term:
                break
        total_refs += len(refs)
        entries.append({"term": term, "meaning": meaning, "refs": refs,
                        "ref_count": len(refs),
                        "labels": [r["label"] for r in refs]})
    entries.sort(key=lambda e: e["term"].casefold())
    return {"entries": entries, "term_count": len(entries),
            "ref_count": total_refs,
            "terms_with_refs": sum(1 for e in entries if e["refs"])}


def _sentence(part: str) -> str:
    part = _clean(part)
    return part if not part or part.endswith((".", "!", "?", "।")) \
        else part + "."


def bibliography_entries(source_note: Any = "", title: str = "",
                         author: str = "", **extra: Any) -> list[dict]:
    """Formatted bibliography entries from source metadata.

    Accepts either keyword metadata (``title``, ``author``,
    ``source_note``, plus optional ``year``, ``publisher``, ``place``,
    ``edition``, ``translator``, ``editor``, ``isbn``, ``url``,
    ``language``) or a list/dict of such records / plain strings as the
    first argument.  Nothing is invented: missing parts are omitted, and
    a source note that merely repeats the title is not duplicated.
    """
    records: list[dict] = []
    if isinstance(source_note, (list, tuple)):
        for item in source_note:
            if isinstance(item, Mapping):
                records.append(dict(item))
            elif _clean(item):
                records.append({"source_note": str(item)})
    elif isinstance(source_note, Mapping):
        records.append(dict(source_note))
    else:
        records.append({"source_note": source_note, "title": title,
                        "author": author, **extra})
    if title or author or extra:
        # Keywords supplement a single dict record.
        if len(records) == 1 and isinstance(source_note, Mapping):
            for key, value in (("title", title), ("author", author),
                               *extra.items()):
                if value and not records[0].get(key):
                    records[0][key] = value

    entries = []
    for position, record in enumerate(records, 1):
        fields = {key: _clean(record.get(key)) for key in
                  ("title", "author", "source_note", "year", "publisher",
                   "place", "edition", "translator", "editor", "isbn",
                   "url", "language")}
        if not any(fields.values()):
            continue
        parts: list[str] = []
        if fields["author"]:
            parts.append(_sentence(fields["author"]))
        if fields["title"]:
            parts.append(_sentence(fields["title"]))
        if fields["edition"]:
            parts.append(_sentence(fields["edition"]))
        if fields["translator"]:
            parts.append(_sentence(f"Translated by {fields['translator']}"))
        if fields["editor"]:
            parts.append(_sentence(f"Edited by {fields['editor']}"))
        imprint = ", ".join(p for p in (fields["place"],
                                        fields["publisher"],
                                        fields["year"]) if p)
        if imprint:
            parts.append(_sentence(imprint))
        elif fields["year"]:
            parts.append(_sentence(fields["year"]))
        if fields["isbn"]:
            parts.append(_sentence(f"ISBN {fields['isbn']}"))
        if fields["url"]:
            parts.append(fields["url"])
        note = fields["source_note"]
        if note and note.casefold() not in " ".join(parts).casefold():
            parts.append(_sentence(note))
        entries.append({"id": f"bib{position}",
                        "formatted": " ".join(parts),
                        "text": " ".join(parts), **fields})
    return entries


def footnotes_from_notes(notes: Any) -> list[dict]:
    """Numbered footnotes from notes in any common shape.

    Accepts a list of strings / ``{text|note, verse_id, label,
    chapter_index}`` dicts, a ``{verse_id: text-or-list}`` mapping, or a
    chapters/verses book shape (each verse's ``note`` becomes a footnote
    for that verse).  Empty notes are skipped; exact duplicates for the
    same verse collapse, the same text on different verses does not.
    """
    raw: list[dict] = []
    if notes is None:
        raw = []
    elif isinstance(notes, Mapping) and not _is_verse(notes) \
            and "chapters" not in notes and "verses" not in notes \
            and "chapter" not in notes:
        for verse_id, value in notes.items():
            values = value if isinstance(value, (list, tuple)) else [value]
            for item in values:
                if isinstance(item, Mapping):
                    raw.append({"verse_id": str(verse_id), **dict(item)})
                else:
                    raw.append({"verse_id": str(verse_id), "text": item})
    elif isinstance(notes, (list, tuple)) and notes and all(
            isinstance(n, (str, Mapping)) and not _is_verse(n)
            and not _is_chapter(n)
            and not (isinstance(n, (list, tuple))) for n in notes):
        for item in notes:
            raw.append(dict(item) if isinstance(item, Mapping)
                       else {"text": item})
    else:
        # Book shape: verse notes.
        for _chapter, verse in _iter_book(notes):
            if _clean(_get(verse, "note")):
                raw.append({"text": _get(verse, "note"),
                            "verse_id": str(_get(verse, "id") or ""),
                            "chapter_index": _get(verse, "chapter_index", None),
                            "number": _clean(_get(verse, "number")),
                            "label": _label(verse)})

    footnotes: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        text = _clean(item.get("text") or item.get("note")
                      or item.get("footnote"))
        if not text:
            continue
        verse_id = str(item.get("verse_id") or item.get("id") or "")
        key = (verse_id, text.casefold())
        if key in seen:
            continue
        seen.add(key)
        number = len(footnotes) + 1
        footnotes.append({
            "number": number,
            "marker": f"[{number}]",
            "text": text,
            "formatted": f"{number}. {text}",
            "verse_id": verse_id,
            "chapter_index": item.get("chapter_index"),
            "label": _clean(item.get("label")),
        })
    return footnotes


def multi_volume_split(chapters: Any, max_chapters_per_volume: int | None = None,
                       volumes: int | None = None,
                       verses: Any = None) -> list[dict]:
    """Split chapters into volumes with chapter ranges.

    Give ``max_chapters_per_volume`` (greedy chunks) or ``volumes``
    (balanced split, earlier volumes take the remainder); default is one
    volume.  Each volume lists its chapter indexes/titles and verse
    count when verses are known.
    """
    chapter_rows = _chapter_list(chapters, verses)
    if not chapter_rows:
        return []
    for name, value in (("max_chapters_per_volume", max_chapters_per_volume),
                        ("volumes", volumes)):
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, int) or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    if max_chapters_per_volume:
        sizes = []
        remaining = len(chapter_rows)
        while remaining > 0:
            take = min(max_chapters_per_volume, remaining)
            sizes.append(take)
            remaining -= take
    elif volumes:
        count = min(volumes, len(chapter_rows))
        base, remainder = divmod(len(chapter_rows), count)
        sizes = [base + (1 if i < remainder else 0) for i in range(count)]
    else:
        sizes = [len(chapter_rows)]

    result = []
    start = 0
    for volume_number, size in enumerate(sizes, 1):
        group = chapter_rows[start:start + size]
        start += size
        first, last = group[0]["index"], group[-1]["index"]
        result.append({
            "volume": volume_number,
            "label": (f"Volume {volume_number} (Chapter {first})"
                      if first == last else
                      f"Volume {volume_number} (Chapters {first}-{last})"),
            "chapter_start": first,
            "chapter_end": last,
            "chapter_indexes": [c["index"] for c in group],
            "chapters": group,
            "chapter_count": len(group),
            "verse_count": sum(c["verse_count"] for c in group),
        })
    return result


# ---------------------------------------------------------------------------
# 9. Incremental processing
# ---------------------------------------------------------------------------


def _parse_range(value: Any) -> tuple[int, int] | None:
    """Inclusive (lo, hi) from int / (lo, hi) / [lo, hi] / {start, end}."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("range values must be integers")
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, Mapping):
        lo = value.get("start", value.get("from", value.get("min")))
        hi = value.get("end", value.get("to", value.get("max", lo)))
        if lo is None:
            return None
        lo, hi = int(lo), int(hi)
    elif isinstance(value, (list, tuple)) and len(value) == 2 \
            and all(isinstance(v, int) and not isinstance(v, bool)
                    for v in value):
        lo, hi = value
    else:
        return None
    if lo > hi:
        raise ValueError(f"range start {lo} is after end {hi}")
    return (lo, hi)


def _parse_pages(new_pages: Any) -> set[int] | None:
    """Page set from int (one page), list of pages, (lo, hi), or dict."""
    if new_pages is None:
        return None
    if isinstance(new_pages, Mapping):
        if isinstance(new_pages.get("pages"), (list, tuple, set)):
            return {int(p) for p in new_pages["pages"]}
        parsed = _parse_range(new_pages)
        return set(range(parsed[0], parsed[1] + 1)) if parsed else None
    if isinstance(new_pages, (list, tuple, set)):
        # A 2-int tuple is a range; a list is an explicit page list.
        if isinstance(new_pages, tuple):
            parsed = _parse_range(new_pages)
            if parsed:
                return set(range(parsed[0], parsed[1] + 1))
        return {int(p) for p in new_pages}
    parsed = _parse_range(new_pages)
    return {parsed[0]} if parsed else None


def _verse_complete(verse: Any) -> bool:
    status = _clean(_get(verse, "status")).casefold()
    if status in {"failed", "pending", "unreadable"}:
        return False
    if _is_prose(verse):
        return bool(_clean(_get(verse, "translation"))
                    or _clean(_get(verse, "telugu")))
    has_fields = bool(_clean(_get(verse, "tatparyam"))
                      and _clean(_get(verse, "bhavam")))
    return has_fields or status == "done"


def _unit(verse: Any, action: str, reason: str) -> dict:
    return {
        "kind": "verse",
        "verse_id": str(_get(verse, "id") or ""),
        "id": str(_get(verse, "id") or ""),
        "chapter_index": _get(verse, "chapter_index", None),
        "number": _clean(_get(verse, "number")),
        "label": _label(verse),
        "source_page": _get(verse, "source_page", None),
        "status": _clean(_get(verse, "status")) or "pending",
        "action": action,
        "reason": reason,
    }


def plan_incremental(existing_chapters: Any, new_pages: Any = None,
                     chapter_range: Any = None, verse_range: Any = None,
                     verses: Any = None, *, force: bool = False) -> dict:
    """Which units to process vs reuse for an incremental run.

    Scope selectors (combine as AND when several are given):

    * ``new_pages``: a page number, list of pages, ``(lo, hi)`` tuple, or
      ``{"start": lo, "end": hi}`` -- verses whose ``source_page`` is in
      the set.  Pages/chapters in scope with no existing verse are
      reported as ``missing_pages``/``missing_chapters`` and as process
      units, since they still need segmentation/OCR.
    * ``chapter_range``: int, ``(lo, hi)``, or ``{"start", "end"}``.
    * ``verse_range``: ``(lo, hi)`` verse numbers (within the selected
      chapter when ``chapter_range`` names one chapter, else
      ``global_index``), ``{"chapter": c, "start": lo, "end": hi}``, or a
      list of labels like ``["1.5", "1.6"]``.

    With no selector, every incomplete verse is processed.  A complete
    verse inside the scope is *reused* (checkpoint semantics) unless
    ``force=True``; verses outside the scope are always reused.
    """
    pairs = _iter_book(existing_chapters, verses)
    pages = _parse_pages(new_pages)
    chapters_scope = _parse_range(chapter_range)

    verse_labels: set[str] | None = None
    verse_numbers: tuple[int, int] | None = None
    verse_chapter: int | None = None
    if isinstance(verse_range, (list, tuple)) and verse_range and all(
            isinstance(v, str) for v in verse_range):
        verse_labels = {_clean(v) for v in verse_range}
    elif isinstance(verse_range, Mapping):
        if verse_range.get("chapter") is not None:
            verse_chapter = int(verse_range["chapter"])
        verse_numbers = _parse_range(verse_range)
    elif verse_range is not None:
        verse_numbers = _parse_range(verse_range)
        if verse_numbers is None:
            raise ValueError("verse_range must be (start, end), "
                             "{chapter, start, end}, or a list of labels")
    if verse_chapter is None and chapters_scope \
            and chapters_scope[0] == chapters_scope[1]:
        verse_chapter = chapters_scope[0]

    def in_scope(verse: Any) -> tuple[bool, str]:
        if pages is not None:
            page = _get(verse, "source_page", None)
            if page is None:
                return False, "source page unknown"
            if int(page) not in pages:
                return False, "outside new pages"
        chapter_index = _get(verse, "chapter_index", None)
        if chapters_scope is not None:
            if chapter_index is None or not (
                    chapters_scope[0] <= int(chapter_index)
                    <= chapters_scope[1]):
                return False, "outside chapter range"
        if verse_labels is not None and _label(verse) not in verse_labels:
            return False, "outside verse range"
        if verse_numbers is not None:
            if verse_chapter is not None:
                if chapter_index is None \
                        or int(chapter_index) != verse_chapter:
                    return False, "outside verse range chapter"
                try:
                    number = int(re.sub(r"\D", "", _clean(
                        _get(verse, "number"))) or -1)
                except ValueError:
                    number = -1
            else:
                number = _get(verse, "global_index", None)
                number = int(number) if number is not None else -1
            if not (verse_numbers[0] <= number <= verse_numbers[1]):
                return False, "outside verse range"
        return True, "in scope"

    has_scope = any(v is not None for v in
                    (pages, chapters_scope, verse_labels, verse_numbers))
    process: list[dict] = []
    reuse: list[dict] = []
    for _chapter, verse in pairs:
        scoped, why = in_scope(verse) if has_scope else (True, "no scope")
        complete = _verse_complete(verse)
        if not scoped:
            reuse.append(_unit(verse, "reuse", why))
        elif complete and not force:
            reuse.append(_unit(verse, "reuse", "already complete"))
        elif complete and force:
            process.append(_unit(verse, "process", "forced reprocess"))
        else:
            process.append(_unit(verse, "process",
                                 "incomplete" if has_scope
                                 else "incomplete, no scope given"))

    existing_chapter_indexes = {
        int(_get(v, "chapter_index")) for _c, v in pairs
        if _get(v, "chapter_index", None) is not None}
    existing_chapter_indexes.update(
        c["index"] for c in _chapter_list(existing_chapters, verses)
        if isinstance(c["index"], int))
    missing_chapters: list[int] = []
    if chapters_scope is not None:
        missing_chapters = [c for c in range(chapters_scope[0],
                                             chapters_scope[1] + 1)
                            if c not in existing_chapter_indexes]
        for chapter_index in missing_chapters:
            process.append({
                "kind": "chapter", "verse_id": "", "id": "",
                "chapter_index": chapter_index, "number": "",
                "label": str(chapter_index), "source_page": None,
                "status": "missing", "action": "process",
                "reason": "chapter not in existing book"})
    existing_pages = {int(_get(v, "source_page")) for _c, v in pairs
                      if _get(v, "source_page", None) is not None}
    missing_pages: list[int] = []
    if pages is not None:
        missing_pages = sorted(p for p in pages if p not in existing_pages)
        for page in missing_pages:
            process.append({
                "kind": "page", "verse_id": "", "id": "",
                "chapter_index": None, "number": "", "label": f"page {page}",
                "source_page": page, "status": "missing",
                "action": "process",
                "reason": "page not in existing book"})

    return {
        "process": process,
        "reuse": reuse,
        "process_ids": [u["verse_id"] for u in process if u["verse_id"]],
        "reuse_ids": [u["verse_id"] for u in reuse if u["verse_id"]],
        "chapters_to_process": sorted({
            u["chapter_index"] for u in process
            if u["chapter_index"] is not None}),
        "missing_chapters": missing_chapters,
        "missing_pages": missing_pages,
        "counts": {"process": len(process), "reuse": len(reuse),
                   "total_existing": len(pairs)},
        "scope": {
            "new_pages": sorted(pages) if pages is not None else None,
            "chapter_range": list(chapters_scope) if chapters_scope else None,
            "verse_range": (sorted(verse_labels) if verse_labels else
                            list(verse_numbers) if verse_numbers else None),
            "verse_chapter": verse_chapter,
            "force": bool(force),
        },
    }


def select_verse_range(chapters: Any, chapter: Any, start: Any = None,
                       end: Any = None, verses: Any = None) -> list[dict]:
    """Plain-dict verses of one chapter between verse numbers, inclusive.

    ``start``/``end`` may be ints, numeric strings, or labels (``"1.5"``);
    omitted bounds are open.  Verses whose printed number is not numeric
    fall back to their 1-based position within the chapter.
    """
    def bound(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        text = _clean(value)
        if "." in text:
            text = text.rsplit(".", 1)[-1]
        digits = re.sub(r"\D", "", text)
        if not digits:
            raise ValueError(f"verse bound {value!r} is not a number")
        return int(digits)

    lo, hi = bound(start), bound(end)
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"verse range start {lo} is after end {hi}")
    try:
        chapter_index: Any = int(chapter)
    except (TypeError, ValueError):
        chapter_index = chapter

    selected: list[dict] = []
    position = 0
    for chapter_obj, verse in _iter_book(chapters, verses):
        verse_chapter = _get(verse, "chapter_index", None)
        if verse_chapter is None and chapter_obj is not None:
            verse_chapter = _get(chapter_obj, "index", None)
        if verse_chapter != chapter_index \
                and str(verse_chapter) != str(chapter_index):
            continue
        position += 1
        digits = re.sub(r"\D", "", _clean(_get(verse, "number")))
        number = int(digits) if digits else position
        if lo is not None and number < lo:
            continue
        if hi is not None and number > hi:
            continue
        selected.append(_verse_plain(verse))
    return selected


# ---------------------------------------------------------------------------
# 10. Print / export
# ---------------------------------------------------------------------------

PAGE_SIZES_MM = {
    "A4": (210.0, 297.0),
    "A5": (148.0, 210.0),
    "LETTER": (215.9, 279.4),
}


def _as_bool(value: Any, name: str, errors: list[str]) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().casefold() in {
            "true", "yes", "1", "on"}:
        return True
    if isinstance(value, str) and value.strip().casefold() in {
            "false", "no", "0", "off", ""}:
        return False
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    errors.append(f"{name} must be a boolean")
    return False


def _as_number(value: Any, name: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or value is None:
        errors.append(f"{name} must be a number")
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        errors.append(f"{name} must be a number")
        return None


def print_options(options: Any = None, **kwargs: Any) -> dict:
    """Validate/normalise print options; never raises for bad user input.

    Options: ``page_size`` (``A4``/``A5``/``Letter``, default A4),
    ``orientation`` (portrait/landscape), ``margins_mm`` (number or
    ``{top, bottom, left, right}``; ``inner``/``outer`` map to
    left/right; default 15), ``bleed_mm`` (0-10, default 0) and
    ``grayscale`` (bool, default False).  Returns ``{valid, errors,
    warnings, options}`` where ``options`` carries the normalised values
    plus page dimensions and the resulting text area.
    """
    raw: dict[str, Any] = {}
    if isinstance(options, Mapping):
        raw.update(options)
    elif options is not None:
        raw["page_size"] = options
    raw.update(kwargs)
    errors: list[str] = []
    warnings: list[str] = []

    page_size_raw = _clean(raw.get("page_size") or raw.get("size")
                           or "A4").upper()
    page_size = "LETTER" if page_size_raw == "LETTER" else page_size_raw
    if page_size not in PAGE_SIZES_MM:
        errors.append(f"page_size must be one of A4, A5, Letter "
                      f"(got {page_size_raw!r})")
        width = height = None
    else:
        width, height = PAGE_SIZES_MM[page_size]

    orientation = _clean(raw.get("orientation") or "portrait").casefold()
    if orientation not in {"portrait", "landscape"}:
        errors.append("orientation must be portrait or landscape")
        orientation = "portrait"
    if width is not None and orientation == "landscape":
        width, height = height, width

    margins_raw = raw.get("margins_mm", raw.get("margins",
                                                raw.get("margin_mm", 15)))
    margins = {"top": 15.0, "bottom": 15.0, "left": 15.0, "right": 15.0}
    if isinstance(margins_raw, Mapping):
        for side in margins:
            value = margins_raw.get(side)
            if value is None and side == "left":
                value = margins_raw.get("inner")
            if value is None and side == "right":
                value = margins_raw.get("outer")
            if value is not None:
                number = _as_number(value, f"margins_mm.{side}", errors)
                if number is not None:
                    margins[side] = number
    else:
        number = _as_number(margins_raw, "margins_mm", errors)
        if number is not None:
            margins = {side: number for side in margins}
    for side, value in margins.items():
        if value < 0:
            errors.append(f"margins_mm.{side} must not be negative")
        elif value < 5:
            warnings.append(f"margins_mm.{side} under 5 mm may clip "
                            "on home printers")

    bleed = _as_number(raw.get("bleed_mm", raw.get("bleed", 0)),
                       "bleed_mm", errors)
    bleed = 0.0 if bleed is None else bleed
    if bleed < 0 or bleed > 10:
        errors.append("bleed_mm must be between 0 and 10")
    elif 0 < bleed < 3:
        warnings.append("bleed under 3 mm is below most print shops' "
                        "requirement")

    grayscale = _as_bool(raw.get("grayscale", raw.get("greyscale", False)),
                         "grayscale", errors)

    text_width = text_height = None
    if width is not None:
        text_width = round(width - margins["left"] - margins["right"], 2)
        text_height = round(height - margins["top"] - margins["bottom"], 2)
        if text_width < 50:
            errors.append("left+right margins leave under 50 mm text width")
        if text_height < 50:
            errors.append("top+bottom margins leave under 50 mm text height")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "options": {
            "page_size": "Letter" if page_size == "LETTER" else page_size,
            "orientation": orientation,
            "width_mm": width,
            "height_mm": height,
            "margins_mm": margins,
            "bleed_mm": bleed,
            "grayscale": grayscale,
            "text_width_mm": text_width,
            "text_height_mm": text_height,
        },
    }


validate_print_options = print_options


def pdf_metadata(title: str = "", author: str = "", subject: str = "",
                 keywords: Any = None, **extra: Any) -> dict:
    """Clean PDF metadata dict (plus a ``/Title``-style ``pdf_info`` map).

    Keywords accept a list or comma/semicolon string and are deduplicated
    case-insensitively.  Optional ``language``, ``creator``, ``producer``
    pass through cleaned; nothing (least of all an author) is invented.
    """
    if isinstance(title, Mapping):
        record = dict(title)
        title = record.get("title", "")
        author = author or record.get("author", "")
        subject = subject or record.get("subject", "")
        keywords = keywords if keywords is not None \
            else record.get("keywords")
        for key, value in record.items():
            extra.setdefault(key, value)

    keyword_list: list[str] = []
    seen: set[str] = set()
    raw_keywords = (re.split(r"[,;]+", keywords)
                    if isinstance(keywords, str)
                    else list(keywords or []))
    for keyword in raw_keywords:
        text = _clean(keyword)
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            keyword_list.append(text)

    metadata = {
        "title": _clean(title),
        "author": _clean(author),
        "subject": _clean(subject),
        "keywords": keyword_list,
        "keywords_string": ", ".join(keyword_list),
        "language": _clean(extra.get("language")),
        "creator": _clean(extra.get("creator")),
        "producer": _clean(extra.get("producer")),
    }
    metadata["pdf_info"] = {
        key: value for key, value in (
            ("/Title", metadata["title"]),
            ("/Author", metadata["author"]),
            ("/Subject", metadata["subject"]),
            ("/Keywords", metadata["keywords_string"]),
            ("/Creator", metadata["creator"]),
            ("/Producer", metadata["producer"]),
        ) if value}
    return metadata


def _toc_bookmark_entries(value: Any) -> list[dict]:
    entries: list[dict] = []
    if value is None:
        return entries
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(item, Mapping):
                entries.append({"bookmark": str(key), **dict(item)})
            else:
                entries.append({"bookmark": str(key), "title": str(item)})
        return entries
    for item in value or []:
        if isinstance(item, Mapping):
            entries.append(dict(item))
        elif isinstance(item, (list, tuple)):
            entries.append({"title": str(item[0]) if item else "",
                            "bookmark": str(item[1]) if len(item) > 1 else ""})
        else:
            entries.append({"title": str(item), "bookmark": str(item)})
    return entries


def accessibility_check(chapters: Any, toc: Any = None,
                        bookmarks: Any = None, verses: Any = None,
                        images: Any = None) -> dict:
    """Headings/bookmarks/TOC/image-alt-text accessibility report.

    ``toc``/``bookmarks`` accept lists of strings, ``{title, bookmark}``
    dicts, ``(title, bookmark)`` pairs, or a ``{bookmark: title/page}``
    mapping (the pipeline's ``toc_pages`` shape); a single dict with
    ``toc``/``bookmarks`` keys may be passed as ``toc``.  When they are
    not provided that is a warning, not a pass.  An image counts as
    described when it has explicit alt text (``alt_text`` /
    ``image_alt_text``) or at least a caption (``image_caption``);
    caption-only images are listed separately.
    """
    if isinstance(toc, Mapping) and ("toc" in toc or "bookmarks" in toc):
        bookmarks = bookmarks if bookmarks is not None \
            else toc.get("bookmarks")
        toc = toc.get("toc")
    chapter_rows = _chapter_list(chapters, verses)
    pairs = _iter_book(chapters, verses)
    issues: list[dict] = []

    def issue(severity: str, code: str, message: str, **where: Any) -> None:
        issues.append({"severity": severity, "code": code,
                       "message": message, **where})

    # Headings.
    missing_headings = []
    seen_titles: dict[str, Any] = {}
    duplicate_headings = []
    for chapter in chapter_rows:
        if not chapter["title"]:
            missing_headings.append(chapter["index"])
            issue("error", "missing_heading",
                  f"Chapter {chapter['index']} has no title/heading",
                  chapter_index=chapter["index"])
        elif chapter["title"].casefold() in seen_titles:
            duplicate_headings.append(chapter["index"])
            issue("warning", "duplicate_heading",
                  f"Chapter {chapter['index']} repeats heading "
                  f"{chapter['title']!r}",
                  chapter_index=chapter["index"])
        else:
            seen_titles[chapter["title"].casefold()] = chapter["index"]
    if not chapter_rows:
        issue("error", "no_chapters", "Book has no chapters/headings")

    def coverage(entries: list[dict], kind: str) -> dict:
        if not entries:
            issue("warning", f"{kind}_not_provided",
                  f"No {kind} information provided to check")
            return {"provided": False, "count": 0, "missing_chapters": []}
        haystacks = []
        for entry in entries:
            haystacks.append(" ".join(_clean(entry.get(key)) for key in
                                      ("title", "bookmark", "name", "label",
                                       "href")).casefold())
        missing = []
        for chapter in chapter_rows:
            bookmark = f"chap_{chapter['index']}"
            title = chapter["title"].casefold()
            if not any(bookmark in text or (title and title in text)
                       for text in haystacks):
                missing.append(chapter["index"])
                issue("error", f"chapter_missing_from_{kind}",
                      f"Chapter {chapter['index']} is missing from {kind}",
                      chapter_index=chapter["index"])
        return {"provided": True, "count": len(entries),
                "missing_chapters": missing}

    toc_report = coverage(_toc_bookmark_entries(toc), "toc")
    bookmark_report = coverage(_toc_bookmark_entries(bookmarks), "bookmarks")

    # Images: from verses plus any explicit image list.
    image_rows: list[dict] = []
    for _chapter, verse in pairs:
        if _clean(_get(verse, "image_path")):
            image_rows.append({
                "verse_id": str(_get(verse, "id") or ""),
                "label": _label(verse),
                "path": _clean(_get(verse, "image_path")),
                "alt_text": _clean(_get(verse, "alt_text"))
                or _clean(_get(verse, "image_alt_text")),
                "caption": _clean(_get(verse, "image_caption")),
            })
    for item in images or []:
        if isinstance(item, Mapping):
            image_rows.append({
                "verse_id": str(item.get("verse_id") or ""),
                "label": _clean(item.get("label")),
                "path": _clean(item.get("path") or item.get("image_path")),
                "alt_text": _clean(item.get("alt_text")
                                   or item.get("image_alt_text")),
                "caption": _clean(item.get("caption")
                                  or item.get("image_caption")),
            })
        elif _clean(item):
            image_rows.append({"verse_id": "", "label": "",
                               "path": _clean(item),
                               "alt_text": "", "caption": ""})
    missing_alt = [row for row in image_rows
                   if not row["alt_text"] and not row["caption"]]
    caption_only = [row for row in image_rows
                    if not row["alt_text"] and row["caption"]]
    for row in missing_alt:
        issue("error", "image_missing_alt_text",
              f"Image {row['path'] or row['label']} has no alt text "
              "or caption", verse_id=row["verse_id"], label=row["label"])
    for row in caption_only:
        issue("warning", "image_caption_only",
              f"Image {row['path'] or row['label']} has a caption but "
              "no explicit alt text",
              verse_id=row["verse_id"], label=row["label"])

    errors = [i for i in issues if i["severity"] == "error"]
    warnings = [i for i in issues if i["severity"] == "warning"]
    score = max(0, 100 - 15 * len(errors) - 5 * len(warnings))
    return {
        "passed": not errors,
        "ok": not errors,
        "score": score,
        "issues": issues,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "checks": {
            "headings": {
                "chapter_count": len(chapter_rows),
                "missing_chapters": missing_headings,
                "duplicate_chapters": duplicate_headings,
            },
            "toc": toc_report,
            "bookmarks": bookmark_report,
            "images": {
                "total": len(image_rows),
                "with_alt_text": sum(1 for r in image_rows if r["alt_text"]),
                "caption_only": caption_only,
                "missing_alt_text": missing_alt,
            },
        },
        "note": ("Structural check only (headings, TOC/bookmarks, image "
                 "descriptions); it is not a full PDF/UA audit."),
    }
