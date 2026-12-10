"""Pure book-analysis helpers: proofreading, Sanskrit views, exports.

Everything here is deterministic, offline and side-effect free: no file
I/O, no network, no LLM.  Functions accept the shapes the rest of the
tool already has -- ``Verse`` objects, checkpoint dicts, or plain
strings/lists -- and return plain JSON-serialisable dicts/lists/strings
so the web layer can render them without further conversion.

Honesty rules (matching the rest of the project):

* Telugu spelling is checked *only* when the caller passes a
  dictionary; without one no spelling issue is ever invented.
* The sandhi view uses pratipadartha entries when they are given.
  Otherwise it is a plain token split and is labelled as a heuristic,
  never as a verified sandhi analysis.
* Metre output is an akshara count plus a count-based hint, labelled
  as such; it does not claim to identify a metre definitively.
* The entity index contains speakers found on the verses plus
  entities the caller supplies (or that a verse explicitly carries).
  No named-entity recognition is invented.
"""
from __future__ import annotations

import copy
import difflib
import html
import re
import unicodedata
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "EXPORT_PROFILES",
    "IMAGE_STYLE_TERMS",
    "MAX_IMAGE_PROMPT_CHARS",
    "analyze_metre",
    "analyze_sanskrit",
    "analyze_sanskrit_verse",
    "check_image_prompt_consistency",
    "count_aksharas",
    "detect_image_styles",
    "export_parallel",
    "export_profiles",
    "get_export_profile",
    "interlinear_rows",
    "interlinear_to_html",
    "interlinear_to_markdown",
    "normalize_front_back_matter",
    "parallel_rows",
    "parallel_to_html",
    "parallel_to_markdown",
    "proofread_telugu",
    "proofread_telugu_text",
    "sandhi_split_view",
    "speaker_entity_index",
    "split_aksharas",
    "syllable_weights",
    "validate_image_prompt",
    "validate_isbn",
]

# ---------------------------------------------------------------------------
# Generic verse access (objects or checkpoint dicts)
# ---------------------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = "") -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


def _text(value: Any) -> str:
    return "" if value is None else unicodedata.normalize("NFC", str(value))


def _verse_label(verse: Any) -> str:
    chapter = _get(verse, "chapter_index", "")
    number = _get(verse, "number", "")
    if chapter not in ("", None) and number not in ("", None):
        return f"{chapter}.{number}"
    return str(number or _get(verse, "id", "") or "")


def _verse_id(verse: Any) -> str:
    return str(_get(verse, "id", "") or "")


def _as_verse_list(verses: Any) -> list[Any]:
    """Accept a verse, a list of verses, or a {chapters, verses} dict."""
    if verses is None:
        return []
    if isinstance(verses, Mapping):
        if "verses" in verses and not _get(verses, "devanagari"):
            return list(verses.get("verses") or [])
        return [verses]
    if isinstance(verses, (list, tuple)):
        result: list[Any] = []
        for item in verses:
            # Grouped (chapter, [verse, ...]) pairs, as elsewhere.
            if (isinstance(item, (list, tuple)) and len(item) == 2
                    and isinstance(item[1], (list, tuple))):
                result.extend(item[1])
            else:
                result.append(item)
        return result
    return [verses]


def _pratipadartha_entries(raw: Any) -> list[dict[str, str]]:
    """Normalise pratipadartha to ``[{word, meaning}, ...]``.

    Accepts WordMeaning objects, dicts (word/meaning and aliases),
    ``(word, meaning)`` pairs, or ``"word = meaning"`` strings.
    """
    entries: list[dict[str, str]] = []
    if not raw:
        return entries
    if isinstance(raw, Mapping):
        raw = [{"word": k, "meaning": v} for k, v in raw.items()]
    if isinstance(raw, str):
        raw = [part for part in re.split(r"[;\n]+", raw) if part.strip()]
    for item in raw or []:
        if isinstance(item, Mapping):
            word = next((item.get(k) for k in
                         ("word", "word_telugu", "pada", "shabda", "term")
                         if item.get(k)), "")
            meaning = next((item.get(k) for k in
                            ("meaning", "meaning_telugu", "artha", "gloss",
                             "definition") if item.get(k)), "")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            word, meaning = item[0], item[1]
        elif isinstance(item, str):
            parts = re.split(r"\s*(?:=|—|–|:|-)\s*", item.strip(), maxsplit=1)
            word = parts[0]
            meaning = parts[1] if len(parts) > 1 else ""
        else:  # WordMeaning-like object
            word = _get(item, "word")
            meaning = _get(item, "meaning")
        word, meaning = _text(word).strip(), _text(meaning).strip()
        if word or meaning:
            entries.append({"word": word, "meaning": meaning})
    return entries


# ---------------------------------------------------------------------------
# Telugu proofreading
# ---------------------------------------------------------------------------

_TERMINAL_PUNCT = ".!?।॥…"
_CLOSERS = "\"'”’»)]}\u201d"
_TOKEN_RE = re.compile(r"\S+")
_EDGE_PUNCT = ".,!?;:।॥…\"'“”‘’()[]{}<>«»-—–/\\|*_=+~`@#$%^&"


def _script_of(char: str) -> str | None:
    code = ord(char)
    if 0x0C00 <= code <= 0x0C7F:
        return "telugu"
    if 0x0900 <= code <= 0x097F:
        return "devanagari"
    if char.isascii() and char.isalpha() or 0x00C0 <= code <= 0x024F:
        return "latin"
    return None


def _word_core(token: str) -> str:
    return token.strip(_EDGE_PUNCT)


def _dictionary_words(dictionary: Any) -> set[str] | None:
    """Known-correct words, or None when no dictionary was passed.

    A mapping's keys are the known words (values are ignored); a plain
    string is split on whitespace/commas.
    """
    if dictionary is None:
        return None
    if isinstance(dictionary, str):
        words = re.split(r"[\s,;]+", dictionary)
    elif isinstance(dictionary, Mapping):
        words = list(dictionary.keys())
    else:
        words = list(dictionary)
    return {_text(w).strip() for w in words if _text(w).strip()}


def _issue(kind: str, message: str, start: int, end: int, text: str,
           severity: str = "warning", **extra: Any) -> dict[str, Any]:
    issue = {
        "kind": kind,
        "type": kind,
        "severity": severity,
        "message": message,
        "start": start,
        "end": end,
        "excerpt": text[start:end],
    }
    issue.update(extra)
    return issue


def proofread_telugu_text(text: Any, dictionary: Any = None, *,
                          field: str = "text", verse_id: str = "",
                          label: str = "") -> dict[str, Any]:
    """Proofread one Telugu text and return a report dict.

    Checks: repeated consecutive words, punctuation spacing (space
    before punctuation / missing space after it), mixed script (a
    token mixing scripts, or a Latin word inside Telugu text), double
    spaces, and missing terminal punctuation on paragraphs of three
    or more words (so headings are not flagged).  Spelling issues
    with suggestions appear only when ``dictionary`` is passed.

    The report is ``{ok, issue_count, counts, issues, dictionary_used,
    field, verse_id, label}``; issue offsets index into the
    NFC-normalised text.
    """
    text = _text(text)
    known = _dictionary_words(dictionary)
    issues: list[dict[str, Any]] = []

    def add(kind: str, message: str, start: int, end: int,
            severity: str = "warning", **extra: Any) -> None:
        issues.append(_issue(kind, message, start, end, text,
                             severity, field=field, verse_id=verse_id,
                             label=label, **extra))

    # Double spaces (runs of spaces/tabs inside a line).
    for match in re.finditer(r"[ \t]{2,}", text):
        add("double_space", "Double space", match.start(), match.end(),
            severity="info", suggestion=" ")

    # Punctuation spacing.
    for match in re.finditer(r"[ \t]+([.,!?;:।॥%])", text):
        add("punctuation_spacing",
            f"Space before '{match.group(1)}'",
            match.start(), match.end(), suggestion=match.group(1))
    for match in re.finditer(r"([.,!?;:])(?=[^\s\d.,!?;:।॥%\"'”’)\]}])",
                             text):
        # Leave abbreviations/initials ("e.g.", "A. Rao") alone: a
        # single Latin letter before the full stop is not a sentence.
        if match.group(1) == "." and match.start() > 0:
            before = text[match.start() - 1]
            prev = text[match.start() - 2] if match.start() > 1 else " "
            if before.isascii() and before.isalpha() and not prev.isalpha():
                continue
        add("punctuation_spacing",
            f"Missing space after '{match.group(1)}'",
            match.start(), match.end() + 1,
            suggestion=f"{match.group(1)} ")

    tokens = [(m.group(0), m.start(), m.end())
              for m in _TOKEN_RE.finditer(text)]
    has_telugu = any(_script_of(c) == "telugu" for c in text)

    previous_core = ""
    previous_end = 0
    for token, start, end in tokens:
        core = _word_core(token)
        if not core:
            continue
        # Repeated consecutive word (ignoring edge punctuation/case).
        if core.casefold() == previous_core.casefold() and previous_core:
            add("repeated_word", f"Repeated word '{core}'",
                start, end, word=core)
        previous_core, previous_end = core, end

        scripts = {s for s in (_script_of(c) for c in core) if s}
        if len(scripts) > 1:
            add("mixed_script",
                f"Word '{core}' mixes scripts: {', '.join(sorted(scripts))}",
                start, end, word=core, scripts=sorted(scripts))
        elif scripts == {"latin"} and has_telugu and len(core) >= 2 \
                and core.isalpha():
            add("mixed_script",
                f"Latin-script word '{core}' inside Telugu text",
                start, end, severity="info", word=core,
                scripts=["latin", "telugu"])

        # Spelling: only with a caller-supplied dictionary, and only
        # for Telugu words (names/numbers/Latin are never guessed at).
        if known is not None and scripts == {"telugu"} \
                and core not in known:
            suggestions = difflib.get_close_matches(
                core, sorted(known), n=3, cutoff=0.6)
            add("spelling", f"'{core}' is not in the dictionary",
                start, end, word=core, suggestions=suggestions,
                suggestion=suggestions[0] if suggestions else "")

    # Missing terminal punctuation, per paragraph.
    offset = 0
    for paragraph in re.split(r"\n\s*\n", text):
        start = text.find(paragraph, offset) if paragraph else offset
        offset = start + len(paragraph)
        stripped = paragraph.strip()
        if len(stripped.split()) < 3:
            continue
        tail = stripped.rstrip(_CLOSERS)
        if tail and tail[-1] not in _TERMINAL_PUNCT:
            para_start = start + (len(paragraph)
                                  - len(paragraph.lstrip()))
            add("missing_terminal_punctuation",
                "Paragraph does not end with terminal punctuation",
                para_start, para_start + len(stripped))

    issues.sort(key=lambda i: (i["start"], i["kind"]))
    counts = dict(Counter(i["kind"] for i in issues))
    return {
        "ok": not issues,
        "issue_count": len(issues),
        "counts": counts,
        "issues": issues,
        "dictionary_used": known is not None,
        "field": field,
        "verse_id": verse_id,
        "label": label,
    }


_PROOFREAD_FIELDS = ("tatparyam", "summary", "bhavam", "translation")


def proofread_telugu(source: Any, dictionary: Any = None, *,
                     fields: Sequence[str] = _PROOFREAD_FIELDS
                     ) -> dict[str, Any]:
    """Proofread a Telugu string, or the Telugu fields of verses.

    For verses, ``fields`` defaults to tatparyam/summary (vivaranam)/
    bhavam/translation; the Devanagari and Telugu-lipi verse lines are
    excluded by default because verse repetition and danda endings are
    not prose errors.  Exact duplicate field texts on one verse (prose
    mirrors) are checked once.  Returns the same report shape as
    :func:`proofread_telugu_text`, aggregated, plus ``verse_count``
    and ``fields_checked``.
    """
    if isinstance(source, str) or source is None:
        report = proofread_telugu_text(source or "", dictionary)
        report.update({"verse_count": 0, "fields_checked": ["text"]})
        return report
    verses = _as_verse_list(source)
    all_issues: list[dict[str, Any]] = []
    fields_checked: list[str] = []
    for verse in verses:
        seen_texts: set[str] = set()
        for field_name in fields:
            value = _text(_get(verse, field_name)).strip()
            if not value or value in seen_texts:
                continue
            seen_texts.add(value)
            if field_name not in fields_checked:
                fields_checked.append(field_name)
            report = proofread_telugu_text(
                value, dictionary, field=field_name,
                verse_id=_verse_id(verse), label=_verse_label(verse))
            all_issues.extend(report["issues"])
    return {
        "ok": not all_issues,
        "issue_count": len(all_issues),
        "counts": dict(Counter(i["kind"] for i in all_issues)),
        "issues": all_issues,
        "dictionary_used": dictionary is not None,
        "verse_count": len(verses),
        "fields_checked": fields_checked,
    }


# ---------------------------------------------------------------------------
# Sanskrit analysis: aksharas, metre, sandhi view, speaker/entity index
# ---------------------------------------------------------------------------

_VIRAMAS = {"\u094d", "\u0c4d"}  # Devanagari / Telugu virama
_JOINERS = {"\u200d", "\u200c"}  # ZWJ / ZWNJ stay with their akshara


def split_aksharas(text: Any) -> list[str]:
    """Split Devanagari/Telugu text into aksharas (syllable units).

    A consonant cluster joined by viramas is one akshara, vowel signs
    and anusvara/visarga stay attached, and independent vowels stand
    alone.  Spaces, dandas, digits and other punctuation are dropped.
    Other scripts fall back to one akshara per letter cluster.
    """
    text = _text(text)
    aksharas: list[str] = []
    current = ""
    join_next = False
    for char in text:
        category = unicodedata.category(char)
        if char in _JOINERS:
            current += char
            join_next = char == "\u200d"
            continue
        if category.startswith("M") or char in _VIRAMAS:
            if current:
                current += char
            join_next = char in _VIRAMAS
            continue
        if not (category.startswith("L") or category == "Nd"):
            if current:
                aksharas.append(current)
                current = ""
            join_next = False
            continue
        if current and not join_next:
            aksharas.append(current)
            current = char
        else:
            current += char
        join_next = False
    if current:
        aksharas.append(current)
    # Pure digit runs are verse numbers, not syllables.
    return [a for a in aksharas if not a.isdigit()]


def count_aksharas(text: Any) -> int:
    """Number of aksharas in Devanagari or Telugu text."""
    return len(split_aksharas(text))


_LONG_VOWEL_SIGNS = set("ाीूॄेैोौ" "ాీూౄేైోౌ")
_LONG_VOWELS = set("आईऊॠएऐओऔ" "ఆఈఊౠఏఐఓఔ")
_HEAVY_MARKS = set("ंःँ" "ంఃఁ")  # anusvara / visarga / candrabindu


def syllable_weights(text: Any) -> list[str]:
    """Laghu/guru weights (``L``/``G``, final ``X`` anceps) per akshara.

    Heuristic prosody: guru for a long vowel, anusvara/visarga, or a
    syllable before a conjunct; the last akshara is anceps (``X``).
    """
    aksharas = split_aksharas(text)
    weights: list[str] = []
    for index, akshara in enumerate(aksharas):
        if index == len(aksharas) - 1:
            weights.append("X")
            continue
        next_akshara = aksharas[index + 1]
        heavy = (
            any(c in _LONG_VOWEL_SIGNS or c in _HEAVY_MARKS
                for c in akshara)
            or (akshara and akshara[0] in _LONG_VOWELS)
            # A syllable before a conjunct is guru.
            or (bool(_VIRAMAS.intersection(next_akshara))
                and not next_akshara.endswith(tuple(_VIRAMAS)))
        )
        weights.append("G" if heavy else "L")
    return weights


_METRE_HINTS = {
    (8, 8, 8, 8): "anuṣṭubh-like (four 8-akshara pādas)",
    (8,): "8-akshara pāda (anuṣṭubh pāda length)",
    (11, 11, 11, 11): "triṣṭubh-like (four 11-akshara pādas)",
    (12, 12, 12, 12): "jagatī-like (four 12-akshara pādas)",
    (14, 14, 14, 14): "śakvarī-like (four 14-akshara pādas)",
    (15, 15, 15, 15): "atiśakvarī-like (four 15-akshara pādas)",
    (19, 19, 19, 19): "śārdūlavikrīḍita length (19-akshara pādas)",
    (21, 21, 21, 21): "sragdharā length (21-akshara pādas)",
}


def analyze_metre(text: Any) -> dict[str, Any]:
    """Akshara/metre counts for Devanagari or Telugu verse text.

    Pādas are split on line breaks and dandas; trailing verse numbers
    are ignored.  ``metre_hint`` is a count-based hint only.
    """
    text = _text(text)
    raw_padas = [p.strip(" \t।॥0123456789०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯.-")
                 for p in re.split(r"[।॥\n]+", text)]
    padas = []
    for pada in raw_padas:
        aksharas = split_aksharas(pada)
        if not aksharas:
            continue
        weights = syllable_weights(pada)
        padas.append({
            "text": pada,
            "aksharas": aksharas,
            "akshara_count": len(aksharas),
            "weights": weights,
            "pattern": "".join(weights),
        })
    counts = [p["akshara_count"] for p in padas]
    hint = _METRE_HINTS.get(tuple(counts), "")
    if not hint and counts and len(set(counts)) == 1 and len(counts) > 1:
        hint = f"uniform {counts[0]}-akshara pādas"
    return {
        "padas": padas,
        "pada_counts": counts,
        "pada_count": len(padas),
        "total_aksharas": sum(counts),
        "metre_hint": hint,
        "heuristic": True,
        "note": "Akshara counts with a count-based metre hint only; "
                "not a definitive metre identification.",
    }


def sandhi_split_view(source: Any, pratipadartha: Any = None) -> dict[str, Any]:
    """Sandhi-split view of a verse or a Devanagari/Telugu string.

    When pratipadartha entries are given (or present on the verse)
    they are the split, labelled ``source="pratipadartha"``.  Without
    them the fallback is a whitespace/avagraha token split, labelled
    ``source="token_heuristic"`` with ``heuristic=True`` -- it does
    not undo sandhi inside a token.
    """
    if isinstance(source, str) or source is None:
        original, telugu = _text(source or ""), ""
        entries = _pratipadartha_entries(pratipadartha)
        verse_id = label = ""
    else:
        original = _text(_get(source, "devanagari")
                         or _get(source, "source_text"))
        telugu = _text(_get(source, "telugu"))
        entries = _pratipadartha_entries(
            pratipadartha if pratipadartha is not None
            else _get(source, "pratipadartha", []))
        verse_id, label = _verse_id(source), _verse_label(source)

    if entries:
        tokens = [{"word": e["word"], "meaning": e["meaning"],
                   "position": i + 1} for i, e in enumerate(entries)]
        return {
            "verse_id": verse_id, "label": label,
            "original": original, "telugu": telugu,
            "source": "pratipadartha", "heuristic": False,
            "label_text": "Split from pratipadartha entries",
            "tokens": tokens,
            "split_text": " + ".join(t["word"] for t in tokens),
            "token_count": len(tokens),
        }

    base = original or telugu
    words: list[str] = []
    for token in re.split(r"[\s।॥]+", base):
        token = token.strip(".,;:!?()[]{}0123456789०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯")
        if not token:
            continue
        # Avagraha marks an elided initial vowel: show the boundary.
        words.extend(p for p in re.split(r"(?<=[ऽఽ])", token) if p)
    tokens = [{"word": w, "meaning": "", "position": i + 1}
              for i, w in enumerate(words)]
    return {
        "verse_id": verse_id, "label": label,
        "original": original, "telugu": telugu,
        "source": "token_heuristic", "heuristic": True,
        "label_text": "Heuristic token split only — not a verified "
                      "sandhi analysis",
        "tokens": tokens,
        "split_text": " + ".join(words),
        "token_count": len(tokens),
    }


def _entity_specs(entities: Any) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if not entities:
        return specs
    if isinstance(entities, Mapping):
        items = [{"name": k, "aliases": v} for k, v in entities.items()]
    else:
        items = list(entities)
    for item in items:
        if isinstance(item, Mapping):
            name = _text(item.get("name") or item.get("entity")).strip()
            aliases = item.get("aliases") or []
        else:
            name, aliases = _text(item).strip(), []
        if isinstance(aliases, str):
            aliases = [aliases]
        aliases = [_text(a).strip() for a in aliases if _text(a).strip()]
        if name:
            specs.append({"name": name, "aliases": aliases})
    return specs


def speaker_entity_index(verses: Any, entities: Any = None
                         ) -> dict[str, Any]:
    """Index speakers (from verse speaker fields) and named entities.

    Entities come from the ``entities`` argument (names, or a
    ``{name: [aliases]}`` mapping) and/or explicit ``entities`` /
    ``named_entities`` lists carried on a verse; matches are plain
    substring searches over Devanagari, Telugu lipi and pratipadartha
    words.  Nothing is inferred beyond that.
    """
    verse_list = _as_verse_list(verses)
    speakers: list[dict[str, Any]] = []

    def find_speaker(dev: str, tel: str) -> dict[str, Any] | None:
        for speaker in speakers:
            if (dev and speaker["name_devanagari"] == dev) or \
                    (tel and speaker["name_telugu"] == tel):
                return speaker
        return None

    specs = _entity_specs(entities)
    entity_rows: dict[str, dict[str, Any]] = {
        s["name"]: {"name": s["name"], "aliases": s["aliases"],
                    "count": 0, "verse_count": 0,
                    "verse_ids": [], "labels": []}
        for s in specs
    }

    for verse in verse_list:
        verse_id, label = _verse_id(verse), _verse_label(verse)
        dev = _text(_get(verse, "speaker_devanagari")
                    or _get(verse, "speaker")).strip(" :।")
        tel = _text(_get(verse, "speaker_telugu")).strip(" :।")
        if dev or tel:
            speaker = find_speaker(dev, tel)
            if speaker is None:
                speaker = {"name_devanagari": dev, "name_telugu": tel,
                           "name": tel or dev, "count": 0,
                           "verse_ids": [], "labels": []}
                speakers.append(speaker)
            speaker["name_devanagari"] = speaker["name_devanagari"] or dev
            speaker["name_telugu"] = speaker["name_telugu"] or tel
            speaker["name"] = speaker["name_telugu"] or \
                speaker["name_devanagari"]
            speaker["count"] += 1
            speaker["verse_ids"].append(verse_id)
            speaker["labels"].append(label)

        carried = _get(verse, "entities", None) or \
            _get(verse, "named_entities", None)
        for spec in _entity_specs(carried):
            entity_rows.setdefault(
                spec["name"],
                {"name": spec["name"], "aliases": spec["aliases"],
                 "count": 0, "verse_count": 0,
                 "verse_ids": [], "labels": []})
            row = entity_rows[spec["name"]]
            row["count"] += 1
            row["verse_count"] += 1
            row["verse_ids"].append(verse_id)
            row["labels"].append(label)

        if specs:
            haystack = " ".join([
                _text(_get(verse, "devanagari")),
                _text(_get(verse, "telugu")),
                " ".join(e["word"] for e in _pratipadartha_entries(
                    _get(verse, "pratipadartha", []))),
            ]).casefold()
            for spec in specs:
                hits = sum(haystack.count(term.casefold())
                           for term in [spec["name"], *spec["aliases"]]
                           if term)
                if hits:
                    row = entity_rows[spec["name"]]
                    row["count"] += hits
                    row["verse_count"] += 1
                    row["verse_ids"].append(verse_id)
                    row["labels"].append(label)

    speakers.sort(key=lambda s: (-s["count"], s["name"]))
    entity_list = sorted(entity_rows.values(),
                         key=lambda e: (-e["count"], e["name"]))
    return {
        "speakers": speakers,
        "entities": entity_list,
        "total_verses": len(verse_list),
        "verses_with_speaker": sum(s["count"] for s in speakers),
    }


def analyze_sanskrit_verse(verse: Any) -> dict[str, Any]:
    """Sandhi view + metre counts (both scripts) + speaker for a verse."""
    devanagari = _text(_get(verse, "devanagari")
                       or _get(verse, "source_text"))
    telugu = _text(_get(verse, "telugu"))
    return {
        "verse_id": _verse_id(verse),
        "label": _verse_label(verse),
        "devanagari": devanagari,
        "telugu": telugu,
        "sandhi": sandhi_split_view(verse),
        "metre_devanagari": analyze_metre(devanagari),
        "metre_telugu": analyze_metre(telugu),
        "akshara_count_devanagari": count_aksharas(devanagari),
        "akshara_count_telugu": count_aksharas(telugu),
        "speaker_devanagari": _text(
            _get(verse, "speaker_devanagari")).strip(),
        "speaker_telugu": _text(_get(verse, "speaker_telugu")).strip(),
    }


def analyze_sanskrit(verses: Any, entities: Any = None) -> dict[str, Any]:
    """Per-verse Sanskrit analysis plus the speaker/entity index."""
    verse_list = _as_verse_list(verses)
    analysed = [analyze_sanskrit_verse(v) for v in verse_list]
    return {
        "verses": analysed,
        "verse_count": len(analysed),
        "index": speaker_entity_index(verse_list, entities),
        "total_aksharas_devanagari": sum(
            v["akshara_count_devanagari"] for v in analysed),
        "total_aksharas_telugu": sum(
            v["akshara_count_telugu"] for v in analysed),
    }


# ---------------------------------------------------------------------------
# Parallel / interlinear rows and HTML/Markdown export
# ---------------------------------------------------------------------------


def parallel_rows(verses: Any) -> list[dict[str, Any]]:
    """One row per verse: Devanagari, Telugu lipi, pratipadartha."""
    rows = []
    for verse in _as_verse_list(verses):
        entries = _pratipadartha_entries(_get(verse, "pratipadartha", []))
        rows.append({
            "verse_id": _verse_id(verse),
            "label": _verse_label(verse),
            "chapter_index": _get(verse, "chapter_index", None),
            "number": str(_get(verse, "number", "") or ""),
            "devanagari": _text(_get(verse, "devanagari")
                                or _get(verse, "source_text")).strip(),
            "telugu": _text(_get(verse, "telugu")
                            or _get(verse, "translation")).strip(),
            "pratipadartha": entries,
            "pratipadartha_text": "; ".join(
                f"{e['word']} = {e['meaning']}" if e["meaning"]
                else e["word"] for e in entries),
            "speaker_devanagari": _text(
                _get(verse, "speaker_devanagari")).strip(),
            "speaker_telugu": _text(_get(verse, "speaker_telugu")).strip(),
        })
    return rows


def interlinear_rows(verses: Any) -> list[dict[str, Any]]:
    """Parallel rows plus gloss cells for interlinear display.

    Cells come from pratipadartha entries when present; otherwise
    Devanagari and Telugu-lipi tokens are zipped positionally and
    labelled ``alignment="positional"`` (a display convenience, not a
    word alignment claim).
    """
    rows = []
    for row in parallel_rows(verses):
        if row["pratipadartha"]:
            cells = [{"word": e["word"], "meaning": e["meaning"],
                      "devanagari": "", "telugu": e["word"]}
                     for e in row["pratipadartha"]]
            alignment = "pratipadartha"
        else:
            dev_tokens = row["devanagari"].split()
            tel_tokens = row["telugu"].split()
            cells = []
            for i in range(max(len(dev_tokens), len(tel_tokens))):
                dev = dev_tokens[i] if i < len(dev_tokens) else ""
                tel = tel_tokens[i] if i < len(tel_tokens) else ""
                cells.append({"word": tel or dev, "meaning": "",
                              "devanagari": dev, "telugu": tel})
            alignment = "positional" if cells else "none"
        rows.append({**row, "cells": cells, "alignment": alignment})
    return rows


def _as_rows(source: Any) -> list[dict[str, Any]]:
    """Accept verses or rows already built by parallel/interlinear."""
    if isinstance(source, (list, tuple)) and source and all(
            isinstance(r, Mapping) and "pratipadartha_text" in r
            for r in source):
        return [dict(r) for r in source]
    return parallel_rows(source)


def parallel_to_html(source: Any, *, title: str = "Parallel text",
                     standalone: bool = True) -> str:
    """HTML table (Devanagari / Telugu lipi / pratipadartha), escaped."""
    rows = _as_rows(source)
    body = [
        '<table class="parallel-text">',
        "<thead><tr><th>Verse</th><th>Devanagari</th>"
        "<th>Telugu lipi</th><th>Pratipadartha</th></tr></thead>",
        "<tbody>",
    ]
    for row in rows:
        gloss = "<br>".join(
            f"<b>{html.escape(e['word'])}</b> = "
            f"{html.escape(e['meaning'])}" if e["meaning"]
            else html.escape(e["word"])
            for e in row.get("pratipadartha") or [])
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('label', '')))}</td>"
            f'<td lang="sa-Deva">{html.escape(row.get("devanagari", ""))}</td>'
            f'<td lang="te">{html.escape(row.get("telugu", ""))}</td>'
            f'<td lang="te">{gloss}</td>'
            "</tr>")
    body.extend(["</tbody>", "</table>"])
    table = "\n".join(body)
    if not standalone:
        return table
    return (
        "<!DOCTYPE html>\n"
        '<html lang="te">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n</head>\n<body>\n"
        f"<h1>{html.escape(title)}</h1>\n{table}\n</body>\n</html>\n")


def _md_cell(value: Any) -> str:
    return _text(value).replace("|", "\\|").replace("\r\n", "<br>") \
        .replace("\n", "<br>").strip()


def parallel_to_markdown(source: Any, *,
                         title: str = "Parallel text") -> str:
    """Markdown table (Devanagari / Telugu lipi / pratipadartha)."""
    rows = _as_rows(source)
    lines = []
    if title:
        lines.extend([f"# {title}", ""])
    lines.extend([
        "| Verse | Devanagari | Telugu lipi | Pratipadartha |",
        "|---|---|---|---|",
    ])
    for row in rows:
        lines.append(
            f"| {_md_cell(row.get('label', ''))} "
            f"| {_md_cell(row.get('devanagari', ''))} "
            f"| {_md_cell(row.get('telugu', ''))} "
            f"| {_md_cell(row.get('pratipadartha_text', ''))} |")
    return "\n".join(lines) + "\n"


interlinear_to_html = parallel_to_html
interlinear_to_markdown = parallel_to_markdown


def export_parallel(source: Any, format: str = "html", **kwargs: Any) -> str:
    """Dispatch to the HTML or Markdown parallel-text export."""
    fmt = str(format or "html").strip().lower()
    if fmt in ("html", "htm"):
        return parallel_to_html(source, **kwargs)
    if fmt in ("markdown", "md"):
        kwargs.pop("standalone", None)
        return parallel_to_markdown(source, **kwargs)
    raise ValueError(f"parallel export format must be html or markdown, "
                     f"got {format!r}")


# ---------------------------------------------------------------------------
# Front/back matter normalisation and ISBN validation
# ---------------------------------------------------------------------------


def validate_isbn(value: Any) -> dict[str, Any]:
    """Validate an ISBN-10 or ISBN-13 (hyphens/spaces ignored).

    Returns ``{valid, isbn, kind, error}`` where ``isbn`` is the
    normalised digit string (``X`` kept for ISBN-10).  Hyphen grouping
    is not invented, since it depends on the registration range.
    """
    raw = _text(value).strip()
    raw = re.sub(r"^ISBN(?:-1[03])?\s*:?\s*", "", raw, flags=re.I)
    compact = re.sub(r"[\s\-]+", "", raw).upper()
    result = {"valid": False, "isbn": compact, "kind": "", "error": ""}
    if not compact:
        result["error"] = "ISBN is empty"
        return result
    if len(compact) == 10:
        result["kind"] = "ISBN-10"
        if not re.fullmatch(r"\d{9}[\dX]", compact):
            result["error"] = "ISBN-10 must be 9 digits plus a digit or X"
            return result
        total = sum((10 - i) * (10 if c == "X" else int(c))
                    for i, c in enumerate(compact))
        result["valid"] = total % 11 == 0
        if not result["valid"]:
            result["error"] = "ISBN-10 check digit does not match"
        return result
    if len(compact) == 13:
        result["kind"] = "ISBN-13"
        if not compact.isdigit():
            result["error"] = "ISBN-13 must be 13 digits"
            return result
        if not compact.startswith(("978", "979")):
            result["error"] = "ISBN-13 must start with 978 or 979"
            return result
        total = sum(int(c) * (1 if i % 2 == 0 else 3)
                    for i, c in enumerate(compact))
        result["valid"] = total % 10 == 0
        if not result["valid"]:
            result["error"] = "ISBN-13 check digit does not match"
        return result
    result["error"] = "ISBN must have 10 or 13 characters"
    return result


_MATTER_META = {
    "dedication": ("front", "అంకితం (Dedication)"),
    "acknowledgements": ("front", "కృతజ్ఞతలు (Acknowledgements)"),
    "copyright": ("front", "కాపీరైట్ (Copyright)"),
    "colophon": ("back", "ముద్రణ వివరాలు (Colophon)"),
}
_MATTER_ALIASES = {
    "acknowledgments": "acknowledgements",
    "acknowledgement": "acknowledgements",
    "acknowledgment": "acknowledgements",
    "ack": "acknowledgements",
    "copyright_page": "copyright",
}
_COPYRIGHT_FIELDS = ("holder", "year", "statement", "publisher",
                     "edition", "isbn")
_COLOPHON_FIELDS = ("publisher", "printer", "place", "year",
                    "edition", "isbn", "typeset", "note")


def _clean_matter_text(value: Any) -> str:
    text = _text(value).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def _as_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in (
            "true", "yes", "on", "1"):
        return True
    if isinstance(value, str) and value.strip().lower() in (
            "false", "no", "off", "0", ""):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    raise ValueError(f"{field} must be a boolean, got {value!r}")


def normalize_front_back_matter(data: Any = None, **kwargs: Any
                                ) -> dict[str, Any]:
    """Normalise dedication/acknowledgements/copyright/colophon.

    Each section accepts a bare string (its text), a bool (toggle), or
    ``{enabled, title, text}``; flat ``<section>_text`` /
    ``show_<section>`` form fields also work.  ``copyright`` may carry
    ``holder``/``year``/``statement``/``publisher``/``edition`` and
    ``colophon`` may carry ``publisher``/``printer``/``place``/
    ``year``/``edition``/``typeset``/``note``; when no text is given
    it is composed from those fields.  ``isbn`` may sit at top level
    or inside copyright/colophon.

    A bad ISBN or year does not raise: it is reported in ``errors``
    with ``valid=False`` so an editor can show it inline.  Unknown
    keys and wrong types raise ``ValueError``.
    """
    merged: dict[str, Any] = {}
    if data is not None:
        if not isinstance(data, Mapping):
            raise ValueError(f"front/back matter must be a dict, "
                             f"got {data!r}")
        merged.update(data)
    merged.update(kwargs)
    # Round-trip: accept our own output.
    sections_in = merged.pop("sections", None)
    if sections_in is not None:
        if not isinstance(sections_in, Mapping):
            raise ValueError("front_back_matter.sections must be a dict")
        for key, value in sections_in.items():
            merged.setdefault(key, value)
    for derived in ("order", "enabled_sections", "front", "back",
                    "isbn_valid", "isbn_kind", "errors", "valid"):
        merged.pop(derived, None)
    # Round-tripped field dicts seed the fields (section dicts win).
    carried_fields = {}
    for key in ("copyright_fields", "colophon_fields"):
        value = merged.pop(key, None)
        if value is not None:
            if not isinstance(value, Mapping):
                raise ValueError(f"{key} must be a dict")
            carried_fields[key] = value

    normalised: dict[str, Any] = {}
    for key, value in merged.items():
        key = _MATTER_ALIASES.get(str(key), str(key))
        normalised[key] = value

    allowed = {"isbn"}
    for section in _MATTER_META:
        allowed |= {section, f"{section}_text", f"{section}_title",
                    f"show_{section}", f"include_{section}"}
    unknown = sorted(set(normalised) - allowed)
    if unknown:
        raise ValueError(f"unknown front/back matter keys: "
                         f"{', '.join(unknown)}")

    errors: list[dict[str, str]] = []
    copyright_fields: dict[str, Any] = {f: "" for f in _COPYRIGHT_FIELDS}
    colophon_fields: dict[str, Any] = {f: "" for f in _COLOPHON_FIELDS}
    for fields, key in ((copyright_fields, "copyright_fields"),
                        (colophon_fields, "colophon_fields")):
        for field_name, value in carried_fields.get(key, {}).items():
            if field_name in fields and value not in (None, ""):
                fields[field_name] = value
    isbn_raw = _text(normalised.get("isbn", "")).strip()

    sections: dict[str, dict[str, Any]] = {}
    for section, (position, default_title) in _MATTER_META.items():
        entry = {"enabled": False, "title": default_title, "text": "",
                 "position": position, "source": "custom"}
        raw = normalised.get(section)
        explicit_toggle = False
        extra_fields = (_COPYRIGHT_FIELDS if section == "copyright"
                        else _COLOPHON_FIELDS if section == "colophon"
                        else ())
        if isinstance(raw, Mapping):
            allowed_keys = {"enabled", "title", "text", "position",
                            "source", *extra_fields}
            bad = sorted(set(raw) - allowed_keys)
            if bad:
                raise ValueError(f"unknown {section} keys: "
                                 f"{', '.join(bad)}")
            if "enabled" in raw:
                entry["enabled"] = _as_bool(raw["enabled"],
                                            f"{section}.enabled")
                explicit_toggle = True
            if raw.get("title"):
                entry["title"] = _clean_matter_text(raw["title"]) \
                    or default_title
            entry["text"] = _clean_matter_text(raw.get("text", ""))
            target = (copyright_fields if section == "copyright"
                      else colophon_fields)
            for field_name in extra_fields:
                if raw.get(field_name) not in (None, ""):
                    target[field_name] = raw[field_name]
        elif isinstance(raw, bool):
            entry["enabled"] = raw
            explicit_toggle = True
        elif isinstance(raw, str) and raw.strip().lower() in (
                "true", "false", "yes", "no", "on", "off"):
            entry["enabled"] = _as_bool(raw, section)
            explicit_toggle = True
        elif raw is not None:
            if not isinstance(raw, str):
                raise ValueError(f"{section} must be text or a dict, "
                                 f"got {raw!r}")
            entry["text"] = _clean_matter_text(raw)
        for flat in (f"show_{section}", f"include_{section}"):
            if flat in normalised:
                entry["enabled"] = _as_bool(normalised[flat], flat)
                explicit_toggle = True
        if f"{section}_text" in normalised:
            entry["text"] = _clean_matter_text(
                normalised[f"{section}_text"])
        if normalised.get(f"{section}_title"):
            entry["title"] = _clean_matter_text(
                normalised[f"{section}_title"]) or default_title
        entry["_explicit_toggle"] = explicit_toggle
        sections[section] = entry

    # ISBN: top level wins, then copyright, then colophon.
    isbn_raw = isbn_raw or _text(copyright_fields["isbn"]).strip() \
        or _text(colophon_fields["isbn"]).strip()
    isbn_info = validate_isbn(isbn_raw) if isbn_raw else {
        "valid": False, "isbn": "", "kind": "", "error": ""}
    if isbn_raw and not isbn_info["valid"]:
        errors.append({"field": "isbn", "message": isbn_info["error"]})
    copyright_fields["isbn"] = isbn_info["isbn"]
    colophon_fields["isbn"] = isbn_info["isbn"]

    for fields, name in ((copyright_fields, "copyright"),
                         (colophon_fields, "colophon")):
        year = fields.get("year", "")
        if year not in ("", None):
            year_text = _text(year).strip()
            if re.fullmatch(r"\d{4}", year_text) and \
                    1000 <= int(year_text) <= 9999:
                fields["year"] = int(year_text)
            else:
                errors.append({"field": f"{name}.year",
                               "message": f"year must be a 4-digit year, "
                                          f"got {year!r}"})
                fields["year"] = year_text
        for key, value in list(fields.items()):
            if key not in ("year", "isbn"):
                fields[key] = _clean_matter_text(value)

    # Compose copyright / colophon text from fields when none given.
    copyright_entry = sections["copyright"]
    if not copyright_entry["text"]:
        lines = []
        holder, year = copyright_fields["holder"], copyright_fields["year"]
        if holder or year:
            lines.append("© " + " ".join(
                str(p) for p in (year, holder) if p) + ".")
        if copyright_fields["statement"]:
            lines.append(copyright_fields["statement"])
        elif holder or year:
            lines.append("All rights reserved.")
        if copyright_fields["publisher"]:
            lines.append(f"Publisher: {copyright_fields['publisher']}")
        if copyright_fields["edition"]:
            lines.append(f"Edition: {copyright_fields['edition']}")
        if isbn_info["isbn"]:
            lines.append(f"ISBN: {isbn_info['isbn']}")
        copyright_entry["text"] = "\n".join(lines)
        copyright_entry["source"] = "composed" if lines else "custom"

    colophon_entry = sections["colophon"]
    if not colophon_entry["text"]:
        labels = {"publisher": "Publisher", "printer": "Printer",
                  "place": "Place", "year": "Year",
                  "edition": "Edition", "typeset": "Typeset",
                  "isbn": "ISBN", "note": ""}
        lines = []
        for field_name in _COLOPHON_FIELDS:
            value = colophon_fields[field_name]
            if value in ("", None):
                continue
            label = labels[field_name]
            lines.append(f"{label}: {value}" if label else str(value))
        colophon_entry["text"] = "\n".join(lines)
        colophon_entry["source"] = "composed" if lines else "custom"

    for entry in sections.values():
        if entry["text"] and not entry.pop("_explicit_toggle"):
            entry["enabled"] = True
        else:
            entry.pop("_explicit_toggle", None)

    order = list(_MATTER_META)
    return {
        "sections": sections,
        "order": order,
        "enabled_sections": [s for s in order if sections[s]["enabled"]],
        "front": [s for s in order
                  if sections[s]["position"] == "front"],
        "back": [s for s in order if sections[s]["position"] == "back"],
        "isbn": isbn_info["isbn"],
        "isbn_valid": bool(isbn_raw) and isbn_info["valid"],
        "isbn_kind": isbn_info["kind"],
        "copyright_fields": copyright_fields,
        "colophon_fields": colophon_fields,
        "errors": errors,
        "valid": not errors,
    }


# ---------------------------------------------------------------------------
# Export profiles
# ---------------------------------------------------------------------------

EXPORT_PROFILES: dict[str, dict[str, Any]] = {
    "phone": {
        "id": "phone", "name": "Phone", "label": "Phone (reflowable)",
        "format": "epub", "recommended_formats": ["epub", "html"],
        "page_size": None, "width_mm": None, "height_mm": None,
        "orientation": "portrait", "reflowable": True,
        "margin_mm": 12, "font_size_pt": 12, "line_height": 1.55,
        "heading_scale": 1.35, "image_max_width_px": 1200,
        "image_dpi": 150, "toc": True, "cover": True,
        "bleed_mm": 0, "embed_fonts": True,
        "notes": "Reflowable text for phone reading apps; reader "
                 "controls the final font size.",
    },
    "kindle": {
        "id": "kindle", "name": "Kindle", "label": "Kindle (EPUB)",
        "format": "epub", "recommended_formats": ["epub"],
        "page_size": None, "width_mm": 90.0, "height_mm": 122.0,
        "orientation": "portrait", "reflowable": True,
        "margin_mm": 10, "font_size_pt": 11, "line_height": 1.5,
        "heading_scale": 1.3, "image_max_width_px": 1600,
        "image_dpi": 300, "toc": True, "cover": True,
        "bleed_mm": 0, "embed_fonts": True,
        "notes": "Reflowable EPUB sized for e-readers; avoid fixed "
                 "layout so Telugu text can reflow.",
    },
    "print": {
        "id": "print", "name": "Print", "label": "Print-ready (A4)",
        "format": "pdf", "recommended_formats": ["pdf"],
        "page_size": "A4", "width_mm": 210.0, "height_mm": 297.0,
        "orientation": "portrait", "reflowable": False,
        "margin_mm": 20, "font_size_pt": 11.5, "line_height": 1.5,
        "heading_scale": 1.4, "image_max_width_px": 2480,
        "image_dpi": 300, "toc": True, "cover": True,
        "bleed_mm": 3, "embed_fonts": True,
        "notes": "Print-ready PDF: embedded fonts, 300 dpi images, "
                 "3 mm bleed; confirm trim/colour with the printer.",
    },
    "a4": {
        "id": "a4", "name": "A4", "label": "A4",
        "format": "pdf", "recommended_formats": ["pdf", "docx"],
        "page_size": "A4", "width_mm": 210.0, "height_mm": 297.0,
        "orientation": "portrait", "reflowable": False,
        "margin_mm": 20, "font_size_pt": 11.5, "line_height": 1.5,
        "heading_scale": 1.4, "image_max_width_px": 1748,
        "image_dpi": 200, "toc": True, "cover": True,
        "bleed_mm": 0, "embed_fonts": True,
        "notes": "Standard A4 book page (the tool's default size).",
    },
    "a5": {
        "id": "a5", "name": "A5", "label": "A5",
        "format": "pdf", "recommended_formats": ["pdf", "docx"],
        "page_size": "A5", "width_mm": 148.0, "height_mm": 210.0,
        "orientation": "portrait", "reflowable": False,
        "margin_mm": 15, "font_size_pt": 10.5, "line_height": 1.45,
        "heading_scale": 1.3, "image_max_width_px": 1240,
        "image_dpi": 200, "toc": True, "cover": True,
        "bleed_mm": 0, "embed_fonts": True,
        "notes": "Smaller A5 page; check verse lines still fit "
                 "comfortably before a full run.",
    },
    "large_print": {
        "id": "large_print", "name": "Large print",
        "label": "Large print (A4)",
        "format": "pdf", "recommended_formats": ["pdf", "docx"],
        "page_size": "A4", "width_mm": 210.0, "height_mm": 297.0,
        "orientation": "portrait", "reflowable": False,
        "margin_mm": 22, "font_size_pt": 18, "line_height": 1.6,
        "heading_scale": 1.25, "image_max_width_px": 1748,
        "image_dpi": 200, "toc": True, "cover": True,
        "bleed_mm": 0, "embed_fonts": True,
        "notes": "Large-print A4: 18 pt body text with generous "
                 "line spacing.",
    },
}

_PROFILE_ALIASES = {
    "large-print": "large_print",
    "largeprint": "large_print",
    "large print": "large_print",
    "ebook": "kindle",
    "mobile": "phone",
    "print_ready": "print",
    "print-ready": "print",
}


def export_profiles() -> dict[str, dict[str, Any]]:
    """All export profiles as fresh dicts (safe for the caller to edit)."""
    return copy.deepcopy(EXPORT_PROFILES)


def get_export_profile(name: Any) -> dict[str, Any]:
    """One export profile by name (phone/kindle/print/A4/A5/large-print)."""
    key = _text(name).strip().lower()
    key = _PROFILE_ALIASES.get(key, key.replace("-", "_").replace(" ", "_"))
    if key not in EXPORT_PROFILES:
        raise ValueError(
            "export profile must be one of: "
            + ", ".join(EXPORT_PROFILES) + f"; got {name!r}")
    return copy.deepcopy(EXPORT_PROFILES[key])


# ---------------------------------------------------------------------------
# Image-prompt editor validation and style consistency
# ---------------------------------------------------------------------------

MAX_IMAGE_PROMPT_CHARS = 2000
MIN_IMAGE_PROMPT_WORDS = 4

# Style families an editor might mix by accident.  Detection is plain
# substring matching on the prompt, reported as found -- not a claim
# about what a model will actually render.
IMAGE_STYLE_TERMS: dict[str, tuple[str, ...]] = {
    "indian_miniature": ("indian miniature", "miniature painting",
                         "miniature style", "pahari painting",
                         "rajput painting", "mughal miniature",
                         "tanjore painting"),
    "watercolor": ("watercolor", "watercolour", "gouache"),
    "oil_painting": ("oil painting", "oil on canvas"),
    "photorealistic": ("photorealistic", "photograph", "photo-real",
                       "hyperrealistic", "dslr"),
    "cartoon": ("cartoon", "anime", "manga", "comic style",
                "pixar style"),
    "3d_render": ("3d render", "cgi", "octane render", "unreal engine"),
    "line_art": ("line art", "ink drawing", "pencil sketch",
                 "charcoal drawing"),
    "digital_painting": ("digital painting", "concept art",
                         "digital illustration"),
}

_PLACEHOLDER_RE = re.compile(
    r"\{[^{}]+\}|\[[^\[\]]*(?:todo|tbd|placeholder)[^\[\]]*\]"
    r"|\b(?:todo|tbd|lorem ipsum|placeholder)\b", re.IGNORECASE)


def detect_image_styles(prompt: Any) -> list[str]:
    """Style families named in a prompt, in IMAGE_STYLE_TERMS order."""
    text = _text(prompt).casefold()
    return [family for family, terms in IMAGE_STYLE_TERMS.items()
            if any(term in text for term in terms)]


def _prompt_parts(item: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(item, Mapping):
        prompt = item.get("prompt") or item.get("image_prompt") or ""
        meta = {"verse_id": str(item.get("verse_id")
                                or item.get("id") or ""),
                "label": str(item.get("label") or ""),
                "caption": _text(item.get("caption")
                                 or item.get("image_caption") or "")}
        return _text(prompt), meta
    if hasattr(item, "image_prompt"):
        return _text(item.image_prompt), {
            "verse_id": _verse_id(item), "label": _verse_label(item),
            "caption": _text(_get(item, "image_caption"))}
    return _text(item), {"verse_id": "", "label": "", "caption": ""}


def _term_present(text: str, term: str) -> bool:
    """Term present and not negated ('no watermark' is not a hit)."""
    lowered = text.casefold()
    needle = _text(term).strip().casefold()
    if not needle:
        return False
    for match in re.finditer(re.escape(needle), lowered):
        before = lowered[max(0, match.start() - 40):match.start()]
        if re.search(r"\b(?:no|not|without|avoid|exclude|excluding|"
                     r"never)\b[^,.;]*$", before):
            continue
        return True
    return False


def validate_image_prompt(prompt: Any, *, style: str | None = None,
                          required_terms: Iterable[str] | None = None,
                          banned_terms: Iterable[str] | None = None,
                          max_chars: int = MAX_IMAGE_PROMPT_CHARS,
                          min_words: int = MIN_IMAGE_PROMPT_WORDS
                          ) -> dict[str, Any]:
    """Validate one image prompt for the prompt editor.

    Errors (``valid=False``): empty, over ``max_chars``, leftover
    placeholders, a missing required term, or a banned term present
    other than negated ("no watermark" is fine).  Warnings: very
    short, no recognised style term, several conflicting style
    families, repeated words, or shouting (mostly upper case).
    ``style`` may name a style family (e.g. ``indian_miniature``) or
    free text that must appear in the prompt.
    """
    raw, meta = _prompt_parts(prompt)
    cleaned = re.sub(r"\s+", " ", raw).strip()
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    words = cleaned.split()
    styles = detect_image_styles(cleaned)

    if not cleaned:
        errors.append({"kind": "empty", "message": "Prompt is empty"})
    if len(cleaned) > max_chars:
        errors.append({
            "kind": "too_long",
            "message": f"Prompt is {len(cleaned)} characters; "
                       f"limit is {max_chars}"})
    placeholder = _PLACEHOLDER_RE.search(cleaned)
    if placeholder:
        errors.append({
            "kind": "placeholder",
            "message": f"Unfilled placeholder: {placeholder.group(0)!r}"})
    for term in required_terms or []:
        if not _term_present(cleaned, term):
            errors.append({"kind": "missing_required_term",
                           "message": f"Required term missing: {term!r}"})
    for term in banned_terms or []:
        if _term_present(cleaned, term):
            errors.append({"kind": "banned_term",
                           "message": f"Banned term present: {term!r}"})

    if cleaned and len(words) < min_words:
        warnings.append({
            "kind": "too_short",
            "message": f"Prompt has {len(words)} word(s); at least "
                       f"{min_words} recommended"})
    if cleaned and not styles:
        warnings.append({
            "kind": "no_style_term",
            "message": "No recognised style term; the image style "
                       "may drift from the rest of the book"})
    if len(styles) > 1:
        warnings.append({
            "kind": "conflicting_styles",
            "message": "Several style families named: "
                       + ", ".join(styles)})
    lowered_words = [w.strip(_EDGE_PUNCT).casefold() for w in words]
    repeated = sorted({a for a, b in zip(lowered_words,
                                         lowered_words[1:])
                       if a and a == b})
    if repeated:
        warnings.append({"kind": "repeated_word",
                         "message": "Repeated word(s): "
                                    + ", ".join(repeated)})
    letters = [c for c in cleaned if c.isalpha()]
    if len(letters) >= 20 and \
            sum(c.isupper() for c in letters) / len(letters) > 0.8:
        warnings.append({"kind": "all_caps",
                         "message": "Prompt is mostly upper case"})

    if style:
        style_key = _text(style).strip().lower().replace("-", "_") \
            .replace(" ", "_")
        if style_key in IMAGE_STYLE_TERMS:
            if style_key not in styles:
                warnings.append({
                    "kind": "style_mismatch",
                    "message": f"Expected style '{style_key}' is not "
                               f"named in the prompt"})
        elif not _term_present(cleaned, style):
            warnings.append({
                "kind": "style_mismatch",
                "message": f"Expected style text {style!r} is not in "
                           f"the prompt"})

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "prompt": cleaned,
        "char_count": len(cleaned),
        "word_count": len(words),
        "styles": styles,
        **meta,
    }


def check_image_prompt_consistency(prompts: Any, *,
                                   expected_style: str | None = None,
                                   banned_terms: Iterable[str] | None = None
                                   ) -> dict[str, Any]:
    """Check style consistency across a book's image prompts.

    Accepts prompt strings, ``{prompt/verse_id/label}`` dicts, or
    verses (their ``image_prompt``).  With ``expected_style`` every
    prompt should name that family; without it, the dominant family
    is the reference and prompts naming another family (or none, when
    others do) are outliers.  Exact duplicate prompts are flagged.
    """
    if isinstance(prompts, (str, Mapping)) or hasattr(prompts,
                                                      "image_prompt"):
        items = [prompts]
    else:
        items = list(prompts or [])
    results = [validate_image_prompt(item, style=expected_style,
                                     banned_terms=banned_terms)
               for item in items]
    for index, result in enumerate(results):
        result["index"] = index

    style_counts: Counter[str] = Counter()
    for result in results:
        style_counts.update(result["styles"])
    dominant = ""
    if expected_style:
        key = _text(expected_style).strip().lower().replace("-", "_") \
            .replace(" ", "_")
        dominant = key if key in IMAGE_STYLE_TERMS else ""
    elif style_counts:
        top = max(style_counts.values())
        leaders = [s for s, c in style_counts.items() if c == top]
        dominant = leaders[0] if len(leaders) == 1 else ""

    issues: list[dict[str, Any]] = []
    outliers: list[dict[str, Any]] = []
    for result in results:
        reasons = []
        if dominant:
            if dominant not in result["styles"]:
                reasons.append(
                    f"does not name the dominant/expected style "
                    f"'{dominant}'")
            conflicting = [s for s in result["styles"] if s != dominant]
            if conflicting:
                reasons.append("also names conflicting style(s): "
                               + ", ".join(conflicting))
        elif style_counts and len(style_counts) > 1:
            reasons.append("no single dominant style across prompts")
        if reasons:
            outlier = {"index": result["index"],
                       "verse_id": result["verse_id"],
                       "label": result["label"],
                       "styles": result["styles"],
                       "reasons": reasons}
            outliers.append(outlier)
            issues.append({"kind": "style_outlier", **outlier})

    seen: dict[str, int] = {}
    for result in results:
        key = result["prompt"].casefold()
        if key and key in seen:
            issues.append({
                "kind": "duplicate_prompt", "index": result["index"],
                "verse_id": result["verse_id"], "label": result["label"],
                "duplicate_of": seen[key],
                "message": "Exact duplicate of an earlier prompt"})
        elif key:
            seen[key] = result["index"]

    if results and not style_counts and not expected_style:
        issues.append({
            "kind": "no_style_specified",
            "message": "No prompt names a recognised style; style "
                       "consistency cannot be checked"})

    consistent = not outliers and not any(
        i["kind"] == "duplicate_prompt" for i in issues)
    return {
        "consistent": consistent,
        "expected_style": expected_style or "",
        "dominant_style": dominant,
        "style_counts": dict(style_counts),
        "style_specified": bool(style_counts),
        "prompt_count": len(results),
        "prompts": results,
        "outliers": outliers,
        "issues": issues,
        "invalid_count": sum(1 for r in results if not r["valid"]),
    }
