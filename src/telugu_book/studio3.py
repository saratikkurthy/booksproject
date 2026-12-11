"""Studio 3 core: pure, deterministic, offline book-analysis helpers.

Everything here takes and returns plain JSON-serialisable data (except the
export helpers, which return strings).  No network, no LLM calls, no file
I/O, and inputs are never mutated -- ``separation_override`` returns a
deep copy.

Chapter shape::

    [{"index": 1, "title": "...", "verses": [
        {"id": "v1", "number": 1, "chapter_index": 1,
         "devanagari": "...", "telugu": "...", "source_text": "...",
         "translation": "...",
         "pratipadartha": [{"word": "...", "meaning": "..."}],
         "tatparyam": "...", "summary": "...", "vivaranam": "...",
         "bhavam": "...", "note": "...",
         "speaker_devanagari": "...", "speaker_telugu": "...",
         "kind": "verse", "status": "done", "quality_flags": [],
         "source_page": 1, "timestamp_start": 0.0,
         "timestamp_end": 4.5}]}]

All functions are robust to empty / missing / malformed input: a missing
chapters list is treated as an empty book rather than an error.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping

from .transliteration import devanagari_to_telugu, telugu_to_devanagari

__all__ = [
    "field_confidence_dashboard",
    "auto_repair_plan",
    "ocr_engine_compare",
    "separation_report",
    "separation_override",
    "summary_levels",
    "study_questions",
    "quiz_export",
    "transliterate_schemes",
    "transliteration_export",
    "concordance",
    "duplicate_verses",
    "readability_report",
    "table_figure_report",
    "audio_sync_manifest",
    "pronunciation_glossary",
]

_FIELDS = ("devanagari", "pratipadartha", "tatparyam", "vivaranam", "bhavam")
_KINDS = ("verse", "commentary", "footnote", "speaker", "prose")
_PLACEHOLDER_MARKERS = (
    "అర్థం తయారుకాలేదు", "తయారుకాలేదు", "placeholder", "todo", "tbd",
    "lorem ipsum", "[verse text not readable in source]",
    "not readable in source", "not generated", "generation failed",
    "అందుబాటులో లేదు", "???",
)
# Word tokens including Devanagari/Telugu combining marks (which \w drops),
# excluding danda and Indic digits.
_WORD_RE = re.compile(
    r"[A-Za-zÀ-ɏḀ-ỿऀ-ॣ॰-ॿఀ-౥౰-౿‌‍]+")
_SENTENCE_RE = re.compile(r"[^.!?।॥\n]+(?:[.!?।॥]+|$)")
_DIGITS = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "0123456789" * 2)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _s(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _chapters(chapters: Any) -> list[dict]:
    if not isinstance(chapters, (list, tuple)):
        return []
    return [c for c in chapters if isinstance(c, Mapping)]


def _verses(chapter: Mapping) -> list[dict]:
    verses = chapter.get("verses")
    if not isinstance(verses, (list, tuple)):
        return []
    return [v for v in verses if isinstance(v, Mapping)]


def _parse_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip().translate(_DIGITS)
        if re.fullmatch(r"\d+", text):
            return int(text)
    return None


def _chapter_index(chapter: Mapping, pos: int) -> int:
    for key in ("index", "chapter_index", "number"):
        number = _parse_number(chapter.get(key))
        if number is not None:
            return number
    return pos + 1


def _chapter_title(chapter: Mapping) -> str:
    for key in ("title", "title_telugu", "title_devanagari",
                "title_source", "heading", "name"):
        if _s(chapter.get(key)):
            return _s(chapter.get(key))
    return ""


def _iter_verses(chapters: Any, start_pos: int = 0):
    """Yield (chapter_pos, chapter, verse_pos, verse, chapter_no, number, ref)."""
    for cpos, chapter in enumerate(_chapters(chapters), start_pos):
        chapter_no = _chapter_index(chapter, cpos)
        for vpos, verse in enumerate(_verses(chapter)):
            number = _parse_number(verse.get("number"))
            if number is None:
                number = vpos + 1
            own_chapter = _parse_number(verse.get("chapter_index"))
            ref_chapter = own_chapter if own_chapter is not None else chapter_no
            yield (cpos, chapter, vpos, verse, chapter_no, number,
                   f"{ref_chapter}.{number}")


def _verse_id(verse: Mapping, ref: str) -> str:
    value = verse.get("id")
    return str(value) if value not in (None, "") else ref


def _source_text(verse: Mapping) -> str:
    for key in ("devanagari", "source_text", "text", "telugu"):
        if _s(verse.get(key)):
            return _s(verse.get(key))
    return ""


def _pratipadartha_entries(verse: Mapping) -> list[dict]:
    raw = verse.get("pratipadartha")
    entries: list[dict] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, Mapping):
                word, meaning = _s(item.get("word")), _s(item.get("meaning"))
                if word or meaning:
                    entries.append({"word": word, "meaning": meaning})
            elif _s(item):
                entries.append({"word": _s(item), "meaning": ""})
    elif _s(raw):
        entries.append({"word": _s(raw), "meaning": ""})
    return entries


def _field_text(verse: Mapping, field: str) -> str:
    if field == "devanagari":
        return _s(verse.get("devanagari")) or _s(verse.get("source_text")) \
            or _s(verse.get("text"))
    if field == "pratipadartha":
        return " ".join(
            f"{e['word']} {e['meaning']}".strip()
            for e in _pratipadartha_entries(verse)).strip()
    if field == "tatparyam":
        return _s(verse.get("tatparyam")) or _s(verse.get("translation"))
    if field == "vivaranam":
        return _s(verse.get("vivaranam")) or _s(verse.get("summary"))
    return _s(verse.get(field))


def _is_placeholder(text: str) -> bool:
    lowered = text.casefold()
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def _script_counts(text: str) -> dict:
    counts = {"devanagari": 0, "telugu": 0, "latin": 0, "digits": 0,
              "other": 0}
    for ch in text:
        if "ऀ" <= ch <= "ॿ":
            counts["devanagari"] += 1
        elif "ఀ" <= ch <= "౿":
            counts["telugu"] += 1
        elif ch.isdigit():
            counts["digits"] += 1
        elif ch.isalpha():
            counts["latin"] += 1
        elif not ch.isspace():
            counts["other"] += 1
    return counts


def _words(text: str) -> list[str]:
    return [w.strip("‌‍") for w in _WORD_RE.findall(text or "")
            if w.strip("‌‍")]


def _sentences(text: str) -> list[str]:
    out = []
    for match in _SENTENCE_RE.findall(text or ""):
        sentence = " ".join(match.split()).strip()
        if _words(sentence):
            out.append(sentence)
    return out


def _level(score: float) -> str:
    return "low" if score < 50 else "medium" if score < 80 else "high"


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


# ---------------------------------------------------------------------------
# Field confidence + auto-repair plan
# ---------------------------------------------------------------------------

_FIELD_SYNONYMS = {
    "devanagari": ("devanagari", "source", "ocr", "verse text"),
    "pratipadartha": ("pratipadartha", "word meaning", "word-meaning"),
    "tatparyam": ("tatparyam", "translation", "meaning"),
    "vivaranam": ("vivaranam", "summary", "vivaran"),
    "bhavam": ("bhavam", "bhaavam"),
}
_MIN_LENGTH = {"devanagari": (10, 20), "pratipadartha": (8, 20),
               "tatparyam": (20, 40), "vivaranam": (40, 90),
               "bhavam": (40, 90)}


def _field_score(verse: Mapping, field: str) -> dict:
    text = _field_text(verse, field)
    if not text:
        return {"score": 0, "level": "low", "issues": ["missing"]}
    if _is_placeholder(text):
        return {"score": 10, "level": "low", "issues": ["placeholder"]}
    score, issues = 100.0, []
    hard, soft = _MIN_LENGTH[field]
    if len(text) < hard:
        score -= 30
        issues.append("too_short")
    elif len(text) < soft:
        score -= 12
        issues.append("short")
    counts = _script_counts(text)
    letters = counts["devanagari"] + counts["telugu"] + counts["latin"]
    if field == "devanagari":
        expected = counts["devanagari"]
    elif field == "pratipadartha":
        expected = counts["devanagari"] + counts["telugu"]
    else:
        expected = counts["telugu"]
    if letters and expected == 0:
        score -= 40
        issues.append("wrong_script")
    elif letters and expected / letters < 0.5:
        score -= 18
        issues.append("mixed_script")
    if "�" in text:
        score -= 20
        issues.append("garbage_characters")
    flags = verse.get("quality_flags")
    if isinstance(flags, (list, tuple)):
        penalty = 0.0
        for flag in flags:
            flag_text = str(flag).casefold()
            if any(syn in flag_text for syn in _FIELD_SYNONYMS[field]):
                penalty += 12
                issues.append(f"quality_flag:{flag}")
            elif not any(syn in flag_text
                         for syns in _FIELD_SYNONYMS.values() for syn in syns):
                penalty += 5
                issues.append(f"quality_flag:{flag}")
        score -= min(penalty, 30)
    status = _s(verse.get("status")).casefold()
    if status in ("failed", "error", "unreadable"):
        score -= 25
        issues.append(f"status:{status}")
    elif status in ("pending", "draft", "processing", "queued"):
        score -= 10
        issues.append(f"status:{status}")
    score = int(round(max(0.0, min(100.0, score))))
    return {"score": score, "level": _level(score), "issues": issues}


def field_confidence_dashboard(chapters: Any) -> dict:
    """Per-verse, per-field confidence scores (0-100) with a summary."""
    verses_out = []
    for _cpos, _chapter, _vpos, verse, chapter_no, number, ref in \
            _iter_verses(chapters):
        fields = {field: _field_score(verse, field) for field in _FIELDS}
        overall = round(sum(f["score"] for f in fields.values())
                        / len(fields), 1)
        verses_out.append({
            "id": _verse_id(verse, ref), "ref": ref,
            "chapter": chapter_no, "number": number,
            "fields": fields, "overall": overall,
        })
    by_field = {}
    for field in _FIELDS:
        scores = [v["fields"][field]["score"] for v in verses_out]
        by_field[field] = {
            "average": round(sum(scores) / len(scores), 1) if scores else 0.0,
            "low": sum(1 for s in scores if _level(s) == "low"),
            "medium": sum(1 for s in scores if _level(s) == "medium"),
            "high": sum(1 for s in scores if _level(s) == "high"),
        }
    summary = {
        "verses": len(verses_out),
        "average": round(sum(v["overall"] for v in verses_out)
                         / len(verses_out), 1) if verses_out else 0.0,
        "low": sum(1 for v in verses_out if _level(v["overall"]) == "low"),
        "medium": sum(1 for v in verses_out
                      if _level(v["overall"]) == "medium"),
        "high": sum(1 for v in verses_out if _level(v["overall"]) == "high"),
        "by_field": by_field,
    }
    return {"verses": verses_out, "summary": summary}


_REPAIR_ACTIONS = {
    "devanagari": "re-OCR or manually enter the source verse text",
    "pratipadartha": "regenerate word-by-word meanings",
    "tatparyam": "regenerate the tatparyam",
    "vivaranam": "regenerate the vivaranam",
    "bhavam": "regenerate the detailed bhavam",
}


def auto_repair_plan(chapters: Any, threshold: float = 70) -> dict:
    """Plan (never apply) repairs for fields scoring below ``threshold``."""
    threshold = _clamp(threshold, 0, 100, 70)
    items = []
    for verse in field_confidence_dashboard(chapters)["verses"]:
        for field in _FIELDS:
            info = verse["fields"][field]
            if info["score"] >= threshold:
                continue
            issues = info["issues"]
            if field == "devanagari" and "wrong_script" in issues:
                action = "check the source script / re-OCR the page"
            elif "missing" in issues or "placeholder" in issues:
                action = _REPAIR_ACTIONS[field]
            elif "too_short" in issues or "short" in issues:
                action = f"expand: {_REPAIR_ACTIONS[field]}"
            else:
                action = f"review and {_REPAIR_ACTIONS[field]}"
            priority = ("high" if info["score"] < 30
                        else "medium" if info["score"] < 55 else "low")
            items.append({"id": verse["id"], "ref": verse["ref"],
                          "field": field, "score": info["score"],
                          "action": action, "priority": priority})
    items.sort(key=lambda i: (i["score"], i["ref"], i["field"]))
    counts = {
        "total": len(items),
        "by_field": dict(Counter(i["field"] for i in items)),
        "by_priority": dict(Counter(i["priority"] for i in items)),
    }
    return {"items": items, "counts": counts,
            "note": "Plan only: nothing was changed. Run the listed "
                    "regenerations/reviews to apply repairs."}


# ---------------------------------------------------------------------------
# OCR engine comparison
# ---------------------------------------------------------------------------

def _ocr_quality(text: str, counts: dict) -> float:
    if not text.strip():
        return 0.0
    letters = counts["devanagari"] + counts["telugu"] + counts["latin"]
    non_space = sum(counts.values())
    letter_ratio = letters / non_space if non_space else 0.0
    scripts = [counts["devanagari"], counts["telugu"], counts["latin"]]
    dominant = max(scripts) / letters if letters else 0.0
    words = _words(text)
    sane = (sum(1 for w in words if 2 <= len(w) <= 24) / len(words)
            if words else 0.0)
    score = (min(len(text) / 200, 1.0) * 20 + letter_ratio * 30
             + dominant * 30 + sane * 20)
    score -= min(text.count("�") * 5, 40)
    if _is_placeholder(text):
        score -= 30
    return round(max(0.0, min(100.0, score)), 1)


def ocr_engine_compare(samples: Any) -> dict:
    """Compare OCR engines given ``{engine: text}`` or a list of samples."""
    by_engine: dict[str, list[str]] = defaultdict(list)
    if isinstance(samples, Mapping):
        for engine, text in samples.items():
            by_engine[str(engine)].append(text if isinstance(text, str)
                                          else _s(text))
    elif isinstance(samples, (list, tuple)):
        for item in samples:
            if isinstance(item, Mapping):
                engine = _s(item.get("engine")) or "unknown"
                by_engine[engine].append(_s(item.get("text")))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                by_engine[str(item[0])].append(_s(item[1]))
    engines = []
    texts: dict[str, str] = {}
    for engine in sorted(by_engine):
        text = "\n".join(t for t in by_engine[engine] if t)
        texts[engine] = text
        counts = _script_counts(text)
        engines.append({
            "engine": engine, "chars": len(text),
            "words": len(_words(text)),
            "lines": len([ln for ln in text.splitlines() if ln.strip()]),
            "script_counts": counts,
            "quality_score": _ocr_quality(text, counts),
        })
    pairwise = []
    names = [e["engine"] for e in engines]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            similarity = SequenceMatcher(None, texts[a], texts[b]).ratio() \
                if texts[a] or texts[b] else 1.0
            pairwise.append({"a": a, "b": b,
                             "similarity": round(similarity, 4),
                             "diff_ratio": round(1 - similarity, 4)})
    best = None
    if engines:
        best = max(engines, key=lambda e: (e["quality_score"], e["chars"],
                                           e["engine"]))["engine"]
    return {"engines": engines, "pairwise": pairwise, "best": best,
            "note": "Heuristic quality score (length, letter ratio, script "
                    "consistency, word sanity); similarity is difflib ratio."}


# ---------------------------------------------------------------------------
# Verse / commentary / footnote / speaker separation
# ---------------------------------------------------------------------------

_COMMENTARY_MARKERS = ("भाष्य", "टीका", "व्याख्या", "commentary",
                       "భాష్య", "టీకా", "వ్యాఖ్యాన")
_FOOTNOTE_MARKERS = ("footnote", "पादटिप्पणी", "अधोटिप्पणी",
                     "అడుగుసూచిక", "పాదసూచిక")
_SPEAKER_MARKERS = ("उवाच", "उवाचुः", "ఉవాచ", "speaker")


def _classify(verse: Mapping) -> str:
    kind = _s(verse.get("kind")).casefold()
    if kind in _KINDS:
        return kind
    text = _source_text(verse)
    note = _s(verse.get("note"))
    haystack = f"{text}\n{note}".casefold()
    if any(m in haystack for m in _FOOTNOTE_MARKERS) or \
            re.match(r"^\s*(?:\[\d+\]|[*†‡])\s", text):
        return "footnote"
    speaker = _s(verse.get("speaker_devanagari")) or \
        _s(verse.get("speaker_telugu"))
    if speaker and (text in (speaker, _s(verse.get("speaker_devanagari")),
                             _s(verse.get("speaker_telugu")))
                    or (any(m in haystack for m in _SPEAKER_MARKERS)
                        and len(_words(text)) <= 4)):
        return "speaker"
    if any(m in haystack for m in _COMMENTARY_MARKERS) or \
            re.search(r"इति[^\n।॥]{0,60}(?:समाप्त|अध्याय|समाप्तम्)", text) or \
            text.startswith("इति "):
        return "commentary"
    if len(_words(text)) > 60 and "॥" not in text:
        return "commentary"
    return "verse"


def separation_report(chapters: Any) -> dict:
    """Classify each item as verse/commentary/footnote/speaker/prose."""
    counts = {kind: 0 for kind in _KINDS}
    items, speakers = [], []
    for _cpos, _chapter, _vpos, verse, _cno, _num, ref in \
            _iter_verses(chapters):
        kind = _classify(verse)
        counts[kind] += 1
        speaker = _s(verse.get("speaker_telugu")) or \
            _s(verse.get("speaker_devanagari"))
        if speaker and speaker not in speakers:
            speakers.append(speaker)
        preview = " ".join((_source_text(verse)
                            or _field_text(verse, "tatparyam")).split())
        items.append({"id": _verse_id(verse, ref), "ref": ref,
                      "kind": kind, "speaker": speaker,
                      "preview": preview[:120]})
    return {"counts": counts, "items": items, "speakers": sorted(speakers)}


def separation_override(chapters: Any, verse_id: Any, kind: str,
                        speaker: str = "") -> list:
    """Deep-copied chapters with one verse's kind/speaker_telugu set."""
    kind = _s(kind).casefold()
    if kind not in _KINDS:
        raise ValueError(
            f"kind must be one of {', '.join(_KINDS)}; got {kind!r}")
    result = copy.deepcopy(list(chapters)) if isinstance(
        chapters, (list, tuple)) else []
    for chapter in result:
        if not isinstance(chapter, dict):
            continue
        verses = chapter.get("verses")
        if not isinstance(verses, list):
            continue
        for verse in verses:
            if isinstance(verse, dict) and \
                    str(verse.get("id")) == str(verse_id):
                verse["kind"] = kind
                verse["speaker_telugu"] = _s(speaker)
                return result
    raise ValueError(f"verse id not found: {verse_id!r}")


# ---------------------------------------------------------------------------
# Summary levels + study questions
# ---------------------------------------------------------------------------

def _chapter_sentences(chapter: Mapping) -> list[str]:
    seen, out = set(), []
    for verse in _verses(chapter):
        text = _field_text(verse, "tatparyam") or _s(verse.get("summary"))
        for sentence in _sentences(text):
            key = sentence.casefold()
            if key not in seen and not _is_placeholder(sentence):
                seen.add(key)
                out.append(sentence)
    return out


def _summarize(sentences: list[str], short_n: int, medium_n: int,
               long_n: int) -> tuple[str, str, str]:
    def take(n: int, limit: int) -> str:
        text = " ".join(sentences[:n])
        return text[:limit].rstrip()
    return take(short_n, 300), take(medium_n, 700), take(long_n, 1600)


def summary_levels(chapters: Any) -> dict:
    """Deterministic extractive short/medium/long summaries."""
    chapter_out, first_sentences = [], []
    for pos, chapter in enumerate(_chapters(chapters)):
        sentences = _chapter_sentences(chapter)
        if sentences:
            first_sentences.append(sentences[0])
        short, medium, long = _summarize(sentences, 1, 3, 8)
        chapter_out.append({
            "chapter": _chapter_index(chapter, pos),
            "title": _chapter_title(chapter),
            "short": short, "medium": medium, "long": long,
            "verses": len(_verses(chapter)),
        })
    if len(first_sentences) > 1:
        book_pool = first_sentences
        short, medium, long = _summarize(book_pool, 2, 5, len(book_pool))
    elif chapter_out:
        only = chapter_out[0]
        short, medium, long = only["short"], only["medium"], only["long"]
    else:
        short = medium = long = ""
    return {"book": {"short": short, "medium": medium, "long": long},
            "chapters": chapter_out}


def study_questions(chapters: Any, per_chapter: int = 5) -> dict:
    """Deterministic study questions from tatparyam / pratipadartha."""
    per_chapter = int(_clamp(per_chapter, 0, 100, 5))
    questions: list[dict] = []
    for pos, chapter in enumerate(_chapters(chapters)):
        chapter_no = _chapter_index(chapter, pos)
        pools: dict[str, list[dict]] = {"tatparyam": [], "word_meaning": [],
                                        "speaker": [], "bhavam": []}
        for _cp, _ch, _vp, verse, _cno, _num, ref in _iter_verses([chapter], pos):
            tatparyam = _field_text(verse, "tatparyam")
            if tatparyam and not _is_placeholder(tatparyam):
                pools["tatparyam"].append({
                    "chapter": chapter_no, "ref": ref,
                    "question": f"{ref} శ్లోకం యొక్క తాత్పర్యం ఏమిటి?",
                    "answer": tatparyam, "kind": "tatparyam"})
            for entry in _pratipadartha_entries(verse):
                if entry["word"] and entry["meaning"]:
                    pools["word_meaning"].append({
                        "chapter": chapter_no, "ref": ref,
                        "question": f"‘{entry['word']}’ అంటే ఏమిటి?",
                        "answer": entry["meaning"], "kind": "word_meaning"})
            speaker = _s(verse.get("speaker_telugu")) or \
                _s(verse.get("speaker_devanagari"))
            if speaker:
                pools["speaker"].append({
                    "chapter": chapter_no, "ref": ref,
                    "question": f"{ref} శ్లోకం ఎవరు చెప్పారు?",
                    "answer": speaker, "kind": "speaker"})
            bhavam = _s(verse.get("bhavam"))
            if bhavam and not _is_placeholder(bhavam):
                pools["bhavam"].append({
                    "chapter": chapter_no, "ref": ref,
                    "question": f"{ref} శ్లోకం యొక్క భావం ఏమిటి?",
                    "answer": bhavam, "kind": "bhavam"})
        picked: list[dict] = []
        order = ("tatparyam", "word_meaning", "speaker", "bhavam")
        while len(picked) < per_chapter and any(pools[k] for k in order):
            for key in order:
                if pools[key] and len(picked) < per_chapter:
                    picked.append(pools[key].pop(0))
        questions.extend(picked)
    return {"questions": questions, "count": len(questions)}


def quiz_export(questions: Any, format: str = "md") -> str:
    """Export study questions as Markdown, CSV, or JSON text."""
    if isinstance(questions, Mapping):
        items = questions.get("questions") or []
    elif isinstance(questions, (list, tuple)):
        items = list(questions)
    else:
        items = []
    items = [q for q in items if isinstance(q, Mapping)]
    fmt = _s(format).casefold() or "md"
    if fmt == "json":
        return json.dumps(items, ensure_ascii=False, indent=2)
    if fmt == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["chapter", "ref", "question", "answer", "kind"])
        for q in items:
            writer.writerow([q.get("chapter", ""), q.get("ref", ""),
                             q.get("question", ""), q.get("answer", ""),
                             q.get("kind", "")])
        return buffer.getvalue()
    if fmt in ("md", "markdown"):
        lines = ["# Study questions", ""]
        for i, q in enumerate(items, 1):
            ref = f" ({q['ref']})" if q.get("ref") else ""
            lines.append(f"{i}. {q.get('question', '')}{ref}")
            lines.append(f"   - Answer: {q.get('answer', '')}")
        return "\n".join(lines) + ("\n" if items else "")
    raise ValueError(f"format must be md, csv, or json; got {format!r}")


# ---------------------------------------------------------------------------
# Transliteration schemes (Devanagari / Telugu / IAST / pronunciation)
# ---------------------------------------------------------------------------

_IAST_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ",
    "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ñ",
    "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "ś", "ष": "ṣ", "स": "s", "ह": "h", "ळ": "ḷ",
}
_IAST_VOWELS = {
    "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū",
    "ऋ": "ṛ", "ॠ": "ṝ", "ऌ": "ḷ", "ॡ": "ḹ",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}
_IAST_MATRAS = {
    "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū",
    "ृ": "ṛ", "ॄ": "ṝ", "ॢ": "ḷ", "ॣ": "ḹ",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
}
_IAST_SIGNS = {"ं": "ṃ", "ँ": "ṁ", "ः": "ḥ", "ऽ": "’", "ॐ": "oṃ",
               "।": "|", "॥": "||"}
_IAST_DIGITS = dict(zip("०१२३४५६७८९", "0123456789"))


def _devanagari_to_iast(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch in _IAST_CONSONANTS:
            stem = _IAST_CONSONANTS[ch]
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt == "्":            # virama: no inherent vowel
                out.append(stem)
                i += 2
            elif nxt in _IAST_MATRAS:
                out.append(stem + _IAST_MATRAS[nxt])
                i += 2
            elif nxt == "़":          # nukta: keep base consonant
                out.append(stem + "a")
                i += 2
            else:
                out.append(stem + "a")
                i += 1
        elif ch in _IAST_VOWELS:
            out.append(_IAST_VOWELS[ch])
            i += 1
        elif ch in _IAST_MATRAS:
            out.append(_IAST_MATRAS[ch])
            i += 1
        elif ch in _IAST_SIGNS:
            out.append(_IAST_SIGNS[ch])
            i += 1
        elif ch in _IAST_DIGITS:
            out.append(_IAST_DIGITS[ch])
            i += 1
        elif ch in ("्", "़"):
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


_PRONUNCIATION = [
    ("ṝ", "ree"), ("ṛ", "ri"), ("ḹ", "lee"), ("ḷ", "li"),
    ("ā", "aa"), ("ī", "ee"), ("ū", "oo"), ("ē", "e"), ("ō", "o"),
    ("ṅ", "ng"), ("ñ", "ny"), ("ś", "sh"), ("ṣ", "sh"),
    ("ṭ", "t"), ("ḍ", "d"), ("ṇ", "n"), ("ṃ", "m"), ("ṁ", "m"),
    ("ḥ", "h"), ("’", ""), ("|", "."),
]


def _pronunciation(iast: str) -> str:
    text = iast
    for src, dst in _PRONUNCIATION:
        text = text.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def transliterate_schemes(text: Any) -> dict:
    """Convert text between Devanagari, Telugu, IAST, and pronunciation."""
    text = text if isinstance(text, str) else ""
    counts = _script_counts(text)
    if counts["telugu"] > counts["devanagari"] and counts["telugu"]:
        devanagari = telugu_to_devanagari(text)
        telugu = text
    elif counts["devanagari"]:
        devanagari = text
        telugu = devanagari_to_telugu(text)
    elif text.strip():
        # Already Latin/IAST (or other): nothing to convert from.
        return {"devanagari": "", "telugu": "", "iast": text,
                "pronunciation": _pronunciation(text)}
    else:
        return {"devanagari": "", "telugu": "", "iast": "",
                "pronunciation": ""}
    iast = _devanagari_to_iast(devanagari)
    return {"devanagari": devanagari, "telugu": telugu, "iast": iast,
            "pronunciation": _pronunciation(iast)}


def transliteration_export(chapters: Any, scheme: str = "iast",
                           format: str = "md") -> str:
    """Per-verse transliteration of the source text as md/txt."""
    scheme = _s(scheme).casefold() or "iast"
    if scheme not in ("iast", "telugu", "devanagari", "pronunciation"):
        raise ValueError("scheme must be iast, telugu, devanagari, or "
                         f"pronunciation; got {scheme!r}")
    fmt = _s(format).casefold() or "md"
    if fmt not in ("md", "markdown", "txt", "text"):
        raise ValueError(f"format must be md or txt; got {format!r}")
    lines: list[str] = []
    for _cp, _ch, _vp, verse, _cno, _num, ref in _iter_verses(chapters):
        converted = transliterate_schemes(_source_text(verse))[scheme]
        if fmt in ("md", "markdown"):
            lines.extend([f"## {ref}", "", converted, ""])
        else:
            lines.append(f"{ref}  {converted}".rstrip())
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


# ---------------------------------------------------------------------------
# Concordance + duplicate verses
# ---------------------------------------------------------------------------

def concordance(chapters: Any, min_count: int = 2, limit: int = 200) -> dict:
    """Word frequency over Devanagari source + tatparyam, plus entities."""
    min_count = int(_clamp(min_count, 1, 10 ** 9, 2))
    limit = int(_clamp(limit, 0, 10 ** 9, 200))
    counts: Counter = Counter()
    sources: dict[str, Counter] = defaultdict(Counter)
    refs: dict[str, list[str]] = defaultdict(list)
    entity_counts: Counter = Counter()
    entity_refs: dict[str, list[str]] = defaultdict(list)

    def add_entity(name: str, ref: str) -> None:
        name = name.strip()
        if len(name) < 2:
            return
        entity_counts[name] += 1
        if ref not in entity_refs[name]:
            entity_refs[name].append(ref)

    for _cp, _ch, _vp, verse, _cno, _num, ref in _iter_verses(chapters):
        for source, text in (("devanagari", _field_text(verse, "devanagari")),
                             ("tatparyam", _field_text(verse, "tatparyam"))):
            for word in _words(text):
                term = word.casefold()
                if len(term) < 2:
                    continue
                counts[term] += 1
                sources[term][source] += 1
                if ref not in refs[term]:
                    refs[term].append(ref)
                if word[:1].isupper() and word[1:2].islower():
                    add_entity(word, ref)
        for entry in _pratipadartha_entries(verse):
            if entry["word"]:
                add_entity(entry["word"], ref)
        for key in ("speaker_telugu", "speaker_devanagari"):
            if _s(verse.get(key)):
                add_entity(_s(verse.get(key)), ref)
                break
    terms = [{"term": term, "count": count, "refs": refs[term],
              "sources": dict(sources[term])}
             for term, count in counts.items() if count >= min_count]
    terms.sort(key=lambda t: (-t["count"], t["term"]))
    entities = [{"name": name, "count": count, "refs": entity_refs[name]}
                for name, count in entity_counts.items()]
    entities.sort(key=lambda e: (-e["count"], e["name"]))
    return {"terms": terms[:limit], "total_terms": len(counts),
            "entities": entities[:limit]}


def _normalized_source(verse: Mapping) -> str:
    text = _source_text(verse)
    counts = _script_counts(text)
    if counts["telugu"] > counts["devanagari"]:
        text = telugu_to_devanagari(text)
    return " ".join(_words(text)).casefold()


def duplicate_verses(chapters: Any, threshold: float = 0.85,
                     other_books: Any = None) -> dict:
    """Exact/similar verse pairs within the book and vs other books."""
    threshold = _clamp(threshold, 0, 1, 0.85)
    entries: list[dict] = []

    def collect(book_chapters: Any, title: str, is_main: bool) -> None:
        for _cp, _ch, _vp, verse, _cno, _num, ref in \
                _iter_verses(book_chapters):
            normalized = _normalized_source(verse)
            if normalized:
                entries.append({"ref": ref, "book": title,
                                "is_main": is_main, "text": normalized})

    collect(chapters, "This book", True)
    if isinstance(other_books, (list, tuple)):
        for book in other_books:
            if isinstance(book, Mapping):
                collect(book.get("chapters"),
                        _s(book.get("title")) or "Other book", False)
    # Candidate pairs: exact-hash groups plus pairs sharing a not-too-common
    # token, capped so huge books stay tractable.
    candidates: set[tuple[int, int]] = set()
    by_text: dict[str, list[int]] = defaultdict(list)
    for i, entry in enumerate(entries):
        by_text[entry["text"]].append(i)
    for group in by_text.values():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                candidates.add((group[a], group[b]))
    if len(entries) <= 500:
        candidates.update((a, b) for a in range(len(entries))
                          for b in range(a + 1, len(entries)))
    else:
        token_index: dict[str, list[int]] = defaultdict(list)
        for i, entry in enumerate(entries):
            for token in set(entry["text"].split()):
                token_index[token].append(i)
        max_df = max(20, len(entries) // 10)
        for group in token_index.values():
            if len(group) > max_df:
                continue
            for a in range(len(group)):
                for b in range(a + 1, len(group)):
                    candidates.add((group[a], group[b]))
                    if len(candidates) >= 20000:
                        break
    pairs = []
    for a, b in sorted(candidates)[:20000]:
        first, second = entries[a], entries[b]
        if not (first["is_main"] or second["is_main"]):
            continue
        if first["is_main"] is False and second["is_main"]:
            first, second = second, first
        if first["text"] == second["text"]:
            similarity, kind = 1.0, "exact"
        else:
            similarity = SequenceMatcher(
                None, first["text"], second["text"]).ratio()
            kind = "similar"
            if similarity < threshold:
                continue
        pairs.append({"a_ref": first["ref"], "b_ref": second["ref"],
                      "a_book": first["book"], "b_book": second["book"],
                      "similarity": round(similarity, 4), "kind": kind})
    pairs.sort(key=lambda p: (-p["similarity"], p["a_book"], p["a_ref"],
                              p["b_book"], p["b_ref"]))
    return {"pairs": pairs, "count": len(pairs)}


# ---------------------------------------------------------------------------
# Readability
# ---------------------------------------------------------------------------

def readability_report(chapters: Any) -> dict:
    """Telugu readability heuristics over tatparyam/vivaranam/bhavam."""
    verses_out = []
    for _cp, _ch, _vp, verse, chapter_no, number, ref in \
            _iter_verses(chapters):
        text = " ".join(part for part in (
            _field_text(verse, "tatparyam"),
            _field_text(verse, "vivaranam"),
            _s(verse.get("bhavam"))) if part)
        sentences = _sentences(text)
        words = _words(text)
        avg_sentence = len(words) / len(sentences) if sentences else 0.0
        avg_word = (sum(len(w) for w in words) / len(words)) if words else 0.0
        long_sentences = sum(1 for s in sentences if len(_words(s)) > 25)
        suggestions: list[str] = []
        if not words:
            score, level = 0, "empty"
            suggestions.append("No Telugu explanation text yet.")
        else:
            score_f = 100.0
            if avg_sentence > 20:
                score_f -= min((avg_sentence - 20) * 2, 30)
                suggestions.append("Split long sentences into shorter ones.")
            if avg_word > 8:
                score_f -= min((avg_word - 8) * 5, 20)
                suggestions.append("Prefer shorter, simpler words.")
            if long_sentences:
                score_f -= min(long_sentences / len(sentences) * 30, 30)
                suggestions.append(
                    f"{long_sentences} sentence(s) over 25 words; break "
                    "them up.")
            if len(words) < 10:
                score_f -= 15
                suggestions.append("Explanation is very short; expand it.")
            score = int(round(max(0.0, min(100.0, score_f))))
            level = "easy" if score >= 80 else \
                "moderate" if score >= 60 else "hard"
        verses_out.append({
            "id": _verse_id(verse, ref), "ref": ref,
            "chapter": chapter_no, "number": number,
            "words": len(words), "sentences": len(sentences),
            "avg_sentence_length": round(avg_sentence, 2),
            "avg_word_length": round(avg_word, 2),
            "long_sentences": long_sentences,
            "score": score, "level": level, "suggestions": suggestions,
        })
    total_words = sum(v["words"] for v in verses_out)
    total_sentences = sum(v["sentences"] for v in verses_out)
    summary = {
        "verses": len(verses_out),
        "average_score": round(sum(v["score"] for v in verses_out)
                               / len(verses_out), 1) if verses_out else 0.0,
        "words": total_words, "sentences": total_sentences,
        "avg_sentence_length": round(total_words / total_sentences, 2)
        if total_sentences else 0.0,
        "avg_word_length": round(
            sum(v["avg_word_length"] * v["words"] for v in verses_out)
            / total_words, 2) if total_words else 0.0,
        "long_sentences": sum(v["long_sentences"] for v in verses_out),
        "levels": dict(Counter(v["level"] for v in verses_out)),
    }
    return {"verses": verses_out, "summary": summary}


# ---------------------------------------------------------------------------
# Tables / figures in page text
# ---------------------------------------------------------------------------

_FIGURE_RE = re.compile(
    r"(?:Figure|Fig\.?|చిత్రం|చిత్రము|पटम्|आकृति|चित्र)"
    r"\s*[\d०-९౦-౯]*\s*[:.\-–]?\s*.*", re.IGNORECASE)


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.count("|") >= 2:
        return True
    if "\t" in line and len([c for c in line.split("\t") if c.strip()]) >= 2:
        return True
    columns = [c for c in re.split(r"\s{2,}", stripped) if c]
    if len(columns) >= 3:
        numeric = sum(1 for c in columns
                      if re.search(r"\d", c.translate(_DIGITS)))
        return numeric >= 2
    return False


def table_figure_report(pages: Any) -> dict:
    """Detect table rows and figure captions in page text."""
    page_items: list[tuple[Any, str]] = []
    if isinstance(pages, Mapping):
        for page, text in pages.items():
            if isinstance(text, Mapping):
                text = text.get("text")
            page_items.append((page, text if isinstance(text, str) else ""))
    elif isinstance(pages, (list, tuple)):
        for i, item in enumerate(pages, 1):
            if isinstance(item, Mapping):
                page_items.append((item.get("page", i), _s(item.get("text"))))
            else:
                page_items.append((i, item if isinstance(item, str) else ""))
    tables, figures = [], []
    for page, text in page_items:
        page_no = _parse_number(page)
        page_value: Any = page_no if page_no is not None else page
        rows = [ln.strip() for ln in text.splitlines() if _is_table_row(ln)]
        if rows:
            tables.append({"page": page_value, "rows": len(rows),
                           "preview": "\n".join(rows[:3])[:300]})
        for line in text.splitlines():
            match = _FIGURE_RE.search(line.strip())
            if match:
                caption = " ".join(match.group(0).split())[:200]
                if not any(f["page"] == page_value
                           and f["caption"] == caption for f in figures):
                    figures.append({"page": page_value, "caption": caption})
    return {"tables": tables, "figures": figures,
            "counts": {"tables": len(tables),
                       "table_rows": sum(t["rows"] for t in tables),
                       "figures": len(figures), "pages": len(page_items)}}


# ---------------------------------------------------------------------------
# Audio sync manifest + pronunciation glossary
# ---------------------------------------------------------------------------

def _timestamp(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def audio_sync_manifest(chapters: Any,
                        seconds_per_word: float = 0.45) -> dict:
    """Estimated cumulative verse timestamps for audio sync."""
    spw = _clamp(seconds_per_word, 0.01, 10, 0.45)
    cursor = 0.0
    chapters_out = []
    for pos, chapter in enumerate(_chapters(chapters)):
        chapter_no = _chapter_index(chapter, pos)
        verses_out = []
        for _cp, _ch, _vp, verse, _cno, _num, ref in _iter_verses([chapter], pos):
            text = _field_text(verse, "tatparyam") or _s(verse.get("telugu")) \
                or _s(verse.get("translation")) or _source_text(verse)
            duration = max(len(_words(text)) * spw, 0.5) if text else 0.0
            start = _timestamp(verse.get("timestamp_start"))
            if start is None:
                start = cursor
            end = _timestamp(verse.get("timestamp_end"))
            if end is None or end <= start:
                end = start + duration
            cursor = end
            verses_out.append({"id": _verse_id(verse, ref), "ref": ref,
                               "start": round(start, 2),
                               "end": round(end, 2), "label": ref})
        chapters_out.append({
            "chapter": chapter_no,
            "start": verses_out[0]["start"] if verses_out else round(cursor, 2),
            "end": verses_out[-1]["end"] if verses_out else round(cursor, 2),
            "verses": verses_out,
        })
    return {"chapters": chapters_out, "total_seconds": round(cursor, 2),
            "note": "Estimate from word count unless a verse already has "
                    "timestamp_start/timestamp_end."}


def pronunciation_glossary(chapters: Any, limit: int = 200) -> list:
    """Glossary terms with Telugu/IAST/pronunciation from pratipadartha."""
    limit = int(_clamp(limit, 0, 10 ** 9, 200))
    terms: dict[str, dict] = {}

    def add(term: str, meaning: str, ref: str) -> None:
        term = term.strip()
        if len(term) < 2:
            return
        entry = terms.setdefault(term, {"term": term, "meaning": meaning,
                                        "refs": [], "count": 0})
        entry["count"] += 1
        if meaning and not entry["meaning"]:
            entry["meaning"] = meaning
        if ref not in entry["refs"]:
            entry["refs"].append(ref)

    for _cp, _ch, _vp, verse, _cno, _num, ref in _iter_verses(chapters):
        for entry in _pratipadartha_entries(verse):
            if entry["word"]:
                add(entry["word"], entry["meaning"], ref)
    if not terms:  # fall back to frequent Devanagari source words
        for _cp, _ch, _vp, verse, _cno, _num, ref in _iter_verses(chapters):
            for word in _words(_field_text(verse, "devanagari")):
                add(word, "", ref)
    ordered = sorted(terms.values(), key=lambda e: (-e["count"], e["term"]))
    glossary = []
    for entry in ordered[:limit]:
        schemes = transliterate_schemes(entry["term"])
        glossary.append({
            "term": entry["term"], "telugu": schemes["telugu"],
            "iast": schemes["iast"],
            "pronunciation": schemes["pronunciation"],
            "meaning": entry["meaning"], "refs": entry["refs"],
            "count": entry["count"],
        })
    return glossary
