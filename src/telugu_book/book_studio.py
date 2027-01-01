"""Book Studio core: pure, testable helpers for the Web UI.

Everything here is deterministic and offline: no network, no LLM calls,
no file I/O.  Functions take and return plain JSON-serialisable dicts /
lists so the web layer can store results in checkpoints or send them to
the browser unchanged.

Chapter shape (the editor's plain-dict form)::

    [{"title": "...", "verses": [
        {"id": "v000001", "number": "1", "text": "...",
         "pratipadartha": [{"word": "...", "meaning": "..."}],
         "tatparyam": "...", "vivaranam": "...", "bhavam": "..."}]}]

Checkpoint-shaped chapters/verses are also accepted: chapter titles may
live in ``title_telugu`` / ``title_devanagari`` / ``title_source``, verse
source text in ``devanagari`` / ``source_text``, and vivaranam in the
model's ``summary`` field.  Unknown keys are always preserved.

Editor operations are positional (0-based ``chapter_pos`` /
``verse_pos``), never mutate their input, return a new structure, and
raise :class:`ValueError` with a clear message for bad references.
Verse ``id`` values are stable checkpoint keys and are never renumbered.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import re
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping

from .models import UNREADABLE
from .transliteration import devanagari_to_telugu

__all__ = [
    "ocr_page_quality",
    "segmentation_preview",
    "sample_gate_status",
    "approve_sample",
    "merge_verses",
    "split_verse",
    "move_verse",
    "rename_chapter",
    "renumber_chapters",
    "validate_segmentation",
    "diff_edits",
    "apply_accepted_edits",
    "parse_custom_dictionary",
    "serialize_custom_dictionary",
    "import_custom_dictionary",
    "export_custom_dictionary",
    "terminology_consistency",
    "check_book",
]

_TITLE_KEYS = ("title", "title_telugu", "title_devanagari",
               "title_source", "heading", "name")
_TEXT_KEYS = ("text", "devanagari", "source_text")
_GENERATED_KEYS = ("pratipadartha", "tatparyam", "summary",
                   "vivaranam", "bhavam")
_PLACEHOLDER = "అర్థం తయారుకాలేదు"
_DIGIT_TABLE = str.maketrans(
    "०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "0123456789" * 2)


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _issue(code: str, message: str, severity: str = "warning",
           **extra: Any) -> dict:
    return {"code": code, "severity": severity, "message": message, **extra}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_number(value: Any) -> int | None:
    """Integer verse/chapter number from int or digit string, else None.

    Devanagari and Telugu digits are understood.  Anything else
    (``"1a"``, ``"1.2"``, ``None``) is not a plain printed number.
    """
    if _is_int(value):
        return value
    if isinstance(value, str):
        text = value.strip().translate(_DIGIT_TABLE)
        if re.fullmatch(r"\d+", text):
            return int(text)
    return None


def _chapter_title(chapter: Mapping) -> str:
    for key in _TITLE_KEYS:
        value = chapter.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _chapter_index(chapter: Mapping, chapter_pos: int) -> int:
    for key in ("index", "chapter_index", "number"):
        number = _parse_number(chapter.get(key))
        if number is not None:
            return number
    return chapter_pos + 1


def _verse_text(verse: Mapping) -> str:
    for key in _TEXT_KEYS:
        value = verse.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _verse_text_key(verse: Mapping) -> str | None:
    for key in _TEXT_KEYS:
        if isinstance(verse.get(key), str) and verse[key].strip():
            return key
    # Fall back to a present-but-empty key so split errors stay clear.
    for key in _TEXT_KEYS:
        if key in verse:
            return key
    return None


def _verse_id(verse: Mapping) -> str:
    value = verse.get("id") or verse.get("verse_id")
    return str(value) if value not in (None, "") else ""


def _verse_number(verse: Mapping) -> int | None:
    for key in ("number", "verse_number"):
        number = _parse_number(verse.get(key))
        if number is not None:
            return number
    return None


def _verse_ref(chapter_pos: int, chapter: Mapping,
               verse_pos: int, verse: Mapping) -> dict:
    return {
        "chapter_pos": chapter_pos,
        "chapter_index": _chapter_index(chapter, chapter_pos),
        "verse_pos": verse_pos,
        "verse_id": _verse_id(verse) or None,
        "verse_number": _verse_number(verse),
    }


def _require_chapters(chapters: Any) -> list[dict]:
    if not isinstance(chapters, list):
        raise ValueError(
            "chapters must be a list of chapter dicts, "
            f"got {type(chapters).__name__}")
    for pos, chapter in enumerate(chapters):
        if not isinstance(chapter, dict):
            raise ValueError(f"chapter at position {pos} is not a dict")
        verses = chapter.get("verses", [])
        if not isinstance(verses, list) or any(
                not isinstance(v, dict) for v in verses):
            raise ValueError(
                f"chapter at position {pos}: 'verses' must be a list "
                "of verse dicts")
    return copy.deepcopy(chapters)


def _chapter_at(chapters: list[dict], chapter_pos: Any) -> dict:
    if not _is_int(chapter_pos) or not 0 <= chapter_pos < len(chapters):
        raise ValueError(
            f"chapter_pos {chapter_pos!r} is out of range "
            f"(book has {len(chapters)} chapter(s))")
    return chapters[chapter_pos]


def _verse_at(chapter: dict, chapter_pos: int, verse_pos: Any) -> dict:
    verses = chapter.get("verses") or []
    if not _is_int(verse_pos) or not 0 <= verse_pos < len(verses):
        raise ValueError(
            f"verse_pos {verse_pos!r} is out of range for chapter at "
            f"position {chapter_pos} ({len(verses)} verse(s))")
    return verses[verse_pos]


# ---------------------------------------------------------------------------
# 1. Preflight / sample gate
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_TELUGU_RE = re.compile(r"[\u0c00-\u0c7f]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# A combining mark with no base letter before it (start of text/line or
# after whitespace/punctuation) is a classic broken-OCR/extraction sign.
_ORPHAN_MARK_RE = re.compile(
    r"(?:^|[\s।॥|.,;:!?()\[\]{}<>\"'])"
    r"([\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962\u0963"
    r"\u0c00-\u0c04\u0c3c-\u0c4d\u0c55\u0c56\u0c62\u0c63])")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{4,}", re.DOTALL)


def ocr_page_quality(text: str, confidence: float | None = None) -> dict:
    """Score one OCR'd page's text: ``score`` 0-100, ``grade``, issues.

    ``confidence`` is the OCR engine's mean confidence, either a
    fraction (0-1) or a percent (0-100); when given it is blended into
    the score.  Grades: excellent >= 90, good >= 75, fair >= 55,
    poor >= 35, otherwise unreadable.  This judges the *text*, not the
    scan image, and never rewrites anything.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    confidence_pct: float | None = None
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(
                confidence, (int, float)):
            raise ValueError("confidence must be a number (0-1 or 0-100)")
        if not 0 <= confidence <= 100:
            raise ValueError(
                f"confidence {confidence!r} is outside 0-100")
        confidence_pct = float(confidence) * 100 if confidence <= 1 \
            else float(confidence)

    stripped = text.strip()
    issues: list[dict] = []
    metrics = {
        "char_count": len(text),
        "word_count": len(stripped.split()) if stripped else 0,
        "line_count": len([ln for ln in text.splitlines() if ln.strip()]),
        "devanagari_chars": len(_DEVANAGARI_RE.findall(text)),
        "telugu_chars": len(_TELUGU_RE.findall(text)),
        "latin_chars": len(_LATIN_RE.findall(text)),
        "digit_chars": sum(ch.isdigit() for ch in text),
        "replacement_chars": text.count("\ufffd"),
        "private_use_chars": sum(
            1 for ch in text if unicodedata.category(ch) == "Co"),
        "control_chars": sum(
            1 for ch in text
            if unicodedata.category(ch) == "Cc" and ch not in "\n\t\r"),
        "orphan_combining_marks": len(_ORPHAN_MARK_RE.findall(text)),
        "confidence_percent": (round(confidence_pct, 1)
                               if confidence_pct is not None else None),
    }
    letters = (metrics["devanagari_chars"] + metrics["telugu_chars"]
               + metrics["latin_chars"])
    metrics["letter_count"] = letters
    non_space = sum(1 for ch in text if not ch.isspace())
    symbols = sum(1 for ch in text
                  if not ch.isspace() and not ch.isalnum()
                  and unicodedata.category(ch)[0] not in "LM")
    metrics["symbol_ratio"] = round(symbols / non_space, 3) if non_space else 0.0

    if not stripped:
        issues.append(_issue("empty_text", "Page has no OCR text at all.",
                             "error"))
        return {"score": 0, "grade": "unreadable", "issues": issues,
                "metrics": metrics}
    if UNREADABLE in text:
        issues.append(_issue(
            "unreadable_marker",
            "Page contains the unreadable-source marker.", "error"))

    score = 100.0
    if letters < 20:
        score -= 35
        issues.append(_issue(
            "very_little_text",
            f"Only {letters} letter(s) recognised on the page.", "error",
            count=letters))
    elif letters < 60:
        score -= 12
        issues.append(_issue(
            "little_text",
            f"Only {letters} letters recognised; check this is a "
            "title/blank page and not a failed scan.", count=letters))

    bad = (metrics["replacement_chars"] + metrics["private_use_chars"]
           + metrics["control_chars"])
    if bad:
        score -= min(40, bad * 4)
        issues.append(_issue(
            "garbage_characters",
            f"{bad} replacement/private-use/control character(s) in "
            "the OCR text.", "error" if bad >= 5 else "warning",
            count=bad))
    if metrics["orphan_combining_marks"]:
        count = metrics["orphan_combining_marks"]
        score -= min(25, count * 2)
        issues.append(_issue(
            "orphan_combining_marks",
            f"{count} combining mark(s) with no base letter: broken "
            "conjuncts/matras from OCR or extraction.", count=count))
    if metrics["symbol_ratio"] > 0.25:
        score -= 20
        issues.append(_issue(
            "high_symbol_ratio",
            f"{metrics['symbol_ratio']:.0%} of non-space characters "
            "are symbols/punctuation.", "error",
            symbol_ratio=metrics["symbol_ratio"]))
    elif metrics["symbol_ratio"] > 0.15:
        score -= 8
        issues.append(_issue(
            "high_symbol_ratio",
            f"{metrics['symbol_ratio']:.0%} of non-space characters "
            "are symbols/punctuation.",
            symbol_ratio=metrics["symbol_ratio"]))

    indic = metrics["devanagari_chars"] + metrics["telugu_chars"]
    if indic and metrics["latin_chars"] > indic:
        score -= 15
        issues.append(_issue(
            "mixed_script",
            "More Latin letters than Devanagari/Telugu on a page that "
            "should be Indic script.", count=metrics["latin_chars"]))
    elif indic and metrics["latin_chars"] > max(20, indic * 0.25):
        score -= 6
        issues.append(_issue(
            "mixed_script",
            "Substantial Latin text mixed into an Indic-script page.",
            count=metrics["latin_chars"]))

    repeated = _REPEATED_CHAR_RE.findall(text)
    if repeated:
        score -= min(15, len(repeated) * 5)
        issues.append(_issue(
            "repeated_characters",
            f"{len(repeated)} run(s) of 5+ identical characters.",
            count=len(repeated)))

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        tiny = sum(1 for ln in lines if len(ln) <= 2)
        if tiny >= len(lines) * 0.4:
            score -= 10
            issues.append(_issue(
                "fragmented_lines",
                f"{tiny} of {len(lines)} lines are 1-2 characters: "
                "the page may be fragmented or mostly noise.",
                count=tiny))

    if confidence_pct is not None:
        if confidence_pct < 50:
            issues.append(_issue(
                "low_ocr_confidence",
                f"OCR confidence is {confidence_pct:.0f}%.", "error",
                confidence_percent=round(confidence_pct, 1)))
        elif confidence_pct < 75:
            issues.append(_issue(
                "low_ocr_confidence",
                f"OCR confidence is {confidence_pct:.0f}%.",
                confidence_percent=round(confidence_pct, 1)))
        # Blend: text heuristics 60%, engine confidence 40%.
        score = 0.6 * score + 0.4 * confidence_pct

    score_int = max(0, min(100, round(score)))
    grade = ("excellent" if score_int >= 90 else
             "good" if score_int >= 75 else
             "fair" if score_int >= 55 else
             "poor" if score_int >= 35 else "unreadable")
    return {"score": score_int, "grade": grade, "issues": issues,
            "metrics": metrics}


def _chapter_numbering(chapter: Mapping) -> dict:
    """Gaps/duplicates/out-of-order among a chapter's verse numbers."""
    verses = chapter.get("verses") or []
    numbers = [_verse_number(v) for v in verses
               if isinstance(v, dict)]
    present = [n for n in numbers if n is not None]
    counts: dict[int, int] = {}
    for number in present:
        counts[number] = counts.get(number, 0) + 1
    duplicates = sorted(n for n, c in counts.items() if c > 1)
    gaps: list[int] = []
    if present:
        gaps = [n for n in range(min(present), max(present) + 1)
                if n not in counts]
    out_of_order = [present[i] for i in range(1, len(present))
                    if present[i] < present[i - 1]]
    return {"numbers": present, "gaps": gaps, "duplicates": duplicates,
            "out_of_order": out_of_order,
            "unnumbered": len(numbers) - len(present)}


def validate_segmentation(chapters: Any) -> dict:
    """Structural check of editor chapters; never raises for bad shape.

    Returns ``{ok, error_count, warning_count, issues}`` where each
    issue carries ``chapter_pos``/``verse_pos`` refs when applicable.
    Gaps are warnings (an excerpt may legitimately start mid-chapter);
    duplicate numbers/ids and empty verse text are errors.
    """
    issues: list[dict] = []
    if not isinstance(chapters, list):
        return {"ok": False, "error_count": 1, "warning_count": 0,
                "issues": [_issue(
                    "not_a_list",
                    "chapters must be a list of chapter dicts, got "
                    f"{type(chapters).__name__}", "error")]}
    if not chapters:
        issues.append(_issue("no_chapters", "Book has no chapters.",
                             "error"))
    seen_ids: dict[str, dict] = {}
    for chapter_pos, chapter in enumerate(chapters):
        if not isinstance(chapter, dict):
            issues.append(_issue(
                "chapter_not_a_dict",
                f"Chapter at position {chapter_pos} is not a dict.",
                "error", chapter_pos=chapter_pos))
            continue
        chapter_index = _chapter_index(chapter, chapter_pos)
        base = {"chapter_pos": chapter_pos, "chapter_index": chapter_index}
        if not _chapter_title(chapter):
            issues.append(_issue(
                "missing_chapter_title",
                f"Chapter {chapter_index} has no title.", **base))
        verses = chapter.get("verses")
        if verses is None:
            issues.append(_issue(
                "missing_verses",
                f"Chapter {chapter_index} has no 'verses' list.",
                "error", **base))
            continue
        if not isinstance(verses, list):
            issues.append(_issue(
                "verses_not_a_list",
                f"Chapter {chapter_index}: 'verses' is not a list.",
                "error", **base))
            continue
        if not verses:
            issues.append(_issue(
                "empty_chapter",
                f"Chapter {chapter_index} has no verses.", **base))
        numbering = _chapter_numbering(chapter)
        if numbering["gaps"]:
            issues.append(_issue(
                "verse_number_gap",
                f"Chapter {chapter_index} is missing verse "
                f"number(s) {numbering['gaps']}.",
                missing=numbering["gaps"], **base))
        if numbering["duplicates"]:
            issues.append(_issue(
                "duplicate_verse_number",
                f"Chapter {chapter_index} repeats verse number(s) "
                f"{numbering['duplicates']}.", "error",
                duplicates=numbering["duplicates"], **base))
        if numbering["out_of_order"]:
            issues.append(_issue(
                "verse_numbers_out_of_order",
                f"Chapter {chapter_index} verse numbers go backwards "
                f"at {numbering['out_of_order']}.",
                out_of_order=numbering["out_of_order"], **base))
        for verse_pos, verse in enumerate(verses):
            if not isinstance(verse, dict):
                issues.append(_issue(
                    "verse_not_a_dict",
                    f"Verse at position {verse_pos} in chapter "
                    f"{chapter_index} is not a dict.", "error",
                    verse_pos=verse_pos, **base))
                continue
            ref = _verse_ref(chapter_pos, chapter, verse_pos, verse)
            if not _verse_text(verse).strip():
                issues.append(_issue(
                    "empty_verse_text",
                    f"Chapter {chapter_index} verse at position "
                    f"{verse_pos} has no source text.", "error", **ref))
            if _verse_number(verse) is None:
                issues.append(_issue(
                    "missing_verse_number",
                    f"Chapter {chapter_index} verse at position "
                    f"{verse_pos} has no usable number.", **ref))
            verse_id = _verse_id(verse)
            if verse_id:
                if verse_id in seen_ids:
                    issues.append(_issue(
                        "duplicate_verse_id",
                        f"Verse id {verse_id!r} is used more than once; "
                        "checkpoint files would collide.", "error", **ref))
                else:
                    seen_ids[verse_id] = ref
    errors = sum(1 for i in issues if i["severity"] == "error")
    return {"ok": errors == 0, "error_count": errors,
            "warning_count": len(issues) - errors, "issues": issues}


def segmentation_preview(chapters: Any) -> dict:
    """Counts/gaps/duplicates preview for the preflight screen."""
    validation = validate_segmentation(chapters)
    chapter_rows: list[dict] = []
    gaps: list[dict] = []
    duplicates: list[dict] = []
    empty_chapters: list[int] = []
    verse_count = 0
    if isinstance(chapters, list):
        for chapter_pos, chapter in enumerate(chapters):
            if not isinstance(chapter, dict):
                continue
            verses = chapter.get("verses")
            verses = verses if isinstance(verses, list) else []
            verse_dicts = [v for v in verses if isinstance(v, dict)]
            verse_count += len(verses)
            numbering = _chapter_numbering(chapter)
            chapter_index = _chapter_index(chapter, chapter_pos)
            if not verses:
                empty_chapters.append(chapter_pos)
            if numbering["gaps"]:
                gaps.append({"chapter_pos": chapter_pos,
                             "chapter_index": chapter_index,
                             "missing": numbering["gaps"]})
            if numbering["duplicates"]:
                duplicates.append({"chapter_pos": chapter_pos,
                                   "chapter_index": chapter_index,
                                   "duplicates": numbering["duplicates"]})
            chapter_rows.append({
                "chapter_pos": chapter_pos,
                "chapter_index": chapter_index,
                "title": _chapter_title(chapter),
                "verse_count": len(verses),
                "first_verse_number": (numbering["numbers"][0]
                                       if numbering["numbers"] else None),
                "last_verse_number": (numbering["numbers"][-1]
                                      if numbering["numbers"] else None),
                "gaps": numbering["gaps"],
                "duplicates": numbering["duplicates"],
                "unnumbered_verses": numbering["unnumbered"],
                "empty_verses": sum(
                    1 for v in verse_dicts
                    if not _verse_text(v).strip()),
                "unreadable_verses": sum(
                    1 for v in verse_dicts
                    if _verse_text(v).strip() == UNREADABLE
                    or v.get("kind") == "unreadable"),
            })
    return {
        "ok": validation["ok"],
        "chapter_count": len(chapter_rows),
        "verse_count": verse_count,
        "chapters": chapter_rows,
        "gaps": gaps,
        "duplicates": duplicates,
        "empty_chapters": empty_chapters,
        "issues": validation["issues"],
    }


def _truthy(value: Any) -> bool | None:
    """True/False for recognisable flag values, None when absent/unclear."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "approved", "approve", "1"):
            return True
        if lowered in ("false", "no", "pending", "rejected", "0", ""):
            return False
    return None


def sample_gate_status(job: Mapping) -> dict:
    """Sample-first gate: may the full book run yet?

    Reads ``sample_approved`` / ``sample_approved_at`` (also nested
    ``sample: {approved, approved_at}``) from a job dict.  A timestamp
    alone counts as approval; an explicit ``False`` flag overrides a
    stale timestamp (approval was withdrawn).  ``sample_required:
    False`` (or ``require_sample: False``) disables the gate.
    """
    if not isinstance(job, Mapping):
        raise ValueError(
            f"job must be a dict, got {type(job).__name__}")
    sample = job.get("sample") if isinstance(job.get("sample"), Mapping) \
        else {}
    flag = _truthy(job.get("sample_approved"))
    if flag is None:
        flag = _truthy(sample.get("approved"))
    if flag is None:
        flag = _truthy(job.get("approved"))
    approved_at = (job.get("sample_approved_at")
                   or sample.get("approved_at")
                   or job.get("approved_at") or None)
    if approved_at is not None:
        approved_at = str(approved_at)
    required = _truthy(job.get("sample_required"))
    if required is None:
        required = _truthy(job.get("require_sample"))
    if required is None:
        required = _truthy(sample.get("required"))
    sample_required = True if required is None else required

    approved = bool(flag) or (flag is None and bool(approved_at))
    issues: list[dict] = []
    if approved and not approved_at:
        issues.append(_issue(
            "approved_without_timestamp",
            "Sample is marked approved but has no approval timestamp."))
    if flag is False and approved_at:
        issues.append(_issue(
            "approval_withdrawn",
            "Approval flag is off although an approval timestamp "
            "exists; treating the sample as not approved."))
    if not sample_required:
        status, can_run_full = "not_required", True
        reason = "Sample approval is not required for this job."
        next_action = "Run the full book."
    elif approved:
        status, can_run_full = "approved", True
        reason = "Sample was approved; the full book may run."
        next_action = "Run the full book (checkpoints are reused)."
    else:
        status, can_run_full = "awaiting_approval", False
        reason = ("Approve the sample before running the full book, "
                  "so a quality problem is caught on a few verses "
                  "instead of the whole book.")
        next_action = "Run/review the sample, then approve it."
    return {
        "approved": approved,
        "approved_at": approved_at,
        "sample_required": sample_required,
        "can_run_sample": True,
        "can_run_full": can_run_full,
        "blocked": not can_run_full,
        "status": status,
        "reason": reason,
        "next_action": next_action,
        "issues": issues,
    }


def approve_sample(job: Mapping, approved_at: Any = None,
                   approved_by: str | None = None) -> dict:
    """Return a copy of ``job`` with the sample marked approved.

    ``approved_at`` may be a datetime or ISO string; defaults to now
    (UTC).  The input job is not mutated.
    """
    if not isinstance(job, Mapping):
        raise ValueError(f"job must be a dict, got {type(job).__name__}")
    if approved_at is None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    elif isinstance(approved_at, datetime):
        stamp = approved_at.isoformat(timespec="seconds")
    elif isinstance(approved_at, str) and approved_at.strip():
        text = approved_at.strip()
        try:
            datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(
                f"approved_at {approved_at!r} is not an ISO timestamp")
        stamp = text
    else:
        raise ValueError(
            "approved_at must be a datetime or ISO timestamp string")
    updated = copy.deepcopy(dict(job))
    updated["sample_approved"] = True
    updated["sample_approved_at"] = stamp
    sample = updated.get("sample")
    if isinstance(sample, dict):
        sample["approved"] = True
        sample["approved_at"] = stamp
    if approved_by:
        updated["sample_approved_by"] = str(approved_by)
    return updated


# ---------------------------------------------------------------------------
# 2. Segmentation editor operations
# ---------------------------------------------------------------------------

def _join_distinct(values: Iterable[Any], separator: str) -> str:
    parts: list[str] = []
    for value in values:
        if isinstance(value, str) and value.strip() \
                and value.strip() not in parts:
            parts.append(value.strip())
    return separator.join(parts)


def merge_verses(chapters: list[dict], chapter_pos: int,
                 verse_positions: Iterable[int], *,
                 separator: str = "\n") -> list[dict]:
    """Merge consecutive verses of one chapter into the first of them.

    Source-text fields are joined with ``separator``; pratipadartha
    lists are concatenated and generated prose fields joined, so no
    completed field is silently dropped.  The merged verse keeps the
    first verse's id/number and records ``merged_from`` ids.
    """
    result = _require_chapters(chapters)
    chapter = _chapter_at(result, chapter_pos)
    try:
        positions = sorted(verse_positions)
    except TypeError:
        raise ValueError("verse_positions must be an iterable of ints")
    if len(positions) < 2:
        raise ValueError("merge_verses needs at least two verse positions")
    if len(set(positions)) != len(positions):
        raise ValueError(f"verse_positions has duplicates: {positions}")
    for pos in positions:
        _verse_at(chapter, chapter_pos, pos)
    if positions != list(range(positions[0], positions[-1] + 1)):
        raise ValueError(
            f"only consecutive verses can be merged, got {positions}")
    verses = chapter["verses"]
    selected = [verses[pos] for pos in positions]
    merged = copy.deepcopy(selected[0])
    for key in ("text", "devanagari", "source_text", "telugu",
                "translation"):
        if any(key in v for v in selected):
            merged[key] = _join_distinct(
                (v.get(key) for v in selected), separator)
    pratipadartha: list = []
    for verse in selected:
        value = verse.get("pratipadartha")
        if isinstance(value, list):
            pratipadartha.extend(copy.deepcopy(value))
    if pratipadartha or any("pratipadartha" in v for v in selected):
        merged["pratipadartha"] = pratipadartha
    for key in ("tatparyam", "summary", "vivaranam", "bhavam", "note"):
        if any(key in v for v in selected):
            merged[key] = _join_distinct(
                (v.get(key) for v in selected), "\n\n")
    for key in ("speaker_devanagari", "speaker_telugu", "speaker"):
        if any(key in v for v in selected):
            merged[key] = _join_distinct(
                (v.get(key) for v in selected), " / ")
    pages = [v["source_page"] for v in selected
             if _is_int(v.get("source_page"))]
    if pages:
        merged["source_page"] = min(pages)
    merged["merged_from"] = [_verse_id(v) for v in selected if _verse_id(v)]
    verses[positions[0]:positions[-1] + 1] = [merged]
    return result


def split_verse(chapters: list[dict], chapter_pos: int, verse_pos: int,
                marker: str | None = None, offset: int | None = None,
                *, keep_marker: bool = False) -> list[dict]:
    """Split one verse into two at ``marker`` or character ``offset``.

    Exactly one of ``marker``/``offset`` is required; the split is in
    the primary source text (``text``/``devanagari``/``source_text``).
    Generated meaning fields described the whole verse, so both halves
    have them cleared (and ``status`` reset to ``"pending"`` when
    present) instead of duplicating stale meanings; all other fields
    are preserved.  A ``telugu`` lipi field is re-derived from the
    Devanagari halves.  The second half gets no id/number yet -- call
    :func:`renumber_chapters` or assign them in the UI.
    """
    if (marker is None) == (offset is None):
        raise ValueError("split_verse needs exactly one of marker/offset")
    result = _require_chapters(chapters)
    chapter = _chapter_at(result, chapter_pos)
    verse = _verse_at(chapter, chapter_pos, verse_pos)
    key = _verse_text_key(verse)
    if key is None or not _verse_text(verse).strip():
        raise ValueError(
            f"verse at chapter {chapter_pos} position {verse_pos} "
            "has no source text to split")
    text = verse[key]
    if marker is not None:
        if not isinstance(marker, str) or not marker:
            raise ValueError("marker must be a non-empty string")
        at = text.find(marker)
        if at < 0:
            raise ValueError(f"marker {marker!r} not found in verse text")
        first, second = text[:at], text[at if keep_marker
                                        else at + len(marker):]
    else:
        if not _is_int(offset) or not 0 < offset < len(text):
            raise ValueError(
                f"offset {offset!r} must be between 1 and "
                f"{len(text) - 1} for this verse text")
        first, second = text[:offset], text[offset:]
    first, second = first.strip(), second.strip()
    if not first or not second:
        raise ValueError(
            "split would produce an empty verse; choose a marker/"
            "offset inside the verse text")
    halves = []
    for part in (first, second):
        half = copy.deepcopy(verse)
        half[key] = part
        if key in ("devanagari", "source_text") \
                and half.get("source_text") not in (None, ""):
            half["source_text"] = part
        if "telugu" in half and key == "devanagari":
            half["telugu"] = devanagari_to_telugu(part)
        for generated in _GENERATED_KEYS:
            if generated in half:
                half[generated] = [] if generated == "pratipadartha" else ""
        if "translation" in half and key != "text":
            half["translation"] = ""
        if "status" in half:
            half["status"] = "pending"
        halves.append(half)
    if _verse_id(verse):
        halves[1]["split_from"] = _verse_id(verse)
    for id_key in ("id", "verse_id", "number", "verse_number",
                   "global_index"):
        halves[1].pop(id_key, None)
    chapter["verses"][verse_pos:verse_pos + 1] = halves
    return result


def move_verse(chapters: list[dict], from_chapter_pos: int,
               verse_pos: int, to_chapter_pos: int,
               to_verse_pos: int | None = None) -> list[dict]:
    """Move a verse to another chapter (or within its own chapter).

    ``to_verse_pos`` is the insertion position in the target chapter
    *after* removal when moving within one chapter; ``None`` appends.
    All verse fields are preserved; ``chapter_index`` is updated when
    present.  Numbers are left alone -- renumber explicitly if wanted.
    """
    result = _require_chapters(chapters)
    source = _chapter_at(result, from_chapter_pos)
    target = _chapter_at(result, to_chapter_pos)
    verse = _verse_at(source, from_chapter_pos, verse_pos)
    target_verses = target.setdefault("verses", [])
    limit = len(target_verses) - (1 if source is target else 0)
    if to_verse_pos is None:
        insert_at = limit
    elif _is_int(to_verse_pos) and 0 <= to_verse_pos <= limit:
        insert_at = to_verse_pos
    else:
        raise ValueError(
            f"to_verse_pos {to_verse_pos!r} is out of range "
            f"(0-{limit} for the target chapter)")
    moved = source["verses"].pop(verse_pos)
    if "chapter_index" in moved:
        moved["chapter_index"] = _chapter_index(target, to_chapter_pos)
    target_verses.insert(insert_at, moved)
    return result


def rename_chapter(chapters: list[dict], chapter_pos: int, title: str,
                   *, title_key: str | None = None) -> list[dict]:
    """Rename a chapter, writing the title field that fits its shape.

    Plain ``{title, verses}`` chapters get ``title``; checkpoint
    chapters get ``title_devanagari`` for a Devanagari title and
    ``title_telugu`` otherwise.  Pass ``title_key`` to force a field.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    result = _require_chapters(chapters)
    chapter = _chapter_at(result, chapter_pos)
    if title_key is not None:
        if not isinstance(title_key, str) or not title_key:
            raise ValueError("title_key must be a non-empty string")
        key = title_key
    elif "title" in chapter or not any(
            k in chapter for k in _TITLE_KEYS):
        key = "title"
    elif _DEVANAGARI_RE.search(title) and "title_devanagari" in chapter:
        key = "title_devanagari"
    elif "title_telugu" in chapter:
        key = "title_telugu"
    elif "title_source" in chapter:
        key = "title_source"
    else:
        key = "title"
    chapter[key] = title.strip()
    return result


def renumber_chapters(chapters: list[dict], *, start: int = 1,
                      verse_start: int = 1,
                      renumber_verses: bool = True) -> list[dict]:
    """Sequential chapter (and per-chapter verse) numbers, in order.

    Text and all other fields -- including stable verse ``id`` values
    used as checkpoint keys -- are preserved.  ``global_index`` is
    resequenced across the book when present on a verse.
    """
    for name, value in (("start", start), ("verse_start", verse_start)):
        if not _is_int(value) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    result = _require_chapters(chapters)
    global_index = 1
    for chapter_pos, chapter in enumerate(result):
        number = start + chapter_pos
        wrote = False
        for key in ("index", "chapter_index", "number"):
            if key in chapter:
                chapter[key] = number
                wrote = True
        if not wrote:
            chapter["index"] = number
        for verse_pos, verse in enumerate(chapter.get("verses") or []):
            if renumber_verses:
                verse_number = verse_start + verse_pos
                wrote_verse = False
                for key in ("number", "verse_number"):
                    if key in verse:
                        verse[key] = str(verse_number) \
                            if isinstance(verse[key], str) else verse_number
                        wrote_verse = True
                if not wrote_verse:
                    verse["number"] = str(verse_number)
            if "chapter_index" in verse:
                verse["chapter_index"] = number
            if "global_index" in verse:
                verse["global_index"] = global_index
            global_index += 1
    return result


# ---------------------------------------------------------------------------
# 3. OCR correction studio
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\S+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def diff_edits(raw: str, corrected: str) -> list[dict]:
    """Token-level edits turning ``raw`` into ``corrected``.

    Each edit is ``{id, kind: replace|insert|delete, raw, corrected,
    raw_tokens, corrected_tokens, raw_start, raw_end, corrected_start,
    corrected_end, context_before, context_after}`` with token indexes
    (end exclusive), ready for an accept/reject list in the UI.
    """
    if not isinstance(raw, str) or not isinstance(corrected, str):
        raise ValueError("raw and corrected must be strings")
    raw_tokens, corrected_tokens = _tokens(raw), _tokens(corrected)
    matcher = SequenceMatcher(a=raw_tokens, b=corrected_tokens,
                              autojunk=False)
    edits: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        edits.append({
            "id": f"e{len(edits) + 1}",
            "kind": tag,
            "raw": " ".join(raw_tokens[i1:i2]),
            "corrected": " ".join(corrected_tokens[j1:j2]),
            "raw_tokens": raw_tokens[i1:i2],
            "corrected_tokens": corrected_tokens[j1:j2],
            "raw_start": i1, "raw_end": i2,
            "corrected_start": j1, "corrected_end": j2,
            "context_before": " ".join(raw_tokens[max(0, i1 - 3):i1]),
            "context_after": " ".join(raw_tokens[i2:i2 + 3]),
        })
    return edits


def apply_accepted_edits(raw: str, edits: Iterable[Mapping],
                         accepted_ids: Iterable[str]) -> str:
    """Apply only the accepted edits from :func:`diff_edits` to ``raw``.

    Untouched line breaks are preserved; spacing around an applied
    edit is normalised to single spaces.  Unknown accepted ids, edits
    that do not match ``raw``, and overlapping edits raise ValueError
    instead of silently producing wrong text.
    """
    if not isinstance(raw, str):
        raise ValueError("raw must be a string")
    edit_list = list(edits)
    accepted = set(accepted_ids)
    known = {str(e.get("id")) for e in edit_list if isinstance(e, Mapping)}
    unknown = accepted - known
    if unknown:
        raise ValueError(f"unknown edit id(s): {sorted(unknown)}")
    # Token spans with their preceding whitespace, so untouched text
    # (including verse line breaks) round-trips exactly.
    spans = [(m.group(), m.start(), m.end())
             for m in _TOKEN_RE.finditer(raw)]
    tokens = [span[0] for span in spans]
    prefixes = []
    previous_end = 0
    for _token, start, end in spans:
        prefixes.append(raw[previous_end:start])
        previous_end = end
    trailing = raw[previous_end:]

    chosen = []
    for edit in edit_list:
        if not isinstance(edit, Mapping) or str(edit.get("id")) not in accepted:
            continue
        try:
            start, end = int(edit["raw_start"]), int(edit["raw_end"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"edit {edit.get('id')!r} has no token span")
        if not 0 <= start <= end <= len(tokens):
            raise ValueError(
                f"edit {edit.get('id')!r} span {start}-{end} is outside "
                f"the raw text ({len(tokens)} tokens)")
        expected = edit.get("raw_tokens")
        if expected is not None and list(expected) != tokens[start:end]:
            raise ValueError(
                f"edit {edit.get('id')!r} does not match the raw text "
                f"at tokens {start}-{end}")
        replacement = edit.get("corrected_tokens")
        if replacement is None:
            replacement = _tokens(str(edit.get("corrected") or ""))
        chosen.append((start, end, [str(t) for t in replacement],
                       str(edit.get("id"))))
    chosen.sort(key=lambda item: (item[0], item[1]))
    for (s1, e1, _r1, id1), (s2, _e2, _r2, id2) in zip(chosen, chosen[1:]):
        if s2 < e1 or (s2 == s1 and e1 > s1):
            raise ValueError(f"edits {id1!r} and {id2!r} overlap")

    pieces: list[str] = []
    cursor = 0
    for start, end, replacement, _edit_id in chosen:
        for index in range(cursor, start):
            pieces.append(prefixes[index] + tokens[index])
        if replacement:
            # Keep the whitespace that preceded the replaced/deleted
            # span; an insert at the very start gets no leading space.
            lead = prefixes[start] if start < len(tokens) else (
                " " if pieces and not pieces[-1].endswith((" ", "\n"))
                else "")
            if start == 0 and end == 0:
                lead = prefixes[0] if tokens else ""
            pieces.append(lead + " ".join(replacement))
            if start == end and start < len(tokens) \
                    and not prefixes[start]:
                pieces.append(" ")
        cursor = max(cursor, end)
    for index in range(cursor, len(tokens)):
        pieces.append(prefixes[index] + tokens[index])
    result = "".join(pieces)
    if cursor <= len(tokens) and (not chosen or chosen[-1][1] < len(tokens)
                                  or not chosen[-1][2]):
        result += trailing
    if chosen and chosen[0][0] == 0 and not chosen[0][2]:
        result = result.lstrip()
    return result


# -- custom dictionary -------------------------------------------------------

_ENTRY_ALIASES = {
    "term": ("term", "word", "preferred", "canonical", "name", "source"),
    "replacement": ("replacement", "correct", "correction", "preferred_form"),
    "meaning": ("meaning", "gloss", "definition", "telugu", "translation"),
    "variants": ("variants", "variant", "aliases", "alias", "spellings"),
    "note": ("note", "notes", "comment"),
}
_ALIAS_TO_FIELD = {alias: field for field, aliases in _ENTRY_ALIASES.items()
                   for alias in aliases}


def _normalise_entry(entry: Any, where: str) -> dict:
    if isinstance(entry, str):
        entry = {"term": entry}
    if not isinstance(entry, Mapping):
        raise ValueError(f"{where}: dictionary entry is not an object")
    normalised: dict[str, Any] = {"term": "", "replacement": "",
                                  "meaning": "", "variants": [],
                                  "note": ""}
    for key, value in entry.items():
        field = _ALIAS_TO_FIELD.get(str(key).strip().lower())
        if field is None or value is None:
            continue
        if field == "variants":
            if isinstance(value, str):
                parts = re.split(r"[;|]", value)
            elif isinstance(value, Iterable):
                parts = [str(v) for v in value]
            else:
                raise ValueError(f"{where}: variants must be a list")
            normalised["variants"] = [p.strip() for p in parts if p.strip()]
        else:
            normalised[field] = str(value).strip()
    if not normalised["term"]:
        raise ValueError(f"{where}: dictionary entry has no term")
    normalised["variants"] = [
        v for v in normalised["variants"]
        if v.casefold() != normalised["term"].casefold()]
    return normalised


def _normalise_entries(entries: Any) -> list[dict]:
    if isinstance(entries, Mapping):
        container = None
        for key in ("entries", "dictionary", "terms", "glossary"):
            if key in entries:
                container = entries[key]
                break
        if container is not None:
            return _normalise_entries(container)
        normalised = []
        for term, value in entries.items():
            if isinstance(value, Mapping):
                normalised.append(_normalise_entry(
                    {"term": term, **value}, f"entry {term!r}"))
            else:
                normalised.append(_normalise_entry(
                    {"term": term, "meaning": value}, f"entry {term!r}"))
        return _check_duplicate_terms(normalised)
    if isinstance(entries, (list, tuple)):
        return _check_duplicate_terms([
            _normalise_entry(entry, f"entry {index + 1}")
            for index, entry in enumerate(entries)])
    raise ValueError(
        "dictionary entries must be a list or an object mapping "
        "term -> meaning")


def _check_duplicate_terms(entries: list[dict]) -> list[dict]:
    seen: set[str] = set()
    for entry in entries:
        folded = entry["term"].casefold()
        if folded in seen:
            raise ValueError(
                f"duplicate dictionary term {entry['term']!r}")
        seen.add(folded)
    return entries


def parse_custom_dictionary(text: str,
                            format: str | None = None) -> list[dict]:
    """Parse a custom dictionary from CSV or JSON text.

    Returns normalised entries ``[{term, replacement, meaning,
    variants, note}]``.  CSV may have a header row (term / replacement
    / meaning / variants / note, aliases accepted); headerless rows
    are positional in that order, variants separated by ``;`` or ``|``.
    JSON may be a list of entries, a ``term -> meaning`` object, or
    ``{"entries": [...]}``.  ``format`` is ``"csv"``/``"json"`` or
    None to auto-detect.  Malformed input raises ValueError.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("dictionary text is empty")
    fmt = format.lower() if isinstance(format, str) else None
    if fmt not in (None, "csv", "json"):
        raise ValueError(f"format must be 'csv' or 'json', got {format!r}")
    if fmt is None:
        fmt = "json" if text.lstrip()[:1] in "[{" else "csv"
    if fmt == "json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid dictionary JSON: {exc}") from exc
        return _normalise_entries(data)

    rows = [row for row in csv.reader(io.StringIO(text))
            if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("dictionary CSV has no rows")
    header = [cell.strip().lower() for cell in rows[0]]
    fields: list[str | None]
    if any(cell in _ALIAS_TO_FIELD for cell in header):
        fields = [_ALIAS_TO_FIELD.get(cell) for cell in header]
        if "term" not in fields:
            raise ValueError(
                "dictionary CSV header has no term/word column")
        rows = rows[1:]
    else:
        fields = ["term", "replacement", "meaning", "variants", "note"]
    entries = []
    for index, row in enumerate(rows):
        if len(row) > len(fields):
            raise ValueError(
                f"dictionary CSV row {index + 1} has {len(row)} "
                f"columns, expected at most {len(fields)}")
        raw = {field: cell for field, cell in zip(fields, row)
               if field is not None}
        entries.append(_normalise_entry(
            raw, f"dictionary CSV row {index + 1}"))
    if not entries:
        raise ValueError("dictionary CSV has a header but no entries")
    return _check_duplicate_terms(entries)


def serialize_custom_dictionary(entries: Any,
                               format: str = "csv") -> str:
    """Serialise dictionary entries to CSV (with header) or JSON text.

    Accepts the same shapes as :func:`parse_custom_dictionary` input
    entries, so parse -> serialize -> parse round-trips.
    """
    fmt = format.lower() if isinstance(format, str) else ""
    if fmt not in ("csv", "json"):
        raise ValueError(f"format must be 'csv' or 'json', got {format!r}")
    normalised = _normalise_entries(entries)
    if fmt == "json":
        return json.dumps(normalised, ensure_ascii=False, indent=2) + "\n"
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["term", "replacement", "meaning", "variants", "note"])
    for entry in normalised:
        writer.writerow([entry["term"], entry["replacement"],
                         entry["meaning"], ";".join(entry["variants"]),
                         entry["note"]])
    return buffer.getvalue()


def import_custom_dictionary(text: str,
                             format: str | None = None) -> list[dict]:
    """Alias for :func:`parse_custom_dictionary` (UI import wording)."""
    return parse_custom_dictionary(text, format=format)


def export_custom_dictionary(entries: Any, format: str = "csv") -> str:
    """Alias for :func:`serialize_custom_dictionary` (UI export wording)."""
    return serialize_custom_dictionary(entries, format=format)


# -- terminology consistency -------------------------------------------------

_PUNCT_STRIP = "।॥|.,;:!?()[]{}\"'“”‘’«»-–—*_/\\"
_FOLD_TABLE = str.maketrans({
    "\u200c": "", "\u200d": "", "ँ": "ं", "ఁ": "ం",
    "ऱ": "र", "ఱ": "ర", "\u093c": "", "\u0c3c": "",
})


def _fold(term: str) -> str:
    folded = term.casefold()
    for nasal in ("ङ्", "ञ्", "ఙ్", "ఞ్"):
        folded = folded.replace(nasal, "ं" if nasal[0] < "ఀ" else "ం")
    return folded.translate(_FOLD_TABLE).strip(_PUNCT_STRIP)


def _edit_distance(a: str, b: str, limit: int = 2) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _glossary_terms(glossary: Any) -> list[dict]:
    """Canonical terms + known variants from any glossary shape.

    An entry with a ``replacement`` means ``term`` is a wrong/variant
    spelling of the replacement, so the replacement is canonical.
    """
    if glossary is None:
        return []
    entries = _normalise_entries(glossary)
    terms = []
    for entry in entries:
        if entry["replacement"]:
            canonical = entry["replacement"]
            variants = [entry["term"], *entry["variants"]]
        else:
            canonical = entry["term"]
            variants = list(entry["variants"])
        terms.append({"term": canonical, "meaning": entry["meaning"],
                      "variants": [v for v in variants
                                   if _fold(v) != _fold(canonical)]})
    return terms


def _located_texts(texts: Any) -> list[tuple[dict, str]]:
    """Normalise texts input to (location-dict, text) pairs."""
    if isinstance(texts, str):
        return [({"text_index": 0}, texts)]
    if isinstance(texts, Iterable):
        located = []
        for index, item in enumerate(texts):
            if isinstance(item, str):
                located.append(({"text_index": index}, item))
            elif isinstance(item, Mapping):
                parts = [str(item[key]) for key in
                         ("text", "tatparyam", "vivaranam", "summary",
                          "bhavam", "translation", "telugu")
                         if isinstance(item.get(key), str)]
                located.append(({"text_index": index}, "\n".join(parts)))
            else:
                raise ValueError(
                    "texts must be a string or an iterable of strings/"
                    "dicts")
        return located
    raise ValueError("texts must be a string or an iterable of strings")


def _term_variant_issues(located: list[tuple[dict, str]],
                         glossary: Any,
                         min_similarity: float) -> tuple[list[dict], int]:
    terms = _glossary_terms(glossary)
    canonical_folded = {_fold(t["term"]) for t in terms}
    # Token inventory across all texts, with locations.
    # folded form -> surface spelling -> {text_index: count}
    token_surfaces: dict[str, dict[str, dict[int, int]]] = {}
    for location, text in located:
        index = location["text_index"]
        for token in _tokens(text):
            surface = token.strip(_PUNCT_STRIP)
            if not surface:
                continue
            per_surface = token_surfaces.setdefault(_fold(surface), {})
            per_text = per_surface.setdefault(surface, {})
            per_text[index] = per_text.get(index, 0) + 1

    issues: list[dict] = []
    for term in terms:
        canonical = term["term"]
        canonical_folded_term = _fold(canonical)
        explicit = {_fold(v): v for v in term["variants"]}
        found: dict[str, dict] = {}

        def record(variant_surface: str, folded: str, is_explicit: bool,
                   similarity: float) -> None:
            per_text = token_surfaces.get(folded, {}).get(
                variant_surface, {})
            if not per_text:  # explicit spelling seen under another form
                for surface_map in token_surfaces.get(folded, {}).values():
                    for i, c in surface_map.items():
                        per_text = {**per_text, i: per_text.get(i, 0) + c}
            locations = [{"text_index": i, "count": c}
                         for i, c in sorted(per_text.items())]
            found[(folded, variant_surface)] = {
                "code": "term_variant",
                "severity": "warning",
                "message": f"{variant_surface!r} looks like a variant "
                           f"spelling of {canonical!r}.",
                "term": canonical,
                "variant": variant_surface,
                "explicit": is_explicit,
                "similarity": round(similarity, 3),
                "count": sum(per_text.values()),
                "locations": locations,
            }

        if " " in canonical.strip():
            # Phrase term: exact canonical/variant phrase counts only.
            for folded_variant, surface in explicit.items():
                count = 0
                locations = []
                for location, text in located:
                    hits = text.casefold().count(surface.casefold())
                    if hits:
                        count += hits
                        locations.append(
                            {"text_index": location["text_index"],
                             "count": hits})
                if count:
                    found[(folded_variant, surface)] = {
                        "code": "term_variant", "severity": "warning",
                        "message": f"{surface!r} is a variant spelling "
                                   f"of {canonical!r}.",
                        "term": canonical, "variant": surface,
                        "explicit": True, "similarity": 1.0,
                        "count": count, "locations": locations}
            issues.extend(found.values())
            continue

        for folded, surfaces in token_surfaces.items():
            if folded == canonical_folded_term:
                # Same folded form but a different surface spelling
                # (anusvara/nukta/ZWJ difference) is still a variant.
                for surface in surfaces:
                    if surface != canonical:
                        record(surface, folded,
                               surface in term["variants"], 1.0)
                continue
            if folded in explicit:
                for surface in surfaces:
                    record(surface, folded, True, 1.0)
                continue
            if folded in canonical_folded:
                continue  # it is another canonical term, not a variant
            if len(canonical_folded_term) < 4 or len(folded) < 4:
                continue
            # Inflected forms (canonical + suffix) are not misspellings.
            if folded.startswith(canonical_folded_term) or \
                    canonical_folded_term.startswith(folded):
                continue
            # A different initial letter is usually a different word
            # (ధర్మము vs కర్మము), not a spelling variant; known
            # initial-letter variants belong in explicit variants.
            if folded[0] != canonical_folded_term[0]:
                continue
            distance = _edit_distance(canonical_folded_term, folded)
            limit = 1 if len(canonical_folded_term) < 6 else 2
            if distance > limit:
                continue
            similarity = 1 - distance / max(len(canonical_folded_term),
                                            len(folded))
            if similarity >= min_similarity:
                for surface in surfaces:
                    record(surface, folded, False, similarity)
        # Explicit variants whose folded form never tokenised (e.g.
        # they contain punctuation) still get a phrase count.
        for folded_variant, surface in explicit.items():
            if any(key[0] == folded_variant for key in found) \
                    or " " not in surface:
                continue
            count, locations = 0, []
            for location, text in located:
                hits = text.casefold().count(surface.casefold())
                if hits:
                    count += hits
                    locations.append({"text_index": location["text_index"],
                                      "count": hits})
            if count:
                found[(folded_variant, surface)] = {
                    "code": "term_variant", "severity": "warning",
                    "message": f"{surface!r} is a variant spelling of "
                               f"{canonical!r}.",
                    "term": canonical, "variant": surface,
                    "explicit": True, "similarity": 1.0,
                    "count": count, "locations": locations}
        issues.extend(found.values())
    issues.sort(key=lambda i: (i["term"], i["variant"]))
    return issues, len(terms)


def terminology_consistency(texts: Any, glossary: Any,
                            *, min_similarity: float = 0.82) -> dict:
    """Find variant spellings of glossary terms/names in ``texts``.

    ``texts`` is a string or iterable of strings (dicts with text-like
    fields also work).  ``glossary`` accepts a ``term -> meaning``
    dict, entry list, or custom-dictionary entries (a ``replacement``
    makes ``term`` a known variant).  Explicit variants always count;
    near spellings (small edit distance) are reported as probable
    variants.  Inflected forms sharing the term as a prefix are not
    flagged.
    """
    if not 0 < min_similarity <= 1:
        raise ValueError("min_similarity must be between 0 and 1")
    located = _located_texts(texts)
    issues, terms_checked = _term_variant_issues(
        located, glossary, min_similarity)
    return {"ok": not issues, "terms_checked": terms_checked,
            "text_count": len(located), "issue_count": len(issues),
            "issues": issues}


# ---------------------------------------------------------------------------
# 6. Whole-book consistency checker
# ---------------------------------------------------------------------------

_SCRIPT_RANGES = (
    ("devanagari", "\u0900", "\u097f"),
    ("bengali", "\u0980", "\u09ff"),
    ("gurmukhi", "\u0a00", "\u0a7f"),
    ("gujarati", "\u0a80", "\u0aff"),
    ("oriya", "\u0b00", "\u0b7f"),
    ("tamil", "\u0b80", "\u0bff"),
    ("telugu", "\u0c00", "\u0c7f"),
    ("kannada", "\u0c80", "\u0cff"),
    ("malayalam", "\u0d00", "\u0d7f"),
    ("latin", "A", "z"),
)


def _script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for char in text:
        if not char.isalpha():
            continue
        for name, low, high in _SCRIPT_RANGES:
            if low <= char <= high and (name != "latin"
                                        or char.isascii()):
                counts[name] = counts.get(name, 0) + 1
                break
        else:
            counts["other"] = counts.get("other", 0) + 1
    return counts


def _field_text(verse: Mapping, field: str) -> str:
    if field == "vivaranam":
        value = verse.get("vivaranam") or verse.get("summary") or ""
    else:
        value = verse.get(field) or ""
    return value if isinstance(value, str) else str(value)


def _pratipadartha_problem(verse: Mapping) -> str | None:
    """None when pratipadartha is complete, else a short reason."""
    value = verse.get("pratipadartha")
    if isinstance(value, str):
        return None if value.strip() else "missing"
    if not isinstance(value, list) or not value:
        return "missing"
    for entry in value:
        if isinstance(entry, Mapping):
            word = entry.get("word") or entry.get("word_telugu") or ""
            meaning = entry.get("meaning") or \
                entry.get("meaning_telugu") or ""
            if not str(word).strip() or not str(meaning).strip():
                return "incomplete_entry"
        elif not str(entry).strip():
            return "incomplete_entry"
    return None


def check_book(chapters: Any, glossary: Any = None) -> dict:
    """Whole-book consistency report (JSON-serialisable).

    Checks field completeness (pratipadartha / tatparyam / vivaranam
    [``summary``] / bhavam; prose paragraphs check ``translation``
    instead, unreadable verses are counted, not faulted), verse-number
    gaps/duplicates, non-Telugu script inside Telugu fields, and --
    when ``glossary`` is given -- term spelling variants.  Every issue
    carries chapter/verse refs.
    """
    validation = validate_segmentation(chapters)
    issues: list[dict] = list(validation["issues"])
    missing_fields = {"pratipadartha": 0, "tatparyam": 0,
                      "vivaranam": 0, "bhavam": 0, "translation": 0}
    verse_count = complete = unreadable = prose_count = 0
    located: list[tuple[dict, str]] = []
    located_refs: list[dict] = []

    chapter_list = chapters if isinstance(chapters, list) else []
    for chapter_pos, chapter in enumerate(chapter_list):
        if not isinstance(chapter, dict):
            continue
        verses = chapter.get("verses")
        if not isinstance(verses, list):
            continue
        for verse_pos, verse in enumerate(verses):
            if not isinstance(verse, dict):
                continue
            verse_count += 1
            ref = _verse_ref(chapter_pos, chapter, verse_pos, verse)
            label = (f"Chapter {ref['chapter_index']} verse "
                     f"{ref['verse_number'] if ref['verse_number'] is not None else verse_pos + 1}")
            is_unreadable = (
                verse.get("kind") == "unreadable"
                or verse.get("status") == "unreadable"
                or _verse_text(verse).strip() == UNREADABLE)
            is_prose = verse.get("kind") in ("paragraph", "prose") or (
                verse.get("source_language") in ("hindi", "english")
                and "translation" in verse)
            verse_complete = True
            if is_unreadable:
                unreadable += 1
                verse_complete = False
            elif is_prose:
                prose_count += 1
                translation = _field_text(verse, "translation") or \
                    _field_text(verse, "telugu")
                if not translation.strip():
                    missing_fields["translation"] += 1
                    verse_complete = False
                    issues.append(_issue(
                        "missing_translation",
                        f"{label} has no Telugu translation.",
                        "error", field="translation", **ref))
            else:
                problem = _pratipadartha_problem(verse)
                if problem == "missing":
                    missing_fields["pratipadartha"] += 1
                    verse_complete = False
                    issues.append(_issue(
                        "missing_pratipadartha",
                        f"{label} has no pratipadartha.", "error",
                        field="pratipadartha", **ref))
                elif problem == "incomplete_entry":
                    verse_complete = False
                    issues.append(_issue(
                        "incomplete_pratipadartha_entry",
                        f"{label} has a pratipadartha entry with an "
                        "empty word or meaning.", "error",
                        field="pratipadartha", **ref))
                for field in ("tatparyam", "vivaranam", "bhavam"):
                    if not _field_text(verse, field).strip():
                        missing_fields[field] += 1
                        verse_complete = False
                        issues.append(_issue(
                            f"missing_{field}",
                            f"{label} has no {field}.", "error",
                            field=field, **ref))
            if verse_complete:
                complete += 1

            # Telugu-field script + placeholder checks.
            telugu_fields: list[tuple[str, str]] = []
            pratipadartha = verse.get("pratipadartha")
            if isinstance(pratipadartha, list):
                for entry in pratipadartha:
                    if isinstance(entry, Mapping):
                        for sub in ("word", "meaning"):
                            value = entry.get(sub) or entry.get(
                                f"{sub}_telugu") or ""
                            if isinstance(value, str) and value.strip():
                                telugu_fields.append(
                                    (f"pratipadartha.{sub}", value))
            for field in ("tatparyam", "vivaranam", "bhavam",
                          "translation", "telugu"):
                value = _field_text(verse, field)
                if value.strip() and value.strip() != UNREADABLE:
                    telugu_fields.append((field, value))
            seen_fields: set[str] = set()
            for field, value in telugu_fields:
                if _PLACEHOLDER in value and field not in seen_fields:
                    seen_fields.add(field)
                    issues.append(_issue(
                        "placeholder_meaning",
                        f"{label} {field} still contains the "
                        "placeholder meaning.", "error",
                        field=field, **ref))
                counts = _script_counts(value)
                non_telugu = {name: count for name, count in counts.items()
                              if name != "telugu"}
                if not non_telugu or field in seen_fields:
                    continue
                seen_fields.add(field)
                if not counts.get("telugu"):
                    issues.append(_issue(
                        "field_not_telugu",
                        f"{label} {field} contains no Telugu script "
                        f"(found {sorted(non_telugu)}).", "error",
                        field=field, scripts=non_telugu, **ref))
                else:
                    issues.append(_issue(
                        "non_telugu_script_in_field",
                        f"{label} {field} mixes "
                        f"{sorted(non_telugu)} script into Telugu text.",
                        field=field, scripts=non_telugu, **ref))

            if glossary is not None and not is_unreadable:
                text = "\n".join(
                    _field_text(verse, field)
                    for field in ("tatparyam", "vivaranam", "bhavam",
                                  "translation"))
                if text.strip():
                    located.append(({"text_index": len(located)}, text))
                    located_refs.append(ref)

    term_issues: list[dict] = []
    if glossary is not None and located:
        raw_term_issues, _terms = _term_variant_issues(located, glossary,
                                                       0.82)
        for term_issue in raw_term_issues:
            refs = [located_refs[loc["text_index"]]
                    for loc in term_issue["locations"]
                    if loc["text_index"] < len(located_refs)]
            term_issue = {**term_issue, "refs": refs}
            term_issues.append(term_issue)
            issues.append(term_issue)

    issues.sort(key=lambda i: (
        i.get("chapter_pos", 10 ** 9), i.get("verse_pos", 10 ** 9),
        i["code"], str(i.get("field", ""))))
    counts_by_code: dict[str, int] = {}
    for issue in issues:
        counts_by_code[issue["code"]] = \
            counts_by_code.get(issue["code"], 0) + 1
    errors = sum(1 for i in issues if i["severity"] == "error")
    checked = verse_count - unreadable
    summary = {
        "chapter_count": len([c for c in chapter_list
                              if isinstance(c, dict)]),
        "verse_count": verse_count,
        "complete_verse_count": complete,
        "incomplete_verse_count": checked - complete,
        "unreadable_count": unreadable,
        "prose_count": prose_count,
        "missing_fields": missing_fields,
        "field_completeness_percent": {
            field: (round(100 * (1 - missing / checked), 1)
                    if checked else 100.0)
            for field, missing in missing_fields.items()},
        "issue_count": len(issues),
        "error_count": errors,
        "warning_count": len(issues) - errors,
        "counts_by_code": counts_by_code,
    }
    return {"ok": errors == 0, "summary": summary, "issues": issues,
            "term_variants": term_issues,
            "preview": segmentation_preview(chapters)}
