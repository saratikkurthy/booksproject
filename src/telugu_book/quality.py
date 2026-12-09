"""Automatic quality flags for generated verses.

Flags are deliberately generic (any Sanskrit/Hindi book): they catch
mechanical failure classes -- missing/placeholder fields, tautologies,
grammar labels, word-list tatparyam, copied vivaranam, damaged source --
so only suspicious verses need a denser-model re-run or human review.
They cannot prove a meaning is correct; an unflagged verse can still be
wrong, and a flagged verse is only suspicious, not certainly wrong.
"""
from __future__ import annotations

import difflib
import math
import re

from .models import Verse
from .prose_text import (
    garbled_transcript_issue, has_repetition_loop, is_tiny_noncontent,
    is_very_short_source, translation_length_issue)
from .pdf_pages import extraction_damage
from .transliteration import contains_telugu, word_count

PLACEHOLDER = "అర్థం తయారుకాలేదు"
_GRAMMAR_LABELS = (
    "కృత్", "క్రియా", "ప్రత్యయం", "వ్యాకరణ", "సంజ్ఞ",
    "కర్మధారయ", "karmadharaya", "grammar label",
)
# Flags a denser model cannot fix by regenerating meanings: the source
# itself needs attention, so these go straight to human review.
SOURCE_FLAGS = {"unreadable source", "source extraction damage",
                "doubtful reading note", "source repetition loop",
                "garbled transcript source"}
# A short bhavam is fixed by the dedicated Regenerate bhavam action,
# never by regenerating the whole verse: existing completed verses keep
# their bhavam on ordinary Resume until that button is clicked.
NON_RERUN_FLAGS = SOURCE_FLAGS | {"bhavam too short"}


def bhavam_min_words(tatparyam: str, vivaranam: str = "") -> int:
    """Detailed-bhavam floor: at least 40 words, 1.8x tatparyam, and
    normally at least as long as the vivaranam."""
    return max(40, math.ceil(word_count(tatparyam) * 1.8),
               word_count(vivaranam))


def _normalise(text: str) -> str:
    return re.sub(r"[^ఀ-౿]", "", text or "")


def quality_flags(verse: Verse) -> list[str]:
    flags: list[str] = []

    def add(flag: str) -> None:
        if flag not in flags:
            flags.append(flag)

    if verse.is_unreadable:
        return ["unreadable source"]
    if verse.kind == "paragraph" or verse.source_language in {"hindi", "english"}:
        if is_tiny_noncontent(verse.source_text or verse.devanagari):
            return []  # separator/number block: preserved, not a failure
        # Prose mode has no verse fields to miss; only the translation
        # itself (and damaged Hindi source) can be flagged.
        if verse.source_language == "hindi" and extraction_damage(
                verse.source_text or verse.devanagari):
            add("source extraction damage")
        if verse.status == "failed":
            add("generation failed")
        translation = verse.translation or verse.telugu
        if not translation:
            add("missing translation")
        else:
            if PLACEHOLDER in translation:
                add("placeholder meaning")
            if not contains_telugu(translation) and not is_very_short_source(
                    verse.source_text or verse.devanagari):
                # A short proper noun/name may stay unchanged.
                add("translation not Telugu")
            if translation_length_issue(
                    verse.source_text or verse.devanagari, translation):
                add("translation length implausible")
            if has_repetition_loop(translation):
                add("translation repetition loop")
            if has_repetition_loop(
                    verse.source_text or verse.devanagari):
                add("source repetition loop")
            if garbled_transcript_issue(
                    verse.source_text or verse.devanagari,
                    verse.source_language or "telugu"):
                add("garbled transcript source")
            if garbled_transcript_issue(translation, "telugu"):
                add("garbled transcript")
        if verse.note:
            add("doubtful reading note")
        return flags
    if extraction_damage(verse.devanagari):
        add("source extraction damage")
    if verse.status == "failed":
        add("generation failed")
    if not verse.pratipadartha:
        add("missing pratipadartha")
    if not verse.tatparyam:
        add("missing tatparyam")
    if not verse.summary:
        add("missing vivaranam")
    if not verse.bhavam:
        add("missing bhavam")

    for word in verse.pratipadartha:
        if PLACEHOLDER in word.meaning:
            add("placeholder meaning")
        if _normalise(word.word) and _normalise(word.word) == _normalise(word.meaning):
            add("pratipadartha tautology")
        if any(label in word.meaning for label in _GRAMMAR_LABELS):
            add("pratipadartha grammar label")
        if word.meaning and not contains_telugu(word.meaning):
            add("pratipadartha meaning not Telugu")
        elif re.search(r"[A-Za-zऀ-ॿ]", word.meaning):
            add("pratipadartha meaning mixed script")

    for label, text in (("tatparyam", verse.tatparyam),
                        ("vivaranam", verse.summary),
                        ("bhavam", verse.bhavam)):
        if not text:
            continue
        if PLACEHOLDER in text:
            add("placeholder meaning")
        if not contains_telugu(text):
            add(f"{label} not Telugu")
        if any(label_text in text for label_text in _GRAMMAR_LABELS):
            add(f"{label} grammar label")

    if verse.tatparyam:
        if verse.tatparyam.count("అంటే") >= 2 or verse.tatparyam.count(" = ") >= 2:
            add("tatparyam word-list")
        verse_words = {_normalise(w) for w in (verse.telugu or "").split()
                       if _normalise(w)}
        text_words = [_normalise(w) for w in verse.tatparyam.split()
                      if _normalise(w)]
        copied = sum(1 for w in text_words if w in verse_words)
        if copied >= 5 and text_words and copied >= len(text_words) * 0.4:
            add("tatparyam copies transliterated verse")

    if verse.tatparyam and verse.summary:
        if word_count(verse.summary) <= word_count(verse.tatparyam):
            add("vivaranam not longer than tatparyam")
        similarity = difflib.SequenceMatcher(
            None, _normalise(verse.tatparyam),
            _normalise(verse.summary)).ratio()
        if similarity > 0.82:
            add("vivaranam mostly copies tatparyam")

    if verse.bhavam and word_count(verse.bhavam) < bhavam_min_words(
            verse.tatparyam, verse.summary):
        add("bhavam too short")

    if verse.note:
        add("doubtful reading note")
    return flags


def needs_rerun(flags: list[str]) -> bool:
    """True when regenerating with a denser model could plausibly help."""
    return any(flag not in NON_RERUN_FLAGS for flag in flags)
