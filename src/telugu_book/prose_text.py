"""Tiny prose-block classification shared by segmentation, generation,
quality flags and book rendering.

Real webpages/books interleave separators (``***``, ``---``), standalone
page/section numbers and punctuation-only fragments between paragraphs.
Those are not translatable content: creating a paragraph for each one
made the local model return non-Telugu text, the validator rejected it,
and the book filled with failed placeholders (28 of 116 paragraphs in
Sarat's English webpage job, every failure 4 source chars). Meaningful
short text -- dialogue like "Yes.", "Om", a "Chapter 1" label -- is
content and is never classified as non-content here.
"""
from __future__ import annotations

import re

# Letters only: Devanagari/Telugu ranges minus digits and dandas.
_LETTER_RE = re.compile(
    r"[A-Za-z\u0900-\u0963\u0970-\u097f\u0c00-\u0c65\u0c70-\u0c7f]")
_WORD_RE = re.compile(
    r"[A-Za-z\u0900-\u0963\u0970-\u097f\u0c00-\u0c65\u0c70-\u0c7f]+")
_NUMBER_ONLY_RE = re.compile(
    r"^[\(\[]?\s*[0-9०-९౦-౯]+(?:[.,][0-9०-९౦-౯]+)?\s*[\)\].,:;]?\s*$")
_PAGE_LABEL_RE = re.compile(
    r"^(?:page|p\.?|पृष्ठ|पेज)\s*[0-9०-९౦-౯]+\s*$", re.IGNORECASE)
_SEPARATOR_CHARS = set("*-_=~•·.#<>|/\\+xX✦✧❦❧—–-")


def translatable_words(text: str) -> list[str]:
    return _WORD_RE.findall(text or "")


def is_separator_block(text: str) -> bool:
    """Symbol-only separator line/block: ***, ---, * * *, • • •, etc."""
    stripped = (text or "").strip()
    if not stripped or _LETTER_RE.search(stripped):
        return False
    compact = re.sub(r"\s+", "", stripped)
    return bool(compact) and all(ch in _SEPARATOR_CHARS for ch in compact)


def is_tiny_noncontent(text: str) -> bool:
    """True for blocks with nothing to translate.

    Separators, standalone numbers/page labels, punctuation/symbol-only
    fragments, and very short blocks with no translatable word. Any
    block containing a real word (however short, e.g. "Yes.", "Om")
    is content and returns False.
    """
    stripped = (text or "").strip()
    if not stripped:
        return True
    if _NUMBER_ONLY_RE.match(stripped) or _PAGE_LABEL_RE.match(stripped):
        return True
    if is_separator_block(stripped):
        return True
    if not _LETTER_RE.search(stripped):
        # Punctuation/symbols only (footnote markers, brackets, dandas).
        return len(stripped) <= 20
    return False


def is_very_short_source(text: str) -> bool:
    """Short real content whose faithful Telugu may be one word, or an
    unchanged proper noun/name: "Yes.", "Om", "Chapter 1", "No.".

    Such a paragraph must not fail the normal >=2-Telugu-word gate.
    """
    stripped = (text or "").strip()
    if not stripped or is_tiny_noncontent(stripped):
        return False
    words = translatable_words(stripped)
    return len(stripped) <= 6 or (len(words) <= 2 and len(stripped) <= 14)
