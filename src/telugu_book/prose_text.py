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


# ---- Script / language sanity, repetition, length -----------------------
_SCRIPT_RANGES = {
    "telugu": (0x0C00, 0x0C7F), "devanagari": (0x0900, 0x097F),
    "tamil": (0x0B80, 0x0BFF), "kannada": (0x0C80, 0x0CFF),
    "malayalam": (0x0D00, 0x0D7F), "bengali": (0x0980, 0x09FF),
}


def script_counts(text: str) -> dict[str, int]:
    counts = {name: 0 for name in _SCRIPT_RANGES}
    counts["latin"] = 0
    for ch in text or "":
        code = ord(ch)
        if ch.isascii() and ch.isalpha():
            counts["latin"] += 1
            continue
        for name, (low, high) in _SCRIPT_RANGES.items():
            if low <= code <= high and ch.isalpha():
                counts[name] += 1
                break
    return counts


def dominant_script(text: str) -> tuple[str, float]:
    counts = script_counts(text)
    total = sum(counts.values())
    if not total:
        return "", 0.0
    name = max(counts, key=counts.get)
    return name, counts[name] / total


def is_telugu_text(text: str, source_language: str = "") -> bool:
    """Telugu by selection or by dominant Telugu script.

    A Whisper language mis-detection (e.g. Tamil for a Telugu bhajan)
    must not send Telugu-script text through LLM 'translation'.
    """
    name, ratio = dominant_script(text)
    counts = script_counts(text)
    # A dominant other-Indic script (e.g. Tamil-script Whisper gibberish
    # for a Telugu video) is never Telugu passthrough, even when the
    # selected/detected language says Telugu: it must be re-transcribed
    # or translated, not copied into the book as-is.
    if name not in {"", "telugu", "latin"} and ratio >= 0.5 \
            and counts.get(name, 0) >= 8:
        return False
    if (source_language or "").lower() in {"telugu", "te"}:
        return True
    return name == "telugu" and ratio >= 0.5 \
        and counts["telugu"] >= 8


def clean_telugu_transcript(text: str) -> str:
    """Deterministic punctuation/spacing cleanup only (no LLM rewrite)."""
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"\s+([,.;:!?।॥%\)\]])", r"\1", text)
    text = re.sub(r"([\(\[])\s+", r"\1", text)
    text = re.sub(r"([.!?।॥])\1{2,}", r"\1", text)
    text = re.sub(r",{2,}", ",", text)
    return trim_repetition(text)


def _repeated_unit_run(text: str):
    """(start, end, unit) of a long repeated substring run, or None.

    Catches Whisper music hallucinations like డుడుడు… (no spaces) and
    repeated phrases. Thresholds are high so legitimate refrains pass.
    """
    compact = text or ""
    best = None
    for unit_len in range(1, 25):
        index = 0
        while index + unit_len * 2 <= len(compact):
            unit = compact[index:index + unit_len]
            if not unit.strip() or unit.isspace():
                index += 1
                continue
            repeats = 1
            pos = index + unit_len
            while compact[pos:pos + unit_len] == unit:
                repeats += 1
                pos += unit_len
            run_len = pos - index
            if repeats >= 8 and run_len >= 48:
                if best is None or run_len > best[1] - best[0]:
                    best = (index, pos, unit)
                index = pos
            else:
                index += 1
    return best


def has_repetition_loop(text: str) -> bool:
    text = text or ""
    if _repeated_unit_run(text):
        return True
    words = [w.strip(".,;:!?।॥\"'()[]").lower()
             for w in text.split() if w.strip()]
    if len(words) >= 24:
        # Same token dominating, or a long exact consecutive run.
        from collections import Counter
        most = Counter(words).most_common(1)[0][1]
        if most >= 16 and most / len(words) >= 0.45:
            return True
        run = 1
        for prev, cur in zip(words, words[1:]):
            run = run + 1 if cur == prev else 1
            if run >= 10:
                return True
        # Repeated sentence/phrase covering most of the text.
        sentences = [s.strip().lower() for s in
                     re.split(r"(?<=[.!?।॥])\s+", text) if s.strip()]
        if len(sentences) >= 6:
            from collections import Counter as _C
            top, count = _C(sentences).most_common(1)[0]
            if count >= 5 and len(top) * count >= len(text) * 0.55:
                return True
    return False


def trim_repetition(text: str) -> str:
    """Trim a repetition loop to a few repeats, keeping real prefix/suffix."""
    text = text or ""
    for _ in range(10):
        found = _repeated_unit_run(text)
        if not found:
            break
        start, end, unit = found
        keep = unit * 3
        text = (text[:start] + keep + text[end:]).strip()
        text = re.sub(r"\s+", " ", text)
    # Repeated whole sentences: keep at most two consecutive copies.
    parts = re.split(r"(?<=[.!?।॥])\s+", text)
    if len(parts) > 3:
        kept, run = [], 0
        for part in parts:
            run = run + 1 if kept and part.strip().lower() == \
                kept[-1].strip().lower() else 1
            if run <= 2:
                kept.append(part)
        text = " ".join(kept)
    # Repeated token runs.
    words = text.split()
    if len(words) >= 24 and has_repetition_loop(text):
        kept, run, prev = [], 0, None
        for word in words:
            key = word.strip(".,;:!?।॥").lower()
            run = run + 1 if key == prev else 1
            prev = key
            if run <= 3:
                kept.append(word)
        text = " ".join(kept)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।॥])\s+", (text or "").strip())
    return [p.strip() for p in parts if p and p.strip()]


def split_translation_chunks(text: str, limit: int = 420) -> list[str]:
    """Sentence-boundary chunks of ~300-450 chars for translation."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return [text] if text else []
    chunks, current = [], ""
    for sentence in split_sentences(text) or [text]:
        pieces = [sentence]
        while len(pieces[-1]) > limit:
            piece = pieces.pop()
            cut = piece.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            pieces.extend([piece[:cut].strip(), piece[cut:].strip()])
        for piece in pieces:
            if current and len(current) + len(piece) + 1 > limit:
                chunks.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if c]


def source_word_count(text: str) -> int:
    words = translatable_words(text)
    if words:
        return len(words)
    return len([w for w in (text or "").split() if w.strip()])


def translation_length_issue(source: str, translation: str) -> str:
    """'' if plausible, else a plain reason. Ratio 0.35x-2.2x words."""
    src = source_word_count(source)
    dst = len([w for w in (translation or "").split() if w.strip()])
    if src < 8 or dst == 0:
        return ""
    ratio = dst / src
    if ratio < 0.35:
        return (f"translation too short ({src} source words -> "
                f"{dst} Telugu words)")
    if ratio > 2.2:
        return (f"translation too long ({src} source words -> "
                f"{dst} Telugu words)")
    return ""
