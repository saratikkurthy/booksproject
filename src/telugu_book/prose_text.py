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


# Scripts that should never appear inside an Indic transcript; Whisper
# music hallucinations sprinkle Cyrillic/Greek/Arabic tokens into
# Telugu text (Sarat's Kalika PDF: 'శершంకరలు', 'ak им medium').
_FOREIGN_SCRIPT_RE = re.compile(
    "[\u0370-\u03ff\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff"
    "\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CONTROL_RE = re.compile(
    "[\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f"
    "\u200b-\u200f\u202a-\u202e\ufeff]")


def clean_transcript_text(text: str) -> str:
    """Strip replacement/control chars and foreign-script tokens.

    Deterministic only: U+FFFD and control characters are removed,
    and any whitespace token containing Cyrillic/Greek/Arabic/CJK
    etc. letters is dropped (a mixed token like 'శершంకరలు' is
    Whisper gibberish, not a word).  Latin words are kept: speakers
    legitimately code-switch to English names/terms.
    """
    text = _CONTROL_RE.sub("", text or "")
    kept = []
    for token in text.split():
        if _FOREIGN_SCRIPT_RE.search(token):
            # Keep a Telugu/Indic prefix/suffix glued to the gibberish
            # only when it is a plausible word on its own.
            parts = _FOREIGN_SCRIPT_RE.split(token)
            kept.extend(part for part in parts
                        if len(part.strip(".,;:!?")) >= 3
                        and not _FOREIGN_SCRIPT_RE.search(part))
            continue
        kept.append(token)
    return re.sub(r"\s+", " ", " ".join(kept)).strip()


def clean_telugu_transcript(text: str) -> str:
    """Deterministic punctuation/spacing cleanup only (no LLM rewrite)."""
    text = clean_transcript_text(text)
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


# ---- Garbled-transcript detection (Resume repair) -----------------------
# Telugu orthography checks: a dependent vowel sign cannot start a
# word, a virama cannot end most words or double up, and very long
# unbroken tokens are usually merged mis-hearings.
_TELUGU_VOWEL_SIGNS = set(
    "\u0c3e\u0c3f\u0c40\u0c41\u0c42\u0c43\u0c44\u0c46\u0c47"
    "\u0c48\u0c4a\u0c4b\u0c4c\u0c4d\u0c55\u0c56\u0c62\u0c63")
_TELUGU_VIRAMA = "\u0c4d"


def _suspicious_telugu_word(word: str) -> bool:
    core = word.strip(".,;:!?|()[]{}\"'“”‘’।॥-")
    if not core:
        return False
    if _CONTROL_RE.search(core) or _FOREIGN_SCRIPT_RE.search(core):
        return True
    telugu = [ch for ch in core if "\u0c00" <= ch <= "\u0c7f"]
    if not telugu:
        return False
    if core[0] in _TELUGU_VOWEL_SIGNS:
        return True
    if _TELUGU_VIRAMA * 2 in core:
        return True
    if len(core) > 20:
        return True
    # Word-final virama is rare in spoken Telugu prose (halant forms
    # occur in Sanskrit loans, but many in one chunk = mis-hearing).
    if core.endswith(_TELUGU_VIRAMA) and len(core) > 3:
        return True
    return False


def garbled_transcript_issue(text: str, language: str = "telugu") -> str:
    """'' if plausible, else why this transcript chunk looks garbled.

    Used on Resume: a garbled checkpointed chunk is re-transcribed
    with forced language + initial prompt instead of being reused
    into the book.  Thresholds are chunk-level (hundreds of chars),
    so a stray odd word never triggers a re-transcription.
    """
    raw = text or ""
    if len(raw.strip()) < 120:
        return ""
    replacement = raw.count("\ufffd")
    if replacement >= 2:
        return f"{replacement} replacement character(s)"
    foreign = len(_FOREIGN_SCRIPT_RE.findall(raw))
    if foreign >= 3:
        return f"{foreign} foreign-script (Cyrillic/Greek/etc.) character(s)"
    if has_repetition_loop(raw):
        return "repetition loop"
    counts = script_counts(raw)
    total = sum(counts.values()) or 1
    lang = (language or "").lower()
    expected = {"telugu": "telugu", "te": "telugu", "tamil": "tamil",
                "ta": "tamil", "hindi": "devanagari",
                "sanskrit": "devanagari", "kannada": "kannada",
                "malayalam": "malayalam", "bengali": "bengali",
                "marathi": "devanagari"}.get(lang)
    if expected:
        other_indic = sum(v for k, v in counts.items()
                          if k not in {expected, "latin"})
        if other_indic >= 40 and other_indic > counts.get(expected, 0):
            return (f"mixed Indic scripts ({other_indic} non-{expected} "
                    "characters)")
        if counts.get(expected, 0) / total < 0.45 and \
                counts.get(expected, 0) >= 40:
            return (f"only {counts.get(expected, 0) * 100 // total}% "
                    f"{expected} script")
    if expected == "telugu":
        words = [w for w in raw.split() if w.strip()]
        telugu_words = [w for w in words
                        if any("\u0c00" <= ch <= "\u0c7f" for ch in w)]
        if len(telugu_words) >= 30:
            suspicious = sum(1 for w in telugu_words
                             if _suspicious_telugu_word(w))
            if suspicious >= 6 and suspicious / len(telugu_words) >= 0.12:
                return (f"{suspicious}/{len(telugu_words)} Telugu words "
                        "look orthographically invalid")
    return ""


# ---- OCR/source garbage gate ---------------------------------------------
# A landscape single page that was wrongly split down the middle (or a
# scan OCR'd with the wrong language) still contains many Devanagari
# letters, so letter-count checks pass while every line is fragments,
# digits and symbols.  Sending that to the translator makes the model
# invent fluent text (Sarat's Sandhya job invented a poor-farmer story
# from cover-page garbage).  These deterministic metrics are the gate:
# bad units are marked unreadable and a mostly-bad book stops before
# generation with a Web UI remedy instead of producing a fake book.
_EXPECTED_SCRIPT = {
    "hindi": "devanagari", "sanskrit": "devanagari",
    "marathi": "devanagari", "telugu": "telugu", "english": "latin",
}
_GARBAGE_SYMBOL_RE = re.compile(r"[^\w\s\u0900-\u097f\u0c00-\u0c7f।॥.,;:!?()'\"“”‘’\-–—/]", re.UNICODE)


def source_text_quality(text: str, source_language: str = "hindi") -> dict:
    """Deterministic OCR quality verdict for one page/paragraph.

    Returns metrics plus ``verdict`` in {good, warn, bad} and plain
    ``reasons``.  Short clean headings/mantras are not punished: the
    bad verdict needs enough text or several independent signals.
    """
    raw = text or ""
    stripped = raw.strip()
    tokens = [t for t in re.split(r"\s+", stripped) if t]
    counts = script_counts(raw)
    letters = sum(counts.values())
    expected_name = _EXPECTED_SCRIPT.get(
        (source_language or "").lower(), "devanagari")
    expected = counts.get(expected_name, 0)
    expected_ratio = expected / letters if letters else 0.0
    foreign = len(_FOREIGN_SCRIPT_RE.findall(raw))
    other_indic = sum(v for k, v in counts.items()
                      if k not in {expected_name, "latin"})
    fragment_lines = sum(
        1 for line in raw.splitlines()
        if line.strip() and len(line.strip()) <= 4
        and not re.search(r"[।॥.!?]$", line.strip()))
    replacement = raw.count("\ufffd")
    digits = sum(ch.isdigit() for ch in raw)
    symbols = len(_GARBAGE_SYMBOL_RE.findall(raw))
    nonspace = max(1, len(re.sub(r"\s+", "", raw)))
    digit_symbol_ratio = (digits + symbols) / nonspace
    # Tokens with no expected-script letter, or mostly digits/symbols,
    # or 1-2 chars: line fragments from a split/garbled OCR pass.
    def _expected_in(token: str) -> int:
        if expected_name == "devanagari":
            return len(re.findall(r"[\u0900-\u097f]", token))
        if expected_name == "telugu":
            return len(re.findall(r"[\u0c00-\u0c7f]", token))
        return len(re.findall(r"[A-Za-z]", token))
    garbage_tokens = 0
    short_tokens = 0
    for token in tokens:
        core = token.strip(".,;:!?|()[]{}\"'“”‘’।॥-")
        if not core:
            garbage_tokens += 1
            continue
        exp = _expected_in(core)
        junk = sum(ch.isdigit() or not ch.isalnum() for ch in core)
        if exp == 0 or junk > exp:
            garbage_tokens += 1
        if len(core) <= 2:
            short_tokens += 1
    garbage_ratio = garbage_tokens / len(tokens) if tokens else 0.0
    short_ratio = short_tokens / len(tokens) if tokens else 0.0
    reasons: list[str] = []
    score = 0
    if replacement >= 2:
        score += 2; reasons.append(f"{replacement} replacement characters")
    if foreign >= 4:
        score += 2; reasons.append(f"{foreign} foreign-script characters")
    if other_indic >= 4:
        score += 1; reasons.append(
            f"{other_indic} non-{expected_name} Indic characters")
    if fragment_lines >= 3:
        score += 1; reasons.append(f"{fragment_lines} fragment lines")
    if letters >= 80 and expected_ratio < 0.55:
        score += 2; reasons.append(
            f"only {expected_ratio:.0%} {expected_name} letters")
    elif letters >= 80 and expected_ratio < 0.75:
        score += 1; reasons.append(
            f"only {expected_ratio:.0%} {expected_name} letters")
    if len(tokens) >= 12 and garbage_ratio >= 0.38:
        score += 2; reasons.append(
            f"{garbage_ratio:.0%} garbage/digit/symbol tokens")
    elif len(tokens) >= 12 and garbage_ratio >= 0.25:
        score += 1; reasons.append(
            f"{garbage_ratio:.0%} garbage/digit/symbol tokens")
    if len(stripped) >= 160 and digit_symbol_ratio >= 0.22:
        score += 2; reasons.append(
            f"{digit_symbol_ratio:.0%} digits/symbols")
    elif len(stripped) >= 160 and digit_symbol_ratio >= 0.14:
        score += 1; reasons.append(
            f"{digit_symbol_ratio:.0%} digits/symbols")
    if len(tokens) >= 24 and short_ratio >= 0.55:
        score += 1; reasons.append(
            f"{short_ratio:.0%} one/two-character fragments")
    if has_repetition_loop(raw):
        score += 1; reasons.append("repetition loop")
    verdict = "bad" if score >= 3 else "warn" if score else "good"
    return {
        "verdict": verdict, "score": score, "reasons": reasons,
        "expected_script": expected_name,
        "expected_ratio": round(expected_ratio, 3),
        "garbage_token_ratio": round(garbage_ratio, 3),
        "digit_symbol_ratio": round(digit_symbol_ratio, 3),
        "short_token_ratio": round(short_ratio, 3),
        "tokens": len(tokens), "letters": letters,
        "other_indic": other_indic, "foreign": foreign,
        "fragment_lines": fragment_lines,
    }


def is_garbage_source(text: str, source_language: str = "hindi") -> bool:
    return source_text_quality(text, source_language)["verdict"] == "bad"


def is_plausible_heading(text: str, source_language: str = "hindi") -> bool:
    """Reject OCR-garbage chapter headings (digits/symbols/fragments).

    Real headings are short, mostly expected-script words, and do not
    end like a sentence.  ``306. 54 स्प अबाह नषा हि 0`` is not a heading.
    """
    stripped = re.sub(r"\s+", " ", (text or "")).strip()
    if not stripped or len(stripped) > 110:
        return False
    quality = source_text_quality(stripped, source_language)
    if quality["verdict"] == "bad":
        return False
    tokens = stripped.split()
    digits = sum(ch.isdigit() for ch in stripped)
    if digits >= 4 and digits > max(2, len(stripped) // 8):
        return False
    if quality["garbage_token_ratio"] >= 0.3:
        return False
    if len(tokens) >= 4 and quality["short_token_ratio"] >= 0.5:
        return False
    if is_publisher_matter(stripped):
        return False
    return True


# ---- OCR candidate choice, Om misreads, publisher matter -------------
_OM_MISREAD_RE = re.compile(
    r"(?<![\w])(?:3%|३%|3»|३»|3>|३>|3\*|३\*|3%7|३%7|30\.|३०\.)(?=\s*[\u0900-\u097f'‘’\"(])")
_OM_CONTEXT_RE = re.compile(
    r"(मन्त्र|मंत्र|गायत्री|विनियोग|॥|अपवित्र|पृथ्वि|ऋतं|सूर्यश्च|आपः|भूर्भुव|तत्सवितुर|हरिः|ओङ्कार|ओंकार)")


def normalize_om_misreads(text: str) -> str:
    """Repair only context-certain OCR misreads of ॐ.

    Archive/local OCR commonly renders ॐ as ``3%``/``३»``.  Replace it
    only when the same line/paragraph is clearly a mantra/instruction
    context; a real number elsewhere is never rewritten, and no mantra
    words are completed or invented.
    """
    out = []
    for line in (text or "").splitlines():
        if _OM_MISREAD_RE.search(line) and _OM_CONTEXT_RE.search(line):
            line = _OM_MISREAD_RE.sub("ॐ", line)
        # Quoted instruction form: ‘3%’ के साथ गायत्री-मन्त्र
        line = re.sub(r"([‘'\"])(?:3%|३%|3»|३»|3\*|३\*)([’'\"]\s*के\s+साथ\s+गायत्री)",
                      r"\1ॐ\2", line)
        out.append(line)
    return "\n".join(out)


_PUBLISHER_SIGNALS = (
    "प्रकाशक", "मुद्रक", "मूल्य", "संस्करण", "गीताप्रेस", "गोबिन्दभवन",
    "गोविन्दभवन", "पुस्तक-दूकान", "पुस्तक दूकान", "निजी दूकान", "दूकानें",
    "फोन", "फैक्स", "फ़ोन", "e-mail", "email", "publisher", "printer",
    "price", "edition", "book shop", "bookshop", "shop;", "दुकाणं",
)


def publisher_matter_score(text: str) -> int:
    low = (text or "").lower()
    score = sum(1 for sig in _PUBLISHER_SIGNALS if sig.lower() in low)
    if re.search(r"\b\d{6}\b", text or ""):
        score += 1  # Indian PIN code in an address/shop list
    if re.search(r"\(0\d{2,4}\)\s*\d{5,}", text or ""):
        score += 2  # STD phone/fax
    if len(re.findall(r"[0-9०-९]{5,}", text or "")) >= 3:
        score += 1
    return score


def is_publisher_matter(text: str) -> bool:
    """Publisher/printer/price/shop-ad text, not book body/chapter."""
    return publisher_matter_score(text) >= 2


def ocr_candidate_score(text: str, source_language: str = "hindi") -> float:
    """Deterministic cleaner-OCR score (higher is better).

    Rewards expected-script letters and penalises garbage tokens,
    foreign script, digit/symbol noise, Om misreads and watermarks.
    Used to choose between local OCR variants and Archive OCR for the
    same page; it never merges/invents text.
    """
    raw = normalize_om_misreads(text or "")
    quality = source_text_quality(raw, source_language)
    letters = quality["letters"]
    if letters < 10:
        return -1000.0 + letters
    score = letters * quality["expected_ratio"]
    score -= letters * quality["garbage_token_ratio"] * 1.4
    score -= letters * quality["digit_symbol_ratio"] * 0.8
    score -= quality["score"] * 35
    score -= len(_FOREIGN_SCRIPT_RE.findall(raw)) * 8
    score -= quality.get("other_indic", 0) * 6
    score -= quality.get("fragment_lines", 0) * 18
    # Latin/digit-symbol junk tokens inside Devanagari are strong OCR
    # failure signals even when total Devanagari letter count is high.
    junk_tokens = [t for t in raw.split()
                   if re.search(r"[A-Za-z]", t)
                   or re.search(r"[0-9०-९][^\w\s।॥]|[#%&*<>_=+]", t)]
    score -= len(junk_tokens) * 14
    score -= len(_OM_MISREAD_RE.findall(text or "")) * 12
    if re.search(r"Digitized by|CC-0\b", raw, re.IGNORECASE):
        score -= 80
    # A page with many short fragments is worse than the same letter
    # count in whole lines.
    score -= letters * quality["short_token_ratio"] * 0.25
    return round(score, 2)


_MANTRA_REPAIRS = (
    (r"ऽसुकशर्माहं", "ऽमुकशर्माहं"),
    (r"असुकशर्माहं", "अमुकशर्माहं"),
    (r"कर्मं?\s+क्रि?ष्ये", "कर्म करिष्ये"),
    (r"पृथ्वीति\s+मन्त्रस्थ", "पृथ्वीति मन्त्रस्य"),
    (r"मेरूपृष्ठ\s+ऋषिः\s+सुतलं?\s+छन्दः\s+कर्म\s+देवता",
     "मेरूपृष्ठ ऋषिः सुतलं छन्दः कूर्मो देवता"),
    (r"श्रीकृ?तव?राहकल्पे", "श्रीश्वेतवाराहकल्पे"),
    (r"३\s*(?:wd|%|»)?\s*सत्यं\s+चाभीद्धात्तपसो",
     "ऋतं च सत्यं चाभीद्धात्तपसो"),
    (r"ततो\s+राज्यजायत", "ततो रात्र्यजायत"),
    (r"ओंकारस्थ|ॐकारस्थ|3%कारस्य|३%कारस्य", "ओंकारस्य"),
    (r"सप्तव्याहतीनां|सप्तव्याहतितां", "सप्तव्याहृतीनां"),
    (r"विशधासित्र|विश्वामित्रजमदग्मि", "विश्वामित्रजमदग्नि"),
    (r"शश्यपा|कश्यपा\s+ऋष", "कश्यपा ऋष"),
    (r"गायत्र्युष्णिगनुष्टब्बृहती\s*पङ्झित्रिष्टबजगत्य",
     "गायत्र्युष्णिगनुष्टुब्बृहतीपङ्क्तित्रिष्टुब्जगत्यः"),
    (r"यद्वा\s+त्र्या|यद्रात्र्या\s*\.", "यद्रात्र्या"),
    (r"पद्य्यामुद्रेण|पद्भ्यामुदरेण", "पद्भ्यामुदरेण"),
    (r"माममृत्यो?नौ\s+सूर्य\s+ज्योतिषि", "माममृतयोनौ सूर्ये ज्योतिषि"),
    (r"आपः\s+पुनन्त्विति\s+विष्णु\s*ऋषी?र?नुष्टु\s*प्छन्न्द",
     "आपः पुनन्त्विति विष्णुर्ऋषिरनुष्टुप्छन्दः"),
)

def repair_mantra_ocr(text: str) -> str:
    """Context-certain mantra OCR repairs; never completes a mantra."""
    out = normalize_om_misreads(text or "")
    for pattern, replacement in _MANTRA_REPAIRS:
        out = re.sub(pattern, replacement, out)
    return out

def clean_ocr_fragments(text: str, source_language: str = "hindi") -> str:
    """Drop isolated OCR fragment lines/tokens, keep readable lines."""
    if (source_language or "").lower() not in {"hindi", "sanskrit", "marathi"}:
        return (text or "").strip()
    kept = []
    for line in repair_mantra_ocr(text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append(line); continue
        # Isolated combining marks / 1-3 char fragments (टी, ो, wd, Bie).
        if len(stripped) <= 3 and not re.search(r"[।॥.!?]$", stripped):
            continue
        if re.fullmatch(r"[A-Za-z0-9#%&*<>_=+|/\\.\- ]+", stripped) \
                and len(stripped) <= 24:
            continue
        # Remove junk tokens glued into an otherwise readable line.
        tokens = []
        for token in stripped.split():
            if re.fullmatch(r"[A-Za-z]{1,4}|[0-9०-९][#%&*»>]+|"
                            r"[#%&*<>_=+|]+", token):
                continue
            tokens.append(token)
        kept.append(" ".join(tokens))
    return "\n".join(kept).strip()

def repair_unclear_markers(text: str, source: str,
                           source_language: str = "hindi") -> str:
    """Cap model-added unclear markers according to source quality.

    Readable source: markers are model over-caution, remove them.
    Warn source: keep at most one. Bad source is handled as a whole
    unreadable paragraph upstream, so also keep at most one here.
    """
    marker = "[అస్పష్టంగా ఉంది]"
    if marker not in (text or ""):
        return text or ""
    quality = source_text_quality(source or "", source_language)
    keep = 0 if quality["verdict"] == "good" else 1
    seen = 0
    def repl(_m):
        nonlocal seen
        seen += 1
        return marker if seen <= keep else ""
    out = re.sub(r"\[అస్పష్టంగా ఉంది\]", repl, text or "")
    out = re.sub(r"\s+([।॥.,;:!?])", r"\1", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def choose_cleaner_ocr(local: str, archive: str,
                       source_language: str = "hindi",
                       mode: str = "auto") -> tuple[str, str, float, float]:
    """Return (chosen_text, source_label, local_score, archive_score).

    auto: Archive wins only when clearly cleaner (margin avoids
    flipping pages on noise).  prefer: Archive wins when usable.
    off: local always.
    """
    local_score = ocr_candidate_score(local, source_language)
    archive_score = ocr_candidate_score(archive, source_language)
    if mode == "off" or not (archive or "").strip():
        return local, "local", local_score, archive_score
    margin = 0 if mode == "prefer" else max(40.0, abs(local_score) * 0.08)
    local_q = source_text_quality(local, source_language)
    archive_q = source_text_quality(archive, source_language)
    local_junk = (local_q["garbage_token_ratio"] >= 0.18
                  or local_q.get("fragment_lines", 0) >= 2
                  or local_q.get("other_indic", 0) >= 4)
    archive_cleaner = (archive_q["garbage_token_ratio"]
                       < local_q["garbage_token_ratio"] - 0.05)
    if archive_score > local_score + margin or \
            (local_junk and archive_cleaner and archive_score > local_score - 20):
        return clean_ocr_fragments(archive, source_language), "archive", local_score, archive_score
    return clean_ocr_fragments(local, source_language), "local", local_score, archive_score


def split_archive_ocr_pages(text: str, expected_pages: int | None = None) -> list[str]:
    """Split Archive djvu.txt into leaf texts.

    Form feeds when present; otherwise the repeated digitizer
    watermark line is the page separator (Sandhya: 19 watermarks ->
    20 leaves).  Watermarks are removed.  If neither yields a plausible
    split, return [] so callers do not misalign pages.
    """
    raw = text or ""
    if "\f" in raw:
        pages = [p.strip() for p in raw.split("\f")]
        while pages and not pages[-1]:
            pages.pop()
        if pages:
            return pages
    parts = re.split(
        r"CC-0\.?\s+.*?Digitized by\s+\S+", raw, flags=re.IGNORECASE)
    if len(parts) >= 3:
        pages = [p.strip() for p in parts]
        if expected_pages and abs(len(pages) - expected_pages) > 2:
            return []
        return pages
    return []


def _token_overlap(a: str, b: str) -> float:
    ta = {t for t in re.findall(r"[\u0900-\u097f]{3,}", a or "")}
    tb = {t for t in re.findall(r"[\u0900-\u097f]{3,}", b or "")}
    if len(ta) < 8 or len(tb) < 8:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def archive_alignment_warning(local: str, archive_pages: list[str],
                              page_no: int) -> int | None:
    """Neighbour leaf that matches local OCR far better than same leaf.

    Returns the neighbour page number when Archive leaf alignment looks
    shifted (same-leaf overlap near zero, neighbour overlap strong);
    None when alignment looks fine or there is too little text to tell.
    Warning only -- callers must not silently shift pages.
    """
    if not archive_pages or not (1 <= page_no <= len(archive_pages)):
        return None
    same = _token_overlap(local, archive_pages[page_no - 1])
    best_page, best = None, 0.0
    for neighbour in (page_no - 1, page_no + 1):
        if 1 <= neighbour <= len(archive_pages):
            score = _token_overlap(local, archive_pages[neighbour - 1])
            if score > best:
                best_page, best = neighbour, score
    if best >= 0.35 and best > same + 0.25:
        return best_page
    return None


def dedupe_adjacent_sentences(text: str) -> str:
    """Drop an immediately repeated sentence/clause (OCR/correction dup)."""
    parts = re.split(r"(?<=[।.!?॥])\s+", (text or "").strip())
    kept, seen_prev = [], ""
    for part in parts:
        norm = re.sub(r"[^\w\u0900-\u097f\u0c00-\u0c7f]+", "", part.lower())
        if norm and norm == seen_prev and len(norm) >= 8:
            continue
        kept.append(part)
        if norm:
            seen_prev = norm
    return " ".join(kept).strip()
