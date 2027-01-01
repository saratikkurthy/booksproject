"""Pure, local helpers for scanned-PDF features.

Everything here is deterministic and offline: no network, no cloud
APIs, no LLM.  The functions operate on OCR text (strings, page
tuples/dicts) and, for the image helpers, on PIL images.  Pillow is
imported lazily inside the image functions, and the bundled Sanskrit
glossary is imported lazily (and optionally) for the Telugu
spell-check wordlist, so importing this module never requires any
optional dependency.

Design notes / honesty rules:

* Detection helpers return plain ``dict``/``list`` structures (the
  convention used elsewhere in this package) with the evidence
  (counts, ratios, reasons) included, not just a bare verdict.
* Spell-check only *flags* unknown Telugu words and offers
  suggestions; it never rewrites text.
* Image helpers never mutate their input image; they return a new
  image.
* Heuristics are conservative: printed page numbers are only looked
  for in the first/last lines of a page, chapter splits only happen
  on explicit headings, and header/footer removal only removes lines
  repeated at page edges across many pages.
"""
from __future__ import annotations

import difflib
import hashlib
import html as _html
import math
import re
import unicodedata
from collections import Counter

__all__ = [
    # language / script
    "detect_script", "detect_language", "detect_language_from_pages",
    # blank pages / image stats
    "image_stats", "blank_page_assessment", "is_blank_page",
    # duplicates
    "normalize_page_text", "page_fingerprint", "text_similarity",
    "find_duplicate_pages", "image_fingerprint", "image_similarity",
    # printed page numbers
    "parse_number_token", "printed_page_number_info",
    "detect_printed_page_number", "strip_printed_page_number",
    # title / filename
    "suggest_title", "safe_filename",
    # Telugu spell-check (flag only, never auto-change)
    "COMMON_TELUGU_WORDS", "telugu_wordlist", "check_telugu_spelling",
    "spellcheck_telugu", "spelling_report",
    # tables / columns
    "split_columns", "is_tabular_line", "detect_table",
    "extract_tables", "rows_to_markdown_table",
    "text_to_markdown_preserving_tables", "detect_columns_from_boxes",
    # markdown / HTML export
    "pages_to_markdown", "chapters_to_markdown",
    "pages_to_html", "chapters_to_html",
    # chapters
    "chapter_heading_info", "is_chapter_heading",
    "detect_chapters", "split_into_chapters",
    # header/footer/watermark
    "find_repeated_lines", "remove_headers_footers",
    "remove_watermarks", "strip_headers_footers_watermarks",
    # image cleanup (PIL, lazy)
    "enhance_faded_image", "otsu_threshold", "binarize_image",
    "threshold_image", "crop_margins", "estimate_skew_angle",
    "deskew_image", "rotate_image", "cleanup_page_image",
]


# ---------------------------------------------------------------------------
# Shared page coercion
# ---------------------------------------------------------------------------

def _coerce_pages(pages) -> list[dict]:
    """Normalise page input to ``[{page_no, text}, ...]``.

    Accepts a single string, a list of strings, ``(page_no, text)``
    tuples, or dicts with ``text`` and optional ``page_no``/``page``.
    """
    if pages is None:
        return []
    if isinstance(pages, str):
        return [{"page_no": 1, "text": pages}]
    out = []
    for index, page in enumerate(pages, start=1):
        if isinstance(page, str):
            out.append({"page_no": index, "text": page})
        elif isinstance(page, dict):
            out.append({
                "page_no": int(page.get("page_no", page.get("page", index))),
                "text": page.get("text") or "",
            })
        elif isinstance(page, (tuple, list)) and len(page) >= 2:
            out.append({"page_no": int(page[0]), "text": page[1] or ""})
        else:
            out.append({"page_no": index, "text": str(page or "")})
    return out


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines()
            if line.strip()]


# ---------------------------------------------------------------------------
# Language / script detection
# ---------------------------------------------------------------------------

# Unicode blocks that matter for Indian-language scanned books, plus a
# few neighbours so mixed/foreign pages are reported honestly.
_SCRIPT_RANGES = (
    ("telugu", 0x0C00, 0x0C7F),
    ("devanagari", 0x0900, 0x097F),
    ("tamil", 0x0B80, 0x0BFF),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
    ("bengali", 0x0980, 0x09FF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF),
    ("oriya", 0x0B00, 0x0B7F),
    ("arabic", 0x0600, 0x06FF),
    ("latin", 0x0041, 0x024F),
)

_SCRIPT_LANGUAGE = {
    "telugu": ("telugu", "tel"),
    "tamil": ("tamil", "tam"),
    "kannada": ("kannada", "kan"),
    "malayalam": ("malayalam", "mal"),
    "bengali": ("bengali", "ben"),
    "gurmukhi": ("punjabi", "pan"),
    "gujarati": ("gujarati", "guj"),
    "oriya": ("odia", "ori"),
    "arabic": ("arabic", "ara"),
    "latin": ("english", "eng"),
}

# Devanagari is shared by Hindi and Sanskrit; these small marker sets
# separate them.  Sanskrit markers: verse punctuation and classical
# function words.  Hindi markers: modern function words that do not
# occur in classical Sanskrit prose/verse.
_SANSKRIT_MARKERS = (
    "॥", "ॐ", "ऽ", "उवाच", "इति", "अथ", "श्लोक", "अध्यायः",
    "नमः", "ततः", "यदा", "तदा", "एवम्", "कथम्", "सर्वे",
)
_HINDI_MARKERS = (
    " है", " हैं", " का ", " की ", " के ", " में ", " और ", " नहीं",
    " यह ", " वह ", " ने ", " को ", " से ", " पर ", " भी ", " था",
    " थी", " होगा", " चाहिए", " क्योंकि", " लेकिन",
)


def _script_of_char(ch: str) -> str | None:
    code = ord(ch)
    for name, lo, hi in _SCRIPT_RANGES:
        if lo <= code <= hi:
            # Latin range includes some punctuation/symbols; letters only.
            if name == "latin" and not ch.isalpha():
                return None
            return name
    return None


def detect_script(text: str) -> dict:
    """Dominant script of OCR ``text`` with the evidence.

    Returns ``{script, confidence, counts, fractions, total_letters,
    mixed}``.  ``script`` is ``"unknown"`` when there are no letters
    in a known script.  Combining marks count with their base script
    (they live in the same Unicode block), which is what we want for
    Indic OCR output.
    """
    counts: Counter = Counter()
    for ch in text or "":
        if ch.isspace() or ch.isdigit():
            continue
        script = _script_of_char(ch)
        if script:
            counts[script] += 1
    total = sum(counts.values())
    if not total:
        return {"script": "unknown", "confidence": 0.0, "counts": {},
                "fractions": {}, "total_letters": 0, "mixed": False}
    script, top = counts.most_common(1)[0]
    fractions = {name: round(n / total, 4)
                 for name, n in counts.most_common()}
    second = counts.most_common(2)[1][1] if len(counts) > 1 else 0
    return {
        "script": script,
        "confidence": round(top / total, 4),
        "counts": dict(counts.most_common()),
        "fractions": fractions,
        "total_letters": total,
        # A substantial second script (e.g. Telugu body + English
        # headings/terms) is worth surfacing to the caller.
        "mixed": second / total >= 0.15,
    }


def _devanagari_language(text: str) -> tuple[str, float]:
    """('sanskrit'|'hindi', confidence) for Devanagari text."""
    sanskrit = sum(text.count(marker) for marker in _SANSKRIT_MARKERS)
    # Visarga-heavy text is a strong classical-Sanskrit signal.
    sanskrit += text.count("ः") // 3
    hindi = sum(text.count(marker) for marker in _HINDI_MARKERS)
    if sanskrit == hindi == 0:
        # No evidence either way: Hindi is the safer OCR default for
        # modern scanned books, at low confidence.
        return "hindi", 0.4
    if sanskrit > hindi:
        return "sanskrit", round(sanskrit / (sanskrit + hindi), 4)
    return "hindi", round(hindi / (sanskrit + hindi), 4)


def detect_language(text: str) -> dict:
    """Auto-detect language/script of OCR text.

    Returns ``{language, script, ocr_language, ocr_langs, confidence,
    counts, fractions, total_letters, mixed}`` where ``ocr_language``
    / ``ocr_langs`` use this package's scanned-mode vocabulary
    (``telugu``/``english``/``hindi``/``sanskrit``/``telugu-english``
    and Tesseract codes) when the script maps onto it; for other
    scripts ``ocr_language`` is the language name and ``ocr_langs``
    its Tesseract code, so the caller can decide.
    """
    info = detect_script(text)
    script = info["script"]
    result = dict(info)
    if script == "unknown":
        result.update(language="unknown", ocr_language="unknown",
                      ocr_langs="", confidence=0.0)
        return result
    fractions = info["fractions"]
    # Telugu + substantial Latin is a first-class scanned mode here.
    if (script == "telugu" and fractions.get("latin", 0) >= 0.15) or (
            script == "latin" and fractions.get("telugu", 0) >= 0.15):
        result.update(language="telugu-english",
                      ocr_language="telugu-english", ocr_langs="tel+eng")
        return result
    if script == "devanagari":
        language, marker_conf = _devanagari_language(text or "")
        result.update(
            language=language, ocr_language=language,
            ocr_langs="san+hin" if language == "sanskrit" else "hin",
            confidence=round(info["confidence"] * (0.5 + 0.5 * marker_conf), 4))
        return result
    language, langs = _SCRIPT_LANGUAGE[script]
    result.update(language=language, ocr_language=language,
                  ocr_langs=langs)
    return result


def detect_language_from_pages(pages) -> dict:
    """Aggregate :func:`detect_language` over several pages.

    Page texts are concatenated (a sample of pages is enough); the
    result gains ``pages_sampled``.
    """
    coerced = _coerce_pages(pages)
    combined = "\n".join(page["text"] for page in coerced)
    result = detect_language(combined)
    result["pages_sampled"] = len(coerced)
    return result


# ---------------------------------------------------------------------------
# Image statistics / blank-page detection
# ---------------------------------------------------------------------------

def _require_pil():
    try:
        from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    except ImportError as exc:  # pragma: no cover - Pillow is a core dep
        raise RuntimeError(
            "Pillow is not available for image cleanup helpers") from exc
    return Image, ImageEnhance, ImageFilter, ImageOps


def _as_grayscale(image):
    """A grayscale copy of a PIL image (input never mutated)."""
    _require_pil()
    if not hasattr(image, "convert"):
        raise TypeError("expected a PIL Image")
    return image.convert("L")


def image_stats(image) -> dict:
    """Cheap grayscale statistics for a page image.

    Uses the histogram (no per-pixel Python loop), so it is safe on
    full-resolution scans.  ``ink_ratio`` is the fraction of pixels
    darker than 180 (printed text/illustration), ``dark_ratio``
    darker than 100, ``white_ratio`` brighter than 240.
    """
    gray = _as_grayscale(image)
    hist = gray.histogram()  # 256 bins
    total = max(1, sum(hist))
    mean = sum(i * n for i, n in enumerate(hist)) / total
    variance = sum(n * (i - mean) ** 2 for i, n in enumerate(hist)) / total
    return {
        "width": gray.width,
        "height": gray.height,
        "mean": round(mean, 2),
        "stddev": round(math.sqrt(variance), 2),
        "ink_ratio": round(sum(hist[:180]) / total, 6),
        "dark_ratio": round(sum(hist[:100]) / total, 6),
        "white_ratio": round(sum(hist[241:]) / total, 6),
    }


def blank_page_assessment(text: str | None = None, image=None,
                          stats: dict | None = None,
                          min_letters: int = 20,
                          max_ink_ratio: float = 0.0008) -> dict:
    """Is this page blank?  Evidence from OCR text and/or image stats.

    A page counts as blank when it has essentially no OCR letters
    (a lone printed page number does not count as content) and, when
    image evidence is available, essentially no ink.  Real content in
    either signal vetoes "blank": a picture plate with no text is not
    blank, and a page OCR read well is not blank even if the scan is
    faint.  Returns ``{blank, reasons, letter_count, ink_ratio}``.
    """
    reasons: list[str] = []
    letters = sum(1 for ch in (text or "") if ch.isalpha())
    if stats is None and image is not None:
        stats = image_stats(image)
    ink = stats.get("ink_ratio") if stats else None

    text_blank = None
    if text is not None:
        only_number = bool(_nonempty_lines(text)) and \
            detect_printed_page_number(text) is not None and letters < 3
        text_blank = letters < min_letters
        if only_number:
            reasons.append("only a printed page number")
        elif letters == 0:
            reasons.append("no OCR letters")
        elif text_blank:
            reasons.append(f"only {letters} OCR letters")
    image_blank = None
    if ink is not None:
        image_blank = ink <= max_ink_ratio
        if image_blank:
            reasons.append(f"ink ratio {ink:.4%} <= {max_ink_ratio:.4%}")

    if text_blank is None and image_blank is None:
        return {"blank": False, "reasons": ["no evidence supplied"],
                "letter_count": letters, "ink_ratio": ink}
    # Either signal showing real content vetoes blank.
    signals = [s for s in (text_blank, image_blank) if s is not None]
    blank = all(signals)
    if not blank:
        reasons = []
        if letters >= min_letters:
            reasons.append(f"{letters} OCR letters")
        if ink is not None and ink > max_ink_ratio:
            reasons.append(f"ink ratio {ink:.4%}")
    return {"blank": blank, "reasons": reasons,
            "letter_count": letters, "ink_ratio": ink}


def is_blank_page(text: str | None = None, image=None,
                  stats: dict | None = None, **kwargs) -> bool:
    """Boolean shortcut for :func:`blank_page_assessment`."""
    return blank_page_assessment(text=text, image=image, stats=stats,
                                 **kwargs)["blank"]


# ---------------------------------------------------------------------------
# Duplicate-page fingerprint / similarity
# ---------------------------------------------------------------------------

def normalize_page_text(text: str,
                        drop_printed_page_number: bool = True) -> str:
    """Normalise OCR text for fingerprinting/similarity.

    Case-folded, punctuation removed, whitespace collapsed, and (by
    default) the printed page-number line dropped so the same page
    scanned twice with different folios still matches.
    """
    text = text or ""
    if drop_printed_page_number:
        text = strip_printed_page_number(text)
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(ch if ch.isalnum() or ch.isspace() else " "
                   for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def page_fingerprint(text: str) -> str:
    """Stable SHA-256 fingerprint of a page's normalised OCR text."""
    return hashlib.sha256(
        normalize_page_text(text).encode("utf-8")).hexdigest()


def _token_shingles(tokens: list[str], size: int = 3) -> set:
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def text_similarity(a: str, b: str) -> float:
    """Similarity of two OCR page texts, 0.0-1.0.

    Combines word-trigram Jaccard (robust to OCR line reflow) with a
    character-sequence ratio (robust to small OCR errors).  Two empty
    pages are identical (1.0); empty vs non-empty is 0.0.
    """
    na, nb = normalize_page_text(a), normalize_page_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    shingles_a = _token_shingles(na.split())
    shingles_b = _token_shingles(nb.split())
    union = shingles_a | shingles_b
    jaccard = len(shingles_a & shingles_b) / len(union) if union else 0.0
    # SequenceMatcher is quadratic; cap the input for long pages --
    # the trigram score already carries those.
    seq = difflib.SequenceMatcher(
        None, na[:4000], nb[:4000], autojunk=False).ratio()
    return round(max(jaccard, 0.5 * jaccard + 0.5 * seq), 4)


def find_duplicate_pages(pages, threshold: float = 0.92) -> list[dict]:
    """Groups of duplicate/near-duplicate pages.

    ``pages`` is anything :func:`_coerce_pages` accepts.  Returns
    ``[{pages: [page_no, ...], similarity, fingerprint}]`` for each
    group of 2+ pages whose pairwise similarity reaches
    ``threshold`` (exact fingerprint matches score 1.0).  Blank pages
    are ignored -- every blank page "matches" every other.

    Candidate pairs come from a word-trigram inverted index, never an
    all-pairs scan: similarity is max(jaccard, (jaccard+seq)/2), so
    reaching ``threshold`` needs jaccard >= 2*threshold-1; pairs below
    that cannot qualify and their (quadratic) SequenceMatcher ratio is
    never computed.  The old all-pairs version ran SequenceMatcher on
    ~254k page pairs for a 713-page book and looked stuck for hours
    after the last correction-checkpoint log line.
    """
    coerced, normalized = [], []
    for page in _coerce_pages(pages):
        text = normalize_page_text(page["text"])
        if len(text) >= 20:
            coerced.append(page)
            normalized.append(text)
    parent = list(range(len(coerced)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    fingerprints = [hashlib.sha256(text.encode("utf-8")).hexdigest()
                    for text in normalized]
    shingles = [_token_shingles(text.split()) for text in normalized]
    pair_similarity: dict[tuple[int, int], float] = {}

    def record(i: int, j: int, similarity: float) -> None:
        if similarity >= threshold:
            pair_similarity[(i, j)] = similarity
            parent[find(i)] = find(j)

    # Exact matches first (also covers pages too short for shingles).
    by_fingerprint: dict[str, list[int]] = {}
    for i, fp in enumerate(fingerprints):
        by_fingerprint.setdefault(fp, []).append(i)
    for members in by_fingerprint.values():
        for a in members:
            for b in members:
                if a < b:
                    record(a, b, 1.0)
    # Near-duplicates: count shared trigrams through the index.
    min_jaccard = max(0.0, 2 * threshold - 1)
    index: dict[tuple, list[int]] = {}
    for i, page_shingles in enumerate(shingles):
        for shingle in page_shingles:
            index.setdefault(shingle, []).append(i)
    shared: dict[tuple[int, int], int] = {}
    for members in index.values():
        if len(members) > 50:
            continue  # boilerplate trigram; carries no duplicate signal
        for pos, a in enumerate(members):
            for b in members[pos + 1:]:
                key = (a, b) if a < b else (b, a)
                shared[key] = shared.get(key, 0) + 1
    for (i, j), common in shared.items():
        if (i, j) in pair_similarity:
            continue
        union = len(shingles[i]) + len(shingles[j]) - common
        jaccard = common / union if union else 0.0
        if jaccard < min_jaccard:
            continue
        if jaccard >= threshold:
            record(i, j, round(jaccard, 4))
            continue
        seq = difflib.SequenceMatcher(
            None, normalized[i][:4000], normalized[j][:4000],
            autojunk=False).ratio()
        record(i, j, round(max(jaccard, 0.5 * jaccard + 0.5 * seq), 4))
    groups: dict[int, list[int]] = {}
    for i in range(len(coerced)):
        groups.setdefault(find(i), []).append(i)
    result = []
    for members in groups.values():
        if len(members) < 2:
            continue
        sims = [pair_similarity[(min(a, b), max(a, b))]
                for pos, a in enumerate(members) for b in members[pos + 1:]
                if (min(a, b), max(a, b)) in pair_similarity]
        result.append({
            "pages": sorted(coerced[i]["page_no"] for i in members),
            "similarity": round(min(sims), 4) if sims else 1.0,
            "fingerprint": fingerprints[members[0]],
        })
    result.sort(key=lambda group: group["pages"][0])
    return result

def image_fingerprint(image, hash_size: int = 8) -> str:
    """Average-hash fingerprint of a page image, as hex.

    Downscales to ``hash_size`` x ``hash_size`` grayscale and records
    which pixels are brighter than the mean.  Robust to re-encoding
    and small brightness changes; not to cropping/rotation.
    """
    gray = _as_grayscale(image).resize((hash_size, hash_size))
    pixels = list(gray.getdata())
    mean = sum(pixels) / max(1, len(pixels))
    bits = 0
    for pixel in pixels:
        bits = (bits << 1) | (1 if pixel > mean else 0)
    return format(bits, f"0{(hash_size * hash_size + 3) // 4}x")


def image_similarity(a, b) -> float:
    """Similarity of two page images (or two fingerprint hex strings).

    1.0 for identical average hashes, decreasing with Hamming
    distance.  Fingerprints of different lengths score 0.0.
    """
    hash_a = a if isinstance(a, str) else image_fingerprint(a)
    hash_b = b if isinstance(b, str) else image_fingerprint(b)
    if len(hash_a) != len(hash_b) or not hash_a:
        return 0.0
    bits = len(hash_a) * 4
    distance = bin(int(hash_a, 16) ^ int(hash_b, 16)).count("1")
    return round(1.0 - distance / bits, 4)


# ---------------------------------------------------------------------------
# Printed page-number detection
# ---------------------------------------------------------------------------

_DIGIT_MAP = {}
for _zero in ("0", "౦", "०", "০", "૦", "੦", "୦", "௦", "೦", "൦"):
    for _offset in range(10):
        _DIGIT_MAP[chr(ord(_zero) + _offset)] = str(_offset)

_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100,
                 "d": 500, "m": 1000}
_ROMAN_RE = re.compile(
    r"^(?=[ivxlcdm]+$)m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})"
    r"(ix|iv|v?i{0,3})$")


def _roman_to_int(token: str) -> int | None:
    token = token.lower()
    if not _ROMAN_RE.match(token):
        return None
    total, previous = 0, 0
    for ch in reversed(token):
        value = _ROMAN_VALUES[ch]
        total = total - value if value < previous else total + value
        previous = max(previous, value)
    return total or None


def parse_number_token(token: str) -> int | None:
    """Parse an Arabic/Indic-digit or roman-numeral token, else None.

    Indic digit blocks (Telugu, Devanagari, Tamil, Kannada,
    Malayalam, Bengali, Gujarati, Gurmukhi, Oriya) are transliterated
    digit by digit.  Roman numerals must be well-formed.
    """
    token = (token or "").strip().strip("[](){}<>-–—|·•:;,.")
    if not token:
        return None
    translated = "".join(_DIGIT_MAP.get(ch, ch) for ch in token)
    if translated.isdigit():
        return int(translated)
    if re.fullmatch(r"[ivxlcdmIVXLCDM]+", token):
        return _roman_to_int(token)
    return None


_PAGE_LABEL_RE = re.compile(
    r"(?:page|pg\.?|p\.|పేజీ|పుట|पृष्ठ|पेज)\s*[:#-]?\s*"
    r"([0-9౦-౯०-९]+|[ivxlcdmIVXLCDM]+)\b", re.IGNORECASE)
# A line that is (almost) only a number: "12", "- 12 -", "[12]", "xii".
_NUMBER_LINE_RE = re.compile(
    r"^[\s\-–—|·•\[\](){}<>~_=]*"
    r"([0-9౦-౯०-९]{1,5}|[ivxlcdmIVXLCDM]{1,7})"
    r"[\s\-–—|·•\[\](){}<>~_=.:;]*$")
# "12 | Book Title" or "Book Title | 12" style running heads.
_EDGE_NUMBER_RE = re.compile(
    r"^(?:([0-9౦-౯०-९]{1,5})\s*[|·•\-–—:]\s+.+"
    r"|.+\s*[|·•\-–—:]\s*([0-9౦-౯०-९]{1,5}))$")


def printed_page_number_info(text: str, edge_lines: int = 3) -> dict | None:
    """Detect the printed folio (page number) of an OCR page.

    Only the first/last ``edge_lines`` non-empty lines are examined,
    so verse/section numbers in the body are never mistaken for the
    folio.  Returns ``{number, raw, line, line_index, position,
    confidence}`` (``position`` is ``"top"``/``"bottom"``,
    ``line_index`` counts non-empty lines) or ``None``.
    """
    lines = _nonempty_lines(text)
    if not lines:
        return None
    candidates = []
    seen_indexes = set()
    for position, indexes in (
            ("top", range(min(edge_lines, len(lines)))),
            ("bottom", range(len(lines) - 1,
                             max(-1, len(lines) - 1 - edge_lines), -1))):
        for index in indexes:
            if index in seen_indexes:
                continue
            seen_indexes.add(index)
            line = lines[index]
            labelled = _PAGE_LABEL_RE.search(line)
            if labelled:
                number = parse_number_token(labelled.group(1))
                if number is not None:
                    candidates.append((0.95, number, labelled.group(1),
                                       line, index, position))
                    continue
            bare = _NUMBER_LINE_RE.match(line)
            if bare:
                number = parse_number_token(bare.group(1))
                # A lone roman token could be a word ("di"); require
                # digits, or a roman numeral on its own short line.
                if number is not None and (
                        any(ch.isdigit() or ch in _DIGIT_MAP
                            for ch in bare.group(1))
                        or len(line) <= 7):
                    candidates.append((0.9, number, bare.group(1),
                                       line, index, position))
                    continue
            edge = _EDGE_NUMBER_RE.match(line)
            if edge and len(line) <= 80:
                token = edge.group(1) or edge.group(2)
                number = parse_number_token(token)
                if number is not None:
                    candidates.append((0.7, number, token,
                                       line, index, position))
    if not candidates:
        return None
    # Highest confidence; on a tie prefer the bottom folio (the most
    # common placement in printed books), then the outermost line.
    candidates.sort(key=lambda c: (c[0], c[5] == "bottom",
                                   -min(c[4], len(lines) - 1 - c[4])),
                    reverse=True)
    confidence, number, raw, line, index, position = candidates[0]
    return {"number": number, "raw": raw, "line": line,
            "line_index": index, "position": position,
            "confidence": confidence}


def detect_printed_page_number(text: str, edge_lines: int = 3) -> int | None:
    """Printed folio of an OCR page, or ``None`` (see
    :func:`printed_page_number_info`)."""
    info = printed_page_number_info(text, edge_lines=edge_lines)
    return info["number"] if info else None


def strip_printed_page_number(text: str, edge_lines: int = 3) -> str:
    """Page text with its printed folio removed.

    A bare-number line is dropped whole; a running head such as
    ``"Book Title | 12"`` keeps the title and loses only the number.
    Text without a detectable folio is returned unchanged.
    """
    info = printed_page_number_info(text, edge_lines=edge_lines)
    if not info:
        return text or ""
    lines = (text or "").splitlines()
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    if info["line_index"] >= len(nonempty):
        return text or ""
    target = nonempty[info["line_index"]]
    line = lines[target].strip()
    if _NUMBER_LINE_RE.match(line) or _PAGE_LABEL_RE.fullmatch(line):
        del lines[target]
    else:
        cleaned = _PAGE_LABEL_RE.sub("", line)
        cleaned = re.sub(
            r"^(?:[0-9౦-౯०-९]{1,5}\s*[|·•\-–—:]\s*)"
            r"|(?:\s*[|·•\-–—:]\s*[0-9౦-౯०-९]{1,5})$", "", cleaned)
        lines[target] = cleaned.strip(" |·•-–—:")
        if not lines[target]:
            del lines[target]
    return "\n".join(lines).strip("\n")


# ---------------------------------------------------------------------------
# Title suggestion / safe filename
# ---------------------------------------------------------------------------

_TITLE_SKIP_RE = re.compile(
    r"isbn|copyright|©|all rights reserved|printed (?:in|at|by)|"
    r"publisher|published by|price|rs\.?\s*\d|www\.|https?://|"
    r"విషయ\s*సూచిక|contents|index|ముద్రణ|ప్రచురణ|వెల\s*[:：]",
    re.IGNORECASE)


def _title_candidate_score(line: str, position: int) -> float:
    text = line.strip(" -–—|·•*#")
    letters = sum(1 for ch in text if ch.isalpha())
    if letters < 3 or len(text) > 90 or len(text.split()) > 12:
        return -1.0
    if _TITLE_SKIP_RE.search(text):
        return -1.0
    if _NUMBER_LINE_RE.match(text):
        return -1.0
    if text.endswith((".", ",", ";")) and len(text.split()) > 5:
        return -1.0  # looks like body prose, not a title
    score = 10.0 - position * 1.5  # earlier lines win
    if 8 <= len(text) <= 60:
        score += 3.0
    if len(text.split()) <= 6:
        score += 2.0
    if text.isupper() and any(ch.isalpha() for ch in text):
        score += 1.0
    if chapter_heading_info(text):
        return -1.0  # "Chapter 1" is not the book title
    return score


def suggest_title(pages, fallback: str = "Scanned Book",
                  filename: str | None = None) -> str:
    """Suggest a book title from the first pages' OCR text.

    Prefers a short, early, non-prose line from the first two pages,
    skipping folios, copyright/publisher lines and chapter headings.
    Falls back to a cleaned-up ``filename`` stem, then ``fallback``.
    This is a suggestion for the user to confirm, never a certainty.
    """
    coerced = _coerce_pages(pages)
    best, best_score = None, 0.0
    for page_index, page in enumerate(coerced[:2]):
        text = strip_printed_page_number(page["text"])
        for position, line in enumerate(_nonempty_lines(text)[:12]):
            score = _title_candidate_score(
                line, position + page_index * 12)
            if score > best_score:
                best, best_score = line.strip(" -–—|·•*#"), score
    if best:
        return re.sub(r"\s+", " ", best).strip()
    if filename:
        stem = re.sub(r"\.[A-Za-z0-9]{1,8}$", "", filename.strip())
        stem = re.sub(r"[-_]+", " ", stem).strip()
        if stem:
            return stem
    return fallback


_WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | \
    {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)}


def safe_filename(title: str, extension: str | None = None,
                  max_length: int = 80,
                  fallback: str = "scanned-book") -> str:
    """Filesystem-safe filename from a (possibly Telugu) title.

    Keeps Unicode letters (a Telugu title stays Telugu), replaces
    path separators and other unsafe characters, collapses whitespace
    to hyphens, trims trailing dots/spaces (Windows), avoids reserved
    device names, and caps the length without splitting a combining
    character from its base letter where avoidable.
    """
    name = unicodedata.normalize("NFC", title or "")
    name = "".join(
        ch if (ch.isalnum() or ch in " -_." or
               unicodedata.category(ch).startswith("M")) else " "
        for ch in name)
    name = re.sub(r"\s+", "-", name.strip(" .-_"))
    name = re.sub(r"-{2,}", "-", name).strip("-.")
    if not name:
        name = fallback
    if name.casefold() in _WINDOWS_RESERVED:
        name = f"{name}-book"
    ext = ""
    if extension:
        ext = "." + extension.strip().lstrip(".").lower()
        ext = re.sub(r"[^a-z0-9.]", "", ext)
        if ext == ".":
            ext = ""
    limit = max(8, max_length - len(ext))
    if len(name) > limit:
        name = name[:limit].rstrip("-.")
        # Do not leave a dangling combining mark at the cut.
        while name and unicodedata.category(name[-1]).startswith("M"):
            name = name[:-1]
        name = name.rstrip("-.") or fallback
    return name + ext


# ---------------------------------------------------------------------------
# Telugu spell-check (flag + suggest; never auto-change)
# ---------------------------------------------------------------------------

# Small bundled list of very common Telugu words.  Deliberately modest:
# unknown-word flagging is advisory for human review, so a word absent
# here is "not in the small dictionary", not "wrong".
COMMON_TELUGU_WORDS = (
    "అంతా", "అందరూ", "అక్కడ", "అప్పుడు", "అయినా", "అలాగే", "అవి",
    "అతను", "అతడు", "అది", "అని", "అన్నాడు", "అన్ని", "అమ్మ", "అయ్య",
    "ఆయన", "ఆమె", "ఇక్కడ", "ఇది", "ఇప్పుడు", "ఇలా", "ఇవి", "ఇంకా",
    "ఉంది", "ఉన్నాడు", "ఉన్నారు", "ఉన్నాయి", "ఊరు", "ఎక్కడ", "ఎప్పుడు",
    "ఎలా", "ఎవరు", "ఏమి", "ఏమిటి", "ఒక", "ఒకటి", "కానీ", "కాదు",
    "కూడా", "కోసం", "గ్రామం", "చాలా", "చేసాడు", "చేయాలి", "జీవితం",
    "తండ్రి", "తల్లి", "తరువాత", "తాను", "తెలుగు", "దేవుడు", "దేశం",
    "నగరం", "నమస్కారం", "నాన్న", "నీరు", "నేను", "పని", "పిల్లలు",
    "పుస్తకం", "పుస్తకము", "ప్రజలు", "ప్రపంచం", "ప్రేమ", "భక్తి",
    "భగవంతుడు", "భూమి", "మంచి", "మనం", "మనసు", "మరి", "మళ్లీ",
    "మాట", "మాత్రమే", "మానవుడు", "మీరు", "ముందు", "మొదటి", "యొక్క",
    "రాజు", "రోజు", "లేదు", "లోకం", "వారు", "విద్య", "విషయం",
    "వెళ్లాడు", "వచ్చాడు", "శక్తి", "శాంతి", "సత్యం", "సమయం",
    "సంవత్సరం", "స్త్రీ", "హృదయం", "క్షమించండి", "ధన్యవాదాలు",
    "అధ్యాయం", "అధ్యాయము", "భాగం", "భాగము", "కథ", "కవిత",
    "గీతం", "పద్యం", "శ్లోకం", "మంత్రం", "పూజ", "గురువు", "శిష్యుడు",
    "ధర్మం", "కర్మ", "జ్ఞానం", "మోక్షం", "ఆత్మ", "ప్రాణం", "శరీరం",
    "మరణం", "జన్మ", "సుఖం", "దుఃఖం", "భయం", "కోపం", "నమ్మకం",
    "విశ్వాసం", "కరుణ", "దయ", "న్యాయం", "స్వేచ్ఛ", "ఆనందం",
    "పేజీ", "పుట", "విషయసూచిక", "ముందుమాట", "పీఠిక", "ఉపోద్ఘాతం",
    "అనుబంధం", "గ్రంథం", "రచయిత", "ప్రచురణ", "ముద్రణ",
)

_TELUGU_TOKEN_RE = re.compile(r"[\u0C00-\u0C7F]+")
# Common case/number suffixes: a known stem + one of these is treated
# as known, which keeps the flag list short enough to be useful.
_TELUGU_SUFFIXES = ("లలో", "లకు", "లను", "లతో", "లది", "లు", "లో",
                    "కు", "కి", "ను", "ని", "తో", "గా", "ది", "ము",
                    "మైన", "వైన", "యైన", "పై", "కై", "చే", "చేత")


def telugu_wordlist(extra_words=None) -> frozenset:
    """Bundled Telugu wordlist for spell-check flagging.

    ``COMMON_TELUGU_WORDS`` plus, when importable, the Telugu glosses
    from the existing Sanskrit glossary (``glossary.GLOSSARY`` values,
    split on ``/`` and spaces).  Import failure is not an error -- the
    common-words list alone is used.  ``extra_words`` (e.g. a user
    dictionary) is merged in.
    """
    words = set(COMMON_TELUGU_WORDS)
    try:
        from .glossary import GLOSSARY
    except Exception:
        GLOSSARY = {}
    for gloss in GLOSSARY.values():
        gloss = re.sub(r"\([^)]*\)", " ", gloss)
        for token in _TELUGU_TOKEN_RE.findall(gloss):
            if len(token) >= 2:
                words.add(token)
    if extra_words:
        words.update(word.strip() for word in extra_words if word.strip())
    return frozenset(words)


def _telugu_word_known(word: str, wordlist) -> bool:
    if word in wordlist:
        return True
    for suffix in _TELUGU_SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            if word[:-len(suffix)] in wordlist:
                return True
    return False


def check_telugu_spelling(text: str, extra_words=None,
                          max_suggestions: int = 3) -> list[dict]:
    """Flag Telugu words absent from the small bundled dictionary.

    Returns ``[{word, count, suggestions: [{word, score}]}]`` sorted
    by frequency then word.  Suggestions are near matches from the
    dictionary only.  The input text is never modified -- applying a
    suggestion is a human decision.
    """
    wordlist = telugu_wordlist(extra_words)
    counts = Counter(
        token for token in _TELUGU_TOKEN_RE.findall(text or "")
        if len(token) >= 2)
    flagged = []
    for word, count in counts.items():
        if _telugu_word_known(word, wordlist):
            continue
        close = difflib.get_close_matches(
            word, wordlist, n=max_suggestions, cutoff=0.72)
        suggestions = [{
            "word": candidate,
            "score": round(difflib.SequenceMatcher(
                None, word, candidate).ratio(), 4),
        } for candidate in close]
        flagged.append({"word": word, "count": count,
                        "suggestions": suggestions})
    flagged.sort(key=lambda item: (-item["count"], item["word"]))
    return flagged


# Friendly alias.
spellcheck_telugu = check_telugu_spelling


def spelling_report(text: str, extra_words=None) -> dict:
    """Summary wrapper around :func:`check_telugu_spelling`.

    ``auto_changed`` is always ``False``: this module flags and
    suggests, it never rewrites the user's text.
    """
    tokens = [token for token in _TELUGU_TOKEN_RE.findall(text or "")
              if len(token) >= 2]
    unknown = check_telugu_spelling(text, extra_words=extra_words)
    unknown_count = sum(item["count"] for item in unknown)
    return {
        "checked": len(tokens),
        "known": len(tokens) - unknown_count,
        "unknown": unknown_count,
        "unknown_words": unknown,
        "dictionary_size": len(telugu_wordlist(extra_words)),
        "auto_changed": False,
    }


# ---------------------------------------------------------------------------
# Table / column preservation heuristics
# ---------------------------------------------------------------------------

def split_columns(line: str, min_gap: int = 2) -> list[str]:
    """Split a line into table cells.

    Cells are separated by tabs, ``|`` pipes, or runs of at least
    ``min_gap`` spaces (how OCR usually renders column gaps).
    Leading/trailing pipe borders are dropped.  A plain prose line
    returns a single cell.
    """
    text = (line or "").strip()
    if not text:
        return []
    if "|" in text:
        cells = [cell.strip() for cell in text.strip("|").split("|")]
        return [cell for cell in cells if cell != ""] or [text]
    cells = re.split(r"\t+| {%d,}" % max(2, min_gap), text)
    return [cell.strip() for cell in cells if cell.strip()]


def is_tabular_line(line: str, min_gap: int = 2) -> bool:
    """True when a line splits into 2+ cells (see :func:`split_columns`).

    Lines of only dashes/pipes (Markdown separators, rules) are not
    tabular content.
    """
    text = (line or "").strip()
    if not text or re.fullmatch(r"[\s|:\-_=+]+", text):
        return False
    return len(split_columns(text, min_gap=min_gap)) >= 2


def detect_table(lines) -> dict:
    """Judge whether a block of lines is a table.

    ``lines`` is a list of strings or one multi-line string.  A table
    needs 2+ tabular lines whose cell counts mostly agree.
    Returns ``{is_table, rows, column_count, confidence,
    tabular_lines, total_lines}``; ``rows`` is the parsed cells of the
    tabular lines (padded to ``column_count``).
    """
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = []
    total = 0
    for line in lines or []:
        if not line.strip():
            continue
        total += 1
        if is_tabular_line(line):
            rows.append(split_columns(line))
    if len(rows) < 2 or total == 0:
        return {"is_table": False, "rows": rows, "column_count": 0,
                "confidence": 0.0, "tabular_lines": len(rows),
                "total_lines": total}
    widths = Counter(len(row) for row in rows)
    column_count, agreeing = widths.most_common(1)[0]
    confidence = round((len(rows) / total) * (agreeing / len(rows)), 4)
    padded = [row + [""] * (column_count - len(row)) if len(row) < column_count
              else row[:column_count] for row in rows]
    return {"is_table": confidence >= 0.5 and column_count >= 2,
            "rows": padded, "column_count": column_count,
            "confidence": confidence, "tabular_lines": len(rows),
            "total_lines": total}


def extract_tables(text: str) -> list[dict]:
    """All table-like blocks in page text.

    Consecutive tabular lines form a block; blocks that pass
    :func:`detect_table` are returned as ``{start_line, end_line,
    rows, column_count, confidence}`` (line indexes into
    ``text.splitlines()``).
    """
    lines = (text or "").splitlines()
    tables = []
    start = None
    for index, line in enumerate(lines + [""]):
        if line.strip() and is_tabular_line(line):
            if start is None:
                start = index
            continue
        if start is not None:
            block = lines[start:index]
            info = detect_table(block)
            if info["is_table"]:
                tables.append({
                    "start_line": start, "end_line": index - 1,
                    "rows": info["rows"],
                    "column_count": info["column_count"],
                    "confidence": info["confidence"],
                })
            start = None
    return tables


def rows_to_markdown_table(rows, header: bool = True) -> str:
    """Render parsed rows as a GitHub-flavoured Markdown table.

    Pipes and newlines inside cells are escaped/flattened.  With
    ``header=False`` an empty header row is synthesised (Markdown
    tables require one).
    """
    rows = [[str(cell).replace("|", "\\|").replace("\n", " ").strip()
             for cell in row] for row in rows if row]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    if header:
        head, body = rows[0], rows[1:]
    else:
        head, body = [""] * width, rows
    lines = ["| " + " | ".join(head) + " |",
             "| " + " | ".join("---" for _ in range(width)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def text_to_markdown_preserving_tables(text: str) -> str:
    """Page text -> Markdown, with tabular blocks as Markdown tables.

    Non-tabular lines pass through unchanged (paragraph breaks kept).
    """
    lines = (text or "").splitlines()
    tables = {table["start_line"]: table for table in extract_tables(text)}
    out, index = [], 0
    while index < len(lines):
        table = tables.get(index)
        if table:
            out.append(rows_to_markdown_table(table["rows"]))
            index = table["end_line"] + 1
        else:
            out.append(lines[index])
            index += 1
    return "\n".join(out).strip("\n")


def _box_fields(box) -> dict:
    if isinstance(box, dict):
        return {"text": box.get("text") or "",
                "x": float(box.get("x", 0)), "y": float(box.get("y", 0)),
                "w": float(box.get("w", box.get("width", 0))),
                "h": float(box.get("h", box.get("height", 0)))}
    text, x, y, w, h = box
    return {"text": text, "x": float(x), "y": float(y),
            "w": float(w), "h": float(h)}


def detect_columns_from_boxes(boxes, page_width: float | None = None,
                              min_gutter: float | None = None) -> dict:
    """Detect a two-column layout from OCR line boxes.

    ``boxes`` are ``{text,x,y,w,h}`` dicts (or 5-tuples) in any
    consistent unit.  Finds the widest vertical gutter in the middle
    of the page that no line box crosses, with at least two boxes on
    each side.  Returns ``{column_count, gutter_x, columns,
    reading_order_text}`` where ``columns`` are box lists sorted
    top-to-bottom and ``reading_order_text`` reads the left column
    fully before the right (the correct order for two-column pages).
    Single-column pages return ``column_count == 1``.
    """
    parsed = [fields for fields in
              (_box_fields(box) for box in boxes or [])
              if fields["text"].strip()]
    if not parsed:
        return {"column_count": 0, "gutter_x": None, "columns": [],
                "reading_order_text": ""}
    width = page_width or max(b["x"] + b["w"] for b in parsed)
    gutter_min = min_gutter if min_gutter is not None else max(8.0, width * 0.02)

    def single():
        column = sorted(parsed, key=lambda b: (b["y"], b["x"]))
        return {"column_count": 1, "gutter_x": None, "columns": [column],
                "reading_order_text": "\n".join(b["text"] for b in column)}

    if len(parsed) < 4 or width <= 0:
        return single()
    # Candidate gutters: gaps between one box's right edge and the
    # next box's left edge, restricted to the page's middle band.
    edges = sorted({round(b["x"], 1) for b in parsed} |
                   {round(b["x"] + b["w"], 1) for b in parsed})
    best = None  # (gutter_width, gutter_center, left, right)
    for lo, hi in zip(edges, edges[1:]):
        if hi - lo < gutter_min:
            continue
        center = (lo + hi) / 2
        if not width * 0.2 <= center <= width * 0.8:
            continue
        left = [b for b in parsed if b["x"] + b["w"] <= lo + 0.5]
        right = [b for b in parsed if b["x"] >= hi - 0.5]
        if len(left) + len(right) != len(parsed):
            continue  # some box crosses this gutter
        if len(left) < 2 or len(right) < 2:
            continue
        if best is None or hi - lo > best[0]:
            best = (hi - lo, center, left, right)
    if best is None:
        return single()
    _, center, left, right = best
    columns = [sorted(left, key=lambda b: (b["y"], b["x"])),
               sorted(right, key=lambda b: (b["y"], b["x"]))]
    return {
        "column_count": 2,
        "gutter_x": round(center, 2),
        "columns": columns,
        "reading_order_text": "\n".join(
            box["text"] for column in columns for box in column),
    }


# ---------------------------------------------------------------------------
# Chapter detection / split
# ---------------------------------------------------------------------------

_NUMBER_WORDS = (
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"మొదటి|రెండవ|మూడవ|నాల్గవ|ఐదవ|ఆరవ|ఏడవ|ఎనిమిదవ|తొమ్మిదవ|పదవ|"
    r"प्रथम|द्वितीय|तृतीय|चतुर्थ|पञ्चम"
)
_CHAPTER_RE = re.compile(
    r"^(?:"
    r"(?P<kind_en>chapter|part|book|section)\s+"
    r"(?P<num_en>[0-9]+|[ivxlcdm]+|" + _NUMBER_WORDS + r")\b"
    r"|(?P<kind_te>అధ్యాయం|అధ్యాయము|భాగం|భాగము|ప్రకరణం|ప్రకరణము|"
    r"సర్గ|కాండ|కాండము|పర్వం|పర్వము)\s*[-–—:]?\s*"
    r"(?P<num_te>[0-9౦-౯]+|" + _NUMBER_WORDS + r")?"
    r"|(?P<num_te_first>[0-9౦-౯]+)\s*(?:వ)?\s*"
    r"(?P<kind_te2>అధ్యాయం|అధ్యాయము|భాగం|భాగము)"
    r"|(?P<kind_hi>अध्याय|भाग|प्रकरण|सर्ग|काण्ड|पर्व)\s*[-–—:]?\s*"
    r"(?P<num_hi>[0-9०-९]+|[ivxlcdm]+)?"
    # NB: \b fails after Indic combining marks (e.g. ం) at line end,
    # so require an explicit separator or end-of-line instead.
    r")(?=$|[\s\-–—:.])\s*[-–—:.]?\s*(?P<rest>.*)$",
    re.IGNORECASE)


def chapter_heading_info(line: str) -> dict | None:
    """Parse a chapter-heading line, or ``None``.

    Recognises explicit headings only -- ``Chapter 3``, ``Part II``,
    ``అధ్యాయం ౩``, ``౩వ అధ్యాయం``, ``अध्याय ३``, and Markdown
    ``# Heading`` -- so ordinary short prose lines never split a
    book.  Returns ``{title, kind, number, raw}`` where ``number``
    may be ``None`` (unnumbered heading) and ``title`` includes any
    trailing heading text (``Chapter 3: The Journey``).
    """
    text = (line or "").strip()
    if not text or len(text) > 120:
        return None
    markdown = re.match(r"^#{1,3}\s+(.+)$", text)
    if markdown:
        title = markdown.group(1).strip()
        inner = chapter_heading_info(title)
        if inner:
            inner["raw"] = text
            return inner
        return {"title": title, "kind": "heading", "number": None,
                "raw": text}
    match = _CHAPTER_RE.match(text.strip("*_ "))
    if not match:
        return None
    groups = match.groupdict()
    kind = (groups.get("kind_en") or groups.get("kind_te") or
            groups.get("kind_te2") or groups.get("kind_hi") or "chapter")
    number_token = (groups.get("num_en") or groups.get("num_te") or
                    groups.get("num_te_first") or groups.get("num_hi"))
    number = parse_number_token(number_token) if number_token else None
    # A bare "భాగం" inside a long sentence is not a heading; explicit
    # headings are short lines.
    if len(text.split()) > 10:
        return None
    # Unnumbered Telugu/Hindi headings must stand alone or use a
    # colon/dash ("అధ్యాయం: ప్రయాణం"); "అధ్యాయం గురించి..." is prose.
    if number is None and not groups.get("kind_en"):
        if not re.fullmatch(
                re.escape(kind) + r"\s*(?:[-–—:]\s*.+)?",
                text.strip("*_ "), re.IGNORECASE):
            return None
    return {"title": text.strip("*_ "), "kind": kind.lower(),
            "number": number, "raw": text}


def is_chapter_heading(line: str) -> bool:
    """True when ``line`` is an explicit chapter heading."""
    return chapter_heading_info(line) is not None


def detect_chapters(pages) -> list[dict]:
    """Split pages into chapters at explicit headings.

    Returns ``[{title, number, start_page, end_page, pages, text}]``
    where ``pages`` are ``{page_no, text}`` segments (a page split by
    a mid-page heading contributes a segment to each chapter) and
    ``text`` is the chapter's joined text including its heading.
    Content before the first heading becomes a front-matter chapter
    with ``title=None``; a book with no headings is one such chapter.
    Empty chapters are dropped.
    """
    coerced = _coerce_pages(pages)
    chapters: list[dict] = []
    current = {"title": None, "number": None, "pages": []}

    def flush():
        segments = [seg for seg in current["pages"] if seg["text"].strip()]
        if segments or current["title"]:
            chapters.append({
                "title": current["title"],
                "number": current["number"],
                "start_page": segments[0]["page_no"] if segments else None,
                "end_page": segments[-1]["page_no"] if segments else None,
                "pages": segments,
                "text": "\n\n".join(seg["text"].strip()
                                    for seg in segments),
            })

    for page in coerced:
        buffer: list[str] = []

        def flush_buffer():
            if buffer and "\n".join(buffer).strip():
                current["pages"].append(
                    {"page_no": page["page_no"],
                     "text": "\n".join(buffer).strip("\n")})
            buffer.clear()

        for line in (page["text"] or "").splitlines():
            info = chapter_heading_info(line)
            if info:
                flush_buffer()
                flush()
                current = {"title": info["title"],
                           "number": info["number"], "pages": []}
                buffer.append(line.strip())
            else:
                buffer.append(line)
        flush_buffer()
    flush()
    return chapters


# Friendly alias.
split_into_chapters = detect_chapters


# ---------------------------------------------------------------------------
# Markdown / HTML export
# ---------------------------------------------------------------------------

def _looks_like_chapters(items) -> bool:
    return bool(items) and isinstance(items, (list, tuple)) and \
        isinstance(items[0], dict) and "title" in items[0] and \
        ("pages" in items[0] or "text" in items[0]) and \
        "page_no" not in items[0]


def _markdown_body(text: str) -> str:
    """Page/chapter text as Markdown (tables preserved, headings kept)."""
    out = []
    for block in re.split(r"\n\s*\n", (text or "").strip()):
        block = block.strip("\n")
        if not block.strip():
            continue
        lines = block.splitlines()
        if len(lines) == 1 and chapter_heading_info(lines[0]):
            out.append("## " + lines[0].strip().lstrip("# ").strip())
        elif extract_tables(block):
            out.append(text_to_markdown_preserving_tables(block))
        else:
            out.append(block.strip())
    return "\n\n".join(out)


def chapters_to_markdown(chapters, title: str | None = None) -> str:
    """Chapters (from :func:`detect_chapters`) -> Markdown document."""
    parts = []
    if title:
        parts.append(f"# {title.strip()}")
    for chapter in chapters or []:
        heading = chapter.get("title")
        text = chapter.get("text") or "\n\n".join(
            page.get("text", "") for page in chapter.get("pages", []))
        # The heading line is part of chapter text; emit it once as
        # a Markdown heading and drop it from the body.
        lines = text.splitlines()
        if heading and lines and lines[0].strip() == heading.strip():
            text = "\n".join(lines[1:]).strip("\n")
        if heading:
            parts.append(f"## {heading.strip().lstrip('# ').strip()}")
        body = _markdown_body(text)
        if body:
            parts.append(body)
    return "\n\n".join(parts).strip() + "\n" if parts else ""


def pages_to_markdown(pages, title: str | None = None,
                      include_page_markers: bool = True,
                      split_chapters: bool = False) -> str:
    """OCR pages -> Markdown document.

    With ``split_chapters=True`` pages are first split at chapter
    headings; otherwise each page is a section, optionally preceded
    by an HTML-comment page marker (invisible when rendered, useful
    for tracing text back to the scan).  Tabular blocks become
    Markdown tables.
    """
    if _looks_like_chapters(pages):
        return chapters_to_markdown(pages, title=title)
    coerced = _coerce_pages(pages)
    if split_chapters:
        return chapters_to_markdown(detect_chapters(coerced), title=title)
    parts = []
    if title:
        parts.append(f"# {title.strip()}")
    for page in coerced:
        if include_page_markers:
            parts.append(f"<!-- page {page['page_no']} -->")
        body = _markdown_body(page["text"])
        if body:
            parts.append(body)
    return "\n\n".join(parts).strip() + "\n" if parts else ""


_HTML_STYLE = (
    "body{font-family:Georgia,'Noto Serif Telugu',serif;max-width:44em;"
    "margin:2em auto;padding:0 1em;line-height:1.7}"
    "h1,h2{line-height:1.3}table{border-collapse:collapse;margin:1em 0}"
    "th,td{border:1px solid #999;padding:.3em .6em;text-align:left}"
    ".page-marker{color:#888;font-size:.85em}"
)


def _html_body(text: str) -> str:
    out = []
    for block in re.split(r"\n\s*\n", (text or "").strip()):
        block = block.strip("\n")
        if not block.strip():
            continue
        lines = block.splitlines()
        if len(lines) == 1 and chapter_heading_info(lines[0]):
            heading = lines[0].strip().lstrip("# ").strip()
            out.append(f"<h2>{_html.escape(heading)}</h2>")
            continue
        tables = extract_tables(block)
        if tables:
            rendered, index = [], 0
            table_by_start = {t["start_line"]: t for t in tables}
            while index < len(lines):
                table = table_by_start.get(index)
                if table:
                    rows_html = []
                    for row_index, row in enumerate(table["rows"]):
                        tag = "th" if row_index == 0 else "td"
                        cells = "".join(
                            f"<{tag}>{_html.escape(cell)}</{tag}>"
                            for cell in row)
                        rows_html.append(f"<tr>{cells}</tr>")
                    rendered.append("<table>" + "".join(rows_html) +
                                    "</table>")
                    index = table["end_line"] + 1
                else:
                    if lines[index].strip():
                        rendered.append(
                            f"<p>{_html.escape(lines[index].strip())}</p>")
                    index += 1
            out.extend(rendered)
        else:
            paragraph = "<br>\n".join(
                _html.escape(line.strip()) for line in lines
                if line.strip())
            if paragraph:
                out.append(f"<p>{paragraph}</p>")
    return "\n".join(out)


def _html_document(title: str, body: str, lang: str) -> str:
    safe_title = _html.escape(title or "Scanned Book")
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="{_html.escape(lang, quote=True)}">\n<head>\n'
        '<meta charset="utf-8">\n'
        f"<title>{safe_title}</title>\n"
        f"<style>{_HTML_STYLE}</style>\n</head>\n<body>\n"
        f"<h1>{safe_title}</h1>\n{body}\n</body>\n</html>\n")


def chapters_to_html(chapters, title: str | None = None,
                     lang: str | None = None) -> str:
    """Chapters -> a standalone HTML document (all text escaped)."""
    chapters = list(chapters or [])
    if lang is None:
        combined = "\n".join(chapter.get("text", "") for chapter in chapters)
        detected = detect_language(combined)["language"]
        lang = {"telugu": "te", "telugu-english": "te", "hindi": "hi",
                "sanskrit": "sa", "english": "en"}.get(detected, "en")
    parts = []
    for chapter in chapters:
        heading = chapter.get("title")
        text = chapter.get("text") or "\n\n".join(
            page.get("text", "") for page in chapter.get("pages", []))
        lines = text.splitlines()
        if heading and lines and lines[0].strip() == heading.strip():
            text = "\n".join(lines[1:]).strip("\n")
        if heading:
            clean = heading.strip().lstrip("# ").strip()
            parts.append(f"<h2>{_html.escape(clean)}</h2>")
        body = _html_body(text)
        if body:
            parts.append(body)
    return _html_document(title or "Scanned Book", "\n".join(parts), lang)


def pages_to_html(pages, title: str | None = None,
                  include_page_markers: bool = True,
                  split_chapters: bool = False,
                  lang: str | None = None) -> str:
    """OCR pages -> a standalone HTML document (all text escaped)."""
    if _looks_like_chapters(pages):
        return chapters_to_html(pages, title=title, lang=lang)
    coerced = _coerce_pages(pages)
    if split_chapters:
        return chapters_to_html(detect_chapters(coerced), title=title,
                                lang=lang)
    if lang is None:
        detected = detect_language_from_pages(coerced)["language"]
        lang = {"telugu": "te", "telugu-english": "te", "hindi": "hi",
                "sanskrit": "sa", "english": "en"}.get(detected, "en")
    parts = []
    for page in coerced:
        if include_page_markers:
            parts.append(
                f'<p class="page-marker">— page {page["page_no"]} —</p>')
        body = _html_body(page["text"])
        if body:
            parts.append(body)
    return _html_document(title or "Scanned Book", "\n".join(parts), lang)


# ---------------------------------------------------------------------------
# Header / footer / watermark repeated-line removal
# ---------------------------------------------------------------------------

def _repeated_line_key(line: str) -> str:
    """Key for comparing running heads across pages.

    Digits (folios) and punctuation are normalised away, so
    ``"My Book | 12"`` and ``"My Book | 13"`` share a key.
    """
    text = unicodedata.normalize("NFC", line or "").casefold()
    text = "".join(_DIGIT_MAP.get(ch, ch) for ch in text)
    text = re.sub(r"\d+", "#", text)
    text = "".join(
        ch if (ch.isalnum() or ch == "#" or ch.isspace()
               or unicodedata.category(ch).startswith("M")) else " "
        for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def find_repeated_lines(pages, min_pages: int = 3,
                        min_ratio: float = 0.5,
                        edge_lines: int = 3) -> list[dict]:
    """Lines repeated at page edges across many pages.

    Only the first/last ``edge_lines`` non-empty lines of each page
    are considered (running heads/feet live there; repeated body
    lines such as refrains are left alone).  A line qualifies when it
    appears on at least ``min_pages`` pages and at least
    ``min_ratio`` of all pages (for very short documents the page
    count requirement relaxes to 2).  Returns ``[{line, key, count,
    pages, positions}]``.
    """
    coerced = _coerce_pages(pages)
    if len(coerced) < 2:
        return []
    required = min(min_pages, len(coerced))
    if len(coerced) >= 4:
        required = max(required, math.ceil(min_ratio * len(coerced)))
    else:
        required = max(2, required)
    seen: dict[str, dict] = {}
    for page in coerced:
        lines = _nonempty_lines(page["text"])
        edge = {}
        for index in range(min(edge_lines, len(lines))):
            edge[index] = "top"
        for index in range(max(0, len(lines) - edge_lines), len(lines)):
            edge.setdefault(index, "bottom")
        counted_here = set()
        for index, position in edge.items():
            line = lines[index]
            # Running heads/feet are short and not sentences; a long
            # repeated edge line is body prose (e.g. on short pages
            # where the edge band covers most of the page).
            if len(line) > 90 or (len(line) > 40
                                  and line.endswith((".", "।", "॥"))):
                continue
            key = _repeated_line_key(line)
            if len(key) < 2 or key in counted_here:
                continue
            counted_here.add(key)
            entry = seen.setdefault(key, {
                "line": lines[index], "key": key, "count": 0,
                "pages": [], "positions": []})
            entry["count"] += 1
            entry["pages"].append(page["page_no"])
            if position not in entry["positions"]:
                entry["positions"].append(position)
    repeated = [entry for entry in seen.values()
                if entry["count"] >= required]
    repeated.sort(key=lambda entry: (-entry["count"], entry["line"]))
    return repeated


def _remove_lines_by_key(pages, keys: set, edge_lines: int) -> list[dict]:
    cleaned = []
    for page in pages:
        lines = (page["text"] or "").splitlines()
        nonempty = [i for i, line in enumerate(lines) if line.strip()]
        edge_indexes = set(nonempty[:edge_lines]) | \
            set(nonempty[-edge_lines:]) if nonempty else set()
        kept = [line for i, line in enumerate(lines)
                if not (i in edge_indexes and
                        _repeated_line_key(line) in keys)]
        cleaned.append({"page_no": page["page_no"],
                        "text": "\n".join(kept).strip("\n")})
    return cleaned


def remove_headers_footers(pages, min_pages: int = 3,
                           min_ratio: float = 0.5, edge_lines: int = 3,
                           return_report: bool = False):
    """Remove repeated running heads/feet from OCR pages.

    Returns cleaned ``[{page_no, text}]``; with
    ``return_report=True`` returns ``(cleaned, removed)`` where
    ``removed`` is the :func:`find_repeated_lines` report, so the UI
    can show exactly what was stripped.
    """
    coerced = _coerce_pages(pages)
    repeated = find_repeated_lines(coerced, min_pages=min_pages,
                                   min_ratio=min_ratio,
                                   edge_lines=edge_lines)
    # Never strip a chapter heading just because it recurs at edges.
    repeated = [entry for entry in repeated
                if not chapter_heading_info(entry["line"])]
    cleaned = _remove_lines_by_key(
        coerced, {entry["key"] for entry in repeated}, edge_lines)
    if return_report:
        return cleaned, repeated
    return cleaned


_WATERMARK_RE = re.compile(
    r"watermark|draft|sample copy|do not (?:copy|distribute)|"
    r"confidential|for (?:private|personal) use only|"
    r"www\.\S+|https?://\S+|scanned by|digitized by|"
    r"నమూనా ప్రతి|కాపీ చేయవద్దు|ముసాయిదా",
    re.IGNORECASE)


def remove_watermarks(pages, extra_patterns=None,
                      min_ratio: float = 0.6,
                      return_report: bool = False):
    """Remove watermark-like lines from OCR pages.

    Two signals: a line matching known watermark wording/URLs
    (``extra_patterns`` adds caller regexes), or a short line
    repeated *anywhere* on at least ``min_ratio`` of pages (diagonal
    watermarks OCR into the middle of the text).  Body lines that
    merely repeat on a few pages are kept.
    """
    coerced = _coerce_pages(pages)
    patterns = [_WATERMARK_RE]
    for pattern in extra_patterns or []:
        patterns.append(re.compile(pattern, re.IGNORECASE)
                        if isinstance(pattern, str) else pattern)
    # Repeated-anywhere short lines.
    repeated_keys = set()
    if len(coerced) >= 3:
        counts: Counter = Counter()
        examples = {}
        for page in coerced:
            keys_here = set()
            for line in _nonempty_lines(page["text"]):
                if len(line) > 60 or chapter_heading_info(line):
                    continue
                key = _repeated_line_key(line)
                if len(key) >= 3:
                    keys_here.add(key)
                    examples.setdefault(key, line)
            counts.update(keys_here)
        required = max(3, math.ceil(min_ratio * len(coerced)))
        repeated_keys = {key for key, count in counts.items()
                         if count >= required}
    removed: Counter = Counter()
    cleaned = []
    for page in coerced:
        kept = []
        for line in (page["text"] or "").splitlines():
            stripped = line.strip()
            if stripped and (any(p.search(stripped) for p in patterns)
                             or _repeated_line_key(stripped)
                             in repeated_keys):
                removed[stripped] += 1
                continue
            kept.append(line)
        cleaned.append({"page_no": page["page_no"],
                        "text": "\n".join(kept).strip("\n")})
    if return_report:
        report = [{"line": line, "count": count}
                  for line, count in removed.most_common()]
        return cleaned, report
    return cleaned


def strip_headers_footers_watermarks(pages, return_report: bool = False,
                                     **kwargs):
    """Headers/footers then watermarks, in one call."""
    cleaned, heads = remove_headers_footers(
        pages, return_report=True, **kwargs)
    cleaned, marks = remove_watermarks(cleaned, return_report=True)
    if return_report:
        return cleaned, {"headers_footers": heads, "watermarks": marks}
    return cleaned


# ---------------------------------------------------------------------------
# Image cleanup helpers (PIL; imported lazily, input never mutated)
# ---------------------------------------------------------------------------

def enhance_faded_image(image, contrast: float = 1.6,
                        sharpness: float = 1.4,
                        autocontrast_cutoff: float = 1.0):
    """Boost a faded scan: autocontrast, contrast, mild sharpening.

    Colour pages stay colour; the input image is not modified.
    """
    Image, ImageEnhance, ImageFilter, ImageOps = _require_pil()
    if not hasattr(image, "convert"):
        raise TypeError("expected a PIL Image")
    result = ImageOps.autocontrast(image.copy(),
                                   cutoff=autocontrast_cutoff)
    if contrast != 1.0:
        result = ImageEnhance.Contrast(result).enhance(contrast)
    if sharpness != 1.0:
        result = ImageEnhance.Sharpness(result).enhance(sharpness)
    return result


def otsu_threshold(image) -> int:
    """Otsu binarisation threshold (0-255) from the histogram."""
    hist = _as_grayscale(image).histogram()
    total = sum(hist)
    if not total:
        return 128
    sum_all = sum(i * n for i, n in enumerate(hist))
    sum_background = weight_background = 0
    best_variance, best_threshold = -1.0, 128
    for threshold in range(256):
        weight_background += hist[threshold]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += threshold * hist[threshold]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_all - sum_background) / weight_foreground
        variance = weight_background * weight_foreground * \
            (mean_background - mean_foreground) ** 2
        if variance > best_variance:
            best_variance, best_threshold = variance, threshold
    return best_threshold


def binarize_image(image, threshold: int | None = None):
    """Black/white version of a page (mode ``L``, values 0/255).

    ``threshold=None`` uses Otsu's method, which adapts to faded or
    yellowed paper better than a fixed cut.
    """
    gray = _as_grayscale(image)
    cut = otsu_threshold(gray) if threshold is None else int(threshold)
    return gray.point(lambda pixel: 255 if pixel > cut else 0)


# Friendly alias.
threshold_image = binarize_image


def crop_margins(image, padding: int = 10, threshold: int = 245):
    """Crop blank margins, keeping ``padding`` pixels around content.

    Content is anything darker than ``threshold``.  A blank page is
    returned unchanged (as a copy) rather than cropped to nothing.
    """
    gray = _as_grayscale(image)
    mask = gray.point(lambda pixel: 255 if pixel < threshold else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return image.copy()
    left = max(0, bbox[0] - padding)
    upper = max(0, bbox[1] - padding)
    right = min(image.width, bbox[2] + padding)
    lower = min(image.height, bbox[3] + padding)
    return image.crop((left, upper, right, lower))


def estimate_skew_angle(image, max_angle: float = 5.0) -> float:
    """Estimate text-line skew in degrees.

    Positive means lines slope *down* towards the right.  Method:
    projection-profile search -- the angle whose levelled ink rows
    have the sharpest (highest-variance) row histogram wins; coarse
    0.5-degree steps are refined to 0.1.  Returns 0.0 for blank or
    near-blank pages.  Pure PIL/math, no OpenCV needed.
    """
    gray = _as_grayscale(image)
    scale = min(1.0, 800 / max(gray.width, gray.height, 1))
    if scale < 1.0:
        gray = gray.resize((max(1, int(gray.width * scale)),
                            max(1, int(gray.height * scale))))
    width, height = gray.size
    pixels = gray.load()
    points = [(x, y) for y in range(height) for x in range(width)
              if pixels[x, y] < 180]
    if len(points) < 200:
        return 0.0
    if len(points) > 30000:  # deterministic thinning, keeps it fast
        step = len(points) / 30000
        points = [points[int(i * step)] for i in range(30000)]
    center_x = sum(p[0] for p in points) / len(points)
    center_y = sum(p[1] for p in points) / len(points)
    points = [(x - center_x, y - center_y) for x, y in points]

    def score(angle_degrees: float) -> float:
        radians = math.radians(angle_degrees)
        sin_a, cos_a = math.sin(radians), math.cos(radians)
        rows: Counter = Counter()
        for x, y in points:
            rows[round(-sin_a * x + cos_a * y)] += 1
        return sum(count * count for count in rows.values())

    def search(lo: float, hi: float, step: float) -> float:
        best_angle, best_score = 0.0, -1.0
        angle = lo
        while angle <= hi + 1e-9:
            value = score(angle)
            if value > best_score:
                best_angle, best_score = angle, value
            angle += step
        return best_angle

    coarse = search(-max_angle, max_angle, 0.5)
    fine = search(max(-max_angle, coarse - 0.5),
                  min(max_angle, coarse + 0.5), 0.1)
    return round(fine, 2)


def rotate_image(image, angle: float, fill="white"):
    """Rotate by ``angle`` degrees counter-clockwise (PIL convention),
    keeping the original size and filling corners with ``fill``."""
    if not hasattr(image, "rotate"):
        raise TypeError("expected a PIL Image")
    fillcolor = fill
    if image.mode == "L" and isinstance(fill, str):
        fillcolor = 255 if fill == "white" else 0
    elif image.mode == "RGB" and fill == "white":
        fillcolor = (255, 255, 255)
    return image.rotate(angle, resample=_require_pil()[0].BICUBIC,
                        expand=False, fillcolor=fillcolor)


def deskew_image(image, angle: float | None = None,
                 max_angle: float = 5.0):
    """Straighten a skewed page.

    ``angle`` is the skew as reported by :func:`estimate_skew_angle`
    (positive = lines slope down to the right); when omitted it is
    estimated.  Returns a new image; near-zero angles return a copy.
    """
    if angle is None:
        angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(angle) < 0.05:
        return image.copy()
    # Lines sloping down to the right are levelled by a
    # counter-clockwise rotation (positive in PIL's convention).
    return rotate_image(image, angle)


def cleanup_page_image(image, enhance: bool = True,
                       binarize: bool = False, crop: bool = False,
                       deskew: bool = False):
    """One-call page cleanup pipeline (each step opt-in/out).

    Order: deskew first (on the original), then enhance faded ink,
    then optional binarisation, then optional margin crop.
    """
    result = image.copy()
    if deskew:
        result = deskew_image(result)
    if enhance:
        result = enhance_faded_image(result)
    if binarize:
        result = binarize_image(result)
    if crop:
        result = crop_margins(result)
    return result
