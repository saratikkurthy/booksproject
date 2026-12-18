"""PDF rendering, scan preprocessing and Tesseract OCR.

PyMuPDF renders at 300 DPI; digital PDFs with a real text layer skip OCR.
Preprocessing is deliberately conservative: grayscale, contrast, light
denoise, margin crop, optional OpenCV deskew, and two-page-spread splitting.
Aggressive binarisation destroys Devanagari conjuncts, so we do not do it.
"""
from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
from pathlib import Path


def parse_page_range(spec: str | None, total: int) -> list[int]:
    """'1-2' / '1-5,9' -> sorted 1-based page numbers within the book."""
    if not spec:
        return list(range(1, total + 1))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid page range {part!r}")
            pages.update(range(start, end + 1))
        else:
            pages.add(int(part))
    bad = [p for p in pages if p < 1 or p > total]
    if bad:
        raise ValueError(f"Pages {sorted(bad)} are outside the PDF (1-{total})")
    return sorted(pages)


def _fitz():
    try:
        try:
            import pymupdf as fitz
        except ImportError:  # older PyMuPDF
            import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required: pip install PyMuPDF"
        ) from exc
    return fitz


def pdf_page_count(path: Path) -> int:
    fitz = _fitz()
    with fitz.open(path) as doc:
        return doc.page_count


def normalize_digital_text(text: str) -> str:
    """Repair common typeset-PDF extraction damage deterministically.

    PyMuPDF's plain text order splits Devanagari matras/conjuncts in
    books such as the Varuna Upapurana: सरस्वतीीतीीरे, नद्यांां,
    प्रथमोऽधयायः. Collapse duplicated vowel signs only; never invent
    a missing consonant. In particular halant+aa (शौनकाद्ा) is NOT
    rewritten to halant+yaa: the missing letter is ya in शौनकाद्या
    and भक्त्या, but na in स्नात्वा and ra/ksha in रुद्राक्षा, so
    guessing silently corrupts the verse. extraction_damage() flags
    that pattern instead, so it is caught before generation.
    """
    text = re.sub(r"([ािीुूृेैोौ][ंँ])\1+", r"\1", text)
    text = re.sub(r"([\u0900-\u097f][ािीुूृेैोौ])\1+", r"\1", text)
    text = re.sub(r"([ािीुूृेैोौ])\1+", r"\1", text)
    text = text.replace("अधयाय", "अध्याय").replace("धयाय", "ध्याय")
    text = re.sub(r"[ \t]+", " ", text)
    return text


_DAMAGE_PATTERNS = {
    # A halant cannot be followed directly by a vowel sign or anusvara;
    # a consonant was dropped/split during extraction (शौनकाद्ा, गुह्ं).
    "halant_before_matra": r"्[ािीुूृेैोौ]",
    "halant_before_anusvara": r"्ं",
    "duplicated_matra": r"([ािीुूृेैोौ])\1",
    "duplicated_matra_anusvara": r"([ािीुूृेैोौ]ं)\1",
}


def extraction_damage(text: str) -> dict[str, int]:
    """Counts of orthographically impossible Devanagari sequences.

    Non-empty means the extracted Sanskrit is damaged and meanings
    generated from it would be invented for corrupted words. Check
    this before a generation run, not after a book is built.
    """
    counts = {}
    for name, pattern in _DAMAGE_PATTERNS.items():
        found = len(re.findall(pattern, text or ""))
        if found:
            counts[name] = found
    return counts


def _rawdict_text(page) -> str:
    """Reconstruct lines from positioned glyphs, left-to-right.

    Plain get_text() order mangles Devanagari matras in some typeset
    PDFs; glyph origins preserve the printed reading order better.
    """
    lines: list[str] = []
    data = page.get_text("rawdict") or {}
    for block in data.get("blocks", []):
        for line in block.get("lines", []):
            chars = []
            for span in line.get("spans", []):
                chars.extend(span.get("chars", []))
            chars.sort(key=lambda c: (round(c["origin"][1]), c["origin"][0]))
            text = "".join(c.get("c", "") for c in chars).strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def digital_text(path: Path, page_no: int,
                 source_language: str = "sanskrit") -> str:
    """Embedded text for a page, or '' if it is a scanned image page."""
    fitz = _fitz()
    with fitz.open(path) as doc:
        page = doc[page_no - 1]
        text = _rawdict_text(page) or page.get_text("text", sort=True) or ""
    text = normalize_digital_text(text)
    # A scanned page sometimes carries a junk OCR layer of a few characters.
    if source_language == "english":
        letters = len(re.findall(r"[A-Za-z]", text))
    elif source_language in {"telugu", "telugu-text"}:
        letters = len(re.findall(r"[\u0c00-\u0c7f]", text))
    else:
        letters = len(re.findall(r"[\u0900-\u097f]", text))
    return text if letters >= 40 else ""


def render_page(path: Path, page_no: int, dpi: int):
    """Render one page to a PIL Image at the requested DPI."""
    fitz = _fitz()
    from PIL import Image

    zoom = dpi / 72.0
    with fitz.open(path) as doc:
        pix = doc[page_no - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _deskew(image):
    """Best-effort deskew with OpenCV if installed; otherwise unchanged."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return image
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 500:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.3 or abs(angle) > 15:
        return image
    return image.rotate(angle, resample=2, expand=False, fillcolor="white")


def _auto_crop(image):
    from PIL import ImageOps

    gray = ImageOps.grayscale(image)
    # Bounding box of ink (inverted), with a safety margin.
    bbox = ImageOps.invert(gray.point(lambda p: 255 if p > 200 else 0)).getbbox()
    if not bbox:
        return image
    margin = 24
    left = max(0, bbox[0] - margin)
    upper = max(0, bbox[1] - margin)
    right = min(image.width, bbox[2] + margin)
    lower = min(image.height, bbox[3] + margin)
    if (right - left) * (lower - upper) < 0.4 * image.width * image.height:
        return image  # crop looks wrong; keep the page
    return image.crop((left, upper, right, lower))


def _split_spread(image):
    """Split at the emptiest column near the centre gutter."""
    from PIL import ImageOps

    gray = ImageOps.grayscale(image)
    w, h = gray.size
    lo, hi = int(w * 0.40), int(w * 0.60)
    # Column ink counts on a downscaled copy for speed on 300-DPI pages.
    small = gray.resize((w // 4 or 1, h // 4 or 1))
    pixels = small.load()
    best_x, best_ink = w // 2, None
    for x in range(lo // 4, max(lo // 4 + 1, hi // 4)):
        ink = sum(1 for y in range(small.height) if pixels[x, y] < 80)
        if best_ink is None or ink < best_ink:
            best_ink, best_x = ink, x * 4
    return [image.crop((0, 0, best_x, h)), image.crop((best_x, 0, w, h))]


def _crop_to_bright_page(image):
    """Crop a small bright book page out of a black scanner background."""
    from PIL import ImageOps

    gray = ImageOps.grayscale(image)
    bbox = gray.point(lambda p: 255 if p > 180 else 0).getbbox()
    if not bbox:
        return image
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    fraction = area / max(1, image.width * image.height)
    if fraction < 0.02 or fraction > 0.90:
        return image
    margin = 16
    return image.crop((
        max(0, bbox[0] - margin), max(0, bbox[1] - margin),
        min(image.width, bbox[2] + margin),
        min(image.height, bbox[3] + margin),
    ))


def _normalize_polarity(image):
    """Invert white-on-black scans; Tesseract expects black on white."""
    from PIL import ImageOps

    gray = ImageOps.grayscale(image)
    histogram = gray.histogram()
    total = max(1, image.width * image.height)
    # Gray paper (mean ~113 in the Gita scan) is not white-on-black.
    # Only invert when most of the page is truly near-black.
    dark_fraction = sum(histogram[:50]) / total
    if dark_fraction > 0.5:
        return ImageOps.invert(image.convert("RGB"))
    return image


def _contrast_normalize(gray):
    """Stretch gray paper to white while keeping black text black.

    The median pixel is the paper colour. (Otsu thresholding fails here:
    bright highlights can pull the threshold above the gray paper and
    map the whole page to black.)
    """
    histogram = gray.histogram()
    total = max(1, gray.width * gray.height)
    cumulative = 0
    median = 255
    for i, count in enumerate(histogram):
        cumulative += count
        if cumulative >= total / 2:
            median = i
            break
    low = max(0, median - 50)
    high = min(255, median + 15)
    if high <= low:
        return gray
    return gray.point(
        lambda p: 0 if p <= low else 255 if p >= high
        else int((p - low) * 255 / (high - low)))


def is_two_page_spread(image) -> bool:
    """True only for a real two-page spread, not a landscape page.

    Small-format books (e.g. Gita Press Sandhya) scan as one wide
    landscape page whose text lines cross the centre.  Aspect ratio
    alone split those pages down the middle and destroyed every line.
    A real spread has a near-empty vertical gutter near the centre
    with substantial ink on both sides.
    """
    from PIL import ImageOps
    if image.width <= image.height * 1.12:
        return False
    gray = ImageOps.grayscale(image)
    # Downscale for speed; column ink fractions are what matters.
    scale = max(1, gray.width // 800)
    small = gray.resize((max(1, gray.width // scale),
                         max(1, gray.height // scale)))
    w, h = small.size
    pixels = small.load()
    col_ink = []
    for x in range(w):
        ink = sum(1 for y in range(h) if pixels[x, y] < 140)
        col_ink.append(ink / max(1, h))
    lo, hi = int(w * 0.40), int(w * 0.60)
    # Widest contiguous low-ink band inside the central region.
    best = run = 0
    for x in range(lo, hi):
        if col_ink[x] < 0.004:
            run += 1
            best = max(best, run)
        else:
            run = 0
    gutter_fraction = best / max(1, w)
    left_ink = sum(col_ink[:lo]) / max(1, lo)
    right_ink = sum(col_ink[hi:]) / max(1, w - hi)
    return (gutter_fraction >= 0.018 and left_ink > 0.01
            and right_ink > 0.01)


def preprocess(image, split_spreads: str = "auto", enabled: bool = True):
    """Return a list of page images (1, or 2 for a spread)."""
    from PIL import ImageFilter, ImageOps

    image = _normalize_polarity(_crop_to_bright_page(image))
    is_spread = is_two_page_spread(image)
    if not enabled:
        if split_spreads == "always" or (split_spreads == "auto" and is_spread):
            return _split_spread(image)
        return [image]
    image = _deskew(image)
    parts = [image]
    if split_spreads == "always" or (split_spreads == "auto" and is_spread):
        parts = _split_spread(image)
    out = []
    for part in parts:
        # Small landscape pages (pocket books scanned wide) render with
        # tiny glyphs at 300 DPI; upscale before OCR so conjuncts and
        # ॐ survive.  Only small pages are enlarged, never shrunk.
        if part.width > part.height and part.width < 2600:
            scale = min(2.0, 2600 / max(1, part.width))
            if scale > 1.15:
                from PIL import Image as _Image
                part = part.resize(
                    (int(part.width * scale), int(part.height * scale)),
                    _Image.LANCZOS)
        part = ImageOps.grayscale(part)
        part = _contrast_normalize(part)
        part = part.filter(ImageFilter.MedianFilter(size=3))  # light denoise
        part = part.filter(ImageFilter.UnsharpMask(radius=1.2, percent=80,
                                                  threshold=2))
        part = _auto_crop(part.convert("RGB"))
        # White border: Tesseract drops glyphs touching the edge.
        part = ImageOps.expand(part, border=24, fill="white")
        out.append(part)
    return out


def devanagari_count(text: str) -> int:
    return len(re.findall(r"[\u0900-\u097f]", text or ""))


def find_tesseract() -> str | None:
    """Tesseract executable, including the usual Homebrew locations
    (the Web UI server may not inherit a shell PATH)."""
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/tesseract",
                      "/usr/local/bin/tesseract"):
        if Path(candidate).exists():
            return candidate
    return None


_LANGS_CACHE: dict = {}


def tesseract_languages(refresh: bool = False) -> list[str]:
    """Installed Tesseract language packs ([] if tesseract missing).

    Cached per tesseract path (OCR calls this per page); the Web UI
    installer refreshes after installing tesseract-lang.
    """
    tesseract = find_tesseract()
    if not refresh and tesseract in _LANGS_CACHE:
        return list(_LANGS_CACHE[tesseract])
    if not tesseract:
        return []
    try:
        out = subprocess.run(
            [tesseract, "--list-langs"], text=True,
            capture_output=True, timeout=30)
    except Exception:
        return []
    langs = []
    for line in (out.stdout or "").splitlines():
        name = line.strip()
        # First line is a header: 'List of available languages ...'
        if name and " " not in name and ":" not in name:
            langs.append(name)
    _LANGS_CACHE[tesseract] = list(langs)
    return langs


def telugu_ocr_status() -> dict:
    """Setup status for Telugu (tel) OCR, for Web UI / --check."""
    tesseract = find_tesseract()
    langs = tesseract_languages(refresh=True) if tesseract else []
    return {
        "tesseract": bool(tesseract),
        "tesseract_detail": tesseract or "not found",
        "tel": "tel" in langs,
        "languages": langs,
        "setup_hint": (
            "Settings & Access -> Setup status -> Install Telugu OCR "
            "(on this Mac only) installs Tesseract + the Telugu (tel) "
            "language pack with Homebrew in one click."),
    }


def _tesseract_or_raise(langs: str) -> str:
    tesseract = find_tesseract()
    if not tesseract:
        raise RuntimeError(
            "tesseract not found. Open Settings & Access -> Setup "
            "status -> Install Telugu OCR on this Mac (one click), "
            "then Resume.")
    missing = [x for x in langs.split("+")
               if x and x not in tesseract_languages()]
    if missing:
        raise RuntimeError(
            f"Tesseract language pack(s) missing: {', '.join(missing)}. "
            "Open Settings & Access -> Setup status -> Install "
            "Telugu OCR on this Mac (one click installs tesseract-lang, "
            "which includes tel), then Resume.")
    return tesseract


def _run_tesseract(image, langs: str, psm: int, config: str = "") -> bytes:
    tesseract = _tesseract_or_raise(langs)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    args = [tesseract, "stdin", "stdout", "-l", langs,
            "--psm", str(psm)]
    if config:
        args.append(config)
    proc = subprocess.run(args, input=buf.getvalue(),
                          capture_output=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(
            f"tesseract failed ({proc.returncode}): "
            + proc.stderr.decode("utf-8", "replace")[:500])
    return proc.stdout


def ocr_image(image, langs: str = "san+hin", psm: int = 6) -> str:
    """OCR one image with the local Tesseract CLI (san+hin packs)."""
    return _run_tesseract(image, langs, psm).decode("utf-8", "replace")


def parse_tsv_lines(tsv: str) -> list[dict]:
    """Tesseract TSV -> reading-order lines with pixel bounding boxes.

    Words (level 5) are grouped by block/paragraph/line in the order
    Tesseract emits them (its reading order, including columns), so a
    searchable layer built from these lines copies line-by-line in the
    printed order instead of scrambling.
    """
    lines: list[dict] = []
    by_key: dict[tuple, dict] = {}
    reader = csv.DictReader(io.StringIO(tsv or ""), delimiter="\t",
                            quoting=csv.QUOTE_NONE)
    for row in reader:
        try:
            if int(row.get("level") or 0) != 5:
                continue
            text = (row.get("text") or "").strip()
            conf = float(row.get("conf") or -1)
            left, top = int(row["left"]), int(row["top"])
            width, height = int(row["width"]), int(row["height"])
        except (TypeError, ValueError, KeyError):
            continue
        if not text or conf < 0 or width <= 0 or height <= 0:
            continue
        key = (row.get("block_num"), row.get("par_num"),
               row.get("line_num"))
        line = by_key.get(key)
        if line is None:
            line = {"text": text, "x": left, "y": top,
                    "w": width, "h": height, "confidence": conf,
                    "words": [{"text": text, "x": left, "y": top,
                               "w": width, "h": height,
                               "confidence": conf}]}
            by_key[key] = line
            lines.append(line)
        else:
            line["text"] += " " + text
            line.setdefault("words", []).append(
                {"text": text, "x": left, "y": top, "w": width,
                 "h": height, "confidence": conf})
            words = line["words"]
            line["confidence"] = round(
                sum(w["confidence"] for w in words) / len(words), 1)
            right = max(line["x"] + line["w"], left + width)
            bottom = max(line["y"] + line["h"], top + height)
            line["x"] = min(line["x"], left)
            line["y"] = min(line["y"], top)
            line["w"] = right - line["x"]
            line["h"] = bottom - line["y"]
    return lines


def ocr_image_lines(image, langs: str = "tel",
                    psm: int = 3) -> list[dict]:
    """OCR line bounding boxes (image pixels) via Tesseract TSV.

    Run on the rendered original page (not the cropped/deskewed OCR
    preprocessing) so coordinates map straight onto the page image in
    the searchable PDF.  psm 3 (automatic layout) keeps columns and
    two-page spreads in reading order.
    """
    out = _run_tesseract(image, langs, psm, config="tsv")
    return parse_tsv_lines(out.decode("utf-8", "replace"))
