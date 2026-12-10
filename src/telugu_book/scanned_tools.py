"""Local PDF tools for scanned books (compress / split / merge / extract).

Everything here runs fully locally with PyMuPDF (and Pillow for JPEG
re-encoding during compression).  No OCR, no translation, no network:
these are the plain file operations a scanned-PDF menu needs next to
the searchable-PDF conversion.

Design notes:

* PyMuPDF is imported lazily, so the pure helpers (page-range parsing,
  chapter ranges, heading normalisation, safe filenames) work -- and
  are unit-tested -- even where PyMuPDF is not installed.  Functions
  that need it raise :class:`PyMuPDFUnavailableError` with an install
  hint instead of a bare ``ImportError``.
* Every write is atomic: bytes are built first, written to a temp file
  in the destination directory, fsynced, then ``os.replace``-d over the
  target.  A failure never leaves a half-written PDF/ZIP behind, and
  the source file is never modified (an output path equal to an input
  path is refused).
* Page numbers are 1-based everywhere, matching what a reader shows.
* Compression re-encodes the embedded page images in place; it does
  not rasterise pages, so text layers, vector content, metadata and
  the outline/bookmarks survive untouched.
"""
from __future__ import annotations

import io
import os
import re
import tempfile
import unicodedata
import zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

__all__ = [
    "COMPRESS_QUALITY_PRESETS",
    "DependencyUnavailableError",
    "Heading",
    "PyMuPDFUnavailableError",
    "ScannedToolsError",
    "add_bookmarks",
    "add_outline",
    "chapter_ranges",
    "compress_pdf",
    "every_n_ranges",
    "extract_images_zip",
    "extract_pages",
    "get_outline",
    "merge_pdfs",
    "normalize_headings",
    "parse_page_ranges",
    "parse_page_selection",
    "pdf_info",
    "pymupdf_available",
    "read_outline",
    "resolve_quality_preset",
    "safe_filename",
    "safe_stem",
    "set_outline",
    "split_pdf",
]

# (level, title, 1-based page) -- the outline/bookmark entry format.
Heading = tuple[int, str, int]


class ScannedToolsError(RuntimeError):
    """A PDF tool operation failed in a way the user can act on."""


class DependencyUnavailableError(ScannedToolsError):
    """A required local library (PyMuPDF / Pillow) is not installed."""


class PyMuPDFUnavailableError(DependencyUnavailableError):
    """PyMuPDF is not installed; the message says how to install it."""


# Same preset names/values as the searchable-PDF quality cards
# (telugu_text.SEARCHABLE_QUALITY_PRESETS) so the UI can offer one
# consistent Smaller / Balanced / Best choice.  ``dpi`` is the target
# resolution of a page image at its displayed size; images are never
# upscaled.
COMPRESS_QUALITY_PRESETS: dict[str, dict[str, int]] = {
    "smaller": {"dpi": 150, "jpeg_quality": 55},
    "balanced": {"dpi": 200, "jpeg_quality": 72},
    "best": {"dpi": 300, "jpeg_quality": 85},
}

_QUALITY_ALIASES = {
    "small": "smaller",
    "compact": "smaller",
    "medium": "balanced",
    "normal": "balanced",
    "high": "best",
    "quality": "best",
}

# Progressively stronger settings tried when an attempt is not yet
# smaller than its target (mirrors telugu_text._attempt_sequence).
_COMPRESS_STEPS: list[tuple[int, int]] = [
    (200, 72), (170, 62), (150, 55), (130, 48), (110, 42), (90, 35),
]

_WINDOWS_RESERVED = (
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


# ---------------------------------------------------------------------------
# Safe filenames + atomic writes (no PyMuPDF needed)
# ---------------------------------------------------------------------------

def _clean_stem(stem: str) -> str:
    """Keep letters/digits/marks (Telugu vowel signs are combining
    marks, which ``\\w`` would strip) plus a few safe punctuation
    characters; everything else becomes ``_``."""
    kept = "".join(
        ch if (ch.isalnum() or ch in " .()_-"
               or unicodedata.category(ch).startswith("M")
               or ch in "\u200c\u200d")  # ZWNJ/ZWJ, used by Indic scripts
        else "_"
        for ch in stem)
    return re.sub(r"\s+", " ", kept).strip(" ._-")


def safe_filename(name: object, *, default: str = "file",
                  suffix: str | None = None,
                  max_length: int = 120) -> str:
    """A filesystem-safe filename, preserving Unicode (e.g. Telugu).

    Directory components (``/`` and ``\\``), control characters and
    shell/hostile punctuation are removed, Windows reserved names are
    defused, and the result is length-capped.  ``suffix`` (with or
    without the dot) is forced when given; ``suffix=""`` forces no
    extension; ``suffix=None`` keeps a short existing extension.
    """
    raw = str(name or "").replace("\x00", "")
    raw = raw.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if suffix is None:
        ext = Path(raw).suffix
        if len(ext) > 11 or not ext[1:].isalnum():
            ext = ""
        stem = raw[: -len(ext)] if ext else raw
    else:
        ext = suffix.strip().lower()
        if ext and not ext.startswith("."):
            ext = "." + ext
        stem = raw
        if ext and stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
    stem = _clean_stem(stem)
    if not stem:
        stem = _clean_stem(str(default or "file")) or "file"
    if stem.split(".")[0].upper() in _WINDOWS_RESERVED:
        stem += "_"
    room = max(1, int(max_length) - len(ext))
    # Only strip spaces/dots here: a trailing "_" may be the reserved
    # -name defusing added above and must survive.
    stem = stem[:room].rstrip(" .") or "file"
    return stem + ext


def safe_stem(name: object, *, default: str = "book") -> str:
    """Safe filename stem (no extension) from a path/title."""
    raw = str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
    return safe_filename(Path(raw).stem, default=default, suffix="")


def _unique_name(name: str, used: set[str]) -> str:
    """``name`` made unique against ``used`` (case-insensitive)."""
    if name.lower() not in used:
        used.add(name.lower())
        return name
    path = Path(name)
    stem, ext = path.stem, path.suffix
    counter = 2
    while f"{stem}-{counter}{ext}".lower() in used:
        counter += 1
    unique = f"{stem}-{counter}{ext}"
    used.add(unique.lower())
    return unique


def _atomic_write_bytes(path: Path, data: bytes) -> int:
    """Write ``data`` to ``path`` atomically (temp file + replace)."""
    if not data:
        raise ScannedToolsError(f"Refusing to write empty file {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent),
                                prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return len(data)


# ---------------------------------------------------------------------------
# PyMuPDF loading + path validation
# ---------------------------------------------------------------------------

def _fitz():
    try:
        try:
            import pymupdf as fitz
        except ImportError:  # older PyMuPDF
            import fitz
    except ImportError as exc:
        raise PyMuPDFUnavailableError(
            "PyMuPDF is required for PDF tools but is not installed. "
            "Install it locally with: pip install PyMuPDF"
        ) from exc
    return fitz


def pymupdf_available() -> bool:
    """True when PyMuPDF can be imported (for UI capability checks)."""
    try:
        _fitz()
    except PyMuPDFUnavailableError:
        return False
    return True


def _pillow_image():
    try:
        from PIL import Image
    except ImportError as exc:
        raise DependencyUnavailableError(
            "Pillow is required to re-encode PDF images but is not "
            "installed. Install it locally with: pip install Pillow"
        ) from exc
    return Image


def _input_path(path: str | Path) -> Path:
    result = Path(path).expanduser()
    if not result.exists():
        raise FileNotFoundError(f"PDF not found: {result}")
    if not result.is_file():
        raise ScannedToolsError(f"Not a file: {result}")
    return result


def _output_path(path: str | Path, suffix: str) -> Path:
    result = Path(path).expanduser()
    if not result.suffix:
        result = result.with_suffix(suffix)
    return result


def _check_not_same(output: Path, inputs: Sequence[Path]) -> None:
    resolved = output.resolve()
    for source in inputs:
        if resolved == source.resolve():
            raise ValueError(
                f"Output {output.name} is the same file as the input; "
                "choose a different output name so the source PDF is "
                "not overwritten.")


def _check_overwrite(paths: Sequence[Path], overwrite: bool) -> None:
    if overwrite:
        return
    for path in paths:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path} "
                "(pass overwrite=True to replace it)")


@contextmanager
def _open_pdf(fitz, path: Path) -> Iterator[object]:
    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ScannedToolsError(
            f"Could not open PDF {path.name}: {exc}") from exc
    try:
        if getattr(doc, "needs_pass", False):
            raise ScannedToolsError(
                f"{path.name} is password-protected; unlock it first, "
                "then retry.")
        if doc.page_count < 1:
            raise ScannedToolsError(f"{path.name} has no pages.")
        yield doc
    finally:
        doc.close()


def _save_doc(doc, output: Path) -> int:
    try:
        data = doc.tobytes(garbage=4, deflate=True, use_objstms=1)
    except Exception as exc:
        raise ScannedToolsError(
            f"Could not build PDF {output.name}: {exc}") from exc
    return _atomic_write_bytes(output, data)


def _copy_metadata(src, dst, title: str | None = None) -> None:
    try:
        metadata = {k: v for k, v in (src.metadata or {}).items()
                    if v and k != "encryption"}
    except Exception:
        metadata = {}
    if title:
        metadata["title"] = title
    if metadata:
        try:
            dst.set_metadata(metadata)
        except Exception:
            pass  # metadata is cosmetic; never fail the operation


# ---------------------------------------------------------------------------
# Pure helpers: page ranges, chapters, headings, quality presets
# ---------------------------------------------------------------------------

def _coerce_int(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a whole number, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())
    raise ValueError(f"{label} must be a whole number, got {value!r}")


def _validate_page_count(page_count: int | None) -> int | None:
    if page_count is None:
        return None
    count = _coerce_int(page_count, "page_count")
    if count < 1:
        raise ValueError(f"page_count must be at least 1, got {count}")
    return count


def _check_range(start: int, end: int, page_count: int | None,
                 spec: object) -> tuple[int, int]:
    if start < 1:
        raise ValueError(
            f"Page numbers start at 1, got {start} in {spec!r}")
    if end < start:
        raise ValueError(
            f"Invalid page range {start}-{end} in {spec!r}: "
            "the end page is before the start page")
    if page_count is not None and end > page_count:
        raise ValueError(
            f"Page {end} is outside the PDF (1-{page_count}) "
            f"in {spec!r}")
    return (start, end)


def _parse_range_part(part: str, page_count: int | None) -> tuple[int, int]:
    text = part.strip().replace("–", "-").replace("—", "-")
    match = re.fullmatch(r"(\d+)\s*-\s*(\d*)", text)
    if match:
        start = int(match.group(1))
        if match.group(2):
            end = int(match.group(2))
        elif page_count is not None:
            end = page_count
        else:
            raise ValueError(
                f"Open-ended page range {part!r} needs the PDF page "
                "count to resolve")
        return _check_range(start, end, page_count, part)
    match = re.fullmatch(r"-\s*(\d+)", text)
    if match:
        return _check_range(1, int(match.group(1)), page_count, part)
    if re.fullmatch(r"\d+", text):
        page = int(text)
        return _check_range(page, page, page_count, part)
    raise ValueError(
        f"Cannot understand page range {part!r}; use forms like "
        "'1-3', '5', '8-' or '1-3,5,8-10'")


def parse_page_ranges(
        spec: str | int | Iterable[object],
        page_count: int | None = None) -> list[tuple[int, int]]:
    """Parse a page-range specification into 1-based (start, end) pairs.

    Accepts ``"1-3,5,8-10"`` (also ``;`` separators, en-dashes,
    ``"8-"`` for to-the-end and ``"-3"`` for from-the-start), a single
    page number, or an iterable mixing ints, ``(start, end)`` pairs
    and range strings.  Order and duplicates are preserved -- each
    pair is one split part.  Raises ``ValueError`` with a readable
    message for anything malformed or outside ``page_count``.
    """
    count = _validate_page_count(page_count)
    if isinstance(spec, (int, str)) and not isinstance(spec, bool):
        if isinstance(spec, int):
            return [_check_range(spec, spec, count, spec)]
        parts = [p for p in re.split(r"[,;]", spec) if p.strip()]
        if not parts:
            raise ValueError(
                "No page ranges given; use a form like '1-3,5,8-10'")
        return [_parse_range_part(part, count) for part in parts]
    try:
        items = list(spec)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(
            f"Cannot understand page ranges {spec!r}; use a form like "
            "'1-3,5,8-10'") from None
    if not items:
        raise ValueError(
            "No page ranges given; use a form like '1-3,5,8-10'")
    ranges: list[tuple[int, int]] = []
    for item in items:
        if isinstance(item, str):
            ranges.extend(parse_page_ranges(item, count))
        elif isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError(
                    f"Page range {item!r} must be a (start, end) pair")
            ranges.append(_check_range(
                _coerce_int(item[0], "range start"),
                _coerce_int(item[1], "range end"), count, item))
        else:
            page = _coerce_int(item, "page number")
            ranges.append(_check_range(page, page, count, item))
    return ranges


def parse_page_selection(
        spec: str | int | Iterable[object],
        page_count: int | None = None,
        *, dedupe: bool = False) -> list[int]:
    """Flatten a page specification into individual 1-based pages.

    Order is preserved (``"3,1-2"`` -> ``[3, 1, 2]``) so page
    extraction can reorder; pass ``dedupe=True`` to drop repeats.
    """
    pages: list[int] = []
    for start, end in parse_page_ranges(spec, page_count):
        pages.extend(range(start, end + 1))
    if dedupe:
        pages = list(dict.fromkeys(pages))
    return pages


def every_n_ranges(page_count: int, every_n: int) -> list[tuple[int, int]]:
    """``(1, n), (n+1, 2n), ...`` covering ``page_count`` pages."""
    count = _validate_page_count(page_count)
    step = _coerce_int(every_n, "every_n")
    if step < 1:
        raise ValueError(f"every_n must be at least 1, got {step}")
    assert count is not None
    return [(start, min(start + step - 1, count))
            for start in range(1, count + 1, step)]


def _heading_parts(item: object) -> tuple[object, object, object]:
    if isinstance(item, Mapping):
        return (item.get("level", 1), item.get("title", ""),
                item.get("page"))
    if isinstance(item, (tuple, list)) and len(item) == 3:
        return item[0], item[1], item[2]
    raise ValueError(
        f"Heading {item!r} must be a (level, title, page) tuple or a "
        "{'level', 'title', 'page'} dict")


def normalize_headings(headings: Iterable[object],
                       page_count: int | None = None) -> list[Heading]:
    """Validate headings and repair outline hierarchy.

    Accepts ``(level, title, page)`` tuples or equivalent dicts.
    Titles are whitespace-collapsed and must be non-empty; pages are
    1-based and checked against ``page_count`` when given.  Levels are
    clamped so the first entry is level 1 and nesting deepens by at
    most one level at a time (what PDF outlines require).  Order is
    preserved exactly as given.
    """
    count = _validate_page_count(page_count)
    normalized: list[Heading] = []
    previous_level = 0
    for item in headings or []:
        raw_level, raw_title, raw_page = _heading_parts(item)
        level = _coerce_int(raw_level, "heading level")
        if level < 1:
            raise ValueError(
                f"Heading level must be at least 1, got {level} "
                f"for {raw_title!r}")
        title = re.sub(r"\s+", " ", str(raw_title or "")).strip()
        if not title:
            raise ValueError("Heading title must not be empty")
        page = _coerce_int(raw_page, "heading page")
        _check_range(page, page, count, item)
        level = min(level, previous_level + 1)
        normalized.append((level, title, page))
        previous_level = level
    return normalized


def chapter_ranges(outline: Iterable[object], page_count: int,
                   *, level: int = 1,
                   include_front_matter: bool = True) -> list[dict]:
    """Chapter page spans from outline entries at one level.

    Returns ``[{title, start, end, level}]`` covering the whole book:
    each chapter runs to the page before the next chapter.  Pages
    before the first chapter become a "Front matter" part (unless
    ``include_front_matter=False``) so splitting never loses pages.
    Invalid/out-of-range outline entries are ignored; when several
    chapters start on one page the first title wins.  Returns ``[]``
    when the outline has no usable entry at ``level``.
    """
    count = _validate_page_count(page_count)
    wanted = _coerce_int(level, "chapter level")
    if wanted < 1:
        raise ValueError(f"chapter level must be at least 1, got {wanted}")
    assert count is not None
    starts: list[tuple[int, str]] = []
    for item in outline or []:
        try:
            raw_level, raw_title, raw_page = _heading_parts(item)
            entry_level = _coerce_int(raw_level, "heading level")
            page = _coerce_int(raw_page, "heading page")
        except ValueError:
            continue
        title = re.sub(r"\s+", " ", str(raw_title or "")).strip()
        if entry_level != wanted or not title or not 1 <= page <= count:
            continue
        starts.append((page, title))
    starts.sort(key=lambda entry: entry[0])  # stable: first title wins
    deduped: list[tuple[int, str]] = []
    for page, title in starts:
        if not deduped or deduped[-1][0] != page:
            deduped.append((page, title))
    if not deduped:
        return []
    chapters: list[dict] = []
    if include_front_matter and deduped[0][0] > 1:
        chapters.append({"title": "Front matter", "start": 1,
                         "end": deduped[0][0] - 1, "level": wanted})
    for index, (page, title) in enumerate(deduped):
        end = (deduped[index + 1][0] - 1
               if index + 1 < len(deduped) else count)
        chapters.append({"title": title, "start": page, "end": end,
                         "level": wanted})
    return chapters


def resolve_quality_preset(quality: str | None) -> tuple[str, dict[str, int]]:
    """Canonical ``(name, {dpi, jpeg_quality})`` for a quality preset."""
    name = str(quality or "balanced").strip().lower()
    name = _QUALITY_ALIASES.get(name, name)
    if name not in COMPRESS_QUALITY_PRESETS:
        options = ", ".join(COMPRESS_QUALITY_PRESETS)
        raise ValueError(
            f"Unknown compression quality {quality!r}; use one of: "
            f"{options}")
    return name, dict(COMPRESS_QUALITY_PRESETS[name])


def _compress_attempts(name: str,
                       explicit_target: bool) -> list[tuple[int, int]]:
    preset = COMPRESS_QUALITY_PRESETS[name]
    first = (preset["dpi"], preset["jpeg_quality"])
    # "best" without an explicit size target never degrades below its
    # preset; every other case steps down until the output is smaller
    # than its target or the floor is reached.
    if name == "best" and not explicit_target:
        return [first]
    return [first] + [step for step in _COMPRESS_STEPS
                      if step[0] < first[0]
                      or (step[0] == first[0] and step[1] < first[1])]


def _toc_for_pages(toc: Sequence[Heading],
                   selected_pages: Sequence[int]) -> list[Heading]:
    """Outline entries landing on selected pages, remapped to the
    position of that page in the new document (first occurrence)."""
    position: dict[int, int] = {}
    for index, page in enumerate(selected_pages):
        position.setdefault(page, index + 1)
    kept = [(level, title, position[page])
            for level, title, page in toc if page in position and title]
    # Follow the new document's page order (extraction may reorder
    # pages); stable, so same-page headings keep their original order.
    kept.sort(key=lambda entry: entry[2])
    return normalize_headings(kept, len(selected_pages)) if kept else []


def _read_toc(doc) -> list[Heading]:
    toc: list[Heading] = []
    for entry in doc.get_toc(simple=True) or []:
        level, title, page = entry[0], entry[1], entry[2]
        toc.append((int(level),
                    re.sub(r"\s+", " ", str(title or "")).strip(),
                    int(page)))
    return toc


# ---------------------------------------------------------------------------
# Compress only (re-encode embedded images, keep everything else)
# ---------------------------------------------------------------------------

def _is_near_grayscale(image) -> bool:
    small = image.convert("RGB").resize((64, 64))
    pixels = list(small.getdata())
    saturated = sum(1 for r, g, b in pixels
                    if max(r, g, b) - min(r, g, b) > 28)
    return saturated / max(1, len(pixels)) < 0.005


def _reencode_images(fitz, doc, dpi: int, jpeg_quality: int,
                     Image) -> dict:
    """Replace embedded images with smaller JPEGs, in place on ``doc``.

    An image is only replaced when the JPEG is strictly smaller than
    the stored stream, so compression can never bloat an image.
    Image masks, 1-bit scans, alpha/SMask images, inverted-Decode
    images and tiny icons are left exactly as they are.
    """
    displayed: dict[int, tuple[float, float]] = {}
    for page in doc:
        try:
            infos = page.get_image_info(xrefs=True)
        except Exception:
            continue
        for info in infos or []:
            xref = int(info.get("xref") or 0)
            if xref <= 0:
                continue
            bbox = info.get("bbox") or (0, 0, 0, 0)
            width = abs(float(bbox[2]) - float(bbox[0]))
            height = abs(float(bbox[3]) - float(bbox[1]))
            current = displayed.get(xref)
            if current is None or width * height > current[0] * current[1]:
                displayed[xref] = (width, height)

    stats = {"images_total": len(displayed), "images_reencoded": 0,
             "images_skipped": 0, "skip_reasons": {}}

    def skip(reason: str) -> None:
        stats["images_skipped"] += 1
        reasons = stats["skip_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1

    for xref in sorted(displayed):
        def key(name: str) -> str:
            try:
                return str(doc.xref_get_key(xref, name)[1])
            except Exception:
                return "null"

        if key("ImageMask").lower() == "true":
            skip("image_mask")
            continue
        if key("SMask") != "null":
            skip("alpha_mask")
            continue
        if key("Decode") != "null":
            skip("decode_array")
            continue
        if key("BitsPerComponent") == "1":
            skip("one_bit")
            continue
        try:
            pix = fitz.Pixmap(doc, xref)
        except Exception:
            skip("unreadable")
            continue
        if pix.alpha or pix.n not in (1, 3, 4) or pix.w < 1 or pix.h < 1:
            skip("unsupported")
            continue
        if max(pix.w, pix.h) <= 128:
            skip("small")
            continue
        if pix.n == 4:  # CMYK -> RGB for JPEG
            try:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            except Exception:
                skip("unsupported")
                continue
        mode = "L" if pix.n == 1 else "RGB"
        try:
            image = Image.frombytes(mode, (pix.w, pix.h), pix.samples)
        except Exception:
            skip("unreadable")
            continue
        # Downscale toward the preset DPI at displayed size (never up).
        disp_w, disp_h = displayed[xref]
        if disp_w > 0 and disp_h > 0:
            target_w, target_h = disp_w / 72.0 * dpi, disp_h / 72.0 * dpi
            scale = min(1.0, max(
                min(target_w / pix.w, target_h / pix.h),
                min(target_w / pix.h, target_h / pix.w)))  # rotated use
            if scale < 0.999:
                image = image.resize(
                    (max(1, round(pix.w * scale)),
                     max(1, round(pix.h * scale))),
                    Image.LANCZOS)
        if image.mode == "RGB" and _is_near_grayscale(image):
            image = image.convert("L")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=jpeg_quality,
                   optimize=True, progressive=True)
        jpeg = buffer.getvalue()
        try:
            raw_length = len(doc.xref_stream_raw(xref) or b"")
        except Exception:
            raw_length = 0
        if raw_length and len(jpeg) >= raw_length:
            skip("not_smaller")
            continue
        # Mutation starts here; a failure aborts the whole operation
        # before anything is written, leaving the source untouched.
        try:
            doc.update_stream(xref, jpeg, new=0, compress=0)
            doc.xref_set_key(xref, "Width", str(image.width))
            doc.xref_set_key(xref, "Height", str(image.height))
            doc.xref_set_key(
                xref, "ColorSpace",
                "/DeviceGray" if image.mode == "L" else "/DeviceRGB")
            doc.xref_set_key(xref, "BitsPerComponent", "8")
            doc.xref_set_key(xref, "Filter", "/DCTDecode")
            doc.xref_set_key(xref, "DecodeParms", "null")
            doc.xref_set_key(xref, "Decode", "null")
        except Exception as exc:
            raise ScannedToolsError(
                f"Could not replace image {xref} while compressing: "
                f"{exc}") from exc
        stats["images_reencoded"] += 1
    return stats


def compress_pdf(input_pdf: str | Path, output_pdf: str | Path, *,
                 quality: str = "balanced",
                 target_bytes: int | None = None,
                 overwrite: bool = True, log=None) -> dict:
    """Compress a PDF by re-encoding its embedded images only.

    ``quality`` is ``"smaller"`` / ``"balanced"`` (default) /
    ``"best"``.  Attempts step down in DPI/JPEG quality until the
    output is smaller than the source -- or ``<= target_bytes`` when
    an explicit target is given (an explicit target also overrides
    the "best never degrades" rule).  The smallest attempt is kept
    and the result reports honestly whether the target was met.
    Text, vectors, metadata and outline are preserved.
    """
    name, _preset = resolve_quality_preset(quality)
    if target_bytes is not None:
        target_bytes = _coerce_int(target_bytes, "target_bytes")
        if target_bytes < 1:
            raise ValueError(
                f"target_bytes must be at least 1, got {target_bytes}")
    source = _input_path(input_pdf)
    output = _output_path(output_pdf, ".pdf")
    _check_not_same(output, [source])
    _check_overwrite([output], overwrite)
    fitz = _fitz()
    Image = _pillow_image()

    source_bytes = source.stat().st_size
    target = target_bytes if target_bytes is not None else source_bytes - 1
    best: tuple[bytes, dict, tuple[int, int]] | None = None
    attempts_tried = 0
    page_count = 0
    for dpi, jpeg_quality in _compress_attempts(
            name, target_bytes is not None):
        attempts_tried += 1
        with _open_pdf(fitz, source) as doc:
            page_count = doc.page_count
            stats = _reencode_images(fitz, doc, dpi, jpeg_quality, Image)
            try:
                data = doc.tobytes(garbage=4, deflate=True,
                                   use_objstms=1)
            except Exception as exc:
                raise ScannedToolsError(
                    f"Could not build compressed PDF: {exc}") from exc
        if log:
            log(f"Compress attempt {attempts_tried}: {dpi} DPI, JPEG "
                f"quality {jpeg_quality} -> {len(data)} bytes "
                f"(source {source_bytes})")
        if best is None or len(data) < len(best[0]):
            best = (data, stats, (dpi, jpeg_quality))
        if len(data) <= target:
            best = (data, stats, (dpi, jpeg_quality))
            break
    assert best is not None
    data, stats, (dpi, jpeg_quality) = best
    output_bytes = _atomic_write_bytes(output, data)
    return {
        "output": output,
        "pages": page_count,
        "quality": name,
        "dpi": dpi,
        "jpeg_quality": jpeg_quality,
        "attempts": attempts_tried,
        "source_bytes": source_bytes,
        "output_bytes": output_bytes,
        "bytes": output_bytes,
        "saved_bytes": source_bytes - output_bytes,
        "reduction_percent": (
            round(100.0 * (source_bytes - output_bytes) / source_bytes, 1)
            if source_bytes else 0.0),
        "smaller_than_source": output_bytes < source_bytes,
        "target_bytes": target_bytes,
        "meets_target": (output_bytes <= target_bytes
                         if target_bytes is not None
                         else output_bytes < source_bytes),
        **stats,
    }


# ---------------------------------------------------------------------------
# Split / merge / extract pages
# ---------------------------------------------------------------------------

def split_pdf(input_pdf: str | Path, output_dir: str | Path, *,
              ranges: str | Iterable[object] | None = None,
              every_n: int | None = None,
              by_chapters: bool = False,
              chapter_level: int = 1,
              prefix: str | None = None,
              name_template: str | None = None,
              overwrite: bool = True) -> dict:
    """Split a PDF into parts in ``output_dir``.

    Exactly one mode: ``ranges="1-3,5,8-10"`` (one file per range),
    ``every_n=20`` (fixed-size parts), or ``by_chapters=True`` (one
    file per outline heading at ``chapter_level``, front matter kept
    as its own part).  Filenames are safe and unique; a
    ``name_template`` may use ``{stem} {index} {start} {end}
    {title}``.  Each part keeps the outline entries that fall inside
    it, remapped to the part's pages.
    """
    modes = sum([ranges is not None, every_n is not None,
                 bool(by_chapters)])
    if modes != 1:
        raise ValueError(
            "Choose exactly one split mode: ranges, every_n or "
            "by_chapters")
    if every_n is not None and _coerce_int(every_n, "every_n") < 1:
        raise ValueError(f"every_n must be at least 1, got {every_n}")
    if _coerce_int(chapter_level, "chapter_level") < 1:
        raise ValueError(
            f"chapter_level must be at least 1, got {chapter_level}")
    source = _input_path(input_pdf)
    destination = Path(output_dir).expanduser()
    fitz = _fitz()

    with _open_pdf(fitz, source) as doc:
        page_count = doc.page_count
        toc = _read_toc(doc)
        if ranges is not None:
            mode = "ranges"
            parts = [{"title": (f"Page {start}" if start == end
                                else f"Pages {start}-{end}"),
                      "start": start, "end": end}
                     for start, end in parse_page_ranges(ranges,
                                                         page_count)]
        elif every_n is not None:
            mode = "every_n"
            parts = [{"title": (f"Page {start}" if start == end
                                else f"Pages {start}-{end}"),
                      "start": start, "end": end}
                     for start, end in every_n_ranges(page_count,
                                                      every_n)]
        else:
            mode = "chapters"
            parts = chapter_ranges(toc, page_count,
                                   level=chapter_level)
            if not parts:
                levels = sorted({lvl for lvl, _t, _p in toc})
                detail = (f" (outline levels present: {levels})"
                          if levels else " (the PDF has no outline)")
                raise ScannedToolsError(
                    f"No chapter headings at outline level "
                    f"{chapter_level} in {source.name}{detail}; split "
                    "by ranges or every_n instead.")

        stem = safe_stem(prefix or source.name, default="book")
        used: set[str] = set()
        if destination.resolve() == source.parent.resolve():
            used.add(source.name.lower())  # never overwrite the source
        for index, part in enumerate(parts, start=1):
            if name_template:
                try:
                    raw_name = name_template.format(
                        stem=stem, index=index, start=part["start"],
                        end=part["end"], title=part["title"])
                except (KeyError, IndexError, ValueError) as exc:
                    raise ValueError(
                        f"Bad name_template {name_template!r}: {exc}. "
                        "Available fields: {stem} {index} {start} "
                        "{end} {title}") from exc
            elif mode == "chapters":
                raw_name = (f"{stem}-{index:02d}-"
                            f"{safe_stem(part['title'], default='chapter')}")
            else:
                raw_name = (f"{stem}-pages-{part['start']:04d}-"
                            f"{part['end']:04d}")
            filename = _unique_name(
                safe_filename(raw_name, default=stem, suffix=".pdf"),
                used)
            part["path"] = destination / filename
        _check_overwrite([part["path"] for part in parts], overwrite)

        destination.mkdir(parents=True, exist_ok=True)
        outputs: list[dict] = []
        for part in parts:
            part_doc = fitz.open()
            try:
                part_doc.insert_pdf(doc, from_page=part["start"] - 1,
                                    to_page=part["end"] - 1)
                source_title = (doc.metadata or {}).get("title") or stem
                _copy_metadata(
                    doc, part_doc,
                    title=(part["title"] if mode == "chapters"
                           else f"{source_title} ({part['title']})"))
                part_toc = _toc_for_pages(
                    toc, list(range(part["start"], part["end"] + 1)))
                if part_toc:
                    part_doc.set_toc([list(entry)
                                      for entry in part_toc])
                size = _save_doc(part_doc, part["path"])
            finally:
                part_doc.close()
            outputs.append({
                "path": part["path"], "title": part["title"],
                "start": part["start"], "end": part["end"],
                "pages": part["end"] - part["start"] + 1,
                "bytes": size,
            })
    return {"output_dir": destination, "outputs": outputs,
            "count": len(outputs), "source_pages": page_count,
            "mode": mode}


def merge_pdfs(input_pdfs: Sequence[str | Path],
               output_pdf: str | Path, *,
               add_file_bookmarks: bool = False,
               overwrite: bool = True) -> dict:
    """Merge two or more PDFs in order into one.

    Each source's outline is carried over, shifted to its new pages.
    With ``add_file_bookmarks=True`` each source also gets a level-1
    bookmark named after its file, with its own outline nested under
    it.  Metadata comes from the first input.
    """
    if isinstance(input_pdfs, (str, Path)):
        inputs = [_input_path(input_pdfs)]
    else:
        inputs = [_input_path(path) for path in input_pdfs]
    if len(inputs) < 2:
        raise ValueError("Merging needs at least two input PDFs")
    output = _output_path(output_pdf, ".pdf")
    _check_not_same(output, inputs)
    _check_overwrite([output], overwrite)
    fitz = _fitz()

    merged = fitz.open()
    toc: list[Heading] = []
    input_pages: list[int] = []
    try:
        with ExitStack() as stack:
            for source in inputs:
                doc = stack.enter_context(_open_pdf(fitz, source))
                offset = merged.page_count
                if add_file_bookmarks:
                    toc.append((1, safe_stem(source.name), offset + 1))
                level_shift = 1 if add_file_bookmarks else 0
                for level, title, page in _read_toc(doc):
                    if title and 1 <= page <= doc.page_count:
                        toc.append((level + level_shift, title,
                                    page + offset))
                merged.insert_pdf(doc)
                input_pages.append(doc.page_count)
                if len(input_pages) == 1:
                    _copy_metadata(doc, merged,
                                   title=(doc.metadata or {}).get("title")
                                   or safe_stem(output.name))
        if toc:
            merged.set_toc([list(entry) for entry in
                            normalize_headings(toc, merged.page_count)])
        size = _save_doc(merged, output)
        total_pages = merged.page_count
    finally:
        merged.close()
    return {"output": output, "pages": total_pages, "inputs": inputs,
            "input_pages": input_pages, "bytes": size,
            "outline_entries": len(toc)}


def extract_pages(input_pdf: str | Path, output_pdf: str | Path,
                  pages: str | int | Iterable[object], *,
                  overwrite: bool = True) -> dict:
    """Extract selected pages (``"1-3,5"``) into a new PDF.

    The given order is preserved, so ``"3,1"`` reorders pages;
    outline entries on extracted pages are remapped to their new
    positions.
    """
    parse_page_selection(pages)  # syntax check before touching files
    source = _input_path(input_pdf)
    output = _output_path(output_pdf, ".pdf")
    _check_not_same(output, [source])
    _check_overwrite([output], overwrite)
    fitz = _fitz()

    with _open_pdf(fitz, source) as doc:
        selection = parse_page_selection(pages, doc.page_count)
        extracted = fitz.open()
        try:
            for page in selection:
                extracted.insert_pdf(doc, from_page=page - 1,
                                     to_page=page - 1)
            _copy_metadata(doc, extracted)
            toc = _toc_for_pages(_read_toc(doc), selection)
            if toc:
                extracted.set_toc([list(entry) for entry in toc])
            size = _save_doc(extracted, output)
        finally:
            extracted.close()
    return {"output": output, "pages": selection,
            "page_count": len(selection), "bytes": size}


# ---------------------------------------------------------------------------
# Extract embedded images as a ZIP
# ---------------------------------------------------------------------------

_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "bmp", "tif", "tiff",
                     "webp", "jp2", "jb2", "jbig2", "ppm", "pgm"}


def _image_entry(fitz, doc, xref: int, smask: int) -> tuple[bytes, str]:
    """Stored image bytes + extension; alpha masks composited to PNG."""
    if smask:
        try:
            pix = fitz.Pixmap(doc, xref)
            if pix.n > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            pix = fitz.Pixmap(pix, fitz.Pixmap(doc, smask))
            return pix.tobytes("png"), "png"
        except Exception:
            pass  # fall through to the stored image without alpha
    info = doc.extract_image(xref)
    ext = re.sub(r"[^a-z0-9]", "", str(info.get("ext") or "").lower())
    if ext == "jpeg":
        ext = "jpg"
    if ext not in _IMAGE_EXTENSIONS:
        ext = "bin"
    return info["image"], ext


def extract_images_zip(input_pdf: str | Path, output_zip: str | Path, *,
                       pages: str | int | Iterable[object] | None = None,
                       min_width: int = 0, min_height: int = 0,
                       overwrite: bool = True) -> dict:
    """Extract embedded images (as stored, not re-rendered) to a ZIP.

    ``pages`` optionally restricts the scan (``"1-10"``);
    ``min_width``/``min_height`` filter out small decorations.  An
    image reused on several pages is stored once, named after its
    first page.  Raises :class:`ScannedToolsError` (writing nothing)
    when no image matches.
    """
    if pages is not None:
        parse_page_selection(pages)  # syntax check first
    min_width = _coerce_int(min_width, "min_width")
    min_height = _coerce_int(min_height, "min_height")
    if min_width < 0 or min_height < 0:
        raise ValueError("min_width/min_height must not be negative")
    source = _input_path(input_pdf)
    output = _output_path(output_zip, ".zip")
    _check_not_same(output, [source])
    _check_overwrite([output], overwrite)
    fitz = _fitz()

    entries: list[tuple[str, bytes]] = []
    manifest: list[dict] = []
    seen: set[int] = set()
    with _open_pdf(fitz, source) as doc:
        selection = (parse_page_selection(pages, doc.page_count,
                                          dedupe=True)
                     if pages is not None
                     else list(range(1, doc.page_count + 1)))
        for page_no in selection:
            page = doc[page_no - 1]
            included = 0
            for image in page.get_images(full=True) or []:
                xref, smask = int(image[0]), int(image[1])
                width, height = int(image[2]), int(image[3])
                if xref in seen or width < min_width \
                        or height < min_height:
                    continue
                seen.add(xref)
                try:
                    data, ext = _image_entry(fitz, doc, xref, smask)
                except Exception:
                    continue  # one unreadable image must not sink the ZIP
                if not data:
                    continue
                included += 1
                name = (f"page-{page_no:04d}-image-{included:02d}-"
                        f"xref{xref}.{ext}")
                entries.append((name, data))
                manifest.append({"name": name, "page": page_no,
                                 "xref": xref, "width": width,
                                 "height": height, "ext": ext,
                                 "bytes": len(data)})
    if not entries:
        raise ScannedToolsError(
            f"No embedded images found in {source.name}"
            + (" matching the page/size filter" if pages is not None
               or min_width or min_height else "")
            + "; nothing was written.")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, data)
    size = _atomic_write_bytes(output, buffer.getvalue())
    return {"output": output, "images": manifest,
            "count": len(manifest), "bytes": size,
            "pages_scanned": len(selection)}


# ---------------------------------------------------------------------------
# Outline / bookmarks
# ---------------------------------------------------------------------------

def read_outline(input_pdf: str | Path) -> list[Heading]:
    """The PDF outline as ``[(level, title, 1-based page), ...]``."""
    source = _input_path(input_pdf)
    fitz = _fitz()
    with _open_pdf(fitz, source) as doc:
        return _read_toc(doc)


def add_outline(input_pdf: str | Path, output_pdf: str | Path,
                headings: Iterable[object], *,
                replace: bool = True,
                overwrite: bool = True) -> dict:
    """Write an outline/bookmarks from ``[(level, title, page), ...]``.

    With ``replace=True`` (default) the new headings become the whole
    outline (an empty list clears it); with ``replace=False`` they are
    appended after the existing outline.  Hierarchy is repaired as in
    :func:`normalize_headings`; pages must exist in the PDF.
    """
    normalized = normalize_headings(headings)  # syntax check first
    source = _input_path(input_pdf)
    output = _output_path(output_pdf, ".pdf")
    _check_not_same(output, [source])
    _check_overwrite([output], overwrite)
    fitz = _fitz()

    with _open_pdf(fitz, source) as doc:
        checked = normalize_headings(normalized, doc.page_count)
        if replace:
            final = checked
        else:
            existing = [(level, title, page)
                        for level, title, page in _read_toc(doc)
                        if title and 1 <= page <= doc.page_count]
            final = normalize_headings(existing + checked,
                                       doc.page_count)
        doc.set_toc([list(entry) for entry in final])
        size = _save_doc(doc, output)
        page_count = doc.page_count
    return {"output": output, "headings": final,
            "count": len(final), "pages": page_count, "bytes": size}


def pdf_info(input_pdf: str | Path) -> dict:
    """Page count, size, metadata and outline of a PDF (for menus)."""
    source = _input_path(input_pdf)
    fitz = _fitz()
    with _open_pdf(fitz, source) as doc:
        outline = _read_toc(doc)
        return {
            "path": source,
            "pages": doc.page_count,
            "bytes": source.stat().st_size,
            "metadata": {k: v for k, v in (doc.metadata or {}).items()
                         if v},
            "outline": outline,
            "outline_count": len(outline),
        }


# Friendly aliases.
get_outline = read_outline
add_bookmarks = add_outline
set_outline = add_outline
