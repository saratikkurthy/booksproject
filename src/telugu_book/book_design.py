"""Design-studio core: layout templates, cover, TOC/front-back matter,
header/footer specs and the image-gallery review state machine.

Pure standard library and side-effect free, like ``productive.py``: every
function takes plain dicts/lists/strings (what the web layer already has)
and returns new JSON-serialisable dicts/lists/strings.  Nothing here
touches disk, jobs, models or the DOCX builder; the web/DOCX layers wire
these specs in when they are ready.

Context: the book is A4, DOCX-first (LibreOffice shapes Telugu), and the
existing default look is navy/gold -- cover ``#0B3556`` with a gold
``#D9A441`` border and ``#F6C453`` title, brown ``#6B3410`` headings,
Noto Serif Telugu/Devanagari, 1.9/1.8 cm margins, centred page-number
footer with a different first page (see ``docx_book.build_docx``).  The
``classic`` template below reproduces exactly that, so validating an
empty design is a no-op relative to today's output.

Safety: colours must be ``#RRGGBB`` (or bare ``RRGGBB``) hex -- CSS
colour names, ``rgb()``, ``url()`` and friends are rejected -- and fonts
must be on the Telugu/Devanagari whitelist, so a design dict can be
interpolated into a CSS preview or a DOCX run without injection.  Text
fields are stripped of control characters and length-capped.  Unknown
keys raise ``ValueError`` (a typo'd option must not silently do
nothing); every validator accepts its own output again (round-trip).

Existing ``Config`` fields a design can drive today are ``title``,
``subtitle``, ``introduction``, ``include_glossary``, ``telugu_font``
and ``devanagari_font``.  There is no author/colour/margin field on
``Config`` yet, so :func:`apply_design_to_config` returns those as
overrides plus the full validated design under ``"book_design"`` for
the job JSON to persist; ``"book_design"`` is *not* a ``Config``
keyword argument.
"""
from __future__ import annotations

import copy
import re

__all__ = [
    "ALLOWED_FONTS",
    "COLOR_KEYS",
    "DEFAULT_TEMPLATE",
    "DEVANAGARI_FONTS",
    "FRONT_BACK_SECTIONS",
    "HEADER_FOOTER_STYLES",
    "IMAGE_STATUSES",
    "LAYOUT_TEMPLATES",
    "TELUGU_FONTS",
    "apply_design_to_config",
    "approve_image",
    "cover_design",
    "default_design",
    "design_css_preview",
    "design_to_config_overrides",
    "docx_color",
    "front_back_matter",
    "get_template",
    "header_footer_spec",
    "image_gallery",
    "list_templates",
    "mark_regenerate",
    "normalize_color",
    "reject_image",
    "replace_image",
    "toc_options",
    "validate_color",
    "validate_design",
    "validate_font",
    "validate_front_back_matter",
    "validate_toc_options",
]

# ---------------------------------------------------------------------------
# Fonts: only families that can actually shape the script.  The first two
# Telugu entries are the bundled fonts / docx_book fallbacks; Kohinoor and
# Sangam MN ship with macOS.  A font outside the whitelist is rejected
# rather than silently producing invisible Telugu in the LibreOffice PDF.
# ---------------------------------------------------------------------------
TELUGU_FONTS = (
    "Noto Serif Telugu",
    "Noto Sans Telugu",
    "Kohinoor Telugu",
    "Telugu Sangam MN",
    "Tiro Telugu",
    "Mandali",
    "Hind Guntur",
    "Baloo Tammudu 2",
)
DEVANAGARI_FONTS = (
    "Noto Serif Devanagari",
    "Noto Sans Devanagari",
    "Kohinoor Devanagari",
    "Devanagari Sangam MN",
    "Tiro Devanagari Sanskrit",
    "Tiro Devanagari Hindi",
)
ALLOWED_FONTS = TELUGU_FONTS + DEVANAGARI_FONTS

COLOR_KEYS = (
    "primary", "accent", "heading", "body_text", "background",
    "cover_background", "cover_text", "cover_accent", "border", "muted",
)
_COLOR_ALIASES = {
    "bg": "background",
    "page_background": "background",
    "text": "body_text",
    "body": "body_text",
    "cover_bg": "cover_background",
    "cover": "cover_background",
    "heading_color": "heading",
    "border_color": "border",
}

HEADER_FOOTER_STYLES = (
    "none", "page_only", "title_and_page", "chapter_and_page",
)
_HEADER_FOOTER_ALIASES = {
    "off": "none",
    "hidden": "none",
    "page": "page_only",
    "page_number": "page_only",
    "page_numbers": "page_only",
    "classic": "page_only",
    "minimal": "page_only",
    "title_page": "title_and_page",
    "title": "title_and_page",
    "temple": "title_and_page",
    "chapter_page": "chapter_and_page",
    "chapter": "chapter_and_page",
    "scholarly": "chapter_and_page",
}

DEFAULT_TEMPLATE = "classic"
_TEMPLATE_ALIASES = {
    "classic_navy_gold": "classic",
    "navy_gold": "classic",
    "navy": "classic",
    "default": "classic",
    "temple_maroon": "temple",
    "maroon": "temple",
    "academic": "scholarly",
    "plain": "minimal",
    "clean": "minimal",
}

# A4 only: A5 was tried and rejected as too small/awkward for this book.
PAGE_WIDTH_CM = 21.0
PAGE_HEIGHT_CM = 29.7


def _template(label, description, colors, telugu, devanagari, sizes,
              margins, line_spacing, hf_style, page_position, border_style):
    return {
        "label": label,
        "description": description,
        "page": {"size": "A4", "width_cm": PAGE_WIDTH_CM,
                 "height_cm": PAGE_HEIGHT_CM},
        "colors": dict(colors),
        "fonts": {"telugu": telugu, "devanagari": devanagari,
                  "heading": telugu, "body": telugu, "cover": telugu},
        "font_sizes": dict(sizes),
        "margins_cm": dict(margins),
        "line_spacing": line_spacing,
        "header_footer": {
            "style": hf_style,
            "show_page_numbers": hf_style != "none",
            "page_number_position": page_position,
            "different_first_page": True,
        },
        "cover": {"title": "", "subtitle": "", "author": "",
                  "border_style": border_style, "alignment": "center"},
    }


LAYOUT_TEMPLATES = {
    # Today's docx_book look, value for value.
    "classic": _template(
        "Classic navy/gold",
        "Navy cover with gold border and title, brown headings; "
        "the current default book look.",
        {"primary": "#0B3556", "accent": "#D9A441", "heading": "#6B3410",
         "body_text": "#1A1A1A", "background": "#FFFFFF",
         "cover_background": "#0B3556", "cover_text": "#FFF7E6",
         "cover_accent": "#F6C453", "border": "#D9A441",
         "muted": "#5A6B7A"},
        "Noto Serif Telugu", "Noto Serif Devanagari",
        {"body_pt": 12, "heading1_pt": 17, "heading2_pt": 13,
         "heading3_pt": 12, "cover_title_pt": 34,
         "cover_subtitle_pt": 12.5, "cover_author_pt": 12},
        {"top": 1.9, "bottom": 1.9, "left": 1.8, "right": 1.8,
         "header": 1.0, "footer": 1.0},
        1.55, "page_only", "center", "double"),
    "minimal": _template(
        "Minimal",
        "Off-white cover, charcoal text, sans Telugu, generous margins, "
        "no ornament.",
        {"primary": "#263238", "accent": "#90A4AE", "heading": "#263238",
         "body_text": "#212121", "background": "#FFFFFF",
         "cover_background": "#FAFAF7", "cover_text": "#263238",
         "cover_accent": "#607D8B", "border": "#CFD8DC",
         "muted": "#757575"},
        "Noto Sans Telugu", "Noto Sans Devanagari",
        {"body_pt": 11.5, "heading1_pt": 16, "heading2_pt": 13,
         "heading3_pt": 11.5, "cover_title_pt": 30,
         "cover_subtitle_pt": 12, "cover_author_pt": 11.5},
        {"top": 2.2, "bottom": 2.2, "left": 2.2, "right": 2.2,
         "header": 1.1, "footer": 1.1},
        1.6, "page_only", "center", "single"),
    "temple": _template(
        "Temple maroon",
        "Deep maroon cover with gold title, maroon headings; "
        "traditional devotional look.",
        {"primary": "#5C1A1B", "accent": "#C99700", "heading": "#5C1A1B",
         "body_text": "#2B1A12", "background": "#FFFDF7",
         "cover_background": "#5C1A1B", "cover_text": "#FFF3D6",
         "cover_accent": "#E8B84B", "border": "#C99700",
         "muted": "#8A6D5A"},
        "Noto Serif Telugu", "Noto Serif Devanagari",
        {"body_pt": 12, "heading1_pt": 18, "heading2_pt": 13.5,
         "heading3_pt": 12, "cover_title_pt": 34,
         "cover_subtitle_pt": 12.5, "cover_author_pt": 12},
        {"top": 1.9, "bottom": 1.9, "left": 1.8, "right": 1.8,
         "header": 1.0, "footer": 1.0},
        1.55, "title_and_page", "center", "double"),
    "scholarly": _template(
        "Scholarly",
        "Ivory cover, ink-blue headings, smaller body text, wider inner "
        "margin for binding, chapter running head.",
        {"primary": "#1F3A5F", "accent": "#8C6A2F", "heading": "#1F3A5F",
         "body_text": "#111111", "background": "#FFFFFF",
         "cover_background": "#F5F0E6", "cover_text": "#1F3A5F",
         "cover_accent": "#8C6A2F", "border": "#1F3A5F",
         "muted": "#555555"},
        "Noto Serif Telugu", "Noto Serif Devanagari",
        {"body_pt": 11, "heading1_pt": 15, "heading2_pt": 12.5,
         "heading3_pt": 11.5, "cover_title_pt": 28,
         "cover_subtitle_pt": 12, "cover_author_pt": 11.5},
        {"top": 2.0, "bottom": 2.2, "left": 2.4, "right": 2.0,
         "header": 1.0, "footer": 1.1},
        1.5, "chapter_and_page", "center", "single"),
}

# ---------------------------------------------------------------------------
# Small validation helpers
# ---------------------------------------------------------------------------
_HEX_RE = re.compile(r"#?[0-9A-Fa-f]{6}")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_color(value, field="color"):
    """Return ``#RRGGBB`` (upper-case) or raise ``ValueError``.

    Only 6-digit hex is accepted -- no colour names, ``rgb()``/``hsl()``,
    3/8-digit hex or anything that could break out of a CSS value.
    """
    if not isinstance(value, str) or not _HEX_RE.fullmatch(value.strip()):
        raise ValueError(
            f"{field} must be a hex colour like #0B3556, got {value!r}")
    return "#" + value.strip().lstrip("#").upper()


validate_color = normalize_color


def docx_color(value, field="color"):
    """Hex colour without ``#``, as python-docx ``RGBColor.from_string``
    expects (e.g. ``"0B3556"``)."""
    return normalize_color(value, field)[1:]


def validate_font(value, field="font", allowed=ALLOWED_FONTS):
    """Return the canonical whitelist spelling of a font name.

    Matching is case-insensitive and collapses extra whitespace; anything
    not on the whitelist (including CSS/DOCX injection attempts) raises.
    """
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a font name, got {value!r}")
    wanted = " ".join(value.split()).casefold()
    for name in allowed:
        if name.casefold() == wanted:
            return name
    raise ValueError(
        f"{field} must be one of: {', '.join(allowed)}; got {value!r}")


def _clean_text(value, field, max_len, allow_newlines=False):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text, got {value!r}")
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    if allow_newlines:
        text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    else:
        text = " ".join(text.split())
    if len(text) > max_len:
        raise ValueError(f"{field} is too long (max {max_len} characters)")
    return text


def _as_bool(value, field):
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "on", "1"}:
            return True
        if lowered in {"false", "no", "off", "0", ""}:
            return False
    raise ValueError(f"{field} must be true or false, got {value!r}")


def _as_number(value, field, low, high):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number, got {value!r}") from None
    if not low <= number <= high:
        raise ValueError(f"{field} must be between {low} and {high}, "
                         f"got {value!r}")
    # Keep ints as ints so JSON stays tidy (12, not 12.0).
    return int(number) if number == int(number) else round(number, 3)


def _check_keys(mapping, allowed, what):
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(
            f"Unknown {what} option(s): {', '.join(unknown)}. "
            f"Allowed: {', '.join(sorted(allowed))}")


def _template_id(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_TEMPLATE
    if not isinstance(value, str):
        raise ValueError(f"template must be a name, got {value!r}")
    key = re.sub(r"[\s\-/]+", "_", value.strip().lower())
    key = _TEMPLATE_ALIASES.get(key, key)
    if key not in LAYOUT_TEMPLATES:
        raise ValueError(
            "template must be one of: "
            + ", ".join(LAYOUT_TEMPLATES) + f"; got {value!r}")
    return key


def get_template(name=None):
    """Deep copy of one layout template (mutating it is safe)."""
    template_id = _template_id(name)
    template = copy.deepcopy(LAYOUT_TEMPLATES[template_id])
    template["id"] = template_id
    return template


def list_templates():
    """All templates as a list of dicts, for a UI picker."""
    return [get_template(name) for name in LAYOUT_TEMPLATES]


# ---------------------------------------------------------------------------
# TOC options and front/back matter editor model
# ---------------------------------------------------------------------------
_TOC_DEFAULTS = {
    "enabled": True,
    "title": "విషయ సూచిక",
    "show_page_numbers": True,
    "show_verse_counts": True,
    "include_introduction": True,
    "include_front_back_matter": True,
    "levels": 1,
    "leader": "dots",
    "hyperlink": True,
}
_TOC_ALIASES = {
    "show": "enabled",
    "page_numbers": "show_page_numbers",
    "show_counts": "show_verse_counts",
    "verse_counts": "show_verse_counts",
    "hyperlinks": "hyperlink",
    "clickable": "hyperlink",
}


def toc_options(options=None, **kwargs):
    """Validate TOC options, merging over the current book's defaults
    (clickable chapter TOC with page numbers and verse counts)."""
    merged_input = {}
    if options is not None:
        if isinstance(options, bool):
            merged_input["enabled"] = options
        elif isinstance(options, dict):
            merged_input.update(options)
        else:
            raise ValueError(f"toc options must be a dict, got {options!r}")
    merged_input.update(kwargs)
    normalised = {}
    for key, value in merged_input.items():
        normalised[_TOC_ALIASES.get(key, key)] = value
    _check_keys(normalised, _TOC_DEFAULTS, "toc")

    result = dict(_TOC_DEFAULTS)
    for key in ("enabled", "show_page_numbers", "show_verse_counts",
                "include_introduction", "include_front_back_matter",
                "hyperlink"):
        if key in normalised:
            result[key] = _as_bool(normalised[key], f"toc.{key}")
    if "title" in normalised:
        result["title"] = _clean_text(normalised["title"], "toc.title", 120) \
            or _TOC_DEFAULTS["title"]
    if "levels" in normalised:
        result["levels"] = int(_as_number(normalised["levels"],
                                          "toc.levels", 1, 3))
    if "leader" in normalised:
        leader = str(normalised["leader"]).strip().lower()
        if leader not in {"dots", "none", "line"}:
            raise ValueError("toc.leader must be dots, none or line, "
                             f"got {normalised['leader']!r}")
        result["leader"] = leader
    return result


validate_toc_options = toc_options

# Fixed book order: front matter before the chapters, back matter after.
# Defaults preserve today's book (generated introduction + glossary on,
# everything else off until the editor turns it on).
FRONT_BACK_SECTIONS = (
    "dedication", "preface", "introduction",
    "bibliography", "index", "glossary",
)
_SECTION_META = {
    "dedication": ("front", "అంకితం", False),
    "preface": ("front", "ముందుమాట", False),
    "introduction": ("front", "పుస్తక పరిచయం", True),
    "bibliography": ("back", "గ్రంథసూచి (Bibliography)", False),
    "index": ("back", "సూచిక (Index)", False),
    "glossary": ("back", "పదకోశం (Glossary)", True),
}
_SECTION_TEXT_MAX = 20000


def front_back_matter(options=None, **kwargs):
    """Validate the front/back-matter editor model.

    Accepts per-section booleans or dicts, flat ``<section>_text`` /
    ``show_<section>`` form fields, or its own output (``sections``
    wrapper, ``order``/``enabled_sections`` are recomputed).  Each
    section becomes ``{enabled, title, text, position, source}`` where
    ``source`` is ``"custom"`` when the editor supplied text and
    ``"generated"`` when the pipeline should produce it (e.g. the
    introduction or glossary) -- an enabled section with empty text is
    valid, never an error.
    """
    merged_input = {}
    if options is not None:
        if not isinstance(options, dict):
            raise ValueError(
                f"front/back matter must be a dict, got {options!r}")
        merged_input.update(options)
    merged_input.update(kwargs)
    # Round-trip / wrapped shapes.
    sections_input = merged_input.pop("sections", None)
    if sections_input is not None:
        if not isinstance(sections_input, dict):
            raise ValueError("front_back_matter.sections must be a dict")
        for key, value in sections_input.items():
            merged_input.setdefault(key, value)
    merged_input.pop("order", None)
    merged_input.pop("enabled_sections", None)

    allowed = set(FRONT_BACK_SECTIONS)
    for section in FRONT_BACK_SECTIONS:
        allowed |= {f"{section}_text", f"{section}_title",
                    f"show_{section}", f"include_{section}"}
    _check_keys(merged_input, allowed, "front/back matter")

    result = {}
    for section in FRONT_BACK_SECTIONS:
        position, default_title, default_enabled = _SECTION_META[section]
        entry = {"enabled": default_enabled, "title": default_title,
                 "text": "", "position": position}
        raw = merged_input.get(section)
        if raw is not None:
            if isinstance(raw, dict):
                _check_keys(raw, {"enabled", "title", "text", "position",
                                  "source"}, f"{section}")
                if "enabled" in raw:
                    entry["enabled"] = _as_bool(raw["enabled"],
                                                f"{section}.enabled")
                if "title" in raw:
                    entry["title"] = _clean_text(
                        raw["title"], f"{section}.title", 120) or default_title
                if "text" in raw:
                    entry["text"] = _clean_text(
                        raw["text"], f"{section}.text",
                        _SECTION_TEXT_MAX, allow_newlines=True)
                # position/source are derived, never taken from input.
            elif isinstance(raw, str) and raw.strip().lower() in {
                    "true", "false", "yes", "no", "on", "off"}:
                # A bool word from a web form is a toggle, not text.
                entry["enabled"] = _as_bool(raw, section)
            elif isinstance(raw, str):
                # Any other bare string is custom text, and supplying
                # it turns the section on.
                entry["text"] = _clean_text(raw, f"{section}.text",
                                            _SECTION_TEXT_MAX,
                                            allow_newlines=True)
                entry["enabled"] = bool(entry["text"]) or default_enabled
            else:
                entry["enabled"] = _as_bool(raw, section)
        explicit_toggle = isinstance(raw, dict) and "enabled" in raw
        for flat_key in (f"show_{section}", f"include_{section}"):
            if flat_key in merged_input:
                entry["enabled"] = _as_bool(merged_input[flat_key], flat_key)
                explicit_toggle = True
        if f"{section}_text" in merged_input:
            entry["text"] = _clean_text(
                merged_input[f"{section}_text"], f"{section}_text",
                _SECTION_TEXT_MAX, allow_newlines=True)
            # Supplying custom text turns the section on, unless the
            # editor explicitly toggled it (text is then kept for
            # when it is turned back on).
            if entry["text"] and not explicit_toggle:
                entry["enabled"] = True
        if f"{section}_title" in merged_input:
            entry["title"] = _clean_text(
                merged_input[f"{section}_title"], f"{section}_title",
                120) or default_title
        entry["source"] = "custom" if entry["text"] else "generated"
        result[section] = entry

    result["order"] = list(FRONT_BACK_SECTIONS)
    result["enabled_sections"] = [
        section for section in FRONT_BACK_SECTIONS
        if result[section]["enabled"]]
    return result


validate_front_back_matter = front_back_matter


# ---------------------------------------------------------------------------
# Header / footer
# ---------------------------------------------------------------------------
def _hf_style(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return "page_only"
    if not isinstance(value, str):
        raise ValueError(f"header/footer style must be a name, got {value!r}")
    key = re.sub(r"[\s\-/]+", "_", value.strip().lower())
    key = _HEADER_FOOTER_ALIASES.get(key, key)
    if key not in HEADER_FOOTER_STYLES:
        raise ValueError(
            "header/footer style must be one of: "
            + ", ".join(HEADER_FOOTER_STYLES) + f"; got {value!r}")
    return key


def header_footer_spec(style=None, book_title="", chapter_title="",
                       show_page_numbers=None,
                       page_number_position="center",
                       different_first_page=True):
    """Header/footer spec for one style.

    ``style`` is a style name or a template ``header_footer`` dict.
    ``{title}``/``{chapter}`` are substituted when known and left as
    placeholders otherwise (a DOCX builder maps ``{chapter}`` to a
    STYLEREF field and ``{page}`` to the PAGE field).  The cover/first
    page never shows a header or footer, matching today's book.
    """
    if isinstance(style, dict):
        _check_keys(style, {"style", "show_page_numbers",
                            "page_number_position",
                            "different_first_page"}, "header_footer")
        if show_page_numbers is None and "show_page_numbers" in style:
            show_page_numbers = style["show_page_numbers"]
        if "page_number_position" in style:
            page_number_position = style["page_number_position"]
        if "different_first_page" in style:
            different_first_page = style["different_first_page"]
        style = style.get("style")
    style = _hf_style(style)
    title = _clean_text(book_title, "book_title", 200)
    chapter = _clean_text(chapter_title, "chapter_title", 200)
    position = str(page_number_position or "center").strip().lower()
    if position not in {"left", "center", "right"}:
        raise ValueError("page_number_position must be left, center or "
                         f"right, got {page_number_position!r}")
    if show_page_numbers is None:
        show_page_numbers = style != "none"
    else:
        show_page_numbers = _as_bool(show_page_numbers, "show_page_numbers")
    different_first_page = _as_bool(different_first_page,
                                    "different_first_page")

    header = {"show": False, "left": "", "center": "", "right": ""}
    if style == "title_and_page":
        header.update(show=True, center=title or "{title}")
    elif style == "chapter_and_page":
        header.update(show=True, left=chapter or "{chapter}",
                      right=title or "{title}")
    footer = {"show": False, "left": "", "center": "", "right": ""}
    if show_page_numbers:
        footer["show"] = True
        footer[position] = "{page}"
    return {
        "style": style,
        "book_title": title,
        "chapter_title": chapter,
        "different_first_page": different_first_page,
        "show_on_cover": False,
        "header": header,
        "footer": footer,
        "page_number": {
            "show": show_page_numbers,
            "position": position,
            "format": "{page}",
            "field": "PAGE",
        },
    }


# ---------------------------------------------------------------------------
# Whole-design validation
# ---------------------------------------------------------------------------
_DESIGN_KEYS = {
    "template", "template_id", "layout_template", "layout", "id", "name",
    "label", "page", "colors", "color", "fonts", "font", "font_sizes",
    "margins_cm", "margins", "line_spacing", "line_height",
    "header_footer", "header_footer_style", "cover", "toc",
    "front_back_matter", "front_matter", "back_matter",
    "title", "subtitle", "author",
}
_FONT_KEYS = {"telugu", "devanagari", "heading", "body", "cover"}
_FONT_ALIASES = {f"{key}_font": key for key in _FONT_KEYS}
_SIZE_RANGES = {
    "body_pt": (9, 16), "heading1_pt": (12, 24), "heading2_pt": (10, 20),
    "heading3_pt": (9, 18), "cover_title_pt": (18, 48),
    "cover_subtitle_pt": (9, 20), "cover_author_pt": (9, 20),
}
_MARGIN_KEYS = {"top", "bottom", "left", "right", "header", "footer"}


def _merge_colors(base, raw):
    if raw is None:
        return dict(base)
    if isinstance(raw, str):
        raw = {"primary": raw, "cover_background": raw}
    if not isinstance(raw, dict):
        raise ValueError(f"colors must be a dict, got {raw!r}")
    normalised = {}
    for key, value in raw.items():
        normalised[_COLOR_ALIASES.get(key, key)] = value
    _check_keys(normalised, COLOR_KEYS, "colors")
    result = dict(base)
    for key, value in normalised.items():
        result[key] = normalize_color(value, f"colors.{key}")
    return result


def _merge_fonts(base, raw):
    if raw is None:
        return dict(base)
    if isinstance(raw, str):
        raw = {"telugu": raw}
    if not isinstance(raw, dict):
        raise ValueError(f"fonts must be a dict or font name, got {raw!r}")
    normalised = {}
    for key, value in raw.items():
        normalised[_FONT_ALIASES.get(key, key)] = value
    _check_keys(normalised, _FONT_KEYS, "fonts")
    result = dict(base)
    if "telugu" in normalised:
        telugu = validate_font(normalised["telugu"], "fonts.telugu",
                               TELUGU_FONTS)
        result["telugu"] = telugu
        # One font picker in the UI drives heading/body/cover too,
        # unless those were set explicitly.
        for key in ("heading", "body", "cover"):
            if key not in normalised:
                result[key] = telugu
    if "devanagari" in normalised:
        result["devanagari"] = validate_font(
            normalised["devanagari"], "fonts.devanagari", DEVANAGARI_FONTS)
    for key in ("heading", "body", "cover"):
        if key in normalised:
            result[key] = validate_font(normalised[key], f"fonts.{key}",
                                        TELUGU_FONTS)
    return result


def _merge_margins(base, raw):
    if raw is None:
        return dict(base)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = {key: raw for key in ("top", "bottom", "left", "right")}
    if not isinstance(raw, dict):
        raise ValueError(f"margins_cm must be a dict, got {raw!r}")
    _check_keys(raw, _MARGIN_KEYS, "margins_cm")
    result = dict(base)
    for key, value in raw.items():
        result[key] = _as_number(value, f"margins_cm.{key}", 0.5, 4.0)
    if result["left"] + result["right"] > PAGE_WIDTH_CM - 6:
        raise ValueError("margins_cm left+right leaves under 6 cm of "
                         "text width on A4")
    if result["top"] + result["bottom"] > PAGE_HEIGHT_CM - 8:
        raise ValueError("margins_cm top+bottom leaves under 8 cm of "
                         "text height on A4")
    return result


def validate_design(design=None):
    """Merge a (partial) design dict over its template's defaults.

    ``validate_design()`` / ``validate_design({})`` is the classic
    navy/gold A4 design.  Selecting another template re-bases every
    default on it; explicit colours/fonts/margins/etc. then override.
    The result is a fresh JSON-serialisable dict and is itself valid
    input (round-trip).
    """
    if design is None:
        design = {}
    if isinstance(design, str):
        design = {"template": design}
    if not isinstance(design, dict):
        raise ValueError(f"design must be a dict, got {design!r}")
    _check_keys(design, _DESIGN_KEYS, "design")

    template_id = _template_id(
        design.get("template", design.get(
            "template_id", design.get(
                "layout_template", design.get("layout")))))
    base = LAYOUT_TEMPLATES[template_id]

    page = design.get("page")
    if page is not None:
        if isinstance(page, str):
            page = {"size": page}
        if not isinstance(page, dict):
            raise ValueError(f"page must be a dict, got {page!r}")
        _check_keys(page, {"size", "width_cm", "height_cm"}, "page")
        if str(page.get("size", "A4")).strip().upper() != "A4":
            raise ValueError("Only A4 page size is supported for this book")

    sizes = dict(base["font_sizes"])
    raw_sizes = design.get("font_sizes")
    if raw_sizes is not None:
        if not isinstance(raw_sizes, dict):
            raise ValueError(f"font_sizes must be a dict, got {raw_sizes!r}")
        _check_keys(raw_sizes, _SIZE_RANGES, "font_sizes")
        for key, value in raw_sizes.items():
            low, high = _SIZE_RANGES[key]
            sizes[key] = _as_number(value, f"font_sizes.{key}", low, high)

    hf_raw = design.get("header_footer", design.get("header_footer_style"))
    header_footer = dict(base["header_footer"])
    if hf_raw is not None:
        if isinstance(hf_raw, str):
            hf_raw = {"style": hf_raw}
        if not isinstance(hf_raw, dict):
            raise ValueError(
                f"header_footer must be a dict or style name, got {hf_raw!r}")
        _check_keys(hf_raw, {"style", "show_page_numbers",
                             "page_number_position",
                             "different_first_page"}, "header_footer")
        if "style" in hf_raw:
            header_footer["style"] = _hf_style(hf_raw["style"])
            if "show_page_numbers" not in hf_raw:
                header_footer["show_page_numbers"] = \
                    header_footer["style"] != "none"
        if "show_page_numbers" in hf_raw:
            header_footer["show_page_numbers"] = _as_bool(
                hf_raw["show_page_numbers"], "header_footer.show_page_numbers")
        if "page_number_position" in hf_raw:
            position = str(hf_raw["page_number_position"]).strip().lower()
            if position not in {"left", "center", "right"}:
                raise ValueError(
                    "header_footer.page_number_position must be left, "
                    f"center or right, got {hf_raw['page_number_position']!r}")
            header_footer["page_number_position"] = position
        if "different_first_page" in hf_raw:
            header_footer["different_first_page"] = _as_bool(
                hf_raw["different_first_page"],
                "header_footer.different_first_page")

    cover = dict(base["cover"])
    raw_cover = design.get("cover")
    if raw_cover is not None:
        if not isinstance(raw_cover, dict):
            raise ValueError(f"cover must be a dict, got {raw_cover!r}")
        _check_keys(raw_cover, {"title", "subtitle", "author",
                                "border_style", "alignment"}, "cover")
        for key, limit in (("title", 300), ("subtitle", 300),
                           ("author", 200)):
            if key in raw_cover:
                cover[key] = _clean_text(raw_cover[key], f"cover.{key}", limit)
        if "border_style" in raw_cover:
            border = str(raw_cover["border_style"]).strip().lower()
            if border not in {"none", "single", "double"}:
                raise ValueError("cover.border_style must be none, single "
                                 f"or double, got {raw_cover['border_style']!r}")
            cover["border_style"] = border
        if "alignment" in raw_cover:
            alignment = str(raw_cover["alignment"]).strip().lower()
            if alignment not in {"left", "center", "right"}:
                raise ValueError("cover.alignment must be left, center or "
                                 f"right, got {raw_cover['alignment']!r}")
            cover["alignment"] = alignment
    # Top-level title/subtitle/author are cover fields.
    for key, limit in (("title", 300), ("subtitle", 300), ("author", 200)):
        if key in design:
            cover[key] = _clean_text(design[key], key, limit)

    matter_input = {}
    for key in ("front_matter", "back_matter", "front_back_matter"):
        raw_matter = design.get(key)
        if raw_matter is not None:
            if not isinstance(raw_matter, dict):
                raise ValueError(f"{key} must be a dict, got {raw_matter!r}")
            matter_input.update(raw_matter)

    line_spacing = base["line_spacing"]
    raw_spacing = design.get("line_spacing", design.get("line_height"))
    if raw_spacing is not None:
        line_spacing = _as_number(raw_spacing, "line_spacing", 1.0, 2.2)

    return {
        "template": template_id,
        "label": base["label"],
        "page": {"size": "A4", "width_cm": PAGE_WIDTH_CM,
                 "height_cm": PAGE_HEIGHT_CM},
        "colors": _merge_colors(
            base["colors"], design.get("colors", design.get("color"))),
        "fonts": _merge_fonts(
            base["fonts"], design.get("fonts", design.get("font"))),
        "font_sizes": sizes,
        "margins_cm": _merge_margins(
            base["margins_cm"],
            design.get("margins_cm", design.get("margins"))),
        "line_spacing": line_spacing,
        "header_footer": header_footer,
        "cover": cover,
        "toc": toc_options(design.get("toc")),
        "front_back_matter": front_back_matter(matter_input or None),
    }


def default_design(template=None):
    """A fresh validated design for one template."""
    return validate_design({"template": template} if template else None)


def design_css_preview(design=None):
    """CSS custom properties + page rule for a studio live preview.

    Only validated hex colours and whitelisted fonts are interpolated;
    no user text ever reaches the CSS.
    """
    validated = validate_design(design)
    colors, fonts = validated["colors"], validated["fonts"]
    margins = validated["margins_cm"]
    return (
        ".book-preview{"
        f"--book-primary:{colors['primary']};"
        f"--book-accent:{colors['accent']};"
        f"--book-heading:{colors['heading']};"
        f"background:{colors['background']};color:{colors['body_text']};"
        f"font-family:'{fonts['body']}',serif;"
        f"font-size:{validated['font_sizes']['body_pt']}pt;"
        f"line-height:{validated['line_spacing']};"
        f"padding:{margins['top']}cm {margins['right']}cm "
        f"{margins['bottom']}cm {margins['left']}cm;"
        "aspect-ratio:210/297;box-sizing:border-box}"
        f".book-preview h1,.book-preview h2{{color:{colors['heading']};"
        f"font-family:'{fonts['heading']}',serif}}"
    )


# ---------------------------------------------------------------------------
# Cover
# ---------------------------------------------------------------------------
def cover_design(title="", subtitle="", author="", colors=None, font=None,
                 template=None, design=None):
    """Cover spec plus a CSS preview style string.

    Explicit arguments win over ``design`` (a design dict), which wins
    over the ``template`` defaults.  ``colors`` may be a partial colour
    dict (``background``/``cover_background``, ``text``/``cover_text``,
    ``accent``/``cover_accent``, ``border``...) or one hex string for
    the cover background.  A blank title falls back to "Telugu Book",
    matching ``Config.book_title``.
    """
    base_design = validate_design(
        design if design is not None
        else ({"template": template} if template else None))
    cover = base_design["cover"]
    title = _clean_text(title, "title", 300) or cover["title"] or "Telugu Book"
    subtitle = _clean_text(subtitle, "subtitle", 300) or cover["subtitle"]
    author = _clean_text(author, "author", 200) or cover["author"]

    if isinstance(colors, dict):
        # In cover context the short names mean the cover colours,
        # not the page background/body text/accent.
        cover_aliases = {"background": "cover_background",
                         "bg": "cover_background",
                         "primary": "cover_background",
                         "text": "cover_text", "body_text": "cover_text",
                         "accent": "cover_accent"}
        colors = {cover_aliases.get(key, key): value
                  for key, value in colors.items()}
    merged_colors = _merge_colors(base_design["colors"], colors)
    cover_colors = {
        "background": merged_colors["cover_background"],
        "text": merged_colors["cover_text"],
        "accent": merged_colors["cover_accent"],
        "border": merged_colors["border"],
    }
    cover_font = (validate_font(font, "font", TELUGU_FONTS) if font
                  else base_design["fonts"]["cover"])
    sizes = base_design["font_sizes"]
    border_style = cover["border_style"]
    border_width = {"none": 0, "single": 1, "double": 3}[border_style]
    css = (
        ".cover-preview{"
        f"background:{cover_colors['background']};"
        f"color:{cover_colors['text']};"
        f"border:{border_width}px {border_style if border_style != 'none' else 'solid'} "
        f"{cover_colors['border']};"
        f"font-family:'{cover_font}',serif;text-align:{cover['alignment']};"
        "padding:48px 32px;aspect-ratio:210/297;box-sizing:border-box}"
        f".cover-preview .cover-title{{color:{cover_colors['accent']};"
        f"font-size:{sizes['cover_title_pt']}pt;font-weight:700;"
        "line-height:1.35}"
        f".cover-preview .cover-subtitle{{color:{cover_colors['accent']};"
        f"font-size:{sizes['cover_subtitle_pt']}pt;font-weight:700}}"
        f".cover-preview .cover-author{{color:{cover_colors['text']};"
        f"font-size:{sizes['cover_author_pt']}pt}}"
    )
    return {
        "title": title,
        "subtitle": subtitle,
        "author": author,
        "template": base_design["template"],
        "page": dict(base_design["page"]),
        "colors": cover_colors,
        "font": cover_font,
        "fonts": {"cover": cover_font,
                  "telugu": base_design["fonts"]["telugu"]},
        "font_sizes": {
            "title_pt": sizes["cover_title_pt"],
            "subtitle_pt": sizes["cover_subtitle_pt"],
            "author_pt": sizes["cover_author_pt"],
        },
        "alignment": cover["alignment"],
        "border": {"style": border_style, "color": cover_colors["border"],
                   "width_px": border_width},
        "css": css,
        "css_preview": css,
    }


# ---------------------------------------------------------------------------
# Image gallery review state machine
# ---------------------------------------------------------------------------
IMAGE_STATUSES = ("pending", "approved", "rejected", "regenerate")
_STATUS_ALIASES = {
    "new": "pending", "review": "pending", "awaiting_review": "pending",
    "approve": "approved", "accepted": "approved", "accept": "approved",
    "reject": "rejected",
    "needs_regeneration": "regenerate", "queued": "regenerate",
    "regenerating": "regenerate", "redo": "regenerate",
}
_IMAGE_KINDS = {"cover", "scene", "chapter", "verse", "other"}
_UNSAFE_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")


def _image_path(value, field="image path"):
    path = _clean_text(value, field, 1000)
    if not path:
        raise ValueError(f"{field} cannot be blank")
    match = _UNSAFE_SCHEME_RE.match(path)
    # Allow http(s)/file URLs and Windows drive letters; reject
    # javascript:/data:/etc. so a gallery path is safe in an <img src>.
    if match and len(match.group(1)) > 1 \
            and match.group(1).lower() not in {"http", "https", "file"}:
        raise ValueError(f"{field} has an unsupported scheme: {value!r}")
    return path


def _normalise_image(raw, index):
    if isinstance(raw, str):
        raw = {"path": raw}
    if not isinstance(raw, dict):
        raise ValueError(f"image #{index + 1} must be a dict or path, "
                         f"got {raw!r}")
    path = _image_path(
        raw.get("path", raw.get("image_path",
                                raw.get("src", raw.get("url")))),
        f"image #{index + 1} path")
    kind = str(raw.get("kind", raw.get("role", "scene"))).strip().lower()
    if kind not in _IMAGE_KINDS:
        raise ValueError(f"image kind must be one of: "
                         f"{', '.join(sorted(_IMAGE_KINDS))}; got {kind!r}")
    status = str(raw.get("status", "pending")).strip().lower()
    status = _STATUS_ALIASES.get(status, status)
    if status not in IMAGE_STATUSES:
        raise ValueError(f"image status must be one of: "
                         f"{', '.join(IMAGE_STATUSES)}; got {status!r}")
    verse_id = raw.get("verse_id", raw.get("target"))
    verse_id = _clean_text(verse_id, "verse_id", 80) if verse_id else ""
    image_id = raw.get("id")
    image_id = (_clean_text(image_id, "image id", 80) if image_id
                else ("cover" if kind == "cover"
                      else verse_id or f"image-{index + 1}"))
    image = {
        "id": image_id,
        "path": path,
        "caption": _clean_text(raw.get("caption", ""), "caption", 500),
        "kind": kind,
        "verse_id": verse_id,
        "status": status,
        "approved": status == "approved",
        "needs_regeneration": status == "regenerate",
        "prompt": _clean_text(raw.get("prompt", ""), "prompt", 2000),
        "previous_path": (_image_path(raw["previous_path"],
                                      "previous_path")
                          if raw.get("previous_path") else ""),
    }
    return image


def _normalise_images(images):
    if images is None:
        images = []
    if isinstance(images, dict):  # a gallery dict from image_gallery()
        images = images.get("images", [])
    if not isinstance(images, (list, tuple)):
        raise ValueError(f"images must be a list, got {images!r}")
    normalised = [_normalise_image(raw, index)
                  for index, raw in enumerate(images)]
    seen = set()
    for image in normalised:
        if image["id"] in seen:
            raise ValueError(f"Duplicate image id: {image['id']!r}")
        seen.add(image["id"])
    return normalised


def image_gallery(images=None):
    """Normalised gallery editor model with review counts."""
    normalised = _normalise_images(images)
    counts = {status: 0 for status in IMAGE_STATUSES}
    for image in normalised:
        counts[image["status"]] += 1
    counts["total"] = len(normalised)
    return {
        "images": normalised,
        "counts": counts,
        "all_approved": bool(normalised)
        and counts["approved"] == len(normalised),
        "needs_attention": counts["pending"] + counts["rejected"]
        + counts["regenerate"],
    }


def _transition(images, image_id, update):
    normalised = _normalise_images(images)
    wanted = _clean_text(image_id, "image id", 80)
    if not wanted:
        raise ValueError("image id cannot be blank")
    found = False
    result = []
    for image in normalised:
        image = dict(image)
        if image["id"] == wanted:
            found = True
            update(image)
            image["approved"] = image["status"] == "approved"
            image["needs_regeneration"] = image["status"] == "regenerate"
        result.append(image)
    if not found:
        raise ValueError(f"No image with id {wanted!r} in the gallery")
    return result


def approve_image(images, image_id):
    """New list with one image approved (also cancels a queued
    regeneration for it).  The input list is not mutated."""
    return _transition(images, image_id,
                       lambda image: image.update(status="approved"))


def reject_image(images, image_id):
    """New list with one image rejected.  Input is not mutated."""
    return _transition(images, image_id,
                       lambda image: image.update(status="rejected"))


def mark_regenerate(images, image_id, prompt=None):
    """New list with one image queued for regeneration, optionally with
    a replacement prompt.  Input is not mutated."""
    def update(image):
        image["status"] = "regenerate"
        if prompt is not None:
            image["prompt"] = _clean_text(prompt, "prompt", 2000)
    return _transition(images, image_id, update)


def replace_image(images, image_id, new_path, caption=None):
    """New list with one image's file replaced by an uploaded one.

    The replacement goes back to ``pending`` for review and the old
    path is kept in ``previous_path``.  Input is not mutated.
    """
    replacement = _image_path(new_path, "replacement image path")

    def update(image):
        image["previous_path"] = image["path"]
        image["path"] = replacement
        image["status"] = "pending"
        if caption is not None:
            image["caption"] = _clean_text(caption, "caption", 500)
    return _transition(images, image_id, update)


# ---------------------------------------------------------------------------
# Mapping onto the existing Config
# ---------------------------------------------------------------------------
def design_to_config_overrides(design=None):
    """Only existing ``Config`` field names, with design values.

    Blank cover title/subtitle and a blank/generated introduction do
    not override: clearing ``Config.title``/``introduction`` would
    change pipeline behaviour (auto title / generated introduction),
    and there is no Config switch to disable the introduction -- that
    toggle lives in the persisted ``book_design`` until the pipeline
    honours it.
    """
    validated = validate_design(design)
    overrides = {
        "telugu_font": validated["fonts"]["telugu"],
        "devanagari_font": validated["fonts"]["devanagari"],
        "include_glossary":
            validated["front_back_matter"]["glossary"]["enabled"],
    }
    if validated["cover"]["title"]:
        overrides["title"] = validated["cover"]["title"]
    if validated["cover"]["subtitle"]:
        overrides["subtitle"] = validated["cover"]["subtitle"]
    introduction = validated["front_back_matter"]["introduction"]
    if introduction["enabled"] and introduction["text"]:
        overrides["introduction"] = introduction["text"]
    return overrides


def apply_design_to_config(design=None, config=None):
    """Plain-dict mapping of a design onto existing config fields.

    ``config`` may be ``None``, a job-options dict, or a ``Config``
    object (read via attributes, never mutated).  Returns a new dict:
    the config's values where known, design overrides on top, and the
    full validated design under ``"book_design"`` for persistence
    (author, colours, margins, TOC and matter toggles have no Config
    field yet -- do not pass ``book_design`` to ``Config(...)``).
    """
    validated = validate_design(design)
    result = {}
    if isinstance(config, dict):
        result = copy.deepcopy(config)
    elif config is not None:
        for key in ("title", "subtitle", "introduction",
                    "include_glossary", "telugu_font", "devanagari_font"):
            if hasattr(config, key):
                result[key] = copy.deepcopy(getattr(config, key))
    result.update(design_to_config_overrides(validated))
    result["book_design"] = validated
    return result
