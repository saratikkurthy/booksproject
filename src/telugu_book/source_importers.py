"""Import EPUB/DOCX/TXT/Markdown/HTML book sources using only the stdlib.

``parse_source_import(filename, data)`` normalizes every format to::

    {"title": str, "author": str,
     "chapters": [{"title": str, "paragraphs": [str, ...]}, ...],
     "text": str, "source_type": "epub"|"docx"|"txt"|"md"|"html",
     "warnings": [str, ...]}

Headings of level 1-2 start chapters; deeper headings are kept as
paragraphs so sub-sections do not explode into chapters.  A leading
level-1 heading followed by further chapter headings is treated as the
book title rather than a chapter.  Scripts/styles are stripped, and
unsupported, corrupt, empty or oversized input raises ``ValueError``.
Everything is parsed in memory; nothing is extracted to disk, so zip
entry names are only ever used as lookup keys.
"""
from __future__ import annotations

import io
import posixpath
import re
import unicodedata
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

__all__ = ["SUPPORTED_EXTENSIONS", "parse_source_import", "import_summary",
           "MAX_INPUT_BYTES", "MAX_ZIP_ENTRIES", "MAX_UNCOMPRESSED_BYTES",
           "MAX_ENTRY_BYTES"]

SUPPORTED_EXTENSIONS = (".epub", ".docx", ".txt", ".md", ".markdown",
                        ".html", ".htm")
_SOURCE_TYPES = {".epub": "epub", ".docx": "docx", ".txt": "txt",
                 ".md": "md", ".markdown": "md",
                 ".html": "html", ".htm": "html"}

MAX_INPUT_BYTES = 64 * 1024 * 1024          # uploaded file
MAX_ZIP_ENTRIES = 2000
MAX_UNCOMPRESSED_BYTES = 128 * 1024 * 1024  # sum of zip entries
MAX_ENTRY_BYTES = 32 * 1024 * 1024          # single zip entry / XML doc


# ---------------------------------------------------------------- helpers
def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


def _paragraphs_from_block(text: str) -> list[str]:
    """Split a block on blank lines; wrapped lines join with a space."""
    out = []
    for chunk in re.split(r"\n\s*\n", (text or "").replace("\r\n", "\n")
                          .replace("\r", "\n")):
        cleaned = _clean(chunk)
        if cleaned:
            out.append(cleaned)
    return out


def _decode(data: bytes, warnings: list[str], label: str) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if b"\x00" in data[:4096]:  # likely BOM-less UTF-16
        for encoding in ("utf-16-le", "utf-16-be"):
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError:
                continue
            if "\x00" not in text:
                warnings.append(f"{label}: decoded as {encoding}")
                return text
    warnings.append(f"{label}: not valid UTF-8; decoded with replacement")
    return data.decode("utf-8", errors="replace")


def _filename_title(filename: str) -> str:
    stem = Path(filename.replace("\\", "/")).stem
    return _clean(re.sub(r"[_-]+", " ", stem)) or "Untitled"


class _BookBuilder:
    """Collect (kind, level, text) blocks into chapters.

    ``hint`` names the chapter for content arriving before any heading
    (e.g. an EPUB spine document whose <title> is its chapter title).
    """

    def __init__(self) -> None:
        self.chapters: list[dict] = []
        self._pending_hint = ""
        self._hint_armed = False
        self._last_from_hint = False

    def _current(self) -> dict:
        if not self.chapters:
            self.chapters.append({"title": self._pending_hint,
                                  "paragraphs": []})
            self._last_from_hint = bool(self._pending_hint)
        return self.chapters[-1]

    def start_document(self, hint: str = "") -> None:
        self._pending_hint = _clean(hint)
        self._hint_armed = True

    def heading(self, level: int, text: str) -> None:
        text = _clean(text)
        if not text:
            return
        self._hint_armed = False
        if level <= 2:
            # Reuse an empty untitled/hint-named chapter, no stub left.
            if (self.chapters and not self.chapters[-1]["paragraphs"]
                    and (not self.chapters[-1]["title"]
                         or self._last_from_hint)):
                self.chapters[-1]["title"] = text
            else:
                self.chapters.append({"title": text, "paragraphs": []})
            self._last_from_hint = False
        else:
            self._current()["paragraphs"].append(text)

    def paragraph(self, text: str) -> None:
        for para in _paragraphs_from_block(text):
            if self._hint_armed:
                self._hint_armed = False
                # New spine document: start its chapter unless we are
                # still in an empty chapter that can simply be named.
                if self.chapters and self.chapters[-1]["paragraphs"]:
                    self.chapters.append({"title": self._pending_hint,
                                          "paragraphs": []})
                    self._last_from_hint = bool(self._pending_hint)
                elif self.chapters and not self.chapters[-1]["title"]:
                    self.chapters[-1]["title"] = self._pending_hint
                    self._last_from_hint = bool(self._pending_hint)
            self._current()["paragraphs"].append(para)


def _assemble(blocks, *, title: str, author: str, source_type: str,
              warnings: list[str], filename: str) -> dict:
    """blocks: list of ("heading", level, text) / ("para", 0, text) /
    ("document", 0, hint)."""
    # A leading H1 followed by more chapter headings is the book title.
    meaningful = [b for b in blocks if b[0] != "document"]
    if meaningful and meaningful[0][0] == "heading" and meaningful[0][1] == 1:
        later = [b for b in meaningful[1:]
                 if b[0] == "heading" and b[1] <= 2]
        # Only drop it when it is (or supplies) the book title; an EPUB
        # whose first spine document opens with its chapter heading and
        # whose metadata title differs must keep that heading.
        if later and (not title or _clean(meaningful[0][2]).casefold()
                      == _clean(title).casefold()):
            title = title or _clean(meaningful[0][2])
            blocks = list(blocks)
            blocks.remove(meaningful[0])

    builder = _BookBuilder()
    for kind, level, text in blocks:
        if kind == "document":
            builder.start_document(text)
        elif kind == "heading":
            builder.heading(level, text)
        else:
            builder.paragraph(text)

    chapters = [c for c in builder.chapters if c["paragraphs"]]
    dropped = len(builder.chapters) - len(chapters)
    if dropped:
        warnings.append(f"dropped {dropped} heading(s) with no text")
    if not chapters:
        raise ValueError("no readable text found in file")
    title = _clean(title) or _filename_title(filename)
    for index, chapter in enumerate(chapters):
        if not chapter["title"]:
            chapter["title"] = ("Introduction" if index == 0
                                and len(chapters) > 1 else title
                                if len(chapters) == 1
                                else f"Chapter {index + 1}")
    if len(chapters) == 1 and not any(b[0] == "heading" for b in blocks):
        warnings.append("no chapter headings found; imported as one chapter")
    text = "\n\n".join(
        "\n\n".join([c["title"], *c["paragraphs"]]) for c in chapters)
    return {"title": title, "author": _clean(author), "chapters": chapters,
            "text": text, "source_type": source_type, "warnings": warnings}


# ------------------------------------------------------------------- zip
def _open_zip(data: bytes, label: str) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError(f"corrupt {label} file: not a valid zip archive") \
            from exc
    if len(infos) > MAX_ZIP_ENTRIES:
        raise ValueError(f"{label} has too many entries "
                         f"({len(infos)} > {MAX_ZIP_ENTRIES})")
    total = 0
    for info in infos:
        if info.flag_bits & 0x1:
            raise ValueError(f"{label} contains encrypted entries")
        if info.file_size > MAX_ENTRY_BYTES:
            raise ValueError(f"{label} entry {info.filename!r} is too large")
        total += info.file_size
        if total > MAX_UNCOMPRESSED_BYTES:
            raise ValueError(f"{label} expands to too much data")
    return archive


def _read_entry(archive: zipfile.ZipFile, name: str, label: str) -> bytes:
    try:
        with archive.open(name) as handle:
            data = handle.read(MAX_ENTRY_BYTES + 1)
    except (KeyError, zipfile.BadZipFile, OSError, EOFError,
            RuntimeError) as exc:
        raise ValueError(f"corrupt {label} file: cannot read {name!r}") \
            from exc
    if len(data) > MAX_ENTRY_BYTES:
        raise ValueError(f"{label} entry {name!r} is too large")
    return data


def _parse_xml(data: bytes, label: str):
    if len(data) > MAX_ENTRY_BYTES:
        raise ValueError(f"{label} XML is too large")
    if b"<!ENTITY" in data.upper():
        raise ValueError(f"{label} XML with entities is not accepted")
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise ValueError(f"corrupt {label} file: invalid XML ({exc})") \
            from exc


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1]


def _children(elem, name: str):
    return [c for c in elem if _local(c.tag) == name]


def _first(elem, name: str):
    for child in elem.iter():
        if _local(child.tag) == name:
            return child
    return None


# ------------------------------------------------------------------ HTML
_SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "object",
              "embed", "form", "button", "select", "textarea", "nav"}
_BLOCK_TAGS = {"p", "div", "section", "article", "main", "li", "ul", "ol",
               "blockquote", "pre", "table", "tr", "figure", "figcaption",
               "header", "footer", "aside", "address", "details",
               "summary", "dl", "dt", "dd", "hgroup"}
_HEADING_TAGS = {f"h{i}": i for i in range(1, 7)}


class _HTMLBlocks(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple] = []
        self.title = ""
        self.author = ""
        self._buffer: list[str] = []
        self._skip_depth = 0
        self._in_head = False
        self._in_title = False
        self._title_parts: list[str] = []
        self._heading_level = 0
        self._list_item = False

    def _flush(self) -> None:
        text = "".join(self._buffer)
        self._buffer = []
        if not _clean(text):
            return
        if self._heading_level:
            self.blocks.append(("heading", self._heading_level, text))
        else:
            prefix = "• " if self._list_item else ""
            for para in _paragraphs_from_block(text):
                self.blocks.append(("para", 0, prefix + para))
        self._list_item = False

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "head":
            self._in_head = True
        elif tag == "title":
            self._in_title = True
        elif tag == "meta":
            name = (attr.get("name") or attr.get("property") or "").lower()
            content = attr.get("content") or ""
            if name in ("author", "book:author") and content:
                self.author = self.author or content
            elif name == "og:title" and content:
                self.title = self.title or content
        elif tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth or self._in_head:
            pass
        elif tag in _HEADING_TAGS:
            self._flush()
            self._heading_level = _HEADING_TAGS[tag]
        elif tag == "br":
            self._buffer.append("\n")
        elif tag == "hr":
            self._flush()
        elif tag == "li":
            self._flush()
            self._list_item = True
        elif tag in _BLOCK_TAGS or tag in ("td", "th"):
            self._flush()

    def handle_endtag(self, tag):
        if tag == "head":
            self._in_head = False
        elif tag == "title":
            self._in_title = False
            self.title = self.title or _clean("".join(self._title_parts))
        elif tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif self._skip_depth or self._in_head:
            pass
        elif tag in _HEADING_TAGS:
            self._flush()
            self._heading_level = 0
        elif tag in _BLOCK_TAGS or tag in ("li", "td", "th", "body", "html"):
            self._flush()

    def handle_data(self, data):
        if self._in_title:
            self._title_parts.append(data)
        elif not self._skip_depth and not self._in_head:
            self._buffer.append(data)

    def finish(self):
        self._flush()
        return self.blocks


def _parse_html_text(text: str) -> _HTMLBlocks:
    parser = _HTMLBlocks()
    parser.feed(text)
    parser.close()
    parser.finish()
    return parser


def _parse_html(filename: str, data: bytes) -> dict:
    warnings: list[str] = []
    parsed = _parse_html_text(_decode(data, warnings, "HTML"))
    return _assemble(parsed.blocks, title=parsed.title,
                     author=parsed.author, source_type="html",
                     warnings=warnings, filename=filename)


# ------------------------------------------------------------------ EPUB
def _epub_opf_path(archive, names: set[str]) -> str:
    if "META-INF/container.xml" in names:
        root = _parse_xml(_read_entry(archive, "META-INF/container.xml",
                                      "EPUB"), "EPUB container")
        for elem in root.iter():
            if _local(elem.tag) == "rootfile" and elem.get("full-path"):
                path = posixpath.normpath(unquote(elem.get("full-path")))
                if path in names:
                    return path
    opfs = sorted(n for n in names if n.lower().endswith(".opf"))
    if opfs:
        return opfs[0]
    raise ValueError("corrupt EPUB file: no package document (.opf) found")


def _parse_epub(filename: str, data: bytes) -> dict:
    warnings: list[str] = []
    archive = _open_zip(data, "EPUB")
    names = {info.filename for info in archive.infolist()
             if not info.is_dir()}
    opf_path = _epub_opf_path(archive, names)
    root = _parse_xml(_read_entry(archive, opf_path, "EPUB"), "EPUB package")

    title = author = ""
    metadata = _first(root, "metadata")
    if metadata is not None:
        for elem in metadata.iter():
            name, value = _local(elem.tag), _clean("".join(elem.itertext()))
            if name == "title" and value and not title:
                title = value
            elif name == "creator" and value and not author:
                author = value

    manifest = {}
    manifest_elem = _first(root, "manifest")
    if manifest_elem is not None:
        for item in _children(manifest_elem, "item"):
            if item.get("id") and item.get("href"):
                manifest[item.get("id")] = item
    spine = _first(root, "spine")
    if spine is None or not _children(spine, "itemref"):
        raise ValueError("corrupt EPUB file: empty spine")

    base = posixpath.dirname(opf_path)
    blocks: list[tuple] = []
    for ref in _children(spine, "itemref"):
        item = manifest.get(ref.get("idref") or "")
        if item is None:
            warnings.append("skipped spine entry missing from manifest")
            continue
        if (ref.get("linear") or "").lower() == "no":
            continue
        href = unquote((item.get("href") or "").split("#")[0])
        media = (item.get("media-type") or "").lower()
        if media and "html" not in media and "xml" not in media:
            continue
        path = posixpath.normpath(posixpath.join(base, href)) if base \
            else posixpath.normpath(href)
        if path not in names:  # case/encoding mismatch fallback
            match = [n for n in names if n.lower() == path.lower()]
            if not match:
                warnings.append(f"skipped missing EPUB document {href!r}")
                continue
            path = match[0]
        raw = _read_entry(archive, path, "EPUB")
        parsed = _parse_html_text(_decode(raw, warnings, path))
        hint = parsed.title or _filename_title(path)
        if hint.lower() in ("cover", "titlepage", "title page", "nav",
                            "toc", "contents"):
            hint = ""
        blocks.append(("document", 0, hint))
        blocks.extend(parsed.blocks)
    if not any(b[0] in ("para", "heading") for b in blocks):
        raise ValueError("corrupt EPUB file: spine contains no readable text")
    return _assemble(blocks, title=title, author=author, source_type="epub",
                     warnings=warnings, filename=filename)


# ------------------------------------------------------------------ DOCX
def _docx_paragraph_text(elem) -> str:
    parts = []
    for node in elem.iter():
        name = _local(node.tag)
        if name == "t":
            parts.append(node.text or "")
        elif name in ("tab",):
            parts.append(" ")
        elif name in ("br", "cr"):
            parts.append("\n")
    return "".join(parts)


def _docx_style(elem) -> str:
    props = next((c for c in elem if _local(c.tag) == "pPr"), None)
    if props is None:
        return ""
    for child in props:
        if _local(child.tag) == "pStyle":
            for key, value in child.attrib.items():
                if _local(key) == "val":
                    return value
    return ""


def _docx_is_list(elem) -> bool:
    props = next((c for c in elem if _local(c.tag) == "pPr"), None)
    return props is not None and any(
        _local(c.tag) == "numPr" for c in props)


def _parse_docx(filename: str, data: bytes) -> dict:
    warnings: list[str] = []
    archive = _open_zip(data, "DOCX")
    names = {info.filename for info in archive.infolist()
             if not info.is_dir()}
    if "word/document.xml" not in names:
        raise ValueError("corrupt DOCX file: word/document.xml missing")
    title = author = ""
    if "docProps/core.xml" in names:
        try:
            core = _parse_xml(_read_entry(archive, "docProps/core.xml",
                                          "DOCX"), "DOCX core properties")
            for elem in core.iter():
                name = _local(elem.tag)
                value = _clean("".join(elem.itertext()))
                if name == "title" and value:
                    title = value
                elif name in ("creator", "lastModifiedBy") and value \
                        and not author:
                    author = value
        except ValueError:
            warnings.append("ignored unreadable DOCX core properties")
    root = _parse_xml(_read_entry(archive, "word/document.xml", "DOCX"),
                      "DOCX document")
    body = _first(root, "body")
    if body is None:
        raise ValueError("corrupt DOCX file: no document body")
    blocks: list[tuple] = []
    for elem in body.iter():
        if _local(elem.tag) != "p":
            continue
        text = _docx_paragraph_text(elem)
        if not _clean(text):
            continue
        style = _docx_style(elem).lower().replace(" ", "").replace("_", "")
        heading = re.fullmatch(r"heading([1-6])", style)
        if style == "title":
            blocks.append(("heading", 1, text))
        elif heading:
            blocks.append(("heading", int(heading.group(1)), text))
        elif style in ("subtitle", "author"):
            if style == "author" and not author:
                author = _clean(text)
            else:
                blocks.append(("para", 0, text))
        else:
            prefix = "• " if _docx_is_list(elem) else ""
            blocks.append(("para", 0, prefix + text))
    return _assemble(blocks, title=title, author=author, source_type="docx",
                     warnings=warnings, filename=filename)


# -------------------------------------------------------------- TXT / MD
_CHAPTER_RE = re.compile(
    r"^(?:chapter|part|book|section|adhyaya|adhyāya|अध्याय|అధ్యాయం)"
    r"\s+(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|eleven|twelve)\b.*$", re.IGNORECASE)


def _parse_txt(filename: str, data: bytes) -> dict:
    warnings: list[str] = []
    text = _decode(data, warnings, "text file").replace("\r\n", "\n") \
        .replace("\r", "\n")
    lines = text.split("\n")
    title = author = ""
    blocks: list[tuple] = []
    index = 0
    # "Title\nby Author" header, only when clearly present at the top.
    head = [ln.strip() for ln in lines[:6] if ln.strip()]
    if len(head) >= 2 and re.match(r"^by\s+\S", head[1], re.IGNORECASE) \
            and len(head[0]) <= 120:
        title, author = head[0], re.sub(r"^by\s+", "", head[1],
                                        flags=re.IGNORECASE)
        seen = 0
        while index < len(lines) and seen < 2:
            if lines[index].strip():
                seen += 1
            index += 1
    paragraph: list[str] = []

    def flush():
        if paragraph:
            blocks.append(("para", 0, " ".join(paragraph)))
            paragraph.clear()

    while index < len(lines):
        line = lines[index].strip()
        following = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if line and re.fullmatch(r"={3,}", following) and len(line) <= 120:
            flush()
            blocks.append(("heading", 1, line))
            index += 2
            continue
        if line and _CHAPTER_RE.match(line) and len(line) <= 120:
            flush()
            blocks.append(("heading", 1, line))
        elif not line:
            flush()
        else:
            paragraph.append(line)
        index += 1
    flush()
    return _assemble(blocks, title=title, author=author, source_type="txt",
                     warnings=warnings, filename=filename)


def _md_inline(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)       # image alt
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)        # link text
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)                        # inline HTML
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(\*|_)(.+?)\1", r"\2", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    return text


def _parse_md(filename: str, data: bytes) -> dict:
    warnings: list[str] = []
    text = _decode(data, warnings, "Markdown file").replace("\r\n", "\n") \
        .replace("\r", "\n")
    title = author = ""
    lines = text.split("\n")
    if lines and lines[0].strip() == "---":  # YAML front matter
        end = next((i for i in range(1, min(len(lines), 100))
                    if lines[i].strip() in ("---", "...")), None)
        if end is not None:
            for line in lines[1:end]:
                match = re.match(r"\s*(title|author)\s*:\s*(.+?)\s*$",
                                 line, re.IGNORECASE)
                if match:
                    value = match.group(2).strip("\"'")
                    if match.group(1).lower() == "title":
                        title = value
                    else:
                        author = value
            lines = lines[end + 1:]
    blocks: list[tuple] = []
    paragraph: list[str] = []
    in_fence = False
    in_script = False

    def flush():
        if paragraph:
            blocks.append(("para", 0, _md_inline(" ".join(paragraph))))
            paragraph.clear()

    index = 0
    while index < len(lines):
        raw, line = lines[index], lines[index].strip()
        index += 1
        if re.match(r"^(```|~~~)", line):
            flush()
            in_fence = not in_fence
            continue
        if in_fence:
            if line:
                blocks.append(("para", 0, line))
            continue
        if re.search(r"<(script|style)\b", line, re.IGNORECASE):
            in_script = True
        if in_script:
            if re.search(r"</(script|style)>", line, re.IGNORECASE):
                in_script = False
            continue
        if not line:
            flush()
            continue
        heading = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        following = lines[index].strip() if index < len(lines) else ""
        if heading:
            flush()
            blocks.append(("heading", len(heading.group(1)),
                           _md_inline(heading.group(2))))
        elif re.fullmatch(r"(={3,}|-{3,})", following) and len(line) <= 120 \
                and not re.match(r"^[-*+]\s", line):
            flush()
            blocks.append(("heading", 1 if following.startswith("=") else 2,
                           _md_inline(line)))
            index += 1
        elif re.fullmatch(r"([-*_]\s*){3,}", line):
            flush()  # horizontal rule
        elif re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", line) and "-" in line:
            flush()  # table separator row
        elif line.startswith("|") and line.endswith("|"):
            flush()
            cells = [_md_inline(c.strip())
                     for c in line.strip("|").split("|")]
            blocks.append(("para", 0, " | ".join(c for c in cells if c)))
        else:
            item = re.match(r"^(?:[-*+]|\d+[.)])\s+(.*)$", line)
            quote = re.match(r"^>\s?(.*)$", line)
            if item:
                flush()
                marker = re.match(r"^(\d+)[.)]", line)
                prefix = f"{marker.group(1)}. " if marker else "• "
                blocks.append(("para", 0, prefix + _md_inline(item.group(1))))
            elif quote:
                if quote.group(1).strip():
                    paragraph.append(quote.group(1).strip())
            else:
                paragraph.append(line)
    flush()
    return _assemble(blocks, title=title, author=author, source_type="md",
                     warnings=warnings, filename=filename)


# -------------------------------------------------------------------- API
_PARSERS = {"epub": _parse_epub, "docx": _parse_docx, "txt": _parse_txt,
            "md": _parse_md, "html": _parse_html}


def parse_source_import(filename: str, data: bytes) -> dict:
    """Parse an uploaded book source into the normalized dict (module
    docstring).  Raises ``ValueError`` for unsupported, corrupt, empty
    or oversized input."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("a filename is required to detect the file type")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("file data must be bytes")
    data = bytes(data)
    if not data:
        raise ValueError("file is empty")
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError(f"file is too large "
                         f"({len(data)} > {MAX_INPUT_BYTES} bytes)")
    extension = Path(filename.replace("\\", "/")).suffix.lower()
    source_type = _SOURCE_TYPES.get(extension)
    if source_type is None:
        raise ValueError(
            f"unsupported file type {extension or '(none)'}; supported: "
            + ", ".join(SUPPORTED_EXTENSIONS))
    return _PARSERS[source_type](filename, data)


def import_summary(parsed: dict) -> dict:
    """Small JSON-friendly summary of a ``parse_source_import`` result."""
    if not isinstance(parsed, dict) or not isinstance(
            parsed.get("chapters"), list):
        raise ValueError("expected a parsed source-import dict")
    chapters = parsed["chapters"]
    paragraphs = [p for c in chapters if isinstance(c, dict)
                  for p in c.get("paragraphs", []) if isinstance(p, str)]
    text = parsed.get("text") or "\n\n".join(paragraphs)
    return {
        "title": parsed.get("title", ""),
        "author": parsed.get("author", ""),
        "source_type": parsed.get("source_type", ""),
        "chapter_count": len(chapters),
        "paragraph_count": len(paragraphs),
        "character_count": len(text),
        "word_count": len(text.split()),
        "warnings": list(parsed.get("warnings") or []),
    }
