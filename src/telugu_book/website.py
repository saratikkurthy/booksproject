"""Website URL source: fetch a public page and extract readable text.

Stdlib only. The fetch is deliberately conservative because the URL is
user-pasted: http/https only, no credentials in the URL, every host
(including each redirect target) must resolve only to public addresses,
redirects are followed manually (bounded), and the body is size-capped
with a timeout. Extraction uses html.parser: title/headings/paragraphs/
list items/blockquotes are kept in order; navigation, scripts, styles,
footers, forms and other chrome are dropped.

The extracted blocks feed the existing pipeline: headings become
chapters and paragraphs become prose units (Hindi/English), or the
paragraph text is segmented into verses when Sanskrit mode is selected.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

from .models import Chapter, Verse
from .transliteration import devanagari_to_telugu

MAX_WEBSITE_BYTES = 5 * 1024 * 1024
WEBSITE_TIMEOUT = 30
MAX_REDIRECTS = 5
_USER_AGENT = "telugu-book-local/0.1 (local book builder)"


# --------------------------------------------------------------------------
# SSRF-guarded fetch
# --------------------------------------------------------------------------

def assert_public_url(url: str) -> str:
    """Validate a user-pasted URL; return it stripped or raise ValueError."""
    url = (url or "").strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must start with http:// or https://")
    if parsed.username or parsed.password:
        raise ValueError("Refusing a URL with embedded credentials")
    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(".local"):
        raise ValueError("Refusing to fetch a local address")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        addresses = [literal]
    else:
        try:
            infos = socket.getaddrinfo(host, parsed.port or None)
        except socket.gaierror as exc:
            raise ValueError(f"Cannot resolve host {host}: {exc}") from exc
        addresses = []
        for info in infos:
            try:
                addresses.append(ipaddress.ip_address(info[4][0]))
            except ValueError:
                continue
    if not addresses:
        raise ValueError(f"Cannot resolve host {host}")
    for ip in addresses:
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            raise ValueError(
                "Refusing to fetch a private/local address")
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # surface the 3xx so each hop is re-validated


def _default_opener():
    return urllib.request.build_opener(_NoRedirect).open


def fetch_website(url: str, opener=None, timeout: int = WEBSITE_TIMEOUT,
                  max_bytes: int = MAX_WEBSITE_BYTES,
                  max_redirects: int = MAX_REDIRECTS) -> dict:
    """Fetch a public web page; return {url, final_url, html, content_type}.

    Redirects are followed manually and every hop passes the SSRF guard
    before any request to it is made. ``opener`` is injectable for tests
    (callable(request, timeout=...) -> response with .status/.headers/
    .read(n)/.geturl(), usable as a context manager).
    """
    current = assert_public_url(url)
    open_fn = opener or _default_opener()
    for _hop in range(max_redirects + 1):
        request = urllib.request.Request(
            current, headers={"User-Agent": _USER_AGENT,
                              "Accept": "text/html,application/xhtml+xml,"
                                        "text/plain;q=0.8"})
        try:
            response = open_fn(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            # With redirects disabled, urllib raises for 3xx instead of
            # returning the response; the error object is the response.
            if exc.code not in {301, 302, 303, 307, 308}:
                raise ValueError(
                    f"Website returned HTTP {exc.code} for {current}") from exc
            response = exc
        with response:
            status = int(getattr(response, "status", 200) or 200)
            headers = response.headers
            if status in {301, 302, 303, 307, 308}:
                location = headers.get("Location") if headers else None
                if not location:
                    raise ValueError(
                        f"Website redirect (HTTP {status}) had no target")
                current = assert_public_url(
                    urllib.parse.urljoin(current, location))
                continue
            if status != 200:
                raise ValueError(
                    f"Website returned HTTP {status} for {current}")
            content_type = (headers.get("Content-Type", "")
                            if headers else "").lower()
            if content_type and not any(kind in content_type for kind in (
                    "text/html", "application/xhtml", "text/plain")):
                raise ValueError(
                    f"URL is not a web page (Content-Type: "
                    f"{content_type.split(';')[0]}). Use PDF URL for PDFs.")
            declared = headers.get("Content-Length") if headers else None
            if declared and str(declared).isdigit() \
                    and int(declared) > max_bytes:
                raise ValueError(
                    f"Web page is larger than the "
                    f"{max_bytes // (1024 * 1024)} MB safety limit")
            chunks, total = [], 0
            while True:
                chunk = response.read(1024 * 64)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(
                        f"Web page is larger than the "
                        f"{max_bytes // (1024 * 1024)} MB safety limit")
                chunks.append(chunk)
            body = b"".join(chunks)
        break
    else:
        raise ValueError("Too many redirects fetching the website")
    charset = "utf-8"
    match = re.search(r"charset=([\w.-]+)", content_type)
    if match:
        charset = match.group(1)
    try:
        html = body.decode(charset)
    except (LookupError, UnicodeDecodeError):
        html = body.decode("utf-8", errors="replace")
    if "text/plain" in content_type and "<" not in html[:200]:
        html = "<html><body>" + "".join(
            f"<p>{_escape(paragraph)}</p>"
            for paragraph in re.split(r"\n\s*\n", html) if paragraph.strip()
        ) + "</body></html>"
    return {"url": url.strip(), "final_url": current, "html": html,
            "content_type": content_type, "bytes": len(body)}


def _escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


# --------------------------------------------------------------------------
# Readable-text extraction (html.parser)
# --------------------------------------------------------------------------

_SKIP_TAGS = {
    "script", "style", "noscript", "nav", "footer", "header", "aside",
    "form", "button", "select", "textarea", "input", "svg", "iframe",
    "object", "embed", "canvas", "video", "audio", "figure", "figcaption",
    "table", "menu",
}
# Chrome by class/id/role hints (menus, cookie banners, sidebars...).
_CHROME_RE = re.compile(
    r"(nav|menu|sidebar|footer|header|cookie|banner|popup|modal|"
    r"breadcrumb|pagination|social|share|newsletter|advert|promo|"
    r"toolbar|skip-link|related|comment)", re.IGNORECASE)
_BLOCK_TAGS = {
    "p": "paragraph", "li": "list", "blockquote": "paragraph",
    "pre": "paragraph", "dd": "paragraph", "dt": "paragraph",
    "h1": "heading", "h2": "heading", "h3": "heading",
    "h4": "heading", "h5": "heading", "h6": "heading",
}
_VOID_TAGS = {"br", "img", "hr", "meta", "link", "input", "source", "wbr"}


class _ReadableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.blocks: list[dict] = []
        self._skip_depth = 0
        self._in_title = False
        self._current: dict | None = None
        self._text: list[str] = []
        # Prefer <main>/<article> content when the page marks it up:
        # blocks are tagged so chrome outside can be dropped afterwards.
        self._main_depth = 0
        self._saw_main = False

    def _is_chrome(self, tag: str, attrs: dict) -> bool:
        if tag in _SKIP_TAGS:
            return True
        if attrs.get("aria-hidden") == "true" or "hidden" in attrs:
            return True
        role = (attrs.get("role") or "").lower()
        if role in {"navigation", "banner", "contentinfo", "complementary",
                    "search", "menubar", "menu"}:
            return True
        hint = f"{attrs.get('class', '')} {attrs.get('id', '')}"
        return bool(_CHROME_RE.search(hint)) and tag not in {
            "main", "article", "body", "html"}

    def handle_starttag(self, tag, attrs_list):
        attrs = dict(attrs_list)
        if tag in {"main", "article"} and not self._skip_depth:
            self._main_depth += 1
            self._saw_main = True
        if tag == "title":
            self._in_title = True
            return
        if self._skip_depth:
            if tag not in _VOID_TAGS:
                self._skip_depth += 1
            return
        if self._is_chrome(tag, attrs):
            if tag not in _VOID_TAGS:
                self._skip_depth = 1
            return
        if tag == "br":
            self._text.append("\n")
            return
        if tag in _BLOCK_TAGS:
            self._flush()
            self._current = {
                "kind": _BLOCK_TAGS[tag],
                "level": int(tag[1]) if tag.startswith("h") else 0,
                "in_main": self._main_depth > 0,
            }
            self._text = []

    def handle_endtag(self, tag):
        if tag in {"main", "article"} and self._main_depth:
            self._flush()
            self._main_depth -= 1
            return
        if tag == "title":
            self._in_title = False
            return
        if self._skip_depth:
            if tag not in _VOID_TAGS:
                self._skip_depth -= 1
            return
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip_depth:
            return
        if self._current is not None:
            self._text.append(data)
        elif data.strip() and self._main_depth:
            # Loose text directly inside <main>/<article> (no <p> wrapper).
            self._current = {"kind": "paragraph", "level": 0,
                             "in_main": True}
            self._text = [data]

    def _flush(self):
        if self._current is None:
            return
        text = re.sub(r"[ \t\r\f\v]+", " ",
                      "".join(self._text)).strip()
        text = re.sub(r"\n\s*\n+", "\n", text)
        text = "\n".join(line.strip() for line in text.splitlines()
                         if line.strip())
        if text:
            self.blocks.append({**self._current, "text": text})
        self._current = None
        self._text = []

    def close(self):
        super().close()
        self._flush()


def extract_readable(html: str, url: str = "") -> dict:
    """Extract {title, blocks:[{kind, level, text}], text} from HTML."""
    parser = _ReadableParser()
    parser.feed(html or "")
    parser.close()
    title = re.sub(r"\s+", " ", parser.title).strip()
    blocks = parser.blocks
    if parser._saw_main and any(b["in_main"] for b in blocks):
        blocks = [b for b in blocks if b["in_main"]]
    cleaned: list[dict] = []
    seen: set[str] = set()
    for block in blocks:
        text = block["text"].strip()
        if not text:
            continue
        if block["kind"] == "heading":
            if title and text.lower() == title.lower() and not cleaned:
                continue  # page title repeated as first heading
            cleaned.append({"kind": "heading",
                            "level": block["level"] or 2, "text": text})
            continue
        # Drop tiny link-list scraps and exact duplicate paragraphs
        # (repeated cards/teasers are chrome, not book content).
        if len(text) < 3 or text in seen:
            continue
        seen.add(text)
        cleaned.append({"kind": "paragraph", "level": 0, "text": text})
    if not title:
        first_heading = next(
            (b["text"] for b in cleaned if b["kind"] == "heading"), "")
        title = first_heading or urllib.parse.urlparse(url).hostname or \
            "Website"
    lines = []
    for block in cleaned:
        lines.append(block["text"])
        lines.append("")
    return {"title": title, "blocks": cleaned,
            "text": "\n".join(lines).strip()}


def detect_source_language(text: str) -> str:
    """Devanagari-dominant page -> hindi prose; otherwise english."""
    devanagari = len(re.findall(r"[\u0900-\u097f]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    return "hindi" if devanagari > latin else "english"


# --------------------------------------------------------------------------
# Blocks -> chapters/units for the existing pipeline
# --------------------------------------------------------------------------

def _sections(blocks: list[dict], title: str) -> list[dict]:
    """Group blocks under h1/h2 headings (h3+ stay in the chapter flow)."""
    sections: list[dict] = []
    current = {"heading": "", "paragraphs": []}
    for block in blocks:
        if block["kind"] == "heading" and block["level"] <= 2:
            if current["paragraphs"] or current["heading"]:
                sections.append(current)
            current = {"heading": block["text"], "paragraphs": []}
        elif block["kind"] == "heading":
            current["paragraphs"].append(block["text"])
        else:
            current["paragraphs"].append(block["text"])
    if current["paragraphs"] or current["heading"]:
        sections.append(current)
    if not sections:
        sections = [{"heading": title, "paragraphs": []}]
    if not sections[0]["heading"]:
        sections[0]["heading"] = title
    return sections


def segment_website(blocks: list[dict], title: str,
                    source_language: str) -> tuple[list[Chapter], list[Verse]]:
    """Headings -> chapters; paragraphs -> prose units or Sanskrit verses."""
    from .segmentation import _split_long, segment_pages

    sections = _sections(blocks, title)
    chapters: list[Chapter] = []
    verses: list[Verse] = []
    for section in sections:
        heading = section["heading"] or title
        chapter = Chapter(
            index=len(chapters) + 1,
            title_devanagari=heading,
            title_telugu=(devanagari_to_telugu(heading)
                          if source_language in {"hindi", "sanskrit"}
                          else heading),
            source_page=1,
            title_source=heading,
            title_translation=(devanagari_to_telugu(heading)
                               if source_language == "hindi" else heading))
        chapters.append(chapter)
        if source_language == "sanskrit":
            body = "\n".join(section["paragraphs"])
            if not body.strip():
                continue
            _ch, found = segment_pages([(1, body)], "sanskrit")
            own = 0
            for verse in found:
                own += 1
                verse.id = f"v{len(verses) + 1:06d}"
                verse.global_index = len(verses) + 1
                verse.chapter_index = chapter.index
                verse.number = str(own)
                verse.source_page = 1
                verses.append(verse)
            continue
        own = 0
        for paragraph in section["paragraphs"]:
            chunks = (_split_long(paragraph, max_chars=1600)
                      if len(paragraph) > 1600 else [paragraph])
            for chunk in chunks:
                if not chunk.strip():
                    continue
                own += 1
                verses.append(Verse(
                    id=f"v{len(verses) + 1:06d}",
                    global_index=len(verses) + 1,
                    chapter_index=chapter.index,
                    number=str(own),
                    devanagari=chunk,
                    source_text=chunk,
                    source_language=source_language,
                    source_page=1,
                    kind="paragraph",
                    status="pending"))
    return chapters, verses
