"""Website URL source: fetch a public page and extract readable text.

Stdlib only. The fetch is deliberately conservative because the URL is
user-pasted: http/https only, no credentials in the URL, every host
(including each redirect target) must resolve only to public addresses,
redirects are followed manually (bounded), and the body is size-capped
with a timeout. Extraction uses html.parser: title/headings/paragraphs/
list items/blockquotes are kept in order, as is loose text in
div/section/article/span containers (many scripture pages, e.g.
vignanam.org, put Telugu-script verses in div/br text with no <p> tags);
navigation, scripts, styles, footers, forms and other chrome are
dropped, and link-heavy menu blocks are discarded.

The extracted blocks feed the existing pipeline: headings become
chapters and paragraphs become prose units (Hindi/English), or the
paragraph text is segmented into verses when Sanskrit mode is selected.
Telugu-script pages auto-detect as Telugu verse mode.
"""
from __future__ import annotations

import html as _html
import ipaddress
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser

from .models import Chapter, Verse
from .prose_text import is_tiny_noncontent
from .transliteration import devanagari_to_telugu

MAX_WEBSITE_BYTES = 5 * 1024 * 1024
WEBSITE_TIMEOUT = 30
MAX_REDIRECTS = 5
# Some sites (e.g. vignanam.org) answer non-browser clients with
# HTTP 202 + an empty/challenge page. Present ordinary browser headers;
# this is not a CAPTCHA bypass -- a real bot challenge still fails with
# a clear error below.
_USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
               "AppleWebKit/537.36 (KHTML, like Gecko) "
               "Chrome/126.0.0.0 Safari/537.36")
_BROWSER_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,"
               "text/plain;q=0.8,*/*;q=0.5"),
    "Accept-Language": "en-IN,en;q=0.9,te;q=0.8,hi;q=0.7",
    "Accept-Encoding": "identity",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
}
_CHALLENGE_MARKERS = (
    "__cf_chl", "cf-challenge", "challenge-platform",
    "checking your browser before accessing",
    "verify you are human", "verify that you are human",
    "are you a robot", "bot detection", "please complete the captcha",
    "g-recaptcha", "h-captcha", "cf-turnstile",
    "<title>just a moment", "<title>attention required",
    "enable javascript and cookies to continue",
)
_META_REFRESH_RE = re.compile(
    r"<meta[^>]+http-equiv\s*=\s*[\"']?refresh[\"']?[^>]*>", re.I)
_META_CONTENT_RE = re.compile(
    r"content\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))", re.I)
_JS_REDIRECT_RES = (
    re.compile(r"(?:window\.|document\.)?location(?:\.href)?\s*=\s*"
               r"[\"']([^\"']+)[\"']", re.I),
    re.compile(r"(?:window\.|document\.)?location\.(?:replace|assign)"
               r"\s*\(\s*[\"']([^\"']+)[\"']\s*\)", re.I),
)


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


def _decode_body(body: bytes, content_type: str) -> str:
    charset = "utf-8"
    match = re.search(r"charset=([\w.-]+)", content_type or "")
    if match:
        charset = match.group(1)
    try:
        return body.decode(charset)
    except (LookupError, UnicodeDecodeError):
        return body.decode("utf-8", errors="replace")


def _looks_like_html(body: bytes, content_type: str) -> bool:
    if any(kind in (content_type or "") for kind in
           ("text/html", "application/xhtml")):
        return bool(body.strip())
    head = body[:2048].lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html", b"<head",
                            b"<body", b"<main", b"<article", b"<p>",
                            b"<p ", b"<div", b"<!--"))


def _visible_text(html: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", _html.unescape(text)).strip()


def _is_challenge(html: str) -> bool:
    low = (html or "").lower()
    return any(marker in low for marker in _CHALLENGE_MARKERS)


def _html_redirect_target(html: str, *, allow_js: bool) -> str | None:
    """Meta-refresh target, or (on near-empty/challenge pages) a simple
    ``location = '...'`` / ``location.replace('...')`` target."""
    for tag in _META_REFRESH_RE.findall(html or ""):
        content_match = _META_CONTENT_RE.search(tag)
        if not content_match:
            continue
        content = next(g for g in content_match.groups() if g is not None)
        # content="5; url=https://..." (url part optional = same page)
        parts = content.split(";", 1)
        if len(parts) == 2:
            target = parts[1].strip()
            if target.lower().startswith("url="):
                target = target[4:].strip().strip("\"'")
            if target:
                return _html.unescape(target)
    if allow_js:
        for pattern in _JS_REDIRECT_RES:
            match = pattern.search(html or "")
            if match and match.group(1).strip():
                return _html.unescape(match.group(1).strip())
    return None


def _retry_wait(headers, retry_delay: float) -> float:
    wait = retry_delay
    raw = headers.get("Retry-After") if headers else None
    if raw and str(raw).strip().isdigit():
        wait = max(wait, min(int(str(raw).strip()), 5))
    return wait


def fetch_website(url: str, opener=None, timeout: int = WEBSITE_TIMEOUT,
                  max_bytes: int = MAX_WEBSITE_BYTES,
                  max_redirects: int = MAX_REDIRECTS,
                  retry_delay: float = 2.0, sleeper=None) -> dict:
    """Fetch a public web page; return {url, final_url, html, content_type}.

    Redirects are followed manually and every hop passes the SSRF guard
    before any request to it is made. That includes meta-refresh and
    simple JavaScript ``location`` redirects on near-empty pages.
    HTTP 202 is accepted when it carries an HTML body (some sites, e.g.
    vignanam.org, answer that way); an empty or bot-challenge 202 is
    retried once after a short delay, then reported clearly.
    ``opener`` is injectable for tests (callable(request, timeout=...)
    -> response with .status/.headers/.read(n)/.geturl(), usable as a
    context manager).
    """
    current = assert_public_url(url)
    open_fn = opener or _default_opener()
    sleep = sleeper or time.sleep
    redirects = 0
    retried = False
    while True:
        request = urllib.request.Request(
            current, headers=dict(_BROWSER_HEADERS))
        try:
            response = open_fn(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            # With redirects disabled, urllib raises for 3xx instead of
            # returning the response; the error object is the response.
            if exc.code not in {301, 302, 303, 307, 308, 200, 202}:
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
                if redirects >= max_redirects:
                    raise ValueError("Too many redirects fetching the website")
                redirects += 1
                current = assert_public_url(
                    urllib.parse.urljoin(current, location))
                continue
            if status not in {200, 202}:
                raise ValueError(
                    f"Website returned HTTP {status} for {current}")
            content_type = (headers.get("Content-Type", "")
                            if headers else "").lower()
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
        html = _decode_body(body, content_type)
        is_html = _looks_like_html(body, content_type)
        is_text = "text/plain" in content_type and "<" not in html[:200]
        if content_type and not is_html and not is_text and body.strip():
            raise ValueError(
                f"URL is not a web page (Content-Type: "
                f"{content_type.split(';')[0]}). Use PDF URL for PDFs.")
        visible = _visible_text(html) if is_html else html.strip()
        challenge = is_html and _is_challenge(html)
        # A challenge widget on an otherwise full article is not a block;
        # only treat it as one when there is little readable text.
        blocked = challenge and len(visible) < 300
        empty = not body.strip() or (is_html and not visible)
        if is_html:
            target = _html_redirect_target(
                html, allow_js=blocked or empty or status == 202
                or len(visible) < 300)
            if target:
                nxt = assert_public_url(
                    urllib.parse.urljoin(current, target))
                if nxt != current:
                    if redirects >= max_redirects:
                        raise ValueError(
                            "Too many redirects fetching the website")
                    redirects += 1
                    current = nxt
                    continue
                empty = True  # refresh to itself = wait/retry page
        if blocked or empty:
            if not retried:
                retried = True
                wait = _retry_wait(headers, retry_delay)
                if wait > 0:
                    sleep(wait)
                continue
            if blocked:
                raise ValueError(
                    f"Website returned HTTP {status} with a bot-check "
                    f"page for {current}. The site is blocking automated "
                    f"fetching; open it in a browser instead, or try "
                    f"again later.")
            raise ValueError(
                f"Website returned HTTP {status} with an empty page "
                f"for {current} (retried once). The site may require "
                f"JavaScript or block automated fetching; open it in a "
                f"browser instead, or try again later.")
        break
    if is_text:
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
    "menu",
}
# Chrome by class/id/role hints (menus, cookie banners, sidebars...).
_CHROME_RE = re.compile(
    r"(nav|menu|sidebar|footer|header|cookie|banner|popup|modal|"
    r"breadcrumb|pagination|social|share|newsletter|advert|promo|"
    r"toolbar|skip-link|related|comment)", re.IGNORECASE)
_BLOCK_TAGS = {
    "p": "paragraph", "li": "list", "blockquote": "paragraph",
    "pre": "paragraph", "dd": "paragraph", "dt": "paragraph",
    "td": "paragraph", "th": "paragraph", "caption": "paragraph",
    "h1": "heading", "h2": "heading", "h3": "heading",
    "h4": "heading", "h5": "heading", "h6": "heading",
}
# Containers whose start/end is a block boundary for loose text. Scripture
# pages often put verses directly in div/section/article with <br> line
# breaks and no <p> tags at all; span/font/a/b/i are inline and simply
# contribute their text to the current block.
_CONTAINER_TAGS = {
    "div", "section", "article", "main", "body", "html", "ul", "ol",
    "dl", "table", "thead", "tbody", "tfoot", "tr", "center",
    "fieldset", "details", "summary", "address",
}
_VOID_TAGS = {"br", "img", "hr", "meta", "link", "input", "source", "wbr"}


class _ReadableParser(HTMLParser):
    """Streaming readable-text parser.

    Text is captured exactly once, in document order: explicit block
    tags (p/li/headings/...), loose text inside div/section/article/
    span containers, and <br> line breaks. Nested containers therefore
    cannot duplicate their children's text. Link text is tracked per
    block so navigation menus (mostly links) can be dropped later
    without losing article text that merely contains some links.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.blocks: list[dict] = []
        self._skip_depth = 0
        self._in_title = False
        self._current: dict | None = None
        self._text: list[str] = []
        self._link_depth = 0
        # Prefer <main>/<article> content when the page marks it up:
        # blocks are tagged so chrome outside can be dropped afterwards.
        self._main_depth = 0
        self._saw_main = False

    def _is_chrome(self, tag: str, attrs: dict) -> bool:
        if tag in _SKIP_TAGS:
            return True
        if attrs.get("aria-hidden") == "true" or "hidden" in attrs:
            return True
        style = re.sub(r"\s+", "", (attrs.get("style") or "").lower())
        if "display:none" in style or "visibility:hidden" in style:
            return True
        role = (attrs.get("role") or "").lower()
        if role in {"navigation", "banner", "contentinfo", "complementary",
                    "search", "menubar", "menu"}:
            return True
        hint = f"{attrs.get('class', '')} {attrs.get('id', '')}"
        return bool(_CHROME_RE.search(hint)) and tag not in {
            "main", "article", "body", "html"}

    def _start_block(self, kind: str, level: int = 0) -> None:
        self._flush()
        self._current = {
            "kind": kind,
            "level": level,
            "in_main": self._main_depth > 0,
            "link_chars": 0,
            "link_count": 0,
        }
        self._text = []

    def handle_starttag(self, tag, attrs_list):
        attrs = dict(attrs_list)
        if tag in {"main", "article"} and not self._skip_depth:
            self._flush()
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
            if self._current is not None:
                self._text.append("\n")
            return
        if tag == "hr":
            self._flush()
            return
        if tag == "a":
            self._link_depth += 1
            if self._current is None:
                # A loose link (menu item) starts its own block so its
                # link ratio can be judged; article links inside a
                # paragraph simply join that paragraph.
                self._current = {"kind": "paragraph", "level": 0,
                                 "in_main": self._main_depth > 0,
                                 "link_chars": 0, "link_count": 0}
                self._text = []
            self._current["link_count"] += 1
            return
        if tag in _BLOCK_TAGS:
            self._start_block(
                _BLOCK_TAGS[tag],
                int(tag[1]) if tag.startswith("h") else 0)
            return
        if tag in _CONTAINER_TAGS:
            # Boundary only: loose text inside starts a paragraph block
            # when it arrives; nested divs cannot duplicate text.
            self._flush()
            return
        # Inline tags (span, font, b, i, em, strong, sup, sub, u, small,
        # code, ...): no boundary; their text joins the current block,
        # starting a loose paragraph if there is none (span-only text).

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
        if tag == "a":
            self._link_depth = max(0, self._link_depth - 1)
            return
        if tag in _BLOCK_TAGS or tag in _CONTAINER_TAGS:
            self._flush()

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip_depth:
            return
        if self._current is None:
            if not data.strip():
                return
            # Loose text directly inside div/section/article/span/body
            # (no <p> wrapper): this is the vignanam.org verse layout.
            self._current = {"kind": "paragraph", "level": 0,
                             "in_main": self._main_depth > 0,
                             "link_chars": 0, "link_count": 0}
            self._text = []
        self._text.append(data)
        if self._link_depth and self._current is not None:
            self._current["link_chars"] += len(data.strip())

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


def _is_link_menu(block: dict) -> bool:
    """Navigation/menu block: mostly link text, little real content."""
    text = block.get("text", "")
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return True
    link_chars = int(block.get("link_chars") or 0)
    link_count = int(block.get("link_count") or 0)
    if link_count == 0 or link_chars == 0:
        return False
    ratio = link_chars / max(1, len(compact))
    # A menu: several links making up most of the block, or one short
    # link label standing alone. Article paragraphs with a link or two
    # have a low ratio and are kept.
    if link_count >= 3 and ratio >= 0.6:
        return True
    if ratio >= 0.85 and len(text) <= 300:
        return True
    return False


_VERSE_SPLIT_RE = re.compile(
    r".*?(?:॥|\|\|)\s*(?:[0-9౦-౯०-९]+(?:\s*,\s*[0-9౦-౯०-९]+)?)?"
    r"\s*(?:॥|\|\|)?",
    re.DOTALL)
_NUMBERED_END_RE = re.compile(
    r"^(?P<body>.*[।|])\s*(?P<num>[0-9౦-౯०-९]{1,4})\s*$", re.DOTALL)


def _split_verse_block(text: str) -> list[str]:
    """Split a div/br text block into verse/paragraph units.

    Splits after double-danda endings (॥ 1 ॥, ॥ 32,33 ॥, bare ॥) and
    after numbered single-danda line endings. <br> lines belonging to
    one verse stay together until its ending. Text with no verse
    endings is returned as one paragraph (lines preserved).
    """
    text = (text or "").strip()
    if not text:
        return []
    if "॥" in text or "||" in text:
        units: list[str] = []
        pos = 0
        for match in _VERSE_SPLIT_RE.finditer(text):
            segment = text[match.start():match.end()].strip()
            if not segment or ("॥" not in segment
                               and "||" not in segment):
                continue
            units.append(segment)
            pos = match.end()
        rest = text[pos:].strip()
        if rest:
            units.append(rest)
        return units or [text]
    # Numbered endings without a double danda, one per <br> line group.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1 and any(_NUMBERED_END_RE.match(line)
                              for line in lines):
        units = []
        current: list[str] = []
        for line in lines:
            current.append(line)
            if _NUMBERED_END_RE.match(line):
                units.append("\n".join(current))
                current = []
        if current:
            units.append("\n".join(current))
        return units
    return [text]


def extract_readable(html: str, url: str = "") -> dict:
    """Extract {title, blocks:[{kind, level, text}], text} from HTML.

    Loose div/section/article/span text is captured and split into
    verse/paragraph units at double-danda / numbered endings, so a
    Telugu-script scripture page with no <p> tags still yields blocks.
    Navigation menus (link-heavy blocks, repeated chrome) are dropped;
    repeated verses are kept, because refrains are book content.
    """
    parser = _ReadableParser()
    parser.feed(html or "")
    parser.close()
    title = re.sub(r"\s+", " ", parser.title).strip()
    blocks = [b for b in parser.blocks if not _is_link_menu(b)]
    if parser._saw_main and any(b["in_main"] for b in blocks):
        in_main = [b for b in blocks if b["in_main"]]
        main_chars = sum(len(b["text"]) for b in in_main
                         if b["kind"] != "heading")
        total_chars = sum(len(b["text"]) for b in blocks
                          if b["kind"] != "heading")
        # Prefer <main>/<article> only when it holds the substance of
        # the page; a small teaser article must not discard the real
        # div-based content outside it.
        if main_chars >= 200 or (total_chars
                                 and main_chars >= total_chars * 0.5):
            blocks = in_main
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
        for unit in _split_verse_block(text):
            unit = unit.strip()
            if len(unit) < 3 and not (
                    unit and not is_tiny_noncontent(unit)):
                continue
            if is_tiny_noncontent(unit):
                # Separator/number/punctuation block between paragraphs:
                # not content. Short real words (Yes./Om) are kept.
                continue
            verse_like = "॥" in unit or "||" in unit or bool(
                _NUMBERED_END_RE.match(unit.splitlines()[-1].strip()))
            # Drop exact duplicate chrome/cards, but never a repeated
            # verse or short dialogue: refrains and "Yes." repeat
            # legitimately in a book.
            if not verse_like and len(unit) > 14 and unit in seen:
                continue
            seen.add(unit)
            cleaned.append({"kind": "paragraph", "level": 0,
                            "text": unit})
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
    """Dominant script decides: Telugu -> telugu verse mode,
    Devanagari -> hindi prose, otherwise english prose."""
    telugu = len(re.findall(r"[\u0c00-\u0c7f]", text or ""))
    devanagari = len(re.findall(r"[\u0900-\u097f]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    if telugu and telugu >= devanagari and telugu >= latin:
        return "telugu"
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
    """Headings -> chapters; paragraphs -> prose units or verses.

    Sanskrit (Devanagari) and Telugu (Telugu-script Sanskrit) both
    produce verse units with pratipadartha/tatparyam/vivaranam/bhavam;
    Telugu units keep the original Telugu verse exactly, shown once.
    """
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
        if source_language in {"sanskrit", "telugu"}:
            # Blank line between extracted blocks: each block is already
            # a verse/paragraph unit, and Telugu segmentation also
            # splits any remaining double-danda endings inside a block.
            body = "\n\n".join(section["paragraphs"])
            if not body.strip():
                continue
            found_chapters, found = segment_pages(
                [(1, body)], source_language)
            for found_chapter in found_chapters:
                if found_chapter.invocation_telugu \
                        and not chapter.invocation_telugu:
                    chapter.invocation_telugu = \
                        found_chapter.invocation_telugu
                if found_chapter.colophon_telugu \
                        and not chapter.colophon_telugu:
                    chapter.colophon_telugu = \
                        found_chapter.colophon_telugu
                subtitle = (found_chapter.subtitle_telugu
                            or found_chapter.title_telugu or "").strip()
                if subtitle and subtitle != heading \
                        and not chapter.subtitle_telugu:
                    chapter.subtitle_telugu = subtitle
                    chapter.subtitle_devanagari = subtitle
            # A Telugu/Devanagari heading inside the body may have made
            # its own chapter in segment_pages; website headings govern
            # chapters here, so units stay under this section. Printed
            # verse numbers are kept (renumbering would lose them).
            own = 0
            for verse in found:
                own += 1
                verse.id = f"v{len(verses) + 1:06d}"
                verse.global_index = len(verses) + 1
                verse.chapter_index = chapter.index
                if source_language == "sanskrit":
                    verse.number = str(own)
                verse.source_page = 1
                verses.append(verse)
            continue
        own = 0
        for paragraph in section["paragraphs"]:
            if is_tiny_noncontent(paragraph):
                continue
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


# --------------------------------------------------------------------------
# Multi-chapter website crawling
# --------------------------------------------------------------------------
# Given a starting URL (a book index/table-of-contents page or any one
# chapter page), discover the book's chapters on the same site and crawl
# them in order into one structured result the coordinator can turn into
# a single job (see crawl_result_to_website_data for a website.json-ready
# shape). Discovery uses, in order of preference:
#   * sidebar / table-of-contents / index link lists on the start page
#     (and, while crawling, on chapter pages, for chapters beyond the
#     initial list), then
#   * "next chapter" links (rel=next or next-labelled anchors), followed
#     as a chain and used to extend a list past its last chapter.
# Every URL -- start, discovered, robots.txt, and each redirect hop via
# fetch_website -- passes assert_public_url before any request is made.
# Discovered links must additionally stay on the same host (www/non-www
# count as one host) and under the book's path prefix (the start page's
# directory, so sibling chapter paths are allowed and unrelated site
# sections are not). robots.txt is honoured by default.
#
# Public API:
#   canonicalize_url(url) -> str
#   is_same_book_url(url, start_url) -> bool
#   discover_chapter_links(html, base_url) -> {chapters, next, previous}
#   preview_website_chapters(url, ...) -> {title, url, final_url,
#       chapters: [{index, title, url}], truncated, skipped, warnings}
#   crawl_website_chapters(url, ...) -> {title, url, final_url,
#       chapters: [{index, title, page_title, url, final_url, blocks,
#       text, bytes, status, error}], discovered, failures, skipped,
#       truncated, stopped, total_bytes, pages_fetched, cache_hits,
#       warnings}
#   crawl_result_to_website_data(result) -> {title, url, final_url,
#       blocks, text, chapters: [{index, title, url, final_url}]}
#
# A ``fetcher`` may be injected (tests, coordinator checkpointing):
# fetcher(url) -> {"html": str, "final_url": str, "bytes": int} (the
# fetch_website return shape) or a bare HTML string; it is also called
# for /robots.txt, where a bare string / {"text": ...} is the robots
# body and raising (e.g. HTTP 404) means "no robots rules". The SSRF
# guard runs before the fetcher is called, so an injected fetcher never
# receives a private/local URL. Alternatively ``opener`` is passed
# through to fetch_website exactly as there.

DEFAULT_MAX_CHAPTERS = 60
DEFAULT_MAX_CRAWL_BYTES = 50 * 1024 * 1024
DEFAULT_CRAWL_DELAY = 0.5
_MAX_ROBOTS_BYTES = 512 * 1024
_TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid",
    "igshid", "ref_src", "spm", "_ga",
}
_NON_PAGE_EXTS = {
    ".pdf", ".epub", ".mobi", ".zip", ".gz", ".tar", ".rar", ".7z",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".bmp",
    ".mp3", ".mp4", ".wav", ".ogg", ".webm", ".avi", ".mov",
    ".css", ".js", ".json", ".xml", ".rss", ".atom", ".doc", ".docx",
    ".xls", ".xlsx", ".ppt", ".pptx", ".dmg", ".exe", ".apk",
}
_UTILITY_SEGMENTS = {
    "login", "log-in", "signin", "sign-in", "register", "signup",
    "sign-up", "search", "cart", "checkout", "account", "profile",
    "tag", "tags", "category", "categories", "author", "authors",
    "archive", "archives", "feed", "rss", "sitemap", "privacy",
    "terms", "share", "print", "download", "subscribe", "newsletter",
    "comment", "comments", "wp-admin", "admin", "logout",
}
_UTILITY_TEXTS = {
    "home", "about", "about us", "contact", "contact us", "login",
    "log in", "sign in", "sign up", "register", "search", "privacy",
    "privacy policy", "terms", "terms of use", "share", "print",
    "download", "subscribe", "newsletter", "back to top", "top",
    "index", "contents", "table of contents", "all chapters",
    "chapter list", "book index", "main page", "previous", "prev",
    "next", "menu", "skip to content",
}
_CHAPTER_WORD_RE = re.compile(
    r"(chapter|adhyaya|adhyāya|adhyaaya|sarga|kanda|kāṇḍa|parva|"
    r"section|part|lesson|unit|book|volume|"
    r"अध्याय|सर्ग|काण्ड|कांड|पर्व|प्रकरण|"
    r"అధ్యాయం|అధ్యాయము|సర్గ|కాండ|పర్వం|ప్రకరణం|భాగం)",
    re.IGNORECASE)
_CHAPTER_URL_RE = re.compile(
    r"(chapter|adhyaya|sarga|kanda|parva|section|lesson|unit|part|"
    r"ch|chap|sec|pg|page)[-_/]?[0-9]+|/[0-9]+(?:\.html?)?/?$|"
    r"[-_][0-9]+(?:\.html?)?/?$",
    re.IGNORECASE)
_NEXT_TEXT_RE = re.compile(
    r"^(next\b.*|.*\bnext\s+(chapter|page|section|part)\b.*|"
    r"अगला.*|अगला\s+अध्याय.*|తరువాతి.*|తదుపరి.*|"
    r"[»›→>]+)$",
    re.IGNORECASE)
_PREV_TEXT_RE = re.compile(
    r"^(prev(ious)?\b.*|.*\bprev(ious)?\s+(chapter|page|section|part)"
    r"\b.*|पिछला.*|మునుపటి.*|గత\s+.*|[«‹←<]+)$",
    re.IGNORECASE)
_TOC_CONTEXT_RE = re.compile(
    r"(toc|table[-_ ]?of[-_ ]?contents|contents|sidebar|side[-_ ]?nav|"
    r"chapter[-_ ]?(list|nav|menu|index)|chapters|book[-_ ]?(nav|index|"
    r"menu)|index[-_ ]?(list|nav|menu)|in[-_ ]?this[-_ ]?book)",
    re.IGNORECASE)
_INDIC_DIGITS = str.maketrans(
    "०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "01234567890123456789")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}


def canonicalize_url(url: str) -> str:
    """Canonical form for dedupe: lowercase scheme/host, default port
    and fragment dropped, dot segments resolved, duplicate slashes
    collapsed, ``/index.html``-style default documents and a trailing
    slash folded to the directory, tracking query parameters removed
    and the remaining query sorted. Meaningful query parameters (e.g.
    ``?chapter=2``) are kept, so query-addressed chapters stay distinct.
    """
    parsed = urllib.parse.urlparse((url or "").strip())
    scheme = (parsed.scheme or "https").lower()
    host = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    if (scheme, port) in {("http", 80), ("https", 443)}:
        port = None
    netloc = host
    if ":" in host and not host.startswith("["):  # IPv6 literal
        netloc = f"[{host}]"
    if port:
        netloc = f"{netloc}:{port}"
    path = urllib.parse.unquote(parsed.path or "/")
    segments: list[str] = []
    for segment in path.split("/"):
        if segment in {"", "."}:
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        segments.append(segment)
    if segments and segments[-1].lower() in {
            "index.html", "index.htm", "index.php", "default.html",
            "default.htm", "default.aspx"}:
        segments.pop()
    path = "/" + "/".join(segments)
    pairs = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(
            parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_")
        and key.lower() not in _TRACKING_PARAMS
    ]
    query = urllib.parse.urlencode(sorted(pairs))
    return urllib.parse.urlunparse((scheme, netloc, path, "", query, ""))


def _host_key(url: str) -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _book_prefix(start_url: str) -> str:
    """Directory prefix that bounds the book: the start page's
    directory, so sibling chapters are in and other sections are out.

    ``/book/chapter-1.html`` -> ``/book/``; ``/book/`` and
    ``/book/index.html`` -> ``/book/``; an extensionless index slug
    ``/book`` -> ``/book/`` while an extensionless chapter slug
    ``/book/chapter-1`` -> ``/book/``; a root chapter ``/ch1.html``
    -> ``/`` (whole host; link scoring then does the filtering).
    """
    path = urllib.parse.urlparse(canonicalize_url(start_url)).path
    if path in {"", "/"}:
        return "/"
    last = path.rsplit("/", 1)[-1]
    parent = path[: len(path) - len(last)]  # keeps trailing slash
    if "." in last:  # chapter-1.html, read.php, ...
        return parent or "/"
    if _CHAPTER_URL_RE.search("/" + last) or re.search(
            r"[0-9]", last):
        return parent or "/"
    return path + "/"  # extensionless index/book slug


def is_same_book_url(url: str, start_url: str) -> bool:
    """Same-host + book path-prefix guard for a discovered link.

    True only for http/https URLs without credentials on the start
    page's host (www/non-www equivalent) whose path is the book prefix
    itself or under it. This is a scope guard, not the SSRF guard:
    callers must still run assert_public_url before fetching.
    """
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.username or parsed.password:
        return False
    if _host_key(url) != _host_key(start_url):
        return False
    prefix = _book_prefix(start_url)
    path = urllib.parse.urlparse(canonicalize_url(url)).path
    if prefix == "/":
        return True
    return path == prefix.rstrip("/") or path.startswith(prefix)


def _chapter_number(url: str, text: str = "") -> int | None:
    """Chapter number from link text or URL, when one is plainly there
    (Arabic/Devanagari/Telugu digits; small roman numerals in text)."""
    text = (text or "").translate(_INDIC_DIGITS)
    match = re.search(
        r"(?:chapter|adhyaya|sarga|kanda|parva|section|part|lesson|"
        r"अध्याय|सर्ग|అధ్యాయం|సర్గ)\s*[-:#]?\s*([0-9]+)",
        text, re.IGNORECASE)
    if not match:
        match = re.match(r"\s*([0-9]{1,4})\s*[.):\-]", text)
    if match:
        return int(match.group(1))
    match = re.search(
        r"(?:chapter|adhyaya|sarga|section|part|lesson|ch|chap|sec)"
        r"[-_/]?([0-9]+)", url or "", re.IGNORECASE)
    if match:
        return int(match.group(1))
    path = urllib.parse.urlparse(url or "").path
    match = re.search(r"/([0-9]{1,4})(?:\.html?)?/?$", path)
    if match:
        return int(match.group(1))
    query = dict(urllib.parse.parse_qsl(
        urllib.parse.urlparse(url or "").query))
    for key in ("chapter", "ch", "section", "page", "part"):
        if query.get(key, "").isdigit():
            return int(query[key])
    match = re.search(
        r"(?:chapter|adhyaya|part|section)\s+"
        r"(x{0,3}(?:ix|iv|v?i{0,3}))\b", text, re.IGNORECASE)
    if match and match.group(1):
        total, previous = 0, 0
        for char in reversed(match.group(1).lower()):
            value = _ROMAN_VALUES[char]
            total = total - value if value < previous else total + value
            previous = max(previous, value)
        return total or None
    return None


class _LinkParser(HTMLParser):
    """Collect anchors with ancestor context (sidebar/toc/nav/main/
    header/footer/list) so chapter lists can be told from site chrome.
    Unlike _ReadableParser this deliberately looks inside navigation:
    a book's chapter list usually lives in a sidebar/nav."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[dict] = []
        self.base_href = ""
        self._stack: list[tuple[str, str]] = []  # (tag, class/id/role)
        self._anchor: dict | None = None

    def handle_starttag(self, tag, attrs_list):
        attrs = dict(attrs_list)
        if tag == "base" and attrs.get("href") and not self.base_href:
            self.base_href = attrs["href"].strip()
        if tag == "link" and attrs.get("href"):
            rel = (attrs.get("rel") or "").lower()
            if "next" in rel.split() or "prev" in rel.split():
                self.links.append({
                    "href": attrs["href"].strip(), "text": "",
                    "title": (attrs.get("title") or "").strip(),
                    "rel": rel, "hint": "", "context": "",
                    "in_li": False, "in_main": False,
                    "in_header_footer": False, "order": len(self.links)})
            return
        if tag == "a" and attrs.get("href") is not None:
            context = " ".join(
                f"{name} {hint}" for name, hint in self._stack)
            tags = {name for name, _hint in self._stack}
            self._anchor = {
                "href": (attrs.get("href") or "").strip(), "text": [],
                "title": (attrs.get("title") or "").strip(),
                "rel": (attrs.get("rel") or "").lower(),
                "hint": (f"{attrs.get('class', '')} "
                         f"{attrs.get('id', '')}").strip(),
                "context": context,
                "in_li": "li" in tags,
                "in_main": bool(tags & {"main", "article"}),
                "in_header_footer": bool(tags & {"header", "footer"}),
                "order": len(self.links)}
        elif tag == "img" and self._anchor is not None \
                and attrs.get("alt"):
            self._anchor["text"].append(attrs["alt"])
        if tag not in _VOID_TAGS:
            hint = (f"{attrs.get('class', '')} {attrs.get('id', '')} "
                    f"{attrs.get('role', '')}").strip()
            self._stack.append((tag, hint))

    def handle_endtag(self, tag):
        if tag == "a" and self._anchor is not None:
            anchor, self._anchor = self._anchor, None
            anchor["text"] = re.sub(
                r"\s+", " ", "".join(anchor["text"])).strip()
            self.links.append(anchor)
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                del self._stack[index:]
                break

    def handle_data(self, data):
        if self._anchor is not None:
            self._anchor["text"].append(data)

    def close(self):
        super().close()
        if self._anchor is not None:
            self.handle_endtag("a")


def _link_kind(link: dict) -> str:
    """'next', 'previous' or '' from rel/class/id/text."""
    rel = set((link.get("rel") or "").split())
    hint = (link.get("hint") or "").lower()
    text = (link.get("text") or "").strip()
    if "next" in rel or re.search(r"(^|[-_ ])next($|[-_ ])", hint) \
            or _NEXT_TEXT_RE.match(text):
        return "next"
    if "prev" in rel or "previous" in rel \
            or re.search(r"(^|[-_ ])(prev|previous)($|[-_ ])", hint) \
            or _PREV_TEXT_RE.match(text):
        return "previous"
    return ""


def _candidate_score(link: dict, url: str, title: str) -> int:
    """How chapter-like a same-book link looks. >= 3 keeps it."""
    context = link.get("context") or ""
    score = 0
    if _TOC_CONTEXT_RE.search(context):
        score += 4  # sidebar / toc / chapter-list container
    elif re.search(r"\baside\b", context):
        score += 2
    elif re.search(r"\bnav\b", context):
        score += 1  # plain nav alone is weak: site menus live there
    if link.get("in_li"):
        score += 1
    if link.get("in_main"):
        score += 1
    if link.get("in_header_footer"):
        score -= 4
    if _CHAPTER_WORD_RE.search(title) \
            or re.match(r"\s*[0-9०-९౦-౯]{1,4}\s*[.):\-]", title):
        score += 2
    if _CHAPTER_URL_RE.search(
            urllib.parse.urlparse(url).path):
        score += 2
    return score


def discover_chapter_links(html: str, base_url: str) -> dict:
    """Discover chapter links on one page; no fetching is done.

    Returns ``{"chapters": [{title, url}], "next": {title, url}|None,
    "previous": {title, url}|None}`` where ``chapters`` is the
    sidebar/index/table-of-contents list in document order, deduped by
    canonical URL, restricted to the same host and book path prefix of
    ``base_url`` (the page's final URL), with utility/non-page links
    (login, search, downloads, other site sections, other hosts,
    private-address links) excluded. The start page itself is kept in
    the list when the page links to it (a chapter page's sidebar
    usually does); callers decide whether an unlinked start page is an
    index or a chapter. ``next``/``previous`` pass the same guards.
    """
    parser = _LinkParser()
    parser.feed(html or "")
    parser.close()
    base = urllib.parse.urljoin(base_url, parser.base_href) \
        if parser.base_href else base_url
    prefix = _book_prefix(base_url)
    resolved: list[tuple[dict, str, str]] = []
    for link in parser.links:
        href = (link.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:",
                                        "tel:", "data:")):
            continue
        url = canonicalize_url(urllib.parse.urljoin(base, href))
        if not is_same_book_url(url, base_url):
            continue
        path = urllib.parse.urlparse(url).path
        if any(path.lower().endswith(ext) for ext in _NON_PAGE_EXTS):
            continue
        suffix = path[len(prefix):] if path.startswith(prefix) else path
        if {segment.lower() for segment in suffix.split("/")
                if segment} & _UTILITY_SEGMENTS:
            continue
        query = dict(urllib.parse.parse_qsl(
            urllib.parse.urlparse(url).query))
        if {"s", "search", "action", "replytocom", "share"} & set(query):
            continue
        title = re.sub(r"\s+", " ",
                       link.get("text") or link.get("title") or ""
                       ).strip()
        resolved.append((link, url, title))
    # Sibling-series bonus: several candidate links sharing one parent
    # directory look like a chapter series even with plain titles
    # (an index page listing "The Beginning", "The Journey", ...).
    parent_counts: dict[str, int] = {}
    for _link, url, _title in resolved:
        parent = urllib.parse.urlparse(url).path.rsplit("/", 1)[0]
        parent_counts[parent] = parent_counts.get(parent, 0) + 1
    chapters: list[dict] = []
    by_url: dict[str, dict] = {}
    next_link = previous_link = None
    for link, url, title in resolved:
        kind = _link_kind(link)
        if kind == "next":
            if next_link is None and url != canonicalize_url(base_url):
                next_link = {"title": title or "Next", "url": url}
            continue
        if kind == "previous":
            if previous_link is None \
                    and url != canonicalize_url(base_url):
                previous_link = {"title": title or "Previous",
                                 "url": url}
            continue
        if title.lower() in _UTILITY_TEXTS or not title:
            continue
        if urllib.parse.urlparse(url).path == prefix.rstrip("/") \
                and url != canonicalize_url(base_url):
            continue  # link back to the book index, not a chapter
        score = _candidate_score(link, url, title)
        parent = urllib.parse.urlparse(url).path.rsplit("/", 1)[0]
        # List/TOC links only: an in-paragraph "see also" link to a
        # sibling page must not ride the series bonus into the book.
        if parent_counts.get(parent, 0) >= 3 and (
                link.get("in_li")
                or _TOC_CONTEXT_RE.search(link.get("context") or "")):
            score += 2
        if score < 3:
            continue
        if url in by_url:
            if len(title) > len(by_url[url]["title"]):
                by_url[url]["title"] = title  # keep the fuller label
            continue
        entry = {"title": title, "url": url}
        by_url[url] = entry
        chapters.append(entry)
    return {"chapters": chapters, "next": next_link,
            "previous": previous_link}


def _is_index_like(url: str) -> bool:
    """Start URL looks like a book index rather than a chapter page."""
    raw_path = urllib.parse.urlparse(url or "").path
    path = urllib.parse.urlparse(canonicalize_url(url)).path
    if path in {"", "/"}:
        return True
    if raw_path.endswith("/") \
            and _chapter_number(url) is None:
        return True  # /books/mybook/ -- canonical form hides the slash
    last = path.rsplit("/", 1)[-1].lower()
    if last in {"index", "toc", "contents", "home", "default"}:
        return True
    # Extensionless slug with no chapter marker/number: /book (index).
    # A plain chapter slug (/book/the-beginning) is indistinguishable
    # from a nested index here; _ordered_from_discovery only treats it
    # as an index when it also has a parent directory depth of a book
    # root -- see there. Extensioned pages are chapters unless named
    # like an index (canonicalize already folded index.html away).
    return False


def _ordered_from_discovery(start_url: str, start_title: str,
                            discovered: list[dict]) -> list[dict]:
    """Ordered chapter list from a start page's discovered links.

    If the start page is linked from its own list, document order
    governs. If not: an index-like start (``/book/``, ``/book``,
    ``.../index.html``, ``.../toc``) is not itself a chapter; any
    other start page is a chapter the list omits (e.g. the current
    chapter rendered as plain text) and is inserted by chapter number
    when numbers are available, else first. With no discovered list
    the start page alone is the (single) chapter.
    """
    start = {"title": start_title or "", "url": canonicalize_url(start_url)}
    urls = [entry["url"] for entry in discovered]
    if start["url"] in urls:
        return [dict(entry) for entry in discovered]
    if not discovered:
        return [start]
    path = urllib.parse.urlparse(start["url"]).path
    segments = [segment for segment in path.split("/") if segment]
    extensionless_root = (
        len(segments) <= 1 and "." not in (segments[-1] if segments
                                           else "")
        and _chapter_number(start["url"], start_title) is None)
    if _is_index_like(start_url) or extensionless_root:
        return [dict(entry) for entry in discovered]
    number = _chapter_number(start["url"], start_title)
    if number is not None:
        for index, entry in enumerate(discovered):
            other = _chapter_number(entry["url"], entry["title"])
            if other is not None and other > number:
                return ([dict(e) for e in discovered[:index]] + [start]
                        + [dict(e) for e in discovered[index:]])
    return [start] + [dict(entry) for entry in discovered]


class _CrawlSession:
    """One crawl's fetching state: SSRF guard on every URL, robots.txt
    per host, politeness delay between network requests."""

    def __init__(self, *, fetcher=None, opener=None,
                 timeout: int = WEBSITE_TIMEOUT,
                 max_bytes_per_page: int = MAX_WEBSITE_BYTES,
                 delay: float = DEFAULT_CRAWL_DELAY, sleeper=None,
                 respect_robots: bool = True) -> None:
        self.fetcher = fetcher
        self.opener = opener
        self.timeout = timeout
        self.max_bytes_per_page = max_bytes_per_page
        self.delay = max(0.0, float(delay))
        self.sleeper = sleeper or time.sleep
        self.respect_robots = respect_robots
        self.warnings: list[str] = []
        self.requests = 0
        self._robots: dict[str, urllib.robotparser.RobotFileParser
                           | None] = {}
        self._crawl_delay = 0.0

    def _polite_wait(self) -> None:
        wait = max(self.delay, min(self._crawl_delay, 30.0))
        if self.requests and wait > 0:
            self.sleeper(wait)
        self.requests += 1

    def fetch_page(self, url: str) -> dict:
        """Fetch one page through the SSRF guard; normalized to
        {url, final_url, html, bytes, content_type}."""
        checked = assert_public_url(url)
        self._polite_wait()
        if self.fetcher is not None:
            result = self.fetcher(checked)
            if isinstance(result, str):
                result = {"html": result}
            html = result.get("html")
            if html is None:
                html = result.get("text") or ""
            if isinstance(html, bytes):
                html = _decode_body(
                    html, result.get("content_type", ""))
            return {
                "url": checked,
                "final_url": result.get("final_url") or checked,
                "html": html,
                "bytes": int(result.get("bytes")
                             or len(html.encode("utf-8"))),
                "content_type": result.get("content_type", ""),
            }
        return fetch_website(
            checked, opener=self.opener, timeout=self.timeout,
            max_bytes=self.max_bytes_per_page,
            retry_delay=self.delay, sleeper=self.sleeper)

    def _fetch_robots_text(self, robots_url: str) -> str | None:
        """Raw robots.txt body, or None when absent/unreadable (which
        robots convention treats as allow-all). Every hop is
        SSRF-validated; redirects are followed manually, bounded."""
        current = assert_public_url(robots_url)
        self._polite_wait()
        if self.fetcher is not None:
            try:
                result = self.fetcher(current)
            except Exception:
                return None
            if isinstance(result, str):
                return result
            body = result.get("text")
            if body is None:
                body = result.get("html") or ""
            if isinstance(body, bytes):
                body = _decode_body(body, result.get("content_type", ""))
            # A fetcher that answers robots.txt with a web page (SPA
            # fallback) has no robots rules to obey.
            return None if _looks_like_html(
                body.encode("utf-8", "ignore"),
                result.get("content_type", "")) else body
        open_fn = self.opener or _default_opener()
        for _hop in range(MAX_REDIRECTS + 1):
            request = urllib.request.Request(
                current, headers=dict(_BROWSER_HEADERS))
            try:
                response = open_fn(request, timeout=self.timeout)
            except urllib.error.HTTPError as exc:
                if exc.code not in {301, 302, 303, 307, 308}:
                    return None
                response = exc
            except Exception:
                return None
            with response:
                status = int(getattr(response, "status", 200) or 200)
                if status in {301, 302, 303, 307, 308}:
                    location = (response.headers.get("Location")
                                if response.headers else None)
                    if not location:
                        return None
                    current = assert_public_url(
                        urllib.parse.urljoin(current, location))
                    continue
                if status != 200:
                    return None
                body = response.read(_MAX_ROBOTS_BYTES + 1)
                content_type = (response.headers.get("Content-Type", "")
                                if response.headers else "")
            if len(body) > _MAX_ROBOTS_BYTES:
                body = body[:_MAX_ROBOTS_BYTES]
            text = _decode_body(body, content_type)
            return None if _looks_like_html(body, content_type) else text
        return None

    def robots_allowed(self, url: str) -> bool:
        """True unless robots.txt disallows this URL for ``*`` or for
        the browser user-agent we present. A disallowed start page is
        fatal to the caller; a disallowed chapter is skipped."""
        if not self.respect_robots:
            return True
        parsed = urllib.parse.urlparse(url)
        host_key = _host_key(url)
        if host_key not in self._robots:
            robots_url = urllib.parse.urlunparse(
                (parsed.scheme, parsed.netloc, "/robots.txt", "", "",
                 ""))
            text = self._fetch_robots_text(robots_url)
            parser = None
            if text:
                parser = urllib.robotparser.RobotFileParser()
                parser.parse(text.splitlines())
                for agent in ("*", _USER_AGENT):
                    crawl_delay = parser.crawl_delay(agent)
                    if crawl_delay:
                        self._crawl_delay = max(
                            self._crawl_delay, float(crawl_delay))
            self._robots[host_key] = parser
        parser = self._robots[host_key]
        if parser is None:
            return True
        return (parser.can_fetch("*", url)
                and parser.can_fetch(_USER_AGENT, url))


def _validate_limits(max_chapters, max_pages, max_total_bytes,
                     delay) -> int:
    if int(max_chapters) < 1:
        raise ValueError("max_chapters must be at least 1")
    if max_pages is not None and int(max_pages) < 1:
        raise ValueError("max_pages must be at least 1")
    if int(max_total_bytes) < 1:
        raise ValueError("max_total_bytes must be at least 1")
    if float(delay) < 0:
        raise ValueError("delay must not be negative")
    return min(int(max_chapters),
               int(max_pages) if max_pages is not None
               else int(max_chapters))


def _normalize_cache(cache) -> tuple[dict, list[dict]]:
    """Cache -> ({canonical_url: entry}, [entries in given order]).

    Accepts a dict {url: chapter} (a previous result's chapters keyed
    by URL, insertion order kept) or an iterable of chapter dicts
    (a previous result's ``chapters`` list verbatim). Entries are the
    chapter dicts crawl_website_chapters returns; an entry needs
    ``blocks`` or ``text`` (or ``html``) to be reused as a chapter.
    """
    by_url: dict[str, dict] = {}
    ordered: list[dict] = []
    if not cache:
        return by_url, ordered
    items = cache.items() if isinstance(cache, dict) else (
        (entry.get("url", ""), entry) for entry in cache)
    for url, entry in items:
        if not isinstance(entry, dict):
            continue
        key = canonicalize_url(entry.get("url") or url or "")
        if not key or key in by_url:
            continue
        by_url[key] = entry
        ordered.append({"title": entry.get("title") or "",
                        "url": key})
    return by_url, ordered


def _chapter_from_cache(entry: dict, link_title: str) -> dict | None:
    """Reusable chapter content from a cache entry, or None when the
    entry carries no content (metadata-only entries still seed the
    chapter order / start-page title)."""
    blocks = entry.get("blocks")
    text = entry.get("text") or ""
    if not blocks and entry.get("html"):
        extracted = extract_readable(
            entry["html"], entry.get("final_url") or entry.get("url", ""))
        blocks, text = extracted["blocks"], extracted["text"]
        entry = {**entry, "page_title": extracted["title"]}
    if not blocks and text.strip():
        blocks = [{"kind": "paragraph", "level": 0, "text": chunk}
                  for chunk in re.split(r"\n\s*\n", text) if chunk.strip()]
    if not blocks:
        return None
    return {
        "title": entry.get("title") or link_title or "",
        "page_title": entry.get("page_title") or entry.get("title") or "",
        "final_url": entry.get("final_url") or entry.get("url") or "",
        "blocks": blocks,
        "text": text or "\n\n".join(block["text"] for block in blocks),
        "bytes": int(entry.get("bytes") or len(text.encode("utf-8"))),
        "html": entry.get("html") or "",
    }


def _choose_title(link_title: str, extracted: dict) -> str:
    """Link label wins when it says something ("Chapter 3: The
    Journey"); a bare number/empty label falls back to the page title
    or first heading."""
    title = re.sub(r"\s+", " ", link_title or "").strip()
    if len(title) >= 3 and not title.translate(
            _INDIC_DIGITS).strip(" .):-").isdigit():
        return title
    if extracted.get("title"):
        return extracted["title"]
    heading = next((block["text"] for block in extracted.get("blocks", [])
                    if block["kind"] == "heading"), "")
    return heading or title


def preview_website_chapters(
        url: str, *, fetcher=None, opener=None,
        max_chapters: int = DEFAULT_MAX_CHAPTERS,
        max_pages: int | None = None,
        delay: float = DEFAULT_CRAWL_DELAY, sleeper=None,
        respect_robots: bool = True,
        timeout: int = WEBSITE_TIMEOUT,
        max_bytes_per_page: int = MAX_WEBSITE_BYTES,
        follow_next: bool = True) -> dict:
    """Preview a book's chapter list without extracting chapter text.

    Fetches the start page (plus robots.txt). When it carries a
    sidebar/index chapter list, that list is the preview and no
    chapter page is fetched. When there is no list (at most the start
    chapter) but a next-chapter link exists and ``follow_next`` is
    true, the next chain is followed page by page collecting only
    titles/URLs -- the only way to list such a book -- stopping
    (with a warning) at the first failure. Chapters disallowed by
    robots.txt are excluded and reported in ``skipped``; a disallowed
    or unfetchable start page raises ValueError. ``delay`` is the
    politeness pause between network requests (robots Crawl-delay
    raises it, capped at 30s). Returns {title, url, final_url,
    chapters: [{index, title, url}], truncated, skipped, warnings}.
    Note a paginated table of contents may undercount here; the crawl
    itself extends past the initial list via chapter-page sidebars
    and next links.
    """
    limit = _validate_limits(max_chapters, max_pages,
                             DEFAULT_MAX_CRAWL_BYTES, delay)
    session = _CrawlSession(
        fetcher=fetcher, opener=opener, timeout=timeout,
        max_bytes_per_page=max_bytes_per_page, delay=delay,
        sleeper=sleeper, respect_robots=respect_robots)
    start = assert_public_url(url)
    if not session.robots_allowed(start):
        raise ValueError(
            f"robots.txt disallows fetching {start}")
    fetched = session.fetch_page(start)  # first-page failure is fatal
    final_url = fetched["final_url"]
    extracted = extract_readable(fetched["html"], final_url)
    discovery = discover_chapter_links(fetched["html"], final_url)
    ordered = _ordered_from_discovery(
        final_url, extracted["title"], discovery["chapters"])
    skipped: list[dict] = []
    if follow_next and len(ordered) <= 1 and discovery["next"] \
            and discovery["next"]["url"] not in {
                entry["url"] for entry in ordered}:
        seen = {entry["url"] for entry in ordered}
        nxt = discovery["next"]
        while nxt and len(ordered) < limit:
            if nxt["url"] in seen:
                break
            if not session.robots_allowed(nxt["url"]):
                skipped.append({**nxt, "reason": "robots.txt disallows"})
                break
            try:
                page = session.fetch_page(nxt["url"])
            except Exception as exc:  # partial preview, not fatal
                session.warnings.append(
                    f"Preview stopped at {nxt['url']}: {exc}")
                break
            page_extracted = extract_readable(
                page["html"], page["final_url"])
            link_title = "" if _NEXT_TEXT_RE.match(
                nxt["title"] or "") else nxt["title"]
            ordered.append({
                "title": _choose_title(link_title, page_extracted),
                "url": canonicalize_url(page["final_url"])})
            seen.add(ordered[-1]["url"])
            seen.add(nxt["url"])
            nxt = discover_chapter_links(
                page["html"], page["final_url"])["next"]
    chapters: list[dict] = []
    for entry in ordered:
        if entry["url"] != canonicalize_url(final_url) \
                and not session.robots_allowed(entry["url"]):
            skipped.append({**entry, "reason": "robots.txt disallows"})
            continue
        chapters.append({
            "index": len(chapters) + 1,
            "title": entry["title"] or extracted["title"],
            "url": entry["url"]})
    truncated = len(chapters) > limit
    return {
        "title": extracted["title"],
        "url": start,
        "final_url": final_url,
        "chapters": chapters[:limit],
        "truncated": truncated,
        "skipped": skipped,
        "warnings": session.warnings,
    }


def crawl_website_chapters(
        url: str, *, fetcher=None, opener=None,
        max_chapters: int = DEFAULT_MAX_CHAPTERS,
        max_pages: int | None = None,
        max_total_bytes: int = DEFAULT_MAX_CRAWL_BYTES,
        max_bytes_per_page: int = MAX_WEBSITE_BYTES,
        delay: float = DEFAULT_CRAWL_DELAY, sleeper=None,
        respect_robots: bool = True,
        timeout: int = WEBSITE_TIMEOUT,
        cache=None, known_chapters=None,
        progress_callback=None) -> dict:
    """Crawl a book's chapters in order from a starting website URL.

    The start URL may be a book index/table-of-contents page or any
    chapter page (see discover_chapter_links / preview_website_chapters
    for how chapters are found; while crawling, chapter-page sidebars
    and next-chapter links extend the initial list). Chapters are
    deduped by canonical URL and bounded by ``max_chapters`` (default
    60), ``max_pages`` (chapter pages processed, defaulting to
    ``max_chapters``; robots.txt and an index start page do not count)
    and ``max_total_bytes`` (fetched + cached chapter bytes; the
    chapter that crosses the cap is kept, later ones are not fetched).
    ``delay`` is the politeness pause between network requests.

    Checkpoint/resume: ``cache`` is a previous result's ``chapters``
    list, or {url: chapter} dict, whose entries are reused verbatim
    (status ``"cached"``, no fetch, no robots check) -- only missing
    chapters are fetched. ``known_chapters`` is a previous result's
    ``discovered``/preview chapter list ([{title, url}]); when given
    it is the exact chapter list (no sidebar/next expansion, so a
    user-selected subset stays selected) and, together with a cache
    entry for the start URL, lets a resume skip fetching the start
    page too. Without it, a cached start page with no stored ``html``
    seeds the order from the cache entries themselves.
    ``progress_callback(event)`` receives dicts with ``event`` in
    {"discovered", "chapter", "cached", "failure", "skipped", "done"}
    plus index/total/url/title/status fields; returning False stops
    the crawl gracefully after that chapter (``stopped`` is true and
    the partial result can be passed back as ``cache``), and callback
    exceptions propagate.

    A per-chapter failure (HTTP error, robots disallow, redirect out
    of the book, private-address link) is recorded in ``failures``
    and crawling continues; only a start-page failure raises.
    Returns {title, url, final_url, chapters, discovered, failures,
    skipped, truncated, stopped, total_bytes, pages_fetched,
    cache_hits, warnings}; each chapter is {index, title, page_title,
    url, final_url, blocks, text, bytes, status, error} with
    ``index`` its 1-based position in the discovered order (so a
    failed chapter leaves a visible gap) and blocks/text in the
    extract_readable shape.
    """
    limit = _validate_limits(max_chapters, max_pages, max_total_bytes,
                             delay)
    session = _CrawlSession(
        fetcher=fetcher, opener=opener, timeout=timeout,
        max_bytes_per_page=max_bytes_per_page, delay=delay,
        sleeper=sleeper, respect_robots=respect_robots)
    start = assert_public_url(url)
    start_canonical = canonicalize_url(start)
    cache_by_url, cache_order = _normalize_cache(cache)
    start_cache = cache_by_url.get(start_canonical)
    start_cached = (_chapter_from_cache(start_cache, "")
                    if start_cache else None)

    start_html = ""
    start_final = start
    start_title = ""
    start_fetched: dict | None = None
    if start_cached is not None:
        start_html = start_cached.pop("html", "")
        start_final = start_cached["final_url"] or start
        start_title = start_cached["page_title"] or start_cached["title"]
    elif start_cache is not None and known_chapters is not None:
        # Resume with a known list: a metadata-only cache entry for
        # the (index) start page is enough; do not refetch it.
        start_final = start_cache.get("final_url") or start
        start_title = start_cache.get("title") or ""
    else:
        if not session.robots_allowed(start):
            raise ValueError(f"robots.txt disallows fetching {start}")
        start_fetched = session.fetch_page(start)  # fatal if it fails
        start_html = start_fetched["html"]
        start_final = start_fetched["final_url"]
        start_title = extract_readable(
            start_html, start_final)["title"]

    def _in_scope(entry_url: str) -> bool:
        return entry_url == start_canonical or is_same_book_url(
            entry_url, start_final)

    expansion = known_chapters is None
    if known_chapters is not None:
        ordered, seen_known = [], set()
        for entry in known_chapters:
            entry_url = canonicalize_url(
                entry.get("url", "") if isinstance(entry, dict)
                else str(entry))
            if not entry_url or entry_url in seen_known:
                continue
            if not _in_scope(entry_url):
                session.warnings.append(
                    f"Ignoring known chapter outside the book: "
                    f"{entry_url}")
                continue
            seen_known.add(entry_url)
            ordered.append({
                "title": (entry.get("title") or "")
                if isinstance(entry, dict) else "",
                "url": entry_url})
        if not ordered:
            ordered = [{"title": start_title, "url": start_canonical}]
    elif start_html:
        discovery = discover_chapter_links(start_html, start_final)
        ordered = _ordered_from_discovery(
            start_final, start_title, discovery["chapters"])
        if len(ordered) <= 1 and discovery["next"] \
                and discovery["next"]["url"] not in {
                    entry["url"] for entry in ordered}:
            ordered.append(dict(discovery["next"]))
    elif cache_order:
        ordered = [entry for entry in cache_order
                   if _in_scope(entry["url"])]
        if not ordered:
            ordered = [{"title": start_title, "url": start_canonical}]
        if len(ordered) == 1:
            session.warnings.append(
                "Start page was cached without HTML; chapter "
                "discovery was not possible beyond the cache")
    else:
        ordered = [{"title": start_title, "url": start_canonical}]

    chapters: list[dict] = []
    failures: list[dict] = []
    skipped: list[dict] = []
    seen_urls = {entry["url"] for entry in ordered}
    seen_finals: dict[str, str] = {}
    total_bytes = 0
    pages_fetched = 0
    cache_hits = 0
    truncated = len(ordered) > limit
    stopped = False

    def emit(event: dict) -> bool:
        if progress_callback is None:
            return True
        return progress_callback(event) is not False

    if not emit({"event": "discovered", "total": len(ordered),
                 "url": start, "final_url": start_final,
                 "chapters": [dict(entry) for entry in ordered]}):
        stopped = True
        ordered = []
    position = 0
    while position < len(ordered):
        if position >= limit:
            truncated = True
            break
        if total_bytes >= max_total_bytes and position:
            truncated = True
            break
        entry = ordered[position]
        position += 1
        chapter_url = entry["url"]
        link_title = entry.get("title") or ""
        if _NEXT_TEXT_RE.match(link_title) \
                or link_title.lower() in _UTILITY_TEXTS:
            link_title = ""
        content: dict | None = None
        status = "ok"
        chapter_html = ""
        is_start = chapter_url in {
            start_canonical, canonicalize_url(start_final)}
        if is_start and start_fetched is not None:
            extracted = extract_readable(start_html, start_final)
            content = {
                "title": _choose_title(link_title, extracted),
                "page_title": extracted["title"],
                "final_url": start_final,
                "blocks": extracted["blocks"],
                "text": extracted["text"],
                "bytes": int(start_fetched.get("bytes") or 0),
            }
            chapter_html = start_html
            pages_fetched += 1
        elif is_start and start_cached is not None:
            content = dict(start_cached)
            content["title"] = _choose_title(
                link_title,
                {"title": content["title"], "blocks": content["blocks"]})
            chapter_html = start_html
            status = "cached"
            cache_hits += 1
        else:
            cached = (_chapter_from_cache(cache_by_url[chapter_url],
                                          link_title)
                      if chapter_url in cache_by_url else None)
            if cached is not None:
                chapter_html = cached.pop("html", "")
                content = cached
                status = "cached"
                cache_hits += 1
            elif not session.robots_allowed(chapter_url):
                failures.append({
                    "index": position, "title": link_title,
                    "url": chapter_url,
                    "error": "robots.txt disallows fetching this "
                             "chapter"})
                if not emit({"event": "failure", "index": position,
                             "total": len(ordered), "url": chapter_url,
                             "title": link_title,
                             "error": failures[-1]["error"]}):
                    stopped = True
                    break
                continue
            else:
                try:
                    fetched = session.fetch_page(chapter_url)
                except Exception as exc:
                    failures.append({
                        "index": position, "title": link_title,
                        "url": chapter_url, "error": str(exc)})
                    if not emit({"event": "failure",
                                 "index": position,
                                 "total": len(ordered),
                                 "url": chapter_url,
                                 "title": link_title,
                                 "error": str(exc)}):
                        stopped = True
                        break
                    continue
                pages_fetched += 1
                if not is_same_book_url(fetched["final_url"],
                                        start_final):
                    failures.append({
                        "index": position, "title": link_title,
                        "url": chapter_url,
                        "error": "Redirected outside the book to "
                                 f"{fetched['final_url']}"})
                    if not emit({"event": "failure",
                                 "index": position,
                                 "total": len(ordered),
                                 "url": chapter_url,
                                 "title": link_title,
                                 "error": failures[-1]["error"]}):
                        stopped = True
                        break
                    continue
                extracted = extract_readable(
                    fetched["html"], fetched["final_url"])
                content = {
                    "title": _choose_title(link_title, extracted),
                    "page_title": extracted["title"],
                    "final_url": fetched["final_url"],
                    "blocks": extracted["blocks"],
                    "text": extracted["text"],
                    "bytes": int(fetched.get("bytes") or 0),
                }
                chapter_html = fetched["html"]
        final_canonical = canonicalize_url(content["final_url"])
        if final_canonical in seen_finals \
                and seen_finals[final_canonical] != chapter_url:
            skipped.append({
                "index": position, "title": content["title"],
                "url": chapter_url,
                "reason": "Redirects to already-crawled "
                          f"{content['final_url']}"})
            if not emit({"event": "skipped", "index": position,
                         "total": len(ordered), "url": chapter_url,
                         "title": content["title"],
                         "reason": skipped[-1]["reason"]}):
                stopped = True
                break
            continue
        seen_finals[final_canonical] = chapter_url
        total_bytes += int(content["bytes"] or 0)
        chapter = {
            "index": position,
            "title": content["title"] or link_title or start_title,
            "page_title": content["page_title"],
            "url": chapter_url,
            "final_url": content["final_url"],
            "blocks": content["blocks"],
            "text": content["text"],
            "bytes": int(content["bytes"] or 0),
            "status": status,
            "error": None,
        }
        chapters.append(chapter)
        if not chapter["blocks"]:
            session.warnings.append(
                f"No readable text extracted from {chapter_url}")
        if not emit({"event": "cached" if status == "cached"
                     else "chapter",
                     "index": position, "total": len(ordered),
                     "url": chapter_url, "title": chapter["title"],
                     "status": status}):
            stopped = True
            break
        if expansion and chapter_html:
            discovery = discover_chapter_links(
                chapter_html, content["final_url"])
            candidates: list[dict] = []
            nxt = discovery["next"]
            if nxt and nxt["url"] not in seen_urls:
                candidates.append(nxt)  # immediate successor first
            sidebar = discovery["chapters"]
            current_at = next(
                (i for i, item in enumerate(sidebar)
                 if item["url"] in {chapter_url, final_canonical}),
                None)
            later = sidebar[current_at + 1:] \
                if current_at is not None else sidebar
            candidates.extend(
                item for item in later if item["url"] not in seen_urls)
            for candidate in candidates:
                if candidate["url"] in seen_urls:
                    continue
                if len(ordered) >= limit:
                    truncated = True
                    continue
                # Next link goes immediately after this chapter;
                # sidebar chapters append in document order.
                if candidate is nxt:
                    ordered.insert(position, dict(candidate))
                else:
                    ordered.append(dict(candidate))
                seen_urls.add(candidate["url"])
        if total_bytes > max_total_bytes and position < len(ordered):
            truncated = True
            break
    if position < len(ordered):
        truncated = True
    result = {
        "title": start_title or (chapters[0]["title"] if chapters
                                 else ""),
        "url": start,
        "final_url": start_final,
        "chapters": chapters,
        "discovered": [
            {"index": index + 1, "title": entry.get("title") or "",
             "url": entry["url"]}
            for index, entry in enumerate(ordered)],
        "failures": failures,
        "skipped": skipped,
        "truncated": truncated,
        "stopped": stopped,
        "total_bytes": total_bytes,
        "pages_fetched": pages_fetched,
        "cache_hits": cache_hits,
        "warnings": session.warnings,
    }
    emit({"event": "done", "total": len(ordered),
          "chapters": len(chapters), "failures": len(failures),
          "truncated": truncated, "stopped": stopped})
    return result


def crawl_result_to_website_data(result: dict) -> dict:
    """Flatten a crawl result to the single-page website.json shape
    ({title, url, final_url, blocks, text}) plus chapter metadata.

    Each crawled chapter becomes one level-1 heading followed by its
    blocks with inner headings demoted to level 3, so the existing
    segment_website(blocks, title, source_language) yields exactly one
    pipeline chapter per crawled chapter. Failed chapters are absent
    (see result["failures"]); the coordinator should surface them.
    """
    blocks: list[dict] = []
    for chapter in result.get("chapters", []):
        title = chapter.get("title") or f"Chapter {chapter['index']}"
        blocks.append({"kind": "heading", "level": 1, "text": title})
        for block in chapter.get("blocks", []):
            if block["kind"] == "heading" \
                    and block["text"].strip().lower() \
                    == title.strip().lower():
                continue  # chapter title repeated as its own heading
            if block["kind"] == "heading":
                blocks.append({"kind": "heading", "level": 3,
                               "text": block["text"]})
            else:
                blocks.append({"kind": "paragraph", "level": 0,
                               "text": block["text"]})
    return {
        "title": result.get("title") or "",
        "url": result.get("url") or "",
        "final_url": result.get("final_url") or "",
        "blocks": blocks,
        "text": "\n\n".join(block["text"] for block in blocks),
        "chapters": [
            {"index": chapter["index"], "title": chapter.get("title"),
             "url": chapter.get("url"),
             "final_url": chapter.get("final_url")}
            for chapter in result.get("chapters", [])],
    }
