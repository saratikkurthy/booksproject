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
