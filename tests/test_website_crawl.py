import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.website import (
    canonicalize_url, crawl_result_to_website_data,
    crawl_website_chapters, discover_chapter_links,
    is_same_book_url, preview_website_chapters, segment_website)


def public_dns(host, port=None, *a, **k):
    return [(2, 1, 6, "", ("93.184.216.34", port or 443))]


def page(title, body="", sidebar="", extra=""):
    return (f"<html><head><title>{title}</title></head><body>"
            f"<header><nav><a href='/'>Home</a>"
            f"<a href='/blog/'>Blog</a></nav></header>"
            f"{sidebar}<main><h1>{title}</h1>{body}</main>{extra}"
            f"</body></html>")


def sidebar(*links):
    items = "".join(
        f"<li><a href='{href}'>{text}</a></li>" for href, text in links)
    return f"<aside class='sidebar'><ul>{items}</ul></aside>"


BOOK_SIDEBAR = sidebar(
    ("/book/chapter-1.html", "Chapter 1: Beginning"),
    ("/book/chapter-2.html", "Chapter 2: Journey"),
    ("/book/chapter-3.html", "Chapter 3: Return"),
    # duplicates of chapter 1 in other canonical forms
    ("/book/chapter-1.html#top", "Chapter 1"),
    ("/book/chapter-1.html?utm_source=share", "Chapter 1"),
    # unrelated site section, other host, private address, utility
    ("/blog/chapter-9.html", "Chapter 9: Blog Post"),
    ("https://other.example.com/book/chapter-4.html", "Chapter 4"),
    ("http://127.0.0.1/book/chapter-5.html", "Chapter 5"),
    ("/book/login", "Login"),
)


def book_pages():
    return {
        "https://example.com/book/": page(
            "River Book", "<p>About this book and its story.</p>",
            BOOK_SIDEBAR),
        "https://example.com/book/chapter-1.html": page(
            "Chapter 1: Beginning",
            "<p>The river began in the hills above the village.</p>",
            BOOK_SIDEBAR,
            "<a rel='next' href='/book/chapter-2.html'>Next chapter</a>"),
        "https://example.com/book/chapter-2.html": page(
            "Chapter 2: Journey",
            "<p>The journey followed the river to the sea.</p>",
            BOOK_SIDEBAR),
        "https://example.com/book/chapter-3.html": page(
            "Chapter 3: Return",
            "<p>At last the travellers returned home again.</p>",
            BOOK_SIDEBAR),
    }


class FakeFetcher:
    """fetcher(url) -> {html, final_url, bytes}; robots.txt 404s
    unless a body is given. Records every URL it is asked for."""

    def __init__(self, pages, robots=None, failures=None):
        self.pages = pages
        self.robots = robots
        self.failures = failures or {}
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        if url.endswith("/robots.txt"):
            if self.robots is None:
                raise ValueError("Website returned HTTP 404")
            return self.robots
        if url in self.failures:
            raise ValueError(self.failures[url])
        html = self.pages[url]  # KeyError = test asked for a bad URL
        return {"html": html, "final_url": url,
                "bytes": len(html.encode("utf-8"))}

    def chapter_calls(self):
        return [c for c in self.calls if not c.endswith("/robots.txt")]


class CrawlTestCase(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch(
            "telugu_book.website.socket.getaddrinfo",
            side_effect=public_dns)
        patcher.start()
        self.addCleanup(patcher.stop)


class CanonicalAndGuardTests(CrawlTestCase):
    def test_canonicalize_url(self):
        self.assertEqual(
            canonicalize_url(
                "HTTPS://Example.COM:443/book//chapter-1.html"
                "?utm_source=x&b=2&a=1#frag"),
            "https://example.com/book/chapter-1.html?a=1&b=2")
        self.assertEqual(
            canonicalize_url("https://example.com/book/index.html"),
            "https://example.com/book")
        self.assertEqual(
            canonicalize_url("https://example.com/book/"),
            canonicalize_url("https://example.com/book"))
        # Meaningful query addressing stays distinct.
        self.assertNotEqual(
            canonicalize_url("https://example.com/read?chapter=1"),
            canonicalize_url("https://example.com/read?chapter=2"))

    def test_same_book_guard(self):
        start = "https://example.com/books/mybook/chapter-1.html"
        self.assertTrue(is_same_book_url(
            "https://example.com/books/mybook/chapter-2.html", start))
        self.assertTrue(is_same_book_url(
            "https://www.example.com/books/mybook/chapter-2.html",
            start))
        self.assertFalse(is_same_book_url(
            "https://example.com/books/otherbook/chapter-1.html",
            start))
        self.assertFalse(is_same_book_url(
            "https://example.com/blog/post.html", start))
        self.assertFalse(is_same_book_url(
            "https://other.example.com/books/mybook/chapter-2.html",
            start))
        self.assertFalse(is_same_book_url(
            "https://user:pass@example.com/books/mybook/ch-2.html",
            start))


class DiscoveryTests(CrawlTestCase):
    def test_sidebar_discovery_order_dedupe_and_guards(self):
        found = discover_chapter_links(
            book_pages()["https://example.com/book/"],
            "https://example.com/book/")
        self.assertEqual(
            [c["url"] for c in found["chapters"]],
            ["https://example.com/book/chapter-1.html",
             "https://example.com/book/chapter-2.html",
             "https://example.com/book/chapter-3.html"])
        self.assertEqual(found["chapters"][0]["title"],
                         "Chapter 1: Beginning")

    def test_index_list_plain_titles_in_main(self):
        html = page("Story Index", "<ul>"
                    "<li><a href='/story/beginning'>The Beginning</a></li>"
                    "<li><a href='/story/middle'>The Middle</a></li>"
                    "<li><a href='/story/ending'>The Ending</a></li>"
                    "</ul><p>See also <a href='/story/notes'>notes</a>"
                    " about the story and its author.</p>")
        found = discover_chapter_links(
            html, "https://example.com/story/")
        self.assertEqual(
            [c["title"] for c in found["chapters"]],
            ["The Beginning", "The Middle", "The Ending"])


class PreviewTests(CrawlTestCase):
    def test_preview_sidebar_fetches_no_chapters(self):
        fetcher = FakeFetcher(book_pages())
        preview = preview_website_chapters(
            "https://example.com/book/", fetcher=fetcher, delay=0)
        self.assertEqual(preview["title"], "River Book")
        self.assertEqual(
            [c["title"] for c in preview["chapters"]],
            ["Chapter 1: Beginning", "Chapter 2: Journey",
             "Chapter 3: Return"])
        self.assertFalse(preview["truncated"])
        # Only robots.txt + the index page were fetched.
        self.assertEqual(fetcher.chapter_calls(),
                         ["https://example.com/book/"])
        for chapter in preview["chapters"]:
            self.assertNotIn("blocks", chapter)
            self.assertNotIn("text", chapter)

    def test_preview_next_chain_titles_only(self):
        pages = {
            "https://example.com/novel/chapter-1": page(
                "Chapter 1", "<p>First part of the novel text.</p>",
                extra="<a href='/novel/chapter-2'>Next chapter »</a>"),
            "https://example.com/novel/chapter-2": page(
                "Chapter 2", "<p>Second part of the novel text.</p>",
                extra="<a href='/novel/chapter-1'>Previous chapter</a>"
                      "<a rel='next' href='/novel/chapter-3'>Next</a>"),
            "https://example.com/novel/chapter-3": page(
                "Chapter 3", "<p>Third part of the novel text.</p>",
                extra="<a href='/novel/chapter-2'>Previous</a>"),
        }
        fetcher = FakeFetcher(pages)
        preview = preview_website_chapters(
            "https://example.com/novel/chapter-1",
            fetcher=fetcher, delay=0)
        self.assertEqual([c["title"] for c in preview["chapters"]],
                         ["Chapter 1", "Chapter 2", "Chapter 3"])


class CrawlTests(CrawlTestCase):
    def test_crawl_sidebar_book_in_order(self):
        fetcher = FakeFetcher(book_pages())
        events = []
        result = crawl_website_chapters(
            "https://example.com/book/", fetcher=fetcher, delay=0,
            progress_callback=events.append)
        self.assertEqual(result["title"], "River Book")
        self.assertEqual(
            [c["title"] for c in result["chapters"]],
            ["Chapter 1: Beginning", "Chapter 2: Journey",
             "Chapter 3: Return"])
        self.assertIn("river began", result["chapters"][0]["text"])
        self.assertTrue(result["chapters"][0]["blocks"])
        self.assertEqual(result["failures"], [])
        self.assertFalse(result["truncated"])
        # Index fetched once, each chapter once, nothing else.
        self.assertEqual(len(fetcher.chapter_calls()), 4)
        self.assertEqual(events[0]["event"], "discovered")
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(
            [e["index"] for e in events if e["event"] == "chapter"],
            [1, 2, 3])

    def test_crawl_from_middle_chapter_uses_sidebar_order(self):
        fetcher = FakeFetcher(book_pages())
        result = crawl_website_chapters(
            "https://example.com/book/chapter-2.html",
            fetcher=fetcher, delay=0)
        self.assertEqual([c["index"] for c in result["chapters"]],
                         [1, 2, 3])
        self.assertEqual(result["chapters"][1]["title"],
                         "Chapter 2: Journey")
        # Start chapter page is reused, not refetched.
        self.assertEqual(
            fetcher.chapter_calls().count(
                "https://example.com/book/chapter-2.html"), 1)

    def test_crawl_next_link_chain_with_cycle_guard(self):
        pages = {
            "https://example.com/novel/chapter-1": page(
                "Chapter 1", "<p>First part of the novel text.</p>",
                extra="<a href='/novel/chapter-2'>Next chapter »</a>"),
            "https://example.com/novel/chapter-2": page(
                "Chapter 2", "<p>Second part of the novel text.</p>",
                extra="<a href='/novel/chapter-1'>Previous chapter</a>"
                      "<a rel='next' href='/novel/chapter-3'>Next</a>"),
            "https://example.com/novel/chapter-3": page(
                "Chapter 3", "<p>Third part of the novel text.</p>",
                extra="<a href='/novel/chapter-1'>Next chapter</a>"),
        }
        result = crawl_website_chapters(
            "https://example.com/novel/chapter-1",
            fetcher=FakeFetcher(pages), delay=0)
        self.assertEqual([c["title"] for c in result["chapters"]],
                         ["Chapter 1", "Chapter 2", "Chapter 3"])

    def test_limits_max_chapters_pages_and_bytes(self):
        result = crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(book_pages()), delay=0, max_chapters=2)
        self.assertEqual(len(result["chapters"]), 2)
        self.assertTrue(result["truncated"])

        result = crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(book_pages()), delay=0, max_pages=1)
        self.assertEqual(len(result["chapters"]), 1)
        self.assertTrue(result["truncated"])

        pages = book_pages()
        one = len(pages["https://example.com/book/chapter-1.html"]
                  .encode("utf-8"))
        result = crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(pages), delay=0,
            # The chapter that crosses the cap is kept; later
            # chapters are not fetched.
            max_total_bytes=one - 10)
        self.assertEqual(len(result["chapters"]), 1)
        self.assertTrue(result["truncated"])

    def test_chapter_failure_tolerated_first_page_fatal(self):
        fetcher = FakeFetcher(
            book_pages(),
            failures={"https://example.com/book/chapter-2.html":
                      "Website returned HTTP 500"})
        result = crawl_website_chapters(
            "https://example.com/book/", fetcher=fetcher, delay=0)
        self.assertEqual([c["index"] for c in result["chapters"]],
                         [1, 3])
        self.assertEqual(len(result["failures"]), 1)
        self.assertEqual(result["failures"][0]["index"], 2)
        self.assertIn("500", result["failures"][0]["error"])

        fetcher = FakeFetcher(
            book_pages(),
            failures={"https://example.com/book/":
                      "Website returned HTTP 503"})
        with self.assertRaises(ValueError):
            crawl_website_chapters(
                "https://example.com/book/", fetcher=fetcher, delay=0)

    def test_politeness_delay_between_requests(self):
        waits = []
        crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(book_pages()), delay=0.25,
            sleeper=waits.append)
        # robots + index + 3 chapters = 5 requests, 4 pauses.
        self.assertEqual(waits, [0.25] * 4)


class RobotsAndSsrfTests(CrawlTestCase):
    def test_robots_disallow_chapter_skipped_not_fatal(self):
        fetcher = FakeFetcher(
            book_pages(),
            robots="User-agent: *\nDisallow: /book/chapter-2.html\n")
        result = crawl_website_chapters(
            "https://example.com/book/", fetcher=fetcher, delay=0)
        self.assertEqual([c["index"] for c in result["chapters"]],
                         [1, 3])
        self.assertIn("robots.txt", result["failures"][0]["error"])
        self.assertNotIn("https://example.com/book/chapter-2.html",
                         fetcher.calls)

        preview = preview_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(
                book_pages(),
                robots="User-agent: *\n"
                       "Disallow: /book/chapter-2.html\n"),
            delay=0)
        self.assertEqual([c["index"] for c in preview["chapters"]],
                         [1, 2])
        self.assertEqual(len(preview["skipped"]), 1)

    def test_robots_disallow_start_and_crawl_delay(self):
        fetcher = FakeFetcher(
            book_pages(), robots="User-agent: *\nDisallow: /book/\n")
        with self.assertRaisesRegex(ValueError, "robots.txt"):
            crawl_website_chapters(
                "https://example.com/book/", fetcher=fetcher, delay=0)
        self.assertEqual(fetcher.chapter_calls(), [])

        waits = []
        crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(
                book_pages(),
                robots="User-agent: *\nCrawl-delay: 2\n"),
            delay=0, sleeper=waits.append)
        self.assertTrue(waits and all(w == 2 for w in waits))

    def test_ssrf_private_start_never_reaches_fetcher(self):
        fetcher = FakeFetcher(book_pages())
        for bad in ("http://127.0.0.1/book/", "http://localhost/book/",
                    "http://10.0.0.5/book/", "file:///etc/passwd"):
            with self.assertRaises(ValueError, msg=bad):
                crawl_website_chapters(bad, fetcher=fetcher, delay=0)
        self.assertEqual(fetcher.calls, [])

    def test_ssrf_private_dns_chapter_recorded(self):
        def dns(host, port=None, *a, **k):
            ip = "169.254.169.254" if host == "evil.example.com" \
                else "93.184.216.34"
            return [(2, 1, 6, "", (ip, port or 443))]

        pages = book_pages()
        evil_sidebar = sidebar(
            ("/book/chapter-1.html", "Chapter 1: Beginning"),
            ("https://evil.example.com/book/chapter-2.html",
             "Chapter 2: Journey"))
        pages["https://example.com/book/"] = page(
            "River Book", "<p>About this book.</p>", evil_sidebar)
        pages["https://example.com/book/chapter-1.html"] = page(
            "Chapter 1: Beginning",
            "<p>The river began in the hills above the village.</p>",
            evil_sidebar)
        fetcher = FakeFetcher(pages)
        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=dns):
            result = crawl_website_chapters(
                "https://example.com/book/", fetcher=fetcher, delay=0)
        # The private-resolving host is a different host, so the link
        # is excluded at discovery and never fetched.
        self.assertEqual(len(result["chapters"]), 1)
        self.assertFalse(any("evil" in call for call in fetcher.calls))


class ResumeTests(CrawlTestCase):
    def test_resume_cache_reuses_fetched_chapters(self):
        first = crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(book_pages()), delay=0, max_chapters=2)
        self.assertEqual(len(first["chapters"]), 2)

        fetcher = FakeFetcher(book_pages())
        events = []
        result = crawl_website_chapters(
            "https://example.com/book/", fetcher=fetcher, delay=0,
            cache=first["chapters"],
            known_chapters=[
                {"title": "Chapter 1: Beginning",
                 "url": "https://example.com/book/chapter-1.html"},
                {"title": "Chapter 2: Journey",
                 "url": "https://example.com/book/chapter-2.html"},
                {"title": "Chapter 3: Return",
                 "url": "https://example.com/book/chapter-3.html"}],
            progress_callback=events.append)
        self.assertEqual([c["status"] for c in result["chapters"]],
                         ["cached", "cached", "ok"])
        self.assertEqual(result["cache_hits"], 2)
        # Only the missing chapter is fetched (plus the index page,
        # which was not in the cache).
        self.assertEqual(
            [c for c in fetcher.chapter_calls()
             if "chapter" in c],
            ["https://example.com/book/chapter-3.html"])
        self.assertEqual(
            [e["event"] for e in events
             if e["event"] in {"chapter", "cached"}],
            ["cached", "cached", "chapter"])

    def test_resume_with_cached_index_skips_start_fetch(self):
        first = crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(book_pages()), delay=0)
        cache = {c["url"]: c for c in first["chapters"]}
        cache["https://example.com/book"] = {
            "title": "River Book", "url": "https://example.com/book",
            "blocks": [], "text": ""}
        fetcher = FakeFetcher(book_pages())
        result = crawl_website_chapters(
            "https://example.com/book/", fetcher=fetcher, delay=0,
            cache=cache, known_chapters=first["discovered"])
        self.assertEqual(result["cache_hits"], 3)
        self.assertEqual(fetcher.chapter_calls(), [])
        self.assertEqual(result["title"], "River Book")

    def test_progress_callback_can_stop_gracefully(self):
        def stop_after_first(event):
            return event.get("event") != "chapter"

        result = crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(book_pages()), delay=0,
            progress_callback=stop_after_first)
        self.assertTrue(result["stopped"])
        self.assertEqual(len(result["chapters"]), 1)


class OpenerAndEdgeTests(CrawlTestCase):
    def test_opener_path_robots_and_pages(self):
        pages = book_pages()

        class Response:
            def __init__(self, body, content_type):
                self._body = io.BytesIO(body)
                self.status = 200
                self.headers = {"Content-Type": content_type}

            def read(self, n=-1):
                return self._body.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def opener(request, timeout=None):
            if request.full_url.endswith("/robots.txt"):
                return Response(b"User-agent: *\nDisallow: /private/\n",
                                "text/plain")
            return Response(pages[request.full_url].encode(),
                            "text/html; charset=utf-8")

        result = crawl_website_chapters(
            "https://example.com/book/", opener=opener, delay=0)
        self.assertEqual(len(result["chapters"]), 3)
        self.assertEqual(result["failures"], [])

    def test_start_chapter_missing_from_sidebar_inserted_by_number(self):
        partial = sidebar(
            ("/book/chapter-1.html", "Chapter 1: Beginning"),
            ("/book/chapter-3.html", "Chapter 3: Return"))
        pages = book_pages()
        pages["https://example.com/book/chapter-2.html"] = page(
            "Chapter 2: Journey",
            "<p>The journey followed the river to the sea.</p>",
            partial)
        result = crawl_website_chapters(
            "https://example.com/book/chapter-2.html",
            fetcher=FakeFetcher(pages), delay=0)
        self.assertEqual(
            [c["title"] for c in result["chapters"]],
            ["Chapter 1: Beginning", "Chapter 2: Journey",
             "Chapter 3: Return"])

    def test_query_addressed_chapters_discovered(self):
        html = page("Query Book", "<p>Intro.</p>", sidebar(
            ("/book/read.php?chapter=1", "Chapter 1"),
            ("/book/read.php?chapter=2", "Chapter 2")))
        found = discover_chapter_links(
            html, "https://example.com/book/")
        self.assertEqual(
            [c["url"] for c in found["chapters"]],
            ["https://example.com/book/read.php?chapter=1",
             "https://example.com/book/read.php?chapter=2"])


class FlattenTests(CrawlTestCase):
    def test_crawl_result_to_website_data(self):
        result = crawl_website_chapters(
            "https://example.com/book/",
            fetcher=FakeFetcher(book_pages()), delay=0)
        data = crawl_result_to_website_data(result)
        headings = [b for b in data["blocks"] if b["kind"] == "heading"]
        self.assertEqual(
            [(h["level"], h["text"]) for h in headings],
            [(1, "Chapter 1: Beginning"), (1, "Chapter 2: Journey"),
             (1, "Chapter 3: Return")])
        self.assertIn("river began", data["text"])
        self.assertEqual(len(data["chapters"]), 3)
        chapters, verses = segment_website(
            data["blocks"], data["title"], "english")
        self.assertEqual(len(chapters), 3)
        self.assertEqual([v.chapter_index for v in verses], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
