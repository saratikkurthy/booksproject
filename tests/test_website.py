import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline, web
from telugu_book.config import Config
from telugu_book.web import INDEX_HTML, JobManager, _options_from
from telugu_book.website import (
    assert_public_url, detect_source_language, extract_readable,
    fetch_website, segment_website)

FIXTURE_HTML = """<!DOCTYPE html><html><head><title>River Story</title>
<style>p{color:red}</style><script>alert(1)</script></head><body>
<header><p>Site header chrome</p></header>
<nav><ul><li>Home</li><li>About</li></ul></nav>
<main>
<h1>River Story</h1>
<p>The river flowed through the village and people gathered on its
bank every morning to begin their work.</p>
<h2>The Journey</h2>
<p>A second paragraph follows here with more of the story.</p>
<ul><li>First point about the journey</li>
<li>Second point about the journey</li></ul>
<h3>Details</h3>
<p>Detail paragraph inside the journey chapter.</p>
<div class="cookie-banner"><p>Accept cookies please</p></div>
</main>
<aside><p>Sidebar promo text</p></aside>
<footer><p>Copyright footer</p></footer>
</body></html>"""

DEVANAGARI_HTML = """<html><head><title>नदी कथा</title></head><body><main>
<h1>नदी कथा</h1>
<p>नदी गाँव के बीच से बहती थी और लोग हर सुबह उसके किनारे इकट्ठा होते थे।</p>
<h2>यात्रा</h2>
<p>दूसरा अनुच्छेद यहाँ कहानी को आगे बढ़ाता है।</p>
</main></body></html>"""

SANSKRIT_HTML = """<html><head><title>श्लोकाः</title></head><body><main>
<h2>प्रथमोऽध्यायः</h2>
<p>धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः। मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय॥१॥</p>
<p>दृष्ट्वा तु पाण्डवानीकं व्यूढं दुर्योधनस्तदा। आचार्यमुपसङ्गम्य राजा वचनमब्रवीत्॥२॥</p>
</main></body></html>"""


class FakeResponse:
    def __init__(self, body=b"", status=200, headers=None, url=""):
        self._body = io.BytesIO(body)
        self.status = status
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}
        self._url = url

    def read(self, n=-1):
        return self._body.read(n)

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def public_dns(host, port=None, *a, **k):
    return [(2, 1, 6, "", ("93.184.216.34", port or 443))]


class ExtractionTests(unittest.TestCase):
    def test_extract_strips_chrome_keeps_structure(self):
        data = extract_readable(FIXTURE_HTML, "https://example.com/story")
        self.assertEqual(data["title"], "River Story")
        texts = [b["text"] for b in data["blocks"]]
        joined = "\n".join(texts)
        self.assertIn("river flowed", joined)
        self.assertIn("First point", joined)
        for chrome in ("Site header", "Home", "cookies", "Sidebar",
                       "Copyright", "alert"):
            self.assertNotIn(chrome, joined)
        headings = [b for b in data["blocks"] if b["kind"] == "heading"]
        self.assertEqual([h["text"] for h in headings],
                         ["The Journey", "Details"])

    def test_detect_language(self):
        self.assertEqual(detect_source_language("नदी गाँव के बीच"), "hindi")
        self.assertEqual(detect_source_language("The river flowed"), "english")

    def test_segment_prose_chapters_and_paragraphs(self):
        data = extract_readable(FIXTURE_HTML, "https://example.com/story")
        chapters, verses = segment_website(
            data["blocks"], data["title"], "english")
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[1].title_source, "The Journey")
        self.assertTrue(all(v.kind == "paragraph" for v in verses))
        # intro para + journey para + 2 list items + Details + detail para
        self.assertEqual(len(verses), 6)
        self.assertEqual(verses[0].chapter_index, 1)
        self.assertEqual(verses[-1].chapter_index, 2)

    def test_segment_sanskrit_verse_mode(self):
        data = extract_readable(SANSKRIT_HTML, "https://example.com/s")
        chapters, verses = segment_website(
            data["blocks"], data["title"], "sanskrit")
        self.assertEqual(len(chapters), 1)
        self.assertEqual(len(verses), 2)
        self.assertTrue(all(v.kind == "verse" for v in verses))
        self.assertIn("धर्मक्षेत्रे", verses[0].devanagari)


class FetchGuardTests(unittest.TestCase):
    def test_ssrf_guards(self):
        for bad in ("http://localhost/admin", "http://127.0.0.1/x",
                    "http://10.0.0.5/x", "http://192.168.1.1/x",
                    "http://[::1]/x", "file:///etc/passwd",
                    "https://user:pass@example.com/x",
                    "http://printer.local/x"):
            with self.assertRaises(ValueError, msg=bad):
                assert_public_url(bad)
        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=lambda h, p=None, *a, **k:
                        [(2, 1, 6, "", ("169.254.169.254", 80))]):
            with self.assertRaises(ValueError):
                assert_public_url("https://metadata.example.com/")

    def test_fetch_redirect_revalidated_and_size_capped(self):
        calls = []

        def opener(request, timeout=None):
            calls.append(request.full_url)
            if "old" in request.full_url:
                return FakeResponse(
                    status=302,
                    headers={"Location": "https://example.com/new"},
                    url=request.full_url)
            return FakeResponse(FIXTURE_HTML.encode(), url=request.full_url)

        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            fetched = fetch_website("https://example.com/old", opener=opener)
        self.assertEqual(fetched["final_url"], "https://example.com/new")
        self.assertIn("River Story", fetched["html"])
        self.assertEqual(len(calls), 2)

        def redirect_private(request, timeout=None):
            return FakeResponse(
                status=302, headers={"Location": "http://127.0.0.1/admin"},
                url=request.full_url)

        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            with self.assertRaises(ValueError):
                fetch_website("https://example.com/old",
                              opener=redirect_private)

        def big(request, timeout=None):
            return FakeResponse(b"x" * 100, url=request.full_url)

        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            with self.assertRaises(ValueError):
                fetch_website("https://example.com/big", opener=big,
                              max_bytes=10)


class WebsiteFakeLLM:
    total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

    def generate(self, system, prompt, json_mode=False, temperature=0.2,
                 max_tokens=None, context_tokens=None, images=None):
        if "chapter heading" in prompt:
            return "ప్రయాణం"
        if "strict" in prompt and "editor" in prompt:
            return prompt.split("Draft Telugu translation:")[-1].strip()
        return "ఇది తెలుగు అనువాదం."


def run_website(tmp, html, source_language="auto", max_verses=None):
    root = Path(tmp)
    data = extract_readable(html, "https://example.com/story")
    data.update({"url": "https://example.com/story",
                 "final_url": "https://example.com/story"})
    extraction = root / "website.json"
    extraction.write_text(json.dumps(data, ensure_ascii=False),
                          encoding="utf-8")
    config = Config(
        input_website=extraction,
        website_url="https://example.com/story",
        output_dir=root / "output", source_language=source_language,
        images=False, workers=2, introduction="పరిచయం.",
        max_verses=max_verses)
    captured = {}
    originals = {name: getattr(pipeline, name) for name in (
        "build_docx", "convert_docx_to_pdf", "pdf_outline_pages")}
    pipeline.build_docx = lambda chapters, verses, *a, **k: captured.update(
        chapters=chapters, verses=verses, kwargs=k)
    pipeline.convert_docx_to_pdf = lambda *a, **k: None
    pipeline.pdf_outline_pages = lambda _p: {}
    try:
        report = pipeline.run_pipeline(config, llm=WebsiteFakeLLM())
    finally:
        for name, value in originals.items():
            setattr(pipeline, name, value)
    return report, captured, root, config


class WebsitePipelineTests(unittest.TestCase):
    def test_auto_english_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, captured, root, config = run_website(tmp, FIXTURE_HTML)
            self.assertEqual(report["source_type"], "website")
            self.assertEqual(report["website_url"],
                             "https://example.com/story")
            self.assertEqual(report["source_language"], "english")
            self.assertEqual(report["chapters"], 2)
            self.assertEqual(report["paragraphs_found"], 6)
            self.assertTrue(all(v.translation
                                for v in captured["verses"]))
            self.assertEqual(config.title, "River Story")
            self.assertIn("Source website: https://example.com/story",
                          config.source_note)
            self.assertTrue((root / "output"
                             / "telugu-book.extracted.txt").exists())
            checkpoint = root / "output" / ".checkpoint-telugu-book"
            saved = json.loads((checkpoint / "verses" / "v000001.json")
                               .read_text(encoding="utf-8"))
            self.assertIn("river", saved["source_text"])

    def test_auto_devanagari_is_hindi_and_max_paragraphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, captured, _root, _cfg = run_website(
                tmp, DEVANAGARI_HTML, max_verses=1)
            self.assertEqual(report["source_language"], "hindi")
            self.assertEqual(report["paragraphs_found"], 1)

    def test_auto_rejected_for_pdf(self):
        with self.assertRaises(ValueError):
            Config(source_language="auto").validate()


class WebsiteWebTests(unittest.TestCase):
    def test_ui_and_options(self):
        self.assertIn('id="tabWebsite"', INDEX_HTML)
        self.assertIn('id="websiteUrl"', INDEX_HTML)
        self.assertIn('value="auto"', INDEX_HTML)
        self.assertEqual(
            _options_from({"source_language": "auto"})["source_language"],
            "auto")

    def test_website_job_fetch_checkpoint_and_resume(self):
        configs = []

        def fake_runner(config, progress_callback=None):
            configs.append(config)
            return {"pages_processed": [1], "chapters": 2,
                    "verses_found": 6, "unreadable_verses": 0,
                    "failed_verses": 0, "images_generated_or_reused": 0,
                    "images_skipped": 0}

        fetched = {"url": "https://example.com/story",
                   "final_url": "https://example.com/story",
                   "html": FIXTURE_HTML, "content_type": "text/html",
                   "bytes": len(FIXTURE_HTML)}
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), pipeline_runner=fake_runner)
            options = _options_from({"source_language": "auto",
                                     "sample": True,
                                     "model": "gemma4:31b"})
            # Sample pages default is cleared for website in the handler;
            # here simulate the stored options after that adjustment.
            options["pages"] = None
            options["max_verses"] = 12
            job = manager.create_job(
                options, {"type": "website",
                          "url": "https://example.com/story",
                          "name": "https://example.com/story",
                          "title": "Telugu Book"})
            with mock.patch.object(web, "fetch_website",
                                   return_value=fetched) as fetch:
                manager._process(job, None)
                manager._process(job, None)  # resume: no refetch
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(job["status"], "done")
            self.assertEqual(job["title"], "River Story")
            self.assertIn("Source website:", job["options"]["source_note"])
            self.assertTrue(all(c.is_website for c in configs))
            self.assertTrue(all(c.input_pdf is None for c in configs))
            downloads = {d["name"] for d in manager._downloads(job)}
            self.assertIn("source.html", downloads)
            with self.assertRaises(ValueError):
                manager.add_pages(job, "2-3")


if __name__ == "__main__":
    unittest.main()
