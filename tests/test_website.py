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

TELUGU_HTML = """<html><head><title>Chitti Pannam - Telugu | Vaidika Vignanam</title></head><body>
<div class="menu"><a href="/">Home</a> <a href="/a">Stotras</a>
<a href="/b">Vedas</a> <a href="/c">Upanishads</a></div>
<div><span>(కృష్ణయజుర్వేదీయ తైత్తిరీయారణ్యకే తృతీయ ప్రపాఠకః)</span><br>
హరిః ఓమ్ । తచ్ఛంయోరావృణీమహే ।<br>
గాతుం యజ్ఞాయ । శం నో అస్తు ద్విపదే ॥<br>
ఓం చిత్తిస్స్రుక్ । చిత్తమాజ్యమ్ । వాగ్వేదిః ॥ 1 ॥<br>
అధ్వర్యుః పంచ చ ॥ 1 ॥<br>
<section><span>పృథివీ హోతా । ద్యౌరధ్వర్యుః ॥ 2 ॥</span></section>
ధర్మక్షేత్రే కురుక్షేత్రే సమవేతా యుయుత్సవః ॥ ౩ ॥<br>
ధర్మక్షేత్రే కురుక్షేత్రే సమవేతా యుయుత్సవః ॥ ౩ ॥</div>
<div class="menu"><a href="/">Home</a> <a href="/a">Stotras</a>
<a href="/b">Vedas</a> <a href="/c">Upanishads</a></div>
</body></html>"""

SANSKRIT_HTML = """<html><head><title>श्लोकाः</title></head><body><main>
<h2>प्रथमोऽध्यायः</h2>
<p>धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः। मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय॥१॥</p>
<p>दृष्ट्वा तु पाण्डवानीकं व्यूढं दुर्योधनस्तदा। आचार्यमुपसङ्गम्य राजा वचनमब्रवीत्॥२॥</p>
</main></body></html>"""


DETAILED_BHAVAM = " ".join(
    [f"భావవివరణపదం{i}" for i in range(90)]) + "."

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


    def test_extract_telugu_div_br_no_p_tags(self):
        data = extract_readable(
            TELUGU_HTML, "https://vignanam.org/telugu/chitti-pannam.html")
        self.assertGreater(len(data["blocks"]), 0)
        joined = "\n".join(b["text"] for b in data["blocks"])
        self.assertIn("చిత్తిస్స్రుక్", joined)
        self.assertIn("పృథివీ హోతా", joined)
        for chrome in ("Home", "Stotras", "Upanishads"):
            self.assertNotIn(chrome, joined)
        # Repeated verse (refrain) is content, not nav duplication.
        self.assertEqual(joined.count("ధర్మక్షేత్రే"), 2)
        self.assertEqual(detect_source_language(data["text"]), "telugu")

    def test_segment_telugu_website_verses(self):
        data = extract_readable(
            TELUGU_HTML, "https://vignanam.org/telugu/chitti-pannam.html")
        chapters, verses = segment_website(
            data["blocks"], data["title"], "telugu")
        self.assertEqual(len(chapters), 1)
        self.assertIn("ప్రపాఠకః", chapters[0].subtitle_telugu)
        self.assertGreaterEqual(len(verses), 5)
        self.assertTrue(all(v.source_language == "telugu"
                            for v in verses))
        self.assertTrue(all(v.source_text == v.telugu for v in verses))
        self.assertIn("చిత్తిస్స్రుక్", verses[1].source_text)
        numbers = [int(v.number) for v in verses]
        self.assertEqual(numbers, sorted(set(numbers)))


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


    def test_fetch_202_with_html_body_and_browser_headers(self):
        seen = {}

        def opener(request, timeout=None):
            seen.update({k.lower(): v for k, v in request.headers.items()})
            return FakeResponse(FIXTURE_HTML.encode(), status=202,
                                url=request.full_url)

        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            fetched = fetch_website(
                "https://vignanam.org/telugu/chitti-pannam.html",
                opener=opener, retry_delay=0)
        self.assertIn("River Story", fetched["html"])
        self.assertIn("Mozilla/5.0", seen["user-agent"])
        self.assertIn("text/html", seen["accept"])
        self.assertIn("te", seen["accept-language"])

    def test_fetch_202_empty_retries_once_then_succeeds(self):
        calls = []

        def opener(request, timeout=None):
            calls.append(request.full_url)
            if len(calls) == 1:
                return FakeResponse(b"", status=202,
                                    headers={"Content-Type": "text/html",
                                             "Retry-After": "1"},
                                    url=request.full_url)
            return FakeResponse(FIXTURE_HTML.encode(), status=200,
                                url=request.full_url)

        waits = []
        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            fetched = fetch_website("https://example.com/page",
                                    opener=opener, retry_delay=0,
                                    sleeper=waits.append)
        self.assertEqual(len(calls), 2)
        self.assertEqual(waits, [1])
        self.assertIn("River Story", fetched["html"])

    def test_fetch_202_challenge_retries_once_then_clear_error(self):
        calls = []
        challenge = (b"<html><head><title>Just a moment...</title></head>"
                     b"<body>Checking your browser before accessing."
                     b"</body></html>")

        def opener(request, timeout=None):
            calls.append(request.full_url)
            return FakeResponse(challenge, status=202,
                                url=request.full_url)

        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            with self.assertRaisesRegex(ValueError, "bot-check"):
                fetch_website("https://example.com/page", opener=opener,
                              retry_delay=0)
        self.assertEqual(len(calls), 2)

    def test_fetch_meta_refresh_and_js_redirect_revalidated(self):
        pages = {
            "https://example.com/meta": (
                b'<html><head><meta http-equiv="refresh" '
                b'content="0; url=/new"></head><body></body></html>'),
            "https://example.com/js": (
                b"<html><body><script>"
                b"window.location.replace('/new');"
                b"</script></body></html>"),
        }

        def opener(request, timeout=None):
            body = pages.get(request.full_url, FIXTURE_HTML.encode())
            return FakeResponse(body, url=request.full_url)

        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            for start in pages:
                fetched = fetch_website(start, opener=opener,
                                        retry_delay=0)
                self.assertEqual(fetched["final_url"],
                                 "https://example.com/new")
                self.assertIn("River Story", fetched["html"])

        def meta_private(request, timeout=None):
            return FakeResponse(
                b'<html><head><meta http-equiv="refresh" '
                b'content="0; url=http://127.0.0.1/admin"></head>'
                b"<body></body></html>", url=request.full_url)

        with mock.patch("telugu_book.website.socket.getaddrinfo",
                        side_effect=public_dns):
            with self.assertRaises(ValueError):
                fetch_website("https://example.com/meta",
                              opener=meta_private, retry_delay=0)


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

    def test_auto_telugu_website_single_call_fields(self):
        html = ("<html><head><title>గీత</title></head><body><div>"
                "ధర్మక్షేత్రే కురుక్షేత్రే<br>"
                "సమవేతా యుయుత్సవః ॥ 1 ॥</div></body></html>")
        calls = []

        class TeluguLLM:
            total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

            def generate(self, system, prompt, **kwargs):
                calls.append(prompt)
                return json.dumps({
                    "pratipadartha": [
                        [1, "ధర్మక్షేత్రే", "పవిత్రమైన ప్రదేశంలో"],
                        [2, "కురుక్షేత్రే", "కురుల భూమిలో"],
                        [3, "సమవేతాః", "కలిసినవారు"],
                        [4, "యుయుత్సవః", "యుద్ధం కోరుకునేవారు"]],
                    "tatparyam": "యుద్ధం చేయాలని కోరుకునేవారు "
                                 "పవిత్రమైన ప్రదేశంలో కలిశారు.",
                    "vivaranam": "ఇక్కడ రెండు పక్షాలవారు పోరాటానికి "
                                 "సిద్ధమై ఒకచోట చేరిన సందర్భం "
                                 "చెప్పబడింది, దీనివల్ల ముందు "
                                 "జరగబోయే సంఘటనలకు నేపథ్యం "
                                 "ఏర్పడుతుంది.",
                    "bhavam": DETAILED_BHAVAM,
                    "note": ""}, ensure_ascii=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            extraction = root / "website.json"
            data = extract_readable(html, "https://example.com/gita")
            data.update({"url": "https://example.com/gita",
                         "final_url": "https://example.com/gita"})
            extraction.write_text(json.dumps(data, ensure_ascii=False),
                                  encoding="utf-8")
            config = Config(
                input_pdf=None, website_url="https://example.com/gita",
                input_website=extraction, output_dir=root / "output",
                title="గీత", introduction="పరిచయం.",
                source_language="auto", images=False, workers=1)
            captured = {}

            def fake_build(chapters, verses, path, *args, **kwargs):
                captured["kwargs"] = kwargs
                captured["verses"] = verses
                Path(path).write_bytes(b"fake")
                return 1

            with mock.patch.object(pipeline, "build_docx", fake_build), \
                    mock.patch.object(pipeline, "convert_docx_to_pdf",
                                      lambda *a, **k: 1), \
                    mock.patch.object(pipeline, "pdf_outline_pages",
                                      lambda _p: {}):
                report = pipeline.run_pipeline(config, llm=TeluguLLM())
            self.assertEqual(report["source_language"], "telugu")
            self.assertEqual(len(calls), 1)  # single-call generation
            verse = captured["verses"][0]
            self.assertEqual(verse.source_text, verse.telugu)
            self.assertIn("ధర్మక్షేత్రే", verse.source_text)
            self.assertTrue(verse.pratipadartha)
            self.assertTrue(verse.tatparyam)
            self.assertTrue(verse.summary)
            self.assertTrue(verse.bhavam)
            self.assertEqual(captured["kwargs"]["source_language"],
                             "telugu")

    def test_zero_block_checkpoint_refetches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            extraction = root / "website.json"
            extraction.write_text(json.dumps(
                {"title": "Old", "blocks": [], "text": "",
                 "url": "https://example.com/t",
                 "final_url": "https://example.com/t"}),
                encoding="utf-8")
            config = Config(
                input_pdf=None, website_url="https://example.com/t",
                input_website=extraction, output_dir=root / "output",
                source_language="auto")
            fetched = {"html": TELUGU_HTML,
                       "url": "https://example.com/t",
                       "final_url": "https://example.com/t"}
            logs = []
            with mock.patch.object(pipeline, "fetch_website",
                              return_value=fetched) as fetch:
                data = pipeline._load_website(config, logs.append)
            fetch.assert_called_once()
            self.assertGreater(len(data["blocks"]), 0)
            saved = json.loads(extraction.read_text(encoding="utf-8"))
            self.assertGreater(len(saved["blocks"]), 0)
            self.assertTrue(any("0 readable" in line for line in logs))

    def test_auto_rejected_for_pdf(self):
        with self.assertRaises(ValueError):
            Config(source_language="auto").validate()


class WebsiteWebTests(unittest.TestCase):
    def test_zero_block_checkpoint_refetched_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fake_runner(config, progress_callback=None):
                return {"pages_processed": [1], "chapters": 1,
                        "verses_found": 1, "unreadable_verses": 0,
                        "failed_verses": 0,
                        "images_generated_or_reused": 0,
                        "images_skipped": 0}

            manager = JobManager(Path(tmp), pipeline_runner=fake_runner)
            options = _options_from(
                {"source_language": "auto", "images": False,
                 "introduction": "పరిచయం.", "max_verses": 1,
                 "workers": 1})
            options["pages"] = None
            job = manager.create_job(
                options, {"type": "website",
                          "url": "https://example.com/telugu",
                          "name": "https://example.com/telugu",
                          "title": "Telugu Book"})
            job_dir = Path(tmp) / "jobs" / job["id"]
            (job_dir / "website.json").write_text(json.dumps(
                {"title": "Old", "blocks": [], "text": ""}),
                encoding="utf-8")
            (job_dir / "source.html").write_text(
                "<html></html>", encoding="utf-8")
            fetched = {"html": TELUGU_HTML,
                       "url": "https://example.com/telugu",
                       "final_url": "https://example.com/telugu"}
            with mock.patch.object(web, "fetch_website",
                                   return_value=fetched) as fetch:
                manager._process(job, None)
            fetch.assert_called_once()
            saved = json.loads((job_dir / "website.json").read_text(
                encoding="utf-8"))
            self.assertGreater(len(saved["blocks"]), 0)

    def test_telugu_docx_shows_original_once(self):
        import zipfile

        from telugu_book.docx_book import build_docx
        from telugu_book.models import Chapter, Verse, WordMeaning

        verse_text = "ధర్మక్షేత్రే కురుక్షేత్రే\nసమవేతా యుయుత్సవః"
        chapter = Chapter(index=1, title_devanagari="గీత",
                          title_telugu="గీత", source_page=1,
                          title_source="గీత", title_translation="గీత")
        verse = Verse(
            id="v000001", global_index=1, chapter_index=1, number="1",
            devanagari=verse_text, telugu=verse_text,
            source_text=verse_text, source_language="telugu",
            pratipadartha=[WordMeaning("ధర్మక్షేత్రే", "పవిత్ర ప్రదేశంలో")],
            tatparyam="యోధులు కలిశారు.", summary="వివరణ వాక్యం ఇక్కడ.",
            bhavam="భావం.", kind="verse", status="done")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.docx"
            build_docx([chapter], [verse], path, "గీత",
                       introduction="పరిచయం.", source_language="telugu")
            with zipfile.ZipFile(path) as archive:
                xml = archive.read("word/document.xml").decode("utf-8")
        self.assertEqual(xml.count("ధర్మక్షేత్రే కురుక్షేత్రే"), 1)
        self.assertIn("ప్రతిపదార్థం", xml)
        self.assertIn("తాత్పర్యం", xml)

    def test_telugu_config_and_options(self):
        self.assertEqual(Config(source_language="telugu").ocr_langs,
                         "tel")
        self.assertEqual(
            _options_from({"source_language": "telugu"})
            ["source_language"], "telugu")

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
