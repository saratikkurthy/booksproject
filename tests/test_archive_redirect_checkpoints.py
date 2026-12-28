import io
import unittest
import urllib.error
from unittest.mock import patch

from telugu_book import APP_BUILD
from telugu_book.models import Verse
from telugu_book.pipeline import (_archive_host_allowed,
                                  _fetch_archive_text, _ocr_gate_stats)

CLEAN = ("नीचे लिखा मन्त्र पढ़कर शरीरपर जल छिड़के और फिर आचमन करे। "
         "ॐ अपवित्रः पवित्रो वा सर्वावस्थां गतोऽपि वा यः स्मरेत् "
         "पुण्डरीकाक्षं स बाह्याभ्यन्तरः शुचिः॥ इसके बाद संकल्प पढ़े।")
GARBAGE = ("52 7228 350 >८ & %%% | | 92 7»/5 454 हू 3:57%£4% 20 ह 4 ? "
           "छल: 8.5 & + +7245 # 0 92 82.2: 1395 95: ५५ 2 5 28322 "
           "मय ७० ७१ ७२ ७३ ७४ ७५ ७६ ७७ ७८ ७९ ८० ८१ ८२ ८३ ८४")


class _Resp(io.BytesIO):
    def __init__(self, body=b"", url="", status=200, headers=None):
        super().__init__(body)
        self._url, self.status = url, status
        self.headers = headers or {}

    def geturl(self):
        return self._url

    def getcode(self):
        return self.status


class ArchiveRedirectTests(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_host_allowlist(self):
        self.assertTrue(_archive_host_allowed(
            "https://archive.org/download/x/y_djvu.txt"))
        self.assertTrue(_archive_host_allowed(
            "https://ia801500.us.archive.org/25/items/x/y_djvu.txt"))
        self.assertTrue(_archive_host_allowed(
            "https://www.archive.org/download/x/y.txt"))
        for bad in ("http://ia801500.us.archive.org/x",
                    "https://archive.org.evil.com/x",
                    "https://evilarchive.org/x",
                    "https://user@ia801500.us.archive.org/x",
                    "https://127.0.0.1/x"):
            self.assertFalse(_archive_host_allowed(bad), bad)

    def test_redirect_to_storage_host_followed(self):
        # The real Sandhya djvu.txt redirects archive.org ->
        # ia801500.us.archive.org; .6 rejected it as off-archive.org.
        start = ("https://archive.org/download/GpUz_sandhya-gita-press/"
                 "Sandhya%20-%20Gita%20Press_djvu.txt")
        final = ("https://ia801500.us.archive.org/25/items/"
                 "GpUz_sandhya-gita-press/Sandhya%20-%20Gita%20Press_djvu.txt")
        calls = []

        def opener(req, timeout=None):
            calls.append(req.full_url)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 302, "Found", {"Location": final}, None)
            return _Resp("श्रीपरमात्मने नमः".encode(), url=final)

        with patch("telugu_book.pipeline.assert_public_url",
                   side_effect=lambda u: u) as public:
            text, got_final, status = _fetch_archive_text(
                start, opener=opener)
        self.assertEqual((got_final, status), (final, 200))
        self.assertIn("श्रीपरमात्मने", text)
        self.assertEqual(calls, [start, final])
        # Every hop public-IP validated.
        self.assertEqual([c.args[0] for c in public.call_args_list],
                         [start, final, final])

    def test_redirect_off_archive_rejected(self):
        def opener(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 302, "Found",
                {"Location": "https://evil.example.com/x.txt"}, None)

        with patch("telugu_book.pipeline.assert_public_url",
                   side_effect=lambda u: u):
            with self.assertRaises(ValueError):
                _fetch_archive_text(
                    "https://archive.org/download/x/y_djvu.txt",
                    opener=opener)

    def test_private_redirect_rejected_by_public_check(self):
        def opener(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 302, "Found",
                {"Location": "https://ia801500.us.archive.org/x"}, None)

        def public(url):
            if "ia801500" in url:
                raise ValueError("Refusing to fetch a private/local address")
            return url

        with patch("telugu_book.pipeline.assert_public_url",
                   side_effect=public):
            with self.assertRaises(ValueError):
                _fetch_archive_text(
                    "https://archive.org/download/x/y_djvu.txt",
                    opener=opener)


def _verse(text, page):
    return Verse(id=f"v{page}-{abs(hash(text)) % 99999}", chapter_index=0,
                 number=1, global_index=page, devanagari=text, source_text=text,
                 source_page=page)


class GateStatsTests(unittest.TestCase):
    def test_front_matter_excluded_denominators_consistent(self):
        # Pages 1-5 sample: cover/publisher garbage + clean body.
        verses = [_verse(GARBAGE, 1), _verse(GARBAGE + " प्रकाशक", 2),
                  _verse(CLEAN, 3), _verse(CLEAN + " फिर", 4),
                  _verse(CLEAN + " तथा", 5), _verse("छोटा", 5)]
        stats = _ocr_gate_stats(verses, "hindi", [1, 2, 3, 4, 5])
        self.assertEqual(stats["total"], 6)
        self.assertEqual(stats["readable"], 5)
        self.assertEqual(stats["short"], 1)
        self.assertEqual(stats["front"], 2)
        self.assertEqual(stats["bad_front"], 2)
        self.assertEqual(stats["body"], 3)
        self.assertEqual(stats["bad_body"], 0)

    def test_body_garbage_still_counted(self):
        verses = [_verse(GARBAGE, 5), _verse(GARBAGE + " x", 6),
                  _verse(CLEAN, 7), _verse(CLEAN + " फिर", 8)]
        stats = _ocr_gate_stats(verses, "hindi", [5, 6, 7, 8, 9])
        self.assertEqual(stats["front"], 0)
        self.assertEqual(stats["body"], 4)
        self.assertEqual(stats["bad_body"], 2)

    def test_publisher_matter_excluded_anywhere(self):
        shop = ("११. गीताप्रेस पुस्तक-दूकान; इन्दोर-452001 फोन "
                "(0731) 52651 फैक्स 334721 मूल्य एक रुपया संस्करण "
                "प्रकाशक गोबिन्दभवन गोरखपुर मुद्रक गीताप्रेस")
        verses = [_verse(shop, 20), _verse(CLEAN, 5),
                  _verse(CLEAN + " फिर", 6), _verse(CLEAN + " तथा", 7)]
        stats = _ocr_gate_stats(verses, "hindi", [5, 6, 7, 8, 9])
        self.assertEqual(stats["front"], 1)
        self.assertEqual(stats["body"], 3)


if __name__ == "__main__":
    unittest.main()


class CheckpointInvalidationTests(unittest.TestCase):
    def test_archive_availability_and_dpi_change_redo_ocr(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch as _patch
        from PIL import Image
        from telugu_book import pipeline
        from telugu_book.config import Config

        class FakeLLM:
            total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

            def generate(self, system, prompt, **kw):
                if "chapter heading" in prompt:
                    return "ప్రారంభం"
                return " ".join(f"పదం{i}" for i in range(30)) + "."

        clean = (CLEAN + " ") * 4
        watermark = ("CC-0. Mumukshu Bhawan Varanasi Collection. "
                     "Digitized by eGangotri")
        archive_text = f"\n{watermark}\n".join([clean] * 5)
        ocr_calls = []
        archive = {"available": False}

        def fake_fetch(url):
            if not archive["available"]:
                raise ValueError("simulated fetch failure")
            return archive_text, \
                "https://ia801500.us.archive.org/x_djvu.txt", 200

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "sandhya.pdf"
            pdf.write_bytes(b"%PDF-fake")

            def run(dpi=300):
                config = Config(
                    input_pdf=pdf, output_dir=root / "output",
                    pages="5-5", source_language="hindi", images=False,
                    workers=1, force_ocr=True, ocr_correction=False,
                    dpi=dpi, split_spreads="never",
                    archive_ocr_mode="auto",
                    archive_text_url=("https://archive.org/download/"
                                      "GpUz_sandhya-gita-press/x_djvu.txt"),
                    introduction="పరిచయం.")
                with _patch.object(pipeline, "pdf_page_count",
                                   lambda _p: 5), \
                        _patch.object(pipeline, "digital_text",
                                      lambda *a, **k: ""), \
                        _patch.object(
                            pipeline, "render_page",
                            lambda *a, **k: Image.new(
                                "RGB", (800, 500), "white")), \
                        _patch.object(pipeline, "preprocess",
                                      lambda img, *a, **k: [img]), \
                        _patch.object(
                            pipeline, "ocr_image",
                            lambda *a, **k: ocr_calls.append(1) or clean), \
                        _patch.object(pipeline, "_fetch_archive_text",
                                      fake_fetch), \
                        _patch.object(pipeline, "build_docx",
                                      lambda *a, **k: None), \
                        _patch.object(pipeline, "convert_docx_to_pdf",
                                      lambda *a, **k: None), \
                        _patch.object(pipeline, "pdf_outline_pages",
                                      lambda _p: {}):
                    return pipeline.run_pipeline(config, llm=FakeLLM())

            run()                       # Archive unavailable: local OCR
            self.assertEqual(len(ocr_calls), 1)
            archive["available"] = True
            run()                       # Resume: must re-OCR + cross-check
            self.assertEqual(len(ocr_calls), 2)
            run()                       # Same settings: checkpoint reused
            self.assertEqual(len(ocr_calls), 2)
            run(dpi=400)                # DPI change: re-OCR
            self.assertEqual(len(ocr_calls), 3)
            log = (root / "output" / "run.log").read_text(
                encoding="utf-8")
            self.assertIn("Job options: build "
                          "2026-12-28.53-windows-surya-auto-install", log)
            self.assertIn("DPI 400", log)
            self.assertIn("Archive OCR auto", log)
