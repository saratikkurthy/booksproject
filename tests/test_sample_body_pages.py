"""Sample must auto-select visible body pages, never silent 1-5."""
import unittest
from unittest import mock

from telugu_book import web
from telugu_book.precheck import suggest_body_sample
from tests.test_sandhya_truncation import LEAVES

BODY = LEAVES[6]


def sandhya_texts():
    texts = [LEAVES.get(i, BODY) for i in range(1, 21)]
    texts[1] = ""
    return texts


class SuggestBodySampleTests(unittest.TestCase):
    def test_sandhya_archive_leaves_suggest_5_9(self):
        rec = suggest_body_sample(20, sandhya_texts(),
                                  source="Archive OCR")
        self.assertEqual(rec["page_spec"], "5-9")
        self.assertEqual(rec["first_body_page"], 5)
        self.assertEqual(rec["skipped_pages"], [1, 2, 3, 4])
        self.assertIn("front matter", rec["reason"])

    def test_normal_book_body_on_page_1(self):
        rec = suggest_body_sample(100, [BODY] * 20)
        self.assertEqual(rec["page_spec"], "1-5")
        self.assertEqual(rec["skipped_pages"], [])

    def test_scanned_no_text_heuristic_is_labelled_5_9(self):
        rec = suggest_body_sample(20, [""] * 20)
        self.assertEqual(rec["page_spec"], "5-9")
        self.assertEqual(rec["source"], "heuristic")
        self.assertIn("Verify/edit Pages", rec["reason"])

    def test_small_book_clamps(self):
        self.assertEqual(suggest_body_sample(3, None)["page_spec"],
                         "1-3")
        self.assertEqual(suggest_body_sample(6, None)["page_spec"],
                         "2-6")


class WebSampleResolutionTests(unittest.TestCase):
    def test_options_no_silent_1_5(self):
        opts = web._options_from({"sample": True,
                                  "model": "gemma4:31b"})
        self.assertIsNone(opts["pages"])

    def test_explicit_pages_respected(self):
        opts = web._options_from({"sample": True, "pages": "7-11",
                                  "model": "gemma4:31b"})
        opts = web.resolve_sample_options(opts)
        self.assertEqual(opts["pages"], "7-11")
        self.assertIn("Explicit", opts["sample_reason"])

    def test_archive_url_auto_body_sample(self):
        hints = {"page_count": 20, "language_hint": "hindi",
                 "full_text_url":
                     "https://archive.org/download/x/x_djvu.txt"}
        djvu = "\f".join(sandhya_texts())
        with mock.patch.object(
                web, "resolve_pdf_url",
                return_value={"archive": hints}), \
             mock.patch.object(
                 web, "_fetch_archive_text",
                 return_value=(djvu, hints["full_text_url"], 200)):
            opts = web._options_from(
                {"sample": True, "source_language": "hindi",
                 "model": "gemma4:31b"})
            opts = web.resolve_sample_options(
                opts, url="https://archive.org/details/x")
        self.assertEqual(opts["pages"], "5-9")
        self.assertIn("Archive OCR", opts["sample_reason"])

    def test_no_suggestion_raises_with_ui_instructions(self):
        with mock.patch.object(web, "resolve_pdf_url",
                               return_value={"archive": {}}):
            opts = web._options_from({"sample": True,
                                      "model": "gemma4:31b"})
            with self.assertRaisesRegex(ValueError, "Pre-check"):
                web.resolve_sample_options(
                    opts, url="https://example.com/book.pdf")

    def test_archive_body_sample_helper(self):
        hints = {"page_count": 20,
                 "full_text_url":
                     "https://archive.org/download/x/x_djvu.txt"}
        djvu = "\f".join(sandhya_texts())
        rec = web.archive_body_sample(
            hints, fetcher=lambda url: (djvu, url, 200))
        self.assertEqual(rec["page_spec"], "5-9")

    def test_ui_auto_fill_and_process_validation_markers(self):
        html = web.HTML if hasattr(web, "HTML") else ""
        if not html:
            import inspect
            html = inspect.getsource(web)
        self.assertIn("auto-filled", html)
        self.assertIn("Sample is ticked but Pages is blank", html)
        self.assertIn("never silent pages 1–5", html)
        self.assertIn('id="sampleReason"', html)


if __name__ == "__main__":
    unittest.main()
