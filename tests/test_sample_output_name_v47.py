"""Build .47: Sample Resume must not rename output/checkpoints.

Chandrika full-book job has output_name "telugu-book" (its full
file is telugu-book-fresh-typed.pdf).  Ticking Sample in Resume
settings renamed it to "telugu-book-sample" inside _options_from,
despite output_name being in IMMUTABLE_JOB_OPTIONS and shown
read-only ("set at job creation"): the checkpoint dir derives
from output_name, so the 481-page checkpoints were orphaned and
the rename never reverted -- the following full Resume would run
in .checkpoint-telugu-book-sample and write the full book under
a "-sample" name.  The rename is creation-only now.
"""
import unittest

from telugu_book import APP_BUILD
from telugu_book.pdf_pages import parse_page_range
from telugu_book.web import JobManager, _options_from

EXISTING = {
    "conversion_mode": "telugu-text",
    "scanned_ocr_language": "telugu",
    "scanned_source_kind": "printed",
    "scanned_outputs": ["searchable", "typed_pdf", "txt"],
    "output_name": "telugu-book",
    "pages": None,
    "sample": False,
    "model": "gemma4:31b",
    "vision_model": "gemma4:26b",
    "surya_ocr": True,
    "ocr_correction": True,
    "correction_model": "gemma4:31b",
    "workers": 4,
    "source_language": "telugu",
    "scanned_sample_approved": True,
    "scanned_sample_gate": True,
}
SAMPLE_PAGES = "1-5,51,133,184,405"


class SampleOutputNameV47(unittest.TestCase):
    def test_build(self):
        self.assertEqual(
            APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_sample_resume_keeps_output_name_and_pages(self):
        opts = _options_from(
            {"pages": SAMPLE_PAGES, "sample": True,
             "model": "gemma4:31b", "vision_model": "gemma4:26b",
             "ocr_correction": True, "workers": "4",
             "title": "", "max_verses": ""},
            existing=dict(EXISTING))
        self.assertEqual(opts["output_name"], "telugu-book")
        self.assertEqual(opts["pages"], SAMPLE_PAGES)
        self.assertTrue(opts["sample"])
        self.assertEqual(
            parse_page_range(opts["pages"], 481),
            [1, 2, 3, 4, 5, 51, 133, 184, 405])
        self.assertIn("typed_pdf", opts["scanned_outputs"])
        # Full Resume after the sample: same checkpoint dir/name.
        full = _options_from(
            {"pages": "", "sample": False}, existing=opts)
        self.assertEqual(full["output_name"], "telugu-book")
        self.assertIsNone(full["pages"])
        self.assertFalse(full["sample"])

    def test_apply_updates_sample_resume_keeps_output_name(self):
        manager = JobManager.__new__(JobManager)
        job = {"id": "chandrika", "title": "Chandrika",
               "source_type": "upload",
               "options": dict(EXISTING)}
        manager._apply_updates(
            job, {"pages": SAMPLE_PAGES, "sample": True})
        self.assertEqual(job["options"]["output_name"],
                         "telugu-book")
        self.assertEqual(job["options"]["pages"], SAMPLE_PAGES)
        self.assertTrue(job["options"]["sample"])

    def test_creation_sample_still_gets_sample_name(self):
        opts = _options_from({
            "conversion_mode": "telugu-text",
            "sample": True, "pages": "1-5"})
        self.assertEqual(opts["output_name"],
                         "telugu-book-sample")
        # A job created as sample keeps that name on full Resume
        # (its checkpoints live there; never rename either way).
        full = _options_from(
            {"pages": "", "sample": False}, existing=opts)
        self.assertEqual(full["output_name"],
                         "telugu-book-sample")


if __name__ == "__main__":
    unittest.main()
