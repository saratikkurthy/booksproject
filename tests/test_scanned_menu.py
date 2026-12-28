"""Separate Scanned PDF -> Text PDF menu (not in New Book)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, JobManager, _config_from_options


def section(view_id, next_id):
    return INDEX_HTML.split(f'id="{view_id}"')[1].split(f'id="{next_id}"')[0]


class ScannedMenuTests(unittest.TestCase):
    def test_build_marker_bumped(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertIn(APP_BUILD, INDEX_HTML)

    def test_separate_sidebar_and_mobile_menu(self):
        self.assertIn('data-nav="scanned"', INDEX_HTML)
        self.assertIn('data-go="scanned"', INDEX_HTML)
        self.assertIn("Scanned PDF → Text PDF", INDEX_HTML)
        self.assertIn("'scanned'", INDEX_HTML)  # VIEWS routing

    def test_new_book_has_no_conversion_mode(self):
        new_book = section("view-new", "view-scanned")
        self.assertNotIn("conversionMode", new_book)
        self.assertNotIn("Conversion mode", new_book)
        # A prominent link card to the separate scanned page is fine;
        # conversion options themselves must not live in New Book.
        self.assertIn("Scanned PDF → Text PDF only — fast", new_book)
        self.assertIn('data-go="scanned"', new_book)
        self.assertNotIn("$('conversionMode')", INDEX_HTML)

    def test_dedicated_page_is_simple_plain_ocr_only(self):
        page = section("view-scanned", "view-jobs")
        for text in ("scannedPdfFile", "scannedPdfUrl", "scannedPages",
                     "scannedSample", "startScanned", "Start conversion",
                     "scannedStatus", "teluguOcrSetupHint",
                     "Plain OCR only — no translation"):
            self.assertIn(text, page)
        for absent in ("pratipadartha", "Local model", "sourceLanguage",
                       "conversionMode", "tatparyam", "vivaranam"):
            self.assertNotIn(absent, page)

    def test_dedicated_create_flow_fixed_settings(self):
        # The page always sends fixed plain-OCR options.
        self.assertIn("conversion_mode:'telugu-text'", INDEX_HTML)
        self.assertIn("ocr_correction:correction", INDEX_HTML)
        self.assertIn("images:false", INDEX_HTML)
        self.assertIn("scanned_outputs:outputs", INDEX_HTML)
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job(
                {"conversion_mode": "telugu-text",
                 "source_language": "telugu", "pages": "1-5",
                 "sample": True, "ocr_correction": False,
                 "images": False, "include_glossary": False,
                 "model": "", "quality_model": "", "review_model": "",
                 "vision_model": "", "correction_model": ""},
                {"type": "upload", "name": "scan.pdf", "title": "Scan"})
            options = job["options"]
            self.assertEqual(options["conversion_mode"], "telugu-text")
            self.assertFalse(options["ocr_correction"])
            self.assertFalse(options["images"])
            config = _config_from_options(job, manager.job_dir(job["id"]))
            self.assertTrue(config.is_telugu_text)
            self.assertFalse(config.ocr_correction)

    def test_size_reporting_in_public_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job(
                {"conversion_mode": "telugu-text", "ocr_correction": False},
                {"type": "upload", "name": "scan.pdf", "title": "Scan"})
            job_dir = manager.job_dir(job["id"])
            (job_dir / "input.pdf").write_bytes(b"x" * 1_000_000)
            output = job_dir / "output"
            output.mkdir(parents=True, exist_ok=True)
            (output / "telugu-book.pdf").write_bytes(b"y" * 100_000)
            (output / "telugu-book-searchable-scan.pdf").write_bytes(
                b"z" * 200_000)
            (output / "telugu-book.txt").write_text("text", encoding="utf-8")
            # Stale secondary outputs from older builds: never listed.
            (output / "telugu-book.docx").write_bytes(b"w" * 50_000)
            (output / "telugu-book.report.json").write_text("{}")
            job["report"] = {"build": APP_BUILD}
            public = manager.public(job)
            sizes = public["file_sizes"]
            self.assertEqual(sizes["input_pdf_bytes"], 1_000_000)
            self.assertIsNone(sizes["text_pdf_bytes"])
            self.assertIsNone(sizes["docx_bytes"])
            # Size comparison is the searchable same-look PDF only
            # (200k), never the stale plain PDF (100k / 90% smaller).
            self.assertEqual(sizes["saved_bytes"], 800_000)
            self.assertEqual(sizes["size_reduction_percent"], 80.0)
            self.assertEqual(
                sizes["searchable_size_reduction_percent"], 80.0)
            labels = [d["label"] for d in public["downloads"]]
            self.assertEqual(labels, [
                "Download searchable PDF (original scanned look, smaller)",
                "Plain text (TXT)"])
            # Searchable original-look PDF is secondary now; the
            # fresh typed PDF (absent here) is the primary download.
            self.assertFalse(public["downloads"][0]["primary"])
            self.assertFalse(public["downloads"][1]["primary"])
            self.assertNotIn("Plain text PDF (secondary)", INDEX_HTML)
            self.assertIn(
                "Download searchable PDF (original scanned look, smaller)",
                INDEX_HTML)
            self.assertIn("primary-download", INDEX_HTML)
            self.assertIn("scannedDownloadHtml", INDEX_HTML)
            self.assertIn("smaller", INDEX_HTML)

    def test_stale_searchable_hidden_until_resume(self):
        # A searchable PDF built before the .6 compressed same-look
        # fix (larger than source, scrambled text) must not be
        # offered as the primary download after installing .8.
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job(
                {"conversion_mode": "telugu-text", "ocr_correction": False},
                {"type": "upload", "name": "scan.pdf", "title": "Scan"})
            job_dir = manager.job_dir(job["id"])
            (job_dir / "input.pdf").write_bytes(b"x" * 1_000_000)
            output = job_dir / "output"
            output.mkdir(parents=True, exist_ok=True)
            (output / "telugu-book-searchable-scan.pdf").write_bytes(
                b"z" * 1_100_000)
            (output / "telugu-book.txt").write_text("text", encoding="utf-8")
            job["status"] = "done"
            job["report"] = {"build": "2026-12-08.5-scanned-menu"}
            public = manager.public(job)
            self.assertEqual(
                [d["label"] for d in public["downloads"]],
                ["Plain text (TXT)"])
            sizes = public["file_sizes"]
            self.assertTrue(sizes["searchable_stale"])
            self.assertIsNone(sizes["searchable_scan_pdf_bytes"])
            self.assertIsNone(sizes["size_reduction_percent"])
            self.assertIn("Old searchable PDF hidden", INDEX_HTML)
            # A .6-or-later output is current: offered, not stale.
            job["report"] = {"build": "2026-12-08.6-searchable-pdf"}
            public = manager.public(job)
            self.assertFalse(public["file_sizes"]["searchable_stale"])
            self.assertEqual(public["downloads"][0]["label"],
                             "Download searchable PDF (original scanned look, smaller)")

    def test_sample_size_not_compared_with_full_source(self):
        # 5 sample pages vs the whole book must not claim ~98%.
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job(
                {"conversion_mode": "telugu-text", "ocr_correction": False,
                 "pages": "1-5", "sample": True},
                {"type": "upload", "name": "scan.pdf", "title": "Scan"})
            job_dir = manager.job_dir(job["id"])
            (job_dir / "input.pdf").write_bytes(b"x" * 1_000_000)
            output = job_dir / "output"
            output.mkdir(parents=True, exist_ok=True)
            (output / "telugu-book-sample-searchable-scan.pdf").write_bytes(
                b"z" * 20_000)
            job["report"] = {"build": APP_BUILD,
                             "processed_page_count": 5,
                             "total_pages": 250}
            sizes = manager.public(job)["file_sizes"]
            self.assertTrue(sizes["is_partial"])
            self.assertEqual(sizes["comparison_input_bytes"], 20_000)
            self.assertEqual(sizes["size_reduction_percent"], 0.0)
            # Without page counts, no percentage is shown at all.
            job["report"] = {"build": APP_BUILD}
            sizes = manager.public(job)["file_sizes"]
            self.assertIsNone(sizes["size_reduction_percent"])

    def test_missing_searchable_never_falls_back_to_plain_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job(
                {"conversion_mode": "telugu-text", "ocr_correction": False},
                {"type": "upload", "name": "scan.pdf", "title": "Scan"})
            job_dir = manager.job_dir(job["id"])
            (job_dir / "input.pdf").write_bytes(b"x" * 1_000_000)
            output = job_dir / "output"
            output.mkdir(parents=True, exist_ok=True)
            # Only a stale plain PDF + TXT exist; no searchable PDF.
            (output / "telugu-book.pdf").write_bytes(b"y" * 20_000)
            (output / "telugu-book.txt").write_text("text", encoding="utf-8")
            public = manager.public(job)
            self.assertEqual(
                [d["label"] for d in public["downloads"]],
                ["Plain text (TXT)"])
            sizes = public["file_sizes"]
            self.assertIsNone(sizes["searchable_scan_pdf_bytes"])
            self.assertIsNone(sizes["size_reduction_percent"])
            self.assertIsNone(sizes["saved_bytes"])
            # UI: clear error + Resume, never a plain-PDF primary.
            self.assertIn("Fresh typed PDF not generated yet",
                          INDEX_HTML)
            self.assertIn("resumeTypedPdf", INDEX_HTML)
            self.assertIn("resumeScannedJob", INDEX_HTML)
            self.assertIn(
                "Resume to regenerate searchable PDF", INDEX_HTML)

    def test_existing_telugu_text_job_compat(self):
        # Jobs created before the menu move keep working: stored
        # conversion_mode survives reload, Resume config, downloads.
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job(
                {"conversion_mode": "telugu-text", "ocr_correction": True,
                 "pages": "1-2"},
                {"type": "upload", "name": "old.pdf", "title": "Old"})
            job["status"] = "interrupted"
            manager._save(job)
            manager2 = JobManager(Path(tmp), auto_start_queue=False)
            loaded = manager2.jobs[job["id"]]
            self.assertEqual(loaded["options"]["conversion_mode"],
                             "telugu-text")
            config = _config_from_options(
                loaded, manager2.job_dir(job["id"]))
            self.assertTrue(config.is_telugu_text)
            self.assertIn("moreConversionMode", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
