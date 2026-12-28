"""Prominent fast scanned-only option + convert existing book source."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, JobManager


def section(view_id, next_id):
    return INDEX_HTML.split(f'id="{view_id}"')[1].split(f'id="{next_id}"')[0]


class ScannedOnlyFastUiTests(unittest.TestCase):
    def test_build_marker(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertIn(APP_BUILD, INDEX_HTML)

    def test_dashboard_and_new_book_fast_card(self):
        for view, nxt in (("view-dashboard", "view-library"),
                          ("view-new", "view-scanned")):
            page = section(view, nxt)
            self.assertIn("Scanned PDF → Text PDF only", page)
            self.assertIn('data-go="scanned"', page)
        dash = section("view-dashboard", "view-library")
        self.assertIn("No translation, no meanings, no images", dash)
        self.assertIn("Slow — large books can take days", dash)

    def test_scanned_page_select_new_pdf_on_top(self):
        page = section("view-scanned", "view-jobs")
        self.assertIn("Select new PDF", page)
        self.assertIn("selectNewPdfBtn", page)
        # Select-new dropzone + PDF link above Already scanned books.
        self.assertLess(page.index("selectNewPdfBtn"),
                        page.index("Already scanned books"))
        self.assertLess(page.index("scannedDropzone"),
                        page.index("Already scanned books"))
        self.assertLess(page.index("scannedPdfUrl"),
                        page.index("Already scanned books"))
        self.assertIn("$('selectNewPdfBtn').onclick", INDEX_HTML)

    def test_my_books_convert_action_present(self):
        self.assertIn("Convert source to Text PDF only", INDEX_HTML)
        self.assertIn("convertTextPdf", INDEX_HTML)
        self.assertIn("/convert-text-pdf", INDEX_HTML)
        self.assertIn("convertTextPdfBtn", INDEX_HTML)
        self.assertIn("queues after any running job", INDEX_HTML)


class ConvertSourceToTextPdfTests(unittest.TestCase):
    def _book_job(self, manager, **options):
        base = {"source_language": "sanskrit", "title": "Shankara",
                "output_name": "shankara", "pages": "",
                "model": "gemma4:31b", "workers": 4}
        base.update(options)
        job = manager.create_job(
            base, {"type": "upload", "name": "shankara.pdf",
                   "title": "Shankara"})
        job_dir = manager.job_dir(job["id"])
        (job_dir / "input.pdf").write_bytes(b"%PDF-fake")
        pages = (job_dir / "output" / ".checkpoint-shankara" / "pages")
        pages.mkdir(parents=True)
        (pages / "page-0001.raw.txt").write_text("raw", encoding="utf-8")
        (pages / "page-0001.raw.meta.json").write_text(
            '{"fingerprint": "x"}', encoding="utf-8")
        return job

    def test_creates_scanned_job_reusing_source_and_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            manager._ensure_queue_worker = lambda: None
            job = self._book_job(manager)
            job["status"] = "running"  # must not be disturbed
            new = manager.convert_source_to_text_pdf(job)
            self.assertNotEqual(new["id"], job["id"])
            self.assertEqual(job["status"], "running")
            opts = new["options"]
            self.assertEqual(opts["conversion_mode"], "telugu-text")
            self.assertEqual(opts["scanned_ocr_language"], "sanskrit")
            self.assertEqual(list(opts["scanned_outputs"]), ["searchable", "typed_pdf", "txt"])
            self.assertTrue(opts["ocr_correction"])
            self.assertFalse(opts["images"])
            self.assertEqual(new["derived_from"], job["id"])
            new_dir = manager.job_dir(new["id"])
            self.assertEqual((new_dir / "input.pdf").read_bytes(),
                             b"%PDF-fake")
            copied = (new_dir / "output" / ".checkpoint-shankara-text"
                      / "pages" / "page-0001.raw.txt")
            self.assertEqual(copied.read_text(encoding="utf-8"), "raw")
            self.assertEqual(new["ocr_checkpoints_copied"], 2)
            self.assertIn(new["id"], manager.job_queue.queued_ids())

    def test_language_auto_from_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            manager._ensure_queue_worker = lambda: None
            job = self._book_job(manager, source_language="hindi")
            new = manager.convert_source_to_text_pdf(job)
            self.assertEqual(new["options"]["scanned_ocr_language"],
                             "hindi")

    def test_rejects_scanned_and_non_pdf_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            manager._ensure_queue_worker = lambda: None
            scanned = manager.create_job(
                {"conversion_mode": "telugu-text"},
                {"type": "upload", "name": "s.pdf", "title": "S"})
            with self.assertRaises(ValueError):
                manager.convert_source_to_text_pdf(scanned)
            yt = manager.create_job(
                {"source_language": "english"},
                {"type": "youtube", "name": "v", "title": "V",
                 "url": "https://youtube.com/watch?v=x"})
            with self.assertRaises(ValueError):
                manager.convert_source_to_text_pdf(yt)
            missing = self._book_job(manager)
            (manager.job_dir(missing["id"]) / "input.pdf").unlink()
            with self.assertRaises(ValueError):
                manager.convert_source_to_text_pdf(missing)


if __name__ == "__main__":
    unittest.main()
