import tempfile, unittest
from pathlib import Path
from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, JobManager

class ScannedLibraryTests(unittest.TestCase):
    def test_build_and_library_ui(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        for text in ("Already scanned books", "scannedSearch", "scannedSort",
                     "data-scan-filter=\"ready\"", "data-scan-filter=\"resume\"",
                     "scan-book-card", "aria-pressed", "Select / Open",
                     "Edit text", "No scanned books yet", "No books match",
                     "teluguBookLastScannedJob", "scanned_thumbnail_url",
                     "scannedStatusGroup", "clearScannedSearch"):
            self.assertIn(text, INDEX_HTML)
        # Library is prominent: before the dropzone, not buried at bottom.
        # Select-new-PDF must be obvious at the top, above the
        # already-scanned library (Sarat could not find it below).
        self.assertLess(INDEX_HTML.index("selectNewPdfBtn"),
                        INDEX_HTML.index("Already scanned books"))
        self.assertLess(INDEX_HTML.index("scannedDropzone"),
                        INDEX_HTML.index("Already scanned books"))
        self.assertLess(INDEX_HTML.index("scannedPdfUrl"),
                        INDEX_HTML.index("Already scanned books"))
        self.assertNotIn("Recent conversions", INDEX_HTML)

    def test_public_thumbnail_url_only_for_scanned_with_input(self):
        with tempfile.TemporaryDirectory() as td:
            manager = JobManager(Path(td))
            job = manager.create_job(
                {"conversion_mode": "telugu-text", "title": "Book A"},
                {"type": "upload", "name": "book-a.pdf"})
            self.assertEqual(manager.public(job)["scanned_thumbnail_url"], "")
            (manager.job_dir(job["id"]) / "input.pdf").write_bytes(b"%PDF-fake")
            self.assertEqual(
                manager.public(job)["scanned_thumbnail_url"],
                f"/api/jobs/{job['id']}/scanned-thumbnail")
            other = manager.create_job(
                {"title": "Book B"}, {"type": "upload", "name": "b.pdf"})
            (manager.job_dir(other["id"]) / "input.pdf").write_bytes(b"%PDF")
            self.assertEqual(manager.public(other)["scanned_thumbnail_url"], "")

    def test_thumbnail_cache_reused(self):
        with tempfile.TemporaryDirectory() as td:
            manager = JobManager(Path(td))
            job = manager.create_job(
                {"conversion_mode": "telugu-text"},
                {"type": "upload", "name": "a.pdf"})
            job_dir = manager.job_dir(job["id"])
            (job_dir / "input.pdf").write_bytes(b"%PDF-fake")
            (job_dir / "scanned-thumbnail.jpg").write_bytes(b"\xff\xd8thumb")
            self.assertEqual(manager.scanned_thumbnail(job), b"\xff\xd8thumb")

if __name__ == "__main__":
    unittest.main()
