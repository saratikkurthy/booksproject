import unittest

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, is_archive_source


class ArchiveOcrVisibleTests(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertIn(APP_BUILD, INDEX_HTML)

    def test_one_click_button_next_to_resume(self):
        self.assertIn('id="resumePreferArchive"', INDEX_HTML)
        self.assertIn("Resume with Prefer Archive OCR", INDEX_HTML)
        # Next to the main Resume button in the My Books job card.
        resume = INDEX_HTML.index('<button id="resume"')
        button = INDEX_HTML.index('id="resumePreferArchive"')
        stop = INDEX_HTML.index('<button id="stopImages"')
        self.assertLess(resume, button)
        self.assertLess(button, stop)
        # Shared handler: same flow, mode forced to prefer, select synced.
        self.assertIn("async function resumeSelectedJob(forcePreferArchive)",
                      INDEX_HTML)
        self.assertIn("$('resume').onclick=()=>resumeSelectedJob(false)",
                      INDEX_HTML)
        self.assertIn(
            "$('resumePreferArchive').onclick=()=>resumeSelectedJob(true)",
            INDEX_HTML)
        self.assertIn("options.archive_ocr_mode='prefer'", INDEX_HTML)
        self.assertIn("_sel.value='prefer'", INDEX_HTML)
        # Visible/enabled only for archive jobs that are not busy.
        self.assertIn("_pa.hidden=!j.is_archive_source", INDEX_HTML)
        self.assertIn(
            "_pa.disabled=!j.is_archive_source||"
            "['queued','running','downloading'].includes(j.status)",
            INDEX_HTML)

    def test_more_select_moved_out_of_advanced(self):
        # Exactly one more-scope select (duplicates would conflict in
        # collectOptions); the new-job select is untouched.
        self.assertEqual(
            INDEX_HTML.count(
                'data-scope="more" data-option="archive_ocr_mode"'), 1)
        self.assertEqual(
            INDEX_HTML.count(
                'data-scope="new" data-option="archive_ocr_mode"'), 1)
        section = INDEX_HTML.index(
            "Resume / process more pages — settings")
        force_ocr = INDEX_HTML.index('id="moreForceOcr"', section)
        select = INDEX_HTML.index(
            'data-scope="more" data-option="archive_ocr_mode"', section)
        advanced = INDEX_HTML.index(
            "<summary>Advanced options</summary>", section)
        # Top level of Resume settings, right after Force OCR, and
        # NOT inside the nested Advanced options details.
        self.assertLess(force_ocr, select)
        self.assertLess(select, advanced)
        self.assertIn(
            "For archive.org books, Prefer uses Archive's OCR when "
            "usable; Auto uses it per page only if cleaner.", INDEX_HTML)

    def test_is_archive_source_only_for_archive_jobs(self):
        self.assertTrue(is_archive_source(
            {"source_url": "https://archive.org/details/some-book"}))
        self.assertTrue(is_archive_source(
            {"source_url": "https://www.archive.org/stream/some-book"
                           "/page/n3/mode/1up"}))
        self.assertTrue(is_archive_source(
            {"source_url": "",
             "archive_hints": {"identifier": "some-book"}}))
        self.assertFalse(is_archive_source(
            {"source_url": "https://example.com/book.pdf"}))
        self.assertFalse(is_archive_source(
            {"source_url": "https://archive.org.evil.example/details/x"}))
        self.assertFalse(is_archive_source(
            {"source_type": "upload", "source_name": "book.pdf"}))
        self.assertFalse(is_archive_source(
            {"source_url": "https://www.youtube.com/watch?v=abc"}))
        self.assertFalse(is_archive_source({}))


if __name__ == "__main__":
    unittest.main()
