"""Build .45: card Resume buttons must not ignore Pages/Sample.

resumeTypedPdf / resumeScannedJob sent only scanned_outputs / {}
so setting Pages 1-5,51,133,184,405 + Sample in Resume settings
then clicking 'Resume to generate fresh typed PDF' on the card
silently resumed the full book. They now collect the Resume
settings for the selected job (same pattern as processBodySample)
and confirm the page selection before starting.
"""
import unittest

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML


class ResumePagesFixV45(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_card_resume_collects_resume_settings(self):
        self.assertIn(
            "window.resumeTypedPdf=async id=>{const job=", INDEX_HTML)
        self.assertIn(
            "const options=(id===selected)?collectOptions('more'):{};"
            "options.scanned_outputs=list;", INDEX_HTML)
        self.assertIn(
            "window.resumeScannedJob=async id=>{const options="
            "(id===selected)?collectOptions('more'):{};", INDEX_HTML)
        # The old settings-ignoring payloads are gone.
        self.assertNotIn("body:JSON.stringify({options:{}})", INDEX_HTML)
        self.assertNotIn(
            "body:JSON.stringify({options:{scanned_outputs:list}})",
            INDEX_HTML)

    def test_card_resume_confirms_page_selection(self):
        self.assertIn("Resume fresh typed PDF with Pages", INDEX_HTML)
        self.assertIn("Resume with Pages", INDEX_HTML)
        self.assertIn("Sample mode ON", INDEX_HTML)

    def test_no_stale_renderer_text(self):
        self.assertNotIn("renderer v26", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
