"""Renderer v25 (.42): never blank a readable page.

Jathaka full book 165pp: 89 pages [OCR unclear] blank although
body OCR readable (p51 kept).  Chart/table pages: numbers +
single-letter cells -> garbage ratio >0.45 block / >0.6 line.
"""
import unittest
from pathlib import Path

from telugu_book import APP_BUILD
from telugu_book.telugu_text import (
    TYPED_RENDERER_VERSION, _best_ocr_chunks, _is_readable_line,
    _is_truly_garbage, repair_telugu_ocr)

CHART = "\n".join([
    "మకరలగ్నమునకు శుక్రచంద్రులకు కేంద్రాధిపత్యదోషములు "
    "1 2 3 4 5 6 7 8 9 10 11 12 | | |",
    "రవి 5 చం 3 కు 7 బు 9 గు 11 శు 2 శ 4 రా 6 కే 8 "
    "| 12 15 18 21 24 27 30",
    "యోగావళీఖండము తులాలగ్నమునకు గురుశుక్రులకు "
    "దోషములు కలుగును 13 14 15 16 17 18 19 20"])


class NeverBlankReadableV25(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD,
                         "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)

    def test_chart_page_is_readable_best_ocr_kept(self):
        from telugu_book.prose_text import source_text_quality
        # The old gate blanked exactly this shape of page.
        self.assertGreater(
            source_text_quality(CHART, "telugu")
            ["garbage_token_ratio"], 0.45)
        self.assertFalse(_is_truly_garbage(CHART))
        chunks = _best_ocr_chunks(CHART)
        self.assertTrue(chunks)
        joined = " ".join(chunks)
        self.assertIn("మకరలగ్నమునకు", joined)
        self.assertIn("యోగావళీఖండము", joined)
        self.assertNotIn("|", joined)
        for line in CHART.splitlines():
            self.assertTrue(_is_readable_line(line), line)

    def test_marker_only_truly_garbage(self):
        self.assertTrue(_is_truly_garbage(""))
        self.assertTrue(_is_truly_garbage(
            "Ɩ Ʈ ƣ ò į À ¬  » ÷ Ɩ Ʈ ƣ ò"))
        self.assertEqual(_best_ocr_chunks("Ɩ Ʈ ƣ ò į À ¬"), [])
        self.assertFalse(_is_truly_garbage(
            "పీఠిక సంస్కృత గ్రంథములలో గల జ్యోతిషగ్రంథములలో"))

    def test_front_matter_strict_threshold_kept(self):
        # Chandrika cover/front junk must not return via v25.
        junk = "శ్రీ 1 2 3 4 5 6 7 8 9 10 11 12 | | |"
        self.assertFalse(_is_readable_line(junk, strict=True))

    def test_handwritten_untouched(self):
        text = "నా notes [unclear: word] 1 2 3"
        self.assertEqual(
            repair_telugu_ocr(text, "handwritten"), text)
        self.assertFalse(_is_truly_garbage(
            "My handwritten notes line one two three four"))

    def test_resume_reocrs_only_unreadable_checkpoint(self):
        src = (Path(__file__).parent.parent
               / "src/telugu_book/pipeline.py").read_text()
        self.assertIn("stored OCR unreadable; re-OCR this page "
                      "only", src)
        self.assertIn("cached.strip() in (UNREADABLE, "
                      "UNREADABLE_PAGE)", src)

    def test_unclear_count_logged(self):
        src = (Path(__file__).parent.parent
               / "src/telugu_book/telugu_text.py").read_text()
        self.assertIn("OCR unclear: {unclear_markers} "
                      "marker(s) on page(s)", src)
        self.assertIn('"unclear_pages": unclear_pages', src)
        self.assertIn('"best_ocr_kept_pages"', src)

    def test_stale_below_v25_hidden(self):
        from telugu_book.web import JobManager
        def job(v):
            return {"options": {"conversion_mode": "telugu-text"},
                    "report": {"typed_pdf_build":
                               {"renderer_version": v}}}
        self.assertTrue(JobManager._typed_is_stale(job(24)))
        self.assertTrue(JobManager._typed_is_stale(job(25)))
        self.assertTrue(JobManager._typed_is_stale(job(26)))
        self.assertFalse(JobManager._typed_is_stale(job(27)))


if __name__ == "__main__":
    unittest.main()
