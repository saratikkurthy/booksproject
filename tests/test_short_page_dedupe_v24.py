"""Renderer v24 (.41): short-page dedupe + split-word joins.

Jathaka .40 sample: page 2 short dedication duplicate remained
(~220 norm chars, under the .40 threshold); body split words
శ్లో కములు etc.; పీఠిక merged with first body line.
"""
import unittest

from telugu_book import APP_BUILD
from telugu_book.ocr_voting import repair_dictionary_words
from telugu_book.vision_ocr import dedupe_whole_page_versions

DEDICATION = (
    "అంకితము\nనా ఇషద్టైవములగు\nశ్రీ పరా్వతీ పరమశే్వరులకు\n"
    "ఈ పసుక్తమును\nఅంకిత మొనరు్చుచునాన్నాను\nఇటు్లు\n"
    "వాడ్రేవ ుసూరజ్యోనారాయణమూరర్తిి\n"
    "అంకితము నా ఇష్ట దైవములగు శ్రీ పార్వతీ పరమేశ్వరులకు "
    "ఈ పుస్తకము ను అంకిత మొనర్చుచున్నాను ఇట్లు వాడ్రేవు\n"
    "సూర్యనారాయణమూర్తి")


class ShortPageDedupeV24(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_short_dedication_keeps_clean_only(self):
        out, removed = dedupe_whole_page_versions(DEDICATION)
        self.assertGreater(removed, 0)
        self.assertEqual(out.count("అంకితము"), 1)
        self.assertIn("ఇష్ట దైవములగు", out)
        self.assertNotIn("ఇషద్టై", out)
        self.assertNotIn("మూరర్తిి", out)

    def test_short_normal_page_untouched(self):
        normal = ("అంకితము\nనా ఇష్ట దైవములగు శ్రీ పార్వతీ "
                  "పరమేశ్వరులకు ఈ పుస్తకమును అంకితము "
                  "ఒనర్చుచున్నాను ఇట్లు వాడ్రేవు సూర్యనారాయణమూర్తి")
        out, removed = dedupe_whole_page_versions(normal)
        self.assertEqual(removed, 0)
        self.assertEqual(out, normal)

    def test_split_word_joins(self):
        out, _ = repair_dictionary_words(
            "ముప్పదియేడు శ్లో కములు శ్ లోకములను వ్రా సియుండిరి "
            "యో గములు దైవజ్ఞు డు ఎన ుబది ముప్ పదియేడు "
            "క్రి ంద యం దలి మిశ్రఫలఖం డము")
        for word in ("శ్లోకములు", "శ్లోకములను", "వ్రాసియుండిరి",
                     "యోగములు", "దైవజ్ఞుడు", "ఎనుబది",
                     "ముప్పదియేడు", "క్రింద", "యందలి",
                     "మిశ్రఫలఖండము"):
            self.assertIn(word, out)
        self.assertNotIn("శ్లో క", out)

    def test_real_short_words_not_joined(self):
        out, _ = repair_dictionary_words(
            "నా ఇష్ట దైవములగు ఈ పుస్తకము మొదట మూడు శ్లోకములు")
        self.assertIn("నా ఇష్ట", out)
        self.assertIn("ఈ పుస్తకము", out)
        self.assertIn("మొదట మూడు", out)

    def test_heading_own_line(self):
        out, _ = repair_dictionary_words(
            "పీఠిక సంస్కృత గ్రంథములలో గల జ్యోతిషగ్రంథములలో")
        self.assertEqual(out.splitlines()[0], "పీఠిక")
        out, _ = repair_dictionary_words(
            "అంకితము నా ఇష్ట దైవములగు")
        self.assertEqual(out.splitlines()[0], "అంకితము")

    def test_handwritten_untouched(self):
        from telugu_book.telugu_text import repair_telugu_ocr
        text = "శ్లో కములు నా notes"
        self.assertEqual(
            repair_telugu_ocr(text, "handwritten"), text)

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
