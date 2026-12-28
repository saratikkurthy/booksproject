"""Renderer v23 (.40): whole-page duplicate-version dedupe.

Jathaka Narayaneeyamu sample: every page stored two readings of
the same page back to back -- garbage version with private-use /
foreign glyphs, then a cleaner version of identical content.
Keep only the best single version; strip garbage glyphs; preserve
headings/page numbers; handwritten and normal pages untouched.
"""
import unittest

from telugu_book import APP_BUILD
from telugu_book.vision_ocr import (clean_ocr_junk,
                                    dedupe_page_text_with_count,
                                    dedupe_whole_page_versions)

# Exact pattern from the sample page 3 (garbage, then cleaner).
GARBAGE = (
    "పీఠిక\n"
    "సంస్కృత గ్రంథములలో గల Ɩజ్యోతషిగ్రంథములలో యగో వషియమున "
    "పూర్వపరాశరి కి మంిచినÀ మఱొకటిలదేు ఇÀ జాతకచంÀ్రక యని "
    "¬మనాజ్యోముగా వజ్యోవహరింపబడుచుననÀ్నా వసావ్తమునకు దీనియందలి "
    "ముప్పÀయడేు Ʈక్లు ములు మతా్రమే పరాశరƣ్రకమర్తిు లు òశ్రీ "
    "వేంకటేశ్వర దవై÷జ్ఞు డు మొదట మూడు Ʈక్లు ములను చివర నలువÀ "
    "Ʈక్లు ములనుచేరి్చు మొతమ్తు ఎనుబÀ Ʈక్లు ములకు జాతకచంÀ్రక "
    "యని పేరిడెను ఈజాతకచంÀ్రకను జదువని Ɩజ్యోతిషు్కలు లేరు")
CLEAN = (
    "పీఠిక సంస్కృత గ్రంథములలో గల జ్యోతిషగ్రంథములలో యోగ విషయమున "
    "పూర్వపరాశరికి మించినది మఱొకటిలేదు ఇది జాతకచంద్రిక యని "
    "సామాన్యముగా వ్యవహరింపబడుచున్నది వాస్తవమునకు దీనియందలి "
    "ముప్పదియేడు శ్లోకములు మాత్రమే పరాశరప్రోక్తములు శ్రీ "
    "వేంకటేశ్వర దైవజ్ఞుడు మొదట మూడు శ్లోకములను చివర నలువది "
    "శ్లోకములనుచేర్చి మొత్తము ఎనుబది శ్లోకములకు జాతకచంద్రిక "
    "యని పేరిడెను ఈజాతకచంద్రికను జదువని జ్యోతిష్కులు లేరు")


class WholePageDedupeV23(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_garbage_then_clean_keeps_clean_only(self):
        out, removed = dedupe_whole_page_versions(
            GARBAGE + "\n" + CLEAN)
        self.assertGreater(removed, 0)
        self.assertIn("జ్యోతిషగ్రంథములలో", out)
        self.assertIn("పీఠిక", out)  # heading preserved
        for junk in "ƖƮƣòÀ¬÷":
            self.assertNotIn(junk, out)
        # Single version: opening occurs once.
        self.assertEqual(out.count("పీఠిక"), 1)

    def test_clean_then_garbage_keeps_clean_only(self):
        out, removed = dedupe_whole_page_versions(
            CLEAN + "\n" + GARBAGE)
        self.assertGreater(removed, 0)
        self.assertIn("జ్యోతిషగ్రంథములలో", out)
        for junk in "ƖƮƣòÀ¬÷":
            self.assertNotIn(junk, out)

    def test_render_dedupe_path_also_collapses(self):
        out, removed = dedupe_page_text_with_count(
            GARBAGE + "\n" + CLEAN)
        self.assertGreater(removed, 0)
        self.assertEqual(out.count("పీఠిక"), 1)
        self.assertNotIn("Ɩ", out)

    def test_garbage_glyphs_stripped(self):
        self.assertEqual(
            clean_ocr_junk("òశ్రీ వాįడ్రేవు సూర్యనారాయణమూర్తి"),
            "శ్రీ వాడ్రేవు సూర్యనారాయణమూర్తి")
        # Standalone English (handwritten) keeps its letters.
        self.assertEqual(clean_ocr_junk("Notes: chapter 3"),
                         "Notes: chapter 3")

    def test_normal_page_untouched(self):
        normal = "\n".join(
            f"విషయము {i} గురించి వివరణము ఇక్కడ ఉన్నది పూర్తిగా "
            f"వేరు వాక్యము సంఖ్య {i}." for i in range(30))
        out, removed = dedupe_whole_page_versions(normal)
        self.assertEqual(removed, 0)
        self.assertEqual(out, normal)

    def test_contents_page_untouched(self):
        contents = "విషయసూచిక\n" + "\n".join(
            f"అధ్యాయము {i} శీర్షిక వివరణము {i * 7 + 1}"
            for i in range(1, 25))
        out, removed = dedupe_whole_page_versions(contents)
        self.assertEqual(removed, 0)

    def test_vote_collapses_engine_duplicate(self):
        from telugu_book.ocr_voting import vote_engine_texts
        voted = vote_engine_texts(
            {"surya": GARBAGE + "\n" + CLEAN}, page_no=10)
        self.assertEqual(voted["text"].count("పీఠిక"), 1)
        self.assertNotIn("Ɩ", voted["text"])

    def test_handwritten_vote_untouched(self):
        from telugu_book.ocr_voting import vote_engine_texts
        text = "My notes line one\n" + CLEAN
        voted = vote_engine_texts(
            {"vision": text}, page_no=10, source_kind="handwritten",
            language="english")
        self.assertIn("My notes line one", voted["text"])

    def test_stale_below_v24_hidden(self):
        from telugu_book.web import JobManager
        def job(v):
            return {"options": {"conversion_mode": "telugu-text"},
                    "report": {"typed_pdf_build":
                               {"renderer_version": v}}}
        self.assertTrue(JobManager._typed_is_stale(job(23)))
        self.assertTrue(JobManager._typed_is_stale(job(25)))
        self.assertTrue(JobManager._typed_is_stale(job(26)))
        self.assertFalse(JobManager._typed_is_stale(job(27)))


if __name__ == "__main__":
    unittest.main()
