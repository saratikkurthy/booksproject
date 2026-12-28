"""Renderer v26 (.43): completeness guard + script header title.

Jathaka full book after .42: fragment pages 15/44/65/74/92/106/
111/139/148/157/164 rendered only 2-4 lines (159-397 chars)
then blank, normal body pages 900-1700 chars -- .42's fallback
only fired when NO readable block survived.  Running header
showed the filename slug 'Jathaka-Narayaneeyamu-Telugu' while
the cover title is జాతకనారాయణీయము.
"""
import unittest
from pathlib import Path

from telugu_book import APP_BUILD
from telugu_book.telugu_text import (
    TYPED_RENDERER_VERSION, _completeness_restore,
    _detect_script_title, _is_filename_slug, running_header_title)

LINES = [
    "ఉదాహరణ ధనుర్లగ్నమునకు కుజునకు పంచమాధిపత్యము పట్టును "
    "రవికి నవమ కోణాధిపత్యము పట్టును",
    "మకరలగ్నమునకు శుక్రచంద్రులకు కేంద్రాధిపత్యదోషములు "
    "1 2 3 4 5 6 7 8 9 10 11 12 | | |",
    "రవి 5 చం 3 కు 7 బు 9 గు 11 శు 2 శ 4 రా 6 కే 8 "
    "| 12 15 18 21 24 27 30",
    "యోగావళీఖండము తులాలగ్నమునకు గురుశుక్రులకు "
    "దోషములు కలుగును 13 14 15 16 17 18 19 20",
    "వృశ్చికలగ్నమునకు బుధుడు అష్టమలాభాధిపతియగును "
    "ఈబుధునకు వృషభలగ్నమునకు గురునివలెనే చూచుకొనవలెను",
    "ఈలగ్నమునకు సప్తమవ్యయాధిపత్యములు పట్టిన శుక్రునకు "
    "ఇది వరలో చెప్పియుండుటచే తిరిగివ్రాయలేదు",
    "కుంభలగ్నమునకు శనిచంద్రులకు కేంద్రాధిపత్యదోషములు "
    "కలుగును గురువునకు దోషము లేదు అని చెప్పవలెను",
    "మీనలగ్నమునకు బుధశుక్రులకు కేంద్రాధిపత్యదోషములు "
    "కలుగును కుజునకు యోగము కలుగును అని తెలియవలెను",
]
CHECKPOINT = "\n".join(LINES)
FRONT = [
    {"page_no": 1, "text": "\n".join([
        "ఓం", "జాతకనారాయణీయము",
        "పూర్వపరాశరి అను యోగావలీ ఖండము", "రచయిత",
        "జ్యోతిషవిద్యాభూషణ",
        "శ్రీ వాడ్రేవు సూర్యనారాయణమూర్తి, బి. ఏ,,",
        "రాజమండ్రి"])},
    {"page_no": 2, "text": "అంకితము\nనా ఇష్ట దైవములగు "
     "శ్రీ పార్వతీ పరమేశ్వరులకు ఈ పుస్తకమును అంకితము"},
]


def _blocks(*texts):
    return [{"kind": "paragraph", "text": t, "level": 1, "col": 0}
            for t in texts]


class CompletenessHeaderV26(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD,
                         "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)

    def test_fragment_page_restored_without_duplication(self):
        # (a) surviving lines + gated chart lines -> restored,
        # in checkpoint order, junk stripped, numbers kept.
        blocks = _blocks(LINES[0], LINES[4])
        out, restored, rendered, checkpoint = \
            _completeness_restore(blocks, CHECKPOINT, 15)
        self.assertEqual(restored, 6)
        self.assertLess(rendered, checkpoint * 0.55)
        texts = [b["text"] for b in out]
        self.assertEqual(texts[0], LINES[0])
        self.assertIn("మకరలగ్నమునకు", texts[1])
        self.assertIn("12", texts[1])       # chart numbers kept
        self.assertNotIn("|", " ".join(texts))  # junk stripped
        self.assertEqual(texts[4], LINES[4])  # survivor in place
        self.assertIn("మీనలగ్నమునకు", texts[-1])
        # Nothing doubles: each surviving line appears once.
        joined = "\n".join(texts)
        self.assertEqual(joined.count("ధనుర్లగ్నమునకు"), 1)
        self.assertEqual(joined.count("వృశ్చికలగ్నమునకు"), 1)

    def test_complete_and_short_pages_untouched(self):
        # Fully rendered page: ratio holds, no restore.
        out, restored, _r, _c = _completeness_restore(
            _blocks(CHECKPOINT), CHECKPOINT, 15)
        self.assertEqual(restored, 0)
        self.assertEqual(len(out), 1)
        # .44: a page rendering only half its checkpoint restores
        # the missing line even when the page is short.
        short = "\n".join(LINES[:2])
        _out, restored, _r, _c = _completeness_restore(
            _blocks(LINES[0]), short, 44)
        self.assertEqual(restored, 1)

    def test_front_matter_strict_unchanged(self):
        # (b) pages 1-4 and contents never completeness-restore
        # (Chandrika cover/contents must not regain gated junk).
        for page_no in (1, 2, 3, 4):
            _out, restored, _r, _c = _completeness_restore(
                _blocks(LINES[0]), CHECKPOINT, page_no)
            self.assertEqual(restored, 0, page_no)
        _out, restored, _r, _c = _completeness_restore(
            _blocks(LINES[0]), CHECKPOINT, 15, is_contents=True)
        self.assertEqual(restored, 0)

    def test_handwritten_untouched(self):
        # (c) handwritten/mixed: no restore, no header rewrite.
        for kind in ("handwritten", "mixed"):
            _out, restored, _r, _c = _completeness_restore(
                _blocks(LINES[0]), CHECKPOINT, 15,
                source_kind=kind)
            self.assertEqual(restored, 0, kind)
            self.assertEqual(
                running_header_title(
                    "Jathaka-Narayaneeyamu-Telugu", FRONT,
                    source_kind=kind),
                "Jathaka-Narayaneeyamu-Telugu")

    def test_header_script_title_and_deslugify(self):
        # (d) slug + script title on cover -> script header.
        self.assertTrue(_is_filename_slug(
            "Jathaka-Narayaneeyamu-Telugu"))
        self.assertEqual(_detect_script_title(FRONT),
                         "జాతకనారాయణీయము")
        self.assertEqual(
            running_header_title(
                "Jathaka-Narayaneeyamu-Telugu", FRONT),
            "జాతకనారాయణీయము")
        # No script title available -> de-slugify at minimum.
        self.assertEqual(
            running_header_title(
                "Jathaka-Narayaneeyamu-Telugu", []),
            "Jathaka Narayaneeyamu Telugu")
        self.assertEqual(
            running_header_title("my_book_scan", []),
            "my book")
        # Body pages never supply the header title.
        self.assertEqual(
            running_header_title(
                "Jathaka-Narayaneeyamu-Telugu",
                [{"page_no": 51, "text": "జాతకనారాయణీయము"}]),
            "Jathaka Narayaneeyamu Telugu")

    def test_real_titles_unchanged(self):
        # Chandrika script title and spaced Latin titles are
        # user-supplied real titles: never rewritten.
        chandrika = "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక"
        self.assertFalse(_is_filename_slug(chandrika))
        self.assertEqual(
            running_header_title(chandrika, FRONT), chandrika)
        self.assertFalse(_is_filename_slug("Well-Being in India"))
        self.assertEqual(
            running_header_title("Well-Being in India", FRONT),
            "Well-Being in India")

    def test_header_plumbing_and_log(self):
        src = (Path(__file__).parent.parent
               / "src/telugu_book/telugu_text.py").read_text()
        self.assertIn("Completeness restored: ", src)
        self.assertIn('"completeness_restored_pages"', src)
        self.assertIn("header_title=header_title", src)
        docx_src = (Path(__file__).parent.parent
                    / "src/telugu_book/typed_docx.py").read_text()
        self.assertIn("header_title or title", docx_src)

    def test_docx_header_and_metadata_use_script_title(self):
        import tempfile
        from docx import Document
        from telugu_book.typed_docx import _build_docx
        page = {"page_no": 15, "is_contents": False,
                "blocks": [{"kind": "paragraph",
                            "text": LINES[0], "col": 0}],
                "images": []}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "typed.docx"
            _build_docx([page], "Jathaka-Narayaneeyamu-Telugu",
                        0, -1, {}, {15: 0}, 1.0, path,
                        header_title="జాతకనారాయణీయము")
            doc = Document(str(path))
            header_text = " ".join(
                p.text for s in doc.sections
                for p in s.header.paragraphs)
            self.assertIn("జాతకనారాయణీయము", header_text)
            self.assertNotIn("Jathaka-Narayaneeyamu", header_text)
            self.assertIn("జాతకనారాయణీయము",
                          doc.core_properties.title)

    def test_voting_fingerprint_unchanged(self):
        # Render-only fix: Resume reuses checkpoints, no re-OCR.
        from telugu_book.ocr_voting import VOTING_VERSION
        self.assertEqual(VOTING_VERSION, 12)

    def test_stale_below_v26_hidden(self):
        # (e) .42 (v25) typed PDFs hide until Resume regenerates.
        from telugu_book.web import JobManager

        def job(v):
            return {"options": {"conversion_mode": "telugu-text"},
                    "report": {"typed_pdf_build":
                               {"renderer_version": v}}}
        self.assertTrue(JobManager._typed_is_stale(job(25)))
        self.assertTrue(JobManager._typed_is_stale(job(26)))
        self.assertFalse(JobManager._typed_is_stale(job(27)))


if __name__ == "__main__":
    unittest.main()
