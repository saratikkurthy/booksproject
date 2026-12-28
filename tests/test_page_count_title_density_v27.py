"""Renderer v27 (.44): exact page count, running-title strip,
body density, voting v12 body OCR.

Chandrika full book: 482pp for 481 source, 0 unclear, p.51 body
began with the garbled running title under the benchmark header,
body at half density (one overflowing page shrank every page to
global scale 0.58 and the mismatch was silently accepted), OCR
errors దతదానాని/త్రీ/విష్ట/క్లో typed as clean text.
"""
import unittest
from pathlib import Path

from telugu_book import APP_BUILD
from telugu_book.ocr_voting import (
    VOTING_VERSION, low_confidence_words, repair_dictionary_words,
    validate_constrained_edits, vote_engine_texts)
from telugu_book.telugu_text import (
    TYPED_RENDERER_VERSION, _strip_title_prefix,
    strip_running_title_blocks)
from telugu_book.typed_docx import _page_fit

TITLE = "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక"
P51 = ("శ్రీ యజుర్వేదీయ స్మార్తా పర ౬ పర ప్రయోగ చంద్రికా "
       "యథాభాగతః అమీవోగస్థాః సుగస్థాః")


def _page(page_no, blocks, contents=False):
    return {"page_no": page_no, "is_contents": contents,
            "blocks": blocks, "images": []}


class PageCountTitleDensityV27(unittest.TestCase):
    def test_build_versions(self):
        self.assertEqual(
            APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
        self.assertEqual(VOTING_VERSION, 12)

    def test_running_title_stripped_from_body(self):
        text, did = _strip_title_prefix(P51, TITLE)
        self.assertTrue(did)
        self.assertTrue(text.startswith("యథాభాగతః"))
        # Garbled heading-only title line removed entirely.
        pages = [
            _page(51, [{"kind": "paragraph", "text": P51}]),
            _page(53, [
                {"kind": "heading",
                 "text": "శ్రీ యజుర్వేదీయ సెడ్డా ౬వర ప్రయోగ చంద్రికా"},
                {"kind": "paragraph", "text": "6. శయ్యాదానం"}]),
            # Doubled title with leading printed page number.
            _page(37, [{"kind": "paragraph", "text":
                        "12 శ్రీ యజుర్వేదీయ స్మర్తా ఉపర ప్రయోగ "
                        "చంద్రికా శ్రీ యజుర్వదియ స్త్రా ౬ వర "
                        "ప్రయోగ చంద్రితా జన్మాభ్యాసాత్"}]),
        ]
        self.assertEqual(
            strip_running_title_blocks(pages, TITLE, TITLE), 3)
        self.assertTrue(pages[0]["blocks"][0]["text"]
                        .startswith("యథాభాగతః"))
        self.assertEqual(len(pages[1]["blocks"]), 1)
        self.assertTrue(pages[2]["blocks"][0]["text"]
                        .startswith("జన్మాభ్యాసాత్"))

    def test_title_kept_front_contents_handwritten_sentence(self):
        pages = [
            _page(2, [{"kind": "verse", "text": TITLE}]),
            _page(5, [{"kind": "contents", "text": TITLE + " 1"}],
                  contents=True),
            _page(51, [{"kind": "paragraph", "text":
                        "ప్రయోగ చంద్రిక గురించి ఈ పేజీలో వివరణ "
                        "ఉంది చాలా పదాలు ఇక్కడ ఉన్నాయి"}]),
        ]
        self.assertEqual(
            strip_running_title_blocks(pages, TITLE, TITLE), 0)
        hw = [_page(51, [{"kind": "paragraph", "text": P51}])]
        self.assertEqual(strip_running_title_blocks(
            hw, TITLE, TITLE, source_kind="handwritten"), 0)
        self.assertIn("చంద్రికా", hw[0]["blocks"][0]["text"])

    def test_per_page_fit_density_and_dense_only_shrink(self):
        body = _page(51, [{"kind": "paragraph",
                           "text": "యథాభాగతః అక్షతాః " * 90}])
        size, spacing = _page_fit(body, 1.0)
        self.assertGreaterEqual(size, 14.0)  # full density
        self.assertEqual(body["_fit_scale"], 1.0)
        self.assertGreater(body["_est_fill"], 0.7)
        # Overflow retry shrinks dense pages only: a short page
        # at the same retry scale keeps full size (no global
        # 0.58 shrink halving the whole book).
        short = _page(2, [{"kind": "verse", "text": "అంకితము",
                           "lines": ["అంకితము"], "size": 12}])
        size, _ = _page_fit(short, 0.58)
        self.assertEqual(size, 14.0)
        self.assertEqual(short["_fit_scale"], 1.0)
        dense = _page(481, [{"kind": "verse", "text": "x",
                             "lines": ["పదము " * 12] * 60,
                             "size": 12}])
        _page_fit(dense, 1.0)
        self.assertLess(dense["_fit_scale"], 1.0)
        self.assertLessEqual(dense["_est_fill"], 1.0)

    def test_no_silent_page_count_mismatch(self):
        src = (Path(__file__).parent.parent
               / "src/telugu_book/typed_docx.py").read_text()
        self.assertIn("never silently accept", src)
        self.assertIn("dense pages smaller", src)
        self.assertNotIn("scale > 0.58", src)

    def test_body_voting_alignment_and_repairs(self):
        r = vote_engine_texts({
            "surya": "త్రీ గోవింద దతదానాని కరిప్యే x తుభ్యమహం",
            "vision": "శ్రీ గోవింద దశ దానాని కరిష్యే తుభ్యమహం",
            "tesseract": "శ్రీ గోవింద దశదానాని కరిష్యే తుభ్యమహం",
        }, page_no=51)
        self.assertEqual(
            r["text"],
            "శ్రీ గోవింద దశదానాని కరిష్యే తుభ్యమహం")
        fixed, _ = repair_dictionary_words(
            "దతదానాని త్రీ మహావిష్టస్వరూపాయ క్లో అ స్మై "
            "బ్రాహ్మణాయ శుక్తునకు సాధ్గుణ్యార్థం")
        self.assertEqual(
            fixed,
            "దశదానాని శ్రీ మహావిష్ణుస్వరూపాయ శ్లో అస్మై "
            "బ్రాహ్మణాయ శుక్రునకు సాద్గుణ్యార్థం")

    def test_missing_vision_line_inserted_printed_only(self):
        surya = ("మొదటి వాక్యము ఇది పరీక్ష కోసము\n"
                 "మూడవ వాక్యము ఇది కూడా పరీక్ష")
        vision = ("మొదటి వాక్యము ఇది పరీక్ష కోసము\n"
                  "రెండవ వాక్యము సూర్య వదిలినది ఇది\n"
                  "మూడవ వాక్యము ఇది కూడా పరీక్ష")
        r = vote_engine_texts(
            {"surya": surya, "vision": vision}, page_no=51)
        self.assertEqual(r["inserted_lines"], 1)
        self.assertIn("రెండవ వాక్యము", r["text"])
        hw = vote_engine_texts(
            {"surya": surya, "vision": vision}, page_no=51,
            source_kind="handwritten")
        self.assertEqual(hw["inserted_lines"], 0)

    def test_tesseract_still_cannot_drag_body_down(self):
        base = "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రికా గ్రంథము"
        wrong = "శ్రీ యజుర్వేదీయ తప్పుపదము ప్రయోగ చంద్రికా గ్రంథము"
        r = vote_engine_texts(
            {"surya": base, "vision": wrong,
             "tesseract": wrong}, page_no=51)
        self.assertIn("స్మార్తాపర", r["text"])
        self.assertNotIn("తప్పుపదము", r["text"])

    def test_constrained_split_join_and_low_confidence(self):
        out, applied, _ = validate_constrained_edits(
            "ప్రా యశిత్ర విధిః",
            [{"line": 1, "from": "ప్రా యశిత్ర",
              "to": "ప్రాయశ్చిత్త", "confidence": 0.9}])
        self.assertEqual(out, "ప్రాయశ్చిత్త విధిః")
        self.assertEqual(len(applied), 1)
        words = [w["word"] for w in low_confidence_words(
            "సాధారణ పదము క్లో త్రీ దతదానాని")]
        self.assertIn("క్లో", words)
        self.assertNotIn("సాధారణ", words)

    def test_completeness_restores_below_85pct(self):
        from telugu_book.telugu_text import _completeness_restore
        lines = ["వాక్యము సంఖ్య %d ఇది పరీక్ష కోసము పదాలు" % i
                 for i in range(10)]
        checkpoint = "\n".join(lines)
        # Rendered 7/10 lines (70%): old 55% guard passed this.
        out, restored, rendered, chk = _completeness_restore(
            [{"kind": "paragraph", "text": "\n".join(lines[:7])}],
            checkpoint, 51)
        self.assertEqual(restored, 3)
        joined = "\n".join(b["text"] for b in out)
        for line in lines:
            self.assertIn(line, joined)

    def test_audit_and_box_coverage_plumbing(self):
        src = (Path(__file__).parent.parent
               / "src/telugu_book/telugu_text.py").read_text()
        self.assertIn("Completeness audit: median", src)
        self.assertIn('"completeness_audit"', src)
        self.assertIn("_box_letters < 0.8 * _text_letters", src)
        self.assertIn("_COMPLETENESS_RATIO = 0.85", src)

    def test_stale_below_v27_hidden(self):
        from telugu_book.web import JobManager

        def job(v):
            return {"options": {"conversion_mode": "telugu-text"},
                    "report": {"typed_pdf_build":
                               {"renderer_version": v}}}
        self.assertTrue(JobManager._typed_is_stale(job(26)))
        self.assertFalse(JobManager._typed_is_stale(job(27)))


if __name__ == "__main__":
    unittest.main()
