import tempfile, unittest
from pathlib import Path
try:
    import fitz
except ImportError:
    fitz = None
from telugu_book import APP_BUILD
from telugu_book.vision_ocr import (OCR_TEXT_VERSION, dedupe_page_text,
                                    dedupe_page_text_with_count)
from telugu_book.telugu_text import TYPED_RENDERER_VERSION, build_typed_pdf

DUP_TEXT = """ధర్మశాస్త్ర పురాణాల ది బహుగ్రంథ సమీక్షాదక్ష
సతాం నేకస్వర్ణ ఫోదస సంస్కార యజ్ఞక శిరోమణిన్ా
ధర్మశాస్త్ర పురాణాల₂ ది బహుగ్రంథ సమీక్షాదక్ష
సత్తా ₂ నకనైశ్వర్య పొడదస సంస్కార యార్దిక శిరోమణిని 1. బ్రహ్మశ్రీ వంగర రామకోటయార్యణ
శ్రీ గణేశ శారదాగURUభోనమః
శ్రీ గణేశ శారదగురుభోయనమః"""

class RenderDedupeTests(unittest.TestCase):
    def test_build_and_versions(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
        self.assertEqual(OCR_TEXT_VERSION, 4)

    def test_fuzzy_variants_subscript_latin_count(self):
        text, removed = dedupe_page_text_with_count(DUP_TEXT)
        self.assertEqual(removed, 3)
        self.assertEqual(text.count("బహుగ్రంథ సమీక్షాదక్ష"), 1)
        self.assertEqual(text.count("శిరోమణి"), 1)
        self.assertIn("వంగర రామకోటయార్యణ", text)  # author kept once
        self.assertNotIn("₂", text); self.assertNotIn("GURU", text)
        self.assertIn("శారదగురుభోయనమః", text)

    def test_contents_dedupe_page_title_distinct_same_page_kept(self):
        text, removed = dedupe_page_text_with_count(
            "ధనిష్ఠ పంచకమరణే కాంశ్యపాత్రదానమే 33\n"
            "ధనిష్ఠ పంచకమరణే శాంక్ష్యపాత్రదానమ్ 33\n"
            "వేరే అంశము వివరణము 33\n"
            "నిత్యకర్మ ప్రారంభః 51\nనిత్యకర్మ ప్రారంభః 51")
        self.assertEqual(removed, 2)
        self.assertIn("వేరే అంశము", text)

    def test_pipeline_fingerprint_and_render_log_markers(self):
        root = Path(__file__).parent.parent
        pipe = (root/"src/telugu_book/pipeline.py").read_text()
        for marker in ('"ocr_fp_version"] = 5', '"ocr_text_version"',
                       "legacy OCR text; render dedupe applied",
                       "Duplicate OCR lines removed from stored text"):
            self.assertIn(marker, pipe)
        web = (root/"src/telugu_book/web.py").read_text()
        self.assertIn('renderer_version") or 0) < 27', web)

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_render_dedupes_stored_checkpoint_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"src.pdf"; doc = fitz.open()
            for _ in range(5): doc.new_page(width=595, height=842)
            doc.save(src); doc.close()
            contents = ("విషయసూచిక\n"
                        "ధనిష్ఠ పంచకమరణే కాంశ్యపాత్రదానమే 33\n"
                        "ధనిష్ఠ పంచకమరణే శాంక్ష్యపాత్రదానమ్ 33\n"
                        "నిత్యకర్మ ప్రారంభః 51\nనిత్యకర్మ ప్రారంభః 51")
            pages = [{"page_no": 1, "text": DUP_TEXT, "lines": []},
                     {"page_no": 2, "text": DUP_TEXT, "lines": []},
                     {"page_no": 3, "text": "ముద్రణ 2006", "lines": []},
                     {"page_no": 4, "text": "ప్రతులు 500", "lines": []},
                     {"page_no": 5, "text": contents, "lines": []}]
            logs = []
            out = Path(tmp)/"typed.pdf"
            stats = build_typed_pdf(
                src, pages, out,
                title="శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక",
                log=logs.append)
            self.assertEqual(stats["renderer_version"], 20)
            self.assertGreaterEqual(stats["dedupe_removed"], 5)
            self.assertTrue(any("duplicate line(s) removed at render"
                                in line for line in logs))
            doc = fitz.open(out); text = "\n".join(
                p.get_text() for p in doc); doc.close()
            self.assertEqual(text.count("నిత్యకర్మ"), 1)
            self.assertNotIn("₂", text)

if __name__ == "__main__":
    unittest.main()
