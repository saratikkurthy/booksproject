import tempfile, unittest
from pathlib import Path
try:
    import fitz
except ImportError:
    fitz = None
from telugu_book import APP_BUILD
from telugu_book.telugu_text import (TYPED_RENDERER_VERSION,
                                     build_typed_pdf,
                                     extract_page_images)

LONG = "శ్రద్ధా శాస్త్ర " + "కల్పిత వాక్యము " * 30

class FrontMatterV11Tests(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_publication_no_dotted_and_long_front_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.pdf"; doc = fitz.open()
            for _ in range(5):
                doc.new_page(width=595, height=842)
            doc.save(src); doc.close()
            pub = ("ముద్రణ: 2006\nప్రతులు: 500\n"
                   "అన్ని హక్కులు గ్రంథకర్తవి\n"
                   "ఫోన్: 0863 - 2212971\nవెల: రూ.500/-\n"
                   "ముద్రణ: లక్ష్మీగణపతి ఆర్ట్ ప్రింటర్స్\n"
                   "2/4, బ్రాడీపేట, గుంటూరు- 522002\nఫోన్: 2235036")
            contents = "విషయసూచిక\n" + "\n".join(
                f"అంశము వివరణము {n}" for n in (1, 6, 8, 10, 12))
            pages = [
                {"page_no": 1, "text": "శ్రీ శివాయ గురవే నమః", "lines": []},
                {"page_no": 2, "text": "శ్రీ శివాయ గురవే నమః\nశీర్షిక", "lines": []},
                {"page_no": 3, "text": LONG, "lines": []},
                {"page_no": 4, "text": pub, "lines": []},
                {"page_no": 5, "text": contents, "lines": []}]
            out = Path(tmp) / "typed.pdf"
            stats = build_typed_pdf(src, pages, out, title="శీర్షిక")
            self.assertEqual(stats["renderer_version"], 20)
            self.assertEqual(stats["contents_page"], 5)
            doc = fitz.open(out)
            texts = [p.get_text() for p in doc]; doc.close()
            # v13: readable long front line is split and kept,
            # never replaced by an unclear marker.
            self.assertNotIn("OCR unclear", texts[2])
            self.assertIn("కల్పిత", texts[2])
            self.assertNotIn("....", texts[3])
            self.assertIn("ముద్రణ", texts[3])
            for detail in ("ఫోన్", "వెల", "ప్రింటర్స్", "బ్రాడీపేట"):
                self.assertIn(detail, texts[3])
            self.assertNotIn("OCR unclear", texts[3])

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_front_matter_image_fragments_excluded(self):
        doc = fitz.open(); page = doc.new_page(width=595, height=842)
        # black edge wedge + text-like bands + central illustration
        page.draw_rect(fitz.Rect(0, 0, 90, 300), fill=(0, 0, 0))
        for i in range(6):
            page.draw_rect(fitz.Rect(80, 520 + i * 22, 500,
                                     532 + i * 22), fill=(0, 0, 0))
        page.draw_circle(fitz.Point(297, 300), 80, fill=(0.2, 0.2, 0.2))
        lines = [{"text": "శీర్షిక వరుస", "x": 80, "y": 520 + i * 22,
                  "w": 420, "h": 14, "confidence": 90}
                 for i in range(6)]
        regions = extract_page_images(page, lines, 595, 842,
                                      front_matter=True)
        doc.close()
        self.assertEqual(len(regions), 1)
        self.assertGreater(regions[0]["w"], 90)

    @unittest.skipIf(fitz is None, "PyMuPDF unavailable")
    def test_page4_merged_details_kept_marker_only_garbage(self):
        # .27 page 4: readable lines + one merged long line with
        # publication details -> details kept, no unclear marker.
        # A truly garbage page still gets exactly one marker.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.pdf"; doc = fitz.open()
            for _ in range(5):
                doc.new_page(width=595, height=842)
            doc.save(src); doc.close()
            merged = ("ముద్రణ: 2006 ప్రతులు: 500 అన్ని హక్కులు "
                      "గ్రంథకర్తవి ప్రాప్తి స్థానము: సంపత్నగర్ "
                      "గుంటూరు-4 ఫోన్: 0863-2212971 వెల: రూ.500/- "
                      "ముద్రణ: లక్ష్మీగణపతి ఆర్ట్ ప్రింటర్స్ "
                      "బ్రాడీపేట గుంటూరు-522002 ఫోన్: 2235036 "
                      "సర్వస్వామ్య సంకలితమ్")
            assert len(merged) > 170
            pages = [
                {"page_no": 1, "text": "శ్రీ శివాయ గురవే నమః",
                 "lines": []},
                {"page_no": 2, "text": "శ్రీ శివాయ గురవే నమః\nశీర్షిక",
                 "lines": []},
                {"page_no": 3, "text": "@@@ ### $$$ %%% ^^^ &&& ***",
                 "lines": []},
                {"page_no": 4,
                 "text": "ముద్రణ: 2006\n" + merged, "lines": []},
                {"page_no": 5,
                 "text": "విషయసూచిక\n" + "\n".join(
                     f"అంశము వివరణము {n}"
                     for n in (1, 6, 8, 10, 12)),
                 "lines": []}]
            out = Path(tmp) / "typed.pdf"
            stats = build_typed_pdf(src, pages, out, title="శీర్షిక")
            self.assertEqual(stats["renderer_version"], 20)
            self.assertEqual(stats["unclear_markers"], 1)
            doc = fitz.open(out)
            texts = [pg.get_text() for pg in doc]; doc.close()
            self.assertIn("OCR unclear", texts[2])
            self.assertNotIn("OCR unclear", texts[3])
            for detail in ("ప్రాప్తి", "స్థానము", "ఫోన్", "వెల",
                           "ప్రింటర్స్", "బ్రాడీపేట"):
                self.assertIn(detail, texts[3])

if __name__ == "__main__":
    unittest.main()
