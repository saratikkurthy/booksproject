"""Searchable same-look PDF: line boxes, extraction order, size."""
import io
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.config import Config
from telugu_book.pdf_pages import parse_tsv_lines
from telugu_book.web import INDEX_HTML, _options_from

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

LINES = [
    {"text": "శ్రీ కాలికాష్టకం గురించి తెలుసుకుందాం",
     "x": 54, "y": 54, "w": 500, "h": 16},
    {"text": "అమ్మవారి దివ్య స్వరూపం భక్తులను రక్షిస్తుంది",
     "x": 54, "y": 86, "w": 500, "h": 16},
    {"text": "క్షత్రియుడు జ్ఞానం పొందాడు స్తోత్రం చదివాడు",
     "x": 54, "y": 118, "w": 500, "h": 16},
]


class TsvTests(unittest.TestCase):
    def test_tsv_grouped_into_reading_order_lines(self):
        tsv = (
            "level\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\t"
            "height\tconf\ttext\n"
            "5\t1\t1\t1\t10\t20\t50\t12\t90\tఅమ్మ\n"
            "5\t1\t1\t1\t70\t21\t40\t11\t88\tదివ్య\n"
            "5\t1\t1\t2\t10\t50\t60\t12\t91\tరెండవ\n"
            "5\t1\t1\t2\t80\t50\t30\t12\t-1\tjunk\n")
        lines = parse_tsv_lines(tsv)
        self.assertEqual([l["text"] for l in lines],
                         ["అమ్మ దివ్య", "రెండవ"])
        self.assertEqual(lines[0]["w"], 100)


class QualityOptionTests(unittest.TestCase):
    def test_config_and_web_option(self):
        self.assertEqual(Config().scanned_pdf_quality, "balanced")
        Config(scanned_pdf_quality="smaller").validate()
        with self.assertRaises(ValueError):
            Config(scanned_pdf_quality="tiny").validate()
        options = _options_from({"conversion_mode": "telugu-text",
                                 "scanned_pdf_quality": "best"})
        self.assertEqual(options["scanned_pdf_quality"], "best")
        # Existing jobs without the option default to balanced.
        options = _options_from({}, existing={
            "conversion_mode": "telugu-text"})
        self.assertEqual(options["scanned_pdf_quality"], "balanced")

    def test_ui_labels(self):
        for text in ("scannedQuality", "Balanced (recommended)",
                     "Smaller file", "Best quality",
                     "looks like the original scan"):
            self.assertIn(text, INDEX_HTML)


@unittest.skipUnless(fitz, "PyMuPDF not installed")
class BuildSearchablePdfTests(unittest.TestCase):
    def _noisy_scan(self, path):
        from PIL import Image, ImageDraw
        random.seed(1)
        img = Image.new("RGB", (1700, 2200), "white")
        draw = ImageDraw.Draw(img)
        for _ in range(40000):
            x, y = random.randrange(1700), random.randrange(2200)
            gray = random.randrange(120, 255)
            draw.point((x, y), fill=(gray, gray, gray))
        for i in range(20):
            draw.rectangle([150, 150 + i * 90, 1550, 175 + i * 90],
                           fill=(30, 30, 30))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        doc = fitz.open()
        page = doc.new_page(width=612, height=792)
        page.insert_image(page.rect, stream=buf.getvalue())
        doc.save(str(path))
        doc.close()

    def test_smaller_same_look_and_extraction_order(self):
        from telugu_book.telugu_text import build_searchable_pdf
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "scan.pdf", Path(tmp) / "out.pdf"
            self._noisy_scan(src)
            text = "\n".join(l["text"] for l in LINES)
            stats = build_searchable_pdf(
                src, [{"page_no": 1, "text": text, "lines": LINES}],
                out, target_bytes=src.stat().st_size)
            self.assertLess(out.stat().st_size, src.stat().st_size)
            self.assertTrue(stats["smaller_than_target"])
            self.assertEqual(stats["grayscale_pages"], 1)
            with fitz.open(out) as doc:
                self.assertEqual(doc.page_count, 1)
                self.assertEqual(doc[0].rect.width, 612)
                extracted = doc[0].get_text().strip().splitlines()
            self.assertEqual(extracted, [l["text"] for l in LINES])

    def test_fallback_lines_extraction_order(self):
        from telugu_book.telugu_text import build_searchable_pdf
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "scan.pdf", Path(tmp) / "out.pdf"
            self._noisy_scan(src)
            text = "\n".join(l["text"] for l in LINES)
            build_searchable_pdf(
                src, [{"page_no": 1, "text": text, "lines": []}], out)
            with fitz.open(out) as doc:
                extracted = doc[0].get_text().strip().splitlines()
            self.assertEqual(extracted, [l["text"] for l in LINES])


if __name__ == "__main__":
    unittest.main()
