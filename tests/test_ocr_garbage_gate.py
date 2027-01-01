import unittest

from PIL import Image, ImageDraw

from telugu_book.pdf_pages import is_two_page_spread, preprocess
from telugu_book.prose_text import (
    is_garbage_source, is_plausible_heading, source_text_quality)
from telugu_book.segmentation import segment_pages
from telugu_book.web import archive_hints, clean_archive_title


def _page(width=1200, height=900, spread=False):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    if spread:
        for x0 in (80, width // 2 + 80):
            for y in range(100, height - 100, 55):
                draw.rectangle([x0, y, x0 + width // 2 - 160, y + 18],
                               fill="black")
    else:
        # One landscape page: lines cross the centre, no gutter.
        for y in range(100, height - 100, 55):
            draw.rectangle([80, y, width - 80, y + 18], fill="black")
    return image


class SpreadDetectionTests(unittest.TestCase):
    def test_landscape_single_page_is_not_split(self):
        image = _page()
        self.assertFalse(is_two_page_spread(image))
        self.assertEqual(len(preprocess(image, "auto", True)), 1)

    def test_true_spread_with_gutter_is_split(self):
        image = _page(spread=True)
        self.assertTrue(is_two_page_spread(image))
        self.assertEqual(len(preprocess(image, "auto", True)), 2)


class GarbageGateTests(unittest.TestCase):
    def test_clean_hindi_mantra_is_good(self):
        text = ("नीचे लिखा मन्त्र पढ़कर शरीरपर जल छिड़के। "
                "ॐ अपवित्रः पवित्रो वा सर्वावस्थां गतोऽपि वा। "
                "यः स्मरेत् पुण्डरीकाक्षं स बाह्याभ्यन्तरः शुचिः॥")
        self.assertNotEqual(
            source_text_quality(text, "hindi")["verdict"], "bad")

    def test_split_line_garbage_is_bad(self):
        text = ("52 ओ घन | | बल | किय कि है 0 >८ रे < & 350 रस 2 क्र "
                "हु ह कि हां उप 22 25 2382 7228 + > ; कु, 92 7»/5. "
                "82.2: च्ऊ 8.5 & + +7245 # 0 हर - 7 42 ट + < न 3 2 «3")
        self.assertTrue(is_garbage_source(text, "hindi"))

    def test_garbage_heading_rejected_real_heading_kept(self):
        self.assertFalse(is_plausible_heading(
            "306. 54 स्प अबाह नषा हि 0", "hindi"))
        self.assertTrue(is_plausible_heading(
            "(प्रातःकालका विनियोग और मन्त्र)", "hindi"))


class SandhyaLikeSegmentationTests(unittest.TestCase):
    def test_parenthesised_section_and_mantra_paragraph(self):
        pages = [(6, "\n".join([
            "संध्या",
            "नीचे लिखा विनियोग पढ़कर पृथ्वीपर जल छोड़े।",
            "पृथ्वीति मन्त्रस्य मेरूपृष्ठ ऋषिः सुतलं छन्दः कूर्मो देवता "
            "आसने विनियोगः॥",
            "(प्रातःकालका विनियोग और मन्त्र)",
            "नीचे लिखा विनियोग पढ़कर पृथ्वीपर जल छोड़ दे।",
            "CC-0. Mumukshu Bhawan Varanasi Collection. "
            "Digitized by eGangotri",
        ]))]
        chapters, verses = segment_pages(pages, "hindi")
        titles = [c.title_source for c in chapters]
        self.assertIn("(प्रातःकालका विनियोग और मन्त्र)", titles)
        texts = [v.source_text for v in verses]
        self.assertTrue(any(t.endswith("विनियोगः॥") for t in texts))
        self.assertFalse(any("Digitized by" in t for t in texts))


class ArchiveHintTests(unittest.TestCase):
    def test_hints_title_language_full_text_pages(self):
        metadata = {
            "metadata": {"title": "Sandhya Gita Press",
                         "creator": "Gita Press",
                         "ocr_detected_lang": "hi",
                         "ocr_detected_script": ["Devanagari"]},
            "files": [
                {"name": "Sandhya - Gita Press.pdf", "source": "original"},
                {"name": "Sandhya - Gita Press_djvu.txt", "size": "30682"},
                {"name": "Sandhya - Gita Press_jp2.zip",
                 "format": "Single Page Processed JP2 ZIP",
                 "filecount": "20"},
            ],
        }
        hints = archive_hints(metadata, "GpUz_sandhya-gita-press")
        self.assertEqual(hints["title"], "Sandhya Gita Press")
        self.assertEqual(hints["language_hint"], "hindi")
        self.assertEqual(hints["page_count"], 20)
        self.assertIn("_djvu.txt", hints["full_text_url"])
        self.assertEqual(
            clean_archive_title("", "GpUz_sandhya-gita-press"),
            "Sandhya Gita Press")


if __name__ == "__main__":
    unittest.main()
