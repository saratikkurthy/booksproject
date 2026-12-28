import unittest
from PIL import Image, ImageDraw
from telugu_book import APP_BUILD
from telugu_book.config import Config
from telugu_book.pdf_pages import preprocess
from telugu_book.prose_text import (choose_cleaner_ocr, dedupe_adjacent_sentences,
    is_plausible_heading, is_publisher_matter, normalize_om_misreads,
    split_archive_ocr_pages)
from telugu_book.segmentation import segment_pages
from telugu_book.web import _options_from

class ArchiveOcrQualityTests(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
    def test_om_only_in_mantra_context(self):
        self.assertIn("ॐ पृथ्वि", normalize_om_misreads("३% पृथ्वि त्वया धृता लोका॥"))
        self.assertIn("3% छूट", normalize_om_misreads("मूल्य पर 3% छूट है"))
        self.assertIn("‘ॐ’ के साथ गायत्री", normalize_om_misreads("‘3%’ के साथ गायत्री-मन्त्र पढ़े"))
    def test_archive_split_by_watermark(self):
        text = "पहला पृष्ठ\nCC-0. Mumukshu Bhawan Varanasi Collection. Digitized by eGangotri\nदूसरा\nCC-0. X Collection. Digitized by eGangotri\nतीसरा"
        pages = split_archive_ocr_pages(text, expected_pages=3)
        self.assertEqual(len(pages), 3)
        self.assertNotIn("Digitized", " ".join(pages))
        self.assertEqual(split_archive_ocr_pages("no separators", 20), [])
    def test_choose_cleaner(self):
        local = "क ख ग 123 %%% | | 52 7228"
        arch = "नीचे लिखा मन्त्र पढ़कर शरीरपर जल छिड़के। ॐ अपवित्रः पवित्रो वा सर्वावस्थां गतोऽपि वा॥"
        chosen, src, _, _ = choose_cleaner_ocr(local, arch, "hindi", "auto")
        self.assertEqual(src, "archive"); self.assertIn("अपवित्र", chosen)
        self.assertEqual(choose_cleaner_ocr(local, arch, "hindi", "off")[1], "local")
    def test_publisher_matter_not_heading_or_body(self):
        shop = "११. गीताप्रेस पुस्तक-दूकान; इन्दोर-452001 फोन (0731) 52651"
        self.assertTrue(is_publisher_matter(shop))
        self.assertFalse(is_plausible_heading(shop, "hindi"))
        pages = [(1, "प्रकाशक--गोबिन्दभवन, गीताप्रेस\nमूल्य--एक रुपया\nमुद्रक--गीताप्रेस फोन (0551) 334721"),
                 (2, "नीचे लिखा मन्त्र पढ़कर जल छिड़के।"), (3, "फिर आचमन करे।"),
                 (4, "गायत्री-मन्त्र का जप करे।"), (5, shop + "\nगीताप्रेस की निजी दूकानें तथा संस्थाएँ")]
        chapters, verses = segment_pages(pages, "hindi")
        self.assertEqual(len(chapters), 1)
        self.assertFalse(any("दूकान" in v.source_text or "प्रकाशक" in v.source_text for v in verses))
    def test_duplicate_sentence_and_paragraph_removed(self):
        self.assertEqual(dedupe_adjacent_sentences("संकल्प पढ़े। संकल्प पढ़े। फिर आचमन करे।").count("संकल्प"), 1)
        pages = [(1, "दाहिने हाथमें जल लेकर संकल्प पढ़े।\n\nदाहिने हाथमें जल लेकर संकल्प पढ़े।")]
        _, verses = segment_pages(pages, "hindi")
        self.assertEqual(len(verses), 1)
    def test_small_landscape_upscaled_with_border(self):
        img = Image.new("RGB", (1200, 800), "white"); d = ImageDraw.Draw(img)
        for y in range(80, 720, 60): d.rectangle([80, y, 1120, y+16], fill="black")
        out = preprocess(img, "never", True)
        self.assertEqual(len(out), 1); self.assertGreater(out[0].width, 2000)
    def test_config_and_web_option(self):
        Config(archive_ocr_mode="prefer").validate()
        with self.assertRaises(ValueError): Config(archive_ocr_mode="x").validate()
        opts = _options_from({"archive_ocr_mode": "prefer", "source_language": "hindi"})
        self.assertEqual(opts["archive_ocr_mode"], "prefer")
if __name__ == "__main__": unittest.main()
