"""Core scanned-PDF feature helpers (scanned_features.py).

Pure/local only: OCR text in, dicts/strings out; PIL images for the
cleanup helpers.  No network, no LLM, no files.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import scanned_features as sf

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False

TELUGU_PAGE = ("ఇది తెలుగు పుస్తకంలోని మొదటి పేరా. ఇందులో చాలా "
               "పదాలు ఉన్నాయి, అవి సరిగ్గా చదవబడాలి.")


class LanguageDetectionTests(unittest.TestCase):
    def test_telugu(self):
        result = sf.detect_language(TELUGU_PAGE)
        self.assertEqual(result["language"], "telugu")
        self.assertEqual(result["script"], "telugu")
        self.assertEqual(result["ocr_language"], "telugu")
        self.assertEqual(result["ocr_langs"], "tel")
        self.assertGreater(result["confidence"], 0.9)

    def test_english(self):
        result = sf.detect_language(
            "This is the first paragraph of the book and it has "
            "plenty of English words in it.")
        self.assertEqual(result["language"], "english")
        self.assertEqual(result["ocr_langs"], "eng")

    def test_telugu_english_mixed(self):
        result = sf.detect_language(
            TELUGU_PAGE + " This section explains the history of "
            "the temple in English words here.")
        self.assertEqual(result["language"], "telugu-english")
        self.assertEqual(result["ocr_langs"], "tel+eng")
        self.assertTrue(result["mixed"])

    def test_sanskrit_vs_hindi_devanagari(self):
        sanskrit = sf.detect_language(
            "॥ अथ श्लोकः ॥ ऋषिः उवाच इति नमः ॥ ततः एवम् ॥")
        self.assertEqual(sanskrit["language"], "sanskrit")
        self.assertEqual(sanskrit["ocr_langs"], "san+hin")
        hindi = sf.detect_language(
            "यह किताब हिंदी में है और इसमें बहुत कुछ लिखा है।")
        self.assertEqual(hindi["language"], "hindi")
        self.assertEqual(hindi["ocr_langs"], "hin")

    def test_other_indic_script_and_unknown(self):
        tamil = sf.detect_language("இது ஒரு தமிழ் புத்தகம் ஆகும் இதில்")
        self.assertEqual(tamil["script"], "tamil")
        self.assertEqual(tamil["language"], "tamil")
        empty = sf.detect_language("12345 !!!")
        self.assertEqual(empty["language"], "unknown")
        self.assertEqual(empty["confidence"], 0.0)

    def test_from_pages(self):
        result = sf.detect_language_from_pages(
            [(1, TELUGU_PAGE), (2, TELUGU_PAGE)])
        self.assertEqual(result["language"], "telugu")
        self.assertEqual(result["pages_sampled"], 2)


@unittest.skipUnless(HAS_PIL, "Pillow not installed")
class BlankPageTests(unittest.TestCase):
    def test_image_stats(self):
        stats = sf.image_stats(Image.new("L", (100, 100), 255))
        self.assertEqual(stats["ink_ratio"], 0.0)
        self.assertEqual(stats["white_ratio"], 1.0)
        black = sf.image_stats(Image.new("L", (100, 100), 0))
        self.assertEqual(black["ink_ratio"], 1.0)

    def test_blank_text_and_image(self):
        white = Image.new("L", (100, 140), 255)
        self.assertTrue(sf.is_blank_page(text="", image=white))
        self.assertTrue(sf.is_blank_page(text="12", image=white))
        assessment = sf.blank_page_assessment(text="12", image=white)
        self.assertIn("only a printed page number", assessment["reasons"])

    def test_content_vetoes_blank(self):
        white = Image.new("L", (100, 140), 255)
        # OCR read real text: not blank even if the scan looks faint.
        self.assertFalse(sf.is_blank_page(text=TELUGU_PAGE, image=white))
        # Picture plate: no text but plenty of ink.
        plate = Image.new("L", (100, 140), 255)
        ImageDraw.Draw(plate).rectangle([10, 10, 90, 130], fill=0)
        self.assertFalse(sf.is_blank_page(text="", image=plate))

    def test_text_only_and_no_evidence(self):
        self.assertTrue(sf.is_blank_page(text="  \n "))
        self.assertFalse(sf.is_blank_page(text=TELUGU_PAGE))
        self.assertFalse(sf.is_blank_page())


class DuplicateTests(unittest.TestCase):
    PAGE_A = ("ఒకే పాఠ్యం ఇక్కడ చాలా పదాలతో ఉంది, మళ్లీ మళ్లీ "
              "చెప్పడం జరిగింది ఈ పేజీలో స్పష్టంగా.")
    PAGE_B = ("వేరే పాఠ్యం పూర్తిగా భిన్నమైన విషయం గురించి రాసినది, "
              "ఇందులో ఇతర విషయాలు చర్చించబడ్డాయి.")

    def test_fingerprint_ignores_folio_and_case(self):
        self.assertEqual(
            sf.page_fingerprint(self.PAGE_A + "\n- 5 -"),
            sf.page_fingerprint(self.PAGE_A + "\n- 9 -"))
        self.assertNotEqual(sf.page_fingerprint(self.PAGE_A),
                            sf.page_fingerprint(self.PAGE_B))

    def test_similarity(self):
        self.assertEqual(sf.text_similarity(self.PAGE_A, self.PAGE_A), 1.0)
        self.assertLess(sf.text_similarity(self.PAGE_A, self.PAGE_B), 0.5)
        self.assertEqual(sf.text_similarity("", ""), 1.0)
        self.assertEqual(sf.text_similarity(self.PAGE_A, ""), 0.0)
        near = self.PAGE_A.replace("స్పష్టంగా", "స్పష్టముగా")
        self.assertGreater(sf.text_similarity(self.PAGE_A, near), 0.8)

    def test_find_duplicate_pages(self):
        groups = sf.find_duplicate_pages(
            [self.PAGE_A, self.PAGE_B, self.PAGE_A + "\n- 7 -", "", ""])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["pages"], [1, 3])
        self.assertEqual(groups[0]["similarity"], 1.0)

    @unittest.skipUnless(HAS_PIL, "Pillow not installed")
    def test_image_fingerprint(self):
        image = Image.new("L", (64, 64), 255)
        ImageDraw.Draw(image).rectangle([0, 0, 31, 63], fill=0)
        fingerprint = sf.image_fingerprint(image)
        self.assertEqual(sf.image_similarity(fingerprint, fingerprint), 1.0)
        self.assertEqual(sf.image_similarity(image, image), 1.0)
        inverted = Image.new("L", (64, 64), 255)
        ImageDraw.Draw(inverted).rectangle([32, 0, 63, 63], fill=0)
        self.assertLess(sf.image_similarity(image, inverted), 0.6)


class PrintedPageNumberTests(unittest.TestCase):
    def test_bare_and_decorated_numbers(self):
        self.assertEqual(sf.detect_printed_page_number(
            "పాఠ్యం ఇక్కడ\nమరో వాక్యం\n- 12 -"), 12)
        self.assertEqual(sf.detect_printed_page_number(
            "[౧౨]\nపాఠ్యం ఇక్కడ ఉంది"), 12)
        self.assertEqual(sf.detect_printed_page_number(
            "पाठ यहाँ है\nपृष्ठ १२"), 12)
        self.assertEqual(sf.detect_printed_page_number(
            "Front matter text\nxii"), 12)

    def test_labelled_and_running_head(self):
        self.assertEqual(sf.detect_printed_page_number(
            "Body text\nPage 34"), 34)
        self.assertEqual(sf.detect_printed_page_number(
            "నా పుస్తకం | 12\nపాఠ్యం"), 12)
        info = sf.printed_page_number_info("నా పుస్తకం | 12\nపాఠ్యం")
        self.assertEqual(info["position"], "top")
        self.assertEqual(info["number"], 12)

    def test_body_numbers_are_not_folios(self):
        text = "\n".join(["మొదటి వాక్యం", "రెండవ వాక్యం", "మూడవ వాక్యం",
                          "12", "నాల్గవ వాక్యం", "ఐదవ వాక్యం",
                          "ఆరవ వాక్యం"])
        self.assertIsNone(sf.detect_printed_page_number(text))
        self.assertIsNone(sf.detect_printed_page_number("పాఠ్యం మాత్రమే"))

    def test_parse_number_token(self):
        self.assertEqual(sf.parse_number_token("౧౨౩"), 123)
        self.assertEqual(sf.parse_number_token("१२३"), 123)
        self.assertEqual(sf.parse_number_token("xiv"), 14)
        self.assertIsNone(sf.parse_number_token("hello"))
        self.assertIsNone(sf.parse_number_token("iiii"))

    def test_strip_printed_page_number(self):
        self.assertEqual(
            sf.strip_printed_page_number("పాఠ్యం\n- 12 -"), "పాఠ్యం")
        self.assertEqual(
            sf.strip_printed_page_number("నా పుస్తకం | 12\nపాఠ్యం"),
            "నా పుస్తకం\nపాఠ్యం")
        self.assertEqual(sf.strip_printed_page_number("పాఠ్యం"), "పాఠ్యం")


class TitleFilenameTests(unittest.TestCase):
    def test_suggest_title(self):
        pages = ["౧\nశ్రీ రామాయణం\nరచయిత పేరు\nISBN 978-00-000"]
        self.assertEqual(sf.suggest_title(pages), "శ్రీ రామాయణం")
        self.assertEqual(
            sf.suggest_title(["Chapter 1\n" + TELUGU_PAGE],
                             filename="my-book_scan.pdf"),
            "my book scan")
        self.assertEqual(sf.suggest_title([""]), "Scanned Book")

    def test_safe_filename_keeps_telugu(self):
        self.assertEqual(
            sf.safe_filename("శ్రీ రామాయణం: భాగం/1", "pdf"),
            "శ్రీ-రామాయణం-భాగం-1.pdf")
        self.assertEqual(sf.safe_filename('a<b>c:d"e|f?g*h'), "a-b-c-d-e-f-g-h")
        self.assertEqual(sf.safe_filename(""), "scanned-book")
        self.assertEqual(sf.safe_filename("CON"), "CON-book")
        self.assertEqual(sf.safe_filename("name...", ".PDF"), "name.pdf")
        long_name = sf.safe_filename("పుస్తకం " * 40, "pdf", max_length=40)
        self.assertLessEqual(len(long_name), 40)
        self.assertTrue(long_name.endswith(".pdf"))


class SpellCheckTests(unittest.TestCase):
    def test_known_words_not_flagged(self):
        self.assertEqual(sf.check_telugu_spelling("పుస్తకం తెలుగు ధర్మం"), [])
        # Known stem + common suffix counts as known.
        self.assertEqual(sf.check_telugu_spelling("పుస్తకంలో"), [])

    def test_unknown_flagged_with_suggestions_never_changed(self):
        text = "పుస్తకన్ అబబబబ పుస్తకన్"
        flagged = sf.check_telugu_spelling(text)
        by_word = {item["word"]: item for item in flagged}
        self.assertEqual(by_word["పుస్తకన్"]["count"], 2)
        suggestions = [s["word"] for s in by_word["పుస్తకన్"]["suggestions"]]
        self.assertIn("పుస్తకం", suggestions)
        self.assertIn("అబబబబ", by_word)
        report = sf.spelling_report(text)
        self.assertFalse(report["auto_changed"])
        self.assertEqual(report["checked"], 3)
        self.assertEqual(report["unknown"], 3)

    def test_wordlist_includes_glossary_and_extra(self):
        wordlist = sf.telugu_wordlist(extra_words=["కస్టమ్‌పదం"])
        self.assertIn("పుస్తకం", wordlist)
        self.assertIn("కస్టమ్‌పదం", wordlist)
        # A Telugu gloss word from the bundled Sanskrit glossary.
        self.assertIn("మరియు", wordlist)
        self.assertGreater(len(wordlist), len(sf.COMMON_TELUGU_WORDS))


class TableColumnTests(unittest.TestCase):
    TABLE = "పేరు  వయసు  ఊరు\nరాము  30  గ్రామం\nసీత  25  నగరం"

    def test_split_and_tabular(self):
        self.assertEqual(sf.split_columns("a  b\tc"), ["a", "b", "c"])
        self.assertEqual(sf.split_columns("| a | b |"), ["a", "b"])
        self.assertEqual(sf.split_columns("plain prose line"),
                         ["plain prose line"])
        self.assertTrue(sf.is_tabular_line("a  b"))
        self.assertFalse(sf.is_tabular_line("plain prose"))
        self.assertFalse(sf.is_tabular_line("|---|---|"))

    def test_detect_and_extract_table(self):
        info = sf.detect_table(self.TABLE)
        self.assertTrue(info["is_table"])
        self.assertEqual(info["column_count"], 3)
        self.assertEqual(info["rows"][1], ["రాము", "30", "గ్రామం"])
        self.assertFalse(sf.detect_table("ఒక వాక్యం\nమరో వాక్యం")["is_table"])
        tables = sf.extract_tables("పరిచయం\n" + self.TABLE + "\nముగింపు")
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]["start_line"], 1)

    def test_markdown_table(self):
        markdown = sf.rows_to_markdown_table(
            [["పేరు", "వయసు"], ["రా|ము", "30"]])
        self.assertIn("| పేరు | వయసు |", markdown)
        self.assertIn("రా\\|ము", markdown)
        preserved = sf.text_to_markdown_preserving_tables(
            "పరిచయ వాక్యం\n\n" + self.TABLE)
        self.assertIn("| --- |", preserved)
        self.assertIn("పరిచయ వాక్యం", preserved)

    def test_two_column_boxes_reading_order(self):
        boxes = ([{"text": f"L{i}", "x": 10, "y": i * 20, "w": 200,
                   "h": 12} for i in range(5)] +
                 [{"text": f"R{i}", "x": 300, "y": i * 20, "w": 200,
                   "h": 12} for i in range(5)])
        result = sf.detect_columns_from_boxes(boxes, page_width=520)
        self.assertEqual(result["column_count"], 2)
        self.assertEqual(result["reading_order_text"].splitlines(),
                         [f"L{i}" for i in range(5)] +
                         [f"R{i}" for i in range(5)])
        single = sf.detect_columns_from_boxes(boxes[:5], page_width=520)
        self.assertEqual(single["column_count"], 1)


class ChapterTests(unittest.TestCase):
    def test_heading_parsing(self):
        self.assertEqual(sf.chapter_heading_info("Chapter 3")["number"], 3)
        self.assertEqual(sf.chapter_heading_info("Part II")["number"], 2)
        self.assertEqual(
            sf.chapter_heading_info("అధ్యాయం ౩: ప్రయాణం")["number"], 3)
        self.assertEqual(sf.chapter_heading_info("౩వ అధ్యాయం")["number"], 3)
        self.assertEqual(sf.chapter_heading_info("अध्याय ३")["number"], 3)
        self.assertEqual(sf.chapter_heading_info("# శీర్షిక")["title"],
                         "శీర్షిక")
        self.assertIsNone(sf.chapter_heading_info("అధ్యాయం గురించి చెప్పాడు"))
        self.assertIsNone(sf.chapter_heading_info(TELUGU_PAGE))

    def test_split_into_chapters(self):
        chapters = sf.detect_chapters([
            "ముందుమాట పాఠ్యం ఇక్కడ ఉంది.\n\nChapter 1\nమొదటి పాఠ్యం.",
            "ఇంకా మొదటి అధ్యాయ పాఠ్యం.\nఅధ్యాయం ౨\nరెండవ పాఠ్యం.",
        ])
        self.assertEqual([c["title"] for c in chapters],
                         [None, "Chapter 1", "అధ్యాయం ౨"])
        self.assertEqual(chapters[1]["start_page"], 1)
        self.assertEqual(chapters[1]["end_page"], 2)
        self.assertIn("మొదటి పాఠ్యం", chapters[1]["text"])

    def test_no_headings_single_chapter(self):
        chapters = sf.split_into_chapters([TELUGU_PAGE])
        self.assertEqual(len(chapters), 1)
        self.assertIsNone(chapters[0]["title"])


class ExportTests(unittest.TestCase):
    PAGES = [(1, "Chapter 1\n\n" + TELUGU_PAGE),
             (2, "పేరు  వయసు\nరాము  30\nసీత  25")]

    def test_pages_to_markdown(self):
        markdown = sf.pages_to_markdown(self.PAGES, title="నా పుస్తకం")
        self.assertTrue(markdown.startswith("# నా పుస్తకం"))
        self.assertIn("<!-- page 1 -->", markdown)
        self.assertIn("## Chapter 1", markdown)
        self.assertIn("| పేరు | వయసు |", markdown)

    def test_chapters_to_markdown(self):
        chapters = sf.detect_chapters([text for _, text in self.PAGES])
        markdown = sf.chapters_to_markdown(chapters, title="Book")
        self.assertIn("## Chapter 1", markdown)
        # Heading emitted once, not duplicated in the body.
        self.assertEqual(markdown.count("Chapter 1"), 1)
        via_pages = sf.pages_to_markdown(chapters, title="Book")
        self.assertEqual(via_pages, markdown)

    def test_pages_to_html_escapes(self):
        html_doc = sf.pages_to_html(
            [(1, "<script>alert(1)</script>\n\n" + TELUGU_PAGE)],
            title="<b>Title</b>")
        self.assertIn("<!DOCTYPE html>", html_doc)
        self.assertIn('lang="te"', html_doc)
        self.assertNotIn("<script>alert", html_doc)
        self.assertIn("&lt;script&gt;", html_doc)
        self.assertIn("&lt;b&gt;Title&lt;/b&gt;", html_doc)

    def test_chapters_to_html_table(self):
        html_doc = sf.pages_to_html(self.PAGES, title="Book",
                                    split_chapters=True)
        self.assertIn("<h2>Chapter 1</h2>", html_doc)
        self.assertIn("<table>", html_doc)
        self.assertIn("<th>పేరు</th>", html_doc)


class HeaderFooterWatermarkTests(unittest.TestCase):
    def make_pages(self):
        pages = []
        for i in range(1, 7):
            body = "\n".join(
                f"ఇది {i}వ పేజీలోని {j}వ వాక్యం, చాలా పదాలతో ఉంది."
                for j in range(1, 7))
            pages.append({"page_no": i, "text":
                          f"నా పుస్తకం | {i}\n{body}\nwww.example.com"})
        return pages

    def test_find_and_remove_headers_footers(self):
        pages = self.make_pages()
        repeated = sf.find_repeated_lines(pages)
        keys = {entry["key"] for entry in repeated}
        self.assertTrue(any("పుస్తకం" in key for key in keys))
        cleaned, removed = sf.remove_headers_footers(
            pages, return_report=True)
        self.assertTrue(removed)
        for page in cleaned:
            self.assertNotIn("నా పుస్తకం |", page["text"])
            self.assertNotIn("www.example.com", page["text"])
            self.assertIn("వాక్యం", page["text"])  # body kept

    def test_short_document_keeps_body(self):
        pages = [{"page_no": 1, "text": TELUGU_PAGE},
                 {"page_no": 2, "text": TELUGU_PAGE}]
        cleaned = sf.remove_headers_footers(pages, min_ratio=0.9)
        self.assertIn("పుస్తకంలోని", cleaned[0]["text"])

    def test_remove_watermarks(self):
        pages = []
        for i in range(1, 6):
            pages.append({"page_no": i, "text":
                          f"పాఠ్యం {i} ఇక్కడ చాలా పదాలతో ఉంది.\n"
                          "DRAFT - DO NOT COPY\n"
                          f"మరో వాక్యం {i} కూడా ఇక్కడ ఉంది."})
        cleaned, report = sf.remove_watermarks(pages, return_report=True)
        self.assertTrue(all("DRAFT" not in p["text"] for p in cleaned))
        self.assertTrue(any("DRAFT" in r["line"] for r in report))

    def test_combined_strip(self):
        cleaned, report = sf.strip_headers_footers_watermarks(
            self.make_pages(), return_report=True)
        self.assertIn("headers_footers", report)
        self.assertIn("watermarks", report)
        self.assertNotIn("www.example.com", cleaned[0]["text"])


@unittest.skipUnless(HAS_PIL, "Pillow not installed")
class ImageCleanupTests(unittest.TestCase):
    def text_image(self):
        image = Image.new("L", (600, 400), 255)
        draw = ImageDraw.Draw(image)
        for y in range(50, 380, 30):
            for x in range(50, 550, 40):
                draw.rectangle([x, y, x + 30, y + 6], fill=0)
        return image

    def test_enhance_faded_does_not_mutate(self):
        faded = Image.new("L", (100, 100), 230)
        ImageDraw.Draw(faded).rectangle([10, 10, 90, 20], fill=180)
        enhanced = sf.enhance_faded_image(faded)
        self.assertEqual(faded.getpixel((50, 15)), 180)
        self.assertLess(enhanced.getpixel((50, 15)), 180)
        self.assertGreater(sf.image_stats(enhanced)["stddev"],
                           sf.image_stats(faded)["stddev"])

    def test_binarize_otsu_and_fixed(self):
        image = Image.new("L", (100, 100), 240)
        ImageDraw.Draw(image).rectangle([0, 0, 49, 99], fill=60)
        threshold = sf.otsu_threshold(image)
        self.assertTrue(60 <= threshold < 240)
        binary = sf.binarize_image(image)
        self.assertEqual(set(binary.getdata()), {0, 255})
        self.assertEqual(sf.threshold_image(image, threshold=100)
                         .getpixel((10, 10)), 0)

    def test_crop_margins(self):
        image = Image.new("L", (200, 200), 255)
        ImageDraw.Draw(image).rectangle([50, 60, 99, 109], fill=0)
        cropped = sf.crop_margins(image, padding=10)
        self.assertEqual(cropped.size, (70, 70))
        blank = Image.new("L", (50, 50), 255)
        self.assertEqual(sf.crop_margins(blank).size, (50, 50))

    def test_skew_estimate_and_deskew(self):
        image = self.text_image()
        self.assertAlmostEqual(sf.estimate_skew_angle(image), 0.0,
                               delta=0.3)
        # PIL rotate(-3) slopes lines down to the right: skew +3.
        skewed = image.rotate(-3, resample=Image.BICUBIC, fillcolor=255)
        self.assertAlmostEqual(sf.estimate_skew_angle(skewed), 3.0,
                               delta=0.4)
        fixed = sf.deskew_image(skewed)
        self.assertAlmostEqual(sf.estimate_skew_angle(fixed), 0.0,
                               delta=0.4)
        self.assertEqual(sf.estimate_skew_angle(
            Image.new("L", (100, 100), 255)), 0.0)

    def test_cleanup_pipeline(self):
        image = self.text_image().convert("RGB")
        result = sf.cleanup_page_image(image, enhance=True,
                                       binarize=True, crop=True)
        self.assertEqual(result.mode, "L")
        self.assertLess(result.width, image.width)


if __name__ == "__main__":
    unittest.main()
