import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.checkpoint import CheckpointStore, fingerprint
from telugu_book.docx_book import build_docx
from telugu_book.generation import correct_ocr_page, ensure_summary, generate_verse
from telugu_book.images import ImageBackendError, LocalImageGenerator
from telugu_book.llm import parse_json_response
from telugu_book.models import UNREADABLE, Chapter, Verse, WordMeaning
from telugu_book.pdf_pages import parse_page_range, preprocess
from telugu_book.segmentation import segment_pages
from telugu_book.transliteration import devanagari_to_telugu, word_count


class FakeLLM:
    """Deterministic stand-in: proves validation/re-ask without a real model."""

    def __init__(self):
        self.calls = []
        self.summary_attempts = 0

    def generate(self, system, prompt, json_mode=False, temperature=0.2, max_tokens=None):
        self.calls.append(prompt)
        if json_mode:
            return json.dumps({"words": [
                {"word": "ధర్మక్షేత్రే", "meaning": "ధర్మక్షేత్రంలో"},
                {"word": "కురుక్షేత్రే", "meaning": "కురుక్షేత్రంలో"},
            ]}, ensure_ascii=False)
        if "vivaranam" in prompt or "expanded explanation" in prompt:
            self.summary_attempts += 1
            if self.summary_attempts == 1:
                return "చిన్న వివరణ."  # too short: must be regenerated
            return ("ఇది సామాన్య పాఠకుడికి సులభంగా అర్థమయ్యే వివరణ. "
                    "కురుక్షేత్రం అనే పవిత్ర స్థలంలో రెండు సైన్యాలు "
                    "యుద్ధానికి సిద్ధంగా నిలబడ్డాయి. ధృతరాష్ట్రుడు "
                    "అక్కడ ఏమి జరిగిందో తెలుసుకోవాలని ఆత్రుతగా అడుగుతున్నాడు. "
                    "ఈ ప్రశ్నతోనే మొత్తం గీతా సంవాదం ప్రారంభమవుతుంది.")
        return "ధృతరాష్ట్రుడు కురుక్షేత్రంలో ఏమి జరిగిందని అడుగుతున్నాడు."


class TransliterationTests(unittest.TestCase):
    def test_gita_1_1(self):
        self.assertEqual(
            devanagari_to_telugu("धर्मक्षेत्रे कुरुक्षेत्रे"),
            "ధర్మక్షేత్రే కురుక్షేత్రే",
        )

    def test_conjuncts_digits_danda(self):
        self.assertEqual(devanagari_to_telugu("श्रीकृष्णः ॥ १ ॥"), "శ్రీకృష్ణః ॥ ౧ ॥")
        self.assertEqual(devanagari_to_telugu("ॐ"), "౐")


class SegmentationTests(unittest.TestCase):
    def test_chapters_verses_unreadable(self):
        text = (
            "अथ प्रथमोऽध्यायः\n"
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥\n"
            f"{UNREADABLE}\n"
            "द्वितीयोऽध्यायः\n"
            "सञ्जय उवाच ।\n"
            "दृष्ट्वा तु पाण्डवानीकम् ॥ २ ॥\n"
        )
        chapters, verses = segment_pages([(1, text)])
        self.assertGreaterEqual(len(chapters), 2)
        self.assertEqual(verses[0].number, "1")
        self.assertIn("ధర్మక్షేత్రే", verses[0].telugu)
        self.assertTrue(any(v.is_unreadable for v in verses))

    def test_one_unreadable_line_does_not_swallow_readable_commentary(self):
        text = (
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
            f"{UNREADABLE}\n"
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥\n"
        )
        _, verses = segment_pages([(107, text)])
        readable = [v for v in verses if not v.is_unreadable]
        self.assertEqual(len(readable), 2)
        self.assertEqual(sum(v.is_unreadable for v in verses), 1)

    def test_long_commentary_is_split_for_llm(self):
        text = " ".join(["धर्मः कर्म च फलम् ।"] * 200)
        _, verses = segment_pages([(107, text)])
        self.assertGreater(len(verses), 1)
        self.assertTrue(all(len(v.devanagari) <= 1400 for v in verses))


class CheckpointTests(unittest.TestCase):
    def test_fingerprint_guard_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp) / "ckpt", log=lambda m: None)
            fp = fingerprint({"a": 1})
            store.write_guarded_text("page-0001.raw", "धर्म", fp)
            self.assertEqual(store.read_guarded_text("page-0001.raw", fp), "धर्म")
            # Changed source/settings: old checkpoint ignored, not mixed.
            self.assertIsNone(
                store.read_guarded_text("page-0001.raw", fingerprint({"a": 2}))
            )
            store.mark_failed("v000001", "generation", "boom")
            self.assertTrue(store.is_failed("v000001"))
            store.clear_failed("v000001")
            self.assertFalse(store.is_failed("v000001"))


class GenerationTests(unittest.TestCase):
    def test_correction_cannot_replace_page_with_unreadable_markers(self):
        class MarkerLLM:
            def generate(self, system, prompt, json_mode=False,
                         temperature=0.2, max_tokens=None):
                return "\n".join([UNREADABLE] * 20)

        raw = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n" * 10
        self.assertEqual(correct_ocr_page(MarkerLLM(), raw), raw)
    def test_summary_must_be_longer_than_tatparyam(self):
        verse = Verse("v000001", 1, 1, "1", "धर्मक्षेत्रे कुरुक्षेत्रे",
                      telugu="ధర్మక్షేత్రే కురుక్షేత్రే")
        llm = FakeLLM()
        generate_verse(llm, verse)
        self.assertTrue(verse.pratipadartha)
        self.assertGreater(word_count(verse.summary), word_count(verse.tatparyam))
        self.assertEqual(llm.summary_attempts, 2)  # short summary was regenerated

    def test_parse_json_with_fences(self):
        self.assertEqual(parse_json_response('```json\n{"a": 1}\n```'), {"a": 1})

    def test_parse_truncated_pratipadartha_json(self):
        text = ('{"words": [{"word": "ధర్మః", "meaning": "ధర్మం"}, '
                '{"word": "కర్మ", "meaning": "పని"}, {"word": "ఫల')
        data = parse_json_response(text)
        self.assertEqual(len(data["words"]), 2)


class PreprocessTests(unittest.TestCase):
    def test_dark_background_scan_is_inverted(self):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (800, 600), "black")
        ImageDraw.Draw(image).rectangle((100, 100, 700, 160), fill="white")
        parts = preprocess(image, "never", False)
        self.assertEqual(len(parts), 1)
        self.assertGreater(
            parts[0].convert("L").getpixel(
                (parts[0].width // 2, parts[0].height // 2)), 200)

    def test_gray_paper_is_not_inverted(self):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (800, 600), (113, 113, 113))
        ImageDraw.Draw(image).rectangle((100, 100, 700, 160), fill="black")
        parts = preprocess(image, "never", False)
        self.assertLess(parts[0].convert("L").getpixel((400, 130)), 50)

    def test_bright_page_cropped_from_black_background(self):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (2000, 1400), "black")
        draw = ImageDraw.Draw(image)
        draw.rectangle((700, 400, 1300, 1000), fill="white")
        draw.rectangle((760, 500, 1240, 540), fill="black")
        parts = preprocess(image, "never", False)
        self.assertLess(parts[0].width, 800)
        self.assertLess(parts[0].height, 800)
        self.assertGreater(parts[0].convert("L").getpixel((20, 20)), 200)


class PageRangeTests(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(parse_page_range("1-2", 10), [1, 2])
        self.assertEqual(parse_page_range("1-3,9", 10), [1, 2, 3, 9])
        with self.assertRaises(ValueError):
            parse_page_range("1-99", 10)


class DocxTests(unittest.TestCase):
    def test_docx_has_toc_field_bookmark_hyperlink_and_order(self):
        chapters = [Chapter(1, "प्रथमोऽध्यायः", "ప్రథమోఽధ్యాయః", 1)]
        verse = Verse(
            "v000001", 1, 1, "1", "धर्मक्षेत्रे कुरुक्षेत्रे",
            telugu="ధర్మక్షేత్రే కురుక్షేత్రే",
            pratipadartha=[WordMeaning("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో")],
            tatparyam="ఇది తాత్పర్యం.",
            summary="ఇది తాత్పర్యం కంటే పొడవైన సులభమైన వివరణ.",
            status="done",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "book.docx"
            build_docx(chapters, [verse], out, "Sample",
                       toc_page_numbers={"chap_1": 3})
            with zipfile.ZipFile(out) as zf:
                xml = zf.read("word/document.xml").decode("utf-8")
            self.assertIn("TOC", xml)               # real TOC field
            self.assertIn("bookmarkStart", xml)     # chapter bookmark
            self.assertIn('w:anchor="chap_1"', xml)  # clickable TOC entry
            verse_at = xml.index("ధర్మక్షేత్రే కురుక్షేత్రే")
            order = [verse_at] + [
                xml.index(x, verse_at)
                for x in ("ప్రతిపదార్థం", "తాత్పర్యం", "వివరణం")
            ]
            self.assertEqual(order, sorted(order))  # required per-verse order


class ImageBackendTests(unittest.TestCase):
    def test_default_sdxl_downloads_fp16_variant_only_in_float16(self):
        gen = LocalImageGenerator("stabilityai/stable-diffusion-xl-base-1.0")
        self.assertEqual(gen._load_kwargs(True),
                         {"variant": "fp16", "use_safetensors": True})
        self.assertEqual(gen._load_kwargs(False), {})
        custom = LocalImageGenerator("example/custom-xl-model")
        self.assertEqual(custom._load_kwargs(True), {})

    def test_load_failure_is_cached_not_retried_per_verse(self):
        gen = LocalImageGenerator("stabilityai/stable-diffusion-xl-base-1.0")
        gen._load_error = ImageBackendError("could not load")
        with self.assertRaises(ImageBackendError):
            gen.generate("a scene", Path("unused.png"))


if __name__ == "__main__":
    unittest.main()
