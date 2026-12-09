import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline
from telugu_book.cli import build_parser, config_from_args
from telugu_book.config import Config
from telugu_book.docx_book import build_docx, chapter_label
from telugu_book.models import Chapter, Verse
from telugu_book.quality import quality_flags
from telugu_book.segmentation import segment_pages
from telugu_book.web import INDEX_HTML, JobManager, _options_from


class ProseFakeLLM:
    total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

    def __init__(self):
        self.prompts = []

    def generate(self, system, prompt, json_mode=False, temperature=0.2,
                 max_tokens=None, context_tokens=None, images=None):
        self.prompts.append(prompt)
        if "chapter heading" in prompt:
            return "ప్రారంభం"
        if "strict" in prompt and "editor" in prompt:
            # Review pass returns the draft unchanged (extract after label).
            return prompt.split("Draft Telugu translation:")[-1].strip()
        if "river" in prompt or "नदी" in prompt:
            return "ఆ నది గ్రామం గుండా " + " ".join(f"పదం{i}" for i in range(18)) + "."
        return " ".join(f"పదం{i}" for i in range(24)) + "."


def run_prose(tmp, source_language, text):
    root = Path(tmp)
    input_pdf = root / "input.pdf"
    input_pdf.write_bytes(b"%PDF-fake")
    config = Config(
        input_pdf=input_pdf, output_dir=root / "output", pages="1-1",
        source_language=source_language, images=False, workers=2,
        introduction="పుస్తక పరిచయం.")
    captured = {}
    originals = {name: getattr(pipeline, name) for name in (
        "pdf_page_count", "digital_text", "build_docx",
        "convert_docx_to_pdf", "pdf_outline_pages")}
    pipeline.pdf_page_count = lambda _p: 1
    pipeline.digital_text = (
        lambda _p, _n, source_language="sanskrit": text)
    pipeline.build_docx = lambda chapters, verses, *a, **k: captured.update(
        chapters=chapters, verses=verses, kwargs=k)
    pipeline.convert_docx_to_pdf = lambda *a, **k: None
    pipeline.pdf_outline_pages = lambda _p: {}
    try:
        report = pipeline.run_pipeline(config, llm=ProseFakeLLM())
    finally:
        for name, value in originals.items():
            setattr(pipeline, name, value)
    return report, captured, root


class ConfigCliTests(unittest.TestCase):
    def test_defaults_aliases_and_ocr_langs(self):
        self.assertEqual(Config().source_language, "sanskrit")
        self.assertEqual(Config().ocr_langs, "san+hin")
        self.assertEqual(Config(source_language="english").ocr_langs, "eng")
        self.assertEqual(Config(source_language="hindi").ocr_langs, "hin")
        self.assertEqual(
            Config(source_language="sanskrit-hindi").source_language,
            "sanskrit")
        # Explicit OCR languages are respected.
        self.assertEqual(
            Config(source_language="english", ocr_langs="eng+hin").ocr_langs,
            "eng+hin")
        args = build_parser().parse_args(
            ["book.pdf", "--source-language", "english"])
        self.assertEqual(config_from_args(args).ocr_langs, "eng")
        args = build_parser().parse_args(["book.pdf", "--english"])
        self.assertEqual(config_from_args(args).source_language, "english")
        args = build_parser().parse_args(["book.pdf", "--hindi"])
        self.assertEqual(config_from_args(args).source_language, "hindi")
        args = build_parser().parse_args(
            ["book.pdf", "--source-language", "sanskrit-hindi"])
        self.assertEqual(config_from_args(args).source_language, "sanskrit")


class ProseSegmentationTests(unittest.TestCase):
    def test_english_chapters_and_paragraphs(self):
        text = (
            "Chapter 1: The Beginning\n"
            "The river flowed through the village.\n"
            "People gathered on its bank every morning.\n"
            "\n"
            "A second paragraph begins here.\n"
            "It continues on the next line.\n"
            "CHAPTER TWO\n"
            "The journey continued beyond the hills.\n")
        chapters, verses = segment_pages([(1, text)], "english")
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[0].title_source, "Chapter 1: The Beginning")
        self.assertEqual([v.kind for v in verses], ["paragraph"] * 3)
        self.assertIn("river flowed", verses[0].source_text)
        self.assertIn("second paragraph", verses[1].source_text)
        self.assertEqual(verses[2].chapter_index, 2)
        self.assertTrue(all(v.source_language == "english" for v in verses))

    def test_hindi_chapters_and_paragraphs(self):
        text = (
            "अध्याय १: प्रारम्भ\n"
            "नदी गाँव के बीच से बहती थी।\n"
            "लोग हर सुबह उसके किनारे इकट्ठा होते थे।\n"
            "\n"
            "दूसरा अनुच्छेद यहाँ शुरू होता है।\n"
            "अध्याय २\n"
            "यात्रा पहाड़ियों के आगे जारी रही।\n")
        chapters, verses = segment_pages([(1, text)], "hindi")
        self.assertEqual(len(chapters), 2)
        self.assertEqual(len(verses), 3)
        self.assertIn("नदी", verses[0].source_text)
        self.assertEqual(verses[2].chapter_index, 2)
        self.assertTrue(all(v.kind == "paragraph" for v in verses))


class ProsePipelineTests(unittest.TestCase):
    def test_english_pipeline_translation_only(self):
        text = (
            "Chapter 1: The Beginning\n"
            "The river flowed through the village and people gathered "
            "on its bank every morning to begin their work.\n\n"
            "A second paragraph follows here with more of the story.\n")
        with tempfile.TemporaryDirectory() as tmp:
            report, captured, root = run_prose(tmp, "english", text)
            verses = captured["verses"]
            self.assertEqual(report["source_language"], "english")
            self.assertEqual(report["paragraphs_found"], 2)
            self.assertEqual(report["failed_verses"], 0)
            self.assertEqual(report["quality_flagged_verses"], 0)
            self.assertTrue(all(v.translation for v in verses))
            self.assertTrue(all(not v.pratipadartha for v in verses))
            self.assertTrue(all(not v.tatparyam for v in verses))
            self.assertEqual(captured["kwargs"]["source_language"], "english")
            self.assertEqual(captured["chapters"][0].title_translation,
                             "ప్రారంభం")
            checkpoint = root / "output" / ".checkpoint-telugu-book"
            saved = json.loads(
                (checkpoint / "verses" / "v000001.json").read_text(
                    encoding="utf-8"))
            self.assertIn("river", saved["source_text"])
            self.assertTrue(saved["translation"])

    def test_hindi_pipeline_translation_only(self):
        text = (
            "अध्याय १: प्रारम्भ\n"
            "नदी गाँव के बीच से बहती थी और लोग हर सुबह उसके किनारे "
            "इकट्ठा होकर अपना काम शुरू करते थे।\n\n"
            "दूसरा अनुच्छेद यहाँ कहानी को आगे बढ़ाता है।\n")
        with tempfile.TemporaryDirectory() as tmp:
            report, captured, _root = run_prose(tmp, "hindi", text)
            self.assertEqual(report["source_language"], "hindi")
            self.assertEqual(report["paragraphs_found"], 2)
            self.assertEqual(report["failed_verses"], 0)
            self.assertTrue(all(v.translation for v in captured["verses"]))
            self.assertTrue(all(not v.summary for v in captured["verses"]))


class ProseQualityDocxWebTests(unittest.TestCase):
    def test_quality_flags_do_not_require_verse_fields(self):
        verse = Verse(
            id="v000001", global_index=1, chapter_index=1, number="1",
            devanagari="The river flowed.", source_text="The river flowed.",
            translation="నది ప్రవహించింది.", telugu="నది ప్రవహించింది.",
            source_language="english", kind="paragraph", status="done")
        self.assertEqual(quality_flags(verse), [])
        verse.translation = ""
        verse.telugu = ""
        self.assertEqual(quality_flags(verse), ["missing translation"])

    def test_docx_prose_shows_telugu_only(self):
        chapter = Chapter(
            index=1, title_devanagari="Chapter 1: The Beginning",
            title_telugu="ప్రారంభం", title_source="Chapter 1: The Beginning",
            title_translation="ప్రారంభం")
        verse = Verse(
            id="v000001", global_index=1, chapter_index=1, number="1",
            devanagari="The river flowed through the village.",
            source_text="The river flowed through the village.",
            translation="నది గ్రామం గుండా ప్రవహించింది.",
            telugu="నది గ్రామం గుండా ప్రవహించింది.",
            source_language="english", kind="paragraph", status="done")
        self.assertIn("పేరాలు", chapter_label(chapter, [verse], "english"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.docx"
            build_docx([chapter], [verse], path, "Test Book",
                       introduction="పరిచయం.", source_language="english")
            with zipfile.ZipFile(path) as archive:
                xml = archive.read("word/document.xml").decode("utf-8")
            self.assertIn("నది గ్రామం గుండా ప్రవహించింది.", xml)
            self.assertNotIn("The river flowed through the village.", xml)
            self.assertNotIn("ప్రతిపదార్థం", xml)

    def test_web_options_and_selector(self):
        options = _options_from({"source_language": "english"})
        self.assertEqual(options["source_language"], "english")
        options = _options_from({"source_language": "hindi"})
        self.assertEqual(options["source_language"], "hindi")
        self.assertIn('id="sourceLanguage"', INDEX_HTML)
        self.assertIn('value="english"', INDEX_HTML)
        self.assertIn('value="hindi"', INDEX_HTML)
        self.assertIn('value="sanskrit"', INDEX_HTML)

    def test_web_job_stores_language_through_resume(self):
        configs = []

        def fake_runner(config, progress_callback=None):
            configs.append(config)
            return {"pages_processed": [1], "chapters": 1,
                    "verses_found": 1, "unreadable_verses": 0,
                    "failed_verses": 0, "images_generated_or_reused": 0,
                    "images_skipped": 0}

        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), pipeline_runner=fake_runner)
            options = _options_from({"source_language": "english",
                                     "model": "gemma4:31b"})
            job = manager.create_job(
                options, {"type": "upload", "name": "book.pdf",
                          "title": "Book"})
            (manager.job_dir(job["id"]) / "input.pdf").write_bytes(b"%PDF-fake")
            manager._process(job, None)  # initial run
            manager._process(job, None)  # resume / process-more reuses options
            self.assertEqual(job["options"]["source_language"], "english")
            self.assertEqual([c.source_language for c in configs],
                             ["english", "english"])
            self.assertEqual([c.ocr_langs for c in configs], ["eng", "eng"])


if __name__ == "__main__":
    unittest.main()
