import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline
from telugu_book.config import Config
from telugu_book.generation import GenerationError, translate_paragraph
from telugu_book.models import Verse
from telugu_book.prose_text import is_tiny_noncontent, is_very_short_source
from telugu_book.quality import quality_flags
from telugu_book.segmentation import segment_pages
from telugu_book.website import extract_readable, segment_website


def prose_verse(text, translation="", status="pending"):
    return Verse(
        id="v000001", global_index=1, chapter_index=1, number="1",
        devanagari=text, source_text=text, translation=translation,
        telugu=translation, source_language="english",
        kind="paragraph", status=status)


class CountingLLM:
    total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

    def __init__(self, reply="ఇది తెలుగు అనువాదం."):
        self.reply = reply
        self.prompts = []

    def generate(self, system, prompt, json_mode=False, temperature=0.2,
                 max_tokens=None, context_tokens=None, images=None):
        self.prompts.append(prompt)
        if "chapter heading" in prompt:
            return "ప్రారంభం"
        return self.reply


class TinyClassificationTests(unittest.TestCase):
    def test_noncontent_vs_short_real(self):
        for text in ("***", "----", "* * *", "12", "(12)", "1.", "[1]",
                     "Page 12", "• • •", "॥", "..."):
            self.assertTrue(is_tiny_noncontent(text), text)
        for text in ("Yes.", "Om", "No.", "Chapter 1", "He said yes."):
            self.assertFalse(is_tiny_noncontent(text), text)
        self.assertTrue(is_very_short_source("Yes."))
        self.assertTrue(is_very_short_source("Om"))
        self.assertTrue(is_very_short_source("Chapter 1"))
        self.assertFalse(is_very_short_source(
            "The river flowed through the village every morning."))


class TinySegmentationTests(unittest.TestCase):
    def test_website_alternating_separators_and_numbers(self):
        html = """<html><head><title>Story</title></head><body>
        <h1>Chapter 1</h1>
        <p>The river flowed through the village every morning.</p>
        <p>***</p>
        <p>People gathered on its bank to begin their work.</p>
        <p>12</p>
        <p>Yes.</p>
        <p>----</p>
        <p>Om</p>
        <p>Yes.</p>
        </body></html>"""
        data = extract_readable(html, "https://example.com/story")
        texts = [b["text"] for b in data["blocks"]]
        self.assertNotIn("***", texts)
        self.assertNotIn("12", texts)
        self.assertNotIn("----", texts)
        chapters, verses = segment_website(
            data["blocks"], data["title"], "english")
        self.assertEqual(chapters[0].title_source, "Chapter 1")
        self.assertEqual(
            [v.source_text for v in verses],
            ["The river flowed through the village every morning.",
             "People gathered on its bank to begin their work.",
             "Yes.", "Om", "Yes."])

    def test_prose_pages_separators(self):
        text = (
            "Chapter 1: The Beginning\n"
            "The river flowed through the village every morning.\n"
            "***\n"
            "People gathered on its bank to begin their work.\n"
            "\n12\n\n"
            "Yes.\n")
        chapters, verses = segment_pages([(1, text)], "english")
        self.assertEqual(len(chapters), 1)
        self.assertEqual(
            [v.source_text for v in verses],
            ["The river flowed through the village every morning.",
             "People gathered on its bank to begin their work.",
             "Yes."])


class TinyGenerationTests(unittest.TestCase):
    def test_tiny_preserved_without_llm(self):
        llm = CountingLLM(reply="****")
        verse = prose_verse("****")
        logs = []
        translate_paragraph(llm, verse, progress=logs.append)
        self.assertEqual(llm.prompts, [])
        self.assertEqual(verse.status, "done")
        self.assertEqual(verse.translation, "****")
        self.assertTrue(any("preserved as-is" in line for line in logs))
        self.assertEqual(quality_flags(verse), [])

    def test_short_dialogue_one_word_telugu_accepted(self):
        llm = CountingLLM(reply="అవును.")
        verse = prose_verse("Yes.")
        translate_paragraph(llm, verse, review_mode="full")
        self.assertEqual(len(llm.prompts), 1)  # no retries, no review
        self.assertEqual(verse.translation, "అవును.")
        self.assertEqual(verse.status, "done")
        self.assertEqual(quality_flags(verse), [])

    def test_short_proper_noun_unchanged_accepted(self):
        llm = CountingLLM(reply="Om")
        verse = prose_verse("Om")
        translate_paragraph(llm, verse)
        self.assertEqual(verse.translation, "Om")
        self.assertEqual(verse.status, "done")
        self.assertEqual(quality_flags(verse), [])

    def test_normal_paragraph_non_telugu_still_fails(self):
        llm = CountingLLM(reply="This is not Telugu at all.")
        verse = prose_verse(
            "The river flowed through the village every morning and "
            "people gathered on its bank.")
        with self.assertRaises(GenerationError):
            translate_paragraph(llm, verse)
        self.assertEqual(len(llm.prompts), 3)


class TinyResumeRepairTests(unittest.TestCase):
    def test_resume_repairs_old_job_reusing_successes(self):
        text = (
            "Chapter 1: The Beginning\n"
            "The river flowed through the village every morning.\n\n"
            "***\n\n"
            "People gathered on its bank to begin their work.\n\n"
            "12\n\n"
            "The journey continued beyond the green hills.\n")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            output = root / "output"
            checkpoint = output / ".checkpoint-telugu-book"
            (checkpoint / "verses").mkdir(parents=True)
            (checkpoint / "failed").mkdir(parents=True)
            old = [
                ("v000001", 1, "The river flowed through the village "
                 "every morning.", "నది ప్రతిరోజూ ఉదయం గ్రామం గుండా "
                 "ప్రవహించింది.", "done"),
                ("v000002", 2, "***", "", "failed"),
                ("v000003", 3, "People gathered on its bank to begin "
                 "their work.", "ప్రజలు తమ పని ప్రారంభించడానికి దాని "
                 "ఒడ్డున చేరారు.", "done"),
                ("v000004", 4, "12", "", "failed"),
                ("v000005", 5, "The journey continued beyond the green "
                 "hills.", "ప్రయాణం పచ్చని కొండల దాటి కొనసాగింది.",
                 "done"),
            ]
            old_dicts = []
            for vid, index, source, translation, status in old:
                verse = Verse(
                    id=vid, global_index=index, chapter_index=1,
                    number=str(index), devanagari=source,
                    source_text=source, translation=translation,
                    telugu=translation, source_language="english",
                    kind="paragraph", status=status,
                    error="translation failed" if status == "failed" else "",
                    generation_fingerprint="old-fingerprint")
                old_dicts.append(verse.to_dict())
                (checkpoint / "verses" / f"{vid}.json").write_text(
                    json.dumps(verse.to_dict(), ensure_ascii=False),
                    encoding="utf-8")
                if status == "failed":
                    (checkpoint / "failed" / f"{vid}.json").write_text(
                        "{}", encoding="utf-8")
            (checkpoint / "segmentation.json").write_text(json.dumps(
                {"chapters": [], "verses": old_dicts},
                ensure_ascii=False), encoding="utf-8")
            (checkpoint / "introduction.json").write_text(json.dumps(
                {"fingerprint": "old-intro", "text": "పాత పరిచయం."},
                ensure_ascii=False), encoding="utf-8")

            config = Config(
                input_pdf=input_pdf, output_dir=output, pages="1-1",
                source_language="english", images=False, workers=2,
                retry_failed=True)
            captured = {}
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text", "build_docx",
                "convert_docx_to_pdf", "pdf_outline_pages")}
            pipeline.pdf_page_count = lambda _p: 1
            pipeline.digital_text = (
                lambda _p, _n, source_language="sanskrit": text)
            pipeline.build_docx = lambda chapters, verses, *a, **k: \
                captured.update(chapters=chapters, verses=verses, kwargs=k)
            pipeline.convert_docx_to_pdf = lambda *a, **k: None
            pipeline.pdf_outline_pages = lambda _p: {}
            llm = CountingLLM()
            try:
                report = pipeline.run_pipeline(config, llm=llm)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)

            verses = captured["verses"]
            self.assertEqual(report["paragraphs_found"], 3)
            self.assertEqual(report["failed_verses"], 0)
            self.assertEqual(report["quality_flagged_verses"], 0)
            self.assertTrue(all(v.status == "done" for v in verses))
            self.assertTrue(all(v.translation for v in verses))
            # Successful translations reused by source text: no paragraph
            # translation prompt was sent (heading translation may run).
            self.assertFalse(any(
                "Paragraph to translate:" in prompt
                for prompt in llm.prompts))
            # Introduction reused, not regenerated.
            self.assertEqual(captured["kwargs"]["introduction"],
                             "పాత పరిచయం.\n\nGenerated with Telugu "
                             "Book build 2026-12-18.11-mantra-marker-"
                             "quality; selected PDF pages 1-1 of 1.")
            self.assertFalse(any(
                "introduction" in prompt.lower()
                and "Paragraph to translate:" not in prompt
                and "chapter heading" not in prompt
                for prompt in llm.prompts))


if __name__ == "__main__":
    unittest.main()
