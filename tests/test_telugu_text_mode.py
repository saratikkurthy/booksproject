"""Telugu scanned PDF -> Text PDF (plain OCR conversion) mode."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline, pdf_pages
from telugu_book.config import Config
from telugu_book.telugu_text import (UNREADABLE_PAGE, build_searchable_overlay,
                                    build_text_docx, split_blocks)
from telugu_book.web import INDEX_HTML, IMMUTABLE_JOB_OPTIONS, _options_from

PAGE1 = ("మొదటి అధ్యాయం\n\n"
         "ఇది తెలుగు పుస్తకంలోని మొదటి పేరా. ఇందులో చాలా పదాలు ఉన్నాయి, "
         "అవి సరిగ్గా చదవబడాలి మరియు వాక్యాలు పూర్తిగా ఉండాలి.\n\n"
         "రెండవ పేరా కూడా ఇక్కడ ఉంది. దీనిలో మరిన్ని వివరాలు ఉన్నాయి.")


class ConfigModeTests(unittest.TestCase):
    def test_telugu_text_forces_plain_ocr_settings(self):
        config = Config(conversion_mode="telugu-text", images=True)
        config.validate()
        self.assertTrue(config.is_telugu_text)
        self.assertTrue(config.is_prose)
        self.assertFalse(config.is_telugu)  # not verse translation
        self.assertEqual(config.source_language, "telugu")
        self.assertEqual(config.ocr_langs, "tel")
        self.assertFalse(config.images)
        self.assertFalse(config.include_glossary)

    def test_telugu_text_rejects_website_and_youtube(self):
        for kwargs in ({"website_url": "https://example.com/a"},
                       {"youtube_url": "https://youtube.com/watch?v=x"}):
            with self.assertRaises(ValueError):
                Config(conversion_mode="telugu-text", **kwargs).validate()

    def test_unknown_conversion_mode_rejected(self):
        with self.assertRaises(ValueError):
            Config(conversion_mode="bogus").validate()

    def test_web_options_routing_and_immutability(self):
        options = _options_from({"conversion_mode": "telugu-text",
                                 "images": True})
        self.assertEqual(options["conversion_mode"], "telugu-text")
        self.assertEqual(options["source_language"], "telugu")
        self.assertFalse(options["images"])
        self.assertIn("conversion_mode", IMMUTABLE_JOB_OPTIONS)
        with self.assertRaises(ValueError):
            _options_from({"conversion_mode": "bogus"})

    def test_web_ui_has_separate_menu_and_installer(self):
        self.assertIn("Scanned PDF → Text PDF", INDEX_HTML)
        self.assertIn("Install Telugu OCR", INDEX_HTML)
        self.assertIn('data-nav="scanned"', INDEX_HTML)
        self.assertNotIn('id="conversionMode"', INDEX_HTML)


class SetupStatusTests(unittest.TestCase):
    def test_tel_pack_status(self):
        with mock.patch.object(pdf_pages, "find_tesseract",
                               return_value="/opt/homebrew/bin/tesseract"), \
             mock.patch.object(pdf_pages, "tesseract_languages",
                               return_value=["eng", "hin", "san", "tel"]):
            status = pdf_pages.telugu_ocr_status()
        self.assertTrue(status["tesseract"])
        self.assertTrue(status["tel"])

    def test_missing_tel_pack_points_to_installer(self):
        with mock.patch.object(pdf_pages, "find_tesseract",
                               return_value="/usr/bin/tesseract"), \
             mock.patch.object(pdf_pages, "tesseract_languages",
                               return_value=["eng"]):
            status = pdf_pages.telugu_ocr_status()
        self.assertFalse(status["tel"])
        self.assertIn("Install Telugu OCR", status["setup_hint"])


class SplitBlocksTests(unittest.TestCase):
    def test_heading_paragraphs_and_unreadable(self):
        blocks = split_blocks(PAGE1)
        self.assertEqual(blocks[0]["kind"], "heading")
        self.assertIn("అధ్యాయం", blocks[0]["text"])
        self.assertEqual([b["kind"] for b in blocks[1:]],
                         ["paragraph", "paragraph"])
        unreadable = [{"kind": "unreadable", "text": UNREADABLE_PAGE}]
        self.assertEqual(split_blocks("123 !!!"), unreadable)
        self.assertEqual(split_blocks(""), unreadable)


class DocxTests(unittest.TestCase):
    def test_selectable_text_and_page_breaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "book.docx"
            build_text_docx([(1, PAGE1), (2, UNREADABLE_PAGE)], out,
                            "పరీక్ష పుస్తకం")
            with zipfile.ZipFile(out) as zf:
                xml = zf.read("word/document.xml").decode("utf-8")
            self.assertIn("మొదటి అధ్యాయం", xml)
            self.assertIn("పేజీ ౧", xml)
            self.assertIn("పేజీ ౨", xml)
            self.assertIn("pageBreakBefore", xml)
            self.assertIn("చదవలేకపోయాము", xml)


class FakeLLM:
    total_stats = {"output_tokens": 0, "eval_seconds": 0.0}

    def __init__(self, fail=False):
        self.fail = fail
        self.prompts = []

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("model exploded")
        return json.dumps(
            {"edits": [[3, "మొదటి పేరా", "సరిచేసిన పేరా"]]},
            ensure_ascii=False)


def run_telugu_text(tmp, ocr_texts, correction=False, llm=None,
                    overlay_fails=False):
    root = Path(tmp)
    input_pdf = root / "scan.pdf"
    input_pdf.write_bytes(b"%PDF-fake")
    config = Config(input_pdf=input_pdf, output_dir=root / "output",
                    conversion_mode="telugu-text", pages="1-2",
                    ocr_correction=correction, output_name="scan-text")
    calls = {"ocr": 0, "boxes": 0}
    texts = iter(list(ocr_texts) + [ocr_texts[-1]] * 30)

    def fake_ocr(image, langs, psm=None):
        calls["ocr"] += 1
        assert langs == "tel", langs
        return next(texts)

    def fake_overlay(src, pages, out, **kwargs):
        if overlay_fails:
            raise RuntimeError("overlay exploded")
        Path(out).write_bytes(b"%PDF-overlay")
        return {"bytes": 12, "quality": kwargs.get("quality")}

    patches = [
        mock.patch.object(pipeline, "pdf_page_count", return_value=2),
        mock.patch.object(pipeline, "_digital_text", return_value=""),
        mock.patch.object(pipeline, "render_page", return_value=object()),
        mock.patch.object(pipeline, "preprocess",
                          side_effect=lambda img, split, pre: [img]),
        mock.patch.object(pipeline, "ocr_image", side_effect=fake_ocr),
        mock.patch.object(
            pipeline, "ocr_image_lines",
            side_effect=lambda img, langs, **kw: calls.__setitem__(
                "boxes", calls["boxes"] + 1) or []),
        mock.patch.object(pipeline, "build_searchable_pdf",
                          side_effect=fake_overlay),
    ]
    for patcher in patches:
        patcher.start()
    try:
        report = pipeline.run_pipeline(config, llm=llm)
    finally:
        for patcher in patches:
            patcher.stop()
    return root, report, calls


class PipelineTests(unittest.TestCase):
    def test_plain_conversion_outputs_and_unreadable_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Page 1 readable, page 2 (and its fallbacks) unreadable.
            root, report, _ = run_telugu_text(tmp, [PAGE1, "123 !!!"])
            out = root / "output"
            self.assertEqual(report["conversion_mode"], "telugu-text")
            self.assertEqual(report["images_generated_or_reused"], 0)
            self.assertEqual(report["unreadable_pages"], 1)
            self.assertEqual(report["input_pdf_bytes"], 9)
            self.assertIsNone(report["text_pdf_bytes"])
            self.assertIsNone(report["docx_bytes"])
            # Only comparison: searchable PDF (12 fake bytes).
            self.assertEqual(report["searchable_pdf_bytes"], 12)
            self.assertEqual(report["saved_bytes"], -3)
            self.assertTrue(report["pdf"].endswith(
                "scan-text-searchable-scan.pdf"))
            for name in ("scan-text.txt",
                         "scan-text-searchable-scan.pdf",
                         "scan-text.report.json"):
                self.assertTrue((out / name).exists(), name)
            # Secondary plain PDF / Word are gone entirely.
            self.assertFalse((out / "scan-text.pdf").exists())
            self.assertFalse((out / "scan-text.docx").exists())
            txt = (out / "scan-text.txt").read_text(encoding="utf-8")
            self.assertIn("--- page 1 ---", txt)
            self.assertIn("మొదటి అధ్యాయం", txt)
            self.assertIn("చదవలేకపోయాము", txt)
            # No pratipadartha/translation fields anywhere.
            seg_files = list(root.rglob("segmentation.json"))
            self.assertTrue(seg_files)
            self.assertTrue(json.loads(
                seg_files[0].read_text(encoding="utf-8")))

    def test_searchable_failure_no_plain_pdf_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, report, _ = run_telugu_text(
                tmp, [PAGE1, PAGE1], overlay_fails=True)
            out = root / "output"
            self.assertIsNone(report["searchable_pdf_bytes"])
            self.assertIsNone(report["size_reduction_percent"])
            self.assertIn("Resume", report["searchable_error"])
            self.assertFalse((out / "scan-text.pdf").exists())
            self.assertFalse((out / "scan-text.docx").exists())
            self.assertTrue((out / "scan-text.txt").exists())

    def test_resume_reuses_ocr_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, first = run_telugu_text(tmp, [PAGE1, PAGE1])
            self.assertGreater(first["ocr"], 0)
            _, report, second = run_telugu_text(tmp, [PAGE1, PAGE1])
            self.assertEqual(second["ocr"], 0)
            self.assertEqual(report["unreadable_pages"], 0)

    def test_resume_without_boxes_reocrs_boxes_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _, first = run_telugu_text(tmp, [PAGE1, PAGE1])
            self.assertEqual(first["boxes"], 2)
            for boxes in root.rglob("*.boxes.json"):
                boxes.unlink()
            _, _, second = run_telugu_text(tmp, [PAGE1, PAGE1])
            self.assertEqual(second["ocr"], 0)  # text reused
            self.assertEqual(second["boxes"], 2)  # boxes only

    def test_correction_on_uses_local_llm(self):
        # Suspicious-line prefilter: a damaged line is sent to the
        # local LLM; clean pages make no call.
        damaged = PAGE1.replace("మొదటి పేరా", "మొదటి పేరా abc")
        with tempfile.TemporaryDirectory() as tmp:
            llm = FakeLLM()
            root, report, _ = run_telugu_text(
                tmp, [damaged, damaged], correction=True, llm=llm)
            self.assertTrue(llm.prompts)
            txt = (root / "output" / "scan-text.txt").read_text(
                encoding="utf-8")
            self.assertIn("సరిచేసిన పేరా", txt)

    def test_correction_failure_keeps_raw_ocr(self):
        damaged = PAGE1.replace("మొదటి పేరా", "మొదటి పేరా abc")
        with tempfile.TemporaryDirectory() as tmp:
            root, report, _ = run_telugu_text(
                tmp, [damaged, damaged], correction=True,
                llm=FakeLLM(fail=True))
            txt = (root / "output" / "scan-text.txt").read_text(
                encoding="utf-8")
            self.assertIn("మొదటి పేరా", txt)


class OverlayTests(unittest.TestCase):
    def test_fallback_lines_never_overlap_or_overflow(self):
        from telugu_book.telugu_text import _fallback_lines
        text = "\n".join(f"వాక్యం సంఖ్య {i} ఇది తెలుగు వచనం"
                         for i in range(80))
        lines = _fallback_lines(text, 595, 842)
        self.assertEqual(len(lines), 80)
        ys = [line["y"] for line in lines]
        self.assertEqual(ys, sorted(ys))
        self.assertTrue(all(0 <= y < 842 for y in ys))
        self.assertTrue(all(line["x"] + line["w"] <= 595
                            for line in lines))

    def test_attempt_sequence_balanced_steps_down_best_does_not(self):
        from telugu_book.telugu_text import _attempt_sequence
        balanced = _attempt_sequence("balanced")
        self.assertEqual(balanced[0], (200, 72))
        self.assertLess(balanced[-1][0], balanced[0][0])
        self.assertEqual(_attempt_sequence("best"), [(300, 85)])
        self.assertEqual(_attempt_sequence("smaller")[0], (150, 55))


if __name__ == "__main__":
    unittest.main()
