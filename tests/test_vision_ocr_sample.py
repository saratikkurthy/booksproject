"""Vision OCR default (.19): Tesseract junk + text correction made
Sarat's .18 sample worse; gemma4:26b vision reads the page image,
sample gate compares engines, cover always benchmark-typeset."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf as fitz

CLEAN = ("శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక\n"
         "ధర్మశాస్త్ర పురాణాది బహుగ్రంథ సమీక్షాదక్ష\n"
         "మృతస్య పురుషస్య సర్వప్రాయశ్చిత్త విధిః 1\n") * 3
GARBAGE = "x9 &%$ q7 z2 #@ w8 ల! ర్‌ క్ష సే క్‌ ఖు " * 8


def make_pdf(path, pages=5, cover_image=True):
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=520, height=842)
        if i == 0 and cover_image:
            pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 120, 170))
            pix.clear_with(90)
            page.insert_image(fitz.Rect(200, 206, 321, 377),
                              pixmap=pix)
    doc.save(path)
    doc.close()
    return path


class FakeVisionLLM:
    calls = 0

    def __init__(self, *args, **kwargs):
        self.model = args[1] if len(args) > 1 else kwargs.get("model")
        self.last_stats = {}

    def health(self):
        return True, f"Ollama reachable; model {self.model} available"

    def generate(self, system, prompt, **kwargs):
        FakeVisionLLM.calls += 1
        assert kwargs.get("images"), "vision OCR must send page image"
        return CLEAN


class VisionDefaultsTests(unittest.TestCase):
    def test_scanned_telugu_defaults_vision_on_correction_off(self):
        from telugu_book.web import INDEX_HTML, _options_from
        opts = _options_from({"conversion_mode": "telugu-text"})
        self.assertEqual(opts["vision_model"], "gemma4:26b")
        self.assertFalse(opts["ocr_correction"])
        # Explicit choices win (stored jobs / unticked vision).
        opts = _options_from({"conversion_mode": "telugu-text",
                              "vision_model": "",
                              "ocr_correction": True})
        self.assertIsNone(opts["vision_model"])
        self.assertTrue(opts["ocr_correction"])
        self.assertIn('id="scannedVision" type="checkbox" checked',
                      INDEX_HTML)
        self.assertNotIn('id="scannedCorrection" type="checkbox" checked',
                         INDEX_HTML)
        self.assertIn("gemma4:26b", INDEX_HTML)


class VisionGateTests(unittest.TestCase):
    def test_gate_chooses_vision_over_tesseract_junk(self):
        import telugu_book.pdf_pages as pp
        from telugu_book.precheck import ocr_sample_preflight
        with tempfile.TemporaryDirectory() as td:
            src = make_pdf(Path(td) / "src.pdf", pages=20)
            with mock.patch.object(pp, "ocr_image",
                                   lambda *a, **k: GARBAGE):
                result = ocr_sample_preflight(
                    src, vision_model="gemma4:26b",
                    vision_llm=FakeVisionLLM("ollama", "gemma4:26b"))
            self.assertEqual(result["best"]["engine"], "vision")
            self.assertEqual(result["best"]["vision_model"],
                             "gemma4:26b")
            self.assertTrue(result["vision_texts"])
            self.assertNotEqual(result["verdict"], "fail")

    def test_gate_vision_unavailable_fails_with_remedy(self):
        import telugu_book.pdf_pages as pp
        from telugu_book.precheck import ocr_sample_preflight

        class Down(FakeVisionLLM):
            def generate(self, *a, **k):
                raise RuntimeError("connection refused")

        with tempfile.TemporaryDirectory() as td:
            src = make_pdf(Path(td) / "src.pdf", pages=20)
            with mock.patch.object(pp, "ocr_image",
                                   lambda *a, **k: CLEAN):
                result = ocr_sample_preflight(
                    src, vision_model="gemma4:26b",
                    vision_llm=Down("ollama", "gemma4:26b"))
            self.assertEqual(result["verdict"], "fail")
            self.assertIn("ollama pull gemma4:26b", result["remedy"])
            self.assertIn("stopped instead of typing",
                          result["remedy"])


class VisionPipelineSampleTests(unittest.TestCase):
    def test_sample_uses_vision_skips_correction_cover_typed(self):
        import telugu_book.pdf_pages as pp
        import telugu_book.pipeline as pipeline
        from telugu_book.config import Config
        FakeVisionLLM.calls = 0
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = make_pdf(td / "book.pdf", pages=5)
            config = Config(
                input_pdf=src, output_dir=td / "out",
                output_name="book", conversion_mode="telugu-text",
                scanned_ocr_language="telugu", pages="1-5",
                sample_mode=True, vision_model="gemma4:26b",
                ocr_correction=True,  # must be skipped: vision wins
                correction_model="qwen3:32b-q4_K_M",
                title="శ్రీ_యజుర్వేదీయ_స్తార్తాను_అపర_ప్రయోగ_చంద్రిక_Enhanced_1")
            with mock.patch.object(pp, "ocr_image",
                                   lambda *a, **k: GARBAGE), \
                    mock.patch.object(pp, "ocr_image_lines",
                                      lambda *a, **k: []), \
                    mock.patch.object(pipeline, "LocalLLM",
                                      FakeVisionLLM):
                report = pipeline.run_pipeline(config)
            self.assertEqual(report["vision_model"], "gemma4:26b")
            self.assertFalse(report["ocr_correction"])
            self.assertEqual(report["correction_calls"], 0)
            self.assertEqual(
                report["typed_pdf_build"]["renderer_version"], 8)
            typed = Path(report["typed_pdf"])
            self.assertTrue(typed.is_file())
            with fitz.open(typed) as doc:
                cover = doc[0].get_text()
                self.assertEqual(doc.page_count, 5)
            # Benchmark cover title typeset, junk suppressed.
            self.assertIn("స్మార్తాపర", cover)
            self.assertNotIn("x9", cover)

    def test_sample_vision_down_stops_with_remedy(self):
        import telugu_book.pdf_pages as pp
        import telugu_book.pipeline as pipeline
        from telugu_book.config import Config

        class Down(FakeVisionLLM):
            def health(self):
                return False, "Ollama reachable but model not found"

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = make_pdf(td / "book.pdf", pages=5)
            config = Config(
                input_pdf=src, output_dir=td / "out",
                output_name="book", conversion_mode="telugu-text",
                pages="1-5", sample_mode=True,
                vision_model="gemma4:26b", ocr_correction=False,
                scanned_sample_gate=False)
            with mock.patch.object(pp, "ocr_image",
                                   lambda *a, **k: GARBAGE), \
                    mock.patch.object(pipeline, "LocalLLM", Down):
                with self.assertRaises(RuntimeError) as ctx:
                    pipeline.run_pipeline(config)
            self.assertIn("ollama pull gemma4:26b", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
