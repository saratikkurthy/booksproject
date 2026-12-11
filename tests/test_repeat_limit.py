import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.config import Config
from telugu_book.generation import correct_ocr_page_with_status
from telugu_book.llm import (
    LLMRepeatLimitError, LLMUnavailableError, LocalLLM)

RAW = "\n".join(
    f"धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः पङ्क्तिः {i} � ।"
    for i in range(1, 11))


def http_error(body: bytes):
    return urllib.error.HTTPError(
        "http://127.0.0.1:11434/api/chat", 500,
        "Internal Server Error", {}, io.BytesIO(body))


class RepeatLimitClassificationTests(unittest.TestCase):
    def test_token_repeat_500_is_not_unavailable_and_not_retried(self):
        llm = LocalLLM(retries=3)
        error = http_error(
            b'{"error":"prediction aborted, token repeat limit reached"}')
        with patch("urllib.request.urlopen", side_effect=error) as opened, \
                patch("telugu_book.llm.time.sleep") as slept:
            with self.assertRaises(LLMRepeatLimitError) as caught:
                llm.generate("system", "prompt")
        self.assertNotIsInstance(caught.exception, LLMUnavailableError)
        self.assertEqual(opened.call_count, 1)  # no wasteful identical retry
        slept.assert_not_called()
        self.assertIn("no restart needed", str(caught.exception))

    def test_true_500_still_unavailable_after_retries(self):
        llm = LocalLLM(retries=2)
        error = http_error(b'{"error":"runner crashed: out of memory"}')
        with patch("urllib.request.urlopen", side_effect=error) as opened, \
                patch("telugu_book.llm.time.sleep"):
            with self.assertRaises(LLMUnavailableError):
                llm.generate("system", "prompt")
        self.assertEqual(opened.call_count, 2)


class RepeatLimitOcrTests(unittest.TestCase):
    def test_split_safer_retry_recovers_page(self):
        class FlakyLLM:
            def __init__(self):
                self.calls = []
            def generate(self, system, prompt, **kwargs):
                self.calls.append(kwargs)
                if len(self.calls) == 1:
                    raise LLMRepeatLimitError("token repeat limit reached")
                return json.dumps({"edits": []})
        llm = FlakyLLM()
        logs = []
        text, error = correct_ocr_page_with_status(llm, RAW, log=logs.append)
        self.assertEqual(text, RAW)
        self.assertIsNone(error)
        self.assertGreater(len(llm.calls), 1)
        # Safer retry settings were used for the split halves.
        self.assertTrue(any(c.get("temperature") == 0.0
                            and c.get("repeat_penalty") == 1.3
                            for c in llm.calls[1:]))
        self.assertTrue(any("continuing" in line for line in logs))

    def test_persistent_repeat_falls_back_raw_and_flags(self):
        class AlwaysRepeat:
            def __init__(self):
                self.calls = 0
            def generate(self, system, prompt, **kwargs):
                self.calls += 1
                raise LLMRepeatLimitError("token repeat limit reached")
        llm = AlwaysRepeat()
        logs = []
        text, error = correct_ocr_page_with_status(llm, RAW, log=logs.append)
        self.assertEqual(text, RAW)  # raw OCR, order preserved
        self.assertIn("raw OCR", error)
        self.assertLess(llm.calls, 20)  # bounded split, not endless
        self.assertTrue(any("continuing with remaining pages" in line
                            for line in logs))

    def test_true_unavailable_still_raises(self):
        class Down:
            def generate(self, system, prompt, **kwargs):
                raise LLMUnavailableError("runner crashed")
        with self.assertRaises(LLMUnavailableError):
            correct_ocr_page_with_status(Down(), RAW)


class RepeatLimitPipelineTests(unittest.TestCase):
    def test_one_page_repeat_does_not_stop_book(self):
        """Sarat's log: page 74 repeats, 75-77 succeed, job must continue."""
        from telugu_book import pipeline

        marker = "पुनरावृत्तिः"
        page_texts = {
            n: "\n".join(
                f"{marker if n == 2 else 'धर्मः'} धर्मक्षेत्रे कुरुक्षेत्रे "
                f"समवेता युयुत्सवः ॥ {n} ॥" for _ in range(14))
            for n in (1, 2, 3)}

        class FakeImage:
            width = height = 100
            def convert(self, mode):
                return self
            def transpose(self, _op):
                return self
            def histogram(self):
                return [0] * 180 + [10000] + [0] * 75

        class BookLLM:
            total_stats = {"output_tokens": 0, "eval_seconds": 0.0}
            def generate(self, system, prompt, **kwargs):
                if "numbered" in prompt and marker in prompt:
                    raise LLMRepeatLimitError(
                        "prediction aborted, token repeat limit reached")
                if "Correct OCR errors" in prompt:
                    return json.dumps({"edits": []})
                if "vivaranam" in prompt or "expanded explanation" in prompt:
                    return ("ఇది సామాన్య పాఠకుడికి సులభంగా అర్థమయ్యే "
                            "వివరణ. ధర్మం గురించి ఇక్కడ వివరంగా "
                            "చెప్పబడింది. మనిషి తన కర్తవ్యాన్ని శ్రద్ధగా "
                            "చేయాలి, ఫలితం గురించి ఆందోళన చెందకుండా.")
                if "Give all fields" not in prompt:
                    return "ఇక్కడ ధర్మం గురించి స్పష్టంగా చెప్పబడింది."
                # Single-call verse generation.
                return json.dumps({
                    "w": [[i, "ధర్మం", "కర్తవ్యం"] for i in range(1, 6)],
                    "tatparyam": "ఇక్కడ ధర్మం గురించి స్పష్టంగా చెప్పబడింది.",
                    "vivaranam": ("ఇది సామాన్య పాఠకుడికి సులభంగా అర్థమయ్యే "
                                  "వివరణ. ధర్మం గురించి ఇక్కడ వివరంగా "
                                  "చెప్పబడింది. మనిషి తన కర్తవ్యాన్ని "
                                  "శ్రద్ధగా చేయాలి."),
                    "bhavam": " ".join(
                        f"భావవివరణపదం{i}" for i in range(90)) + ".",
                    "note": ""}, ensure_ascii=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_pdf = root / "input.pdf"
            input_pdf.write_bytes(b"%PDF-fake")
            config = Config(
                input_pdf=input_pdf, output_dir=root / "output",
                pages="1-3", images=False, ocr_correction=True,
                force_ocr=True, workers=2,
                introduction="పుస్తక పరిచయం.")
            logs = []
            originals = {name: getattr(pipeline, name) for name in (
                "pdf_page_count", "digital_text", "render_page",
                "preprocess", "ocr_image", "build_docx",
                "convert_docx_to_pdf", "pdf_outline_pages")}
            # ocr_image receives the page number via a closure counter:
            # render_page stashes it on the fake image instead.
            def render(_pdf, page_no, _dpi):
                image = FakeImage()
                image.page_no = page_no
                return image
            pipeline.pdf_page_count = lambda _p: 3
            pipeline.digital_text = lambda _p, _n: ""
            pipeline.render_page = render
            pipeline.preprocess = lambda image, *_a: [image]
            pipeline.ocr_image = lambda image, *_a, **_k: page_texts[
                image.page_no]
            pipeline.build_docx = lambda *a, **k: None
            pipeline.convert_docx_to_pdf = lambda *a, **k: None
            pipeline.pdf_outline_pages = lambda _p: {}
            try:
                report = pipeline.run_pipeline(
                    config, llm=BookLLM(), progress_callback=logs.append)
            finally:
                for name, value in originals.items():
                    setattr(pipeline, name, value)
            checkpoint = root / "output" / ".checkpoint-telugu-book"
            failures = json.loads(
                (checkpoint / "failures.json").read_text(encoding="utf-8"))
            # Only page 2 correction is marked failed/flagged; book built.
            self.assertIn("page-0002.corrected", json.dumps(failures))
            self.assertNotIn("page-0001.corrected", json.dumps(failures))
            self.assertNotIn("page-0003.corrected", json.dumps(failures))
            self.assertEqual(
                len(list((checkpoint / "pages").glob("*.corrected.txt"))), 3)
            self.assertTrue(any("repeat limit" in line and
                                "continuing" in line for line in logs))
            self.assertFalse(any("STOPPING OCR correction" in line
                                 for line in logs))
            self.assertIn("verses_found", report)


if __name__ == "__main__":
    unittest.main()
