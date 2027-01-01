"""Compact OCR token-edit correction (713-page speed fix).

Sarat's log: correction alternated 7-token empty-edit replies with
~1000-token complete-line replies at 3.2-4 tok/s (4-5 min/page),
72/559 pages in 67 minutes. The model must now return only
[line, original, corrected] token edits, capped at 120 output
tokens / 10 edits. Build .5 bounded correction: truncated or
invalid-edit replies are salvaged and accepted with NO tail/split
retry (build .4 retries negated the speedup on pages 389-395);
split retry only for malformed JSON with zero salvage. Completed correction checkpoints must still be
reused on Resume (prompt version / fingerprint unchanged).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import LEGACY_PROMPT_VERSION, PROMPT_VERSION
from telugu_book.checkpoint import CheckpointStore, fingerprint
from telugu_book.generation import (
    _ocr_line_suspicious, correct_ocr_page_with_status)
from telugu_book.llm import parse_json_response
from telugu_book.models import UNREADABLE

# Each raw line carries a replacement glyph so the suspicious-line
# prefilter sends it; clean lines are covered separately below.
RAW_LINES = [f"पङ्क्तिः{i} सञजय धर्मक्षेत्रे कुरुक्षेत्रे � ।"
             for i in range(1, 11)]
RAW = "\n".join(RAW_LINES)


class CompactEditTests(unittest.TestCase):
    def test_token_edits_apply_unchanged_text_byte_identical(self):
        class EditLLM:
            def __init__(self):
                self.kwargs = None
                self.prompt = ""

            def generate(self, system, prompt, **kwargs):
                self.kwargs = kwargs
                self.prompt = prompt
                return json.dumps({"edits": [
                    [1, "", ""],                      # header line deleted
                    [3, "सञजय", "सञ्जय"],            # token fix
                    [4, "शौन काद्या", "शौनकाद्या"],  # phrase join
                    [5, "नास्ति", "अस्ति"],           # hallucinated: skip
                    [6, "सञजय", "सञजय"],            # trivial: skip
                ]}, ensure_ascii=False)

        raw = "\n".join(
            ["श्री शङ्कर विजयम् ३९६"] + RAW_LINES[:2]
            + ["शौन काद्या धर्मः � ।"] + RAW_LINES[3:6])
        llm = EditLLM()
        logs = []
        text, error = correct_ocr_page_with_status(
            llm, raw, log=logs.append)
        self.assertIsNone(error)
        lines = text.split("\n")
        self.assertEqual(lines[0], "")
        self.assertEqual(lines[1], RAW_LINES[0])  # byte-identical
        self.assertIn("सञ्जय", lines[2])
        self.assertEqual(lines[3], "शौनकाद्या धर्मः � ।")
        self.assertEqual(lines[4], RAW_LINES[3])  # invalid edit skipped
        self.assertEqual(llm.kwargs["max_tokens"], 120)
        self.assertEqual(llm.kwargs["temperature"], 0.0)
        self.assertEqual(
            llm.kwargs["json_schema"]["properties"]["edits"]["maxItems"],
            10)
        self.assertIn("At most 10 edits", llm.prompt)
        self.assertEqual(llm.kwargs["context_tokens"], 8192)
        self.assertTrue(llm.kwargs["json_mode"])
        self.assertIn("Never return a complete line", llm.prompt)
        self.assertTrue(any("compact edits: 3 applied" in line
                            and "2 invalid skipped" in line
                            for line in logs))

    def test_unreadable_line_edit(self):
        class EditLLM:
            def generate(self, system, prompt, **kwargs):
                return json.dumps(
                    {"edits": [[2, "", UNREADABLE]]}, ensure_ascii=False)

        text, error = correct_ocr_page_with_status(
            EditLLM(), RAW_LINES[0] + "\n@@@ ###")
        self.assertIsNone(error)
        self.assertEqual(text.split("\n")[1], UNREADABLE)

    def test_truncated_reply_salvages_and_accepts_no_retry(self):
        class TruncatingLLM:
            def __init__(self):
                self.calls = []
                self.last_stats = {"output_tokens": 120,
                                   "done_reason": "length"}

            def generate(self, system, prompt, **kwargs):
                self.calls.append(prompt)
                # Cut off mid-edit at the token cap.
                return ('{"edits": [[1, "सञजय", "सञ्जय"], '
                        '[2, "सञजय", "सञ्जय"], [3, "सञ')

        llm = TruncatingLLM()
        logs = []
        text, error = correct_ocr_page_with_status(
            llm, RAW, log=logs.append)
        self.assertIsNone(error)
        self.assertEqual(len(llm.calls), 1)  # NO tail/split retry
        self.assertEqual(text.count("सञ्जय"), 2)  # salvaged only
        self.assertEqual(text.count("सञजय"), 8)   # rest raw, accepted
        self.assertTrue(any("truncated, salvaged edits accepted" in line
                            for line in logs))

    def test_many_invalid_edits_accepted_no_retry(self):
        class InvalidLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, **kwargs):
                self.calls += 1
                return json.dumps({"edits":
                    [[i, "नास्ति", "अस्ति"] for i in range(1, 11)]
                    + [[1, "सञजय", "सञ्जय"]] * 40},
                    ensure_ascii=False)

        llm = InvalidLLM()
        logs = []
        text, error = correct_ocr_page_with_status(
            llm, RAW, log=logs.append)
        self.assertIsNone(error)
        self.assertEqual(llm.calls, 1)  # invalid edits: no split retry
        self.assertTrue(any("invalid skipped, accepted" in line
                            for line in logs))

    def test_parse_salvages_truncated_token_edits(self):
        data = parse_json_response(
            '{"edits": [[1, "", ""], [2, "सञजय", "सञ्जय"], [3, "स')
        self.assertEqual(data, {"edits": [[1, "", ""],
                                          [2, "सञजय", "सञ्जय"]]})

    def test_malformed_reply_retries_split_not_full_page(self):
        class MalformedOnceLLM:
            def __init__(self):
                self.prompts = []

            def generate(self, system, prompt, **kwargs):
                self.prompts.append(prompt)
                if len(self.prompts) == 1:
                    return "not json at all"
                return json.dumps({"edits": []})

        llm = MalformedOnceLLM()
        logs = []
        text, error = correct_ocr_page_with_status(
            llm, RAW, log=logs.append)
        self.assertIsNone(error)
        self.assertEqual(text, RAW)
        self.assertEqual(len(llm.prompts), 3)  # page + two halves
        self.assertTrue(all("compact JSON token edits" in prompt
                            for prompt in llm.prompts))
        self.assertTrue(any("retrying compact on split lines" in line
                            for line in logs))

    def test_clean_page_makes_no_llm_call(self):
        # Build .5 log: clean page 396 still burned the full
        # 300-token cap (0 applied). Prefilter: no call at all.
        class ExplodingLLM:
            def generate(self, *args, **kwargs):
                raise AssertionError("clean page must not call LLM")

        raw = "\n".join([
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।",
            "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥",
            "श्री शङ्कर विजयम् अथ प्रथमोऽध्यायः प्रारभ्यते ।",
        ])
        logs = []
        text, error = correct_ocr_page_with_status(
            ExplodingLLM(), raw, log=logs.append)
        self.assertIsNone(error)
        self.assertEqual(text, raw)  # byte-identical
        self.assertTrue(any("no suspicious lines" in line
                            and "no LLM call" in line for line in logs))

    def test_only_suspicious_lines_sent_original_numbers(self):
        class EditLLM:
            def __init__(self):
                self.prompt = ""
                self.kwargs = None

            def generate(self, system, prompt, **kwargs):
                self.prompt = prompt
                self.kwargs = kwargs
                return json.dumps({"edits": [
                    [3, "सञजय", "सञ्जय"],
                    # Edit to a clean line never sent: invalid.
                    [2, "सञ्जय", "सञजय"],
                ]}, ensure_ascii=False)

        clean = "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥"
        raw = "\n".join([
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।",
            clean,
            "किमकुर्वत सञजय धर्मक्षेत्रे � कुरुक्षेत्रे ।",
            "श्री शङ्कर विजयम् अथ प्रथमोऽध्यायः प्रारभ्यते ।",
        ])
        llm = EditLLM()
        logs = []
        text, error = correct_ocr_page_with_status(
            llm, raw, log=logs.append)
        self.assertIsNone(error)
        # Only line 3 sent, under its original page number.
        self.assertIn("3|किमकुर्वत सञजय", llm.prompt)
        self.assertNotIn(clean, llm.prompt)
        self.assertNotIn("1|धर्मक्षेत्रे", llm.prompt)
        lines = text.split("\n")
        self.assertEqual(lines[1], clean)  # unsent edit rejected
        self.assertIn("सञ्जय", lines[2])
        self.assertEqual(llm.kwargs["max_tokens"], 120)
        self.assertEqual(
            llm.kwargs["json_schema"]["properties"]["edits"]["maxItems"],
            10)
        self.assertTrue(any("1/4 suspicious line(s) sent" in line
                            for line in logs))

    def test_suspicious_detector_cases(self):
        suspicious = [
            "धर्म े क्षेत्रे कुरुक्षेत्रे समवेता ।",      # isolated matra
            "क् षत्रे धर्मक्षेत्रे समवेता युयुत्सवः ।",  # broken conjunct
            "धर्मक्षेत्रे � कुरुक्षेत्रे समवेता ।",        # garbage glyph
            "धर्मक्षेत्रे abc कुरुक्षेत्रे समवेता ।",      # Latin mixed in
            "धर्मक्षेत्रे कुरुक्षेत्रेेेे समवेता ।",        # repeated char
            "अा धर्मक्षेत्रे कुरुक्षेत्रे समवेता ।",       # matra after vowel
            "के् धर्मक्षेत्रे कुरुक्षेत्रे समवेता ।",       # virama after matra
            "उवाच",                                       # short fragment
            "३९६",                                        # page number
        ]
        for line in suspicious:
            self.assertTrue(
                _ocr_line_suspicious(line, "sanskrit"), line)
        self.assertFalse(_ocr_line_suspicious(
            "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।", "sanskrit"))
        self.assertFalse(_ocr_line_suspicious(
            "ధర్మక్షేత్రే కురుక్షేత్రే సమవేతా యుయుత్సవః ।", "telugu"))
        self.assertTrue(_ocr_line_suspicious(
            "క్ షత్రే ధర్మక్షేత్రే సమవేతా ।", "telugu"))
        self.assertFalse(_ocr_line_suspicious(
            "The quick brown fox jumps over the lazy dog.", "english"))

    def test_completed_correction_checkpoint_still_reused(self):
        # CRITICAL Resume compatibility: the compact-edit change must
        # not bump the prompt version / correction fingerprint, or
        # Resume would redo every completed correction page.
        self.assertEqual(PROMPT_VERSION, "17")
        self.assertEqual(LEGACY_PROMPT_VERSION, "16")
        raw = RAW
        fp = fingerprint({
            "raw_sha256": fingerprint(raw), "correction": True,
            "digital": False, "model": "qwen3:32b-q4_K_M",
            "prompt_version": PROMPT_VERSION,
        })
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp), resume=True,
                                    log=lambda _msg: None)
            store.write_guarded_text(
                "page-0218.corrected", "corrected text", fp,
                {"page": 218})
            cached, matched = store.read_guarded_text_any(
                "page-0218.corrected", [fp])
            self.assertEqual(cached, "corrected text")
            self.assertEqual(matched, fp)


if __name__ == "__main__":
    unittest.main()
