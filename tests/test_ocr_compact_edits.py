"""Compact OCR token-edit correction (713-page speed fix).

Sarat's log: correction alternated 7-token empty-edit replies with
~1000-token complete-line replies at 3.2-4 tok/s (4-5 min/page),
72/559 pages in 67 minutes. The model must now return only
[line, original, corrected] token edits, capped at 400 output
tokens, with truncation salvage + tail retry and no full-page
rewrite fallback. Completed correction checkpoints must still be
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
from telugu_book.generation import correct_ocr_page_with_status
from telugu_book.llm import parse_json_response
from telugu_book.models import UNREADABLE

RAW_LINES = [f"पङ्क्तिः{i} सञजय धर्मक्षेत्रे कुरुक्षेत्रे ।"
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
            ["श्री शङ्कर विजयम्"] + RAW_LINES[:2]
            + ["शौन काद्या धर्मः ।"] + RAW_LINES[3:6])
        llm = EditLLM()
        logs = []
        text, error = correct_ocr_page_with_status(
            llm, raw, log=logs.append)
        self.assertIsNone(error)
        lines = text.split("\n")
        self.assertEqual(lines[0], "")
        self.assertEqual(lines[1], RAW_LINES[0])  # byte-identical
        self.assertIn("सञ्जय", lines[2])
        self.assertEqual(lines[3], "शौनकाद्या धर्मः ।")
        self.assertEqual(lines[4], RAW_LINES[3])  # invalid edit skipped
        self.assertEqual(llm.kwargs["max_tokens"], 400)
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

    def test_truncated_reply_salvages_edits_and_retries_tail(self):
        class TruncatingLLM:
            def __init__(self):
                self.calls = []
                self.last_stats = {}

            def generate(self, system, prompt, **kwargs):
                self.calls.append(prompt)
                if len(self.calls) == 1:
                    self.last_stats = {"output_tokens": 400,
                                       "done_reason": "length"}
                    # Cut off mid-edit at the token cap.
                    return ('{"edits": [[1, "सञजय", "सञ्जय"], '
                            '[2, "सञजय", "सञ्जय"], [3, "सञ')
                self.last_stats = {"output_tokens": 60,
                                   "done_reason": "stop"}
                # Tail retry is renumbered from the last edited line
                # (line 2, already corrected) onward: relative lines
                # 2-9 are original lines 3-10.
                return json.dumps({"edits": [
                    [i, "सञजय", "सञ्जय"] for i in range(2, 10)]},
                    ensure_ascii=False)

        llm = TruncatingLLM()
        logs = []
        text, error = correct_ocr_page_with_status(
            llm, RAW, log=logs.append)
        self.assertIsNone(error)
        self.assertNotIn("सञजय", text)
        self.assertEqual(text.count("सञ्जय"), 10)
        self.assertEqual(len(llm.calls), 2)
        # Tail retry does not resend the already-corrected first line.
        self.assertNotIn("पङ्क्तिः1 ", llm.calls[1])
        self.assertIn("पङ्क्तिः10", llm.calls[1])
        self.assertTrue(any("salvaged edits kept" in line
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
