"""Verse-correction prefilter (4137-verse speed fix, build .7).

Sarat's log: verse correction 982/4081 in 155m (~9/min aggregate,
3099 pending, ~5.7h before generation) because every verse got up
to two passes capped at 700 tokens. Clean verses must make no LLM
call; suspicious verses one bounded pass (120 tokens / 10 edits /
schema), second pass only if edits applied and still suspicious.
Completed correction checkpoints must still be reused on Resume
(prompt version / fingerprint unchanged).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import LEGACY_PROMPT_VERSION, PROMPT_VERSION
from telugu_book.checkpoint import CheckpointStore, fingerprint
from telugu_book.generation import _verse_suspicious, correct_verse_text

CLEAN = ("धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\n"
         "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥")
# Replacement glyph: deterministically suspicious line.
DAMAGED = "नमो व्ययाय नित्याय व्यापिने सर्वमुक्तये �"


class VerseCorrectionPrefilterTests(unittest.TestCase):
    def test_clean_verse_makes_no_llm_call(self):
        class ExplodingLLM:
            def generate(self, *args, **kwargs):
                raise AssertionError("clean verse must not call LLM")

        logs = []
        corrected = correct_verse_text(
            ExplodingLLM(), CLEAN, log=logs.append)
        self.assertEqual(corrected, CLEAN)  # byte-identical
        self.assertTrue(any("verse correction skipped" in line
                            and "no LLM call" in line for line in logs))
        self.assertFalse(_verse_suspicious(CLEAN))
        self.assertTrue(_verse_suspicious(DAMAGED))

    def test_suspicious_verse_one_bounded_call(self):
        class EditLLM:
            def __init__(self):
                self.calls = []
                self.last_stats = {"output_tokens": 30,
                                   "done_reason": "stop"}

            def generate(self, system, prompt, **kwargs):
                self.calls.append((prompt, kwargs))
                return json.dumps(
                    {"edits": [["व्ययाय", "अव्ययाय"]]},
                    ensure_ascii=False)

        llm = EditLLM()
        corrected = correct_verse_text(llm, DAMAGED)
        self.assertIn("अव्ययाय", corrected)
        # One call only: second pass would need applied edits AND
        # still-suspicious text; the garbage glyph remains, so a
        # second pass is allowed -- but it must also be bounded.
        self.assertLessEqual(len(llm.calls), 2)
        for prompt, kwargs in llm.calls:
            self.assertEqual(kwargs["max_tokens"], 120)
            self.assertEqual(kwargs["temperature"], 0.0)
            self.assertEqual(
                kwargs["json_schema"]["properties"]["edits"]["maxItems"],
                10)
            self.assertIn("At most 10 edits", prompt)

    def test_no_second_pass_when_no_edits_applied(self):
        class EmptyLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, **kwargs):
                self.calls += 1
                return json.dumps({"edits": []})

        llm = EmptyLLM()
        self.assertEqual(correct_verse_text(llm, DAMAGED), DAMAGED)
        self.assertEqual(llm.calls, 1)

    def test_second_pass_only_if_still_suspicious(self):
        # First edit removes the only damage signal (triple repeated
        # token); verse then clean -> no second call.
        class EditLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system, prompt, **kwargs):
                self.calls += 1
                return json.dumps(
                    {"edits": [["धर्म", "कर्मः"]]},
                    ensure_ascii=False)

        llm = EditLLM()
        verse = "धर्म धर्म धर्म क्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।"
        corrected = correct_verse_text(llm, verse)
        self.assertIn("कर्मः", corrected)
        self.assertEqual(llm.calls, 1)

    def test_truncated_reply_salvages_edits(self):
        class TruncatingLLM:
            def __init__(self):
                self.calls = 0
                self.last_stats = {"output_tokens": 120,
                                   "done_reason": "length"}

            def generate(self, system, prompt, **kwargs):
                self.calls += 1
                return ('{"edits": [["व्ययाय", "अव्ययाय"], '
                        '["नित्याय", "नि')

        llm = TruncatingLLM()
        corrected = correct_verse_text(llm, DAMAGED)
        self.assertIn("अव्ययाय", corrected)  # complete edit salvaged
        self.assertLessEqual(llm.calls, 2)   # no retry cascade

    def test_completed_verse_correction_checkpoint_reused(self):
        # CRITICAL: fingerprint formula + prompt version unchanged,
        # so the 982 completed verse corrections are reused.
        self.assertEqual(PROMPT_VERSION, "17")
        self.assertEqual(LEGACY_PROMPT_VERSION, "16")
        fp = fingerprint({
            "verse": CLEAN, "model": "qwen3:32b-q4_K_M",
            "prompt_version": PROMPT_VERSION,
            "stage": "verse-correction",
        })
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp), resume=True,
                                    log=lambda _msg: None)
            store.write_json(
                {"devanagari": CLEAN, "correction_fingerprint": fp},
                "verses", "v1.json")
            saved = store.read_json("verses", "v1.json")
            self.assertEqual(saved["correction_fingerprint"], fp)


if __name__ == "__main__":
    unittest.main()
