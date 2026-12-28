"""Per-book translation token accounting.

Counts actual local LLM usage (prompt+output) persistently in the
book's checkpoint folder, thread-safe across parallel workers, kept
across stop/resume/restarts, never double-counted for reused
checkpoints, chat kept separate, and old books honestly
"Not recorded" instead of invented numbers.
"""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from telugu_book import APP_BUILD
from telugu_book.llm import LocalLLM
from telugu_book.token_usage import (TokenUsageTracker, read_token_usage)
from telugu_book.web import INDEX_HTML, JobManager


class TrackerTests(unittest.TestCase):
    def test_counts_persist_across_restart_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkpoint"
            root.mkdir()
            tracker = TokenUsageTracker(root, build=APP_BUILD)
            tracker.record("translation", "generation", "gemma4:31b",
                           1000, 500)
            tracker.record("translation", "correction",
                           "qwen3:32b-q4_K_M", 200, 50)
            # Simulate stop + server restart + Resume: a fresh tracker
            # on the same folder continues, never restarts or doubles.
            resumed = TokenUsageTracker(root, build=APP_BUILD)
            resumed.record("translation", "generation", "gemma4:31b",
                           100, 25)
            snap = read_token_usage(root)
            self.assertTrue(snap["recorded"])
            self.assertTrue(snap["history_complete"])
            tr = snap["translation"]
            self.assertEqual(tr["calls"], 3)
            self.assertEqual(tr["prompt_tokens"], 1300)
            self.assertEqual(tr["output_tokens"], 575)
            self.assertEqual(tr["total_tokens"], 1875)
            self.assertEqual(tr["by_model"]["gemma4:31b"]["total_tokens"],
                             1625)
            self.assertEqual(tr["by_stage"]["correction"]["total_tokens"],
                             250)

    def test_parallel_workers_thread_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = TokenUsageTracker(root, build=APP_BUILD)

            def work():
                for _ in range(50):
                    tracker.record("translation", "generation", "m",
                                   10, 5)

            threads = [threading.Thread(target=work) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            tr = read_token_usage(root)["translation"]
            self.assertEqual(tr["calls"], 400)
            self.assertEqual(tr["total_tokens"], 400 * 15)

    def test_chat_separate_from_translation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = TokenUsageTracker(root, build=APP_BUILD)
            tracker.record("translation", "generation", "m", 100, 50)
            tracker.record("chat", "chat", "m", 999, 999)
            snap = read_token_usage(root)
            self.assertEqual(snap["translation"]["total_tokens"], 150)
            self.assertEqual(snap["chat"]["total_tokens"], 1998)

    def test_old_book_not_recorded_and_partial_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkpoint"
            root.mkdir()
            # No file at all: honest Not recorded, zero invented.
            snap = read_token_usage(root)
            self.assertFalse(snap["recorded"])
            self.assertEqual(snap["translation"]["total_tokens"], 0)
            # Tracking starts on a book with existing checkpoint work:
            # marked partial so the UI cannot claim a full total.
            (root / "segmentation.json").write_text("{}")
            tracker = TokenUsageTracker(root, build=APP_BUILD)
            tracker.record("translation", "generation", "m", 10, 5)
            snap = read_token_usage(root)
            self.assertTrue(snap["recorded"])
            self.assertFalse(snap["history_complete"])
            self.assertEqual(snap["translation"]["total_tokens"], 15)


class LLMRecordingTests(unittest.TestCase):
    def _llm_with_tracker(self, root):
        llm = LocalLLM("ollama", "gemma4:31b",
                       "http://127.0.0.1:11434", retries=1)
        llm.usage_tracker = TokenUsageTracker(root, build=APP_BUILD)
        llm.usage_category = "translation"
        llm.usage_stage = "generation"
        return llm

    def test_ollama_usage_recorded_once_per_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm = self._llm_with_tracker(root)
            reply = {"message": {"content": "ok"},
                     "prompt_eval_count": 120, "eval_count": 30,
                     "eval_duration": 1_000_000_000}
            with mock.patch.object(llm, "_request", return_value=reply):
                self.assertEqual(llm.generate("s", "p"), "ok")
                llm.generate("s", "p")  # retry/second call counts again
            tr = read_token_usage(root)["translation"]
            self.assertEqual(tr["calls"], 2)
            self.assertEqual(tr["total_tokens"], 300)

    def test_llamacpp_usage_and_empty_reply_still_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm = LocalLLM("llamacpp", "local-model",
                           "http://127.0.0.1:8080", retries=1)
            llm.usage_tracker = TokenUsageTracker(root, build=APP_BUILD)
            reply = {"choices": [{"message": {"content": ""},
                                  "finish_reason": "length"}],
                     "usage": {"prompt_tokens": 80,
                               "completion_tokens": 20}}
            with mock.patch.object(llm, "_request", return_value=reply):
                with self.assertRaises(Exception):
                    llm.generate("s", "p")
            # Tokens were really spent even though the reply was empty.
            tr = read_token_usage(root)["translation"]
            self.assertEqual(tr["calls"], 1)
            self.assertEqual(tr["total_tokens"], 100)


class WebUITests(unittest.TestCase):
    def test_build_marker(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_card_and_progress_show_translation_tokens(self):
        self.assertIn("Translation tokens", INDEX_HTML)
        self.assertIn("tokenUsageHtml(j,false)", INDEX_HTML)  # book card
        self.assertIn('id="tokenUsage"', INDEX_HTML)  # selected book
        self.assertIn('id="tokenUsageLog"', INDEX_HTML)  # Progress
        self.assertIn("Not recorded", INDEX_HTML)
        self.assertIn("Chat tokens (separate", INDEX_HTML)

    def test_public_job_carries_live_token_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp),
                                 pipeline_runner=lambda c, **k: {})
            job = manager.create_job(
                {"title": "Book", "output_name": "telugu-book"},
                {"type": "upload", "name": "book.pdf", "title": "Book"})
            # Before any run: not recorded yet, no invented number.
            public = manager.public(job)
            self.assertFalse(public["token_usage"]["recorded"])
            checkpoint = manager._checkpoint_dir(job)
            checkpoint.mkdir(parents=True, exist_ok=True)
            tracker = TokenUsageTracker(checkpoint, build=APP_BUILD)
            tracker.record("translation", "generation", "gemma4:31b",
                           400, 100)
            public = manager.public(job)
            self.assertEqual(
                public["token_usage"]["translation"]["total_tokens"], 500)


if __name__ == "__main__":
    unittest.main()
