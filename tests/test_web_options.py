import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.web import INDEX_HTML, JobManager, _options_from


EXPECTED_OPTIONS = {
    "title", "subtitle", "source_note", "introduction", "pages", "sample",
    "max_verses", "output_name", "source_language", "model",
    "correction_model", "review_model", "vision_model", "quality_model",
    "workers", "images", "image_frequency", "image_every", "image_model",
    "image_size", "image_style", "ocr", "force_ocr", "ocr_langs",
    "ocr_correction", "preprocess", "split_spreads", "dpi", "ocr_only",
    "generation_mode", "review_mode", "think", "summary_min_words", "show_devanagari",
    "llm_backend", "llm_url", "llm_timeout", "llm_retries",
    "telugu_font", "devanagari_font", "retry_failed", "fresh_restart",
}


class WebOptionsTests(unittest.TestCase):
    def test_ui_contains_basic_and_advanced_controls_for_both_scopes(self):
        self.assertIn("Advanced options", INDEX_HTML)
        for key in EXPECTED_OPTIONS:
            self.assertIn(f'data-option="{key}"', INDEX_HTML, key)
        # Every mutable option is available again for Resume/Process-more.
        for key in EXPECTED_OPTIONS - {"source_language", "output_name"}:
            self.assertIn(
                f'data-scope="more" data-option="{key}"', INDEX_HTML, key)
        for role in ("model", "correction_model", "review_model",
                     "vision_model", "quality_model"):
            self.assertIn(f'data-model-role="{role}"', INDEX_HTML, role)
        self.assertIn("Same as main model", INDEX_HTML)
        self.assertIn("None (use Tesseract OCR)", INDEX_HTML)
        self.assertIn("collectOptions('new')", INDEX_HTML)
        self.assertIn("collectOptions('more')", INDEX_HTML)
        # Force OCR is a routine choice (e.g. Varuna), not an advanced
        # one: it must be visible before the collapsed Advanced section,
        # exactly once per scope.
        self.assertEqual(INDEX_HTML.count('id="ForceOcr"'), 1)
        self.assertEqual(INDEX_HTML.count('id="moreForceOcr"'), 1)
        self.assertLess(INDEX_HTML.index('id="ForceOcr"'),
                        INDEX_HTML.index("Advanced options"))

    def test_mac_double_click_launcher_exists(self):
        launcher = (Path(__file__).resolve().parents[1]
                    / "Start Telugu Book.command")
        self.assertTrue(launcher.is_file())
        text = launcher.read_text(encoding="utf-8")
        self.assertIn("127.0.0.1:8765", text)
        self.assertIn("telugu-book-web", text)

    def test_options_defaults_sample_and_validation(self):
        options = _options_from({
            "source_language": "english", "sample": "1",
            "model": "gemma4:31b", "force_ocr": "1", "max_verses": "28",
        })
        # Sample+blank Pages no longer silently means 1-5;
        # Pre-check/create resolves a visible body sample.
        self.assertIsNone(options["pages"])
        self.assertEqual(options["output_name"], "telugu-book-sample")
        self.assertTrue(options["force_ocr"])
        self.assertEqual(options["max_verses"], 28)
        self.assertEqual(options["generation_mode"], "single")
        self.assertEqual(options["review_mode"], "flagged")
        self.assertTrue(options["quality_review"])
        self.assertIsNone(options["ocr_langs"])  # automatic: eng
        llamacpp = _options_from({"llm_backend": "llamacpp",
                                  "model": "local-model"})
        self.assertEqual(llamacpp["llm_url"], "http://127.0.0.1:8080")
        for bad in ({"dpi": "10"}, {"workers": "0"},
                    {"llm_url": "https://example.com"},
                    {"output_name": "../escape"},
                    {"ocr": "0", "force_ocr": "1"},
                    {"image_frequency": "sometimes"},
                    {"pages": "9-2"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                _options_from(bad)

    def test_job_persists_and_applies_options_create_resume_add_pages(self):
        configs = []

        def fake_pipeline(config, progress_callback=None):
            configs.append(config)
            config.output_dir.mkdir(parents=True, exist_ok=True)
            (config.output_dir / f"{config.output_name}.pdf").write_bytes(
                b"%PDF-fake")
            return {"pages_processed": [1], "chapters": 1,
                    "verses_found": 1, "unreadable_verses": 0,
                    "failed_verses": 0, "images_generated_or_reused": 0,
                    "images_skipped": 0}

        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), pipeline_runner=fake_pipeline)
            job = manager.create_job({
                "title": "English Book", "source_language": "english",
                "pages": "1-2", "max_verses": 12,
                "output_name": "english-telugu",
                "introduction": "పరిచయం", "model": "gemma4:31b",
                "correction_model": "qwen3:32b-q4_K_M",
                "review_model": "qwen3:32b-q4_K_M",
                "vision_model": "gemma4:31b",
                "quality_model": "qwen3:32b-q4_K_M",
                "workers": 4, "images": False, "image_frequency": "chapter",
                "image_every": 6, "image_model": "local/sdxl",
                "image_size": 768, "image_style": "watercolour",
                "force_ocr": True, "ocr_langs": "eng+hin",
                "ocr_correction": False, "preprocess": False,
                "split_spreads": "never", "dpi": 200,
                "quality_review": False, "think": True,
                "summary_min_words": 40, "show_devanagari": False,
                "llm_timeout": 120, "llm_retries": 1,
                "telugu_font": "Noto Sans Telugu",
            }, {"type": "upload", "name": "book.pdf", "title": "book"})
            saved = json.loads(
                (manager.job_dir(job["id"]) / "job.json").read_text())
            self.assertEqual(saved["options"]["output_name"],
                             "english-telugu")
            self.assertEqual(saved["options"]["vision_model"], "gemma4:31b")
            (manager.job_dir(job["id"]) / "input.pdf").write_bytes(b"%PDF-x")
            manager._process(job, None)
            config = configs[-1]
            self.assertEqual(config.source_language, "english")
            self.assertEqual(config.output_name, "english-telugu")
            self.assertEqual(config.introduction, "పరిచయం")
            self.assertEqual(config.correction_model, "qwen3:32b-q4_K_M")
            self.assertEqual(config.review_model, "qwen3:32b-q4_K_M")
            self.assertEqual(config.vision_model, "gemma4:31b")
            self.assertFalse(config.images)
            self.assertEqual(config.image_frequency, "chapter")
            self.assertTrue(config.force_ocr)
            self.assertEqual(config.ocr_langs, "eng+hin")
            self.assertFalse(config.ocr_correction)
            self.assertEqual(config.dpi, 200)
            self.assertFalse(config.quality_review)
            self.assertEqual(config.review_mode, "none")
            self.assertEqual(config.generation_mode, "single")
            self.assertTrue(config.think)
            self.assertEqual(config.max_verses, 12)
            self.assertTrue(manager._downloads(job))

            # Resume can change mutable options; fresh restart is one-shot.
            manager.resume(job, options={
                "model": "qwen3:32b-q4_K_M", "workers": 2,
                "images": True, "max_verses": 28,
                "fresh_restart": True, "ocr_only": False,
            })
            self._wait_done(job)
            self.assertEqual(configs[-1].llm_model, "qwen3:32b-q4_K_M")
            self.assertEqual(configs[-1].workers, 2)
            self.assertTrue(configs[-1].images)
            self.assertEqual(configs[-1].max_verses, 28)
            self.assertFalse(configs[-1].resume)  # fresh restart applied
            self.assertFalse(job["options"]["fresh_restart"])  # consumed
            self.assertIn("gemma4:31b", job["options"]["checkpoint_models"])

            with self.assertRaises(ValueError):
                manager.resume(job, options={"source_language": "hindi"})
            with self.assertRaises(ValueError):
                manager.resume(job, options={"dpi": 10})

            manager.add_pages(job, "3-4", options={
                "model": "gemma4:31b", "workers": 4,
                "image_every": 12,
            })
            self._wait_done(job)
            self.assertEqual(job["options"]["pages"], "1-4")
            self.assertEqual(configs[-1].pages, "1-4")
            self.assertEqual(configs[-1].image_every, 12)
            self.assertTrue(configs[-1].resume)

    def _wait_done(self, job):
        deadline = time.time() + 10
        while time.time() < deadline:
            if job["status"] in {"done", "failed"}:
                break
            time.sleep(0.02)
        self.assertEqual(job["status"], "done", job.get("error"))


if __name__ == "__main__":
    unittest.main()
