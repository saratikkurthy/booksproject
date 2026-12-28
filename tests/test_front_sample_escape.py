"""Front-matter sample trap: Resume must offer body pages."""
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from telugu_book import APP_BUILD, web
from tests.test_sample_body_pages import sandhya_texts


def front_job(status="done"):
    return {
        "id": "a" * 12, "title": "Sandhya-Gita-press",
        "status": status, "source_type": "url",
        "archive_hints": {"page_count": 20},
        "options": {"pages": "1-5", "sample": True,
                    "source_language": "hindi",
                    "model": "gemma4:31b", "workers": 4},
        "report": {"build": "2026-12-18.9-body-sample",
                   "total_pages": 20,
                   "completeness": {
                       "body_pages": [5],
                       "warnings": ["Selection pages 1-5 is front "
                                    "matter plus only the first "
                                    "body page (5)"]}},
    }


class FrontSampleInfoTests(unittest.TestCase):
    def test_info_suggests_5_9(self):
        info = web.front_matter_sample_info(front_job())
        self.assertEqual(info["selected_pages"], "1-5")
        self.assertEqual(info["suggested_body_pages"], "5-9")
        self.assertIn("not a body sample", info["warning"])

    def test_body_sample_job_no_info(self):
        job = front_job()
        job["options"]["pages"] = "5-9"
        self.assertIsNone(web.front_matter_sample_info(job))

    def test_stale_1_5_replaced_by_archive_suggestion(self):
        hints = {"page_count": 20, "language_hint": "hindi",
                 "full_text_url":
                     "https://archive.org/download/x/x_djvu.txt"}
        djvu = "\f".join(sandhya_texts())
        with mock.patch.object(
                web, "resolve_pdf_url",
                return_value={"archive": hints}), \
             mock.patch.object(
                 web, "_fetch_archive_text",
                 return_value=(djvu, hints["full_text_url"], 200)):
            opts = web._options_from(
                {"sample": True, "pages": "1-5",
                 "source_language": "hindi",
                 "model": "gemma4:31b"})
            opts = web.resolve_sample_options(
                opts, url="https://archive.org/details/x")
        self.assertEqual(opts["pages"], "5-9")
        self.assertIn("Stale sample Pages 1-5 replaced",
                      opts["sample_reason"])


class ResumeTrapTests(unittest.TestCase):
    def manager(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return web.JobManager(Path(tmp.name))

    def test_done_front_sample_resume_blocked_without_confirm(self):
        manager = self.manager()
        with self.assertRaisesRegex(
                ValueError, "Process body sample 5-9"):
            manager.resume(front_job(), options={})

    def test_confirmed_resume_proceeds(self):
        manager = self.manager()
        job = front_job()
        with mock.patch.object(manager, "start"):
            manager.resume(
                job, options={"confirm_front_matter_sample": True})
        self.assertEqual(job["status"], "queued")

    def test_add_body_pages_merges_and_reuses(self):
        manager = self.manager()
        job = front_job()
        with mock.patch.object(manager, "start"):
            manager.add_pages(job, "5-9", options={})
        self.assertEqual(job["options"]["pages"], "1-9")
        self.assertFalse(job["options"]["sample"])

    def test_ui_button_and_warning_markers(self):
        src = inspect.getsource(web)
        self.assertIn("Process body sample", src)
        self.assertIn("frontSampleWarning", src)
        self.assertIn("confirm_front_matter_sample", src)
        self.assertIn("stale 1-5 replaced", src)
        self.assertEqual(APP_BUILD,
                         "2026-12-28.53-windows-surya-auto-install")


if __name__ == "__main__":
    unittest.main()
