"""Integration: queue, roles, search/glossary/notes, EPUB, pre-check UI/API."""
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.web import INDEX_HTML, JobManager, WebApp, _options_from


def seed_processed_job(manager):
    job = manager.create_job(
        _options_from({"title": "Test Book", "model": "gemma4:31b"}),
        {"type": "upload", "name": "x.pdf", "title": "Test Book"})
    job["status"] = "done"
    checkpoint = (manager.job_dir(job["id"]) / "output"
                  / ".checkpoint-telugu-book")
    (checkpoint / "verses").mkdir(parents=True)
    verse = {
        "id": "v1", "chapter_index": 1, "number": 1, "global_index": 1,
        "devanagari": "धर्मं चर", "telugu": "ధర్మం చర",
        "pratipadartha": [{"word": "धर्मम्", "meaning": "ధర్మాన్ని"}],
        "tatparyam": "ధర్మాన్ని ఆచరించు", "summary": "వివరణ ధర్మం",
        "bhavam": "భావం ధర్మం వివరణాత్మకంగా", "status": "done",
    }
    (checkpoint / "segmentation.json").write_text(json.dumps({
        "chapters": [{"index": 1, "title_devanagari": "प्रथमः",
                      "title_telugu": "మొదటి అధ్యాయం"}],
        "verses": [verse]}), encoding="utf-8")
    (checkpoint / "verses" / "v1.json").write_text(
        json.dumps(verse), encoding="utf-8")
    manager._save(job)
    return job


class EnhancementsIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_options_crawl_glossary(self):
        options = _options_from({"website_crawl": True,
                                 "website_max_chapters": 36,
                                 "include_glossary": False})
        self.assertTrue(options["website_crawl"])
        self.assertEqual(options["website_max_chapters"], 36)
        self.assertFalse(options["include_glossary"])

    def test_search_glossary_epub_notes(self):
        manager = JobManager(self.data)
        job = seed_processed_job(manager)
        results = manager.search(job, "ధర్మాన్ని")
        self.assertTrue(results)
        glossary = manager.glossary(job)
        self.assertEqual(glossary[0]["word"], "धर्मम्")
        epub = manager.make_epub(job)
        self.assertTrue(epub["name"].endswith(".epub"))
        self.assertIn(epub["name"],
                      {d["name"] for d in manager._downloads(job)})

    def test_queue_order_and_cancel(self):
        ran = []
        def runner(config, progress_callback=None):
            ran.append(config.title)
            return {"verses_found": 0}
        manager = JobManager(self.data, pipeline_runner=runner)
        jobs = []
        for title in ("A", "B"):
            job = manager.create_job(
                _options_from({"title": title, "model": "gemma4:31b"}),
                {"type": "website", "url": "https://example.com/x",
                 "name": "x", "title": title})
            jobs.append(job)
        # Queue both without worker racing: enqueue directly, reorder, cancel.
        manager.job_queue.enqueue(jobs[0]["id"])
        manager.job_queue.enqueue(jobs[1]["id"])
        manager.queue_move(jobs[1]["id"], -1)
        self.assertEqual(manager.queue_status()["queued"][0], jobs[1]["id"])
        manager.queue_cancel(jobs[1]["id"])
        self.assertEqual(manager.queue_status()["queued"], [jobs[0]["id"]])
        # Restart survival: new manager sees queued job still queued.
        manager2 = JobManager(self.data, pipeline_runner=runner,
                              auto_start_queue=False)
        self.assertEqual(manager2.jobs[jobs[0]["id"]]["status"], "queued")

    def test_roles_viewer_cannot_create_editor_can(self):
        app = WebApp(self.data, pipeline_runner=lambda c, progress_callback=None: {})
        viewer_code = app.regenerate_code("viewer")
        self.assertEqual(app.role_for_code(viewer_code), "viewer")
        self.assertEqual(app.role_for_code(app.access_code), "editor")
        self.assertEqual(app.role_for("127.0.0.1", None), "admin")
        cookie = app.cookie_for_role("viewer")
        self.assertEqual(
            app.role_for("192.168.1.50", f"telugu_book_access={cookie}"),
            "viewer")
        # Regenerating viewer code invalidates old viewer cookie.
        app.regenerate_code("viewer")
        self.assertIsNone(
            app.role_for("192.168.1.50", f"telugu_book_access={cookie}"))

    def test_ui_has_all_enhancements(self):
        for text in ("Multi-chapter website book", "Pre-check before starting",
                     "Book queue", "Search whole book", "Glossary",
                     "EPUB", "audio narration", "view-only code",
                     "glossary appendix"):
            self.assertIn(text, INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
