"""Book Studio partial load for running/large/incomplete books (.9)."""
import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, WebApp


class StudioPartialLoadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = WebApp(Path(self.tmp.name) / "web-data",
                          pipeline_runner=lambda c, progress_callback=None: {})
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), self.app.handler_class())
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close()
        self.tmp.cleanup()

    def overview(self, job_id):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", f"/api/studio/overview?job_id={job_id}")
        resp = conn.getresponse(); data = resp.read(); conn.close()
        return resp.status, json.loads(data or b"{}")

    def make_job(self, status, verse_total=4137, checkpoints=244):
        job = self.app.manager.create_job(
            {"title": "శ్రీ శంకర విజయము"},
            {"type": "upload", "name": "v.pdf", "title": "శ్రీ శంకర విజయము"})
        job["status"] = status
        self.app.manager._save(job)
        ck = (self.app.manager.job_dir(job["id"]) / "output"
              / ".checkpoint-telugu-book")
        (ck / "verses").mkdir(parents=True)
        verses = [{"id": f"v{i:06d}", "global_index": i,
                   "chapter_index": 1 + (i % 12), "number": str(i),
                   "devanagari": "श्लोकः " + str(i), "kind": "verse",
                   "status": "pending"}
                  for i in range(1, verse_total + 1)]
        (ck / "segmentation.json").write_text(json.dumps({
            "chapters": [{"index": i, "title_devanagari": f"अध्याय {i}",
                          "title_telugu": f"అధ్యాయం {i}"}
                         for i in range(1, 13)],
            "verses": verses}, ensure_ascii=False), encoding="utf-8")
        for i in range(1, checkpoints + 1):
            (ck / "verses" / f"v{i:06d}.json").write_text(
                "{}", encoding="utf-8")
        return job

    def test_build_and_ui_error_detail(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertIn("Book Studio could not load", INDEX_HTML)
        self.assertIn("running job is unaffected", INDEX_HTML)
        self.assertIn("d.status.message", INDEX_HTML)

    def test_running_large_book_loads_partial(self):
        job = self.make_job("running")
        status, data = self.overview(job["id"])
        self.assertEqual(status, 200, data)
        self.assertTrue(data["status"]["partial"])
        self.assertTrue(data["status"]["running"])
        self.assertEqual(data["status"]["verse_total"], 4137)
        self.assertEqual(data["status"]["checkpoint_files"], 244)
        self.assertIn("still processing", data["status"]["message"])
        self.assertIn("does not affect the running job",
                      data["status"]["message"])
        self.assertEqual(sum(c["verse_count"] for c in data["chapters"]),
                         4137)
        for chapter in data["chapters"]:
            self.assertLessEqual(len(chapter["verses"]), 30)
        self.assertIn("skipped", data["consistency"])
        self.assertIn("skipped", data["studio3"])

    def test_incomplete_book_without_segmentation_loads_partial(self):
        job = self.app.manager.create_job(
            {"title": "New"}, {"type": "upload", "name": "v.pdf",
                               "title": "New"})
        job["status"] = "running"
        self.app.manager._save(job)
        status, data = self.overview(job["id"])
        self.assertEqual(status, 200, data)
        self.assertTrue(data["status"]["partial"])
        self.assertIn("segmentation not available yet",
                      data["status"]["warnings"][0])
        self.assertEqual(data["chapters"], [])


if __name__ == "__main__":
    unittest.main()
