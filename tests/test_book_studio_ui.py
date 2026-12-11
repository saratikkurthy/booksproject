"""Book Studio (creation & processing) Web UI + endpoints, build .5."""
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
from tests.test_productive_ui import make_book


class BookStudioUiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = WebApp(Path(self.tmp.name) / "web-data",
                          pipeline_runner=lambda c, progress_callback=None: {})
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), self.app.handler_class())
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()
        self.job = make_book(self.app)
        self.job2 = make_book(self.app, "Varuna B")
        out = self.app.manager.job_dir(self.job["id"]) / "output"
        (out / "telugu-book.raw-ocr.txt").write_text(
            "--- page 1 ---\nवरुणः जलम्\n", encoding="utf-8")
        (out / "telugu-book.corrected.txt").write_text(
            "--- page 1 ---\nवरुणः जलं पाति\n", encoding="utf-8")
        self.app.role_store.set_code("viewer", "VIEW-ERCO-DE12")

    def tearDown(self):
        self.server.shutdown(); self.server.server_close()
        self.tmp.cleanup()

    def req(self, method, path, payload=None, role=None):
        headers = {"Content-Type": "application/json"}
        if role:
            self.app._client_ip_override = "192.168.1.50"
            headers["Cookie"] = ("telugu_book_access="
                                 + self.app.cookie_for_role(role))
        else:
            self.app._client_ip_override = None
        body = json.dumps(payload).encode() if payload is not None else None
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse(); data = resp.read(); conn.close()
        return resp.status, json.loads(data or b"{}")

    def action(self, action, payload=None, role=None, job=None):
        return self.req("POST", "/api/studio/action",
                        {"job_id": (job or self.job)["id"], "action": action,
                         "payload": payload or {}}, role=role)

    def test_build_and_ui(self):
        self.assertEqual(APP_BUILD, "2026-12-10.7-verse-correction-prefilter")
        for text in ('data-nav="studio"', 'id="view-studio"',
                     "Book Studio — creation", "Preflight &amp; sample",
                     "Segmentation editor", "OCR correction", "Model A/B",
                     "Memory &amp; glossary", "Consistency", "Design studio",
                     "Index &amp; volumes", "Incremental", "Print &amp; export",
                     "/api/studio/overview", "/api/studio/action",
                     "Approve sample"):
            self.assertIn(text, INDEX_HTML, text)

    def test_overview_and_actions(self):
        status, data = self.req(
            "GET", f"/api/studio/overview?job_id={self.job['id']}")
        self.assertEqual(status, 200, data)
        for key in ("sample_gate", "preflight", "chapters", "consistency",
                    "dictionary", "translation_memory", "design",
                    "templates", "cover", "images", "index",
                    "bibliography", "footnotes", "volumes", "print",
                    "pdf_metadata", "accessibility"):
            self.assertIn(key, data)
        self.assertTrue(data["preflight"]["pages"])
        status, data = self.action("approve_sample")
        self.assertEqual(status, 200, data)
        self.assertTrue(data["sample_gate"]["approved"])
        status, data = self.action("ocr_diff", {"page": 1})
        self.assertEqual(status, 200, data)
        self.assertIn("वरुण", data["raw"])
        status, data = self.action(
            "dict_import", {"text": "term,meaning\nవరుణుడు,జల దేవుడు\n"})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["count"], 1)
        status, data = self.action("compare_models",
                                   {"other_job_id": self.job2["id"]})
        self.assertEqual(status, 200, data)
        status, data = self.action("tm_add", {"source": "वरुणः",
                                              "target": "వరుణుడు"})
        self.assertEqual(status, 200, data)
        self.assertGreaterEqual(data["entries"], 1)
        status, data = self.action("design_save", {
            "design": {"template": "temple",
                       "front_back_matter": {"index": {"enabled": True}}},
            "author": "Sarat"})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["design"]["template"], "temple")
        status, data = self.action("print_save", {
            "print": {"page_size": "A4", "margins_mm": 15,
                      "bleed_mm": 3, "grayscale": True}})
        self.assertEqual(status, 200, data)
        status, data = self.action("seg_rename",
                                   {"chapter_pos": 0, "title": "మొదటి"})
        self.assertEqual(status, 200, data)
        ck = self.app.manager._checkpoint_dir(self.job)
        self.assertTrue((ck / "studio-segmentation.json").exists())

    def test_viewer_read_only(self):
        status, _ = self.req(
            "GET", f"/api/studio/overview?job_id={self.job['id']}",
            role="viewer")
        self.assertEqual(status, 200)
        status, _ = self.action("approve_sample", role="viewer")
        self.assertEqual(status, 403)
        status, _ = self.action("design_save", {"design": {}},
                                role="viewer")
        self.assertEqual(status, 403)
        status, data = self.action("consistency", role="viewer")
        self.assertEqual(status, 200, data)


if __name__ == "__main__":
    unittest.main()
