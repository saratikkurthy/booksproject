"""Productive-features Web UI + endpoints (build 2026-12-09.4)."""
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
from telugu_book.book_tools import NotesStore
from telugu_book.web import INDEX_HTML, WebApp


def make_book(app, title="Varuna"):
    job = app.manager.create_job(
        {"title": title}, {"type": "upload", "name": "v.pdf", "title": title})
    job["status"] = "done"
    job["chat"] = [{"role": "user", "content": "Who is Varuna?"},
                   {"role": "assistant", "content": "Water deity.",
                    "sources": [{"label": "Verse 1.1"}]}]
    app.manager._save(job)
    ck = (app.manager.job_dir(job["id"]) / "output"
          / ".checkpoint-telugu-book")
    (ck / "verses").mkdir(parents=True)
    verse = {"id": "v000001", "global_index": 1, "chapter_index": 1,
             "number": "1", "devanagari": "वरुणः", "telugu": "వరుణః",
             "source_text": "वरुणः", "translation": "",
             "pratipadartha": [{"word": "వరుణః", "meaning": "వరుణ దేవుడు"}],
             "tatparyam": "వరుణుడు నీటి దేవుడు", "summary": "వివరణ",
             "bhavam": "భావం", "source_page": 3, "kind": "verse",
             "status": "done", "quality_flags": ["tatparyam too short"]}
    (ck / "segmentation.json").write_text(json.dumps({
        "chapters": [{"index": 1, "title_devanagari": "प्रथमः",
                      "title_telugu": "మొదటి అధ్యాయం"}],
        "verses": [verse]}, ensure_ascii=False), encoding="utf-8")
    (ck / "verses" / "v000001.json").write_text(
        json.dumps(verse, ensure_ascii=False), encoding="utf-8")
    NotesStore(app.manager.job_dir(job["id"])).add_note(
        "v000001", "Important verse", author="Sarat", bookmark=True)
    return job


class ProductiveUiTests(unittest.TestCase):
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
        self.job2 = make_book(self.app, "Varuna copy")
        self.app.role_store.set_code("viewer", "VIEW-ERCO-DE12")

    def tearDown(self):
        self.server.shutdown(); self.server.server_close()
        self.tmp.cleanup()

    def request(self, method, path, payload=None, role=None, raw=None,
                ctype="application/json"):
        headers = {"Content-Type": ctype}
        if role:
            self.app._client_ip_override = "192.168.1.50"
            headers["Cookie"] = ("telugu_book_access="
                                 + self.app.cookie_for_role(role))
        else:
            self.app._client_ip_override = None
        body = raw if raw is not None else (
            json.dumps(payload).encode() if payload is not None else None)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse(); data = resp.read(); conn.close()
        return resp.status, data

    def json_req(self, method, path, payload=None, role=None):
        status, data = self.request(method, path, payload, role)
        return status, json.loads(data or b"{}")

    def test_build_and_ui_present(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        for text in ('data-nav="productivity"', 'id="view-productivity"',
                     "Reading font size", "Continue reading",
                     "Search all books", "Quality queue",
                     "Flashcards (Anki CSV)", "Smart collections",
                     "Bulk metadata editor", "Watch folder / inbox",
                     "overnight schedule", "Auto-backup (local)",
                     "Compare books", "Copy citation",
                     "/api/productivity/overview",
                     "/api/productivity/search",
                     "/api/productivity/quality",
                     "/api/productivity/catalog.csv"):
            self.assertIn(text, INDEX_HTML, text)

    def test_reading_search_quality_exports(self):
        status, data = self.json_req(
            "GET", f"/api/jobs/{self.job['id']}/reading")
        self.assertEqual(status, 200)
        self.assertEqual(data["total"], 1)
        self.assertIn("వరుణ", data["units"][0]["citation"] + data["title"]
                      + data["units"][0]["telugu"])
        status, data = self.json_req(
            "GET", "/api/productivity/search?q=" +
            "%E0%B0%B5%E0%B0%B0%E0%B1%81%E0%B0%A3%E0%B1%81%E0%B0%A1%E0%B1%81")
        self.assertEqual(status, 200)
        self.assertTrue(data["results"])
        status, data = self.json_req("GET", "/api/productivity/quality")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(len(data["queue"]), 1)
        for path, needle in (
                (f"/api/jobs/{self.job['id']}/export/annotations.md",
                 "Important verse"),
                (f"/api/jobs/{self.job['id']}/export/chat.md",
                 "Who is Varuna?"),
                (f"/api/jobs/{self.job['id']}/export/flashcards.csv",
                 "వరుణ దేవుడు"),
                ("/api/productivity/catalog.csv", "Varuna"),
                ("/api/productivity/catalog.json", "Varuna")):
            status, data = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertIn(needle, data.decode("utf-8"), path)

    def test_overview_compare_metadata_queue(self):
        status, data = self.json_req("GET", "/api/productivity/overview")
        self.assertEqual(status, 200)
        for key in ("smart_collections", "quality", "resources",
                    "queue_gate", "inbox", "autobackup"):
            self.assertIn(key, data)
        status, data = self.json_req(
            "POST", "/api/productivity/compare",
            {"left": self.job["id"], "right": self.job2["id"]})
        self.assertEqual(status, 200)
        self.assertIn("similarity", data)
        status, data = self.json_req(
            "POST", "/api/productivity/metadata",
            {"ids": [self.job["id"]], "author": "Tester",
             "tags": "purana, water", "collection": "Classics"})
        self.assertEqual(status, 200)
        self.assertEqual(self.app.manager.jobs[self.job["id"]]["author"],
                         "Tester")
        status, data = self.json_req(
            "POST", "/api/productivity/queue", {"action": "pause"})
        self.assertEqual(status, 200)
        self.assertFalse(data["queue_gate"]["can_run"])
        status, data = self.json_req(
            "POST", "/api/productivity/queue", {"action": "resume"})
        self.assertTrue(data["queue_gate"]["can_run"])

    def test_quality_approve_and_viewer_restrictions(self):
        item = {"book_id": self.job["id"], "verse_id": "v000001"}
        status, _ = self.json_req(
            "POST", "/api/productivity/quality/action",
            {"action": "approve", "items": [item]}, role="viewer")
        self.assertEqual(status, 403)
        status, data = self.json_req(
            "POST", "/api/productivity/quality/action",
            {"action": "approve", "items": [item]})
        self.assertEqual((status, data["approved"]), (200, 1))
        for path, payload in (
                ("/api/productivity/metadata",
                 {"ids": [self.job["id"]], "author": "X"}),
                ("/api/productivity/queue", {"action": "pause"}),
                ("/api/productivity/inbox/queue", {}),
                ("/api/productivity/autobackup", {"enabled": True})):
            status, _ = self.json_req("POST", path, payload, role="viewer")
            self.assertEqual(status, 403, path)
        # Viewer may read/export.
        status, _ = self.json_req(
            "GET", "/api/productivity/overview", role="viewer")
        self.assertEqual(status, 200)

    def test_inbox_upload_queues_pdf(self):
        boundary = "----testboundary"
        pdf = b"%PDF-1.4 fake"
        raw = (f"--{boundary}\r\nContent-Disposition: form-data; "
               f'name="file0"; filename="inbox-book.pdf"\r\n'
               "Content-Type: application/pdf\r\n\r\n").encode() + pdf + \
            f"\r\n--{boundary}--\r\n".encode()
        status, data = self.request(
            "POST", "/api/productivity/inbox/upload", raw=raw,
            ctype=f"multipart/form-data; boundary={boundary}")
        self.assertEqual(status, 200, data)
        payload = json.loads(data)
        self.assertEqual(payload["saved"], ["inbox-book.pdf"])
        self.assertEqual(len(payload["created"]), 1)


if __name__ == "__main__":
    unittest.main()
