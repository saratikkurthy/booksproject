"""Overall-enhancements Web UI + endpoints (build 2026-12-09.3).

The backend module telugu_book.app_enhancements is owned separately;
here a fake module with the agreed signatures is injected so the
endpoint/role wiring is tested without depending on its internals.
"""
import http.client
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import APP_BUILD
from telugu_book.web import INDEX_HTML, WebApp


def _zip_bytes(name="x.txt", text="hi"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def fake_backend(calls):
    mod = types.ModuleType("telugu_book.app_enhancements")

    def rec(name, result):
        def fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return result(*args, **kwargs) if callable(result) else result
        return fn

    mod.load_library_meta = rec("load_library_meta",
                                {"tags": ["gita"], "collections": ["classics"]})
    mod.update_library_entry = rec(
        "update_library_entry",
        lambda data_dir, job_id, tags=None, favorite=None, collection=None:
        {"id": job_id, "tags": tags, "favorite": favorite,
         "collection": collection})
    mod.library_view = rec(
        "library_view",
        lambda jobs, data_dir, query="", source_type="", status="",
        tag="", favorite=None, collection="": {
            "items": [{"id": j["id"], "title": j["title"],
                       "status": j["status"], "tags": ["gita"],
                       "favorite": True, "collection": "classics"}
                      for j in jobs
                      if not query or query.lower() in j["title"].lower()],
            "duplicate_groups": []})
    mod.analytics = rec("analytics", {"total_jobs": 2, "done": 1,
                                      "recent_activity": []})
    mod.storage_report = rec("storage_report",
                             {"total_bytes": 123456, "jobs_bytes": 1000})
    mod.cleanup_candidates = rec(
        "cleanup_candidates",
        [{"id": "temp", "label": "Temp files", "bytes": 42}])
    mod.perform_cleanup = rec("perform_cleanup",
                              {"cleaned_bytes": 42, "categories": ["temp"]})
    mod.create_backup_zip = rec("create_backup_zip", _zip_bytes("backup.txt"))
    mod.restore_backup_zip = rec("restore_backup_zip", {"restored": True})
    mod.diagnostics = rec(
        "diagnostics",
        lambda data_dir, models=None, setup=None: {
            "build": APP_BUILD,
            "checks": [{"label": "Build", "ok": True, "detail": APP_BUILD}]})
    mod.list_presets = rec("list_presets",
                           [{"name": "Sample", "kind": "new",
                             "settings": {"workers": "4"}}])
    mod.save_preset = rec("save_preset", {"saved": True})
    mod.delete_preset = rec("delete_preset", {"deleted": True})
    mod.duplicate_groups = rec("duplicate_groups", [])
    mod.bulk_export_zip = rec("bulk_export_zip", _zip_bytes("export.txt"))
    mod.model_manager = rec(
        "model_manager",
        lambda models: {"models": models, "default_model": "gemma4:31b"})
    return mod


class OverallEnhancementsUiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.calls = []
        self._saved = sys.modules.get("telugu_book.app_enhancements")
        sys.modules["telugu_book.app_enhancements"] = fake_backend(self.calls)
        self.app = WebApp(Path(self.tmp.name) / "web-data")
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), self.app.handler_class())
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True)
        self.thread.start()
        # Two jobs: one done, one running (bulk-delete must skip it).
        self.done = self.app.manager.create_job(
            {}, {"type": "upload", "name": "gita.pdf", "title": "Gita"})
        self.done["status"] = "done"
        self.app.manager._save(self.done)
        self.running = self.app.manager.create_job(
            {}, {"type": "youtube", "name": "u", "title": "Running"})
        self.running["status"] = "running"
        self.app.manager._save(self.running)
        self.app.role_store.set_code("viewer", "VIEW-ERCO-DE12")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        if self._saved is None:
            sys.modules.pop("telugu_book.app_enhancements", None)
        else:
            sys.modules["telugu_book.app_enhancements"] = self._saved
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None, role=None):
        headers = dict(headers or {})
        if role:  # simulate a remote family device with a role cookie
            self.app._client_ip_override = "192.168.1.50"
            headers["Cookie"] = (
                "telugu_book_access=" + self.app.cookie_for_role(role))
        else:
            self.app._client_ip_override = None
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, dict(resp.getheaders()), data

    def json_req(self, method, path, payload=None, role=None):
        body = json.dumps(payload).encode() if payload is not None else None
        status, _, data = self.request(
            method, path, body=body, role=role,
            headers={"Content-Type": "application/json"})
        return status, json.loads(data or b"{}")

    # -- build / UI strings -------------------------------------------
    def test_build_bumped_and_shown(self):
        self.assertEqual(APP_BUILD, "2026-12-10.7-verse-correction-prefilter")
        self.assertIn(APP_BUILD, INDEX_HTML)

    def test_library_ui_present(self):
        for text in ('data-nav="library"', 'id="view-library"',
                     "Library — all your books", 'id="librarySearch"',
                     'id="libraryType"', 'id="libraryStatus"',
                     'id="libraryTag"', 'id="libraryCollection"',
                     'id="libraryFavorite"', "Bulk export selected",
                     "Bulk delete selected", "Possible duplicate",
                     "Edit tags", "/api/library", "/api/jobs/bulk-export",
                     "/api/jobs/bulk-delete"):
            self.assertIn(text, INDEX_HTML, text)

    def test_dashboard_and_settings_ui_present(self):
        for text in ("Library at a glance", "Recent activity",
                     "Storage usage", "Job history",
                     "Health diagnostics", "Run diagnostics",
                     "Backup &amp; Restore", "Download backup ZIP",
                     "Storage cleanup manager", "Clean selected",
                     "Model manager", "Test model",
                     "Presets &amp; templates",
                     "Save current settings as preset",
                     "Dark mode", "Font size", "Higher contrast",
                     "Enable completion notifications",
                     "Version &amp; local update check",
                     "no cloud update check",
                     "/api/analytics", "/api/storage", "/api/cleanup",
                     "/api/backup", "/api/restore", "/api/diagnostics",
                     "/api/presets", "/api/models/manager",
                     "/api/models/test"):
            self.assertIn(text, INDEX_HTML, text)

    def test_help_shortcuts_notifications_appearance_js(self):
        for text in ("Search help", "Onboarding checklist",
                     "Keyboard shortcuts", "shortcutModal",
                     "detectJobTransitions", "teluguBookNotify",
                     "teluguBookTheme", "teluguBookLastNewSettings",
                     "teluguBookLastScannedSettings", "captureSettings",
                     "applySettings", "data-editor-only",
                     "setCurrentRole"):
            self.assertIn(text, INDEX_HTML, text)

    def test_embedded_js_parses(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        js = INDEX_HTML.split("<script>")[1].split("</script>")[0]
        with tempfile.NamedTemporaryFile(
                "w", suffix=".js", delete=False) as fh:
            fh.write(js)
            path = fh.name
        result = subprocess.run([node, "--check", path],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    # -- endpoints: read paths -----------------------------------------
    def test_library_analytics_storage_diagnostics_presets_models(self):
        status, payload = self.json_req("GET", "/api/library?q=gita")
        self.assertEqual(status, 200)
        self.assertEqual([i["title"] for i in payload["items"]], ["Gita"])
        self.assertIn("duplicate_groups", payload)
        self.assertIn("meta", payload)
        for path, key in (("/api/analytics", "total_jobs"),
                          ("/api/storage", "total_bytes"),
                          ("/api/diagnostics", "checks"),
                          ("/api/presets", "presets"),
                          ("/api/models/manager", "models")):
            status, payload = self.json_req("GET", path)
            self.assertEqual(status, 200, path)
            self.assertIn(key, payload, path)

    def test_viewer_can_read_but_not_mutate(self):
        for path in ("/api/library", "/api/analytics", "/api/storage",
                     "/api/diagnostics", "/api/presets",
                     "/api/models/manager"):
            status, _ = self.json_req("GET", path, role="viewer")
            self.assertEqual(status, 200, path)
        # Bulk export is a download: viewer allowed.
        status, headers, data = self.request(
            "POST", "/api/jobs/bulk-export", role="viewer",
            body=json.dumps({"ids": [self.done["id"]]}).encode(),
            headers={"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertTrue(data.startswith(b"PK"))
        # Everything mutating / backup is editor/admin only.
        for method, path, payload in (
                ("GET", "/api/backup", None),
                ("GET", "/api/cleanup", None),
                ("POST", "/api/cleanup", {"categories": ["temp"]}),
                ("POST", "/api/restore", None),
                ("POST", "/api/presets",
                 {"name": "x", "kind": "new", "settings": {}}),
                ("POST", "/api/presets/delete",
                 {"name": "x", "kind": "new"}),
                ("POST", "/api/models/test", {"model": "gemma4:31b"}),
                ("POST", "/api/jobs/bulk-delete",
                 {"ids": [self.done["id"]]}),
                ("POST", f"/api/library/{self.done['id']}",
                 {"favorite": True})):
            status, _ = self.json_req(method, path, payload, role="viewer")
            self.assertEqual(status, 403, f"{method} {path}")
        self.assertIn(self.done["id"], self.app.manager.jobs)

    # -- endpoints: editor/admin paths ---------------------------------
    def test_editor_library_update_cleanup_presets(self):
        status, payload = self.json_req(
            "POST", f"/api/library/{self.done['id']}",
            {"tags": "gita, classic", "favorite": True,
             "collection": "classics"}, role="editor")
        self.assertEqual(status, 200)
        self.assertEqual(payload["tags"], ["gita", "classic"])
        status, payload = self.json_req("GET", "/api/cleanup", role="editor")
        self.assertEqual(status, 200)
        self.assertEqual(payload["candidates"][0]["id"], "temp")
        status, payload = self.json_req(
            "POST", "/api/cleanup", {"categories": ["temp"]}, role="editor")
        self.assertEqual(status, 200)
        status, _ = self.json_req(
            "POST", "/api/presets",
            {"name": "Mine", "kind": "scanned", "settings": {"a": 1}},
            role="editor")
        self.assertEqual(status, 200)
        status, _ = self.json_req(
            "POST", "/api/presets/delete",
            {"name": "Mine", "kind": "scanned"}, role="editor")
        self.assertEqual(status, 200)
        status, _, _ = self.request("DELETE", "/api/presets?name=Mine&kind=new",
                                 role="editor")
        self.assertEqual(status, 200)

    def test_backup_download_and_restore(self):
        status, headers, data = self.request("GET", "/api/backup")
        self.assertEqual(status, 200)
        self.assertTrue(data.startswith(b"PK"))
        self.assertIn("telugu-book-backup.zip",
                      headers.get("Content-Disposition", ""))
        # Restore refuses while a book is running.
        status, _, _ = self.request(
            "POST", "/api/restore", body=_zip_bytes(),
            headers={"Content-Type": "application/zip"})
        self.assertEqual(status, 409)
        self.running["status"] = "done"
        self.app.manager._save(self.running)
        status, _, data = self.request(
            "POST", "/api/restore", body=_zip_bytes(),
            headers={"Content-Type": "application/zip"})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(data)["restored"])
        status, _, _ = self.request(
            "POST", "/api/restore", body=b"not a zip",
            headers={"Content-Type": "application/zip"})
        self.assertEqual(status, 400)

    def test_bulk_delete_skips_running(self):
        status, payload = self.json_req(
            "POST", "/api/jobs/bulk-delete",
            {"ids": [self.done["id"], self.running["id"], "missing00000"]})
        self.assertEqual(status, 200)
        self.assertEqual(payload["deleted"], [self.done["id"]])
        self.assertEqual(set(payload["skipped"]),
                         {self.running["id"], "missing00000"})
        self.assertNotIn(self.done["id"], self.app.manager.jobs)
        self.assertIn(self.running["id"], self.app.manager.jobs)

    def test_model_test_uses_local_llm_with_timeout(self):
        fake_llm = mock.Mock()
        with mock.patch("telugu_book.web.LocalLLM",
                        return_value=fake_llm) as ctor, \
                mock.patch("telugu_book.web.generate_local",
                           return_value="OK") as gen:
            status, payload = self.json_req(
                "POST", "/api/models/test",
                {"model": "gemma4:31b", "timeout": 999})
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["reply"], "OK")
        self.assertEqual(ctor.call_args.kwargs["timeout"], 60)  # clamped
        self.assertEqual(gen.call_args.kwargs["max_tokens"], 16)


if __name__ == "__main__":
    unittest.main()
