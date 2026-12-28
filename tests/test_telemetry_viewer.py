"""Telemetry page: per-book sections + filtered API."""
import http.client
import json
import sys
import tempfile
import threading
import unittest
from datetime import date, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import APP_BUILD
from telugu_book.telemetry import TelemetryDB
from telugu_book.web import INDEX_HTML, WebApp


def seeded_db(tmp):
    db = TelemetryDB(Path(tmp) / "telemetry.db")
    db.upsert_book("old", title="Old Book")  # Not recorded
    db.upsert_book("book1", title="Varuna", source_language="sanskrit",
                   recorded=True, history_complete=False)
    db.upsert_book("book2", title="Gita", source_language="sanskrit",
                   recorded=True, history_complete=True)
    run = db.start_run("book1", build=APP_BUILD, operation="process",
                       main_model="gemma4:31b",
                       correction_model="qwen3:32b-q4_K_M", workers=4)
    today = date.today()
    def ts(days_ago):
        return (today - timedelta(days=days_ago)).isoformat() + "T10:00:00+0000"
    db.record_call("book1", "translation", "generation", "gemma4:31b",
                   100, 50, run_id=run, book_title="Varuna",
                   backend="ollama", duration_seconds=6, eval_seconds=5,
                   unit_type="verse", unit_ref="1.5", ts=ts(0))
    db.record_call("book1", "translation", "correction",
                   "qwen3:32b-q4_K_M", 40, 10, run_id=run,
                   book_title="Varuna", backend="ollama",
                   unit_type="page", unit_ref="12", ts=ts(2))
    db.record_call("book1", "chat", "chat", "gemma4:31b", 20, 5,
                   book_title="Varuna", ts=ts(0))
    db.record_call("book2", "translation", "generation", "gemma4:26b",
                   200, 100, book_title="Gita", status="truncated",
                   unit_type="verse", unit_ref="2.1", ts=ts(20))
    db.finish_run(run, "done")
    return db


class ViewerQueryTests(unittest.TestCase):
    def test_summary_periods_and_chat_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = seeded_db(tmp)
            v = db.viewer({})
            self.assertTrue(v["available"])
            self.assertEqual(v["summary"]["total_tokens"], 500)
            self.assertEqual(v["summary"]["prompt_tokens"], 340)
            self.assertEqual(v["summary"]["output_tokens"], 160)
            self.assertEqual(v["summary"]["calls"], 3)
            self.assertEqual(v["periods"]["today"]["total_tokens"], 150)
            self.assertEqual(v["periods"]["last_7_days"]["total_tokens"], 200)
            self.assertEqual(v["periods"]["last_30_days"]["total_tokens"], 500)
            self.assertEqual(v["category_totals"]["chat"]["total_tokens"], 25)
            self.assertEqual(v["summary"]["output_tokens_per_second"], 32.0)
            self.assertTrue(v["db"]["integrity_ok"])
            self.assertGreater(v["db"]["size_bytes"], 0)

    def test_filters_drilldown_and_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = seeded_db(tmp)
            v = db.viewer({"book": "book1"})
            self.assertEqual(v["summary"]["total_tokens"], 200)
            self.assertEqual(v["book_detail"]["book"]["title"], "Varuna")
            self.assertEqual(v["book_detail"]["book"]["history_label"],
                             "Since tracking started")
            self.assertEqual(len(v["runs"]), 1)
            self.assertEqual(v["runs"][0]["total_tokens"], 200)
            self.assertEqual(
                db.viewer({"model": "gemma4:26b"})["summary"]["total_tokens"],
                300)
            self.assertEqual(
                db.viewer({"stage": "correction"})["summary"]["total_tokens"],
                50)
            self.assertEqual(
                db.viewer({"status": "truncated"})["summary"]["calls"], 1)
            self.assertEqual(db.viewer({"q": "1.5"})["calls"]["total"], 1)
            self.assertEqual(db.viewer({"range": "today"})["summary"]
                             ["total_tokens"], 150)
            old = next(r for r in db.viewer({})["by_book"]
                       if r["job_id"] == "old")
            self.assertEqual(old["history_label"], "Not recorded")
            self.assertEqual(old["total_tokens"], 0)

    def test_book_sections_visual_payload_and_sort(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = seeded_db(tmp)
            sections = db.viewer({})["book_sections"]
            self.assertEqual([r["title"] for r in sections],
                             ["Gita", "Varuna", "Old Book"])
            varuna = sections[1]
            self.assertEqual(varuna["translation"]["total_tokens"], 200)
            self.assertEqual(varuna["translation"]["prompt_tokens"], 140)
            self.assertEqual(varuna["translation"]["output_tokens"], 60)
            self.assertEqual(varuna["translation"]["calls"], 2)
            self.assertEqual(
                varuna["translation"]["avg_tokens_per_call"], 100.0)
            self.assertEqual(
                varuna["translation"]["output_tokens_per_second"], 12.0)
            self.assertEqual(varuna["chat"]["total_tokens"], 25)
            self.assertEqual(
                [r["stage"] for r in varuna["by_stage"]],
                ["generation", "correction"])
            self.assertEqual(
                {r["model"] for r in varuna["by_model"]},
                {"gemma4:31b", "qwen3:32b-q4_K_M"})
            self.assertEqual(len(varuna["daily"]), 2)
            self.assertEqual(len(varuna["recent_calls"]), 2)
            self.assertEqual(len(varuna["runs"]), 1)
            self.assertEqual(varuna["share_percent"], 40.0)
            self.assertEqual(sections[2]["history_label"], "Not recorded")
            self.assertEqual(
                [r["title"] for r in
                 db.viewer({"book_sort": "name"})["book_sections"]],
                ["Gita", "Old Book", "Varuna"])
            self.assertEqual(
                db.viewer({"book_sort": "recent"})["book_sections"][0]
                ["title"], "Varuna")
            # Chat category filter does not replace the translation
            # headline in book sections; chat stays separate.
            chat_view = db.viewer({"category": "chat"})["book_sections"]
            chat_varuna = next(r for r in chat_view
                               if r["title"] == "Varuna")
            self.assertEqual(
                chat_varuna["translation"]["total_tokens"], 200)
            self.assertEqual(chat_varuna["chat"]["total_tokens"], 25)
            with self.assertRaises(ValueError):
                db.viewer({"book_sort": "bogus"})

    def test_pagination_sort_validation_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = seeded_db(tmp)
            page1 = db.viewer({"category": "all", "page_size": "5",
                               "sort": "total_tokens"})["calls"]
            self.assertEqual(page1["total"], 4)
            self.assertEqual(page1["items"][0]["total_tokens"], 300)
            # page_size is capped, page clamped
            capped = db.viewer({"page_size": "9999", "page": "99"})["calls"]
            self.assertEqual(capped["page_size"], 100)
            self.assertEqual(capped["page"], 1)
            for bad in ({"range": "year"}, {"category": "x"},
                        {"sort": "id;drop"}, {"from": "17-12-2026",
                                               "range": "custom"},
                        {"range": "custom", "from": "2026-12-17",
                         "to": "2026-12-01"}):
                with self.assertRaises(ValueError):
                    db.viewer(bad)
        with tempfile.TemporaryDirectory() as tmp:
            empty = TelemetryDB(Path(tmp) / "telemetry.db").viewer({})
            self.assertTrue(empty["available"])
            self.assertEqual(empty["summary"]["total_tokens"], 0)
            self.assertEqual(empty["calls"]["total"], 0)
            self.assertEqual(empty["by_book"], [])

    def test_filtered_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = seeded_db(tmp)
            csv_body = db.export_csv(params={"book": "book1"}).decode()
            self.assertIn("Varuna", csv_body)
            self.assertNotIn("Gita", csv_body)
            payload = json.loads(db.export_json(
                params={"category": "chat"}))
            self.assertEqual(payload["summary"]["total_tokens"], 25)
            self.assertEqual(len(payload["llm_calls"]), 1)
            self.assertEqual(payload["filters"]["category"], "chat")


class ViewerUiAndRoleTests(unittest.TestCase):
    def test_ui_markers(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        for marker in ('data-nav="telemetry"', 'id="view-telemetry"',
                       "Telemetry Viewer", 'id="telRange"', 'id="telBook"',
                       'id="telDailyChart"', 'id="telBooksTable"',
                       'id="telCallsTable"', 'id="telAutoRefresh"',
                       "openTelemetryForBook", "telDrillBook",
                       "Open Telemetry Viewer", "Export filtered CSV",
                       'id="telBookSections"', 'id="telBookSearch"',
                       'id="telBookSort"', "tel-book-section",
                       "renderTelBookSections", "data-book-section",
                       "tokens by book", "Filters, refresh",
                       "Library charts"):
            self.assertIn(marker, INDEX_HTML)

    def test_telemetry_is_separate_side_menu_not_tools_or_progress(self):
        nav = INDEX_HTML[INDEX_HTML.index('<nav class="menu"'):
                         INDEX_HTML.index("</nav>")]
        self.assertIn('<div class="navgroup">Telemetry</div>', nav)
        telemetry_at = nav.index('data-nav="telemetry"')
        self.assertLess(nav.index('data-nav="log"'), telemetry_at)
        self.assertLess(telemetry_at, nav.index('data-nav="new"'))
        tools = nav[nav.index('id="toolsNav"'):]
        self.assertNotIn('data-nav="telemetry"', tools)
        # Book sections dominate: they precede advanced filters/tables.
        page = INDEX_HTML[INDEX_HTML.index('id="view-telemetry"'):]
        self.assertLess(page.index('id="telBookSections"'),
                        page.index('id="telAdvancedFilters"'))
        self.assertLess(page.index('id="telBookSections"'),
                        page.index('id="telDetailTables"'))

    def test_api_viewer_role_reads_but_cannot_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = WebApp(Path(tmp) / "web-data")
            app.role_store.set_code("viewer", "VIEW-ERCO-DE12")
            job = app.manager.create_job(
                {"title": "Book", "output_name": "telugu-book"},
                {"type": "upload", "name": "book.pdf", "title": "Book"})
            app.manager.telemetry.record_call(
                job["id"], "translation", "generation", "gemma4:31b",
                100, 50, book_title="Book", unit_type="verse",
                unit_ref="1.1")
            server = ThreadingHTTPServer(("127.0.0.1", 0),
                                         app.handler_class())
            thread = threading.Thread(target=server.serve_forever,
                                      daemon=True)
            thread.start()
            try:
                def request(path, role=None):
                    headers = {}
                    if role:
                        app._client_ip_override = "192.168.1.50"
                        headers["Cookie"] = (
                            "telugu_book_access="
                            + app.cookie_for_role(role))
                    else:
                        app._client_ip_override = None
                    conn = http.client.HTTPConnection(
                        "127.0.0.1", server.server_address[1], timeout=10)
                    conn.request("GET", path, headers=headers)
                    resp = conn.getresponse()
                    data = resp.read()
                    conn.close()
                    return resp.status, data

                status, data = request(
                    "/api/telemetry/viewer?book=" + job["id"],
                    role="viewer")
                self.assertEqual(status, 200)
                payload = json.loads(data)
                self.assertEqual(
                    payload["viewer"]["summary"]["total_tokens"], 150)
                sections = payload["viewer"]["book_sections"]
                self.assertEqual(len(sections), 1)
                self.assertEqual(
                    sections[0]["translation"]["total_tokens"], 150)
                self.assertEqual(sections[0]["cover_url"], "")
                self.assertEqual(payload["role"], "viewer")
                for path in ("/api/telemetry/calls", "/api/telemetry/books",
                             "/api/telemetry/runs"):
                    status, _ = request(path, role="viewer")
                    self.assertEqual(status, 200, path)
                status, _ = request("/api/telemetry/export.csv",
                                    role="viewer")
                self.assertEqual(status, 403)
                status, data = request(
                    "/api/telemetry/export.csv?book=" + job["id"])
                self.assertEqual(status, 200)
                self.assertIn(b"gemma4:31b", data)
                status, _ = request("/api/telemetry/viewer?range=year")
                self.assertEqual(status, 400)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
