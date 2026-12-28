"""Local SQLite token telemetry DB.

Event-level append-only llm_calls in web-data/telemetry.db, books/runs
dimensions, daily rollups, exactly-once token_usage.json import,
chat separation, corrupt-DB quarantine + JSON fallback, and the
Settings summary/export surface.  No prompt/response text is stored.
"""
import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from telugu_book import APP_BUILD
from telugu_book.llm import LocalLLM
from telugu_book.telemetry import TelemetryDB
from telugu_book.token_usage import TokenUsageTracker, read_token_usage
from telugu_book.web import INDEX_HTML, JobManager


def _db(tmp) -> TelemetryDB:
    return TelemetryDB(Path(tmp) / "web-data" / "telemetry.db")


class SchemaTests(unittest.TestCase):
    def test_schema_migration_idempotent_and_pragmas(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _db(tmp)
            self.assertTrue(db.available)
            self.assertEqual(db.schema_version(), 1)
            self.assertTrue(db.integrity_ok())
            mode = db._conn.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
            fk = db._conn.execute("PRAGMA foreign_keys").fetchone()[0]
            self.assertEqual(fk, 1)
            tables = {r[0] for r in db._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({"books", "runs", "llm_calls", "imports",
                             "daily_rollups", "schema_migrations"}
                            <= tables)
            views = {r[0] for r in db._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view'")}
            self.assertTrue({"v_book_token_totals",
                             "v_library_token_totals",
                             "v_model_token_totals",
                             "v_stage_token_totals",
                             "v_daily_token_totals"} <= views)
            # Reopen: migration is a no-op, data survives.
            db.record_call("job1", "translation", "generation", "m",
                           10, 5)
            db2 = _db(tmp)
            self.assertEqual(db2.schema_version(), 1)
            self.assertEqual(
                db2.book_snapshot("job1")["translation"]["total_tokens"],
                15)
            # total_tokens is generated: it cannot disagree.
            row = db2._conn.execute(
                "SELECT prompt_tokens, output_tokens, total_tokens"
                " FROM llm_calls").fetchone()
            self.assertEqual(row[2], row[0] + row[1])

    def test_event_uuid_idempotent_no_double_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _db(tmp)
            self.assertTrue(db.record_call(
                "job1", "translation", "generation", "m", 100, 50,
                event_uuid="evt-1"))
            self.assertFalse(db.record_call(
                "job1", "translation", "generation", "m", 100, 50,
                event_uuid="evt-1"))
            snap = db.book_snapshot("job1")
            self.assertEqual(snap["translation"]["calls"], 1)
            self.assertEqual(snap["translation"]["total_tokens"], 150)


class RecordingTests(unittest.TestCase):
    def test_parallel_writers_thread_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _db(tmp)
            db.upsert_book("job1", title="Book", recorded=True,
                           history_complete=True)
            run = db.start_run("job1", build=APP_BUILD,
                               main_model="gemma4:31b", workers=8)

            def work(n):
                for i in range(50):
                    db.record_call(
                        "job1", "translation", "generation",
                        "gemma4:31b", 10, 5, run_id=run,
                        unit_type="verse", unit_ref=f"v{n}-{i}",
                        backend="ollama", eval_seconds=1.0)

            threads = [threading.Thread(target=work, args=(n,))
                       for n in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            db.finish_run(run, "done")
            snap = db.book_snapshot("job1")
            self.assertEqual(snap["translation"]["calls"], 400)
            self.assertEqual(snap["translation"]["total_tokens"], 6000)
            self.assertTrue(snap["history_complete"])
            run_row = db._rows("SELECT * FROM runs")[0]
            self.assertEqual(run_row["status"], "done")
            self.assertTrue(run_row["finished_at"])

    def test_aggregates_model_stage_daily_chat_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _db(tmp)
            db.record_call("job1", "translation", "generation",
                           "gemma4:31b", 1000, 500, backend="ollama")
            db.record_call("job1", "translation", "correction",
                           "qwen3:32b-q4_K_M", 200, 50, backend="ollama")
            db.record_call("job1", "chat", "chat", "gemma4:31b",
                           999, 999, backend="ollama")
            db.record_call("job2", "translation", "generation",
                           "gemma4:26b", 100, 100, backend="ollama")
            snap = db.book_snapshot("job1")
            self.assertEqual(snap["translation"]["total_tokens"], 1750)
            self.assertEqual(snap["chat"]["total_tokens"], 1998)
            self.assertEqual(
                snap["translation"]["by_model"]["gemma4:31b"]
                ["total_tokens"], 1500)
            self.assertEqual(
                snap["translation"]["by_stage"]["correction"]
                ["total_tokens"], 250)
            library = {r["category"]: r for r in db.library_totals()}
            self.assertEqual(library["translation"]["total_tokens"], 1950)
            self.assertEqual(library["translation"]["books"], 2)
            by_model = {(r["model"], r["category"]): r["total_tokens"]
                        for r in db.by_model()}
            self.assertEqual(by_model[("gemma4:31b", "translation")], 1500)
            self.assertEqual(by_model[("gemma4:31b", "chat")], 1998)
            by_stage = {(r["stage"], r["category"]): r["total_tokens"]
                        for r in db.by_stage("job1")}
            self.assertEqual(by_stage[("generation", "translation")], 1500)
            today = {r["category"]: r for r in db.today_totals()}
            self.assertEqual(today["translation"]["total_tokens"], 1950)
            daily = db.daily(7)
            self.assertTrue(any(r["category"] == "translation"
                                and r["total_tokens"] == 1950
                                for r in daily))
            per_unit = db.tokens_per_unit("job1", 10)
            self.assertEqual(per_unit["tokens_per_unit"], 175.0)
            summary = db.summary()
            self.assertTrue(summary["available"])
            self.assertEqual(summary["recorded_books"], 2)
            self.assertGreater(summary["db_size_bytes"], 0)

    def test_old_book_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _db(tmp)
            self.assertIsNone(db.book_snapshot("missing"))
            db.upsert_book("old", title="Old Book", recorded=False,
                           history_complete=False)
            snap = db.book_snapshot("old")
            self.assertFalse(snap["recorded"])
            self.assertEqual(snap["translation"]["total_tokens"], 0)


class ImportTests(unittest.TestCase):
    def _json_book(self, tmp, history_complete=False):
        checkpoint = Path(tmp) / "checkpoint"
        checkpoint.mkdir(parents=True)
        if not history_complete:
            # Prior checkpoint work: tracking starts mid-book.
            (checkpoint / "segmentation.json").write_text("{}")
        tracker = TokenUsageTracker(checkpoint, build="2026-12-16.1")
        tracker.record("translation", "generation", "gemma4:31b",
                       1000, 500)
        tracker.record("translation", "correction",
                       "qwen3:32b-q4_K_M", 200, 50)
        tracker.record("chat", "chat", "gemma4:31b", 90, 10)
        return checkpoint

    def test_import_json_exactly_once_flagged_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = self._json_book(tmp)
            db = _db(tmp)
            first = db.import_token_usage_json(
                "job1", checkpoint, build=APP_BUILD, title="Book")
            self.assertTrue(first["imported"])
            self.assertEqual(first["calls"], 3)
            second = db.import_token_usage_json(
                "job1", checkpoint, build=APP_BUILD, title="Book")
            self.assertFalse(second["imported"])
            snap = db.book_snapshot("job1")
            self.assertEqual(snap["translation"]["total_tokens"], 1750)
            self.assertEqual(snap["translation"]["calls"], 2)
            self.assertEqual(snap["chat"]["total_tokens"], 100)
            self.assertFalse(snap["history_complete"])
            rows = db.export_rows("job1")
            self.assertTrue(all(r["source"] == "json_import"
                                for r in rows))
            self.assertTrue(all(
                r["stage"] == "json_import_aggregate" for r in rows))
            # Live event after import adds on top, no double count.
            db.record_call("job1", "translation", "generation",
                           "gemma4:31b", 100, 50)
            self.assertEqual(
                db.book_snapshot("job1")["translation"]["total_tokens"],
                1900)
            # Re-import of the same JSON still a no-op.
            db.import_token_usage_json("job1", checkpoint,
                                       build=APP_BUILD)
            self.assertEqual(
                db.book_snapshot("job1")["translation"]["total_tokens"],
                1900)

    def test_reconcile_delta_when_json_ahead(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.mkdir(parents=True)
            db = _db(tmp)
            tracker = TokenUsageTracker(
                checkpoint, build=APP_BUILD, telemetry_db=db,
                job_id="job1", title="Book")
            tracker.record("translation", "generation", "m", 100, 50)
            # Simulate a DB write failure: JSON cache counts a call
            # the DB never saw.
            json_only = TokenUsageTracker(checkpoint, build=APP_BUILD)
            json_only.record("translation", "generation", "m", 40, 10)
            self.assertEqual(
                db.book_snapshot("job1")["translation"]["total_tokens"],
                150)
            report = db.import_token_usage_json(
                "job1", checkpoint, build=APP_BUILD)
            self.assertTrue(report["imported"])
            self.assertEqual(report["total_tokens"], 50)
            self.assertEqual(
                db.book_snapshot("job1")["translation"]["total_tokens"],
                200)
            sources = {r["source"] for r in db.export_rows("job1")}
            self.assertIn("json_reconcile", sources)

    def test_tracker_dual_write_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.mkdir(parents=True)
            db = _db(tmp)
            tracker = TokenUsageTracker(
                checkpoint, build=APP_BUILD, telemetry_db=db,
                job_id="job1", title="Book")
            tracker.record("translation", "generation", "m", 100, 50,
                           backend="ollama", unit_type="verse",
                           unit_ref="v1", eval_seconds=2.0)
            # Restart: fresh DB handle + tracker continues cumulative.
            db2 = _db(tmp)
            resumed = TokenUsageTracker(
                checkpoint, build=APP_BUILD, telemetry_db=db2,
                job_id="job1", title="Book")
            resumed.record("translation", "generation", "m", 10, 5)
            snap = resumed.snapshot()
            self.assertEqual(snap["translation"]["total_tokens"], 165)
            self.assertEqual(snap["translation"]["calls"], 2)
            # JSON cache agrees.
            self.assertEqual(
                read_token_usage(checkpoint)["translation"]
                ["total_tokens"], 165)
            rows = db2.export_rows("job1")
            self.assertEqual(rows[0]["unit_ref"], "v1")
            self.assertEqual(rows[0]["backend"], "ollama")


class CorruptFallbackTests(unittest.TestCase):
    def test_corrupt_db_quarantined_and_json_reimported(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.mkdir(parents=True)
            tracker = TokenUsageTracker(checkpoint, build=APP_BUILD)
            tracker.record("translation", "generation", "m", 100, 50)
            data_dir = Path(tmp) / "web-data"
            data_dir.mkdir(parents=True)
            (data_dir / "telemetry.db").write_bytes(
                b"this is not sqlite at all" * 100)
            db = TelemetryDB(data_dir / "telemetry.db")
            self.assertTrue(db.available)
            self.assertTrue(db.quarantined_path)
            self.assertTrue(Path(db.quarantined_path).exists())
            self.assertTrue(db.integrity_ok())
            # Tracker re-imports the JSON aggregate into the fresh DB.
            tracker2 = TokenUsageTracker(
                checkpoint, build=APP_BUILD, telemetry_db=db,
                job_id="job1", title="Book")
            self.assertEqual(
                tracker2.snapshot()["translation"]["total_tokens"], 150)
            # Checkpoints untouched.
            self.assertTrue((checkpoint / "token_usage.json").exists())


class LLMEventTests(unittest.TestCase):
    def test_llm_event_fields_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.mkdir(parents=True)
            db = _db(tmp)
            tracker = TokenUsageTracker(
                checkpoint, build=APP_BUILD, telemetry_db=db,
                job_id="job1", title="Book")
            llm = LocalLLM("ollama", "gemma4:31b",
                           "http://127.0.0.1:11434", retries=1)
            llm.usage_tracker = tracker
            llm.usage_stage = "generation"
            llm.set_usage_context("verse", "1.5")
            reply = {"message": {"content": "ok"},
                     "prompt_eval_count": 120, "eval_count": 30,
                     "eval_duration": 2_000_000_000}
            with mock.patch.object(llm, "_request", return_value=reply):
                self.assertEqual(llm.generate("s", "p"), "ok")
            row = db.export_rows("job1")[0]
            self.assertEqual(row["backend"], "ollama")
            self.assertEqual(row["unit_type"], "verse")
            self.assertEqual(row["unit_ref"], "1.5")
            self.assertEqual(row["status"], "success")
            self.assertEqual(row["eval_seconds"], 2.0)
            self.assertIsNotNone(row["duration_seconds"])
            self.assertEqual(row["build"], APP_BUILD)
            self.assertEqual(row["source"], "event")


class WebUITests(unittest.TestCase):
    def test_build_marker_and_settings_panel(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertIn("Token telemetry", INDEX_HTML)
        self.assertIn('data-settings-tab="telemetry"', INDEX_HTML)
        self.assertIn('id="telemetrySummary"', INDEX_HTML)
        self.assertIn("/api/telemetry/export.csv", INDEX_HTML)
        self.assertIn("/api/telemetry/export.json", INDEX_HTML)
        self.assertIn("Translation tokens", INDEX_HTML)  # cards unchanged

    def test_manager_public_summary_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp),
                                 pipeline_runner=lambda c, **k: {})
            job = manager.create_job(
                {"title": "Book", "output_name": "telugu-book"},
                {"type": "upload", "name": "book.pdf", "title": "Book"})
            # Brand-new book: honest Not recorded.
            self.assertFalse(
                manager.public(job)["token_usage"]["recorded"])
            checkpoint = manager._checkpoint_dir(job)
            checkpoint.mkdir(parents=True, exist_ok=True)
            tracker = TokenUsageTracker(
                checkpoint, build=APP_BUILD,
                telemetry_db=manager.telemetry, job_id=job["id"],
                title="Book")
            tracker.record("translation", "generation", "gemma4:31b",
                           400, 100)
            public = manager.public(job)
            self.assertEqual(
                public["token_usage"]["translation"]["total_tokens"], 500)
            summary = manager.telemetry_summary()
            self.assertTrue(summary["available"])
            self.assertEqual(
                summary["library"]["translation"]["total_tokens"], 500)
            self.assertEqual(summary["recorded_books"], 1)
            csv_body = manager.telemetry.export_csv().decode("utf-8")
            self.assertIn("event_uuid", csv_body)
            self.assertIn("gemma4:31b", csv_body)
            payload = json.loads(manager.telemetry.export_json())
            self.assertEqual(len(payload["llm_calls"]), 1)
            self.assertEqual(payload["books"][0]["job_id"], job["id"])
            # DB file lives under web-data (the manager data dir).
            self.assertTrue((Path(tmp) / "telemetry.db").exists())

    def test_manager_imports_existing_json_on_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp),
                                 pipeline_runner=lambda c, **k: {})
            job = manager.create_job(
                {"title": "Book", "output_name": "telugu-book"},
                {"type": "upload", "name": "book.pdf", "title": "Book"})
            checkpoint = manager._checkpoint_dir(job)
            checkpoint.mkdir(parents=True, exist_ok=True)
            # Previous build: JSON only, no DB rows.
            old = TokenUsageTracker(checkpoint, build="2026-12-16.1")
            old.record("translation", "generation", "gemma4:31b",
                       1000, 500)
            # Restart: startup sync imports exactly once.
            manager2 = JobManager(Path(tmp),
                                  pipeline_runner=lambda c, **k: {})
            job2 = manager2.jobs[job["id"]]
            self.assertEqual(
                manager2.public(job2)["token_usage"]["translation"]
                ["total_tokens"], 1500)
            manager3 = JobManager(Path(tmp),
                                  pipeline_runner=lambda c, **k: {})
            self.assertEqual(
                manager3.public(manager3.jobs[job["id"]])
                ["token_usage"]["translation"]["total_tokens"], 1500)


if __name__ == "__main__":
    unittest.main()
