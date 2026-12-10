import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import precheck
from telugu_book.job_queue import JobQueue
from telugu_book.roles import RoleStore, can, generate_code


class JobQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.queue = JobQueue(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_enqueue_dedupe_and_order(self):
        self.assertTrue(self.queue.enqueue("a" * 12))
        self.assertTrue(self.queue.enqueue("b" * 12))
        self.assertFalse(self.queue.enqueue("a" * 12))  # duplicate ignored
        self.assertEqual(self.queue.queued_ids(), ["a" * 12, "b" * 12])
        self.assertEqual(self.queue.next_queued(), "a" * 12)
        self.assertEqual(self.queue.position("b" * 12), 2)
        with self.assertRaises(ValueError):
            self.queue.enqueue("")

    def test_persistence_across_restart(self):
        for job in ("a", "b", "c"):
            self.queue.enqueue(job)
        self.assertEqual(self.queue.mark_started(), "a")
        restarted = JobQueue(self.dir)  # fresh instance = server restart
        self.assertEqual(restarted.order(), ["a", "b", "c"])
        self.assertEqual(restarted.running_id(), "a")
        self.assertEqual(restarted.queued_ids(), ["b", "c"])
        self.assertTrue((self.dir / "job-queue.json").is_file())

    def test_reorder_move_and_set_order(self):
        for job in ("a", "b", "c", "d"):
            self.queue.enqueue(job)
        self.assertTrue(self.queue.move_up("c"))
        self.assertEqual(self.queue.queued_ids(), ["a", "c", "b", "d"])
        self.assertTrue(self.queue.move("c", "down"))
        self.assertEqual(self.queue.queued_ids(), ["a", "b", "c", "d"])
        self.assertFalse(self.queue.move_up("a"))       # already first
        self.assertFalse(self.queue.move_down("missing"))
        # Unknown ids ignored; unmentioned jobs keep order at the end.
        self.assertEqual(self.queue.set_order(["d", "b", "nope", "d"]),
                         ["d", "b", "a", "c"])

    def test_cancel_only_queued_and_finish(self):
        for job in ("a", "b", "c"):
            self.queue.enqueue(job)
        self.assertTrue(self.queue.cancel("b"))
        self.assertFalse(self.queue.cancel("b"))
        self.assertEqual(self.queue.mark_started("a"), "a")
        self.assertFalse(self.queue.cancel("a"))  # running: stop, not cancel
        self.assertIsNone(self.queue.mark_started("c"))  # one at a time
        self.assertEqual(self.queue.mark_started("a"), "a")  # idempotent
        self.assertTrue(self.queue.mark_finished("a"))
        self.assertEqual(self.queue.mark_started(), "c")
        self.assertTrue(self.queue.mark_finished("c"))
        self.assertEqual(len(self.queue), 0)

    def test_prune_by_set_and_callback(self):
        for job in ("a", "b", "c", "d"):
            self.queue.enqueue(job)
        self.assertEqual(self.queue.prune({"a", "c"}), ["b", "d"])
        self.assertEqual(self.queue.queued_ids(), ["a", "c"])
        self.assertEqual(self.queue.prune(lambda j: j == "c"), ["a"])
        self.assertEqual(self.queue.queued_ids(), ["c"])

    def test_corrupt_file_starts_empty_and_is_kept(self):
        (self.dir / "job-queue.json").write_text("{not json")
        self.assertEqual(self.queue.queued_ids(), [])
        self.assertTrue(list(self.dir.glob("*.corrupt-*.json")))


class RolesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.store = RoleStore(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_verify_and_hash_not_plaintext(self):
        viewer = self.store.set_code("viewer")
        editor = self.store.set_code("editor", "ABCD-EFGH-JKMN")
        self.assertEqual(self.store.verify_code(viewer), "viewer")
        # Same normalisation as web.py: dashes/case do not matter.
        self.assertEqual(self.store.verify_code("abcdefghjkmn"), "editor")
        self.assertIsNone(self.store.verify_code("ZZZZ-ZZZZ-ZZZZ"))
        self.assertIsNone(self.store.verify_code(""))
        stored = (self.dir / "role-codes.json").read_text()
        self.assertNotIn(viewer, stored)
        self.assertNotIn("ABCDEFGHJKMN", stored)
        record = json.loads(stored)["codes"]["editor"]
        self.assertTrue(record["salt"] and record["hash"])
        # Survives restart.
        self.assertEqual(RoleStore(self.dir).verify_code(editor), "editor")

    def test_regenerate_clear_and_duplicate_rejected(self):
        old = self.store.set_code("viewer")
        new = self.store.regenerate_code("viewer")
        self.assertNotEqual(old, new)
        self.assertIsNone(self.store.verify_code(old))
        self.assertEqual(self.store.verify_code(new), "viewer")
        with self.assertRaises(ValueError):
            self.store.set_code("editor", new)  # same code, another role
        self.assertTrue(self.store.clear_code("viewer"))
        self.assertIsNone(self.store.verify_code(new))
        with self.assertRaises(ValueError):
            self.store.set_code("admin")  # localhost-only, no code
        with self.assertRaises(ValueError):
            self.store.set_code("viewer", "short")

    def test_migration_of_legacy_single_code_as_editor(self):
        legacy = self.dir / "access-code.json"
        legacy.write_text(json.dumps({"code": "WXYZ-2345-6789"}))
        store = RoleStore(self.dir)
        self.assertEqual(store.verify_code("WXYZ-2345-6789"), "editor")
        self.assertFalse(legacy.exists())  # plaintext removed
        self.assertNotIn("WXYZ23456789",
                         (self.dir / "role-codes.json").read_text())
        # A second store does not clobber the migrated code.
        self.assertEqual(RoleStore(self.dir).verify_code("wxyz23456789"),
                         "editor")

    def test_permissions(self):
        for action in ("view", "download", "chat", "search", "notes-read"):
            self.assertTrue(can("viewer", action), action)
            self.assertTrue(can("editor", action), action)
            self.assertTrue(can("admin", action), action)
        for action in ("start", "stop", "delete", "regenerate", "edit",
                       "settings", "create", "queue", "notes-write"):
            self.assertFalse(can("viewer", action), action)
            self.assertTrue(can("editor", action), action)
            self.assertTrue(can("admin", action), action)
        self.assertFalse(can("viewer", "manage-codes"))
        self.assertFalse(can("editor", "manage-codes"))
        self.assertTrue(can("admin", "manage-codes"))
        self.assertFalse(can(None, "view"))
        self.assertFalse(can("admin", "launch-missiles"))

    def test_resolve_role_loopback_is_admin(self):
        code = self.store.set_code("viewer")
        self.assertEqual(self.store.resolve_role("127.0.0.1"), "admin")
        self.assertEqual(self.store.resolve_role("::1"), "admin")
        self.assertEqual(self.store.resolve_role("192.168.1.50", code),
                         "viewer")
        self.assertIsNone(self.store.resolve_role("192.168.1.50", "nope"))
        self.assertRegex(generate_code(), r"^[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}$")


class PrecheckPdfTests(unittest.TestCase):
    def test_missing_file_and_missing_pymupdf_are_graceful(self):
        result = precheck.analyze_pdf("/nonexistent/book.pdf")
        self.assertFalse(result["ok"])
        self.assertTrue(result["warnings"])
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "x.pdf"
            pdf.write_bytes(b"%PDF-fake")
            with mock.patch.object(precheck, "_fitz", return_value=None):
                result = precheck.analyze_pdf(pdf)
            self.assertFalse(result["ok"])
            self.assertIn("PyMuPDF", result["error"])

    def test_synthetic_pdf_with_text_layer(self):
        fitz = precheck._fitz()
        if fitz is None:
            self.skipTest("PyMuPDF not installed")
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "book.pdf"
            doc = fitz.open()
            for page_no in range(1, 7):
                page = doc.new_page()
                lines = [f"Page {page_no} verse {v} text with enough "
                         f"letters to count as a real text layer here ||"
                         for v in range(1, 5)]
                page.insert_text((72, 72), "\n\n".join(lines))
            doc.save(pdf)
            doc.close()

            result = precheck.analyze_pdf(pdf)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["page_count"], 6)
            self.assertEqual(result["text_layer"], "good")
            self.assertEqual(result["text_layer_coverage"], 1.0)
            self.assertGreater(result["avg_chars_per_page"], 100)
            self.assertFalse(result["needs_ocr"])
            self.assertGreaterEqual(result["estimated_verses"], 20)
            # 4 verses/page -> 3 pages is about the 12-verse sample.
            self.assertEqual(result["sample_recommendation"]["page_spec"],
                             "1-3")
            subset = precheck.analyze_pdf(pdf, pages="2-3")
            self.assertEqual(subset["selected_pages"], [2, 3])
            self.assertLess(subset["estimated_verses"],
                            result["estimated_verses"])

    def test_scanned_pdf_without_text_warns_needs_ocr(self):
        fitz = precheck._fitz()
        if fitz is None:
            self.skipTest("PyMuPDF not installed")
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "scan.pdf"
            doc = fitz.open()
            for _ in range(3):
                doc.new_page()  # image-only page: no text at all
            doc.save(pdf)
            doc.close()
            result = precheck.analyze_pdf(pdf)
            self.assertTrue(result["ok"])
            self.assertEqual(result["text_layer"], "none")
            self.assertTrue(result["needs_ocr"])
            self.assertTrue(any("OCR" in w for w in result["warnings"]))
            self.assertGreater(result["estimated_verses"], 0)  # page guess


class PrecheckWebsiteAndTimeTests(unittest.TestCase):
    def test_website_blocks(self):
        blocks = [
            {"kind": "heading", "level": 1, "text": "Chapter One"},
            {"kind": "paragraph", "level": 0,
             "text": "First verse text here ॥ 1 ॥"},
            {"kind": "paragraph", "level": 0,
             "text": "Second verse text here ॥ 2 ॥"},
            {"kind": "heading", "level": 2, "text": "Chapter Two"},
            {"kind": "paragraph", "level": 0,
             "text": "A longer prose paragraph with plenty of words in it."},
        ]
        result = precheck.analyze_website_blocks(blocks)
        self.assertTrue(result["ok"])
        self.assertEqual(result["chapter_count"], 2)
        self.assertEqual(result["paragraph_count"], 3)
        self.assertEqual(result["estimated_verses"], 2)
        self.assertEqual(result["estimated_units"], 3)
        # Chapters-only input derives paragraphs.
        from_chapters = precheck.analyze_website_blocks(
            chapters=[{"heading": "One", "paragraphs": ["alpha text",
                                                         "beta text"]}])
        self.assertEqual(from_chapters["chapter_count"], 1)
        self.assertEqual(from_chapters["paragraph_count"], 2)
        empty = precheck.analyze_website_blocks([])
        self.assertFalse(empty["ok"])
        self.assertTrue(empty["warnings"])

    def test_estimate_time_monotonic_in_workers(self):
        estimates = [precheck.estimate_time(319, "gemma4:31b", workers=w)
                     for w in (1, 2, 4, 8, 16)]
        likely = [e["minutes_likely"] for e in estimates]
        self.assertEqual(likely, sorted(likely, reverse=True))
        self.assertLess(likely[-1], likely[0])
        for est in estimates:
            self.assertLessEqual(est["minutes_low"], est["minutes_likely"])
            self.assertLessEqual(est["minutes_likely"], est["minutes_high"])
            self.assertTrue(est["assumptions"])

    def test_estimate_time_moe_faster_than_dense_and_history(self):
        dense = precheck.estimate_time(100, "qwen3:32b-q4_K_M", workers=4)
        moe = precheck.estimate_time(100, "qwen3:30b-a3b-instruct-2507-q4_K_M",
                                     workers=4)
        self.assertEqual(dense["model_kind"], "dense")
        self.assertEqual(moe["model_kind"], "moe")
        self.assertEqual(moe["active_params_b"], 3)
        self.assertLess(moe["minutes_likely"], dense["minutes_likely"])
        history = precheck.estimate_time(100, "anything", workers=2,
                                         history_rate=2.0)
        self.assertEqual(history["basis"], "history")
        self.assertAlmostEqual(history["minutes_likely"],
                               100 / 2.0 / history["effective_workers"],
                               places=1)
        self.assertEqual(precheck.estimate_time(0)["minutes_likely"], 0)


if __name__ == "__main__":
    unittest.main()


class RunSlotWaitingVisibilityTests(unittest.TestCase):
    def test_waiting_for_previous_run_is_logged_not_silent(self):
        # Regression (2026-12-10): Resume was picked up by the queue
        # (Productivity showed Queued: 0) while the previous run still
        # held the run lock, so the job sat at "Queued" with no log.
        import threading
        from telugu_book.web import JobManager
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job({}, {"type": "upload",
                                          "name": "book.pdf"})
            job["progress"] = 38
            manager._run_lock.acquire()  # previous run still unwinding
            entered = threading.Event()

            def take_slot():
                with manager._run_slot(job):
                    entered.set()

            worker = threading.Thread(target=take_slot)
            worker.start()
            try:
                # The wait is announced before the slot is granted.
                for _ in range(100):
                    if "Waiting for the previous run" in job["detail"]:
                        break
                    threading.Event().wait(0.01)
                self.assertIn("Waiting for the previous run",
                              job["detail"])
                self.assertIn("do not click Stop/Resume again",
                              job["detail"])
                self.assertFalse(entered.is_set())
            finally:
                manager._run_lock.release()
            worker.join(timeout=5)
            self.assertTrue(entered.is_set())


class StaleQueueRecoveryTests(unittest.TestCase):
    """Regression (2026-12-10): 713-page job Resume queued twice and
    never started. A persisted "running" queue entry survived server
    quit; enqueue() deduped Resume against it, next_queued() skipped
    it, Productivity showed Queued: 0, and the queue loop exited
    silently on mark_started mismatch."""

    def _manager_with_job(self, tmp, runner=None, title="Book",
                          auto_start=False):
        from telugu_book.web import JobManager
        manager = JobManager(Path(tmp), pipeline_runner=runner,
                             auto_start_queue=auto_start)
        job = manager.create_job({"title": title},
                                 {"type": "upload", "name": "book.pdf"})
        (manager.job_dir(job["id"]) / "input.pdf").write_bytes(b"%PDF-fake")
        return manager, job

    @staticmethod
    def _wait_for(predicate, timeout=10.0):
        import time
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    def test_queue_recover_stale_running_preserves_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = JobQueue(Path(tmp))
            queue.enqueue("a")
            queue.enqueue("b")
            self.assertEqual(queue.mark_started("a"), "a")
            self.assertIsNone(queue.recover_stale_running("b"))
            self.assertEqual(queue.recover_stale_running(), "a")
            self.assertEqual(queue.queued_ids(), ["a", "b"])
            self.assertIsNone(queue.running_id())
            self.assertIsNone(queue.recover_stale_running())

    def test_restart_stale_running_queued_job_auto_starts(self):
        from telugu_book.web import JobManager
        ran = []

        def runner(config, progress_callback=None):
            ran.append(config.title)
            return {"verses_found": 0}

        with tempfile.TemporaryDirectory() as tmp:
            manager, job = self._manager_with_job(tmp, runner)
            manager.job_queue.enqueue(job["id"])
            self.assertEqual(
                manager.job_queue.mark_started(job["id"]), job["id"])
            job["status"] = "queued"  # Resume requested, then quit
            manager._save(job)
            # Relaunch: fresh manager, queue auto-start on.
            manager2 = JobManager(Path(tmp), pipeline_runner=runner)
            job2 = manager2.jobs[job["id"]]
            self.assertTrue(
                self._wait_for(lambda: job2["status"] == "done"),
                f"job stuck at {job2['status']}: {job2.get('detail')}")
            self.assertEqual(ran, ["Book"])  # exactly once
            self.assertEqual(len(manager2.job_queue), 0)
            messages = [e["message"] for e in manager2.events(job["id"])]
            self.assertTrue(any("Recovered stale queue entry" in m
                                for m in messages), messages)

    def test_restart_stale_running_interrupted_then_resume_works(self):
        from telugu_book.web import JobManager
        ran = []

        def runner(config, progress_callback=None):
            ran.append(config.title)
            return {"verses_found": 0}

        with tempfile.TemporaryDirectory() as tmp:
            manager, job = self._manager_with_job(tmp, runner)
            manager.job_queue.enqueue(job["id"])
            manager.job_queue.mark_started(job["id"])
            job["status"] = "running"  # mid-run when server stopped
            manager._save(job)
            manager2 = JobManager(Path(tmp), pipeline_runner=runner,
                                  auto_start_queue=False)
            job2 = manager2.jobs[job["id"]]
            self.assertEqual(job2["status"], "interrupted")
            self.assertEqual(len(manager2.job_queue), 0)  # not blocking
            manager2.resume(job2)
            self.assertTrue(
                self._wait_for(lambda: job2["status"] == "done"),
                f"job stuck at {job2['status']}: {job2.get('detail')}")
            self.assertEqual(ran, ["Book"])

    def test_resume_repairs_stale_running_in_same_process(self):
        ran = []

        def runner(config, progress_callback=None):
            ran.append(config.title)
            return {"verses_found": 0}

        with tempfile.TemporaryDirectory() as tmp:
            manager, job = self._manager_with_job(tmp, runner)
            manager.job_queue.enqueue(job["id"])
            manager.job_queue.mark_started(job["id"])
            job["status"] = "interrupted"
            manager._save(job)
            # Exact stuck state: Resume -> start() -> enqueue() used
            # to dedupe against the dead running entry and do nothing.
            manager.resume(job)
            self.assertTrue(
                self._wait_for(lambda: job["status"] == "done"),
                f"job stuck at {job['status']}: {job.get('detail')}")
            self.assertEqual(ran, ["Book"])
            messages = [e["message"] for e in manager.events(job["id"])]
            self.assertTrue(any("Recovered stale queue entry" in m
                                for m in messages), messages)

    def test_stale_running_does_not_block_job_queued_behind_it(self):
        ran = []

        def runner(config, progress_callback=None):
            ran.append(config.title)
            return {"verses_found": 0}

        with tempfile.TemporaryDirectory() as tmp:
            manager, first = self._manager_with_job(tmp, runner,
                                                    title="First")
            second = manager.create_job({"title": "Second"},
                                        {"type": "upload",
                                         "name": "book.pdf"})
            (manager.job_dir(second["id"]) / "input.pdf").write_bytes(
                b"%PDF-fake")
            manager.job_queue.enqueue(first["id"])
            manager.job_queue.enqueue(second["id"])
            manager.job_queue.mark_started(first["id"])
            first["status"] = "queued"
            second["status"] = "interrupted"
            manager._save(first)
            manager._save(second)
            manager.start(second)
            self.assertTrue(
                self._wait_for(lambda: second["status"] == "done"),
                f"second stuck at {second['status']}")
            self.assertEqual(ran, ["First", "Second"])  # order kept

    def test_live_running_job_not_double_started_pending_rerun(self):
        import threading
        entered = threading.Event()
        release = threading.Event()
        calls = []
        concurrent = {"now": 0, "max": 0}
        lock = threading.Lock()

        def runner(config, progress_callback=None):
            with lock:
                calls.append(config.title)
                concurrent["now"] += 1
                concurrent["max"] = max(concurrent["max"],
                                        concurrent["now"])
                first = len(calls) == 1
            if first:
                entered.set()
                release.wait(timeout=10)
            with lock:
                concurrent["now"] -= 1
            return {"verses_found": 0}

        with tempfile.TemporaryDirectory() as tmp:
            manager, job = self._manager_with_job(tmp, runner)
            manager.start(job)
            self.assertTrue(entered.wait(timeout=10))
            self.assertEqual(manager.job_queue.running_id(), job["id"])
            # Resume/start again while genuinely running: must not
            # recover the live entry or start a second copy, and the
            # request must not be lost when the run finishes.
            manager.start(job)
            self.assertEqual(manager.job_queue.running_id(), job["id"])
            self.assertEqual(len(calls), 1)
            self.assertIn("Waiting for the previous run", job["detail"])
            release.set()
            self.assertTrue(
                self._wait_for(
                    lambda: len(calls) == 2
                    and job["status"] == "done"),
                f"calls={calls} status={job['status']}")
            self.assertEqual(concurrent["max"], 1)  # one heavy job
