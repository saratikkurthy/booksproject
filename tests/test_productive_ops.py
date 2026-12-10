import csv
import hashlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from telugu_book import productive_ops as po

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


def make_job(job_id="job1", title="Varuna Purana", status="done", **extra):
    job = {
        "id": job_id,
        "title": title,
        "status": status,
        "source_type": "upload",
        "source_name": "varuna.pdf",
        "source_url": "",
        "progress": 100.0 if status == "done" else 40.0,
        "options": {"conversion_mode": "book", "images": True},
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-08T11:00:00+00:00",
        "report": {"verses_found": 319, "failed_verses": 0,
                   "unreadable_verses": 0, "quality_flagged_verses": 0,
                   "images_generated_or_reused": 26, "total_pages": 210},
        "file_sizes": {"input_pdf_bytes": 12_000_000, "total_pages": 210},
        "downloads": [{"name": "varuna.pdf"}, {"name": "varuna.docx"}],
    }
    job.update(extra)
    return job


class BulkMetadataTests(unittest.TestCase):
    def test_validate_normalizes_and_warns(self):
        check = po.validate_bulk_metadata_update(
            {"add_tags": [" Purana ", "purana", ""], "favorite": True},
            ["job1", "job1", "job2"])
        self.assertTrue(check["valid"], check["errors"])
        self.assertEqual(check["normalized"]["job_ids"], ["job1", "job2"])
        self.assertEqual(check["normalized"]["add_tags"], ["Purana"])
        self.assertEqual(check["normalized"]["favorite"], True)
        self.assertIsNone(check["normalized"]["tags"])
        self.assertTrue(check["warnings"])

    def test_validate_rejects_bad_updates(self):
        cases = [
            ({"tags": ["x"]}, None),                       # no ids
            ({"tags": ["x"]}, []),                         # empty selection
            ({"tags": ["x"]}, ["../escape"]),              # bad id
            ({"unknown": 1, "favorite": True}, ["job1"]),  # unknown field
            ({"favorite": "yes"}, ["job1"]),               # non-bool
            ({"tags": ["x"], "add_tags": ["y"]}, ["job1"]),  # conflict
            ({"collection": "Shelf", "clear_collection": True}, ["job1"]),
            ({"tags": ["x" * 65]}, ["job1"]),              # tag too long
            ({"tags": [f"t{i}" for i in range(51)]}, ["job1"]),
            ({}, ["job1"]),                                # nothing to do
            ("not-a-dict", ["job1"]),
        ]
        for update, ids in cases:
            with self.subTest(update=update, ids=ids):
                check = po.validate_bulk_metadata_update(update, ids)
                self.assertFalse(check["valid"])
                self.assertTrue(check["errors"])

    def test_apply_add_remove_tags_without_mutating_input(self):
        jobs = [make_job("job1", tags=["Purana", "Daily"], favorite=False,
                         collection="Old"),
                make_job("job2", title="Other"),
                make_job("job3", title="Untouched")]
        result = po.apply_bulk_metadata_update(
            jobs,
            {"add_tags": ["Family"], "remove_tags": ["daily"],
             "favorite": True, "collection": " Family  shelf "},
            ["job1", "job2", "missing"], now=NOW)
        self.assertEqual(result["updated_ids"], ["job1", "job2"])
        self.assertEqual(result["missing_ids"], ["missing"])
        first = result["jobs"][0]
        self.assertEqual(first["tags"], ["Purana", "Family"])
        self.assertTrue(first["favorite"])
        self.assertEqual(first["collection"], "Family shelf")
        self.assertEqual(first["library"]["updated_at"],
                         "2026-12-09T12:00:00+00:00")
        self.assertEqual(result["jobs"][2].get("tags"), None)
        # Originals untouched.
        self.assertEqual(jobs[0]["tags"], ["Purana", "Daily"])
        self.assertNotIn("library", jobs[0])
        self.assertTrue(result["changes"][0]["changed"])

    def test_apply_replace_and_clear(self):
        jobs = [make_job("job1", library={"tags": ["A"], "favorite": True,
                                          "collection": "Shelf",
                                          "updated_at": "x"})]
        result = po.apply_bulk_metadata_update(
            jobs, {"job_ids": ["job1"], "tags": [],
                   "clear_collection": True}, now=NOW)
        self.assertEqual(result["jobs"][0]["tags"], [])
        self.assertEqual(result["jobs"][0]["collection"], "")
        self.assertTrue(result["jobs"][0]["favorite"])  # untouched field

    def test_apply_raises_with_all_errors(self):
        with self.assertRaises(ValueError):
            po.apply_bulk_metadata_update([make_job()], {"favorite": "yes"},
                                          ["job1"])

    def test_apply_to_library_meta_creates_records(self):
        meta = {"jobs": {"job1": {"tags": ["A"], "favorite": False,
                                  "collection": "", "updated_at": ""}}}
        result = po.apply_bulk_metadata_to_library_meta(
            meta, {"add_tags": ["B"], "favorite": True},
            ["job1", "job2"], now=NOW)
        self.assertEqual(result["created_ids"], ["job2"])
        self.assertEqual(result["meta"]["job1"]["tags"], ["A", "B"])
        self.assertEqual(result["meta"]["job2"]["tags"], ["B"])
        self.assertTrue(result["meta"]["job2"]["favorite"])
        self.assertEqual(meta["jobs"]["job1"]["tags"], ["A"])  # unmutated


class SmartCollectionTests(unittest.TestCase):
    def test_classify_each_collection(self):
        recent = make_job("a")
        self.assertEqual(po.classify_job(recent, now=NOW), ["recent"])

        old_unfinished = make_job(
            "b", status="interrupted",
            updated_at="2026-01-01T00:00:00+00:00",
            created_at="2026-01-01T00:00:00+00:00")
        self.assertEqual(po.classify_job(old_unfinished, now=NOW),
                         ["unfinished"])

        flagged = make_job("c", report={"quality_flagged_verses": 3,
                                        "images_generated_or_reused": 5})
        self.assertIn("flagged", po.classify_job(flagged, now=NOW))
        failed = make_job("c2", report={"failed_verses": 2,
                                        "images_generated_or_reused": 5})
        self.assertIn("flagged", po.classify_job(failed, now=NOW))

        large_by_size = make_job(
            "d", file_sizes={"input_pdf_bytes": 90 * 1024 * 1024})
        self.assertIn("large", po.classify_job(large_by_size, now=NOW))
        large_by_pages = make_job(
            "e", file_sizes={"input_pdf_bytes": 10, "total_pages": 900})
        self.assertIn("large", po.classify_job(large_by_pages, now=NOW))

        no_images = make_job("f", report={"images_generated_or_reused": 0})
        self.assertIn("no-images", po.classify_job(no_images, now=NOW))
        images_off = make_job("g", report={},
                              options={"conversion_mode": "book",
                                       "images": False})
        self.assertIn("no-images", po.classify_job(images_off, now=NOW))

    def test_no_images_not_claimed_when_unknown_or_unfinished_or_scanned(self):
        unknown = make_job("a", report={})
        self.assertNotIn("no-images", po.classify_job(unknown, now=NOW))
        running = make_job("b", status="running",
                           report={"images_generated_or_reused": 0})
        self.assertNotIn("no-images", po.classify_job(running, now=NOW))
        scanned = make_job("c", source_type="scanned",
                           options={"conversion_mode": "telugu-text"},
                           report={"images_generated_or_reused": 0})
        self.assertNotIn("no-images", po.classify_job(scanned, now=NOW))

    def test_smart_collections_counts_and_recent_order(self):
        jobs = [
            make_job("old", updated_at="2026-12-02T00:00:00+00:00"),
            make_job("new", updated_at="2026-12-09T00:00:00+00:00"),
            make_job("stale", updated_at="2026-01-01T00:00:00+00:00",
                     created_at="2026-01-01T00:00:00+00:00",
                     status="failed"),
        ]
        result = po.smart_collections(jobs, now=NOW)
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["collections"]["recent"]["job_ids"],
                         ["new", "old"])
        self.assertEqual(result["counts"]["unfinished"], 1)
        self.assertEqual(set(result["counts"]), set(po.SMART_COLLECTION_NAMES))
        with_jobs = po.smart_collections(jobs, now=NOW, include_jobs=True)
        self.assertEqual(with_jobs["collections"]["recent"]["jobs"][0]["id"],
                         "new")


class InboxScanTests(unittest.TestCase):
    def _write(self, path, data=b"%PDF-fake", mtime=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path

    def test_missing_folder_and_non_directory(self):
        with tempfile.TemporaryDirectory() as td:
            missing = po.scan_inbox_folder(Path(td) / "nope")
            self.assertFalse(missing["exists"])
            self.assertEqual(missing["files"], [])
            a_file = self._write(Path(td) / "book.pdf")
            not_dir = po.scan_inbox_folder(a_file)
            self.assertTrue(not_dir["exists"])
            self.assertFalse(not_dir["is_dir"])

    def test_scan_filters_and_sorts_newest_first(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = NOW.timestamp()
            self._write(root / "old.pdf", b"12345", base - 1000)
            self._write(root / "new.PDF", b"1234567", base - 10)
            self._write(root / "notes.txt", b"hi", base)
            self._write(root / ".hidden.pdf", b"123", base)
            self._write(root / "empty.pdf", b"", base)
            self._write(root / "sub" / "nested.pdf", b"1234", base)
            result = po.scan_inbox_folder(root, now=NOW)
            self.assertEqual([f["name"] for f in result["files"]],
                             ["new.PDF", "old.pdf"])
            self.assertEqual(result["new_count"], 2)
            self.assertEqual(result["skipped_non_pdf_count"], 1)
            reasons = {s["reason"] for s in result["skipped"]}
            self.assertEqual(reasons, {"hidden", "empty"})
            recursive = po.scan_inbox_folder(root, recursive=True, now=NOW)
            self.assertIn("nested.pdf",
                          [f["name"] for f in recursive["files"]])

    def test_scan_skips_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = self._write(root / "real.pdf", b"12345")
            try:
                (root / "link.pdf").symlink_to(target)
            except OSError:
                self.skipTest("symlinks unavailable")
            result = po.scan_inbox_folder(root, now=NOW)
            self.assertEqual([f["name"] for f in result["files"]],
                             ["real.pdf"])
            self.assertIn({"path": str(root / "link.pdf"),
                           "reason": "symlink"}, result["skipped"])

    def test_dedupe_by_hash_and_known(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = b"same-content"
            self._write(root / "a.pdf", data, NOW.timestamp() - 100)
            self._write(root / "copy.pdf", data, NOW.timestamp() - 50)
            self._write(root / "other.pdf", b"different!", NOW.timestamp())
            result = po.scan_inbox_folder(root, hash_files=True, now=NOW)
            by_name = {f["name"]: f for f in result["files"]}
            self.assertEqual(by_name["a.pdf"]["sha256"],
                             hashlib.sha256(data).hexdigest())
            self.assertTrue(by_name["a.pdf"]["is_new"])
            self.assertFalse(by_name["copy.pdf"]["is_new"])
            self.assertEqual(by_name["copy.pdf"]["duplicate_reason"], "sha256")
            self.assertTrue(by_name["copy.pdf"]["duplicate_of"]
                            .endswith("a.pdf"))
            # A second scan knowing the first scan's files: nothing new.
            again = po.scan_inbox_folder(root, hash_files=True,
                                         known=result["files"], now=NOW)
            self.assertEqual(again["new_count"], 0)

    def test_dedupe_by_size_mtime_and_possible_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stamp = NOW.timestamp() - 500
            self._write(root / "a.pdf", b"12345", stamp)
            self._write(root / "b.pdf", b"67890", stamp)       # size+mtime
            self._write(root / "c.pdf", b"abcde", stamp + 60)  # size only
            result = po.scan_inbox_folder(root, now=NOW)
            by_name = {f["name"]: f for f in result["files"]}
            self.assertEqual(by_name["b.pdf"]["duplicate_reason"],
                             "size_mtime")
            self.assertFalse(by_name["b.pdf"]["is_new"])
            self.assertIsNone(by_name["c.pdf"]["duplicate_of"])
            self.assertTrue(by_name["c.pdf"]["possible_duplicate_of"])
            self.assertTrue(by_name["c.pdf"]["is_new"])

    def test_known_path_and_settling_and_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            known = self._write(root / "known.pdf", b"123",
                                NOW.timestamp() - 1000)
            self._write(root / "fresh.pdf", b"4567", NOW.timestamp() - 5)
            self._write(root / "extra.pdf", b"89", NOW.timestamp() - 900)
            result = po.scan_inbox_folder(
                root, known=[str(known)], min_age_seconds=60, now=NOW)
            by_name = {f["name"]: f for f in result["files"]}
            self.assertEqual(by_name["known.pdf"]["duplicate_reason"],
                             "known_path")
            self.assertTrue(by_name["fresh.pdf"]["settling"])
            self.assertFalse(by_name["fresh.pdf"]["is_new"])
            capped = po.scan_inbox_folder(root, max_files=1, now=NOW)
            self.assertEqual(capped["total"], 1)
            self.assertTrue(capped["truncated"])


class ScheduleTests(unittest.TestCase):
    def test_parse_time_of_day(self):
        self.assertEqual(po.parse_time_of_day("22:00").hour, 22)
        self.assertEqual(po.parse_time_of_day(7).hour, 7)
        for bad in ("25:00", "7pm", "", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                po.parse_time_of_day(bad)

    def test_overnight_window(self):
        # 2026-12-09 is a Wednesday.
        wed = datetime(2026, 12, 9)
        self.assertTrue(po.is_within_schedule_window(
            wed.replace(hour=22), "22:00", "07:00"))
        self.assertTrue(po.is_within_schedule_window(
            wed.replace(hour=3), "22:00", "07:00"))
        self.assertFalse(po.is_within_schedule_window(
            wed.replace(hour=7), "22:00", "07:00"))   # end exclusive
        self.assertFalse(po.is_within_schedule_window(
            wed.replace(hour=12), "22:00", "07:00"))

    def test_daytime_and_all_day_windows(self):
        noon = datetime(2026, 12, 9, 12, 0)
        self.assertTrue(po.is_within_schedule_window(noon, "09:00", "17:00"))
        self.assertFalse(po.is_within_schedule_window(noon, "13:00", "17:00"))
        self.assertTrue(po.is_within_schedule_window(noon, "00:00", "00:00"))

    def test_weekdays_belong_to_window_start_day(self):
        # Monday 2026-12-07 22:00 -> Tuesday 07:00.
        mon_night = datetime(2026, 12, 7, 23, 0)
        tue_early = datetime(2026, 12, 8, 3, 0)
        mon_early = datetime(2026, 12, 7, 3, 0)
        self.assertTrue(po.is_within_schedule_window(
            mon_night, "22:00", "07:00", weekdays=["mon"]))
        self.assertTrue(po.is_within_schedule_window(
            tue_early, "22:00", "07:00", weekdays=[0]))
        self.assertFalse(po.is_within_schedule_window(
            mon_early, "22:00", "07:00", weekdays=[0]))

    def test_next_transition_and_status(self):
        noon = datetime(2026, 12, 9, 12, 0)
        transition = po.next_schedule_transition(noon, "22:00", "07:00")
        self.assertFalse(transition["in_window"])
        self.assertEqual(transition["next_change_at"],
                         "2026-12-09T22:00:00")
        self.assertEqual(transition["seconds_until"], 10 * 3600)
        night = po.next_schedule_transition(
            datetime(2026, 12, 9, 23, 0), "22:00", "07:00")
        self.assertTrue(night["in_window"])
        self.assertEqual(night["next_change_at"], "2026-12-10T07:00:00")
        always = po.next_schedule_transition(noon, "00:00", "00:00")
        self.assertIsNone(always["next_change_at"])
        status = po.schedule_status(noon, "22:00", "07:00", enabled=False)
        self.assertTrue(status["in_window"])  # disabled never blocks
        self.assertTrue(status["overnight"])

    def test_queue_pause_resume_schedule(self):
        state = po.default_queue_state()
        self.assertTrue(po.queue_can_run(state)["can_run"])
        paused = po.pause_queue(state, reason="family time", now=NOW)
        self.assertFalse(state["paused"])  # input untouched
        verdict = po.queue_can_run(paused, now=NOW)
        self.assertFalse(verdict["can_run"])
        self.assertEqual(verdict["reasons"], ["paused"])
        resumed = po.resume_queue(paused, now=NOW)
        self.assertTrue(po.queue_can_run(resumed, now=NOW)["can_run"])
        self.assertEqual(resumed["pause_reason"], "")

        scheduled = po.set_queue_schedule(
            resumed, enabled=True, start="22:00", end="07:00",
            weekdays=["mon", "tue", "wed", "thu", "fri"])
        noon = datetime(2026, 12, 9, 12, 0)  # Wednesday noon
        verdict = po.queue_can_run(scheduled, now=noon)
        self.assertFalse(verdict["can_run"])
        self.assertEqual(verdict["reasons"], ["outside_schedule_window"])
        self.assertEqual(verdict["next_change_at"], "2026-12-09T22:00:00")
        self.assertTrue(po.queue_can_run(
            scheduled, now=datetime(2026, 12, 9, 23, 0))["can_run"])
        with self.assertRaises(ValueError):
            po.set_queue_schedule(scheduled, start="25:00")

    def test_corrupt_schedule_fails_closed(self):
        verdict = po.queue_can_run(
            {"paused": False,
             "schedule": {"enabled": True, "start": "bogus", "end": "07:00"}},
            now=NOW)
        self.assertFalse(verdict["can_run"])
        self.assertIn("invalid_schedule", verdict["reasons"])


class ResourceTests(unittest.TestCase):
    def test_format_bytes(self):
        self.assertEqual(po.format_bytes(512), "512 B")
        self.assertEqual(po.format_bytes(1536), "1.5 KB")
        self.assertEqual(po.format_bytes(5 * 1024 ** 3), "5.0 GB")
        self.assertEqual(po.format_bytes(None), "unknown")

    def test_parse_meminfo_and_vm_stat(self):
        parsed = po.parse_meminfo(
            "MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\n")
        self.assertEqual(parsed["total_bytes"], 65536000 * 1024)
        self.assertEqual(parsed["available_bytes"], 32768000 * 1024)
        vm = po.parse_vm_stat(
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                               100.\n"
            "Pages inactive:                           200.\n"
            "Pages speculative:                         50.\n")
        self.assertEqual(vm["available_bytes"], 350 * 16384)

    def test_low_disk_warning_thresholds(self):
        self.assertIsNone(po.low_disk_warning(
            {"free_bytes": 100 * 1024 ** 3, "total_bytes": 500 * 1024 ** 3}))
        warning = po.low_disk_warning(
            {"free_bytes": 1024 ** 3, "total_bytes": 500 * 1024 ** 3})
        self.assertIn("Low disk space", warning)
        percent_only = po.low_disk_warning(
            {"free_bytes": 20 * 1024 ** 3, "total_bytes": 1000 * 1024 ** 3})
        self.assertIsNotNone(percent_only)  # 2% free
        self.assertIsNone(po.low_disk_warning({}))
        self.assertIsNone(po.low_disk_warning(None))

    def test_snapshot_with_injected_ollama_and_meminfo(self):
        with tempfile.TemporaryDirectory() as td:
            snapshot = po.resource_snapshot(
                td,
                ollama_fetcher=lambda: {"models": [
                    {"name": "gemma4:31b", "size": 20_000_000_000,
                     "size_vram": 19_000_000_000,
                     "expires_at": "2026-12-09T13:00:00Z"},
                    {"model": "qwen3:32b-q4_K_M", "size": 21_000_000_000},
                    {"bogus": True},
                ]},
                meminfo_text="MemTotal: 65536000 kB\n"
                             "MemAvailable: 32768000 kB\n",
                now=NOW)
            self.assertEqual(snapshot["checked_at"],
                             "2026-12-09T12:00:00+00:00")
            self.assertGreater(snapshot["disk"]["total_bytes"], 0)
            self.assertEqual(snapshot["memory"]["used_percent"], 50.0)
            self.assertEqual(snapshot["memory"]["source"], "/proc/meminfo")
            self.assertTrue(snapshot["ollama"]["available"])
            self.assertEqual(snapshot["ollama"]["count"], 2)
            self.assertEqual(snapshot["ollama"]["models"][0]["name"],
                             "gemma4:31b")
            self.assertIsInstance(snapshot["cpu"]["cpu_count"], int)

    def test_snapshot_ollama_unchecked_and_failing(self):
        with tempfile.TemporaryDirectory() as td:
            unchecked = po.resource_snapshot(td, now=NOW)
            self.assertFalse(unchecked["ollama"]["checked"])
            self.assertIsNone(unchecked["ollama"]["available"])

            def boom():
                raise RuntimeError("connection refused")
            failed = po.resource_snapshot(td, ollama_fetcher=boom, now=NOW)
            self.assertFalse(failed["ollama"]["available"])
            self.assertIn("connection refused", failed["ollama"]["error"])

    def test_snapshot_missing_path_uses_ancestor(self):
        with tempfile.TemporaryDirectory() as td:
            snapshot = po.resource_snapshot(Path(td) / "gone" / "deeper",
                                            now=NOW)
            self.assertEqual(snapshot["disk"]["path"], td)
            self.assertIsNotNone(snapshot["disk"]["free_bytes"])


class BackupTests(unittest.TestCase):
    def test_filename_round_trip(self):
        name = po.backup_filename(datetime(2026, 12, 9, 22, 30, 5))
        self.assertEqual(name, "telugu-book-backup-20261209-223005.zip")
        parsed = po.parse_backup_timestamp(name)
        self.assertEqual((parsed.hour, parsed.minute, parsed.second),
                         (22, 30, 5))
        iso = po.parse_backup_timestamp(
            "telugu-book-backup-2026-12-09_22-30-00.zip")
        self.assertEqual(iso.day, 9)
        self.assertIsNone(po.parse_backup_timestamp("book.pdf"))

    def test_backup_due(self):
        self.assertTrue(po.backup_due(None, now=NOW)["due"])
        self.assertEqual(po.backup_due(None, now=NOW)["reason"], "never")
        self.assertTrue(po.backup_due("garbage", now=NOW)["due"])
        recent = po.backup_due(NOW - timedelta(hours=2), now=NOW,
                               interval_hours=24)
        self.assertFalse(recent["due"])
        self.assertEqual(recent["reason"], "not_due_yet")
        overdue = po.backup_due(NOW - timedelta(hours=30), now=NOW,
                                interval_hours=24)
        self.assertTrue(overdue["due"])
        self.assertEqual(overdue["overdue_seconds"], 6 * 3600)
        future = po.backup_due(NOW + timedelta(days=1), now=NOW)
        self.assertFalse(future["due"])
        disabled = po.backup_due(None, now=NOW, enabled=False)
        self.assertFalse(disabled["due"])
        with self.assertRaises(ValueError):
            po.backup_due(None, now=NOW, interval_hours=0)

    def _backups(self, days_ago_list):
        return [f"telugu-book-backup-{(NOW - timedelta(days=d)):%Y%m%d-%H%M%S}.zip"
                for d in days_ago_list]

    def test_prune_by_count_keeps_newest(self):
        files = self._backups([0, 1, 2, 3, 4])
        result = po.backups_to_prune(files, keep=2, now=NOW)
        self.assertEqual(result["keep_count"], 2)
        self.assertEqual(result["prune_count"], 3)
        self.assertTrue(all(p["reason"] == "beyond_keep_count"
                            for p in result["prune"]))
        # Oldest first, and the newest backup is never pruned.
        self.assertEqual(result["prune"][0]["name"], files[-1])
        self.assertNotIn(files[0], [p["name"] for p in result["prune"]])

    def test_prune_by_age_but_never_last_backup(self):
        files = self._backups([40, 50])  # both old; newest must survive
        result = po.backups_to_prune(files, keep=7, max_age_days=30, now=NOW)
        self.assertEqual(result["keep_count"], 1)
        self.assertEqual(result["prune_count"], 1)
        self.assertEqual(result["prune"][0]["reason"], "older_than_max_age")
        # Explicit min_keep=0 allows pruning everything old.
        emptied = po.backups_to_prune(files, keep=7, max_age_days=30,
                                      min_keep=0, now=NOW)
        self.assertEqual(emptied["keep_count"], 0)

    def test_prune_ignores_non_backups_and_undated(self):
        files = self._backups([0, 1, 2]) + [
            "varuna.pdf", "telugu-book-backup.zip", "notes-backup.txt"]
        result = po.backups_to_prune(files, keep=1, now=NOW)
        self.assertEqual(result["prune_count"], 2)
        ignored = {entry["name"]: entry["reason"]
                   for entry in result["ignored"]}
        self.assertEqual(ignored["varuna.pdf"], "not_a_backup")
        self.assertEqual(ignored["telugu-book-backup.zip"], "undated")
        self.assertEqual(ignored["notes-backup.txt"], "not_a_backup")

    def test_prune_accepts_dict_entries_with_mtime(self):
        files = [
            {"path": "/backups/telugu-book-backup-a.zip",
             "mtime": (NOW - timedelta(days=1)).timestamp(),
             "size_bytes": 10},
            {"path": "/backups/telugu-book-backup-b.zip",
             "mtime": (NOW - timedelta(days=9)).timestamp(),
             "size_bytes": 20},
        ]
        result = po.backups_to_prune(files, keep=1, now=NOW)
        self.assertEqual(result["prune"][0]["size_bytes"], 20)

    def test_auto_backup_plan_uses_newest_file_as_last(self):
        files = self._backups([2, 3, 4])
        plan = po.auto_backup_plan(files, now=NOW, interval_hours=24,
                                   keep=2)
        self.assertTrue(plan["due"])
        self.assertTrue(plan["filename"].endswith(".zip"))
        self.assertEqual(plan["prune_count"], 1)
        fresh = po.auto_backup_plan(self._backups([0]), now=NOW)
        self.assertFalse(fresh["due"])
        self.assertEqual(fresh["filename"], "")


class CatalogTests(unittest.TestCase):
    def test_catalog_rows_meta_precedence_and_sort(self):
        jobs = [make_job("job2", title="Zebra Tales"),
                make_job("job1", title="=Formula Title", tags=["Embedded"])]
        rows = po.catalog_rows(jobs, library_meta={"jobs": {
            "job1": {"tags": ["Purana"], "favorite": True,
                     "collection": "Shelf", "updated_at": ""}}})
        self.assertEqual([r["id"] for r in rows], ["job1", "job2"])
        row = rows[0]
        self.assertEqual(row["tags"], ["Purana"])  # stored meta wins
        self.assertTrue(row["favorite"])
        self.assertEqual(row["verses_or_paragraphs"], 319)
        self.assertEqual(row["images"], 26)
        self.assertEqual(row["pages"], 210)
        self.assertEqual(row["downloads"], ["varuna.pdf", "varuna.docx"])
        self.assertEqual(set(row), set(po.CATALOG_FIELDS))

    def test_catalog_missing_figures_are_none_not_zero(self):
        rows = po.catalog_rows([make_job("job1", report={}, file_sizes={},
                                         downloads=[])])
        self.assertIsNone(rows[0]["failed"])
        self.assertIsNone(rows[0]["images"])
        self.assertIsNone(rows[0]["source_size_bytes"])

    def test_export_json(self):
        text = po.export_library_catalog_json([make_job()], generated_at=NOW)
        payload = json.loads(text)
        self.assertEqual(payload["format"], "telugu-book-library-catalog")
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["generated_at"], "2026-12-09T12:00:00+00:00")
        self.assertEqual(payload["books"][0]["title"], "Varuna Purana")

    def test_export_csv_quoting_and_formula_guard(self):
        jobs = [make_job("job1", title='=SUM(A1), "quoted"',
                         tags=["Purana", "Daily"])]
        text = po.export_library_catalog_csv(jobs)
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(rows[0], list(po.CATALOG_FIELDS))
        title_cell = rows[1][list(po.CATALOG_FIELDS).index("title")]
        self.assertTrue(title_cell.startswith("'="))
        self.assertIn('"quoted"', title_cell)
        tags_cell = rows[1][list(po.CATALOG_FIELDS).index("tags")]
        self.assertEqual(tags_cell, "Purana; Daily")
        favorite_cell = rows[1][list(po.CATALOG_FIELDS).index("favorite")]
        self.assertEqual(favorite_cell, "false")
        self.assertNotIn("\r", text)

    def test_empty_catalog(self):
        self.assertEqual(po.catalog_rows([]), [])
        self.assertEqual(json.loads(po.export_library_catalog_json([]))["count"], 0)
        self.assertEqual(len(po.export_library_catalog_csv([]).splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
