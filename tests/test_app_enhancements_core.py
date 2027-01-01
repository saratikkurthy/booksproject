import io
import json
import os
import tempfile
import time
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from telugu_book import app_enhancements as ae


def make_job(job_id="aaaaaaaaaaaa", title="Varuna Purana", status="done",
             source_type="upload", source_name="varuna.pdf", **extra):
    job = {
        "id": job_id,
        "title": title,
        "status": status,
        "source_type": source_type,
        "source_name": source_name,
        "source_url": "",
        "progress": 100.0 if status == "done" else 0.0,
        "options": {"conversion_mode": "book"},
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-01T11:00:00+00:00",
    }
    job.update(extra)
    return job


def write(path: Path, data: bytes = b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def zip_names(data: bytes):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return archive.namelist()


def make_zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries:
            if isinstance(data, zipfile.ZipInfo):
                archive.writestr(data, b"target")
            else:
                archive.writestr(name, data)
    return buffer.getvalue()


class LibraryTests(unittest.TestCase):
    def test_metadata_round_trip_partial_update_and_atomic_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(ae.get_library_metadata(root, "job1"),
                             {"tags": [], "favorite": False,
                              "collection": "", "updated_at": ""})
            record = ae.update_library_metadata(
                root, "job1", tags=[" Purana ", "purana", "Daily, reading"],
                favorite=True, collection="  Family  shelf ")
            # A comma inside one list item is kept; duplicates are dropped.
            self.assertEqual(record["tags"], ["Purana", "Daily, reading"])
            self.assertTrue(record["favorite"])
            self.assertEqual(record["collection"], "Family shelf")
            # Partial update keeps other fields.
            record = ae.update_library_metadata(root, "job1", favorite=False)
            self.assertEqual(record["tags"], ["Purana", "Daily, reading"])
            self.assertFalse(record["favorite"])
            self.assertEqual(ae.get_library_metadata(root, "job1"), record)
            saved = json.loads((root / "library-meta.json").read_text())
            self.assertEqual(saved["jobs"]["job1"]["collection"], "Family shelf")
            self.assertFalse(list(root.glob("*.tmp")))
            with self.assertRaises(ValueError):
                ae.update_library_metadata(root, "../escape", tags=[])

    def test_library_view_search_filters_facets_and_sort(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jobs = [
                make_job("aaaaaaaaaaaa", "Varuna Purana", "done",
                         updated_at="2026-12-02T10:00:00+00:00"),
                make_job("bbbbbbbbbbbb", "Gita Scan", "done",
                         source_name="gita-scan.pdf",
                         options={"conversion_mode": "telugu-text"},
                         updated_at="2026-12-03T10:00:00+00:00"),
                make_job("cccccccccccc", "Ramayana", "failed",
                         source_type="youtube", source_name="",
                         source_url="https://example.invalid/ramayana",
                         updated_at="2026-12-01T10:00:00+00:00"),
            ]
            ae.update_library_metadata(root, "aaaaaaaaaaaa",
                                       tags=["Purana"], favorite=True,
                                       collection="Family")
            ae.update_library_metadata(root, "bbbbbbbbbbbb",
                                       tags=["Purana", "Scan"],
                                       collection="Family")
            view = ae.library_view(jobs, root)
            self.assertEqual([j["id"] for j in view["jobs"]],
                             ["bbbbbbbbbbbb", "aaaaaaaaaaaa", "cccccccccccc"])
            self.assertEqual(view["total"], 3)
            self.assertEqual(view["facets"]["statuses"],
                             {"done": 2, "failed": 1})
            self.assertEqual(view["facets"]["tags"], {"Purana": 2, "Scan": 1})
            self.assertEqual(view["facets"]["collections"], {"Family": 2})
            self.assertEqual(view["facets"]["types"],
                             {"upload": 2, "youtube": 1})
            # Search hits title/filename/source/tags/collection/status.
            for query in ("varuna", "gita-scan", "ramayana failed",
                          "purana family", "scan"):
                found = ae.library_view(jobs, root, query=query)["jobs"]
                self.assertTrue(found, query)
            self.assertEqual(
                [j["id"] for j in ae.library_view(
                    jobs, root, source_type="scanned")["jobs"]],
                ["bbbbbbbbbbbb"])
            self.assertEqual(
                [j["id"] for j in ae.library_view(
                    jobs, root, source_type="book")["jobs"]],
                ["aaaaaaaaaaaa"])
            meta = ae.load_library_meta(root)
            self.assertEqual(meta["tags"], ["Purana", "Scan"])
            self.assertEqual(meta["collections"], ["Family"])
            self.assertEqual(meta["favorites"], 1)
            ae.update_library_entry(root, "cccccccccccc", tags=["Epic"])
            self.assertEqual(ae.get_library_metadata(
                root, "cccccccccccc")["tags"], ["Epic"])
            self.assertEqual(
                [j["id"] for j in ae.library_view(
                    jobs, root, tag="purana", favorite=True)["jobs"]],
                ["aaaaaaaaaaaa"])
            self.assertEqual(
                ae.library_view(jobs, root, collection="family",
                                status="failed")["filtered"], 0)
            # Input job dicts are not mutated.
            self.assertNotIn("tags", jobs[0])


class AnalyticsTests(unittest.TestCase):
    def test_counts_durations_recent_and_eta(self):
        now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
        jobs = [
            make_job("aaaaaaaaaaaa", "Done Book", "done",
                     created_at="2026-12-08T10:00:00+00:00",
                     updated_at="2026-12-08T11:00:00+00:00"),
            make_job("bbbbbbbbbbbb", "Failed Book", "failed",
                     source_type="youtube",
                     report={"duration_seconds": 600},
                     updated_at="2026-12-08T12:00:00+00:00"),
            make_job("cccccccccccc", "Running Book", "running", progress=25.0,
                     started_at=(now - timedelta(hours=1)).isoformat(),
                     updated_at=now.isoformat()),
            make_job("dddddddddddd", "Queued Book", "queued", progress=0.0,
                     queue_position=2, updated_at=now.isoformat()),
        ]
        with tempfile.TemporaryDirectory() as td:
            ae.update_library_metadata(Path(td), "aaaaaaaaaaaa",
                                       favorite=True)
            fav_result = ae.analytics(jobs, Path(td), now=now)
        self.assertEqual(fav_result["favorites"], 1)
        result = ae.analytics(jobs, Path("/unused"), now=now)
        self.assertEqual((result["done"], result["running"],
                          result["queued"], result["failed"]), (1, 1, 1, 1))
        self.assertEqual(result["total_jobs"], 4)
        self.assertEqual(result["by_status"],
                         {"done": 1, "failed": 1, "queued": 1, "running": 1})
        self.assertEqual(result["by_type"], {"upload": 3, "youtube": 1})
        self.assertEqual(result["success_count"], 1)
        self.assertEqual(result["failure_count"], 1)
        self.assertEqual(result["success_rate"], 0.5)
        self.assertEqual(result["duration"]["count"], 2)
        self.assertEqual(result["duration"]["total_seconds"], 4200.0)
        self.assertEqual(result["duration"]["average_seconds"], 2100.0)
        self.assertEqual(result["recent_activity"][0]["status"], "queued")
        etas = {eta["id"]: eta for eta in result["etas"]}
        # 1h elapsed at 25% -> ~3h remaining.
        self.assertEqual(etas["cccccccccccc"]["eta_seconds"], 10800.0)
        self.assertEqual(etas["cccccccccccc"]["basis"], "elapsed-and-progress")
        # Queued: average duration x queue position.
        self.assertEqual(etas["dddddddddddd"]["eta_seconds"], 4200.0)

    def test_analytics_empty(self):
        result = ae.analytics([], None)
        self.assertEqual(result["total_jobs"], 0)
        self.assertIsNone(result["success_rate"])
        self.assertEqual(result["etas"], [])


class StorageCleanupTests(unittest.TestCase):
    def build_tree(self, root: Path):
        job = root / "jobs" / "aaaaaaaaaaaa"
        write(job / "job.json", b"{}")
        write(job / "input.pdf", b"i" * 100)
        write(job / "output" / "book.pdf", b"o" * 200)
        write(job / "output" / ".checkpoint-book" / "verses" / "1.json",
              b"c" * 50)
        write(job / "output" / ".checkpoint-book" / "stale.tmp", b"t" * 7)
        write(job / "scanned-thumbnail.jpg", b"thumb")
        write(root / "cache" / "blob.bin", b"k" * 30)
        old_tmp = write(job / "output" / "book.pdf.part", b"p" * 40)
        fresh_tmp = write(job / "upload.tmp", b"f" * 10)
        write(root / "download-history.jsonl", b"{}\n")
        write(root / "access-code.json", b"{}")
        old = time.time() - 7200
        os.utime(old_tmp, (old, old))
        return job

    def test_storage_report_categories_and_largest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.build_tree(root)
            report = ae.storage_report(root, [make_job()])
            categories = report["categories"]
            self.assertEqual(categories["inputs"]["bytes"], 100)
            self.assertEqual(categories["outputs"]["bytes"], 200)
            # Checkpoint temp file counts as checkpoint, not temp.
            self.assertEqual(categories["checkpoints"]["bytes"], 57)
            self.assertEqual(categories["temp"]["bytes"], 50)
            self.assertEqual(categories["cache"]["bytes"], 35)
            self.assertEqual(
                sum(c["bytes"] for c in categories.values()),
                report["total_bytes"])
            self.assertEqual(report["largest_jobs"][0]["id"], "aaaaaaaaaaaa")
            self.assertEqual(report["largest_jobs"][0]["title"], "Varuna Purana")
            self.assertIsNotNone(report["free_bytes"])

    def test_cleanup_never_touches_inputs_outputs_checkpoints(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job = self.build_tree(root)
            candidates = ae.cleanup_candidates(root)
            paths = {c["path"] for c in candidates}
            self.assertIn("jobs/aaaaaaaaaaaa/scanned-thumbnail.jpg", paths)
            self.assertIn("cache/blob.bin", paths)
            self.assertIn("jobs/aaaaaaaaaaaa/output/book.pdf.part", paths)
            self.assertIn("download-history.jsonl", paths)
            # Fresh temp (possibly in-flight) and checkpoint temp excluded.
            self.assertNotIn("jobs/aaaaaaaaaaaa/upload.tmp", paths)
            self.assertFalse(any("checkpoint" in p for p in paths))
            self.assertFalse(any(p.endswith(("input.pdf", "book.pdf"))
                                 for p in paths))

            result = ae.perform_cleanup(root)
            self.assertEqual(result["bytes_freed"], 5 + 30 + 40)
            self.assertTrue((job / "input.pdf").exists())
            self.assertTrue((job / "output" / "book.pdf").exists())
            self.assertTrue((job / "output" / ".checkpoint-book"
                             / "verses" / "1.json").exists())
            self.assertTrue((job / "output" / ".checkpoint-book"
                             / "stale.tmp").exists())
            self.assertTrue((job / "upload.tmp").exists())
            # History is opt-in only.
            self.assertTrue((root / "download-history.jsonl").exists())
            result = ae.perform_cleanup(root, ["download-history"])
            self.assertEqual(result["bytes_freed"], 3)
            self.assertFalse((root / "download-history.jsonl").exists())


class BackupRestoreTests(unittest.TestCase):
    def test_backup_excludes_secrets_temp_cache_tools_history(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job = root / "jobs" / "aaaaaaaaaaaa"
            write(job / "job.json",
                  json.dumps({"id": "aaaaaaaaaaaa",
                              "access_code": "SHOULD-NOT-SHIP"}).encode())
            write(job / "input.pdf", b"%PDF")
            write(job / "output" / "book.pdf", b"book")
            write(job / "output" / ".checkpoint-book" / "verses" / "1.json",
                  b"{}")
            write(job / "notes.json", b"{}")
            write(job / "scanned-thumbnail.jpg", b"thumb")
            write(job / "output" / "book.pdf.part", b"partial")
            write(root / "library-meta.json", b"{}")
            write(root / "presets.json", b"{}")
            write(root / "settings.json",
                  json.dumps({"theme": "dark",
                              "cookie": "SHOULD-NOT-SHIP"}).encode())
            write(root / "job-queue.json", b"{}")
            for secret in ("access-code.json", "role-codes.json",
                           "server-secret.json", "cookies.txt"):
                write(root / secret, b"SHOULD-NOT-SHIP")
            write(root / "download-history.jsonl", b"{}\n")
            write(root / "tools" / "yt-dlp" / "binary", b"bin")
            write(root / "cache" / "blob", b"cache")

            data = ae.create_backup_zip(root)
            names = zip_names(data)
            for expected in ("jobs/aaaaaaaaaaaa/job.json",
                             "jobs/aaaaaaaaaaaa/input.pdf",
                             "jobs/aaaaaaaaaaaa/output/book.pdf",
                             "jobs/aaaaaaaaaaaa/output/.checkpoint-book/verses/1.json",
                             "jobs/aaaaaaaaaaaa/notes.json",
                             "library-meta.json", "presets.json",
                             "settings.json", "job-queue.json",
                             "backup-manifest.json"):
                self.assertIn(expected, names)
            for forbidden in ("access-code.json", "role-codes.json",
                              "server-secret.json", "cookies.txt",
                              "download-history.jsonl",
                              "jobs/aaaaaaaaaaaa/scanned-thumbnail.jpg",
                              "jobs/aaaaaaaaaaaa/output/book.pdf.part"):
                self.assertNotIn(forbidden, names)
            self.assertFalse(any(n.startswith(("tools/", "cache/"))
                                 for n in names))
            self.assertNotIn(b"SHOULD-NOT-SHIP", data)

    def test_restore_round_trip_merge_and_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "source"
            write(source / "jobs" / "aaaaaaaaaaaa" / "job.json", b'{"id":"a"}')
            write(source / "jobs" / "aaaaaaaaaaaa" / "output" / "book.pdf",
                  b"new-book")
            write(source / "presets.json", b'{"version":1,"presets":[]}')
            data = ae.create_backup_zip(source)

            target = Path(td) / "target"
            write(target / "jobs" / "aaaaaaaaaaaa" / "output" / "book.pdf",
                  b"old")
            write(target / "jobs" / "bbbbbbbbbbbb" / "job.json", b"keep-me")
            write(target / "access-code.json", b"keep-secret")
            summary = ae.restore_backup_zip(target, data)
            self.assertEqual(summary["restored_files"], 3)
            self.assertEqual(summary["overwritten_files"], 1)
            self.assertEqual(summary["skipped"], [])
            self.assertEqual(
                (target / "jobs/aaaaaaaaaaaa/output/book.pdf").read_bytes(),
                b"new-book")
            # Merge: unrelated files and existing secrets untouched.
            self.assertEqual(
                (target / "jobs/bbbbbbbbbbbb/job.json").read_bytes(), b"keep-me")
            self.assertEqual((target / "access-code.json").read_bytes(),
                             b"keep-secret")

    def test_restore_rejects_traversal_absolute_symlink_secrets_and_size(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "data"
            root.mkdir()
            symlink = zipfile.ZipInfo("jobs/aaaaaaaaaaaa/link.pdf")
            symlink.create_system = 3
            symlink.external_attr = 0o120777 << 16
            data = make_zip([
                ("../escape.txt", b"escape"),
                ("/absolute.txt", b"absolute"),
                ("jobs/../../escape2.txt", b"escape"),
                ("jobs\\..\\escape3.txt", b"escape"),
                ("C:/escape4.txt", b"escape"),
                ("access-code.json", b"secret"),
                ("role-codes.json", b"secret"),
                ("server-secret.json", b"secret"),
                ("jobs/aaaaaaaaaaaa/cookies.txt", b"secret"),
                ("tools/evil", b"evil"),
                ("jobs/aaaaaaaaaaaa/output/book.pdf.part", b"partial"),
                (symlink.filename, symlink),
                ("jobs/aaaaaaaaaaaa/output/big.pdf", b"x" * 100),
                ("jobs/aaaaaaaaaaaa/output/book.pdf", b"good"),
                ("settings.json", json.dumps(
                    {"theme": "dark", "access_code": "NOPE"}).encode()),
            ])
            summary = ae.restore_backup_zip(root, data, max_file_bytes=50)
            self.assertEqual(summary["restored_files"], 2)
            skipped = {item["path"] for item in summary["skipped"]}
            self.assertIn("../escape.txt", skipped)
            self.assertIn("/absolute.txt", skipped)
            self.assertIn("access-code.json", skipped)
            self.assertIn("jobs/aaaaaaaaaaaa/link.pdf", skipped)
            self.assertIn("jobs/aaaaaaaaaaaa/output/big.pdf", skipped)
            self.assertFalse((Path(td) / "escape.txt").exists())
            self.assertFalse((root / "access-code.json").exists())
            self.assertEqual(
                (root / "jobs/aaaaaaaaaaaa/output/book.pdf").read_bytes(),
                b"good")
            settings = json.loads((root / "settings.json").read_text())
            self.assertEqual(settings, {"theme": "dark"})

            with self.assertRaises(ValueError):
                ae.restore_backup_zip(root, b"not a zip")
            with self.assertRaises(ValueError):
                ae.restore_backup_zip(
                    root, make_zip([("jobs/a/job.json", b"{}"),
                                    ("jobs/b/job.json", b"{}")]),
                    max_files=1)


class DiagnosticsTests(unittest.TestCase):
    def test_diagnostics_shape_tools_models_and_setup_scrub(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write(root / "jobs" / "aaaaaaaaaaaa" / "job.json",
                  json.dumps({"id": "aaaaaaaaaaaa", "status": "done"}).encode())
            write(root / "jobs" / "bbbbbbbbbbbb" / "job.json", b"not json")
            found = {"tesseract": "/opt/homebrew/bin/tesseract",
                     "soffice": None, "ffmpeg": "/opt/homebrew/bin/ffmpeg",
                     "yt-dlp": None}
            disk = mock.Mock(total=100_000_000_000, used=10_000_000_000,
                             free=90_000_000_000)
            with mock.patch.object(ae.shutil, "which",
                                   side_effect=lambda name: found.get(name)), \
                    mock.patch.object(ae.shutil, "disk_usage",
                                      return_value=disk):
                result = ae.diagnostics(
                    root,
                    models=["gemma4:31b", {"name": "qwen3:32b-q4_K_M"}],
                    setup={"youtube": {"ok": True}, "access_code": "NOPE"})
            self.assertTrue(result["writable"])
            self.assertIsNotNone(result["free_bytes"])
            self.assertTrue(result["python"]["version"])
            self.assertEqual(result["tools"]["tesseract"],
                             "/opt/homebrew/bin/tesseract")
            self.assertIsNone(result["tools"]["soffice"])
            self.assertEqual(result["ollama"]["count"], 2)
            self.assertEqual(result["ollama"]["recommended"],
                             {"generation": "gemma4:31b",
                              "correction": "qwen3:32b-q4_K_M"})
            self.assertEqual(result["jobs"],
                             {"total": 1, "by_status": {"done": 1},
                              "invalid": 1})
            self.assertNotIn("access_code", result["setup"])
            for check in result["checks"]:
                self.assertIn(check["status"], {"ok", "warn", "error"})
                self.assertTrue(check["message"])
                if check["status"] != "ok":
                    self.assertTrue(check["fix"], check)
            self.assertEqual(result["status"], "warn")

    def test_diagnostics_without_models(self):
        with tempfile.TemporaryDirectory() as td:
            result = ae.diagnostics(Path(td))
            self.assertFalse(result["ollama"]["models_known"])
            model_check = next(c for c in result["checks"]
                               if c["key"] == "ollama-models")
            self.assertEqual(model_check["status"], "warn")
            self.assertIn("gemma4:31b", model_check["fix"])


class PresetTests(unittest.TestCase):
    def test_preset_crud_upsert_and_sanitising(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            preset = ae.save_preset(
                root, "Fast book", "new-book",
                {"model": "gemma4:31b", "workers": 4,
                 "access_code": "NOPE", "nested": {"cookie": "NOPE", "x": 1}})
            self.assertEqual(preset["settings"],
                             {"model": "gemma4:31b", "workers": 4,
                              "nested": {"x": 1}})
            again = ae.save_preset(root, "fast BOOK", "new-book",
                                   {"model": "gemma4:31b", "workers": 2})
            self.assertEqual(again["id"], preset["id"])  # upsert, no duplicate
            scanned = ae.save_preset(root, "Small scan", "scanned",
                                     {"quality": "balanced"})
            self.assertEqual([p["name"] for p in ae.list_presets(root)],
                             ["fast BOOK", "Small scan"])
            self.assertEqual([p["id"] for p in
                              ae.list_presets(root, "scanned")],
                             [scanned["id"]])
            self.assertEqual(ae.get_preset(root, preset["id"])["settings"]
                             ["workers"], 2)
            self.assertEqual(ae.get_preset(root, name="small scan",
                                           kind="scanned")["id"],
                             scanned["id"])
            self.assertIsNone(ae.get_preset(root, "missing"))
            self.assertTrue(ae.delete_preset(root, scanned["id"]))
            self.assertFalse(ae.delete_preset(root, scanned["id"]))
            # Web UI kind alias "new" normalises to "new-book", and the UI
            # deletes by name+kind.
            ui_preset = ae.save_preset(root, "UI preset", "new",
                                       {"workers": 4})
            self.assertEqual(ui_preset["kind"], "new-book")
            self.assertTrue(ae.delete_preset(root, "UI preset", "new"))
            with self.assertRaises(ValueError):
                ae.save_preset(root, "Bad", "other-kind", {})
            with self.assertRaises(ValueError):
                ae.save_preset(root, "Huge", "new-book",
                               {"blob": "x" * 10_000, "more": ["y" * 10_000] * 20})


class DuplicateAndExportTests(unittest.TestCase):
    def test_duplicate_groups_by_hash_title_filename_and_size(self):
        jobs = [
            make_job("aaaaaaaaaaaa", "Varuna Purana!", source_name="Varuna.pdf",
                     file_sizes={"input_pdf_bytes": 1234}),
            make_job("bbbbbbbbbbbb", "varuna purana", source_name="varuna.PDF",
                     file_sizes={"input_pdf_bytes": 9999}),
            make_job("cccccccccccc", "Gita", source_name="gita-a.pdf",
                     sha256="a" * 64),
            make_job("dddddddddddd", "Gita copy", source_name="gita-b.pdf",
                     source_hash="A" * 64),
            make_job("eeeeeeeeeeee", "Varuna Purana", source_name="other.pdf",
                     file_sizes={"input_pdf_bytes": 555}),
            make_job("ffffffffffff", "Unique", source_name="unique.pdf"),
        ]
        groups = ae.duplicate_groups(jobs)
        by_ids = {tuple(sorted(g["job_ids"])): g for g in groups}
        self.assertIn(("aaaaaaaaaaaa", "bbbbbbbbbbbb"), by_ids)
        self.assertIn("title+filename",
                      by_ids[("aaaaaaaaaaaa", "bbbbbbbbbbbb")]["reasons"])
        self.assertIn(("cccccccccccc", "dddddddddddd"), by_ids)
        self.assertIn("hash", by_ids[("cccccccccccc", "dddddddddddd")]["reasons"])
        # Same title alone does not group eeeeeeeeeeee with the Varuna pair.
        self.assertFalse(any("eeeeeeeeeeee" in g["job_ids"] for g in groups))
        self.assertFalse(any("ffffffffffff" in g["job_ids"] for g in groups))

    def test_bulk_export_zip_manifest_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "jobs" / "aaaaaaaaaaaa" / "output"
            write(out / "book.pdf", b"pdf")
            write(out / "book.docx", b"docx")
            write(out / "audio" / "chapter-1.mp3", b"mp3")
            write(out / ".checkpoint-book" / "verses" / "1.json", b"{}")
            write(out / "book.pdf.part", b"partial")
            jobs = [make_job(), make_job("bbbbbbbbbbbb", "No Output Yet",
                                         "running")]
            data = ae.bulk_export_zip(
                root, jobs, ["aaaaaaaaaaaa", "bbbbbbbbbbbb",
                             "missingmissing", "aaaaaaaaaaaa"])
            names = zip_names(data)
            self.assertIn("Varuna-Purana-aaaaaaaaaaaa/book.pdf", names)
            self.assertIn("Varuna-Purana-aaaaaaaaaaaa/audio/chapter-1.mp3",
                          names)
            self.assertIn("manifest.json", names)
            self.assertFalse(any("checkpoint" in n or n.endswith(".part")
                                 for n in names))
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["missing_jobs"], ["missingmissing"])
            self.assertEqual(len(manifest["jobs"]), 2)
            self.assertFalse(manifest["jobs"][0]["missing_output"])
            self.assertTrue(manifest["jobs"][1]["missing_output"])
            self.assertEqual(len(manifest["jobs"][0]["files"]), 3)


class ModelManagerTests(unittest.TestCase):
    def test_model_manager_strings_dicts_and_recommended(self):
        result = ae.model_manager({"models": [
            {"name": "qwen3:32b-q4_K_M", "size": 20_000_000_000,
             "modified_at": "2026-12-01T00:00:00Z", "digest": "sha256:abc",
             "details": {"family": "qwen3", "families": ["qwen3"],
                         "parameter_size": "32B",
                         "quantization_level": "Q4_K_M", "format": "gguf"}},
            "gemma4:31b",
            "llama3:8b",
            "gemma4:31b",  # duplicate ignored
            {"model": "custom:latest", "size": 1_500_000_000,
             "params": "7B", "quant": "Q8_0"},
        ]})
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["recommended"],
                         {"generation": "gemma4:31b",
                          "correction": "qwen3:32b-q4_K_M"})
        by_name = {m["name"]: m for m in result["models"]}
        self.assertTrue(by_name["gemma4:31b"]["recommended_generation"])
        self.assertTrue(by_name["qwen3:32b-q4_K_M"]["recommended_correction"])
        self.assertEqual(by_name["qwen3:32b-q4_K_M"]["family"], "qwen3")
        self.assertEqual(by_name["qwen3:32b-q4_K_M"]["parameter_size"], "32B")
        self.assertEqual(by_name["qwen3:32b-q4_K_M"]["quantization"], "Q4_K_M")
        self.assertEqual(by_name["qwen3:32b-q4_K_M"]["size_gb"], 20.0)
        self.assertEqual(by_name["custom:latest"]["quantization"], "Q8_0")
        self.assertFalse(by_name["llama3:8b"]["recommended"])
        # Recommended models sort first.
        self.assertTrue(all(m["recommended"] for m in result["models"][:2]))

    def test_model_manager_empty_and_missing_recommended(self):
        self.assertEqual(ae.model_manager(None)["count"], 0)
        result = ae.model_manager(["llama3:8b"])
        self.assertEqual(result["recommended"],
                         {"generation": None, "correction": None})


if __name__ == "__main__":
    unittest.main()
