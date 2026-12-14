"""Regression: 713-page book looked stuck 17+ min after
"page 713/713: correction checkpoint reused" with no log line.

Causes fixed: all-pairs duplicate-page SequenceMatcher in scanned
mode, per-verse PDF reopening for digital reference, failures.json
re-parsed per verse, quadratic chapter counts in segmentation, and
silent checkpoint scans that also ignored Stop.
"""
import random
import threading
import time

import pytest

from telugu_book.checkpoint import CheckpointStore
from telugu_book.pipeline import PipelineCancelled, _ScanHeartbeat
from telugu_book.scanned_features import find_duplicate_pages
from telugu_book.segmentation import segment_pages
from telugu_book.web import parse_progress, stage_label


def _pages(n=713):
    random.seed(7)
    words = ["श्री", "शङ्कर", "विजय", "कथा", "गुरु", "शिष्य", "नमः",
             "तस्मै", "भगवते", "परमात्मने", "चरितं", "वर्ण्यते"]
    pages = [{"page_no": i + 1,
              "text": " ".join(random.choice(words)
                               for _ in range(300))}
             for i in range(n)]
    pages[700] = {"page_no": 701, "text": pages[10]["text"]}
    return pages


def test_duplicate_pages_large_book_fast():
    started = time.monotonic()
    groups = find_duplicate_pages(_pages())
    elapsed = time.monotonic() - started
    assert [g["pages"] for g in groups] == [[11, 701]]
    # All-pairs SequenceMatcher took minutes-to-hours here.
    assert elapsed < 20, elapsed


def test_duplicate_pages_near_duplicate_still_found():
    base = " ".join(f"word{i}" for i in range(200))
    near = base.replace("word50", "worb50").replace("word120", "worb120")
    groups = find_duplicate_pages([
        {"page_no": 1, "text": base},
        {"page_no": 2, "text": near},
        {"page_no": 3, "text": " ".join(f"other{i}" for i in range(200))},
    ])
    assert [g["pages"] for g in groups] == [[1, 2]]


def test_segmentation_large_book_progress_and_timing():
    pages = [(p, "\n".join(
        ["श्रीशङ्कराचार्यचरितं वर्ण्यते विस्तरेण च",
         "तस्मै नमो भगवते परमात्मने ॥ १ ॥"] * 6))
        for p in range(1, 714)]
    calls = []
    started = time.monotonic()
    chapters, verses = segment_pages(
        pages, progress=lambda done, total, units: calls.append(done))
    elapsed = time.monotonic() - started
    assert len(verses) == 4278
    assert calls[0] == 1 and calls[-1] == 713 and len(calls) > 20
    assert elapsed < 20, elapsed


def test_segmentation_progress_can_stop():
    pages = [(p, "श्रीशङ्कराचार्यचरितं वर्ण्यते ॥ १ ॥")
             for p in range(1, 200)]

    def progress(done, total, units):
        if done >= 25:
            raise PipelineCancelled("stopped")

    with pytest.raises(PipelineCancelled):
        segment_pages(pages, progress=progress)


class _Config:
    def __init__(self):
        self.cancel_event = threading.Event()
        self.bhavam_only = False
        self.images_only = False


def test_scan_heartbeat_logs_and_honours_stop():
    config = _Config()
    lines = []
    scan = _ScanHeartbeat(config, lines.append,
                          "generation checkpoint scan", 4137)
    for i in range(1, 1001):
        scan.tick(i)
    assert any("Working: generation checkpoint scan 1000/4137" in line
               and "no model call" in line for line in lines)
    config.cancel_event.set()
    with pytest.raises(PipelineCancelled):
        scan.tick(1025)


def test_failures_cached_not_reparsed(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path / "ckpt", log=lambda m: None)
    store.mark_failed("v1", "generation", "boom")
    reads = []
    original = store.read_json
    monkeypatch.setattr(store, "read_json",
                        lambda *a: reads.append(a) or original(*a))
    for _ in range(100):
        assert store.is_failed("v1")
        store.clear_failed("v_missing")
    assert reads == []  # served from cache after first load
    store.clear_failed("v1")
    assert not store.is_failed("v1")
    assert store.failures() == {}


def test_working_lines_map_to_plain_stages():
    assert parse_progress(
        "Working: segmentation page 100/713, 580 verse(s) so far "
        "(no model call)")[0] == "segmentation"
    assert parse_progress(
        "Working: verse-correction checkpoint scan 500/4137 checked"
    )[0] == "correction"
    assert parse_progress(
        "Working: generation checkpoint scan 500/4137 checked"
    )[0] == "generation"
    assert parse_progress(
        "Working: searchable Text PDF page 100/713 (no model call)",
        kind="scanned")[0] == "book"
    assert parse_progress(
        "Working: checking 713 page(s) for duplicates (no model call)",
        kind="scanned")[0] == "book"
    label = stage_label({"stage": "segmentation", "options": {}})
    assert label == "Segmentation (no model call)"
    scanned_label = stage_label({
        "stage": "book",
        "options": {"conversion_mode": "telugu-text"}})
    assert scanned_label == "Searchable Text PDF (no model call)"
