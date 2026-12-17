"""Persistent per-book local-LLM token accounting.

The authoritative store is the local SQLite telemetry DB
(``web-data/telemetry.db``, see ``telemetry.py`` and
``docs/TELEMETRY_DB.md``): one append-only row per usage-bearing LLM
response.  One ``token_usage.json`` also lives in each book's
checkpoint folder as fallback/cache, dual-written on every call and
imported into the DB exactly once when upgrading.  Every
completed local LLM request that reports usage (Ollama
``prompt_eval_count``/``eval_count`` or llama.cpp ``usage``) is added
exactly once, under a lock, and written atomically, so parallel workers,
Stop/Resume and server restarts neither lose nor double-count tokens.
Reused checkpoints make no LLM call, so they add nothing.

Translation work (OCR correction, verse/paragraph generation, review,
quality re-run, introduction, image prompts, regeneration, vision OCR,
transcript cleanup) is kept apart from chat, so chatting about a book
never inflates its translation total.

Books processed before this tracking existed have no file: they report
``recorded: False`` ("Not recorded") instead of an invented number. If
tracking starts on a book that already has checkpointed work, the file
is marked ``history_complete: False`` so the UI can say the total only
covers work since tracking started. Old run logs only recorded output
tokens per verse, never prompt tokens, so they cannot be backfilled
honestly into a prompt+output total.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

from .checkpoint import atomic_write_json

TOKEN_USAGE_FILE = "token_usage.json"
CATEGORIES = ("translation", "chat")

# One lock per checkpoint folder, shared by tracker instances in this
# process (pipeline + chat), so the JSON cache cannot lose increments
# when two trackers for the same book exist.
_TRACKER_LOCKS: dict[str, threading.RLock] = {}
_TRACKER_LOCKS_GUARD = threading.Lock()


def _tracker_lock(path: Path) -> threading.RLock:
    key = str(Path(path).expanduser().resolve())
    with _TRACKER_LOCKS_GUARD:
        return _TRACKER_LOCKS.setdefault(key, threading.RLock())


def _empty_bucket() -> dict:
    return {"calls": 0, "prompt_tokens": 0, "output_tokens": 0,
            "total_tokens": 0, "by_model": {}, "by_stage": {}}


def _add(bucket: dict, prompt: int, output: int) -> None:
    bucket["calls"] += 1
    bucket["prompt_tokens"] += prompt
    bucket["output_tokens"] += output
    bucket["total_tokens"] += prompt + output


def _normalise(data: dict) -> dict:
    out = {
        "version": 1,
        "recorded": True,
        "history_complete": bool(data.get("history_complete", True)),
        "tracking_since_build": data.get("tracking_since_build") or "",
        "started_at": data.get("started_at") or "",
        "updated_at": data.get("updated_at") or "",
    }
    for category in CATEGORIES:
        bucket = _empty_bucket()
        raw = data.get(category) or {}
        for key in ("calls", "prompt_tokens", "output_tokens",
                    "total_tokens"):
            bucket[key] = int(raw.get(key) or 0)
        if not bucket["total_tokens"]:
            bucket["total_tokens"] = (bucket["prompt_tokens"]
                                      + bucket["output_tokens"])
        for group in ("by_model", "by_stage"):
            for name, sub in (raw.get(group) or {}).items():
                entry = {"calls": int(sub.get("calls") or 0),
                         "prompt_tokens": int(sub.get("prompt_tokens") or 0),
                         "output_tokens": int(sub.get("output_tokens") or 0)}
                entry["total_tokens"] = int(
                    sub.get("total_tokens")
                    or entry["prompt_tokens"] + entry["output_tokens"])
                bucket[group][str(name)] = entry
        out[category] = bucket
    return out


def not_recorded_snapshot() -> dict:
    """Honest placeholder for books processed before tracking existed."""
    return {"version": 1, "recorded": False, "history_complete": False,
            "tracking_since_build": "", "started_at": "",
            "updated_at": "",
            "translation": _empty_bucket(), "chat": _empty_bucket()}


def read_token_usage(checkpoint_dir: Path, telemetry_db=None,
                     job_id: str = "") -> dict:
    """Snapshot for the Web UI; never raises, never invents numbers.

    The telemetry DB is authoritative when it knows this book; the
    per-book JSON is the fallback (old books, DB unavailable/corrupt).
    """
    if telemetry_db is not None and job_id:
        try:
            snap = telemetry_db.book_snapshot(job_id)
        except Exception:
            snap = None
        if snap is not None and snap.get("recorded"):
            return snap
    path = Path(checkpoint_dir) / TOKEN_USAGE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return not_recorded_snapshot()
    if not isinstance(data, dict):
        return not_recorded_snapshot()
    return _normalise(data)


class TokenUsageTracker:
    """Thread-safe, cumulative token counter for one book.

    Dual-writes every call to the telemetry DB (authoritative, when a
    DB + job id are supplied) and to ``token_usage.json`` (fallback /
    cache).  On open, an existing JSON aggregate is imported into the
    DB exactly once (see ``TelemetryDB.import_token_usage_json``).
    """

    def __init__(self, checkpoint_dir: Path, build: str = "",
                 telemetry_db=None, job_id: str = "", title: str = "",
                 source_type: str = "", source_language: str = "",
                 conversion_mode: str = "book", status: str = "",
                 run_id: str = ""):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.path = self.checkpoint_dir / TOKEN_USAGE_FILE
        self.build = build
        self.telemetry_db = telemetry_db
        self.job_id = job_id or ""
        self.title = title or ""
        self.run_id = run_id or ""
        self._lock = _tracker_lock(self.path)
        with self._lock:
            existed = self.path.exists()
            if existed:
                self._data = read_token_usage(self.checkpoint_dir)
                if not self._data["recorded"]:
                    # Corrupt file: start fresh but admit history is
                    # partial rather than pretending zero tokens.  If
                    # the DB knows this book, its snapshot below
                    # restores the real totals into the cache.
                    self._data = _normalise({
                        "history_complete": False,
                        "tracking_since_build": build,
                        "started_at": _now()})
            else:
                # Tracking starting on a checkpoint folder that already
                # holds work means earlier tokens were never recorded.
                has_prior_work = self.path.parent.exists() and any(
                    p.name != TOKEN_USAGE_FILE
                    for p in self.path.parent.iterdir())
                self._data = _normalise({
                    "history_complete": not has_prior_work,
                    "tracking_since_build": build,
                    "started_at": _now()})
            self._sync_telemetry(existed=existed, title=title,
                                 source_type=source_type,
                                 source_language=source_language,
                                 conversion_mode=conversion_mode,
                                 status=status)
            self._save()

    def _sync_telemetry(self, existed: bool, title: str,
                        source_type: str, source_language: str,
                        conversion_mode: str, status: str) -> None:
        db = self.telemetry_db
        if db is None or not self.job_id:
            return
        try:
            if existed:
                db.import_token_usage_json(
                    self.job_id, self.checkpoint_dir, build=self.build,
                    title=title, source_type=source_type,
                    source_language=source_language,
                    conversion_mode=conversion_mode)
            db.upsert_book(
                self.job_id, title=title, source_type=source_type,
                source_language=source_language,
                conversion_mode=conversion_mode, status=status,
                recorded=True,
                history_complete=self._data["history_complete"],
                tracking_since_build=(
                    self._data.get("tracking_since_build") or self.build),
                checkpoint_dir=str(self.checkpoint_dir))
            snap = db.book_snapshot(self.job_id)
            if snap and snap.get("recorded"):
                # DB is authoritative; refresh the JSON cache from it
                # (covers corrupt/missing JSON and DB-ahead totals).
                merged = _normalise(snap)
                merged["history_complete"] = bool(
                    snap.get("history_complete")
                    and self._data["history_complete"])
                merged["tracking_since_build"] = (
                    snap.get("tracking_since_build")
                    or self._data.get("tracking_since_build") or "")
                merged["started_at"] = (
                    self._data.get("started_at")
                    or snap.get("started_at") or "")
                self._data = merged
        except Exception:
            pass  # accounting must never break book processing

    def record(self, category: str, stage: str, model: str,
               prompt_tokens: int, output_tokens: int, *,
               backend: str = "", duration_seconds=None,
               eval_seconds=None, status: str = "success",
               attempt: int = 1, unit_type: str = "", unit_ref: str = "",
               event_uuid: str = "") -> None:
        if category not in CATEGORIES:
            category = "translation"
        prompt = max(0, int(prompt_tokens or 0))
        output = max(0, int(output_tokens or 0))
        with self._lock:
            # Reload the cache so a second tracker instance for this
            # book (chat vs pipeline) cannot lose increments.
            fresh = read_token_usage(self.checkpoint_dir)
            if fresh.get("recorded"):
                self._data = fresh
            db_inserted = None
            db = self.telemetry_db
            if db is not None and self.job_id:
                try:
                    db_inserted = db.record_call(
                        self.job_id, category, stage or "generation",
                        model or "unknown", prompt, output,
                        run_id=self.run_id, book_title=self.title,
                        backend=backend,
                        duration_seconds=duration_seconds,
                        eval_seconds=eval_seconds, status=status,
                        attempt=attempt, unit_type=unit_type,
                        unit_ref=unit_ref, build=self.build,
                        event_uuid=event_uuid or uuid.uuid4().hex)
                except Exception:
                    db_inserted = None  # JSON cache still counts it
            if db_inserted is False:
                return  # same event already recorded: no double count
            bucket = self._data[category]
            _add(bucket, prompt, output)
            for group, name in (("by_model", model or "unknown"),
                                ("by_stage", stage or "generation")):
                entry = bucket[group].setdefault(
                    str(name), {"calls": 0, "prompt_tokens": 0,
                                "output_tokens": 0, "total_tokens": 0})
                _add(entry, prompt, output)
            self._data["updated_at"] = _now()
            self._save()

    def snapshot(self) -> dict:
        with self._lock:
            if self.telemetry_db is not None and self.job_id:
                try:
                    snap = self.telemetry_db.book_snapshot(self.job_id)
                except Exception:
                    snap = None
                if snap is not None and snap.get("recorded"):
                    return snap
            return json.loads(json.dumps(self._data))

    def _save(self) -> None:
        try:
            atomic_write_json(self.path, self._data)
        except Exception:
            pass  # accounting must never break book processing

def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
