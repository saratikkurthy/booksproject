"""Local SQLite telemetry DB for token consumption.

One database (``web-data/telemetry.db``) is the authoritative store for
actual local-LLM token usage across every book.  It is stdlib-only,
fully local, and contains no prompt/response text -- only counts and
small dimensions (book, run, category, stage, model, backend, unit
reference, timing, status).

Design notes (full design in ``docs/TELEMETRY_DB.md``):

- ``llm_calls`` is append-only.  One row per usage-bearing LLM response
  (``source='event'``, ``call_count=1``), plus clearly flagged aggregate
  rows imported once from the previous build's per-book
  ``token_usage.json`` (``source='json_import'``/``'json_reconcile'``,
  ``call_count`` = the aggregate's call count).  Imported aggregates are
  never disguised as individual events.
- ``books`` is the job/book dimension; ``runs`` is one row per pipeline
  or chat session; ``imports`` is the exactly-once import marker;
  ``daily_rollups`` is maintained in the same transaction as each call;
  ``schema_migrations`` versions the schema.
- Writes are serialised by a per-path process lock and use WAL +
  ``busy_timeout`` so parallel verse workers never lose or double-count
  a call.  ``event_uuid`` is UNIQUE: recording the same response twice
  is a no-op.
- Accounting must never break book processing: every public method is
  safe to call and failures are swallowed by callers / reported via
  ``available``.  A corrupt DB file is quarantined (renamed, never
  deleted) and recreated; per-book JSON remains as fallback/cache and
  is re-imported into the fresh DB.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import threading
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

TELEMETRY_DB_FILE = "telemetry.db"
SCHEMA_VERSION = 1
CATEGORIES = ("translation", "chat")

# One lock per DB path, shared by every TelemetryDB instance in this
# process (pipeline tracker, chat tracker, Web UI reads), so parallel
# workers and multiple trackers cannot interleave transactions.
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.RLock:
    key = str(Path(path).expanduser().resolve())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _today() -> str:
    return time.strftime("%Y-%m-%d")


_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS books (
    job_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT '',
    source_language TEXT NOT NULL DEFAULT '',
    conversion_mode TEXT NOT NULL DEFAULT 'book',
    status TEXT NOT NULL DEFAULT '',
    recorded INTEGER NOT NULL DEFAULT 0 CHECK (recorded IN (0, 1)),
    history_complete INTEGER NOT NULL DEFAULT 0
        CHECK (history_complete IN (0, 1)),
    tracking_since_build TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    checkpoint_dir TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES books(job_id),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    build TEXT NOT NULL DEFAULT '',
    operation TEXT NOT NULL DEFAULT 'process',
    preset TEXT NOT NULL DEFAULT '',
    main_model TEXT NOT NULL DEFAULT '',
    correction_model TEXT NOT NULL DEFAULT '',
    quality_model TEXT NOT NULL DEFAULT '',
    review_model TEXT NOT NULL DEFAULT '',
    vision_model TEXT NOT NULL DEFAULT '',
    backend TEXT NOT NULL DEFAULT '',
    workers INTEGER
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_uuid TEXT NOT NULL UNIQUE,
    ts TEXT NOT NULL,
    day TEXT GENERATED ALWAYS AS (substr(ts, 1, 10)) STORED,
    job_id TEXT NOT NULL REFERENCES books(job_id),
    run_id TEXT REFERENCES runs(run_id),
    book_title TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL CHECK (category IN ('translation', 'chat')),
    stage TEXT NOT NULL DEFAULT 'generation',
    model TEXT NOT NULL DEFAULT 'unknown',
    backend TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
    output_tokens INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    total_tokens INTEGER GENERATED ALWAYS AS
        (prompt_tokens + output_tokens) STORED,
    call_count INTEGER NOT NULL DEFAULT 1 CHECK (call_count > 0),
    duration_seconds REAL,
    eval_seconds REAL,
    status TEXT NOT NULL DEFAULT 'success',
    attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    unit_type TEXT NOT NULL DEFAULT '',
    unit_ref TEXT NOT NULL DEFAULT '',
    build TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'event'
        CHECK (source IN ('event', 'json_import', 'json_reconcile'))
);
CREATE TABLE IF NOT EXISTS imports (
    import_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES books(job_id),
    source_kind TEXT NOT NULL DEFAULT 'token_usage_json',
    source_path TEXT NOT NULL DEFAULT '',
    source_hash TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    build TEXT NOT NULL DEFAULT '',
    rows_imported INTEGER NOT NULL DEFAULT 0,
    calls_imported INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    UNIQUE (job_id, source_kind, source_hash)
);
CREATE TABLE IF NOT EXISTS daily_rollups (
    day TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES books(job_id),
    category TEXT NOT NULL,
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'event',
    calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    eval_seconds REAL NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (day, job_id, category, stage, model, backend, source)
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_job_category
    ON llm_calls(job_id, category, ts);
CREATE INDEX IF NOT EXISTS idx_llm_calls_model
    ON llm_calls(model, category, day);
CREATE INDEX IF NOT EXISTS idx_llm_calls_stage
    ON llm_calls(stage, category, day);
CREATE INDEX IF NOT EXISTS idx_llm_calls_day_category
    ON llm_calls(day, category);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run
    ON llm_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_job_started
    ON runs(job_id, started_at);
CREATE INDEX IF NOT EXISTS idx_daily_rollups_day
    ON daily_rollups(day, category);
CREATE VIEW IF NOT EXISTS v_book_token_totals AS
    SELECT job_id, category, SUM(call_count) AS calls,
           SUM(prompt_tokens) AS prompt_tokens,
           SUM(output_tokens) AS output_tokens,
           SUM(total_tokens) AS total_tokens,
           SUM(COALESCE(eval_seconds, 0)) AS eval_seconds,
           MIN(ts) AS first_call_at, MAX(ts) AS last_call_at
    FROM llm_calls GROUP BY job_id, category;
CREATE VIEW IF NOT EXISTS v_library_token_totals AS
    SELECT category, SUM(call_count) AS calls,
           SUM(prompt_tokens) AS prompt_tokens,
           SUM(output_tokens) AS output_tokens,
           SUM(total_tokens) AS total_tokens,
           COUNT(DISTINCT job_id) AS books
    FROM llm_calls GROUP BY category;
CREATE VIEW IF NOT EXISTS v_model_token_totals AS
    SELECT model, backend, category, SUM(call_count) AS calls,
           SUM(prompt_tokens) AS prompt_tokens,
           SUM(output_tokens) AS output_tokens,
           SUM(total_tokens) AS total_tokens
    FROM llm_calls GROUP BY model, backend, category;
CREATE VIEW IF NOT EXISTS v_stage_token_totals AS
    SELECT stage, category, SUM(call_count) AS calls,
           SUM(prompt_tokens) AS prompt_tokens,
           SUM(output_tokens) AS output_tokens,
           SUM(total_tokens) AS total_tokens
    FROM llm_calls GROUP BY stage, category;
CREATE VIEW IF NOT EXISTS v_daily_token_totals AS
    SELECT day, category, SUM(calls) AS calls,
           SUM(prompt_tokens) AS prompt_tokens,
           SUM(output_tokens) AS output_tokens,
           SUM(total_tokens) AS total_tokens
    FROM daily_rollups GROUP BY day, category;
"""

_MIGRATIONS = [(1, "initial telemetry schema", _SCHEMA_V1)]


def _bucket() -> dict:
    return {"calls": 0, "prompt_tokens": 0, "output_tokens": 0,
            "total_tokens": 0, "by_model": {}, "by_stage": {}}


def _fill_bucket(bucket: dict, row: dict) -> None:
    bucket["calls"] = int(row.get("calls") or 0)
    bucket["prompt_tokens"] = int(row.get("prompt_tokens") or 0)
    bucket["output_tokens"] = int(row.get("output_tokens") or 0)
    bucket["total_tokens"] = int(row.get("total_tokens") or 0)


class TelemetryDB:
    """Thread-safe local SQLite store for token consumption.

    ``available`` is False only when the DB cannot be opened/created at
    all (e.g. read-only folder); callers then fall back to the per-book
    JSON cache and processing continues.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = _lock_for(self.path)
        self._conn: sqlite3.Connection | None = None
        self.available = False
        self.quarantined_path: str = ""
        with self._lock:
            try:
                self._open()
                self.available = True
            except Exception:
                self.available = False
                self._close_quietly()

    # -- open / migrate / corrupt fallback -------------------------------
    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5.0,
                               check_same_thread=False,
                               isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA wal_autocheckpoint=256")
        return conn

    def _open(self) -> None:
        existed = self.path.is_file() and self.path.stat().st_size > 0
        try:
            self._conn = self._connect()
            if existed:
                row = self._conn.execute(
                    "PRAGMA integrity_check").fetchone()
                if not row or str(row[0]).lower() != "ok":
                    raise sqlite3.DatabaseError(
                        f"integrity_check: {row[0] if row else 'no result'}")
                # Touch the schema: a non-SQLite file fails here.
                self._conn.execute(
                    "SELECT name FROM sqlite_master LIMIT 1").fetchone()
            self._migrate()
        except sqlite3.DatabaseError:
            # Corrupt / not-a-database: quarantine (rename, never delete)
            # and recreate.  Checkpoints and token_usage.json are
            # untouched; the JSON aggregate is re-imported by the
            # tracker, so totals survive.
            self._close_quietly()
            if existed:
                self._quarantine()
            self._conn = self._connect()
            self._migrate()

    def _quarantine(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = self.path.with_name(
            f"{self.path.name}.corrupt-{stamp}")
        suffix = 1
        while target.exists():
            suffix += 1
            target = self.path.with_name(
                f"{self.path.name}.corrupt-{stamp}-{suffix}")
        try:
            self.path.replace(target)
            self.quarantined_path = str(target)
        except OSError:
            self.quarantined_path = ""
        for extra in ("-wal", "-shm"):
            side = Path(str(self.path) + extra)
            if side.exists():
                try:
                    side.replace(Path(str(target) + extra))
                except OSError:
                    pass

    def _close_quietly(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        with self._lock:
            self._close_quietly()
            self.available = False

    def _migrate(self) -> None:
        assert self._conn is not None
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, "
            "description TEXT NOT NULL DEFAULT '')")
        applied = {int(r[0]) for r in self._conn.execute(
            "SELECT version FROM schema_migrations")}
        for version, description, sql in _MIGRATIONS:
            if version in applied:
                continue
            # executescript implicitly commits any open transaction,
            # so do not wrap it in BEGIN/COMMIT; DDL here is
            # idempotent (IF NOT EXISTS) and the version row is
            # written only after the whole script succeeds.
            self._conn.executescript(sql)
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations"
                "(version, applied_at, description) VALUES (?, ?, ?)",
                (version, _now(), description))

    def schema_version(self) -> int:
        if not self.available or self._conn is None:
            return 0
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations"
            ).fetchone()
            return int(row[0]) if row else 0

    def integrity_ok(self) -> bool:
        if not self.available or self._conn is None:
            return False
        with self._lock:
            try:
                row = self._conn.execute(
                    "PRAGMA integrity_check").fetchone()
                return bool(row) and str(row[0]).lower() == "ok"
            except sqlite3.DatabaseError:
                return False

    def checkpoint(self) -> None:
        """Fold the WAL into the main DB file (for backup copies)."""
        if not self.available:
            return
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass

    def db_size_bytes(self) -> int:
        total = 0
        for candidate in (self.path, Path(str(self.path) + "-wal"),
                          Path(str(self.path) + "-shm")):
            try:
                total += candidate.stat().st_size
            except OSError:
                pass
        return total

    # -- books / runs ------------------------------------------------------
    def upsert_book(self, job_id: str, title: str = "",
                    source_type: str = "", source_language: str = "",
                    conversion_mode: str = "book", status: str = "",
                    recorded: bool | None = None,
                    history_complete: bool | None = None,
                    tracking_since_build: str = "",
                    created_at: str = "",
                    checkpoint_dir: str = "") -> None:
        if not self.available or not job_id:
            return
        now = _now()
        with self._lock:
            assert self._conn is not None
            row = self._conn.execute(
                "SELECT * FROM books WHERE job_id=?", (job_id,)).fetchone()
            old = dict(row) if row else {}
            merged = {
                "job_id": job_id,
                "title": title or old.get("title") or "",
                "source_type": source_type or old.get("source_type") or "",
                "source_language": (source_language
                                    or old.get("source_language") or ""),
                "conversion_mode": (conversion_mode
                                    or old.get("conversion_mode") or "book"),
                "status": status or old.get("status") or "",
                # recorded only ever turns on; history_complete only
                # changes when a caller explicitly states it (tracker /
                # JSON import), never as a side effect of recording.
                "recorded": 1 if (recorded or old.get("recorded")) else 0,
                "history_complete": (
                    (1 if history_complete else 0)
                    if history_complete is not None
                    else int(old.get("history_complete") or 0)),
                "tracking_since_build": (
                    old.get("tracking_since_build")
                    or tracking_since_build or ""),
                "created_at": old.get("created_at") or created_at or "",
                "first_seen_at": old.get("first_seen_at") or now,
                "last_seen_at": now,
                "checkpoint_dir": (checkpoint_dir
                                   or old.get("checkpoint_dir") or ""),
            }
            cols = list(merged)
            self._conn.execute(
                f"INSERT OR REPLACE INTO books({', '.join(cols)})"
                f" VALUES ({', '.join('?' for _ in cols)})",
                tuple(merged[c] for c in cols))

    def start_run(self, job_id: str, build: str = "",
                  operation: str = "process", preset: str = "",
                  main_model: str = "", correction_model: str = "",
                  quality_model: str = "", review_model: str = "",
                  vision_model: str = "", backend: str = "",
                  workers: int | None = None) -> str:
        run_id = uuid.uuid4().hex
        if not self.available or not job_id:
            return run_id
        with self._lock:
            assert self._conn is not None
            self.upsert_book(job_id)
            self._conn.execute(
                "INSERT OR IGNORE INTO runs(run_id, job_id, started_at,"
                " status, build, operation, preset, main_model,"
                " correction_model, quality_model, review_model,"
                " vision_model, backend, workers)"
                " VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, job_id, _now(), build or "", operation or "process",
                 preset or "", main_model or "", correction_model or "",
                 quality_model or "", review_model or "",
                 vision_model or "", backend or "", workers))
        return run_id

    def finish_run(self, run_id: str, status: str = "done") -> None:
        if not self.available or not run_id:
            return
        with self._lock:
            assert self._conn is not None
            self._conn.execute(
                "UPDATE runs SET finished_at=?, status=?"
                " WHERE run_id=? AND finished_at IS NULL",
                (_now(), status or "done", run_id))

    # -- recording ---------------------------------------------------------
    def record_call(self, job_id: str, category: str, stage: str,
                    model: str, prompt_tokens: int, output_tokens: int,
                    *, run_id: str = "", book_title: str = "",
                    backend: str = "", duration_seconds=None,
                    eval_seconds=None, status: str = "success",
                    attempt: int = 1, unit_type: str = "",
                    unit_ref: str = "", build: str = "",
                    event_uuid: str = "", ts: str = "",
                    source: str = "event", call_count: int = 1) -> bool:
        """Append one usage row exactly once.  Returns True if inserted."""
        if not self.available or not job_id:
            return False
        if category not in CATEGORIES:
            category = "translation"
        prompt = max(0, int(prompt_tokens or 0))
        output = max(0, int(output_tokens or 0))
        calls = max(1, int(call_count or 1))
        stamp = ts or _now()
        event = event_uuid or uuid.uuid4().hex
        with self._lock:
            assert self._conn is not None
            self.upsert_book(job_id, title=book_title, recorded=True)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO llm_calls(event_uuid, ts,"
                    " job_id, run_id, book_title, category, stage, model,"
                    " backend, prompt_tokens, output_tokens, call_count,"
                    " duration_seconds, eval_seconds, status, attempt,"
                    " unit_type, unit_ref, build, source)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,"
                    " ?, ?, ?, ?, ?, ?)",
                    (event, stamp, job_id, run_id or None,
                     book_title or "", category, stage or "generation",
                     model or "unknown", backend or "", prompt, output,
                     calls,
                     float(duration_seconds)
                     if duration_seconds is not None else None,
                     float(eval_seconds)
                     if eval_seconds is not None else None,
                     status or "success", max(1, int(attempt or 1)),
                     unit_type or "", unit_ref or "", build or "",
                     source if source in ("event", "json_import",
                                          "json_reconcile") else "event"))
                inserted = cur.rowcount > 0
                if inserted:
                    self._conn.execute(
                        "INSERT INTO daily_rollups(day, job_id, category,"
                        " stage, model, backend, source, calls,"
                        " prompt_tokens, output_tokens, total_tokens,"
                        " eval_seconds, updated_at)"
                        " VALUES (?, ?, ?, ?, ?, ?, MAX(?, 0), MAX(?, 0),"
                " ?, ?, ?, ?, ?)"
                        " ON CONFLICT(day, job_id, category, stage, model,"
                        " backend, source) DO UPDATE SET"
                        " calls=daily_rollups.calls + excluded.calls,"
                        " prompt_tokens=daily_rollups.prompt_tokens"
                        "   + excluded.prompt_tokens,"
                        " output_tokens=daily_rollups.output_tokens"
                        "   + excluded.output_tokens,"
                        " total_tokens=daily_rollups.total_tokens"
                        "   + excluded.total_tokens,"
                        " eval_seconds=daily_rollups.eval_seconds"
                        "   + excluded.eval_seconds,"
                        " updated_at=excluded.updated_at",
                        (stamp[:10], job_id, category,
                         stage or "generation", model or "unknown",
                         backend or "",
                         source if source in ("event", "json_import",
                                              "json_reconcile") else "event",
                         calls, prompt, output, prompt + output,
                         float(eval_seconds or 0), _now()))
                    self._conn.execute(
                        "UPDATE books SET recorded=1, last_seen_at=?"
                        " WHERE job_id=?", (_now(), job_id))
                self._conn.execute("COMMIT")
                return inserted
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # -- JSON import / reconcile -------------------------------------------
    def import_token_usage_json(self, job_id: str, checkpoint_dir: Path,
                                build: str = "", title: str = "",
                                source_type: str = "",
                                source_language: str = "",
                                conversion_mode: str = "book") -> dict:
        """Import a per-book ``token_usage.json`` aggregate exactly once.

        First sight: the whole aggregate becomes flagged
        ``json_import`` rows (by model; the JSON never stored the
        model x stage joint distribution, so imported rows use stage
        ``json_import_aggregate`` rather than inventing one).  Later
        calls with the same aggregate are no-ops (import marker).  If
        the JSON total has grown beyond the DB total (a DB write failed
        while the JSON cache succeeded), only the delta is added as
        ``json_reconcile`` rows.  Returns a small report dict.
        """
        report = {"imported": False, "rows": 0, "calls": 0,
                  "total_tokens": 0, "reason": ""}
        if not self.available or not job_id:
            report["reason"] = "telemetry unavailable"
            return report
        path = Path(checkpoint_dir) / "token_usage.json"
        try:
            raw = path.read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            report["reason"] = "no readable token_usage.json"
            return report
        if not isinstance(data, dict) or not data.get("recorded", True):
            report["reason"] = "not recorded"
            return report
        # Hash the aggregate content (not file bytes) so reformatting
        # the same totals does not look like new usage.
        aggregate = {cat: data.get(cat) or {} for cat in CATEGORIES}
        source_hash = hashlib.sha256(json.dumps(
            aggregate, sort_keys=True).encode("utf-8")).hexdigest()
        with self._lock:
            assert self._conn is not None
            self.upsert_book(
                job_id, title=title, source_type=source_type,
                source_language=source_language,
                conversion_mode=conversion_mode, recorded=True,
                history_complete=bool(data.get("history_complete", True)),
                tracking_since_build=str(
                    data.get("tracking_since_build") or build or ""),
                checkpoint_dir=str(checkpoint_dir))
            seen = self._conn.execute(
                "SELECT 1 FROM imports WHERE job_id=?"
                " AND source_kind='token_usage_json' AND source_hash=?",
                (job_id, source_hash)).fetchone()
            if seen:
                report["reason"] = "already imported"
                return report
            first_import = (
                self._conn.execute(
                    "SELECT 1 FROM imports WHERE job_id=?"
                    " AND source_kind='token_usage_json' LIMIT 1",
                    (job_id,)).fetchone() is None
                and self._conn.execute(
                    "SELECT 1 FROM llm_calls WHERE job_id=? LIMIT 1",
                    (job_id,)).fetchone() is None)
            source = "json_import" if first_import else "json_reconcile"
            ts = str(data.get("updated_at") or data.get("started_at")
                     or _now())
            rows = calls = total = 0
            for category in CATEGORIES:
                bucket = data.get(category) or {}
                by_model = bucket.get("by_model") or {}
                # Delta against what the DB already holds for this
                # category+model, so a reconcile never double-counts
                # events that were recorded live.
                existing = {
                    str(r["model"]): r for r in self._conn.execute(
                        "SELECT model, SUM(call_count) AS calls,"
                        " SUM(prompt_tokens) AS prompt_tokens,"
                        " SUM(output_tokens) AS output_tokens"
                        " FROM llm_calls WHERE job_id=? AND category=?"
                        " GROUP BY model", (job_id, category))}
                entries = []
                if by_model:
                    for model, sub in by_model.items():
                        entries.append((str(model), sub or {}))
                elif int(bucket.get("calls") or 0):
                    entries.append(("unknown", bucket))
                for model, sub in entries:
                    have = existing.get(model)
                    d_calls = int(sub.get("calls") or 0) - int(
                        have["calls"] if have else 0)
                    d_prompt = int(sub.get("prompt_tokens") or 0) - int(
                        have["prompt_tokens"] if have else 0)
                    d_output = int(sub.get("output_tokens") or 0) - int(
                        have["output_tokens"] if have else 0)
                    if d_calls <= 0 and d_prompt <= 0 and d_output <= 0:
                        continue
                    inserted = self.record_call(
                        job_id, category, "json_import_aggregate", model,
                        max(0, d_prompt), max(0, d_output),
                        book_title=title, backend="",
                        status="imported", build=build, ts=ts,
                        source=source, call_count=max(1, d_calls),
                        event_uuid=hashlib.sha256(
                            f"{job_id}|{source_hash}|{category}|{model}"
                            .encode("utf-8")).hexdigest())
                    if inserted:
                        rows += 1
                        calls += max(1, d_calls)
                        total += max(0, d_prompt) + max(0, d_output)
            self._conn.execute(
                "INSERT OR IGNORE INTO imports(job_id, source_kind,"
                " source_path, source_hash, imported_at, build,"
                " rows_imported, calls_imported, total_tokens)"
                " VALUES (?, 'token_usage_json', ?, ?, ?, ?, ?, ?, ?)",
                (job_id, str(path), source_hash, _now(), build or "",
                 rows, calls, total))
            report.update({"imported": rows > 0, "rows": rows,
                           "calls": calls, "total_tokens": total,
                           "reason": source if rows else "no delta"})
            return report

    # -- queries -------------------------------------------------------------
    def _rows(self, sql: str, params=()) -> list[dict]:
        if not self.available or self._conn is None:
            return []
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params)]

    def book_row(self, job_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM books WHERE job_id=?", (job_id,))
        return rows[0] if rows else None

    def book_snapshot(self, job_id: str) -> dict | None:
        """Per-book snapshot in the token_usage.json shape (UI/report).

        Returns None when the DB has never seen this book, so callers
        can fall back to JSON / Not recorded honestly.
        """
        if not self.available:
            return None
        book = self.book_row(job_id)
        if book is None:
            return None
        if not book.get("recorded"):
            return {"version": 1, "recorded": False,
                    "history_complete": False, "tracking_since_build": "",
                    "started_at": "", "updated_at": "",
                    "translation": _bucket(), "chat": _bucket(),
                    "source": "telemetry_db"}
        snap = {
            "version": 1, "recorded": True,
            "history_complete": bool(book.get("history_complete")),
            "tracking_since_build": book.get("tracking_since_build") or "",
            "started_at": book.get("first_seen_at") or "",
            "updated_at": book.get("last_seen_at") or "",
            "source": "telemetry_db",
        }
        for category in CATEGORIES:
            bucket = _bucket()
            totals = self._rows(
                "SELECT * FROM v_book_token_totals"
                " WHERE job_id=? AND category=?", (job_id, category))
            if totals:
                _fill_bucket(bucket, totals[0])
                snap["updated_at"] = max(
                    snap["updated_at"],
                    str(totals[0].get("last_call_at") or ""))
            for group, column in (("by_model", "model"),
                                  ("by_stage", "stage")):
                for row in self._rows(
                        f"SELECT {column} AS name,"
                        " SUM(call_count) AS calls,"
                        " SUM(prompt_tokens) AS prompt_tokens,"
                        " SUM(output_tokens) AS output_tokens,"
                        " SUM(total_tokens) AS total_tokens"
                        " FROM llm_calls WHERE job_id=? AND category=?"
                        f" GROUP BY {column}", (job_id, category)):
                    entry = _bucket()
                    _fill_bucket(entry, row)
                    entry.pop("by_model", None)
                    entry.pop("by_stage", None)
                    bucket[group][str(row["name"])] = entry
            snap[category] = bucket
        return snap

    def book_totals(self, job_id: str) -> list[dict]:
        return self._rows(
            "SELECT * FROM v_book_token_totals WHERE job_id=?"
            " ORDER BY category", (job_id,))

    def library_totals(self) -> list[dict]:
        return self._rows(
            "SELECT * FROM v_library_token_totals ORDER BY category")

    def by_model(self, job_id: str = "") -> list[dict]:
        if job_id:
            return self._rows(
                "SELECT model, backend, category,"
                " SUM(call_count) AS calls,"
                " SUM(prompt_tokens) AS prompt_tokens,"
                " SUM(output_tokens) AS output_tokens,"
                " SUM(total_tokens) AS total_tokens FROM llm_calls"
                " WHERE job_id=? GROUP BY model, backend, category"
                " ORDER BY total_tokens DESC", (job_id,))
        return self._rows(
            "SELECT * FROM v_model_token_totals"
            " ORDER BY total_tokens DESC")

    def by_stage(self, job_id: str = "") -> list[dict]:
        if job_id:
            return self._rows(
                "SELECT stage, category, SUM(call_count) AS calls,"
                " SUM(prompt_tokens) AS prompt_tokens,"
                " SUM(output_tokens) AS output_tokens,"
                " SUM(total_tokens) AS total_tokens FROM llm_calls"
                " WHERE job_id=? GROUP BY stage, category"
                " ORDER BY total_tokens DESC", (job_id,))
        return self._rows(
            "SELECT * FROM v_stage_token_totals"
            " ORDER BY total_tokens DESC")

    def daily(self, days: int = 30) -> list[dict]:
        return self._rows(
            "SELECT * FROM v_daily_token_totals"
            " ORDER BY day DESC, category LIMIT ?",
            (max(1, int(days)) * 2,))

    def today_totals(self) -> list[dict]:
        return self._rows(
            "SELECT category, SUM(calls) AS calls,"
            " SUM(prompt_tokens) AS prompt_tokens,"
            " SUM(output_tokens) AS output_tokens,"
            " SUM(total_tokens) AS total_tokens FROM daily_rollups"
            " WHERE day=? GROUP BY category", (_today(),))

    def summary(self) -> dict:
        """Settings/Progress telemetry summary payload."""
        library = {r["category"]: r for r in self.library_totals()}
        today = {r["category"]: r for r in self.today_totals()}
        books = self._rows(
            "SELECT COUNT(*) AS books,"
            " SUM(recorded) AS recorded_books,"
            " SUM(CASE WHEN recorded=1 AND history_complete=0"
            "     THEN 1 ELSE 0 END) AS partial_books FROM books")
        counts = self._rows(
            "SELECT COUNT(*) AS event_rows,"
            " COALESCE(SUM(call_count), 0) AS calls FROM llm_calls")
        return {
            "available": self.available,
            "db_path": str(self.path),
            "db_size_bytes": self.db_size_bytes(),
            "schema_version": self.schema_version(),
            "integrity_ok": self.integrity_ok(),
            "quarantined_path": self.quarantined_path,
            "books": int(books[0]["books"] or 0) if books else 0,
            "recorded_books": int(
                books[0]["recorded_books"] or 0) if books else 0,
            "partial_books": int(
                books[0]["partial_books"] or 0) if books else 0,
            "event_rows": int(counts[0]["event_rows"] or 0) if counts else 0,
            "library": library,
            "today": today,
            "by_model": self.by_model(),
            "by_stage": self.by_stage(),
            "daily": self.daily(14),
        }

    def tokens_per_unit(self, job_id: str, units: int,
                        category: str = "translation") -> dict:
        totals = self.book_totals(job_id)
        row = next((r for r in totals if r["category"] == category), {})
        total = int(row.get("total_tokens") or 0)
        return {"job_id": job_id, "category": category, "units": units,
                "total_tokens": total,
                "tokens_per_unit": (round(total / units, 1)
                                    if units else None)}


    # -- viewer ------------------------------------------------------------
    @staticmethod
    def parse_viewer_filters(params: dict | None = None) -> dict:
        """Validate/normalise Telemetry Viewer query params.

        Unknown params are ignored by the Web layer; known params with
        bad values raise ValueError so the API can return HTTP 400
        instead of silently showing the wrong totals.
        """
        params = params or {}
        def one(name, default=""):
            value = params.get(name, default)
            if isinstance(value, (list, tuple)):
                value = value[0] if value else default
            return str(value or "").strip()
        range_name = one("range", "all").lower() or "all"
        if range_name not in ("today", "7d", "30d", "all", "custom"):
            raise ValueError("range must be today, 7d, 30d, all or custom")
        today = date.today()
        date_from = date_to = ""
        if range_name == "today":
            date_from = date_to = today.isoformat()
        elif range_name == "7d":
            date_from = (today - timedelta(days=6)).isoformat()
            date_to = today.isoformat()
        elif range_name == "30d":
            date_from = (today - timedelta(days=29)).isoformat()
            date_to = today.isoformat()
        elif range_name == "custom":
            date_from, date_to = one("from"), one("to")
            for label, value in (("from", date_from), ("to", date_to)):
                if value:
                    try:
                        date.fromisoformat(value)
                    except ValueError:
                        raise ValueError(
                            f"{label} must be YYYY-MM-DD") from None
            if date_from and date_to and date_from > date_to:
                raise ValueError("from date must be on or before to date")
        category = one("category", "translation").lower() or "translation"
        if category not in ("translation", "chat", "all"):
            raise ValueError("category must be translation, chat or all")
        book_sort = one("book_sort", "tokens").lower() or "tokens"
        if book_sort not in ("tokens", "recent", "name"):
            raise ValueError("book_sort must be tokens, recent or name")
        sort = one("sort", "ts").lower() or "ts"
        if sort not in ("ts", "total_tokens", "prompt_tokens",
                        "output_tokens", "duration_seconds"):
            raise ValueError("unsupported sort")
        direction = one("direction", "desc").lower() or "desc"
        if direction not in ("asc", "desc"):
            raise ValueError("direction must be asc or desc")
        try:
            page = int(one("page", "1") or 1)
            page_size = int(one("page_size", "25") or 25)
        except ValueError:
            raise ValueError("page and page_size must be numbers") from None
        return {
            "range": range_name, "from": date_from, "to": date_to,
            "book": one("book")[:200], "model": one("model")[:200],
            "stage": one("stage")[:100], "category": category,
            "status": one("status")[:50], "q": one("q")[:200],
            "sort": sort, "direction": direction,
            "book_sort": book_sort,
            "page": max(1, page),
            "page_size": min(100, max(5, page_size)),
        }

    @staticmethod
    def _viewer_where(filters: dict, alias: str = "c",
                      exclude_date: bool = False):
        clauses, params = [], []
        a = f"{alias}." if alias else ""
        if not exclude_date:
            if filters.get("from"):
                clauses.append(f"{a}day >= ?"); params.append(filters["from"])
            if filters.get("to"):
                clauses.append(f"{a}day <= ?"); params.append(filters["to"])
        if filters.get("book"):
            clauses.append(f"{a}job_id = ?"); params.append(filters["book"])
        if filters.get("model"):
            clauses.append(f"{a}model = ?"); params.append(filters["model"])
        if filters.get("stage"):
            clauses.append(f"{a}stage = ?"); params.append(filters["stage"])
        if filters.get("category") in CATEGORIES:
            clauses.append(f"{a}category = ?")
            params.append(filters["category"])
        if filters.get("status"):
            clauses.append(f"{a}status = ?"); params.append(filters["status"])
        if filters.get("q"):
            term = "%" + filters["q"].replace("\\", "\\\\") \
                .replace("%", "\\%").replace("_", "\\_") + "%"
            clauses.append(
                f"({a}book_title LIKE ? ESCAPE '\\' OR {a}unit_ref LIKE ?"
                f" ESCAPE '\\' OR {a}unit_type LIKE ? ESCAPE '\\'"
                f" OR {a}model LIKE ? ESCAPE '\\'"
                f" OR {a}stage LIKE ? ESCAPE '\\')")
            params.extend([term] * 5)
        return (" WHERE " + " AND ".join(clauses) if clauses else ""), params

    def _aggregate(self, filters: dict, exclude_date: bool = False,
                   extra_where: str = "", extra_params=()) -> dict:
        where, params = self._viewer_where(filters, exclude_date=exclude_date)
        if extra_where:
            where = (where + " AND " + extra_where) if where \
                else " WHERE " + extra_where
            params = params + list(extra_params)
        rows = self._rows(
            "SELECT COALESCE(SUM(c.call_count),0) AS calls,"
            " COALESCE(SUM(c.prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(c.output_tokens),0) AS output_tokens,"
            " COALESCE(SUM(c.total_tokens),0) AS total_tokens,"
            " COALESCE(SUM(c.duration_seconds),0) AS duration_seconds,"
            " COALESCE(SUM(c.eval_seconds),0) AS eval_seconds,"
            " COUNT(DISTINCT c.job_id) AS books,"
            " COUNT(DISTINCT c.model) AS models,"
            " MIN(c.ts) AS first_call_at, MAX(c.ts) AS last_call_at"
            f" FROM llm_calls c{where}", params)
        row = rows[0] if rows else {}
        calls = int(row.get("calls") or 0)
        total = int(row.get("total_tokens") or 0)
        output = int(row.get("output_tokens") or 0)
        eval_seconds = float(row.get("eval_seconds") or 0)
        return {
            "calls": calls,
            "prompt_tokens": int(row.get("prompt_tokens") or 0),
            "output_tokens": output, "total_tokens": total,
            "duration_seconds": round(
                float(row.get("duration_seconds") or 0), 3),
            "eval_seconds": round(eval_seconds, 3),
            "books": int(row.get("books") or 0),
            "models": int(row.get("models") or 0),
            "avg_tokens_per_call": round(total / calls, 1) if calls else 0,
            "output_tokens_per_second": (
                round(output / eval_seconds, 1) if eval_seconds > 0 else None),
            "first_call_at": row.get("first_call_at") or "",
            "last_call_at": row.get("last_call_at") or "",
        }

    def viewer(self, params: dict | None = None) -> dict:
        """One filtered payload for the Telemetry Viewer page.

        Read-only.  Aggregates are computed in SQL; recent calls are
        paginated (page_size capped at 100).  Period cards (today /
        7d / 30d) respect every filter except the date range itself.
        """
        filters = self.parse_viewer_filters(params)
        if not self.available:
            return {"available": False, "filters": filters,
                    "summary": self._empty_aggregate(),
                    "periods": {}, "daily": [], "by_book": [],
                    "book_sections": [],
                    "by_model": [], "by_stage": [], "by_category": [],
                    "runs": [], "calls": {"items": [], "page": 1,
                    "page_size": filters["page_size"], "total": 0,
                    "pages": 1}, "facets": {}, "book_detail": None,
                    "db": {"size_bytes": self.db_size_bytes(),
                           "schema_version": 0, "integrity_ok": False}}
        where, sql_params = self._viewer_where(filters)
        today = date.today()
        periods = {}
        for name, days in (("today", 1), ("last_7_days", 7),
                           ("last_30_days", 30)):
            start = (today - timedelta(days=days - 1)).isoformat()
            periods[name] = self._aggregate(
                filters, exclude_date=True,
                extra_where="c.day >= ? AND c.day <= ?",
                extra_params=(start, today.isoformat()))
        # Chat is always reported separately, even when the viewer is
        # filtered to translation (and vice versa for translation).
        category_totals = {}
        for category in CATEGORIES:
            f = dict(filters, category=category)
            category_totals[category] = self._aggregate(f)
        daily = self._rows(
            "SELECT c.day, SUM(c.call_count) AS calls,"
            " SUM(c.prompt_tokens) AS prompt_tokens,"
            " SUM(c.output_tokens) AS output_tokens,"
            " SUM(c.total_tokens) AS total_tokens FROM llm_calls c"
            + where + " GROUP BY c.day ORDER BY c.day DESC LIMIT 366",
            sql_params)
        daily.reverse()
        by_model = self._rows(
            "SELECT c.model, c.backend, SUM(c.call_count) AS calls,"
            " SUM(c.prompt_tokens) AS prompt_tokens,"
            " SUM(c.output_tokens) AS output_tokens,"
            " SUM(c.total_tokens) AS total_tokens,"
            " MAX(c.ts) AS last_call_at FROM llm_calls c" + where
            + " GROUP BY c.model, c.backend"
              " ORDER BY total_tokens DESC LIMIT 100", sql_params)
        by_stage = self._rows(
            "SELECT c.stage, SUM(c.call_count) AS calls,"
            " SUM(c.prompt_tokens) AS prompt_tokens,"
            " SUM(c.output_tokens) AS output_tokens,"
            " SUM(c.total_tokens) AS total_tokens,"
            " MAX(c.ts) AS last_call_at FROM llm_calls c" + where
            + " GROUP BY c.stage ORDER BY total_tokens DESC LIMIT 100",
            sql_params)
        by_category = self._rows(
            "SELECT c.category, SUM(c.call_count) AS calls,"
            " SUM(c.prompt_tokens) AS prompt_tokens,"
            " SUM(c.output_tokens) AS output_tokens,"
            " SUM(c.total_tokens) AS total_tokens FROM llm_calls c"
            + where + " GROUP BY c.category ORDER BY total_tokens DESC",
            sql_params)
        # By-book keeps Not-recorded / zero rows visible (LEFT JOIN with
        # the call filters in ON), unless a specific book is selected.
        join_where, join_params = self._viewer_where(filters)
        join_sql = join_where.replace(" WHERE ", " AND ", 1) \
            if join_where else ""
        book_where, book_params = "", []
        if filters["book"]:
            book_where = " WHERE b.job_id = ?"
            book_params = [filters["book"]]
        by_book = self._rows(
            "SELECT b.job_id, b.title, b.source_type, b.source_language,"
            " b.conversion_mode, b.status, b.recorded,"
            " b.history_complete, b.tracking_since_build,"
            " COALESCE(SUM(c.call_count),0) AS calls,"
            " COALESCE(SUM(c.prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(c.output_tokens),0) AS output_tokens,"
            " COALESCE(SUM(c.total_tokens),0) AS total_tokens,"
            " MAX(c.ts) AS last_call_at FROM books b"
            " LEFT JOIN llm_calls c ON c.job_id = b.job_id" + join_sql
            + book_where
            + " GROUP BY b.job_id ORDER BY total_tokens DESC,"
              " b.title COLLATE NOCASE LIMIT 200",
            join_params + book_params)
        for row in by_book:
            row["history_label"] = (
                "Not recorded" if not row.get("recorded")
                else "Complete" if row.get("history_complete")
                else "Since tracking started")
        # Visual per-book sections: translation is always the headline
        # (chat is a separate small subtotal), even if the advanced
        # category filter is set to chat/all.  Stage/model/daily and
        # the newest calls/runs are grouped in SQL, not per book.
        def _grouped(category, group_sql, select_sql, order_sql=""):
            f = dict(filters, category=category)
            w, prm = self._viewer_where(f)
            return self._rows(
                select_sql + " FROM llm_calls c" + w
                + " GROUP BY " + group_sql + order_sql, prm)
        _agg = ("COALESCE(SUM(c.call_count),0) AS calls,"
                " COALESCE(SUM(c.prompt_tokens),0) AS prompt_tokens,"
                " COALESCE(SUM(c.output_tokens),0) AS output_tokens,"
                " COALESCE(SUM(c.total_tokens),0) AS total_tokens,"
                " COALESCE(SUM(c.duration_seconds),0)"
                " AS duration_seconds,"
                " COALESCE(SUM(c.eval_seconds),0) AS eval_seconds,"
                " MAX(c.ts) AS last_call_at")
        trans_by_book = {r["job_id"]: r for r in _grouped(
            "translation", "c.job_id",
            f"SELECT c.job_id, {_agg}")}
        chat_by_book = {r["job_id"]: r for r in _grouped(
            "chat", "c.job_id", f"SELECT c.job_id, {_agg}")}
        def _by_job(rows):
            out = {}
            for r in rows:
                out.setdefault(r["job_id"], []).append(r)
            return out
        stages_by_book = _by_job(_grouped(
            "translation", "c.job_id, c.stage",
            f"SELECT c.job_id, c.stage, {_agg}",
            " ORDER BY total_tokens DESC"))
        models_by_book = _by_job(_grouped(
            "translation", "c.job_id, c.model, c.backend",
            f"SELECT c.job_id, c.model, c.backend, {_agg}",
            " ORDER BY total_tokens DESC"))
        daily_by_book = _by_job(_grouped(
            "translation", "c.job_id, c.day",
            "SELECT c.job_id, c.day,"
            " COALESCE(SUM(c.call_count),0) AS calls,"
            " COALESCE(SUM(c.prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(c.output_tokens),0) AS output_tokens,"
            " COALESCE(SUM(c.total_tokens),0) AS total_tokens",
            " ORDER BY c.day"))
        trans_where, trans_params = self._viewer_where(
            dict(filters, category="translation"))
        recent_by_book = _by_job(self._rows(
            "SELECT * FROM (SELECT c.job_id, c.ts, c.stage, c.model,"
            " c.prompt_tokens, c.output_tokens, c.total_tokens,"
            " c.call_count, c.duration_seconds, c.status, c.unit_type,"
            " c.unit_ref, ROW_NUMBER() OVER (PARTITION BY c.job_id"
            " ORDER BY c.ts DESC, c.id DESC) AS rn FROM llm_calls c"
            + trans_where + ") WHERE rn <= 5"
              " ORDER BY job_id, ts DESC", trans_params))
        for rows in recent_by_book.values():
            for r in rows:
                r.pop("rn", None)
        empty_agg = {"calls": 0, "prompt_tokens": 0,
                     "output_tokens": 0, "total_tokens": 0,
                     "duration_seconds": 0, "eval_seconds": 0,
                     "last_call_at": ""}
        book_sections = []
        library_translation = sum(
            int(r.get("total_tokens") or 0)
            for r in trans_by_book.values())
        for base in by_book:
            jid = base["job_id"]
            trans = {**empty_agg, **(trans_by_book.get(jid) or {})}
            chat = {**empty_agg, **(chat_by_book.get(jid) or {})}
            for agg in (trans, chat):
                calls_n = int(agg.get("calls") or 0)
                total_n = int(agg.get("total_tokens") or 0)
                output_n = int(agg.get("output_tokens") or 0)
                eval_s = float(agg.get("eval_seconds") or 0)
                agg["avg_tokens_per_call"] = (
                    round(total_n / calls_n, 1) if calls_n else 0)
                agg["output_tokens_per_second"] = (
                    round(output_n / eval_s, 1) if eval_s > 0 else None)
            book_sections.append({
                **base,
                "cover_url": "",
                "translation": trans, "chat": chat,
                "share_percent": (
                    round(100 * int(trans["total_tokens"])
                          / library_translation, 1)
                    if library_translation else 0),
                "by_stage": stages_by_book.get(jid, []),
                "by_model": models_by_book.get(jid, []),
                "daily": daily_by_book.get(jid, [])[-30:],
                "recent_calls": recent_by_book.get(jid, []),
                "runs": [],
            })
        if filters["book_sort"] == "recent":
            book_sections.sort(
                key=lambda r: (r["translation"].get("last_call_at") or "",
                               r["translation"]["total_tokens"]),
                reverse=True)
        elif filters["book_sort"] == "name":
            book_sections.sort(
                key=lambda r: (r.get("title") or r["job_id"]).casefold())
        else:
            book_sections.sort(
                key=lambda r: (-r["translation"]["total_tokens"],
                               (r.get("title") or "").casefold()))
        runs = self._rows(
            "SELECT r.run_id, r.job_id, b.title AS book_title,"
            " r.started_at, r.finished_at, r.status, r.build,"
            " r.operation, r.main_model, r.correction_model, r.backend,"
            " r.workers, COALESCE(SUM(c.call_count),0) AS calls,"
            " COALESCE(SUM(c.prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(c.output_tokens),0) AS output_tokens,"
            " COALESCE(SUM(c.total_tokens),0) AS total_tokens"
            " FROM runs r JOIN books b ON b.job_id = r.job_id"
            " LEFT JOIN llm_calls c ON c.run_id = r.run_id"
            + join_sql.replace("c.job_id", "c.job_id")
            + (" WHERE r.job_id = ?" if filters["book"] else "")
            + " GROUP BY r.run_id ORDER BY r.started_at DESC LIMIT 100",
            join_params + book_params)
        runs_by_book = _by_job(runs)
        for section in book_sections:
            section["runs"] = runs_by_book.get(section["job_id"], [])[:3]
        # Recent calls, paginated + sortable (whitelisted sort column).
        count_rows = self._rows(
            "SELECT COUNT(*) AS n FROM llm_calls c" + where, sql_params)
        total_calls = int(count_rows[0]["n"] or 0) if count_rows else 0
        page_size = filters["page_size"]
        pages = max(1, -(-total_calls // page_size))
        page = min(filters["page"], pages)
        sort_col = {"ts": "c.ts", "total_tokens": "c.total_tokens",
                    "prompt_tokens": "c.prompt_tokens",
                    "output_tokens": "c.output_tokens",
                    "duration_seconds": "c.duration_seconds"}[filters["sort"]]
        direction = "ASC" if filters["direction"] == "asc" else "DESC"
        calls = self._rows(
            "SELECT c.id, c.ts, c.day, c.job_id, c.run_id, c.book_title,"
            " c.category, c.stage, c.model, c.backend, c.prompt_tokens,"
            " c.output_tokens, c.total_tokens, c.call_count,"
            " c.duration_seconds, c.eval_seconds, c.status, c.attempt,"
            " c.unit_type, c.unit_ref, c.build, c.source"
            " FROM llm_calls c" + where
            + f" ORDER BY {sort_col} {direction}, c.id {direction}"
              " LIMIT ? OFFSET ?",
            sql_params + [page_size, (page - 1) * page_size])
        facets = {
            "books": self._rows(
                "SELECT job_id, title, recorded, history_complete"
                " FROM books ORDER BY title COLLATE NOCASE LIMIT 500"),
            "models": [r["model"] for r in self._rows(
                "SELECT DISTINCT model FROM llm_calls ORDER BY model")],
            "stages": [r["stage"] for r in self._rows(
                "SELECT DISTINCT stage FROM llm_calls ORDER BY stage")],
            "statuses": [r["status"] for r in self._rows(
                "SELECT DISTINCT status FROM llm_calls ORDER BY status")],
        }
        book_detail = None
        if filters["book"]:
            detail = next((r for r in by_book
                           if r["job_id"] == filters["book"]), None)
            if detail is not None:
                book_detail = {
                    "book": detail,
                    "summary": self._aggregate(filters),
                    "daily": daily, "by_model": by_model,
                    "by_stage": by_stage, "runs": runs,
                }
        books_meta = self._rows(
            "SELECT COUNT(*) AS books, COALESCE(SUM(recorded),0)"
            " AS recorded_books, COALESCE(SUM(CASE WHEN recorded=1"
            " AND history_complete=0 THEN 1 ELSE 0 END),0)"
            " AS partial_books FROM books")
        return {
            "available": True, "filters": filters,
            "summary": self._aggregate(filters),
            "periods": periods, "category_totals": category_totals,
            "daily": daily, "by_book": by_book,
            "book_sections": book_sections, "by_model": by_model,
            "by_stage": by_stage, "by_category": by_category,
            "runs": runs,
            "calls": {"items": calls, "page": page,
                      "page_size": page_size, "total": total_calls,
                      "pages": pages},
            "facets": facets, "book_detail": book_detail,
            "books_meta": books_meta[0] if books_meta else {},
            "db": {"path": str(self.path),
                   "size_bytes": self.db_size_bytes(),
                   "schema_version": self.schema_version(),
                   "integrity_ok": self.integrity_ok(),
                   "quarantined_path": self.quarantined_path},
        }

    @staticmethod
    def _empty_aggregate() -> dict:
        return {"calls": 0, "prompt_tokens": 0, "output_tokens": 0,
                "total_tokens": 0, "duration_seconds": 0,
                "eval_seconds": 0, "books": 0, "models": 0,
                "avg_tokens_per_call": 0,
                "output_tokens_per_second": None,
                "first_call_at": "", "last_call_at": ""}

    # -- export --------------------------------------------------------------
    _EXPORT_COLUMNS = (
        "id", "event_uuid", "ts", "day", "job_id", "run_id",
        "book_title", "category", "stage", "model", "backend",
        "prompt_tokens", "output_tokens", "total_tokens", "call_count",
        "duration_seconds", "eval_seconds", "status", "attempt",
        "unit_type", "unit_ref", "build", "source")

    def export_rows(self, job_id: str = "",
                    params: dict | None = None) -> list[dict]:
        sql = ("SELECT " + ", ".join(
            "c." + c for c in self._EXPORT_COLUMNS) + " FROM llm_calls c")
        if params:
            filters = self.parse_viewer_filters(params)
            if job_id and not filters["book"]:
                filters["book"] = job_id
            where, sql_params = self._viewer_where(filters)
            return self._rows(sql + where + " ORDER BY c.id", sql_params)
        if job_id:
            return self._rows(sql + " WHERE c.job_id=? ORDER BY c.id",
                              (job_id,))
        return self._rows(sql + " ORDER BY c.id")

    def export_csv(self, job_id: str = "",
                   params: dict | None = None) -> bytes:
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(self._EXPORT_COLUMNS),
                                extrasaction="ignore")
        writer.writeheader()
        for row in self.export_rows(job_id, params):
            writer.writerow(row)
        return out.getvalue().encode("utf-8")

    def export_json(self, job_id: str = "",
                    params: dict | None = None) -> bytes:
        if params:
            viewer = self.viewer(params)
            book_ids = {r["job_id"] for r in viewer["by_book"]}
            payload = {
                "exported_at": _now(),
                "schema_version": self.schema_version(),
                "filters": viewer["filters"],
                "summary": viewer["summary"],
                "periods": viewer["periods"],
                "by_book": viewer["by_book"],
                "book_sections": viewer.get("book_sections", []),
                "by_model": viewer["by_model"],
                "by_stage": viewer["by_stage"],
                "daily": viewer["daily"],
                "books": [r for r in self._rows(
                    "SELECT * FROM books ORDER BY job_id")
                    if r["job_id"] in book_ids],
                "runs": viewer["runs"],
                "llm_calls": self.export_rows(job_id, params),
            }
        else:
            payload = {
                "exported_at": _now(),
                "schema_version": self.schema_version(),
                "summary": self.summary(),
                "books": self._rows("SELECT * FROM books ORDER BY job_id"),
                "runs": self._rows(
                    "SELECT * FROM runs ORDER BY started_at"),
                "llm_calls": self.export_rows(job_id),
            }
        return json.dumps(payload, ensure_ascii=False,
                          indent=2).encode("utf-8")


def open_telemetry(data_dir: Path) -> TelemetryDB:
    """Open (creating if needed) ``<data_dir>/telemetry.db`` safely."""
    return TelemetryDB(Path(data_dir) / TELEMETRY_DB_FILE)
