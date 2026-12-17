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

    # -- export --------------------------------------------------------------
    _EXPORT_COLUMNS = (
        "id", "event_uuid", "ts", "day", "job_id", "run_id",
        "book_title", "category", "stage", "model", "backend",
        "prompt_tokens", "output_tokens", "total_tokens", "call_count",
        "duration_seconds", "eval_seconds", "status", "attempt",
        "unit_type", "unit_ref", "build", "source")

    def export_rows(self, job_id: str = "") -> list[dict]:
        sql = ("SELECT " + ", ".join(self._EXPORT_COLUMNS)
               + " FROM llm_calls")
        if job_id:
            return self._rows(sql + " WHERE job_id=? ORDER BY id",
                              (job_id,))
        return self._rows(sql + " ORDER BY id")

    def export_csv(self, job_id: str = "") -> bytes:
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(self._EXPORT_COLUMNS),
                                extrasaction="ignore")
        writer.writeheader()
        for row in self.export_rows(job_id):
            writer.writerow(row)
        return out.getvalue().encode("utf-8")

    def export_json(self, job_id: str = "") -> bytes:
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
