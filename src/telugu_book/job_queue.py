"""Persistent FIFO queue of book job ids for the web UI.

The coordinator (web.py) owns job records themselves (``jobs/<id>/job.json``);
this module only remembers *order* and which job is currently running, so a
queue survives a server restart and can be reordered/cancelled from the UI
while another book is processing.

Storage: one small JSON file, rewritten atomically (tmp file + replace) on
every change. ``JobQueue(path)`` accepts either the queue file itself
(``.../job-queue.json``) or a data directory, in which case the file is
``<dir>/job-queue.json``. Every operation reloads from disk first, so a new
instance (restart) or a second instance sees the same state; a threading
lock serialises operations within a process. It is not a multi-process
lock -- the web server is a single process.

States: an entry is ``queued`` or ``running``. At most one entry is
running (one heavy job at a time, matching JobManager's run lock);
``mark_started`` refuses to start a second job while one is running.
Finished/failed/cancelled entries are removed, not kept as history --
job.json already records the outcome.

A ``running`` entry is only meaningful while the process that started
it is alive. If the server is quit/killed mid-job the entry survives on
disk with no live worker behind it; left alone it blocks the queue
forever (``enqueue`` dedupes against it, ``next_queued`` skips it, and
``mark_started`` refuses everything else). The coordinator therefore
calls :meth:`JobQueue.recover_stale_running` on startup -- and before
enqueueing -- whenever it knows no live worker owns the running entry.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Union

QUEUE_FILENAME = "job-queue.json"
QUEUED = "queued"
RUNNING = "running"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobQueue:
    """Ordered, persistent queue of job ids. See module docstring."""

    def __init__(self, path: Union[str, Path]):
        path = Path(path)
        self.path = path if path.suffix == ".json" else path / QUEUE_FILENAME
        self._lock = threading.RLock()

    # -- persistence ------------------------------------------------------
    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, json.JSONDecodeError):
            # Never silently discard a corrupt queue: keep it for inspection
            # and start empty so the server still comes up.
            try:
                self.path.replace(
                    self.path.with_suffix(
                        f".corrupt-{datetime.now():%Y%m%d%H%M%S}.json"))
            except OSError:
                pass
            return []
        entries = data.get("entries") if isinstance(data, dict) else data
        out, seen = [], set()
        for entry in entries or []:
            if isinstance(entry, str):
                entry = {"job_id": entry}
            job_id = str((entry or {}).get("job_id") or "").strip()
            if not job_id or job_id in seen:
                continue
            seen.add(job_id)
            out.append({
                "job_id": job_id,
                "state": RUNNING if entry.get("state") == RUNNING else QUEUED,
                "enqueued_at": entry.get("enqueued_at") or "",
                "started_at": entry.get("started_at") or "",
            })
        # Repair a file that somehow holds two running entries.
        running_seen = False
        for entry in out:
            if entry["state"] == RUNNING:
                if running_seen:
                    entry["state"] = QUEUED
                    entry["started_at"] = ""
                running_seen = True
        return out

    def _save(self, entries: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(
            {"version": 1, "entries": entries}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        tmp.replace(self.path)

    # -- reads --------------------------------------------------------------
    def entries(self) -> list[dict]:
        """All entries in order: [{job_id, state, enqueued_at, started_at}]."""
        with self._lock:
            return [dict(e) for e in self._load()]

    def queued_ids(self) -> list[str]:
        """Queued (not running) job ids, in the order they will run."""
        return [e["job_id"] for e in self.entries() if e["state"] == QUEUED]

    def order(self) -> list[str]:
        """Every job id in queue order, running job included."""
        return [e["job_id"] for e in self.entries()]

    def running_id(self) -> str | None:
        for entry in self.entries():
            if entry["state"] == RUNNING:
                return entry["job_id"]
        return None

    def next_queued(self) -> str | None:
        """Id that would run next, without changing anything."""
        queued = self.queued_ids()
        return queued[0] if queued else None

    def position(self, job_id: str) -> int | None:
        """1-based position among queued jobs (None if running/absent)."""
        queued = self.queued_ids()
        return queued.index(job_id) + 1 if job_id in queued else None

    def __contains__(self, job_id: str) -> bool:
        return job_id in self.order()

    def __len__(self) -> int:
        return len(self.entries())

    # -- changes --------------------------------------------------------------
    def enqueue(self, job_id: str) -> bool:
        """Append a job. Returns False (no change) if already queued/running."""
        job_id = str(job_id or "").strip()
        if not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            entries = self._load()
            if any(e["job_id"] == job_id for e in entries):
                return False
            entries.append({"job_id": job_id, "state": QUEUED,
                            "enqueued_at": _now(), "started_at": ""})
            self._save(entries)
            return True

    def cancel(self, job_id: str) -> bool:
        """Remove a *queued* job. A running job must be stopped via the
        job manager first; cancel() returns False for it."""
        with self._lock:
            entries = self._load()
            kept = [e for e in entries
                    if not (e["job_id"] == job_id and e["state"] == QUEUED)]
            if len(kept) == len(entries):
                return False
            self._save(kept)
            return True

    remove = cancel  # alias: remove a queued job from the queue

    def clear_queued(self) -> list[str]:
        """Drop every queued job (running job untouched); return dropped ids."""
        with self._lock:
            entries = self._load()
            dropped = [e["job_id"] for e in entries if e["state"] == QUEUED]
            if dropped:
                self._save([e for e in entries if e["state"] != QUEUED])
            return dropped

    def move(self, job_id: str, direction) -> bool:
        """Move a queued job one step: direction -1/'up' or +1/'down'.

        Swaps with the neighbouring *queued* job (the running entry is
        skipped). Returns False if absent, running, or already at the end.
        """
        step = {"up": -1, "down": 1}.get(direction, direction)
        if step not in (-1, 1):
            raise ValueError("direction must be -1/'up' or +1/'down'")
        with self._lock:
            entries = self._load()
            queued = [i for i, e in enumerate(entries)
                      if e["state"] == QUEUED]
            ids = [entries[i]["job_id"] for i in queued]
            if job_id not in ids:
                return False
            pos = ids.index(job_id)
            other = pos + step
            if not 0 <= other < len(ids):
                return False
            a, b = queued[pos], queued[other]
            entries[a], entries[b] = entries[b], entries[a]
            self._save(entries)
            return True

    def move_up(self, job_id: str) -> bool:
        return self.move(job_id, -1)

    def move_down(self, job_id: str) -> bool:
        return self.move(job_id, 1)

    def set_order(self, job_ids: Iterable[str]) -> list[str]:
        """Reorder queued jobs to ``job_ids``; return the new queued order.

        Unknown/duplicate ids are ignored; queued jobs not mentioned keep
        their relative order after the mentioned ones. The running entry
        keeps its slot.
        """
        wanted, seen = [], set()
        for job_id in job_ids or []:
            job_id = str(job_id or "").strip()
            if job_id and job_id not in seen:
                seen.add(job_id)
                wanted.append(job_id)
        with self._lock:
            entries = self._load()
            by_id = {e["job_id"]: e for e in entries if e["state"] == QUEUED}
            reordered = [by_id.pop(j) for j in wanted if j in by_id]
            reordered += [e for e in entries
                          if e["state"] == QUEUED and e["job_id"] in by_id]
            it = iter(reordered)
            self._save([next(it) if e["state"] == QUEUED else e
                        for e in entries])
            return [e["job_id"] for e in reordered]

    def mark_started(self, job_id: str | None = None) -> str | None:
        """Mark a job running and return its id.

        With no argument, starts ``next_queued()``. Returns None (no
        change) if the queue is empty, the job is not queued, or a
        different job is already running. Idempotent for the running job.
        """
        with self._lock:
            entries = self._load()
            running = next((e for e in entries if e["state"] == RUNNING),
                           None)
            if running is not None:
                return running["job_id"] if job_id in (None,
                                                       running["job_id"]) \
                    else None
            target = job_id or next(
                (e["job_id"] for e in entries if e["state"] == QUEUED), None)
            for entry in entries:
                if entry["job_id"] == target and entry["state"] == QUEUED:
                    entry["state"] = RUNNING
                    entry["started_at"] = _now()
                    self._save(entries)
                    return target
            return None

    def recover_stale_running(self, job_id: str | None = None) -> str | None:
        """Reset a stale ``running`` entry back to ``queued`` in place.

        Queue order is preserved (the recovered job keeps its slot, so
        it runs before jobs queued behind it). Returns the recovered
        job id, or None if there is no running entry (or it does not
        match ``job_id`` when given).

        The caller must know no live worker owns the running entry --
        e.g. a fresh server process, or a coordinator whose in-process
        active-job tracking says nothing is running. Recovering a job
        that is genuinely running would break the one-heavy-job rule.
        """
        with self._lock:
            entries = self._load()
            for entry in entries:
                if entry["state"] != RUNNING:
                    continue
                if job_id is not None and entry["job_id"] != job_id:
                    return None
                entry["state"] = QUEUED
                entry["started_at"] = ""
                self._save(entries)
                return entry["job_id"]
            return None

    def mark_finished(self, job_id: str) -> bool:
        """Remove a job that finished/failed/was stopped. True if present.

        Works for the running job (normal path) and, defensively, for a
        queued entry the coordinator completed some other way.
        """
        with self._lock:
            entries = self._load()
            kept = [e for e in entries if e["job_id"] != job_id]
            if len(kept) == len(entries):
                return False
            self._save(kept)
            return True

    mark_failed = mark_finished

    def prune(self, valid: Union[Iterable[str],
                                  Callable[[str], bool]]) -> list[str]:
        """Drop entries whose job no longer exists; return dropped ids.

        ``valid`` is either a set/iterable of existing job ids (e.g.
        ``manager.jobs`` keys) or a predicate ``job_id -> bool``.
        """
        if callable(valid):
            keep = valid
        else:
            valid_set = {str(v) for v in valid}
            keep = valid_set.__contains__
        with self._lock:
            entries = self._load()
            kept = [e for e in entries if keep(e["job_id"])]
            dropped = [e["job_id"] for e in entries
                       if e["job_id"] not in {k["job_id"] for k in kept}]
            if dropped:
                self._save(kept)
            return dropped
