from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

Logger = Callable[[str], None]


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    """Streamed hash, safe for 100+ MB scanned books."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def fingerprint(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


class CheckpointStore:
    """
    Checkpoint after every unit of work.

    Stage fingerprints (rather than one global fingerprint) mean changing the
    LLM model redoes correction/generation but keeps good OCR, while changing
    the source PDF, page range, DPI or preprocessing redoes OCR. A unit whose
    stored fingerprint does not match is ignored with a log line, never mixed.
    """

    def __init__(self, root: Path, resume: bool = True, log: Logger = print):
        self.root = root
        self.resume = resume
        self.log = log
        self._lock = threading.RLock()
        self._failures_cache: dict | None = None
        self.root.mkdir(parents=True, exist_ok=True)
        if not resume and any(self.root.iterdir()):
            archive = root.with_name(root.name + f".ignored-{int(time.time())}")
            root.rename(archive)
            self.root.mkdir(parents=True, exist_ok=True)
            self.log(f"Resume off: previous checkpoint moved to {archive}")

    # -- generic units -----------------------------------------------------
    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def read_text(self, *parts: str) -> str | None:
        p = self.path(*parts)
        if self.resume and p.exists():
            return p.read_text(encoding="utf-8")
        return None

    def write_text(self, text: str, *parts: str) -> Path:
        p = self.path(*parts)
        atomic_write_text(p, text)
        return p

    def read_json(self, *parts: str) -> Any | None:
        text = self.read_text(*parts)
        if text is None:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            self.log(f"Ignoring corrupt checkpoint file {'/'.join(parts)}")
            return None

    def write_json(self, data: Any, *parts: str) -> Path:
        p = self.path(*parts)
        atomic_write_json(p, data)
        return p

    # -- fingerprint-guarded text units (pages) ----------------------------
    def read_guarded_text(self, name: str, expected_fp: str) -> str | None:
        text, _matched = self.read_guarded_text_any(name, [expected_fp])
        return text

    def read_guarded_text_any(
            self, name: str,
            expected_fps: list[str]) -> tuple[str | None, str | None]:
        """Read a guarded unit if its fingerprint matches any candidate.

        Returns (text, matched_fingerprint). Used when a job explicitly
        switches model but keeps completed checkpoints: the current
        model's fingerprint is tried first, then previous models'.
        """
        meta = self.read_json("pages", f"{name}.meta.json")
        if not meta:
            return None, None
        matched = meta.get("fingerprint")
        if matched not in expected_fps:
            self.log(
                f"Checkpoint for {name} ignored: source/settings fingerprint "
                "changed; it will be reprocessed instead of mixed with new results."
            )
            return None, None
        return self.read_text("pages", f"{name}.txt"), matched

    def write_guarded_text(self, name: str, text: str, fp: str, extra: dict | None = None) -> None:
        with self._lock:
            self.write_text(text, "pages", f"{name}.txt")
            meta = {"fingerprint": fp, **(extra or {})}
            self.write_json(meta, "pages", f"{name}.meta.json")

    # -- failures ----------------------------------------------------------
    def _failures(self) -> dict:
        # Cached: is_failed/clear_failed are called several times per
        # verse in checkpoint scans; re-reading+parsing failures.json
        # each time made a 4,137-verse scan quadratic in file size.
        if self._failures_cache is None:
            self._failures_cache = self.read_json("failures.json") or {}
        return self._failures_cache

    def _save_failures(self) -> None:
        self.write_json(self._failures_cache or {}, "failures.json")

    def mark_failed(self, key: str, stage: str, error: str) -> None:
        with self._lock:
            failures = self._failures()
            entry = failures.get(key, {"attempts": 0})
            entry.update(stage=stage, error=error,
                         attempts=int(entry.get("attempts", 0)) + 1)
            failures[key] = entry
            self._save_failures()

    def clear_failed(self, key: str) -> None:
        with self._lock:
            failures = self._failures()
            if key in failures:
                del failures[key]
                self._save_failures()

    def is_failed(self, key: str) -> bool:
        with self._lock:
            return key in self._failures()

    def failures(self) -> dict:
        with self._lock:
            return dict(self._failures())
