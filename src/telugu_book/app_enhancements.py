"""Backend helpers for whole-app library, storage and maintenance features.

This module is deliberately independent of ``web.py``: the web layer can pass
the job dictionaries it already keeps in memory (or a mapping of them) and the
``web-data`` directory, and render the plain JSON-compatible dictionaries
returned here.  Only the standard library is used.

Safety boundaries worth knowing before wiring these helpers into routes:

* cleanup only ever removes regenerable temp/cache/thumbnail files (plus the
  download history when explicitly requested); job inputs, finished outputs
  and checkpoints are never candidates;
* backups contain jobs plus a small allow-list of top-level settings files,
  never access-code/role/server secrets, cookies, temp files or caches;
* restore accepts only that same allow-list, rejects traversal/absolute/
  symlink entries, and enforces file-count and uncompressed-size limits.
"""

from __future__ import annotations

import copy
import io
import json
import math
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import threading
import unicodedata
import uuid
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

__all__ = [
    "get_library_metadata",
    "update_library_metadata",
    "load_library_meta",
    "update_library_entry",
    "library_view",
    "analytics",
    "storage_report",
    "cleanup_candidates",
    "perform_cleanup",
    "create_backup_zip",
    "restore_backup_zip",
    "diagnostics",
    "list_presets",
    "save_preset",
    "get_preset",
    "delete_preset",
    "duplicate_groups",
    "bulk_export_zip",
    "model_manager",
]

LIBRARY_META_FILENAME = "library-meta.json"
PRESETS_FILENAME = "presets.json"

_RECOMMENDED_GENERATION = "gemma4:31b"
_RECOMMENDED_CORRECTION = "qwen3:32b-q4_K_M"

# Top-level files a backup may carry.  Anything else at the top level of
# web-data (tools/, secrets, history, caches) stays out of backups.
_BACKUP_TOP_LEVEL = {
    LIBRARY_META_FILENAME,
    PRESETS_FILENAME,
    "settings.json",
    "ui-settings.json",
    "app-settings.json",
    "preferences.json",
    "job-queue.json",
    "telemetry.db",
}
_BACKUP_MANIFEST = "backup-manifest.json"

_SECRET_BASENAMES = {
    "access-code.json",
    "role-codes.json",
    "server-secret.json",
    "cookies.json",
    "cookies.txt",
    "cookie.json",
    "cookie.txt",
    ".env",
    "credentials.json",
    "credential.json",
}
_SECRET_KEY_RE = re.compile(
    r"(access[_-]?code|viewer[_-]?code|editor[_-]?code|role[_-]?code|"
    r"cookie|secret|password|passwd|api[_-]?key|auth[_-]?token|"
    r"access[_-]?token|session[_-]?token|credential)",
    re.IGNORECASE,
)
_TEMP_SUFFIXES = {".tmp", ".part", ".temp", ".crdownload", ".download"}
_CACHE_COMPONENTS = {"cache", ".cache", "__pycache__", "thumbnails", ".thumbnails"}
_TEMP_COMPONENTS = {"tmp", "temp", ".tmp"}

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve()) if path.parent.exists() else str(path.absolute())
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _data_dir(data_dir: str | Path) -> Path:
    return Path(data_dir).expanduser()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_json_file(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return copy.deepcopy(default)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc


def _job_list(jobs: Any) -> list[dict]:
    """Accept a list/tuple of job dicts or an id -> job mapping."""
    if jobs is None:
        return []
    if isinstance(jobs, Mapping):
        values = list(jobs.values())
    elif isinstance(jobs, Iterable) and not isinstance(jobs, (str, bytes)):
        values = list(jobs)
    else:
        return []
    return [job for job in values if isinstance(job, Mapping)]


def _job_id(job: Mapping) -> str:
    return str(job.get("id") or job.get("job_id") or "").strip()


def _job_title(job: Mapping) -> str:
    return str(job.get("title") or job.get("name") or "Untitled").strip() or "Untitled"


def _job_status(job: Mapping) -> str:
    return str(job.get("status") or "unknown").strip().lower() or "unknown"


def _job_source_type(job: Mapping) -> str:
    value = job.get("source_type") or job.get("type") or job.get("kind")
    if value:
        return str(value).strip().lower()
    options = job.get("options") if isinstance(job.get("options"), Mapping) else {}
    if options.get("conversion_mode") == "telugu-text":
        return "scanned"
    return "unknown"


def _job_filename(job: Mapping) -> str:
    for key in ("source_name", "filename", "file_name", "input_name",
                "source_filename", "original_filename"):
        if job.get(key):
            return str(job[key])
    source = job.get("source")
    if isinstance(source, Mapping):
        for key in ("name", "filename", "file_name"):
            if source.get(key):
                return str(source[key])
    return ""


def _job_source_text(job: Mapping) -> str:
    parts = []
    for key in ("source_url", "resolved_url", "url", "source"):
        value = job.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
        elif isinstance(value, Mapping):
            parts.extend(str(value[k]) for k in ("url", "resolved_url", "name")
                         if value.get(k))
    return " ".join(parts)


def _parse_time(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Epoch seconds (or milliseconds for very large values).
        seconds = float(value) / 1000.0 if abs(float(value)) > 10_000_000_000 else float(value)
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _job_time(job: Mapping, *keys: str) -> datetime | None:
    for key in keys:
        parsed = _parse_time(job.get(key))
        if parsed is not None:
            return parsed
    return None


def _iso(value: datetime | None) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds") if value else ""


# --------------------------------------------------------------------------
# Library metadata (tags / favourite / collection)
# --------------------------------------------------------------------------

def _validate_job_id(job_id: Any) -> str:
    value = str(job_id or "").strip()
    if not value or len(value) > 128 or "/" in value or "\\" in value \
            or value in {".", ".."} or "\x00" in value:
        raise ValueError("Invalid job id")
    return value


def _clean_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        raw = re.split(r"[,;]", tags)
    elif isinstance(tags, Iterable):
        raw = list(tags)
    else:
        raise ValueError("tags must be a list of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        tag = re.sub(r"\s+", " ", str(item or "")).strip()[:64].strip()
        if tag and tag.casefold() not in seen:
            seen.add(tag.casefold())
            cleaned.append(tag)
        if len(cleaned) >= 50:
            break
    return cleaned


def _clean_meta(record: Any) -> dict:
    if not isinstance(record, Mapping):
        record = {}
    return {
        "tags": _clean_tags(record.get("tags") or []),
        "favorite": bool(record.get("favorite", record.get("favourite", False))),
        "collection": re.sub(r"\s+", " ", str(record.get("collection") or "")).strip()[:100],
        "updated_at": str(record.get("updated_at") or ""),
    }


def _load_library_meta(data_dir: Path) -> dict[str, dict]:
    path = data_dir / LIBRARY_META_FILENAME
    raw = _read_json_file(path, {})
    if isinstance(raw, Mapping) and isinstance(raw.get("jobs"), Mapping):
        raw = raw["jobs"]
    if not isinstance(raw, Mapping):
        raise ValueError(f"{LIBRARY_META_FILENAME} must contain a JSON object")
    return {str(job_id): _clean_meta(record)
            for job_id, record in raw.items() if isinstance(record, Mapping)}


def get_library_metadata(data_dir: str | Path, job_id: str) -> dict:
    """Return ``{tags, favorite, collection, updated_at}`` for one job."""
    job_id = _validate_job_id(job_id)
    meta = _load_library_meta(_data_dir(data_dir))
    return copy.deepcopy(meta.get(job_id) or _clean_meta({}))


def update_library_metadata(
    data_dir: str | Path,
    job_id: str,
    *,
    tags: Iterable[str] | str | None = None,
    favorite: bool | None = None,
    collection: str | None = None,
) -> dict:
    """Update one job's library metadata atomically; return the new record.

    Fields left as ``None`` keep their stored value, so the UI can toggle a
    favourite without resending tags.  Pass ``tags=[]`` / ``collection=""``
    to clear them.
    """
    root = _data_dir(data_dir)
    job_id = _validate_job_id(job_id)
    path = root / LIBRARY_META_FILENAME
    with _lock_for(path):
        meta = _load_library_meta(root)
        record = dict(meta.get(job_id) or _clean_meta({}))
        if tags is not None:
            record["tags"] = _clean_tags(tags)
        if favorite is not None:
            record["favorite"] = bool(favorite)
        if collection is not None:
            record["collection"] = re.sub(
                r"\s+", " ", str(collection)).strip()[:100]
        record["updated_at"] = _now_iso()
        meta[job_id] = record
        _atomic_write_json(path, {"version": 1, "jobs": meta})
    return copy.deepcopy(record)


def load_library_meta(data_dir: str | Path) -> dict:
    """All library metadata plus tag/collection vocabularies for filter UI."""
    try:
        meta = _load_library_meta(_data_dir(data_dir))
    except ValueError:
        meta = {}
    return {
        "jobs": copy.deepcopy(meta),
        "tags": sorted({tag for record in meta.values()
                        for tag in record["tags"]}, key=str.casefold),
        "collections": sorted({record["collection"] for record in meta.values()
                               if record["collection"]}, key=str.casefold),
        "favorites": sum(1 for record in meta.values() if record["favorite"]),
    }


# Alias matching the web layer's naming for a single library row update.
update_library_entry = update_library_metadata


def library_view(
    jobs: Any,
    data_dir: str | Path,
    query: str = "",
    source_type: str = "",
    status: str = "",
    tag: str = "",
    favorite: bool | None = None,
    collection: str = "",
) -> dict:
    """Enriched, filtered, most-recent-first library listing plus facets.

    Each returned job is a copy of the input dict with ``library`` (the full
    metadata record) and convenience ``tags``/``favorite``/``collection``
    keys.  Facet counts describe the whole library, not just the filtered
    page, so filter menus stay stable while searching.
    """
    root = _data_dir(data_dir)
    try:
        meta = _load_library_meta(root)
    except ValueError:
        meta = {}
    enriched: list[dict] = []
    for job in _job_list(jobs):
        record = _clean_meta(meta.get(_job_id(job)) or {})
        item = copy.deepcopy(dict(job))
        item["library"] = record
        item["tags"] = list(record["tags"])
        item["favorite"] = record["favorite"]
        item["collection"] = record["collection"]
        enriched.append(item)

    def sort_key(item: Mapping) -> tuple:
        when = _job_time(item, "updated_at", "created_at", "started_at")
        return (-(when.timestamp() if when else 0.0),
                _job_title(item).casefold(), _job_id(item))

    enriched.sort(key=sort_key)

    facets = {
        "types": dict(sorted(Counter(_job_source_type(j) for j in enriched).items())),
        "statuses": dict(sorted(Counter(_job_status(j) for j in enriched).items())),
        "tags": dict(sorted(Counter(
            t for j in enriched for t in j["tags"]).items(),
            key=lambda kv: kv[0].casefold())),
        "collections": dict(sorted(Counter(
            j["collection"] for j in enriched if j["collection"]).items(),
            key=lambda kv: kv[0].casefold())),
    }

    query_tokens = [t.casefold() for t in str(query or "").split() if t.strip()]
    wanted_type = str(source_type or "").strip().casefold()
    wanted_status = str(status or "").strip().casefold()
    wanted_tag = str(tag or "").strip().casefold()
    wanted_collection = str(collection or "").strip().casefold()

    def matches(item: Mapping) -> bool:
        options = item.get("options") if isinstance(item.get("options"), Mapping) else {}
        type_values = {_job_source_type(item).casefold()}
        if options.get("conversion_mode") == "telugu-text":
            type_values.add("scanned")
        elif _job_source_type(item) not in {"website", "youtube"}:
            type_values.add("book")
        if wanted_type and wanted_type not in type_values:
            return False
        if wanted_status and _job_status(item).casefold() != wanted_status:
            return False
        if wanted_tag and wanted_tag not in {t.casefold() for t in item["tags"]}:
            return False
        if favorite is not None and bool(item["favorite"]) is not bool(favorite):
            return False
        if wanted_collection and item["collection"].casefold() != wanted_collection:
            return False
        if query_tokens:
            haystack = " ".join([
                _job_title(item), _job_filename(item), _job_source_text(item),
                _job_status(item), _job_source_type(item),
                str(options.get("conversion_mode") or ""),
                " ".join(item["tags"]), item["collection"], _job_id(item),
            ]).casefold()
            if not all(token in haystack for token in query_tokens):
                return False
        return True

    filtered = [item for item in enriched if matches(item)]
    return {
        "jobs": filtered,
        "facets": facets,
        "total": len(enriched),
        "filtered": len(filtered),
    }


# --------------------------------------------------------------------------
# Analytics
# --------------------------------------------------------------------------

_SUCCESS_STATUSES = {"done", "completed", "complete", "success", "succeeded", "finished"}
_FAILURE_STATUSES = {"failed", "failure", "error", "errored"}
_ACTIVE_STATUSES = {"running", "downloading", "processing", "queued", "waiting"}


def _job_duration_seconds(job: Mapping) -> float | None:
    for container in (job, job.get("report") if isinstance(job.get("report"), Mapping) else {}):
        for key in ("duration_seconds", "elapsed_seconds", "duration", "elapsed"):
            value = container.get(key) if isinstance(container, Mapping) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and math.isfinite(float(value)) and float(value) >= 0:
                return float(value)
    start = _job_time(job, "started_at", "start_time", "created_at")
    end = _job_time(job, "finished_at", "completed_at", "ended_at", "end_time")
    if end is None and _job_status(job) in _SUCCESS_STATUSES | _FAILURE_STATUSES:
        end = _job_time(job, "updated_at")
    if start and end and end >= start:
        return (end - start).total_seconds()
    return None


def _job_progress_percent(job: Mapping) -> float | None:
    for key in ("progress_percent", "percent", "percentage"):
        value = job.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, min(100.0, float(value)))
    value = job.get("progress")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        # The web app stores 0-100; a bare fraction field is also accepted.
        if 0.0 < number <= 1.0 and job.get("progress_is_fraction"):
            number *= 100.0
        return max(0.0, min(100.0, number))
    done = job.get("progress_done") or job.get("done_count")
    total = job.get("progress_total") or job.get("total_count")
    if isinstance(done, (int, float)) and isinstance(total, (int, float)) and total:
        return max(0.0, min(100.0, float(done) / float(total) * 100.0))
    return None


def analytics(jobs: Any, data_dir: str | Path | None = None, *,
              now: datetime | None = None) -> dict:
    """Counts, recent activity, durations and rough ETAs for the dashboard.

    ``data_dir`` is accepted for symmetry with the other helpers (and future
    on-disk history); the figures are computed from the job records alone.
    ETAs are heuristics from elapsed time and progress, never promises.
    """
    favorites = None
    if data_dir is not None:
        try:
            meta = _load_library_meta(_data_dir(data_dir))
            favorites = sum(1 for job in _job_list(jobs)
                            if (meta.get(_job_id(job)) or {}).get("favorite"))
        except ValueError:
            favorites = None
    job_list = _job_list(jobs)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)

    by_status = Counter(_job_status(job) for job in job_list)
    by_type = Counter(_job_source_type(job) for job in job_list)
    successes = sum(by_status[s] for s in _SUCCESS_STATUSES)
    failures = sum(by_status[s] for s in _FAILURE_STATUSES)
    terminal = successes + failures

    durations = [d for job in job_list
                 if (d := _job_duration_seconds(job)) is not None]
    avg_duration = (sum(durations) / len(durations)) if durations else None

    def activity_key(job: Mapping) -> float:
        when = _job_time(job, "updated_at", "finished_at", "completed_at",
                         "started_at", "created_at")
        return when.timestamp() if when else 0.0

    recent = []
    for job in sorted(job_list,
                      key=lambda j: (-activity_key(j),
                                     _job_title(j).casefold(), _job_id(j)))[:10]:
        when = _job_time(job, "updated_at", "finished_at", "completed_at",
                         "started_at", "created_at")
        recent.append({
            "id": _job_id(job),
            "title": _job_title(job),
            "status": _job_status(job),
            "source_type": _job_source_type(job),
            "time": _iso(when),
        })

    etas = []
    for job in job_list:
        status = _job_status(job)
        if status not in _ACTIVE_STATUSES:
            continue
        progress = _job_progress_percent(job)
        started = _job_time(job, "started_at", "start_time", "created_at")
        elapsed = max(0.0, (current - started).total_seconds()) if started else None
        eta: float | None = None
        basis = "unknown"
        if progress is not None and progress >= 100.0:
            eta, basis = 0.0, "progress-complete"
        elif progress and elapsed is not None and status != "queued":
            eta = elapsed * (100.0 - progress) / progress
            basis = "elapsed-and-progress"
        elif status == "queued" and avg_duration:
            position = job.get("queue_position")
            if isinstance(position, (int, float)) and position >= 1:
                eta = avg_duration * float(position)
                basis = "average-duration-and-queue-position"
            else:
                eta = avg_duration
                basis = "average-duration"
        etas.append({
            "id": _job_id(job),
            "title": _job_title(job),
            "status": status,
            "progress": progress,
            "elapsed_seconds": round(elapsed, 1) if elapsed is not None else None,
            "eta_seconds": round(eta, 1) if eta is not None else None,
            "eta_at": _iso(datetime.fromtimestamp(
                current.timestamp() + eta, tz=timezone.utc)) if eta is not None else "",
            "basis": basis,
        })

    total_units = 0
    for job in job_list:
        report = job.get("report") if isinstance(job.get("report"), Mapping) else {}
        for key in ("verses", "verse_count", "paragraphs", "paragraph_count",
                    "units", "total_verses"):
            value = report.get(key, job.get(key))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total_units += int(value)
                break
    return {
        "total_jobs": len(job_list),
        "done": successes,
        "completed": successes,
        "running": sum(by_status[s] for s in
                       ("running", "downloading", "processing")),
        "queued": by_status.get("queued", 0),
        "failed": failures,
        "favorites": favorites,
        "total_verses": total_units,
        "eta": etas,
        "by_status": dict(sorted(by_status.items())),
        "by_type": dict(sorted(by_type.items())),
        "success_count": successes,
        "failure_count": failures,
        "active_count": sum(by_status[s] for s in _ACTIVE_STATUSES),
        "success_rate": round(successes / terminal, 4) if terminal else None,
        "failure_rate": round(failures / terminal, 4) if terminal else None,
        "recent_activity": recent,
        "duration": {
            "count": len(durations),
            "total_seconds": round(sum(durations), 1) if durations else 0.0,
            "average_seconds": round(avg_duration, 1) if avg_duration is not None else None,
            "min_seconds": round(min(durations), 1) if durations else None,
            "max_seconds": round(max(durations), 1) if durations else None,
        },
        "etas": etas,
    }


# --------------------------------------------------------------------------
# Storage / cleanup
# --------------------------------------------------------------------------

def _is_checkpoint_path(parts: tuple[str, ...]) -> bool:
    return any(part.startswith(".checkpoint-") or part in {"checkpoint", "checkpoints"}
               for part in parts)


def _is_thumbnail_name(name: str) -> bool:
    lower = name.lower()
    return lower == "scanned-thumbnail.jpg" or (
        "thumbnail" in lower and lower.rsplit(".", 1)[-1] in
        {"jpg", "jpeg", "png", "webp", "gif"})


def _classify_storage(parts: tuple[str, ...]) -> str:
    """One mutually-exclusive storage category for a data-dir-relative path."""
    lower_parts = tuple(part.lower() for part in parts)
    name = lower_parts[-1] if lower_parts else ""
    if _is_checkpoint_path(lower_parts):
        return "checkpoints"
    if Path(name).suffix in _TEMP_SUFFIXES or any(
            part in _TEMP_COMPONENTS for part in lower_parts[:-1]):
        return "temp"
    if _is_thumbnail_name(name) or any(
            part in _CACHE_COMPONENTS for part in lower_parts[:-1]):
        return "cache"
    if len(parts) >= 3 and lower_parts[0] == "jobs" and lower_parts[2] == "output":
        return "outputs"
    if len(parts) == 3 and lower_parts[0] == "jobs" and (
            name.startswith("input.") or name in {"source.html", "website.json"}):
        return "inputs"
    return "other"


def _walk_files(root: Path) -> Iterable[tuple[Path, tuple[str, ...], int]]:
    """Yield (path, relative parts, size) without following symlinks."""
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Never descend into symlinked directories.
        dirnames[:] = [d for d in dirnames
                       if not (Path(dirpath) / d).is_symlink()]
        for filename in filenames:
            path = Path(dirpath) / filename
            try:
                size = path.lstat().st_size
            except OSError:
                continue
            yield path, path.relative_to(root).parts, size


def _disk_usage(path: Path) -> dict:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
        return {"total_bytes": usage.total, "used_bytes": usage.used,
                "free_bytes": usage.free}
    except OSError:
        return {"total_bytes": None, "used_bytes": None, "free_bytes": None}


def storage_report(data_dir: str | Path, jobs: Any = None) -> dict:
    """Disk usage by category, largest jobs, and free space.

    Categories are mutually exclusive and sum to ``total_bytes``; ``jobs_bytes``
    is the whole ``jobs/`` tree (inputs + outputs + checkpoints + job files).
    """
    root = _data_dir(data_dir)
    categories: Counter = Counter()
    category_files: Counter = Counter()
    per_job: Counter = Counter()
    per_job_files: Counter = Counter()
    total = 0
    file_count = 0
    jobs_bytes = 0
    for _path, parts, size in _walk_files(root):
        category = _classify_storage(parts)
        categories[category] += size
        category_files[category] += 1
        total += size
        file_count += 1
        if len(parts) >= 2 and parts[0] == "jobs":
            jobs_bytes += size
            per_job[parts[1]] += size
            per_job_files[parts[1]] += 1

    titles = {_job_id(job): _job_title(job) for job in _job_list(jobs)}
    largest = [
        {"id": job_id, "title": titles.get(job_id, job_id),
         "bytes": size, "files": per_job_files[job_id]}
        for job_id, size in per_job.most_common(10)
    ]
    disk = _disk_usage(root)
    return {
        "data_dir": str(root),
        "total_bytes": total,
        "file_count": file_count,
        "jobs_bytes": jobs_bytes,
        "categories": {
            name: {"bytes": categories.get(name, 0),
                   "files": category_files.get(name, 0)}
            for name in ("outputs", "inputs", "checkpoints",
                         "temp", "cache", "other")
        },
        "largest_jobs": largest,
        "disk": disk,
        "free_bytes": disk["free_bytes"],
    }


def _cleanup_category(parts: tuple[str, ...]) -> str | None:
    """Safe-cleanup category for a path, or None if it must be kept."""
    lower_parts = tuple(part.lower() for part in parts)
    name = lower_parts[-1] if lower_parts else ""
    if _is_checkpoint_path(lower_parts):
        return None  # checkpoints are resume state, never cleanup fodder
    if parts == ("download-history.jsonl",):
        return "download-history"
    if _is_thumbnail_name(name) or "thumbnails" in lower_parts[:-1] \
            or ".thumbnails" in lower_parts[:-1]:
        return "thumbnail"
    if Path(name).suffix in _TEMP_SUFFIXES:
        return "temp"
    if any(part in _TEMP_COMPONENTS for part in lower_parts[:-1]):
        return "temp"
    if any(part in _CACHE_COMPONENTS for part in lower_parts[:-1]):
        return "cache"
    return None


def cleanup_candidates(data_dir: str | Path, *,
                       min_age_seconds: float = 3600) -> list[dict]:
    """Regenerable files cleanup may remove, largest first.

    Temp files younger than ``min_age_seconds`` are excluded so an in-flight
    download/atomic write is never pulled from under a running job.  Job
    inputs, finished outputs and checkpoints are never listed.
    """
    root = _data_dir(data_dir)
    now = datetime.now(timezone.utc).timestamp()
    candidates = []
    for path, parts, size in _walk_files(root):
        category = _cleanup_category(parts)
        if category is None:
            continue
        try:
            age = now - path.lstat().st_mtime
        except OSError:
            continue
        if category == "temp" and age < max(0.0, float(min_age_seconds)):
            continue
        candidates.append({
            "path": "/".join(parts),
            "category": category,
            "bytes": size,
            "age_seconds": round(max(0.0, age), 1),
            "optional": category == "download-history",
            "reason": {
                "temp": "leftover temporary/partial file",
                "cache": "regenerable cache file",
                "thumbnail": "thumbnail is regenerated on demand",
                "download-history": "download history log (opt-in)",
            }[category],
        })
    candidates.sort(key=lambda item: (-item["bytes"], item["path"]))
    return candidates


def perform_cleanup(
    data_dir: str | Path,
    categories: Iterable[str] | None = None,
    *,
    min_age_seconds: float = 3600,
) -> dict:
    """Delete safe cleanup candidates and report bytes freed.

    With ``categories=None`` only temp/cache/thumbnail files go; pass
    ``"download-history"`` explicitly to also clear the history log.  The
    candidate set is recomputed here, so callers cannot nominate arbitrary
    paths for deletion.
    """
    root = _data_dir(data_dir)
    wanted = ({str(c).strip().lower() for c in categories}
              if categories is not None else {"temp", "cache", "thumbnail"})
    deleted: list[dict] = []
    errors: list[dict] = []
    freed = 0
    for candidate in cleanup_candidates(root, min_age_seconds=min_age_seconds):
        if candidate["category"] not in wanted:
            continue
        path = root.joinpath(*PurePosixPath(candidate["path"]).parts)
        # Re-validate immediately before unlinking: still inside root, still
        # a safe category, and not a symlink swapped in after listing.
        try:
            path.resolve().relative_to(root.resolve())
        except (OSError, ValueError):
            # A symlink candidate resolves outside; unlinking the link itself
            # is safe, but only if the link itself sits inside root.
            if path.is_symlink() and path.parent.resolve() == \
                    root.joinpath(*PurePosixPath(candidate["path"]).parts[:-1]).resolve():
                pass
            else:
                errors.append({"path": candidate["path"], "error": "outside data dir"})
                continue
        if _cleanup_category(path.relative_to(root).parts) != candidate["category"]:
            errors.append({"path": candidate["path"], "error": "no longer a candidate"})
            continue
        try:
            size = path.lstat().st_size
            path.unlink()
        except OSError as exc:
            errors.append({"path": candidate["path"], "error": str(exc)})
            continue
        freed += size
        deleted.append({"path": candidate["path"],
                        "category": candidate["category"], "bytes": size})
    # Prune now-empty safe directories (cache/temp/thumbnails) bottom-up.
    for dirpath, dirnames, _filenames in os.walk(root, topdown=False):
        path = Path(dirpath)
        if path == root or path.is_symlink():
            continue
        parts = path.relative_to(root).parts
        if _is_checkpoint_path(tuple(p.lower() for p in parts)):
            continue
        if parts[-1].lower() in _CACHE_COMPONENTS | _TEMP_COMPONENTS:
            try:
                path.rmdir()  # only succeeds when empty
            except OSError:
                pass
    return {
        "bytes_freed": freed,
        "deleted": deleted,
        "deleted_count": len(deleted),
        "errors": errors,
        "categories": sorted(wanted),
    }


# --------------------------------------------------------------------------
# Backup / restore
# --------------------------------------------------------------------------

def _is_secret_path(parts: tuple[str, ...]) -> bool:
    name = parts[-1].lower() if parts else ""
    if name in _SECRET_BASENAMES:
        return True
    # Generic secret-looking config files (not book outputs such as
    # "secret-history.pdf").
    if Path(name).suffix in {".json", ".txt", ".env", ".ini", ".cfg"} and (
            "secret" in name or "cookie" in name or "credential" in name
            or "access-code" in name or "role-code" in name
            or "password" in name or name.startswith(".env")):
        return True
    return False


def _is_temp_or_cache_path(parts: tuple[str, ...]) -> bool:
    lower_parts = tuple(part.lower() for part in parts)
    name = lower_parts[-1] if lower_parts else ""
    if Path(name).suffix in _TEMP_SUFFIXES or _is_thumbnail_name(name):
        return True
    return any(part in _CACHE_COMPONENTS | _TEMP_COMPONENTS
               for part in lower_parts[:-1])


def _scrub_secrets(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _scrub_secrets(v) for k, v in value.items()
                if not _SECRET_KEY_RE.search(str(k))}
    if isinstance(value, list):
        return [_scrub_secrets(item) for item in value]
    return value


def _backup_file_bytes(path: Path, parts: tuple[str, ...]) -> bytes:
    data = path.read_bytes()
    # Scrub secret-looking keys out of JSON config/state files so a manually
    # edited settings/preset/job file cannot smuggle a code into a backup.
    if path.suffix.lower() == ".json" and len(data) <= 5_000_000:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return data
        scrubbed = _scrub_secrets(parsed)
        if scrubbed != parsed:
            return json.dumps(scrubbed, ensure_ascii=False, indent=2).encode("utf-8")
    return data


def create_backup_zip(data_dir: str | Path) -> bytes:
    """Zip bytes backing up jobs + settings/library/presets, minus secrets.

    Includes every job file (inputs, outputs, checkpoints, notes, events)
    except temp/cache/thumbnail files, plus the allow-listed top-level
    settings files.  Access codes, role codes, the server secret, cookies,
    download history and installed tools are excluded.
    """
    root = _data_dir(data_dir)
    buffer = io.BytesIO()
    included: list[dict] = []
    excluded = 0
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, parts, _size in sorted(_walk_files(root), key=lambda x: x[1]):
            if path.is_symlink():
                excluded += 1
                continue
            if len(parts) == 1:
                if parts[0] not in _BACKUP_TOP_LEVEL:
                    excluded += 1
                    continue
            elif parts[0] != "jobs":
                excluded += 1
                continue
            if _is_secret_path(parts) or _is_temp_or_cache_path(parts):
                excluded += 1
                continue
            try:
                data = _backup_file_bytes(path, parts)
            except OSError:
                excluded += 1
                continue
            archive.writestr("/".join(parts), data)
            included.append({"path": "/".join(parts), "bytes": len(data)})
        manifest = {
            "format": "telugu-book-backup",
            "version": 1,
            "created_at": _now_iso(),
            "files": len(included),
            "bytes": sum(item["bytes"] for item in included),
            "excluded_files": excluded,
            "note": "Access codes, role codes, server secret, cookies, "
                    "temp/cache files and download history are not included; "
                    "codes must be re-shared after a restore.",
        }
        archive.writestr(_BACKUP_MANIFEST,
                         json.dumps(manifest, indent=2).encode("utf-8"))
    return buffer.getvalue()


def _restore_target(parts: tuple[str, ...]) -> bool:
    if len(parts) == 1:
        return parts[0] in _BACKUP_TOP_LEVEL
    return parts[0] == "jobs" and len(parts) >= 2


def restore_backup_zip(
    data_dir: str | Path,
    data: bytes,
    *,
    max_files: int = 100_000,
    max_file_bytes: int = 5_000_000_000,
    max_total_bytes: int = 20_000_000_000,
) -> dict:
    """Merge a backup zip into ``data_dir``; return a summary.

    Only ``jobs/**`` and allow-listed settings files are restored.  Absolute
    paths, ``..`` traversal, backslash tricks, symlinks, secret/temp/cache
    entries and anything over the size/file-count limits are skipped and
    reported.  Existing files are overwritten atomically, file by file;
    files not in the backup are left untouched.
    """
    root = _data_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "restored_files": 0,
        "restored_bytes": 0,
        "overwritten_files": 0,
        "skipped": [],
    }
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Not a valid backup zip: {exc}") from exc

    seen: set[str] = set()
    total_declared = 0
    with archive:
        infos = archive.infolist()
        if len(infos) > max_files:
            raise ValueError(
                f"Backup has {len(infos)} entries, over the {max_files} limit")
        for info in infos:
            name = info.filename
            def skip(reason: str) -> None:
                summary["skipped"].append({"path": name, "reason": reason})

            if name == _BACKUP_MANIFEST:
                continue
            if not name or name.endswith("/"):
                continue  # directory entries carry no data
            if "\\" in name or "\x00" in name:
                skip("invalid path separator")
                continue
            pure = PurePosixPath(name)
            parts = pure.parts
            if pure.is_absolute() or re.match(r"^[A-Za-z]:", name) \
                    or any(part in {"", ".", ".."} for part in parts):
                skip("absolute or traversing path")
                continue
            if name in seen:
                skip("duplicate entry")
                continue
            seen.add(name)
            # Symlink (or other non-regular) entries are never restored.
            # Entries written without Unix file-type bits (mode 0o600 etc.)
            # are plain files and must not be rejected.
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_IFMT(mode) and not stat.S_ISREG(mode):
                skip("not a regular file")
                continue
            if _is_secret_path(parts):
                skip("secret file")
                continue
            if _is_temp_or_cache_path(parts):
                skip("temp/cache file")
                continue
            if not _restore_target(parts):
                skip("not in backup allow-list")
                continue
            if info.file_size > max_file_bytes:
                skip("file too large")
                continue
            total_declared += info.file_size
            if total_declared > max_total_bytes:
                skip("backup too large")
                continue

            destination = root.joinpath(*parts)
            # Refuse to write through any symlinked component already on disk.
            cursor = root
            blocked = False
            for part in parts[:-1]:
                cursor = cursor / part
                if cursor.is_symlink():
                    blocked = True
                    break
            if blocked or destination.is_symlink():
                skip("destination is a symlink")
                continue
            try:
                payload = archive.read(info)
            except (OSError, RuntimeError, zipfile.BadZipFile) as exc:
                skip(f"unreadable entry: {exc}")
                continue
            if len(payload) > max_file_bytes:
                skip("file too large")
                continue
            if destination.suffix.lower() == ".json" and len(payload) <= 5_000_000:
                try:
                    parsed = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed = None
                if parsed is not None:
                    scrubbed = _scrub_secrets(parsed)
                    if scrubbed != parsed:
                        payload = json.dumps(
                            scrubbed, ensure_ascii=False, indent=2).encode("utf-8")
            overwritten = destination.is_file()
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(destination.parent),
                prefix=f".{destination.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, destination)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            summary["restored_files"] += 1
            summary["restored_bytes"] += len(payload)
            if overwritten:
                summary["overwritten_files"] += 1
    return summary


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

_TOOL_GUIDANCE = {
    "tesseract": ("error", "Install Tesseract OCR (macOS: brew install "
                           "tesseract tesseract-lang), then restart the app."),
    "soffice": ("warn", "Install LibreOffice (macOS: brew install --cask "
                         "libreoffice) so Word books can become PDFs."),
    "ffmpeg": ("warn", "Optional, for YouTube/audio: install ffmpeg "
                        "(macOS: brew install ffmpeg)."),
    "yt-dlp": ("warn", "Optional, for YouTube books: use Settings & Access "
                        "→ Setup status → Install YouTube tools."),
}


def diagnostics(data_dir: str | Path, models: Any = None,
                setup: Any = None) -> dict:
    """Health snapshot: disk, writability, tools, models, job counts.

    ``models`` is whatever the Ollama tags call returned (list of names or
    detail dicts); ``setup`` is the existing setup-status payload, passed
    through with secret-looking keys stripped.  Every check carries a
    ``status`` (ok/warn/error), ``message`` and ``fix`` guidance.
    """
    root = _data_dir(data_dir)
    checks: list[dict] = []

    def check(key: str, name: str, status: str, message: str, fix: str = "") -> None:
        checks.append({"key": key, "name": name, "status": status,
                       "ok": status == "ok", "message": message, "fix": fix})

    disk = _disk_usage(root)
    free = disk["free_bytes"]
    if free is None:
        check("disk", "Free disk space", "warn", "Could not read disk usage.",
              "Check the data folder is on a mounted drive.")
    elif free < 1_000_000_000:
        check("disk", "Free disk space", "error",
              f"Only {free / 1e9:.1f} GB free; book jobs need room for "
              "inputs, checkpoints and outputs.",
              "Free space or use Cleanup for temp/cache files.")
    elif free < 5_000_000_000:
        check("disk", "Free disk space", "warn",
              f"{free / 1e9:.1f} GB free; large books may run out of room.",
              "Free space before a long book run.")
    else:
        check("disk", "Free disk space", "ok", f"{free / 1e9:.1f} GB free.")

    writable_probe = root if root.exists() else root.parent
    writable = bool(writable_probe.exists()
                    and os.access(writable_probe, os.W_OK | os.X_OK))
    check("writable", "Data folder writable",
          "ok" if writable else "error",
          f"{root} is writable." if writable else f"{root} is not writable.",
          "" if writable else "Check folder permissions / drive is not read-only.")

    check("python", "Python", "ok" if sys.version_info >= (3, 10) else "error",
          f"Python {platform.python_version()} on {platform.system()} "
          f"{platform.machine()}".strip(),
          "" if sys.version_info >= (3, 10) else "Use Python 3.10 or newer.")

    tools: dict[str, str | None] = {}
    for tool, (missing_status, fix) in _TOOL_GUIDANCE.items():
        found = shutil.which(tool)
        tools[tool] = found
        check(f"tool-{tool}", tool, "ok" if found else missing_status,
              f"Found at {found}." if found else f"{tool} not found on PATH.",
              "" if found else fix)

    model_info = model_manager(models) if models is not None else {
        "models": [], "count": 0,
        "recommended": {"generation": None, "correction": None}}
    if models is None:
        check("ollama-models", "Ollama models", "warn",
              "Model list was not supplied (Ollama may be stopped).",
              "Start Ollama, then refresh; recommended: "
              f"{_RECOMMENDED_GENERATION} + {_RECOMMENDED_CORRECTION}.")
    elif model_info["count"] == 0:
        check("ollama-models", "Ollama models", "error",
              "No Ollama models installed.",
              f"Run: ollama pull {_RECOMMENDED_GENERATION} and "
              f"ollama pull {_RECOMMENDED_CORRECTION}.")
    else:
        missing = [name for name, present in (
            (_RECOMMENDED_GENERATION, model_info["recommended"]["generation"]),
            (_RECOMMENDED_CORRECTION, model_info["recommended"]["correction"]),
        ) if not present]
        check("ollama-models", "Ollama models",
              "warn" if missing else "ok",
              f"{model_info['count']} model(s) installed"
              + (f"; recommended missing: {', '.join(missing)}." if missing else "."),
              " ".join(f"ollama pull {name}." for name in missing))

    job_counts: Counter = Counter()
    invalid_jobs = 0
    jobs_dir = root / "jobs"
    if jobs_dir.is_dir():
        for job_file in jobs_dir.glob("*/job.json"):
            try:
                record = json.loads(job_file.read_text(encoding="utf-8"))
                job_counts[_job_status(record)] += 1
            except (OSError, json.JSONDecodeError, AttributeError):
                invalid_jobs += 1
    total_jobs = sum(job_counts.values())
    check("jobs", "Jobs on disk",
          "warn" if invalid_jobs else "ok",
          f"{total_jobs} job(s)" + (f", {invalid_jobs} unreadable job.json."
                                     if invalid_jobs else "."),
          "Unreadable jobs are ignored by the app; restore from backup if "
          "one matters." if invalid_jobs else "")

    overall = ("error" if any(c["status"] == "error" for c in checks)
               else "warn" if any(c["status"] == "warn" for c in checks)
               else "ok")
    return {
        "status": overall,
        "data_dir": str(root),
        "disk": disk,
        "free_bytes": free,
        "writable": writable,
        "python": {"version": platform.python_version(),
                   "executable": sys.executable},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
        "tools": tools,
        "ollama": {
            "models_known": models is not None,
            "count": model_info["count"],
            "names": [m["name"] for m in model_info["models"]],
            "recommended": model_info["recommended"],
        },
        "jobs": {"total": total_jobs, "by_status": dict(sorted(job_counts.items())),
                 "invalid": invalid_jobs},
        "setup": _scrub_secrets(setup) if setup is not None else None,
        "checks": checks,
    }


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------

_PRESET_KINDS = {"new-book", "scanned"}
_PRESET_KIND_ALIASES = {
    "new": "new-book", "book": "new-book", "new_book": "new-book",
    "scan": "scanned", "scanned-pdf": "scanned", "telugu-text": "scanned",
}


def _preset_kind(kind: Any) -> str:
    value = str(kind or "").strip().lower()
    return _PRESET_KIND_ALIASES.get(value, value)
_MAX_PRESET_SETTINGS_BYTES = 65_536


def _sanitize_settings(value: Any, depth: int = 0) -> Any:
    if depth > 6:
        raise ValueError("Preset settings are nested too deeply")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Preset settings must contain finite numbers")
        return value
    if isinstance(value, str):
        return value[:10_000]
    if isinstance(value, Path):
        return str(value)[:10_000]
    if isinstance(value, Mapping):
        if len(value) > 200:
            raise ValueError("Preset settings have too many keys")
        cleaned = {}
        for key, item in value.items():
            key_text = str(key)[:100]
            if _SECRET_KEY_RE.search(key_text):
                continue  # never persist codes/cookies/tokens in a preset
            cleaned[key_text] = _sanitize_settings(item, depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        if len(value) > 200:
            raise ValueError("Preset settings list is too long")
        return [_sanitize_settings(item, depth + 1) for item in value]
    raise ValueError(f"Unsupported preset setting value: {type(value).__name__}")


def _load_presets(data_dir: Path) -> list[dict]:
    raw = _read_json_file(data_dir / PRESETS_FILENAME, {"version": 1, "presets": []})
    presets = raw.get("presets") if isinstance(raw, Mapping) else raw
    if not isinstance(presets, list):
        raise ValueError(f"{PRESETS_FILENAME} must contain a presets list")
    cleaned = []
    for preset in presets:
        if not isinstance(preset, Mapping) or not preset.get("id"):
            continue
        kind = _preset_kind(preset.get("kind") or "new-book")
        if kind not in _PRESET_KINDS:
            continue
        cleaned.append({
            "id": str(preset["id"]),
            "name": str(preset.get("name") or "Preset")[:100],
            "kind": kind,
            "settings": _sanitize_settings(preset.get("settings") or {}),
            "created_at": str(preset.get("created_at") or ""),
            "updated_at": str(preset.get("updated_at") or ""),
        })
    return cleaned


def list_presets(data_dir: str | Path, kind: str | None = None) -> list[dict]:
    """All saved presets (optionally one kind), name-sorted."""
    presets = _load_presets(_data_dir(data_dir))
    if kind is not None:
        wanted = _preset_kind(kind)
        if wanted not in _PRESET_KINDS:
            raise ValueError(f"Preset kind must be one of {sorted(_PRESET_KINDS)}")
        presets = [p for p in presets if p["kind"] == wanted]
    return sorted(copy.deepcopy(presets),
                  key=lambda p: (p["kind"], p["name"].casefold(), p["id"]))


def save_preset(data_dir: str | Path, name: str, kind: str, settings: Mapping,
                preset_id: str | None = None) -> dict:
    """Create or update a preset; return it.

    Without ``preset_id``, saving the same kind+name again updates that
    preset instead of duplicating it.  Settings are sanitised (JSON values
    only, secret-looking keys dropped, size capped).
    """
    root = _data_dir(data_dir)
    clean_name = re.sub(r"\s+", " ", str(name or "")).strip()[:100]
    if not clean_name:
        raise ValueError("Preset name is required")
    clean_kind = _preset_kind(kind)
    if clean_kind not in _PRESET_KINDS:
        raise ValueError(f"Preset kind must be one of {sorted(_PRESET_KINDS)}")
    if not isinstance(settings, Mapping):
        raise ValueError("Preset settings must be an object")
    clean_settings = _sanitize_settings(settings)
    if len(json.dumps(clean_settings).encode("utf-8")) > _MAX_PRESET_SETTINGS_BYTES:
        raise ValueError("Preset settings are too large")

    path = root / PRESETS_FILENAME
    with _lock_for(path):
        presets = _load_presets(root)
        existing = None
        if preset_id:
            existing = next((p for p in presets if p["id"] == str(preset_id)), None)
        if existing is None:
            existing = next((p for p in presets
                             if p["kind"] == clean_kind
                             and p["name"].casefold() == clean_name.casefold()), None)
        now = _now_iso()
        if existing is None:
            existing = {"id": uuid.uuid4().hex[:12], "created_at": now}
            presets.append(existing)
        existing.update({
            "name": clean_name,
            "kind": clean_kind,
            "settings": clean_settings,
            "updated_at": now,
        })
        existing.setdefault("created_at", now)
        _atomic_write_json(path, {"version": 1, "presets": presets})
    return copy.deepcopy(existing)


def get_preset(data_dir: str | Path, preset_id: str | None = None, *,
               name: str | None = None, kind: str | None = None) -> dict | None:
    """One preset by id, or by name (and optionally kind); None if absent."""
    presets = _load_presets(_data_dir(data_dir))
    found = None
    if preset_id:
        found = next((p for p in presets if p["id"] == str(preset_id)), None)
    elif name:
        wanted_kind = _preset_kind(kind) if kind else None
        found = next((p for p in presets
                      if p["name"].casefold() == str(name).strip().casefold()
                      and (wanted_kind is None or p["kind"] == wanted_kind)), None)
    else:
        raise ValueError("get_preset needs preset_id or name")
    return copy.deepcopy(found) if found else None


def delete_preset(data_dir: str | Path, preset_id: str,
                  kind: str | None = None) -> bool:
    """Delete a preset by id, or by name when ``kind`` is also given.

    The web UI deletes by name+kind; programmatic callers may use the id.
    Returns True when one was removed.
    """
    root = _data_dir(data_dir)
    path = root / PRESETS_FILENAME
    wanted_kind = _preset_kind(kind) if kind else None
    with _lock_for(path):
        presets = _load_presets(root)
        target = next((p for p in presets if p["id"] == str(preset_id)
                       and (wanted_kind is None
                            or p["kind"] == wanted_kind)), None)
        if target is None:
            target = next((p for p in presets
                           if p["name"].casefold()
                           == str(preset_id).strip().casefold()
                           and (wanted_kind is None
                                or p["kind"] == wanted_kind)), None)
        if target is None:
            return False
        kept = [p for p in presets if p["id"] != target["id"]]
        _atomic_write_json(path, {"version": 1, "presets": kept})
    return True


# --------------------------------------------------------------------------
# Duplicate detection
# --------------------------------------------------------------------------

def _normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_filename(value: Any) -> str:
    name = PurePosixPath(str(value or "").replace("\\", "/")).name
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return _normalize_text(stem)


def _job_hash(job: Mapping) -> str:
    containers = [job]
    for key in ("report", "options", "source"):
        if isinstance(job.get(key), Mapping):
            containers.append(job[key])
    for container in containers:
        for key in ("source_hash", "input_sha256", "sha256", "hash",
                    "fingerprint", "source_fingerprint", "content_hash"):
            value = container.get(key)
            if isinstance(value, str) and len(value.strip()) >= 16:
                return value.strip().casefold()
    return ""


def _job_source_size(job: Mapping) -> int | None:
    candidates: list[Any] = [
        job.get("source_size"), job.get("file_size"), job.get("input_bytes"),
        job.get("source_bytes"), job.get("size"),
    ]
    file_sizes = job.get("file_sizes")
    if isinstance(file_sizes, Mapping):
        candidates.append(file_sizes.get("input_pdf_bytes"))
    report = job.get("report")
    if isinstance(report, Mapping):
        candidates.extend([report.get("input_bytes"), report.get("source_size")])
    for value in candidates:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value)
    return None


def duplicate_groups(jobs: Any) -> list[dict]:
    """Groups of jobs that look like the same book processed twice.

    Jobs are linked when they share a content hash, or a normalised
    title+filename, title+source-size, or filename+source-size pair.  A
    shared title or filename alone is not enough.
    """
    job_list = _job_list(jobs)
    parent = list(range(len(job_list)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    reasons: dict[tuple[int, int], set[str]] = defaultdict(set)

    def link(left: int, right: int, reason: str) -> None:
        if left == right:
            return
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
        reasons[tuple(sorted((left, right)))].add(reason)

    buckets: dict[tuple, list[int]] = defaultdict(list)
    for index, job in enumerate(job_list):
        title = _normalize_text(_job_title(job))
        filename = _normalize_filename(_job_filename(job))
        size = _job_source_size(job)
        digest = _job_hash(job)
        if digest:
            buckets[("hash", digest)].append(index)
        if title and filename:
            buckets[("title+filename", title, filename)].append(index)
        if title and size:
            buckets[("title+size", title, size)].append(index)
        if filename and size:
            buckets[("filename+size", filename, size)].append(index)
    for key, indexes in buckets.items():
        for other in indexes[1:]:
            link(indexes[0], other, str(key[0]))

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(job_list)):
        grouped[find(index)].append(index)

    groups = []
    for indexes in grouped.values():
        if len(indexes) < 2:
            continue
        group_reasons = sorted({
            reason for (left, right), found in reasons.items()
            if left in indexes and right in indexes for reason in found})
        summaries = [{
            "id": _job_id(job_list[i]),
            "title": _job_title(job_list[i]),
            "status": _job_status(job_list[i]),
            "source_type": _job_source_type(job_list[i]),
            "source_name": _job_filename(job_list[i]),
            "created_at": str(job_list[i].get("created_at") or ""),
        } for i in indexes]
        groups.append({
            "job_ids": [summary["id"] for summary in summaries],
            "jobs": summaries,
            "reasons": group_reasons,
            "reason": ", ".join(group_reasons),
            "title": summaries[0]["title"],
            "count": len(summaries),
        })
    groups.sort(key=lambda g: (-g["count"], g["title"].casefold()))
    return groups


# --------------------------------------------------------------------------
# Bulk export
# --------------------------------------------------------------------------

def _safe_folder_name(title: str, job_id: str) -> str:
    slug = re.sub(r"[^\w]+", "-", unicodedata.normalize("NFKC", title),
                  flags=re.UNICODE).strip("-._")[:60].strip("-._")
    return f"{slug or 'book'}-{job_id}"


def bulk_export_zip(data_dir: str | Path, jobs: Any, ids: Iterable[str]) -> bytes:
    """Zip of finished output files for the selected jobs, plus a manifest.

    Checkpoint, temp, cache and secret files inside ``output/`` are left
    out; missing jobs/outputs are recorded in ``manifest.json`` instead of
    failing the whole export.
    """
    root = _data_dir(data_dir)
    by_id = {_job_id(job): job for job in _job_list(jobs)}
    wanted: list[str] = []
    for raw_id in ids or []:
        job_id = str(raw_id or "").strip()
        if job_id and job_id not in wanted:
            wanted.append(job_id)

    manifest: dict[str, Any] = {"format": "telugu-book-bulk-export",
                                "version": 1, "created_at": _now_iso(),
                                "jobs": [], "missing_jobs": []}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for job_id in wanted:
            job = by_id.get(job_id)
            if job is None or "/" in job_id or "\\" in job_id \
                    or job_id in {".", ".."}:
                manifest["missing_jobs"].append(job_id)
                continue
            folder = _safe_folder_name(_job_title(job), job_id)
            output_dir = root / "jobs" / job_id / "output"
            files: list[dict] = []
            skipped: list[str] = []
            if output_dir.is_dir() and not output_dir.is_symlink():
                for path, parts, size in sorted(
                        _walk_files(output_dir), key=lambda x: x[1]):
                    if path.is_symlink() or _is_checkpoint_path(
                            tuple(p.lower() for p in parts)) \
                            or _is_temp_or_cache_path(parts) \
                            or _is_secret_path(parts):
                        skipped.append("/".join(parts))
                        continue
                    arcname = f"{folder}/{'/'.join(parts)}"
                    archive.write(path, arcname)
                    files.append({"path": arcname, "name": "/".join(parts),
                                  "bytes": size})
            manifest["jobs"].append({
                "id": job_id,
                "title": _job_title(job),
                "status": _job_status(job),
                "folder": folder,
                "files": files,
                "skipped_files": skipped,
                "missing_output": not files,
            })
        archive.writestr("manifest.json",
                         json.dumps(manifest, ensure_ascii=False, indent=2)
                         .encode("utf-8"))
    return buffer.getvalue()


# --------------------------------------------------------------------------
# Ollama model manager
# --------------------------------------------------------------------------

def model_manager(models: Any) -> dict:
    """Normalise an Ollama ``/api/tags`` payload (or plain name list).

    Returns ``{models, count, recommended}`` where each model has name,
    size bytes/GB, modified time, digest, family/parameter-size/quantisation
    when Ollama reports them, and recommended-default flags for
    ``gemma4:31b`` (generation) and ``qwen3:32b-q4_K_M`` (correction).
    """
    if isinstance(models, Mapping):
        raw = models.get("models") or []
    elif isinstance(models, Iterable) and not isinstance(models, (str, bytes)):
        raw = list(models)
    elif isinstance(models, str) and models.strip():
        raw = [models]
    else:
        raw = []

    normalized: list[dict] = []
    seen: set[str] = set()
    for entry in raw:
        if isinstance(entry, str):
            record: Mapping = {"name": entry}
        elif isinstance(entry, Mapping):
            record = entry
        else:
            continue
        name = str(record.get("name") or record.get("model")
                   or record.get("id") or "").strip()
        if not name or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        details = record.get("details") if isinstance(
            record.get("details"), Mapping) else {}
        size = record.get("size")
        size_bytes = int(size) if isinstance(size, (int, float)) \
            and not isinstance(size, bool) and size >= 0 else None
        families = details.get("families") or record.get("families") or []
        if isinstance(families, str):
            families = [families]
        is_generation = name == _RECOMMENDED_GENERATION
        is_correction = name == _RECOMMENDED_CORRECTION
        normalized.append({
            "name": name,
            "size_bytes": size_bytes,
            "size_gb": round(size_bytes / 1e9, 2) if size_bytes is not None else None,
            "modified_at": str(record.get("modified_at")
                               or record.get("modified") or ""),
            "digest": str(record.get("digest") or ""),
            "family": str(details.get("family") or record.get("family") or ""),
            "families": [str(f) for f in families] if isinstance(families, list) else [],
            "parameter_size": str(details.get("parameter_size")
                                  or record.get("parameter_size")
                                  or record.get("params") or ""),
            "quantization": str(details.get("quantization_level")
                                or record.get("quantization_level")
                                or record.get("quant") or ""),
            "format": str(details.get("format") or record.get("format") or ""),
            "recommended": is_generation or is_correction,
            "recommended_generation": is_generation,
            "recommended_correction": is_correction,
            "recommended_role": ("generation" if is_generation else
                                 "correction" if is_correction else ""),
        })

    normalized.sort(key=lambda m: (not m["recommended"], m["name"].casefold()))
    names = {m["name"] for m in normalized}
    recommended = {
        "generation": _RECOMMENDED_GENERATION if _RECOMMENDED_GENERATION in names else None,
        "correction": _RECOMMENDED_CORRECTION if _RECOMMENDED_CORRECTION in names else None,
    }
    return {"models": normalized, "count": len(normalized),
            "recommended": recommended, "defaults": dict(recommended)}
