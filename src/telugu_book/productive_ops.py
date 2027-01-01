"""Pure, testable helpers for productive day-to-day library operations.

This module sits beside ``app_enhancements.py`` and follows the same
conventions: the web layer passes the job dictionaries it already keeps
(``id``/``title``/``status``/``source_type``/``source_name``/``progress``/
``options``/``created_at``/``updated_at``/``report``/``file_sizes``/
``downloads``, optionally enriched with library ``tags``/``favorite``/
``collection``) and renders the plain JSON-compatible dictionaries returned
here.  Only the standard library is used, and nothing here imports
``web.py``.

Safety boundaries:

* helpers never mutate their inputs and never delete, move or write files;
  the only deletion-related output is the clearly named
  :func:`backups_to_prune` *list computation*, which the caller may act on;
* the inbox scanner is read-only, does not follow symlinks, and skips
  hidden/empty/non-PDF entries instead of raising on them;
* the resource snapshot performs no network access itself -- Ollama's
  loaded models come from an injectable fetcher supplied by the caller.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

__all__ = [
    # Bulk metadata
    "validate_bulk_metadata_update",
    "apply_bulk_metadata_update",
    "apply_bulk_metadata_to_library_meta",
    # Smart collections
    "SMART_COLLECTION_NAMES",
    "classify_job",
    "smart_collections",
    # Watch / inbox folder
    "scan_inbox_folder",
    # Overnight schedule + queue pause/resume
    "parse_time_of_day",
    "is_within_schedule_window",
    "next_schedule_transition",
    "schedule_status",
    "default_queue_state",
    "pause_queue",
    "resume_queue",
    "set_queue_schedule",
    "queue_can_run",
    # Resource monitor
    "format_bytes",
    "parse_meminfo",
    "parse_vm_stat",
    "low_disk_warning",
    "resource_snapshot",
    # Auto-backup
    "backup_filename",
    "parse_backup_timestamp",
    "backup_due",
    "backups_to_prune",
    "auto_backup_plan",
    # Library catalog export
    "CATALOG_FIELDS",
    "catalog_rows",
    "export_library_catalog_json",
    "export_library_catalog_csv",
]

# ---------------------------------------------------------------------------
# Small shared job-dict accessors (shapes mirror app_enhancements.py)
# ---------------------------------------------------------------------------

_SUCCESS_STATUSES = {"done", "completed", "complete", "success",
                     "succeeded", "finished"}
_UNFINISHED_STATUSES = {
    "queued", "waiting", "running", "downloading", "processing",
    "paused", "interrupted", "stopped", "failed", "failure",
    "error", "errored",
}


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
    return [dict(job) for job in values if isinstance(job, Mapping)]


def _job_id(job: Mapping) -> str:
    return str(job.get("id") or job.get("job_id") or "").strip()


def _job_title(job: Mapping) -> str:
    return str(job.get("title") or job.get("name") or "Untitled").strip() \
        or "Untitled"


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


def _parse_time(value: Any) -> datetime | None:
    """Parse ISO strings / epoch seconds-or-ms / datetimes; aware UTC out."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        seconds = float(value) / 1000.0 if abs(float(value)) > 10_000_000_000 \
            else float(value)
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
    return value.astimezone(timezone.utc).isoformat(timespec="seconds") \
        if value else ""


def _now_utc(now: Any = None) -> datetime:
    parsed = _parse_time(now)
    return parsed if parsed is not None else datetime.now(timezone.utc)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _first_number(containers: Iterable[Any], keys: Iterable[str]) -> float | None:
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        for key in keys:
            number = _number(container.get(key))
            if number is not None:
                return number
    return None


def _report(job: Mapping) -> Mapping:
    report = job.get("report")
    return report if isinstance(report, Mapping) else {}


def _options(job: Mapping) -> Mapping:
    options = job.get("options")
    return options if isinstance(options, Mapping) else {}


def _job_source_size(job: Mapping) -> int | None:
    file_sizes = job.get("file_sizes") \
        if isinstance(job.get("file_sizes"), Mapping) else {}
    value = _first_number(
        [job, file_sizes, _report(job)],
        ("source_size", "file_size", "input_bytes", "source_bytes",
         "size_bytes", "total_bytes", "input_pdf_bytes", "size"))
    return int(value) if value is not None and value > 0 else None


def _job_pages(job: Mapping) -> int | None:
    file_sizes = job.get("file_sizes") \
        if isinstance(job.get("file_sizes"), Mapping) else {}
    value = _first_number(
        [job, file_sizes, _report(job)],
        ("total_pages", "page_count", "pages", "processed_page_count"))
    return int(value) if value is not None and value > 0 else None


def _job_image_count(job: Mapping) -> int | None:
    """Explicit image count, or None when the job simply doesn't say."""
    report = _report(job)
    value = _first_number(
        [report, job],
        ("images_generated_or_reused", "images_generated", "image_count",
         "images_count", "scene_images"))
    if value is not None:
        return max(0, int(value))
    for container in (report, job):
        images = container.get("images")
        if isinstance(images, (list, tuple)):
            return len(images)
        number = _number(images)
        if number is not None:
            return max(0, int(number))
    if _options(job).get("images") is False:
        return 0
    return None


def _job_flagged_count(job: Mapping) -> int:
    report = _report(job)
    total = 0
    for key in ("quality_flagged_verses", "quality_flagged", "flagged_verses",
                "flagged_count", "failed_verses", "failed", "failed_count",
                "unreadable_verses", "unreadable", "unreadable_count"):
        value = _number(report.get(key))
        if value is None:
            value = _number(job.get(key))
        if value:
            total += max(0, int(value))
    for container in (job, report):
        flags = container.get("quality_flags")
        if isinstance(flags, (list, tuple, Mapping)):
            total += len(flags)
        if container.get("flagged") is True or \
                container.get("quality_flagged") is True:
            total += 1
    return total


def _clean_text(value: Any, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit].strip()


def _embedded_meta(job: Mapping) -> dict:
    """Library metadata embedded in a job dict (library sub-dict wins)."""
    library = job.get("library") if isinstance(job.get("library"), Mapping) else {}
    tags = library.get("tags", job.get("tags"))
    if isinstance(tags, str):
        tags = re.split(r"[,;]", tags)
    cleaned: list[str] = []
    seen: set[str] = set()
    if isinstance(tags, Iterable):
        for item in tags:
            tag = _clean_text(item, 64)
            if tag and tag.casefold() not in seen:
                seen.add(tag.casefold())
                cleaned.append(tag)
    favorite = library.get("favorite", library.get(
        "favourite", job.get("favorite", job.get("favourite", False))))
    collection = library.get("collection", job.get("collection", ""))
    return {
        "tags": cleaned,
        "favorite": bool(favorite),
        "collection": _clean_text(collection, 100),
        "updated_at": str(library.get("updated_at") or ""),
    }


# ---------------------------------------------------------------------------
# Bulk metadata update: validation + application on job dicts / library meta
# ---------------------------------------------------------------------------

_BULK_FIELDS = {"job_ids", "tags", "add_tags", "remove_tags", "favorite",
                "favourite", "collection", "clear_collection"}
_MAX_TAGS = 50
_MAX_TAG_LEN = 64
_MAX_COLLECTION_LEN = 100


def _validate_job_id(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text or len(text) > 128 or "/" in text or "\\" in text \
            or text in {".", ".."} or "\x00" in text:
        return None
    return text


def _validate_tags(value: Any, field: str,
                   errors: list[str], warnings: list[str]) -> list[str] | None:
    if isinstance(value, str):
        raw: list[Any] = re.split(r"[,;]", value)
    elif isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        raw = list(value)
    else:
        errors.append(f"{field} must be a list of strings")
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            errors.append(f"{field} items must be strings")
            return None
        if any(ord(ch) < 32 for ch in item):
            errors.append(f"{field} items must not contain control characters")
            return None
        tag = re.sub(r"\s+", " ", item).strip()
        if not tag:
            warnings.append(f"empty {field} item dropped")
            continue
        if len(tag) > _MAX_TAG_LEN:
            errors.append(f"tag {tag[:24]!r} is longer than {_MAX_TAG_LEN} characters")
            return None
        if tag.casefold() in seen:
            warnings.append(f"duplicate tag {tag!r} dropped")
            continue
        seen.add(tag.casefold())
        cleaned.append(tag)
    if len(cleaned) > _MAX_TAGS:
        errors.append(f"at most {_MAX_TAGS} tags are allowed")
        return None
    return cleaned


def validate_bulk_metadata_update(
    update: Any,
    job_ids: Iterable[str] | None = None,
) -> dict:
    """Validate a bulk library-metadata update without applying it.

    ``update`` may carry ``job_ids`` plus any of ``tags`` (replace all),
    ``add_tags`` / ``remove_tags`` (edit in place; not combinable with
    ``tags``), ``favorite`` (bool), ``collection`` (string, ``""`` clears)
    or ``clear_collection`` (bool).  An explicit ``job_ids`` argument wins
    over ``update["job_ids"]``.

    Returns ``{valid, errors, warnings, normalized}`` where ``normalized``
    always has ``job_ids/tags/add_tags/remove_tags/favorite/collection/
    clear_collection`` keys, with ``None`` for fields left untouched.
    """
    errors: list[str] = []
    warnings: list[str] = []
    normalized: dict[str, Any] = {
        "job_ids": [], "tags": None, "add_tags": None, "remove_tags": None,
        "favorite": None, "collection": None, "clear_collection": False,
    }
    if not isinstance(update, Mapping):
        return {"valid": False, "errors": ["update must be an object"],
                "warnings": [], "normalized": normalized}
    unknown = sorted(str(k) for k in update if k not in _BULK_FIELDS)
    if unknown:
        errors.append(f"unknown field(s): {', '.join(unknown)}")

    raw_ids = job_ids if job_ids is not None else update.get("job_ids")
    if raw_ids is None:
        errors.append("job_ids is required")
    elif isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, Iterable):
        errors.append("job_ids must be a list of job ids")
    else:
        for raw in raw_ids:
            job_id = _validate_job_id(raw)
            if job_id is None:
                errors.append(f"invalid job id: {raw!r}")
            elif job_id in normalized["job_ids"]:
                warnings.append(f"duplicate job id {job_id!r} dropped")
            else:
                normalized["job_ids"].append(job_id)
        if not normalized["job_ids"] and not errors:
            errors.append("select at least one job")

    for field in ("tags", "add_tags", "remove_tags"):
        if update.get(field) is not None:
            normalized[field] = _validate_tags(
                update[field], field, errors, warnings)
    if normalized["tags"] is not None and (
            normalized["add_tags"] or normalized["remove_tags"]):
        errors.append("tags cannot be combined with add_tags/remove_tags")

    favorite = update.get("favorite", update.get("favourite"))
    if favorite is not None:
        if not isinstance(favorite, bool):
            errors.append("favorite must be true or false")
        else:
            normalized["favorite"] = favorite

    if update.get("collection") is not None:
        collection = update["collection"]
        if not isinstance(collection, str):
            errors.append("collection must be a string")
        elif any(ord(ch) < 32 for ch in collection):
            errors.append("collection must not contain control characters")
        else:
            cleaned = re.sub(r"\s+", " ", collection).strip()
            if len(cleaned) > _MAX_COLLECTION_LEN:
                errors.append(
                    f"collection is longer than {_MAX_COLLECTION_LEN} characters")
            else:
                normalized["collection"] = cleaned
    if update.get("clear_collection") is not None:
        if not isinstance(update["clear_collection"], bool):
            errors.append("clear_collection must be true or false")
        else:
            normalized["clear_collection"] = update["clear_collection"]
    if normalized["clear_collection"] and normalized["collection"]:
        errors.append("collection cannot be combined with clear_collection")

    touched = any(normalized[field] is not None for field in
                   ("tags", "add_tags", "remove_tags", "favorite", "collection")) \
        or normalized["clear_collection"]
    if not touched and not errors:
        errors.append("nothing to update: set tags, favorite or collection")
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "normalized": normalized}


def _apply_normalized_meta(meta: Mapping, normalized: Mapping,
                           updated_at: str) -> dict:
    record = {
        "tags": list(meta.get("tags") or []),
        "favorite": bool(meta.get("favorite", False)),
        "collection": str(meta.get("collection") or ""),
        "updated_at": str(meta.get("updated_at") or ""),
    }
    if normalized["tags"] is not None:
        record["tags"] = list(normalized["tags"])
    else:
        if normalized["add_tags"]:
            seen = {t.casefold() for t in record["tags"]}
            for tag in normalized["add_tags"]:
                if tag.casefold() not in seen and len(record["tags"]) < _MAX_TAGS:
                    seen.add(tag.casefold())
                    record["tags"].append(tag)
        if normalized["remove_tags"]:
            drop = {t.casefold() for t in normalized["remove_tags"]}
            record["tags"] = [t for t in record["tags"]
                              if t.casefold() not in drop]
    if normalized["favorite"] is not None:
        record["favorite"] = normalized["favorite"]
    if normalized["clear_collection"]:
        record["collection"] = ""
    elif normalized["collection"] is not None:
        record["collection"] = normalized["collection"]
    record["updated_at"] = updated_at
    return record


def apply_bulk_metadata_update(
    jobs: Any,
    update: Mapping,
    job_ids: Iterable[str] | None = None,
    *,
    now: Any = None,
) -> dict:
    """Apply a validated bulk update to copies of the selected job dicts.

    Inputs are never mutated.  Selected jobs get fresh ``tags`` /
    ``favorite`` / ``collection`` keys plus a ``library`` record matching
    the ``library-meta.json`` shape.  Raises ``ValueError`` listing every
    validation error.  Returns ``{jobs, updated_ids, missing_ids,
    changes}`` with ``jobs`` in the original order (all jobs, updated or
    not) so the caller can swap its list wholesale.
    """
    check = validate_bulk_metadata_update(update, job_ids)
    if not check["valid"]:
        raise ValueError("; ".join(check["errors"]))
    normalized = check["normalized"]
    wanted = set(normalized["job_ids"])
    updated_at = _iso(_now_utc(now))
    out: list[dict] = []
    updated_ids: list[str] = []
    changes: list[dict] = []
    for job in _job_list(jobs):
        item = copy.deepcopy(job)
        job_id = _job_id(item)
        if job_id in wanted:
            before = _embedded_meta(item)
            after = _apply_normalized_meta(before, normalized, updated_at)
            library = dict(item["library"]) \
                if isinstance(item.get("library"), Mapping) else {}
            library.update(after)
            item["library"] = library
            item["tags"] = list(after["tags"])
            item["favorite"] = after["favorite"]
            item["collection"] = after["collection"]
            if job_id not in updated_ids:
                updated_ids.append(job_id)
                changes.append({
                    "id": job_id, "before": before, "after": after,
                    "changed": {k: before[k] for k in
                                ("tags", "favorite", "collection")}
                               != {k: after[k] for k in
                                   ("tags", "favorite", "collection")},
                })
        out.append(item)
    return {
        "jobs": out,
        "updated_ids": updated_ids,
        "missing_ids": [j for j in normalized["job_ids"] if j not in updated_ids],
        "changes": changes,
        "warnings": check["warnings"],
    }


def apply_bulk_metadata_to_library_meta(
    library_meta: Any,
    update: Mapping,
    job_ids: Iterable[str] | None = None,
    *,
    now: Any = None,
) -> dict:
    """Apply a bulk update to a ``library-meta.json``-shaped mapping.

    Accepts either ``{job_id: record}`` or ``{"jobs": {job_id: record}}``
    and returns ``{meta, updated_ids, created_ids}`` where ``meta`` is a
    fresh ``{job_id: record}`` mapping ready to persist.  Records are
    created for selected ids that had none.
    """
    check = validate_bulk_metadata_update(update, job_ids)
    if not check["valid"]:
        raise ValueError("; ".join(check["errors"]))
    raw = library_meta.get("jobs") if isinstance(library_meta, Mapping) \
        and isinstance(library_meta.get("jobs"), Mapping) else library_meta
    meta: dict[str, dict] = {}
    if isinstance(raw, Mapping):
        for job_id, record in raw.items():
            if isinstance(record, Mapping):
                meta[str(job_id)] = _embedded_meta({"library": record})
    updated_at = _iso(_now_utc(now))
    created: list[str] = []
    for job_id in check["normalized"]["job_ids"]:
        if job_id not in meta:
            created.append(job_id)
        meta[job_id] = _apply_normalized_meta(
            meta.get(job_id) or {}, check["normalized"], updated_at)
    return {"meta": meta,
            "updated_ids": list(check["normalized"]["job_ids"]),
            "created_ids": created,
            "warnings": check["warnings"]}


# ---------------------------------------------------------------------------
# Smart collections
# ---------------------------------------------------------------------------

SMART_COLLECTION_NAMES = ("recent", "unfinished", "flagged", "large",
                          "no-images")

_SMART_LABELS = {
    "recent": "Recent",
    "unfinished": "Unfinished",
    "flagged": "Flagged for review",
    "large": "Large books",
    "no-images": "No images",
}

_DEFAULT_LARGE_BYTES = 50 * 1024 * 1024
_DEFAULT_LARGE_PAGES = 300


def classify_job(
    job: Mapping,
    *,
    now: Any = None,
    recent_days: float = 30,
    large_bytes: int = _DEFAULT_LARGE_BYTES,
    large_pages: int = _DEFAULT_LARGE_PAGES,
) -> list[str]:
    """Smart collections one job belongs to, in SMART_COLLECTION_NAMES order.

    * ``recent`` -- last activity within ``recent_days``;
    * ``unfinished`` -- queued/running/paused/interrupted/failed, or a
      success status still reporting progress below 100;
    * ``flagged`` -- quality-flagged, failed or unreadable verses reported;
    * ``large`` -- source at least ``large_bytes`` or ``large_pages`` pages;
    * ``no-images`` -- a finished (non-scanned) book whose explicit image
      count is zero or which ran with images switched off.  Unknown image
      counts and unfinished books are not claimed as image-less.
    """
    if not isinstance(job, Mapping):
        return []
    found: set[str] = set()
    moment = _now_utc(now)
    activity = None
    for key in ("updated_at", "finished_at", "completed_at",
                "started_at", "created_at"):
        parsed = _job_time(job, key)
        if parsed is not None and (activity is None or parsed > activity):
            activity = parsed
    if activity is not None and recent_days >= 0 and \
            activity >= moment - timedelta(days=float(recent_days)):
        found.add("recent")

    status = _job_status(job)
    progress = _number(job.get("progress"))
    if status in _UNFINISHED_STATUSES or (
            status in _SUCCESS_STATUSES and progress is not None
            and progress < 100):
        found.add("unfinished")
    if _job_flagged_count(job) > 0:
        found.add("flagged")
    size = _job_source_size(job)
    pages = _job_pages(job)
    if (size is not None and large_bytes and size >= large_bytes) or \
            (pages is not None and large_pages and pages >= large_pages):
        found.add("large")
    if status in _SUCCESS_STATUSES and _job_source_type(job) != "scanned" \
            and _options(job).get("conversion_mode") != "telugu-text" \
            and _job_image_count(job) == 0:
        found.add("no-images")
    return [name for name in SMART_COLLECTION_NAMES if name in found]


def smart_collections(
    jobs: Any,
    *,
    now: Any = None,
    recent_days: float = 30,
    large_bytes: int = _DEFAULT_LARGE_BYTES,
    large_pages: int = _DEFAULT_LARGE_PAGES,
    include_jobs: bool = False,
) -> dict:
    """Group job ids into the five smart collections.

    Returns ``{total, counts, collections}``; each collection is
    ``{name, label, count, job_ids}`` (plus deep-copied ``jobs`` when
    ``include_jobs``).  ``recent`` is newest-first; the rest keep input
    order.  A job may appear in several collections.
    """
    job_list = _job_list(jobs)
    moment = _now_utc(now)
    buckets: dict[str, list[dict]] = {name: [] for name in SMART_COLLECTION_NAMES}
    for job in job_list:
        for name in classify_job(job, now=moment, recent_days=recent_days,
                                 large_bytes=large_bytes,
                                 large_pages=large_pages):
            buckets[name].append(job)

    def activity(job: Mapping) -> float:
        times = [t for t in (_job_time(job, key) for key in
                             ("updated_at", "finished_at", "created_at"))
                 if t is not None]
        return max(t.timestamp() for t in times) if times else 0.0

    buckets["recent"].sort(key=lambda j: (-activity(j), _job_id(j)))
    collections: dict[str, dict] = {}
    for name in SMART_COLLECTION_NAMES:
        members = buckets[name]
        entry: dict[str, Any] = {
            "name": name,
            "label": _SMART_LABELS[name],
            "count": len(members),
            "job_ids": [_job_id(job) for job in members],
        }
        if include_jobs:
            entry["jobs"] = copy.deepcopy(members)
        collections[name] = entry
    return {
        "total": len(job_list),
        "counts": {name: collections[name]["count"]
                   for name in SMART_COLLECTION_NAMES},
        "collections": collections,
    }


# ---------------------------------------------------------------------------
# Watch / inbox folder scanning (read-only)
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _known_entry(raw: Any) -> dict | None:
    if isinstance(raw, (str, Path)):
        return {"path": str(raw), "name": Path(str(raw)).name,
                "size_bytes": None, "mtime": None, "sha256": ""}
    if not isinstance(raw, Mapping):
        return None
    path = str(raw.get("path") or raw.get("file_path") or "")
    size = _number(raw.get("size_bytes", raw.get("size")))
    mtime = _number(raw.get("mtime"))
    if mtime is None and raw.get("mtime_iso"):
        parsed = _parse_time(raw.get("mtime_iso"))
        mtime = parsed.timestamp() if parsed else None
    return {
        "path": path,
        "name": str(raw.get("name") or (Path(path).name if path else "")),
        "size_bytes": int(size) if size is not None else None,
        "mtime": float(mtime) if mtime is not None else None,
        "sha256": str(raw.get("sha256") or raw.get("hash") or "").casefold(),
    }


def scan_inbox_folder(
    folder: str | Path,
    *,
    recursive: bool = False,
    known: Iterable[Any] | None = None,
    hash_files: bool = False,
    max_files: int = 1000,
    min_age_seconds: float = 0,
    now: Any = None,
) -> dict:
    """Scan a watch/inbox folder for PDFs worth offering to process.

    Read-only and defensive: symlinks are never followed, hidden and
    zero-byte PDFs are skipped (and reported), non-PDFs are only counted,
    and a missing folder returns ``exists: False`` instead of raising.

    ``known`` describes files already seen/processed -- dicts with any of
    ``path/name/size_bytes/mtime/sha256`` (e.g. a previous scan's
    ``files``) or plain paths.  A file is a duplicate when its SHA-256
    matches (only computed with ``hash_files=True``), or its exact
    size+mtime pair matches a known/earlier file, or its path is known.
    Same-size-only matches are reported as ``possible_duplicate_of`` and
    stay ``is_new`` so a human can decide.  Files younger than
    ``min_age_seconds`` are flagged ``settling`` (possibly still copying)
    and are not ``is_new`` yet.

    Returns ``{folder, exists, is_dir, files, new_files, duplicates,
    skipped, skipped_non_pdf_count, truncated, total, new_count}`` with
    files newest-first; each file is ``{path, name, size_bytes, mtime,
    mtime_iso, sha256, is_new, settling, duplicate_of, duplicate_reason,
    possible_duplicate_of}`` (``sha256`` is ``""`` unless hashed).
    """
    root = Path(folder).expanduser()
    result: dict[str, Any] = {
        "folder": str(root), "exists": False, "is_dir": False,
        "files": [], "new_files": [], "duplicates": [], "skipped": [],
        "skipped_non_pdf_count": 0, "truncated": False,
        "total": 0, "new_count": 0,
    }
    try:
        if root.is_symlink() or not root.exists():
            if root.is_symlink():
                result["skipped"].append(
                    {"path": str(root), "reason": "symlink"})
            return result
        result["exists"] = True
        if not root.is_dir():
            return result
        result["is_dir"] = True
    except OSError:
        return result

    known_entries = [entry for entry in
                     (_known_entry(item) for item in (known or []))
                     if entry]
    known_paths = {os.path.normpath(e["path"]) for e in known_entries if e["path"]}
    known_hashes = {e["sha256"]: e for e in known_entries if e["sha256"]}
    known_size_mtime = {
        (e["size_bytes"], e["mtime"]): e for e in known_entries
        if e["size_bytes"] is not None and e["mtime"] is not None}
    known_sizes: dict[int, dict] = {}
    for entry in known_entries:
        if entry["size_bytes"] is not None:
            known_sizes.setdefault(entry["size_bytes"], entry)

    candidates: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.scandir(current),
                               key=lambda e: e.name.casefold())
        except OSError:
            result["skipped"].append({"path": str(current),
                                      "reason": "unreadable"})
            continue
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_symlink():
                    if entry.name.lower().endswith(".pdf") or entry.is_dir(
                            follow_symlinks=False):
                        result["skipped"].append(
                            {"path": str(path), "reason": "symlink"})
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if recursive and not entry.name.startswith("."):
                        stack.append(path)
                    continue
            except OSError:
                result["skipped"].append({"path": str(path),
                                          "reason": "unreadable"})
                continue
            if not entry.name.lower().endswith(".pdf"):
                result["skipped_non_pdf_count"] += 1
                continue
            if entry.name.startswith("."):
                result["skipped"].append({"path": str(path),
                                          "reason": "hidden"})
                continue
            candidates.append(path)

    moment = _now_utc(now).timestamp()
    files: list[dict] = []
    for path in candidates:
        if len(files) >= max(0, int(max_files)):
            result["truncated"] = True
            break
        try:
            stat = path.stat()
        except OSError:
            result["skipped"].append({"path": str(path),
                                      "reason": "unreadable"})
            continue
        if stat.st_size <= 0:
            result["skipped"].append({"path": str(path), "reason": "empty"})
            continue
        digest = ""
        if hash_files:
            try:
                digest = _sha256_file(path)
            except OSError:
                result["skipped"].append({"path": str(path),
                                          "reason": "unreadable"})
                continue
        files.append({
            "path": str(path),
            "name": path.name,
            "size_bytes": int(stat.st_size),
            "mtime": float(stat.st_mtime),
            "mtime_iso": _iso(datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc)),
            "sha256": digest,
            "is_new": True,
            "settling": bool(min_age_seconds
                             and moment - stat.st_mtime < min_age_seconds),
            "duplicate_of": None,
            "duplicate_reason": "",
            "possible_duplicate_of": None,
        })

    # Judge duplicates oldest-first so the original stays "new" and later
    # copies point at it; display order (newest-first) is applied after.
    files.sort(key=lambda f: (f["mtime"], f["name"].casefold(), f["path"]))
    seen_hashes: dict[str, dict] = {}
    seen_size_mtime: dict[tuple, dict] = {}
    seen_sizes: dict[int, dict] = {}
    for record in files:
        duplicate_of = None
        reason = ""
        possible = None
        if os.path.normpath(record["path"]) in known_paths:
            duplicate_of, reason = record["path"], "known_path"
        elif record["sha256"] and record["sha256"] in known_hashes:
            other = known_hashes[record["sha256"]]
            duplicate_of = other["path"] or other["name"]
            reason = "known_sha256"
        elif record["sha256"] and record["sha256"] in seen_hashes:
            duplicate_of = seen_hashes[record["sha256"]]["path"]
            reason = "sha256"
        elif (record["size_bytes"], record["mtime"]) in known_size_mtime:
            other = known_size_mtime[(record["size_bytes"], record["mtime"])]
            duplicate_of = other["path"] or other["name"]
            reason = "known_size_mtime"
        elif (record["size_bytes"], record["mtime"]) in seen_size_mtime:
            duplicate_of = seen_size_mtime[
                (record["size_bytes"], record["mtime"])]["path"]
            reason = "size_mtime"
        else:
            same_size = known_sizes.get(record["size_bytes"]) \
                or seen_sizes.get(record["size_bytes"])
            if same_size is not None:
                # A differing hash proves these are different books.
                other_hash = same_size.get("sha256") or ""
                if not (record["sha256"] and other_hash
                        and record["sha256"] != other_hash):
                    possible = same_size.get("path") or same_size.get("name")
        record["duplicate_of"] = duplicate_of
        record["duplicate_reason"] = reason
        record["possible_duplicate_of"] = possible
        record["is_new"] = duplicate_of is None and not record["settling"]
        if record["sha256"]:
            seen_hashes.setdefault(record["sha256"], record)
        seen_size_mtime.setdefault(
            (record["size_bytes"], record["mtime"]), record)
        seen_sizes.setdefault(record["size_bytes"], record)

    files.sort(key=lambda f: (-f["mtime"], f["name"].casefold(), f["path"]))
    result["files"] = files
    result["new_files"] = [f for f in files if f["is_new"]]
    result["duplicates"] = [f for f in files if f["duplicate_of"] is not None]
    result["total"] = len(files)
    result["new_count"] = len(result["new_files"])
    return result


# ---------------------------------------------------------------------------
# Overnight schedule window + queue pause/resume state
# ---------------------------------------------------------------------------

_WEEKDAY_NAMES = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4,
                  "sat": 5, "sun": 6}


def parse_time_of_day(value: Any) -> time:
    """Parse ``"22:00"`` / ``"22:30:00"`` / an hour int / a ``time``.

    Raises ``ValueError`` for anything else or out-of-range values.
    """
    if isinstance(value, time):
        return value.replace(tzinfo=None)
    if isinstance(value, int) and not isinstance(value, bool):
        if 0 <= value <= 23:
            return time(value)
        raise ValueError(f"hour out of range: {value!r}")
    text = str(value or "").strip()
    match = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", text)
    if not match:
        raise ValueError(f"expected HH:MM time, got {value!r}")
    hour, minute = int(match.group(1)), int(match.group(2))
    second = int(match.group(3) or 0)
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError(f"time out of range: {value!r}")
    return time(hour, minute, second)


def _normalize_weekdays(weekdays: Any) -> list[int] | None:
    """Sorted unique weekday ints (Mon=0..Sun=6), or None for every day."""
    if weekdays is None:
        return None
    if isinstance(weekdays, (str, bytes)) or not isinstance(weekdays, Iterable):
        raise ValueError("weekdays must be a list of 0-6 (Mon-Sun)")
    days: set[int] = set()
    for item in weekdays:
        if isinstance(item, str) and item.strip().casefold()[:3] in _WEEKDAY_NAMES:
            days.add(_WEEKDAY_NAMES[item.strip().casefold()[:3]])
        elif isinstance(item, int) and not isinstance(item, bool) \
                and 0 <= item <= 6:
            days.add(item)
        else:
            raise ValueError(f"invalid weekday: {item!r} (use 0-6, Mon-Sun)")
    return sorted(days)


def _as_moment(now: Any) -> datetime:
    if isinstance(now, datetime):
        return now
    parsed = _parse_time(now)
    if parsed is not None:
        return parsed
    return datetime.now().astimezone()


def is_within_schedule_window(
    now: Any,
    start: Any = "22:00",
    end: Any = "07:00",
    *,
    weekdays: Iterable[Any] | None = None,
) -> bool:
    """True when ``now`` falls in the [start, end) daily window.

    Windows may wrap past midnight (the overnight case).  ``start == end``
    means the whole day.  ``weekdays`` (Mon=0..Sun=6, or names like
    ``"mon"``) names the days a window *starts*: for a wrapping window the
    after-midnight part belongs to the previous day, so Mon 22:00-07:00
    covers Tue 03:00 but not Mon 03:00.  ``now`` is taken at face value in
    its own timezone (naive = local wall time).
    """
    moment = _as_moment(now)
    start_t = parse_time_of_day(start)
    end_t = parse_time_of_day(end)
    days = _normalize_weekdays(weekdays)
    current = moment.time().replace(tzinfo=None)
    if start_t == end_t:
        return days is None or moment.weekday() in days
    if start_t < end_t:
        if not (start_t <= current < end_t):
            return False
        return days is None or moment.weekday() in days
    # Wrapping (overnight) window.
    if current >= start_t:
        return days is None or moment.weekday() in days
    if current < end_t:
        previous = (moment - timedelta(days=1)).weekday()
        return days is None or previous in days
    return False


def next_schedule_transition(
    now: Any,
    start: Any = "22:00",
    end: Any = "07:00",
    *,
    weekdays: Iterable[Any] | None = None,
) -> dict:
    """When the window next opens/closes: ``{in_window, next_change_at,
    seconds_until}`` (``next_change_at`` keeps ``now``'s timezone; both
    are None when the state never changes, e.g. an all-day every-day
    window or an empty weekday set)."""
    moment = _as_moment(now)
    start_t = parse_time_of_day(start)
    end_t = parse_time_of_day(end)
    days = _normalize_weekdays(weekdays)
    in_window = is_within_schedule_window(moment, start_t, end_t, weekdays=days)
    candidates: list[datetime] = []
    for offset in range(-1, 10):
        day = (moment + timedelta(days=offset)).date()
        for boundary in (start_t, end_t, time(0, 0)):
            candidates.append(datetime.combine(day, boundary,
                                               tzinfo=moment.tzinfo))
    for candidate in sorted(set(candidates)):
        if candidate <= moment:
            continue
        if is_within_schedule_window(candidate, start_t, end_t,
                                     weekdays=days) != in_window:
            return {
                "in_window": in_window,
                "next_change_at": candidate.isoformat(timespec="seconds"),
                "seconds_until": int((candidate - moment).total_seconds()),
            }
    return {"in_window": in_window, "next_change_at": None,
            "seconds_until": None}


def schedule_status(
    now: Any = None,
    start: Any = "22:00",
    end: Any = "07:00",
    *,
    weekdays: Iterable[Any] | None = None,
    enabled: bool = True,
) -> dict:
    """UI-ready schedule summary; a disabled schedule never blocks."""
    moment = _as_moment(now)
    start_t = parse_time_of_day(start)
    end_t = parse_time_of_day(end)
    days = _normalize_weekdays(weekdays)
    transition = next_schedule_transition(moment, start_t, end_t, weekdays=days)
    return {
        "enabled": bool(enabled),
        "start": start_t.strftime("%H:%M"),
        "end": end_t.strftime("%H:%M"),
        "weekdays": days,
        "overnight": start_t > end_t,
        "in_window": transition["in_window"] if enabled else True,
        "next_change_at": transition["next_change_at"] if enabled else None,
        "seconds_until_change": transition["seconds_until"] if enabled else None,
    }


def default_queue_state() -> dict:
    """Fresh pause/schedule state for the job queue."""
    return {
        "paused": False,
        "paused_at": "",
        "pause_reason": "",
        "resumed_at": "",
        "schedule": {"enabled": False, "start": "22:00", "end": "07:00",
                     "weekdays": None},
    }


def _normalize_queue_state(state: Any) -> tuple[dict, list[str]]:
    normalized = default_queue_state()
    errors: list[str] = []
    if isinstance(state, Mapping):
        for key, value in state.items():
            if key != "schedule":
                normalized[key] = copy.deepcopy(value)
        normalized["paused"] = bool(state.get("paused", False))
        for key in ("paused_at", "pause_reason", "resumed_at"):
            normalized[key] = str(state.get(key) or "")
        schedule = state.get("schedule")
        if isinstance(schedule, Mapping):
            merged = dict(normalized["schedule"])
            merged.update({k: copy.deepcopy(v) for k, v in schedule.items()})
            merged["enabled"] = bool(schedule.get("enabled", False))
            try:
                merged["start"] = parse_time_of_day(
                    schedule.get("start", "22:00")).strftime("%H:%M")
                merged["end"] = parse_time_of_day(
                    schedule.get("end", "07:00")).strftime("%H:%M")
                merged["weekdays"] = _normalize_weekdays(
                    schedule.get("weekdays"))
            except ValueError as exc:
                errors.append(str(exc))
            normalized["schedule"] = merged
    return normalized, errors


def pause_queue(state: Any = None, *, reason: str = "",
                now: Any = None) -> dict:
    """New state with the queue paused (input untouched, idempotent)."""
    normalized, _ = _normalize_queue_state(state)
    if not normalized["paused"]:
        normalized["paused_at"] = _iso(_now_utc(now))
    normalized["paused"] = True
    if reason:
        normalized["pause_reason"] = _clean_text(reason, 200)
    return normalized


def resume_queue(state: Any = None, *, now: Any = None) -> dict:
    """New state with the queue resumed (input untouched, idempotent)."""
    normalized, _ = _normalize_queue_state(state)
    normalized["paused"] = False
    normalized["pause_reason"] = ""
    normalized["resumed_at"] = _iso(_now_utc(now))
    return normalized


def set_queue_schedule(
    state: Any = None,
    *,
    enabled: bool | None = None,
    start: Any = None,
    end: Any = None,
    weekdays: Iterable[Any] | None = None,
) -> dict:
    """New state with schedule fields updated; invalid values raise.

    ``weekdays=None`` keeps the stored set; pass ``[]`` for no days or a
    list of 0-6/name values.  (To clear back to every day, pass all seven.)
    """
    normalized, _ = _normalize_queue_state(state)
    schedule = normalized["schedule"]
    if enabled is not None:
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be true or false")
        schedule["enabled"] = enabled
    if start is not None:
        schedule["start"] = parse_time_of_day(start).strftime("%H:%M")
    if end is not None:
        schedule["end"] = parse_time_of_day(end).strftime("%H:%M")
    if weekdays is not None:
        schedule["weekdays"] = _normalize_weekdays(weekdays)
    return normalized


def queue_can_run(state: Any = None, *, now: Any = None) -> dict:
    """``{can_run, paused, in_window, reasons, next_change_at, state}``.

    Reasons are ``"paused"``, ``"outside_schedule_window"`` and/or
    ``"invalid_schedule"`` (a corrupt stored schedule fails closed rather
    than running books at an unexpected hour).
    """
    normalized, errors = _normalize_queue_state(state)
    schedule = normalized["schedule"]
    moment = _as_moment(now)
    reasons: list[str] = []
    if normalized["paused"]:
        reasons.append("paused")
    in_window = True
    next_change = None
    if errors:
        reasons.append("invalid_schedule")
        in_window = False
    elif schedule["enabled"]:
        transition = next_schedule_transition(
            moment, schedule["start"], schedule["end"],
            weekdays=schedule["weekdays"])
        in_window = transition["in_window"]
        next_change = transition["next_change_at"]
        if not in_window:
            reasons.append("outside_schedule_window")
    return {
        "can_run": not reasons,
        "paused": normalized["paused"],
        "in_window": in_window,
        "reasons": reasons,
        "next_change_at": next_change,
        "schedule_errors": errors,
        "state": normalized,
    }


# ---------------------------------------------------------------------------
# Resource monitor snapshot
# ---------------------------------------------------------------------------

def format_bytes(value: Any) -> str:
    """Human size like ``"12.3 GB"`` (``"unknown"`` for non-numbers)."""
    number = _number(value)
    if number is None or number < 0:
        return "unknown"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(number)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"  # pragma: no cover


def parse_meminfo(text: str) -> dict:
    """``{total_bytes, available_bytes}`` from Linux ``/proc/meminfo``."""
    values: dict[str, int] = {}
    for line in str(text or "").splitlines():
        match = re.match(r"^(MemTotal|MemAvailable|MemFree):\s+(\d+)\s*kB", line)
        if match:
            values[match.group(1)] = int(match.group(2)) * 1024
    return {
        "total_bytes": values.get("MemTotal"),
        "available_bytes": values.get("MemAvailable", values.get("MemFree")),
    }


def parse_vm_stat(text: str, page_size: int | None = None) -> dict:
    """Available bytes from macOS ``vm_stat`` output (free+inactive+speculative)."""
    text = str(text or "")
    if page_size is None:
        match = re.search(r"page size of (\d+) bytes", text)
        page_size = int(match.group(1)) if match else 4096
    pages = 0
    found = False
    for label in ("Pages free", "Pages inactive", "Pages speculative"):
        match = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", text, re.MULTILINE)
        if match:
            pages += int(match.group(1))
            found = True
    return {"available_bytes": pages * page_size if found else None,
            "page_size": page_size}


def _memory_snapshot(meminfo_text: str | None = None) -> dict:
    total = available = None
    source = ""
    text = meminfo_text
    if text is None:
        try:
            text = Path("/proc/meminfo").read_text(encoding="utf-8")
        except OSError:
            text = None
    if text:
        parsed = parse_meminfo(text)
        total, available = parsed["total_bytes"], parsed["available_bytes"]
        if total:
            source = "/proc/meminfo"
    if not total:
        # macOS fallback: sysctl for total RAM, vm_stat for availability.
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True, timeout=2)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                total = int(out.stdout.strip())
                source = "sysctl"
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            out = subprocess.run(["vm_stat"], capture_output=True,
                                 text=True, timeout=2)
            if out.returncode == 0:
                available = parse_vm_stat(out.stdout)["available_bytes"]
        except (OSError, subprocess.SubprocessError):
            pass
    used_percent = None
    if total and available is not None:
        used_percent = round(max(0.0, min(100.0,
                                          (total - available) / total * 100)), 1)
    return {"total_bytes": total, "available_bytes": available,
            "used_percent": used_percent, "source": source}


def low_disk_warning(
    disk: Any,
    *,
    min_free_bytes: int = 5 * 1024 ** 3,
    min_free_percent: float = 5.0,
) -> str | None:
    """Warning text when free space is under either threshold, else None.

    ``disk`` is a snapshot ``disk`` dict (or a whole snapshot containing
    one).  Unknown free space yields no warning -- absence of data is not
    treated as a full disk.
    """
    if isinstance(disk, Mapping) and isinstance(disk.get("disk"), Mapping):
        disk = disk["disk"]
    if not isinstance(disk, Mapping):
        return None
    free = _number(disk.get("free_bytes", disk.get("free")))
    total = _number(disk.get("total_bytes", disk.get("total")))
    percent = _number(disk.get("free_percent"))
    if percent is None and free is not None and total:
        percent = free / total * 100
    if free is None and percent is None:
        return None
    if (free is not None and min_free_bytes and free < min_free_bytes) or \
            (percent is not None and min_free_percent
             and percent < min_free_percent):
        detail = format_bytes(free) if free is not None else "little space"
        if percent is not None:
            detail += f" ({percent:.1f}%)"
        return f"Low disk space: only {detail} free. " \
               "Large books and model downloads may fail."
    return None


def _disk_snapshot(path: str | Path, min_free_bytes: int,
                   min_free_percent: float) -> dict:
    requested = Path(path).expanduser()
    probe = requested
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    disk: dict[str, Any] = {
        "path": str(probe), "requested_path": str(requested),
        "total_bytes": None, "used_bytes": None, "free_bytes": None,
        "free_percent": None, "low_disk": False, "warning": None,
    }
    try:
        usage = shutil.disk_usage(probe)
    except OSError:
        return disk
    disk.update({
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "free_percent": round(usage.free / usage.total * 100, 1)
        if usage.total else None,
    })
    warning = low_disk_warning(disk, min_free_bytes=min_free_bytes,
                               min_free_percent=min_free_percent)
    disk["warning"] = warning
    disk["low_disk"] = warning is not None
    return disk


def _ollama_snapshot(fetcher: Callable[[], Any] | None) -> dict:
    if fetcher is None:
        return {"checked": False, "available": None, "models": [],
                "count": 0, "error": ""}
    try:
        payload = fetcher()
    except Exception as exc:  # fetcher is caller code; never propagate
        return {"checked": True, "available": False, "models": [],
                "count": 0, "error": str(exc)[:300]}
    raw = payload.get("models") if isinstance(payload, Mapping) else payload
    models: list[dict] = []
    if isinstance(raw, Iterable) and not isinstance(raw, (str, bytes)):
        for entry in raw:
            if isinstance(entry, str):
                record: Mapping = {"name": entry}
            elif isinstance(entry, Mapping):
                record = entry
            else:
                continue
            name = str(record.get("name") or record.get("model") or "").strip()
            if not name:
                continue
            size = _number(record.get("size"))
            vram = _number(record.get("size_vram"))
            models.append({
                "name": name,
                "size_bytes": int(size) if size is not None else None,
                "size_vram_bytes": int(vram) if vram is not None else None,
                "expires_at": str(record.get("expires_at") or ""),
            })
    models.sort(key=lambda m: m["name"].casefold())
    return {"checked": True, "available": True, "models": models,
            "count": len(models), "error": ""}


def resource_snapshot(
    path: str | Path = ".",
    *,
    ollama_fetcher: Callable[[], Any] | None = None,
    low_disk_bytes: int = 5 * 1024 ** 3,
    low_disk_percent: float = 5.0,
    meminfo_text: str | None = None,
    now: Any = None,
) -> dict:
    """Disk / load / RAM / loaded-Ollama-models snapshot for a status card.

    ``ollama_fetcher`` is a zero-argument callable returning an Ollama
    ``/api/ps`` payload (``{"models": [...]}``) or a plain list; without
    one, Ollama is reported as not checked and no network call is made.
    RAM comes from ``/proc/meminfo`` (``meminfo_text`` injects it in
    tests) with a ``sysctl``/``vm_stat`` fallback on macOS.  Every probe
    degrades to ``None`` fields instead of raising.
    """
    disk = _disk_snapshot(path, low_disk_bytes, low_disk_percent)
    try:
        load = [round(float(value), 2) for value in os.getloadavg()]
    except (OSError, AttributeError):
        load = None
    cpu_count = os.cpu_count()
    memory = _memory_snapshot(meminfo_text)
    warnings = [disk["warning"]] if disk["warning"] else []
    return {
        "checked_at": _iso(_now_utc(now)),
        "disk": disk,
        "cpu": {
            "load_average": load,
            "cpu_count": cpu_count,
            "load_per_cpu": round(load[0] / cpu_count, 2)
            if load and cpu_count else None,
        },
        "memory": memory,
        "ollama": _ollama_snapshot(ollama_fetcher),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Auto-backup: due check + retention pruning decisions (pure)
# ---------------------------------------------------------------------------

_BACKUP_STAMP_RE = re.compile(
    r"(\d{4})-?(\d{2})-?(\d{2})[-_T ]?(\d{2})[:.-]?(\d{2})"
    r"(?:[:.-]?(\d{2}))?")


def backup_filename(now: Any = None, *, prefix: str = "telugu-book-backup") -> str:
    """Timestamped backup name, e.g. ``telugu-book-backup-20261209-223000.zip``.

    Uses the wall-clock time of ``now`` as given (local time by default),
    matching what a user sees in Finder; :func:`parse_backup_timestamp`
    reads it back.
    """
    if isinstance(now, datetime):
        moment = now
    else:
        parsed = _parse_time(now)
        moment = parsed if parsed is not None else datetime.now().astimezone()
    safe_prefix = re.sub(r"[^A-Za-z0-9._-]+", "-", str(prefix or "backup")) \
        .strip("-.") or "backup"
    return f"{safe_prefix}-{moment.strftime('%Y%m%d-%H%M%S')}.zip"


def parse_backup_timestamp(name: Any) -> datetime | None:
    """Timestamp embedded in a backup filename, or None.

    Understands ``...-20261209-223000.zip`` and ISO-ish
    ``...-2026-12-09_22-30-00.zip``.  Returned naive-as-UTC (aware UTC)
    so it compares cleanly with other parsed times.
    """
    match = _BACKUP_STAMP_RE.search(str(name or ""))
    if not match:
        return None
    try:
        return datetime(
            int(match.group(1)), int(match.group(2)), int(match.group(3)),
            int(match.group(4)), int(match.group(5)),
            int(match.group(6) or 0), tzinfo=timezone.utc)
    except ValueError:
        return None


def backup_due(
    last_backup_at: Any = None,
    *,
    now: Any = None,
    interval_hours: float = 24,
    enabled: bool = True,
) -> dict:
    """``{due, reason, last_backup_at, next_due_at, overdue_seconds}``.

    Never backed up (or an unparseable record) is due immediately; a
    last-backup time in the future is not due.  Pure decision only --
    creating the zip stays with ``app_enhancements.create_backup_zip``.
    """
    if not isinstance(interval_hours, (int, float)) \
            or isinstance(interval_hours, bool) or interval_hours <= 0:
        raise ValueError("interval_hours must be a positive number")
    moment = _now_utc(now)
    last = _parse_time(last_backup_at)
    result: dict[str, Any] = {
        "due": False, "reason": "", "enabled": bool(enabled),
        "interval_hours": float(interval_hours),
        "last_backup_at": _iso(last), "next_due_at": "",
        "overdue_seconds": 0,
    }
    if not enabled:
        result["reason"] = "disabled"
        return result
    if last is None:
        result.update(due=True,
                      reason="never" if last_backup_at in (None, "")
                      else "unknown_last_backup",
                      next_due_at=_iso(moment))
        return result
    next_due = last + timedelta(hours=float(interval_hours))
    result["next_due_at"] = _iso(next_due)
    if moment >= next_due:
        result.update(due=True, reason="interval_elapsed",
                      overdue_seconds=int((moment - next_due).total_seconds()))
    else:
        result["reason"] = "not_due_yet"
    return result


def _backup_entry(raw: Any) -> dict | None:
    if isinstance(raw, (str, Path)):
        path, name = str(raw), Path(str(raw)).name
        stamp, size = parse_backup_timestamp(name), None
    elif isinstance(raw, Mapping):
        path = str(raw.get("path") or raw.get("file_path") or "")
        name = str(raw.get("name") or (Path(path).name if path else ""))
        stamp = None
        for key in ("created_at", "mtime_iso", "modified_at", "timestamp"):
            stamp = _parse_time(raw.get(key))
            if stamp is not None:
                break
        if stamp is None:
            stamp = _parse_time(raw.get("mtime"))
        if stamp is None:
            stamp = parse_backup_timestamp(name)
        size_value = _number(raw.get("size_bytes", raw.get("size")))
        size = int(size_value) if size_value is not None else None
    else:
        return None
    if not name:
        return None
    return {"path": path or name, "name": name, "size_bytes": size,
            "created_at": _iso(stamp), "_stamp": stamp}


def backups_to_prune(
    files: Iterable[Any],
    *,
    keep: int = 7,
    max_age_days: float | None = None,
    min_keep: int = 1,
    now: Any = None,
) -> dict:
    """Retention decision: which old backups *could* be deleted.

    Pure list computation -- nothing is deleted here.  Only files whose
    name looks like a backup zip (contains ``backup``, ends ``.zip``) and
    that carry a readable timestamp (explicit field or filename stamp)
    are ever candidates; everything else lands in ``ignored`` untouched.
    The newest ``max(keep, min_keep)`` backups survive the count rule,
    and the newest ``min_keep`` survive even the age rule, so pruning can
    never remove the last good backup unless ``min_keep=0`` is explicit.

    Returns ``{prune, keep, ignored}``; prune entries carry a ``reason``
    (``beyond_keep_count`` / ``older_than_max_age``) and are oldest-first.
    """
    for label, value in (("keep", keep), ("min_keep", min_keep)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{label} must be a non-negative integer")
    if max_age_days is not None and (
            not isinstance(max_age_days, (int, float))
            or isinstance(max_age_days, bool) or max_age_days <= 0):
        raise ValueError("max_age_days must be a positive number")
    moment = _now_utc(now)
    candidates: list[dict] = []
    ignored: list[dict] = []
    for raw in files or []:
        entry = _backup_entry(raw)
        if entry is None:
            continue
        lowered = entry["name"].casefold()
        if "backup" not in lowered or not lowered.endswith(".zip"):
            ignored.append({k: entry[k] for k in
                            ("path", "name", "size_bytes", "created_at")}
                           | {"reason": "not_a_backup"})
        elif entry["_stamp"] is None:
            ignored.append({k: entry[k] for k in
                            ("path", "name", "size_bytes", "created_at")}
                           | {"reason": "undated"})
        else:
            candidates.append(entry)
    candidates.sort(key=lambda e: (e["_stamp"], e["name"]), reverse=True)
    effective_keep = max(keep, min_keep)
    cutoff = moment - timedelta(days=float(max_age_days)) \
        if max_age_days is not None else None
    kept: list[dict] = []
    prune: list[dict] = []
    for index, entry in enumerate(candidates):
        public = {k: entry[k] for k in
                  ("path", "name", "size_bytes", "created_at")}
        if index >= effective_keep:
            prune.append(public | {"reason": "beyond_keep_count"})
        elif cutoff is not None and entry["_stamp"] < cutoff \
                and index >= min_keep:
            prune.append(public | {"reason": "older_than_max_age"})
        else:
            kept.append(public)
    prune.sort(key=lambda e: (e["created_at"], e["name"]))
    return {"prune": prune, "keep": kept, "ignored": ignored,
            "prune_count": len(prune), "keep_count": len(kept)}


def auto_backup_plan(
    files: Iterable[Any] = (),
    *,
    last_backup_at: Any = None,
    now: Any = None,
    interval_hours: float = 24,
    enabled: bool = True,
    keep: int = 7,
    max_age_days: float | None = None,
    min_keep: int = 1,
) -> dict:
    """One-call auto-backup decision for the UI/scheduler.

    ``last_backup_at`` defaults to the newest timestamp among ``files``.
    Returns the :func:`backup_due` fields plus ``filename`` (suggested
    name when due), ``prune``/``keep``/``ignored`` from
    :func:`backups_to_prune`.  Still pure: the caller creates the zip and
    deletes pruned files itself.
    """
    file_list = list(files or [])
    if last_backup_at is None:
        stamps = [entry["_stamp"] for entry in
                  (_backup_entry(raw) for raw in file_list)
                  if entry and entry["_stamp"] is not None
                  and "backup" in entry["name"].casefold()]
        last_backup_at = max(stamps) if stamps else None
    decision = backup_due(last_backup_at, now=now,
                          interval_hours=interval_hours, enabled=enabled)
    retention = backups_to_prune(file_list, keep=keep,
                                 max_age_days=max_age_days,
                                 min_keep=min_keep, now=now)
    return {
        **decision,
        "filename": backup_filename(_now_utc(now)) if decision["due"] else "",
        "prune": retention["prune"],
        "keep": retention["keep"],
        "ignored": retention["ignored"],
        "prune_count": retention["prune_count"],
        "keep_count": retention["keep_count"],
    }


# ---------------------------------------------------------------------------
# Library catalog export (CSV / JSON)
# ---------------------------------------------------------------------------

CATALOG_FIELDS = (
    "id", "title", "status", "source_type", "source_name", "source_url",
    "tags", "favorite", "collection", "created_at", "updated_at",
    "progress_percent", "pages", "verses_or_paragraphs", "failed",
    "unreadable", "quality_flagged", "images", "source_size_bytes",
    "downloads",
)


def _meta_lookup(library_meta: Any) -> dict[str, dict]:
    raw = library_meta.get("jobs") if isinstance(library_meta, Mapping) \
        and isinstance(library_meta.get("jobs"), Mapping) else library_meta
    lookup: dict[str, dict] = {}
    if isinstance(raw, Mapping):
        for job_id, record in raw.items():
            if isinstance(record, Mapping):
                lookup[str(job_id)] = _embedded_meta({"library": record})
    return lookup


def _download_names(job: Mapping) -> list[str]:
    names: list[str] = []
    downloads = job.get("downloads")
    if isinstance(downloads, Iterable) and not isinstance(downloads, (str, bytes)):
        for item in downloads:
            if isinstance(item, str) and item:
                names.append(item)
            elif isinstance(item, Mapping) and item.get("name"):
                names.append(str(item["name"]))
    return names


def catalog_rows(jobs: Any, *, library_meta: Any = None) -> list[dict]:
    """Flat catalog rows for every job, sorted by title then id.

    ``library_meta`` (``{job_id: record}`` or ``{"jobs": {...}}``) wins
    over metadata embedded in the job dicts.  Missing figures are
    ``None``/``""`` rather than invented zeroes, except counts the report
    actually states.
    """
    lookup = _meta_lookup(library_meta)
    rows: list[dict] = []
    for job in _job_list(jobs):
        job_id = _job_id(job)
        meta = lookup.get(job_id) or _embedded_meta(job)
        report = _report(job)
        progress = _number(job.get("progress_percent", job.get("progress")))
        verses = _first_number(
            [report, job],
            ("verses_found", "paragraphs_found", "verse_count",
             "paragraph_count", "verses", "paragraphs"))
        rows.append({
            "id": job_id,
            "title": _job_title(job),
            "status": _job_status(job),
            "source_type": _job_source_type(job),
            "source_name": _job_filename(job),
            "source_url": str(job.get("source_url") or job.get("url") or ""),
            "tags": list(meta["tags"]),
            "favorite": bool(meta["favorite"]),
            "collection": meta["collection"],
            "created_at": str(job.get("created_at") or ""),
            "updated_at": str(job.get("updated_at") or ""),
            "progress_percent": round(max(0.0, min(100.0, progress)), 1)
            if progress is not None else None,
            "pages": _job_pages(job),
            "verses_or_paragraphs": int(verses) if verses is not None else None,
            "failed": int(_first_number(
                [report, job], ("failed_verses", "failed_count")) or 0)
            if _first_number([report, job],
                             ("failed_verses", "failed_count")) is not None
            else None,
            "unreadable": int(_first_number(
                [report, job], ("unreadable_verses", "unreadable_count")) or 0)
            if _first_number([report, job],
                             ("unreadable_verses", "unreadable_count"))
            is not None else None,
            "quality_flagged": int(_first_number(
                [report, job],
                ("quality_flagged_verses", "quality_flagged")) or 0)
            if _first_number([report, job],
                             ("quality_flagged_verses", "quality_flagged"))
            is not None else None,
            "images": _job_image_count(job),
            "source_size_bytes": _job_source_size(job),
            "downloads": _download_names(job),
        })
    rows.sort(key=lambda r: (r["title"].casefold(), r["id"]))
    return rows


def export_library_catalog_json(
    jobs: Any,
    *,
    library_meta: Any = None,
    generated_at: Any = None,
    indent: int = 2,
) -> str:
    """Catalog as a JSON string: ``{format, version, generated_at, count,
    books}`` with rows from :func:`catalog_rows`."""
    rows = catalog_rows(jobs, library_meta=library_meta)
    payload = {
        "format": "telugu-book-library-catalog",
        "version": 1,
        "generated_at": _iso(_now_utc(generated_at)),
        "count": len(rows),
        "books": rows,
    }
    return json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        text = "; ".join(str(item) for item in value)
    else:
        text = str(value)
    # Neutralise spreadsheet formula injection from book titles/tags.
    if text[:1] in ("=", "+", "-", "@", "\t", "\r"):
        text = "'" + text
    return text


def export_library_catalog_csv(jobs: Any, *, library_meta: Any = None) -> str:
    """Catalog as CSV text (header + one row per book, ``\\n`` endings).

    Tags/downloads are ``; ``-joined, booleans are ``true``/``false`` and
    cells that could be read as spreadsheet formulas are apostrophe-escaped.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CATALOG_FIELDS)
    for row in catalog_rows(jobs, library_meta=library_meta):
        writer.writerow([_csv_cell(row[field]) for field in CATALOG_FIELDS])
    return buffer.getvalue()
