"""Editorial helpers: version snapshots, workflow, proof annotations.

Pure standard library and side-effect free, like ``book_design.py``:
every function takes plain dicts/lists/strings (what the web layer
already has for a job's book fields / design / metadata) and returns
new JSON-serialisable dicts/lists/strings.  Nothing here touches disk,
jobs or models; the web layer persists what these return.  Inputs are
never mutated.

Three groups:

* **Snapshots** -- :func:`make_snapshot` wraps any JSON-able ``data``
  (book fields, design dict, metadata, or all three nested) with a
  label, actor, timestamp and a content hash; :func:`diff_snapshots`
  lists changed paths with old/new values; :func:`restore_snapshot`
  hands back a deep copy of the snapshotted data (verifying the hash,
  so a tampered/corrupt snapshot is refused rather than restored).
* **Workflow** -- statuses ``draft -> review -> approved ->
  published`` (with send-back edges, and ``published -> draft`` to
  start a new edition).  A workflow is a plain dict
  ``{status, assignee, comments, history}`` built by
  :func:`new_workflow` and advanced by :func:`transition`,
  :func:`assign`, :func:`add_comment` / :func:`resolve_comment`;
  :func:`workflow_summary` aggregates one workflow or a list of them.
* **Proof annotations** -- :func:`export_annotations` /
  :func:`import_annotations` round-trip annotation dicts as JSON or
  CSV text, and :func:`change_list` renders the diff since the last
  build (``old=None`` means "no previous build": everything added),
  optionally ignoring volatile paths such as a build timestamp.

Timestamps are ISO-8601 UTC strings.  Every function that stamps one
accepts ``now=`` (an ISO string or ``datetime``) so callers/tests can
be deterministic; ids likewise accept an explicit override.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import uuid
from datetime import datetime, timezone

__all__ = [
    "ANNOTATION_FIELDS",
    "ANNOTATION_STATUSES",
    "DRAFT",
    "REVIEW",
    "APPROVED",
    "PUBLISHED",
    "STATUSES",
    "TRANSITIONS",
    "add_comment",
    "allowed_transitions",
    "assign",
    "can_transition",
    "change_list",
    "change_summary",
    "diff_snapshots",
    "export_annotations",
    "import_annotations",
    "make_snapshot",
    "new_workflow",
    "normalize_status",
    "reopen_comment",
    "resolve_comment",
    "restore_snapshot",
    "transition",
    "unassign",
    "validate_transition",
    "workflow_summary",
]

# ---------------------------------------------------------------------------
# Shared validation / normalisation
# ---------------------------------------------------------------------------

_MAX_LABEL_CHARS = 200
_MAX_TEXT_CHARS = 10000


def _clean(value, field, *, required=False, max_chars=_MAX_LABEL_CHARS):
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    value = value.strip()
    if required and not value:
        raise ValueError(f"{field} must not be empty")
    if len(value) > max_chars:
        raise ValueError(f"{field} is too long (max {max_chars} characters)")
    return value


def _now_iso(now=None):
    if now is None:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    if isinstance(now, datetime):
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc).isoformat(timespec="seconds")
    return _clean(now, "now", required=True)


def _new_id(prefix, explicit=None):
    if explicit is not None:
        return _clean(explicit, "id", required=True)
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _jsonable(value, path="$", _seen=None):
    """Deep-copy ``value`` as strict JSON data, or raise ``ValueError``.

    Tuples become lists; dict keys must be strings; floats must be
    finite; anything else (sets, objects, bytes, cycles) is rejected
    with the offending path, so a snapshot can never hold data that
    would fail later when the web layer writes it as JSON.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} is not a finite number")
        return value
    if isinstance(value, (list, tuple)):
        _seen = _seen if _seen is not None else set()
        if id(value) in _seen:
            raise ValueError(f"{path} contains a cycle")
        _seen.add(id(value))
        try:
            return [_jsonable(v, f"{path}[{i}]", _seen)
                    for i, v in enumerate(value)]
        finally:
            _seen.discard(id(value))
    if isinstance(value, dict):
        _seen = _seen if _seen is not None else set()
        if id(value) in _seen:
            raise ValueError(f"{path} contains a cycle")
        _seen.add(id(value))
        try:
            out = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError(f"{path} has a non-string key {key!r}")
                out[key] = _jsonable(item, _child_path(path, key), _seen)
            return out
        finally:
            _seen.discard(id(value))
    raise ValueError(
        f"{path} is not JSON-able ({type(value).__name__})")


def _child_path(path, key):
    """``metadata.title`` for plain keys, ``a["odd.key"]`` otherwise."""
    if key.isidentifier():
        return key if path == "$" else f"{path}.{key}"
    quoted = json.dumps(key, ensure_ascii=False)
    return f"[{quoted}]" if path == "$" else f"{path}[{quoted}]"


def _content_hash(data):
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Version snapshots / diff / restore
# ---------------------------------------------------------------------------

def make_snapshot(label, data, actor="", *, now=None, snapshot_id=None):
    """Wrap JSON-able ``data`` as a labelled version snapshot.

    ``data`` is typically ``{"fields": ..., "design": ...,
    "metadata": ...}`` but any JSON-able value works.  The returned
    dict is ``{id, label, actor, created_at, content_hash, data}``
    with ``data`` deep-copied (tuples normalised to lists), so later
    edits to the caller's dict cannot rewrite history.
    """
    normalised = _jsonable(data)
    return {
        "id": _new_id("snap", snapshot_id),
        "label": _clean(label, "label", required=True),
        "actor": _clean(actor, "actor"),
        "created_at": _now_iso(now),
        "content_hash": _content_hash(normalised),
        "data": normalised,
    }


def _snapshot_data(value, field):
    """Data of a snapshot dict, or ``value`` itself if it is raw data.

    A dict counts as a snapshot only when it carries both ``data`` and
    ``content_hash`` (as :func:`make_snapshot` produces), so a book
    dict that merely has a ``data`` field is diffed as raw data.
    """
    if isinstance(value, dict) and "data" in value \
            and "content_hash" in value:
        return value["data"]
    if value is None and field == "old":
        return None
    return value


def _values_equal(old, new):
    # bool is an int subclass: True -> 1 is a real change.  1 -> 1.0
    # is not (same JSON number for editorial purposes).
    if isinstance(old, bool) or isinstance(new, bool):
        return type(old) is type(new) and old == new
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return old == new
    return type(old) is type(new) and old == new


def _diff(old, new, path, out):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in old:
            child = _child_path(path, key)
            if key not in new:
                out.append(_change(child, "removed", old[key], None,
                                   old_present=True, new_present=False))
            else:
                _diff(old[key], new[key], child, out)
        for key in new:
            if key not in old:
                out.append(_change(_child_path(path, key), "added",
                                   None, new[key],
                                   old_present=False, new_present=True))
    elif isinstance(old, list) and isinstance(new, list):
        for i in range(max(len(old), len(new))):
            child = f"{path}[{i}]" if path != "$" else f"[{i}]"
            if i >= len(old):
                out.append(_change(child, "added", None, new[i],
                                   old_present=False, new_present=True))
            elif i >= len(new):
                out.append(_change(child, "removed", old[i], None,
                                   old_present=True, new_present=False))
            else:
                _diff(old[i], new[i], child, out)
    elif not _values_equal(old, new):
        out.append(_change(path, "changed", old, new,
                           old_present=True, new_present=True))


def _change(path, change, old, new, *, old_present, new_present):
    # old_present/new_present disambiguate "absent" from a real None.
    return {
        "path": path,
        "change": change,
        "old": copy.deepcopy(old),
        "new": copy.deepcopy(new),
        "old_present": old_present,
        "new_present": new_present,
    }


def diff_snapshots(a, b):
    """Changed paths between two snapshots (or raw data dicts).

    Returns a list of ``{path, change, old, new, old_present,
    new_present}`` where ``change`` is ``"added"``, ``"removed"`` or
    ``"changed"``.  Dicts and lists are recursed into (paths like
    ``verses[0].tatparyam``); a type change is one ``changed`` entry
    at that path.  Identical data returns ``[]``.
    """
    old = _jsonable(_snapshot_data(a, "a"))
    new = _jsonable(_snapshot_data(b, "b"))
    out = []
    _diff(old, new, "$", out)
    return out


def restore_snapshot(snapshot, *, verify=True):
    """Deep copy of a snapshot's data, ready to become the live book.

    With ``verify`` (default) the stored ``content_hash`` must match
    the data, so a corrupted or hand-edited snapshot raises
    ``ValueError`` instead of silently restoring wrong content.
    """
    if not isinstance(snapshot, dict) or "data" not in snapshot:
        raise ValueError("snapshot must be a dict with a 'data' field")
    data = _jsonable(snapshot["data"])
    if verify and "content_hash" in snapshot:
        if _content_hash(data) != snapshot["content_hash"]:
            raise ValueError(
                "snapshot content_hash does not match its data; "
                "refusing to restore (pass verify=False to override)")
    return data


# ---------------------------------------------------------------------------
# Editorial workflow: draft -> review -> approved -> published
# ---------------------------------------------------------------------------

DRAFT = "draft"
REVIEW = "review"
APPROVED = "approved"
PUBLISHED = "published"
STATUSES = (DRAFT, REVIEW, APPROVED, PUBLISHED)

TRANSITIONS = {
    DRAFT: (REVIEW,),
    REVIEW: (DRAFT, APPROVED),
    APPROVED: (REVIEW, PUBLISHED),
    PUBLISHED: (DRAFT,),  # reopen as a new edition
}

_STATUS_ALIASES = {
    "in_review": REVIEW,
    "inreview": REVIEW,
    "pending_review": REVIEW,
    "approve": APPROVED,
    "publish": PUBLISHED,
    "unpublished": DRAFT,
}


def normalize_status(status):
    """Canonical status for ``status`` (case/space/hyphen tolerant)."""
    if not isinstance(status, str):
        raise ValueError(f"status must be a string, got {status!r}")
    key = status.strip().lower().replace("-", "_").replace(" ", "_")
    key = _STATUS_ALIASES.get(key, key)
    if key not in STATUSES:
        raise ValueError(
            f"unknown status {status!r}; expected one of {STATUSES}")
    return key


def allowed_transitions(status):
    """Statuses reachable from ``status`` in one step (a list)."""
    return list(TRANSITIONS[normalize_status(status)])


def can_transition(current, target):
    """True when ``current -> target`` is an allowed transition."""
    try:
        return normalize_status(target) in \
            TRANSITIONS[normalize_status(current)]
    except ValueError:
        return False


def validate_transition(current, target):
    """Return True for an allowed transition, else raise ValueError.

    Same-status is not a transition (``draft -> draft`` raises), so a
    no-op save cannot masquerade as a workflow step.
    """
    current = normalize_status(current)
    target = normalize_status(target)
    if target not in TRANSITIONS[current]:
        raise ValueError(
            f"cannot move {current} -> {target}; "
            f"allowed from {current}: {list(TRANSITIONS[current])}")
    return True


def _workflow(value):
    """Validated deep copy of a workflow dict (missing fields filled)."""
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("workflow must be a dict (see new_workflow)")
    comments = value.get("comments") or []
    history = value.get("history") or []
    if not isinstance(comments, list) or not isinstance(history, list):
        raise ValueError("workflow comments/history must be lists")
    return {
        "status": normalize_status(value.get("status") or DRAFT),
        "assignee": _clean(value.get("assignee") or "", "assignee"),
        "comments": copy.deepcopy(comments),
        "history": copy.deepcopy(history),
    }


def new_workflow(status=DRAFT, assignee="", *, actor="", now=None):
    """A fresh workflow dict, optionally already assigned."""
    workflow = _workflow({"status": status, "assignee": assignee})
    if workflow["assignee"]:
        workflow["history"].append({
            "kind": "assignment", "from": "", "to": workflow["assignee"],
            "actor": _clean(actor, "actor"), "at": _now_iso(now),
            "note": "",
        })
    return workflow


def transition(workflow, target, *, actor="", note="", now=None,
               block_on_open_comments=False):
    """New workflow moved to ``target`` (input is not mutated).

    Appends a ``{kind: "transition", from, to, actor, at, note}``
    history entry.  With ``block_on_open_comments=True``, moving to
    approved/published while comments are still open raises.
    """
    workflow = _workflow(workflow)
    target = normalize_status(target)
    validate_transition(workflow["status"], target)
    if block_on_open_comments and target in (APPROVED, PUBLISHED):
        open_count = sum(1 for c in workflow["comments"]
                         if isinstance(c, dict)
                         and c.get("status") != "resolved")
        if open_count:
            raise ValueError(
                f"cannot move to {target} with {open_count} "
                f"open comment(s)")
    workflow["history"].append({
        "kind": "transition", "from": workflow["status"], "to": target,
        "actor": _clean(actor, "actor"), "at": _now_iso(now),
        "note": _clean(note, "note", max_chars=_MAX_TEXT_CHARS),
    })
    workflow["status"] = target
    return workflow


def assign(workflow, assignee, *, actor="", now=None):
    """New workflow assigned to ``assignee`` (history recorded)."""
    workflow = _workflow(workflow)
    assignee = _clean(assignee, "assignee", required=True)
    workflow["history"].append({
        "kind": "assignment", "from": workflow["assignee"],
        "to": assignee, "actor": _clean(actor, "actor"),
        "at": _now_iso(now), "note": "",
    })
    workflow["assignee"] = assignee
    return workflow


def unassign(workflow, *, actor="", now=None):
    """New workflow with no assignee (history recorded)."""
    workflow = _workflow(workflow)
    workflow["history"].append({
        "kind": "assignment", "from": workflow["assignee"], "to": "",
        "actor": _clean(actor, "actor"), "at": _now_iso(now),
        "note": "",
    })
    workflow["assignee"] = ""
    return workflow


# --- comments ---------------------------------------------------------------

def _comments_of(container):
    """(comments list copy, rebuild fn) for a workflow dict or a list."""
    if isinstance(container, list):
        return copy.deepcopy(container), lambda comments: comments
    workflow = _workflow(container)

    def rebuild(comments):
        workflow["comments"] = comments
        return workflow

    return workflow["comments"], rebuild


def add_comment(container, author, text, *, target="", now=None,
                comment_id=None):
    """New workflow (or comment list) with an open comment appended.

    ``container`` may be a workflow dict or a bare list of comments;
    the return type matches.  ``target`` optionally names what the
    comment is about (a verse id or field path like
    ``verses[0].tatparyam``).
    """
    comments, rebuild = _comments_of(container)
    comments.append({
        "id": _new_id("comment", comment_id),
        "author": _clean(author, "author"),
        "text": _clean(text, "text", required=True,
                       max_chars=_MAX_TEXT_CHARS),
        "target": _clean(target, "target"),
        "status": "open",
        "created_at": _now_iso(now),
        "resolved_by": "",
        "resolved_at": "",
        "resolution": "",
    })
    return rebuild(comments)


def _find_comment(comments, comment_id):
    for comment in comments:
        if isinstance(comment, dict) and comment.get("id") == comment_id:
            return comment
    raise ValueError(f"no comment with id {comment_id!r}")


def resolve_comment(container, comment_id, *, resolved_by="",
                    resolution="", now=None):
    """New workflow (or comment list) with ``comment_id`` resolved.

    Resolving an already-resolved comment is a no-op (safe to retry
    from the UI); an unknown id raises ``ValueError``.
    """
    comments, rebuild = _comments_of(container)
    comment = _find_comment(comments, comment_id)
    if comment.get("status") != "resolved":
        comment["status"] = "resolved"
        comment["resolved_by"] = _clean(resolved_by, "resolved_by")
        comment["resolved_at"] = _now_iso(now)
        comment["resolution"] = _clean(
            resolution, "resolution", max_chars=_MAX_TEXT_CHARS)
    return rebuild(comments)


def reopen_comment(container, comment_id):
    """New workflow (or comment list) with ``comment_id`` open again."""
    comments, rebuild = _comments_of(container)
    comment = _find_comment(comments, comment_id)
    comment.update(status="open", resolved_by="", resolved_at="",
                   resolution="")
    return rebuild(comments)


def _comment_counts(comments):
    total = len([c for c in comments if isinstance(c, dict)])
    resolved = sum(1 for c in comments if isinstance(c, dict)
                   and c.get("status") == "resolved")
    return total, total - resolved, resolved


def workflow_summary(value):
    """Summary of one workflow dict, or aggregates for a list of them.

    List items may be workflow dicts, dicts with a nested
    ``"workflow"`` dict, or bare status strings.  A single workflow
    returns its status/assignee, comment counts, history length and
    allowed next statuses; a list returns per-status and
    per-assignee counts (``"unassigned"`` for none) plus totals.
    """
    if isinstance(value, (dict, str)) or value is None:
        workflow = _workflow(
            {"status": value} if isinstance(value, str) else value)
        total, open_count, resolved = _comment_counts(
            workflow["comments"])
        return {
            "status": workflow["status"],
            "assignee": workflow["assignee"],
            "allowed_transitions": allowed_transitions(workflow["status"]),
            "comments": {"total": total, "open": open_count,
                         "resolved": resolved},
            "open_comments": open_count,
            "resolved_comments": resolved,
            "history_count": len(workflow["history"]),
            "is_published": workflow["status"] == PUBLISHED,
        }
    if not isinstance(value, list):
        raise ValueError("workflow_summary expects a workflow or a list")
    by_status = {status: 0 for status in STATUSES}
    by_assignee = {}
    open_total = resolved_total = 0
    for item in value:
        if isinstance(item, dict) and isinstance(item.get("workflow"), dict):
            item = item["workflow"]
        summary = workflow_summary(item)
        by_status[summary["status"]] += 1
        assignee = summary["assignee"] or "unassigned"
        by_assignee[assignee] = by_assignee.get(assignee, 0) + 1
        open_total += summary["open_comments"]
        resolved_total += summary["resolved_comments"]
    return {
        "total": len(value),
        "by_status": by_status,
        "by_assignee": by_assignee,
        "comments": {"total": open_total + resolved_total,
                     "open": open_total, "resolved": resolved_total},
        "open_comments": open_total,
        "resolved_comments": resolved_total,
        "published": by_status[PUBLISHED],
    }


# ---------------------------------------------------------------------------
# Proof annotations: import / export JSON + CSV, change list
# ---------------------------------------------------------------------------

ANNOTATION_FIELDS = ("id", "target", "field", "author", "text",
                     "status", "created_at", "resolved_by",
                     "resolved_at")
ANNOTATION_STATUSES = ("open", "resolved")

_ANNOTATION_ALIASES = {
    "comment": "text", "note": "text", "body": "text",
    "path": "target", "verse_id": "target", "location": "target",
    "by": "author", "created": "created_at",
}
_ANNOTATION_STATUS_ALIASES = {
    "open": "open", "pending": "open", "unresolved": "open",
    "resolved": "resolved", "closed": "resolved", "done": "resolved",
}


def _normalize_annotation(raw, index):
    if not isinstance(raw, dict):
        raise ValueError(f"annotation {index} must be a dict")
    item = {}
    extras = {}
    for key, value in raw.items():
        canonical = _ANNOTATION_ALIASES.get(key, key)
        if canonical in ANNOTATION_FIELDS:
            item.setdefault(canonical, value)
        else:
            extras[key] = _jsonable(value, f"annotation {index}.{key}")
    status = str(item.get("status") or "open").strip().lower()
    if status not in _ANNOTATION_STATUS_ALIASES:
        raise ValueError(
            f"annotation {index} has unknown status {status!r}; "
            f"expected one of {ANNOTATION_STATUSES}")
    annotation = {
        "id": _clean(str(item.get("id") or ""), "id")
        or f"ann-{index + 1}",
        "target": _clean(str(item.get("target") or ""), "target"),
        "field": _clean(str(item.get("field") or ""), "field"),
        "author": _clean(str(item.get("author") or ""), "author"),
        "text": _clean(str(item.get("text") or ""), "text",
                       required=True, max_chars=_MAX_TEXT_CHARS),
        "status": _ANNOTATION_STATUS_ALIASES[status],
        "created_at": _clean(str(item.get("created_at") or ""),
                             "created_at"),
        "resolved_by": _clean(str(item.get("resolved_by") or ""),
                              "resolved_by"),
        "resolved_at": _clean(str(item.get("resolved_at") or ""),
                              "resolved_at"),
    }
    annotation.update(extras)
    return annotation


def _normalize_annotations(annotations):
    if annotations is None:
        return []
    if isinstance(annotations, dict):
        annotations = annotations.get("annotations")
    if not isinstance(annotations, list):
        raise ValueError("annotations must be a list of dicts")
    out = [_normalize_annotation(raw, i)
           for i, raw in enumerate(annotations)]
    seen = set()
    for annotation in out:
        if annotation["id"] in seen:
            raise ValueError(
                f"duplicate annotation id {annotation['id']!r}")
        seen.add(annotation["id"])
    return out


def export_annotations(annotations, format="json"):
    """Annotations as JSON or CSV text (``format``: "json"/"csv").

    JSON is an envelope ``{"version": 1, "annotations": [...]}``;
    CSV has the :data:`ANNOTATION_FIELDS` header.  Extra fields on an
    annotation are kept in JSON; CSV carries the standard fields
    only.  Missing ids are filled in (``ann-1``, ...) so the export
    can be re-imported and matched up.
    """
    normalised = _normalize_annotations(annotations)
    fmt = str(format or "json").strip().lower()
    if fmt == "json":
        return json.dumps({"version": 1, "annotations": normalised},
                          ensure_ascii=False, indent=2) + "\n"
    if fmt == "csv":
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=ANNOTATION_FIELDS,
                                extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(normalised)
        return buffer.getvalue()
    raise ValueError(f"unknown annotation format {format!r}; "
                     f"expected 'json' or 'csv'")


def import_annotations(text, format=None):
    """Parse annotations from JSON/CSV text (or an already-parsed value).

    ``format`` is auto-detected when omitted (leading ``{``/``[``
    means JSON).  JSON may be the export envelope or a bare list.
    Field aliases (``comment``/``note`` -> ``text``, ``path``/
    ``verse_id`` -> ``target``, ``by`` -> ``author``) and status
    aliases (``closed`` -> ``resolved``, ``pending`` -> ``open``) are
    accepted; duplicate ids and empty text raise ``ValueError``.
    """
    if isinstance(text, (list, dict)):
        return _normalize_annotations(text)
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig")
    if not isinstance(text, str):
        raise ValueError("annotations input must be text, bytes, "
                         "a list or a dict")
    text = text.strip().lstrip("\ufeff")
    if not text:
        return []
    fmt = str(format).strip().lower() if format else (
        "json" if text[0] in "{[" else "csv")
    if fmt == "json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid annotations JSON: {exc}") from exc
        return _normalize_annotations(parsed)
    if fmt == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            return []
        rows = [{k: v for k, v in row.items() if k}
                for row in reader
                if any((v or "").strip() for v in row.values() if v)]
        return _normalize_annotations(rows)
    raise ValueError(f"unknown annotation format {format!r}; "
                     f"expected 'json' or 'csv'")


def _short(value, limit=80):
    text = value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, sort_keys=True)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def change_list(old, new, *, ignore=()):
    """Human-readable changes since the last build.

    ``old``/``new`` are snapshots or raw data; ``old=None`` means no
    previous build, so every top-level entry is reported as added.
    ``ignore`` is an iterable of path prefixes to skip (e.g.
    ``("metadata.built_at",)`` for volatile build stamps).  Each
    entry is a :func:`diff_snapshots` entry plus a one-line
    ``summary`` like ``metadata.title: 'Old' -> 'New'``.
    """
    if old is None:
        new_data = _jsonable(_snapshot_data(new, "new"))
        if isinstance(new_data, dict):
            changes = [_change(_child_path("$", k), "added", None, v,
                               old_present=False, new_present=True)
                       for k, v in new_data.items()]
        else:
            changes = [_change("$", "added", None, new_data,
                               old_present=False, new_present=True)]
    else:
        changes = diff_snapshots(old, new)
    ignored = tuple(ignore or ())
    out = []
    for change in changes:
        path = change["path"]
        if any(path == prefix or path.startswith(prefix + ".")
               or path.startswith(prefix + "[") for prefix in ignored):
            continue
        if change["change"] == "added":
            summary = f"{path}: added {_short(change['new'])!r}"
        elif change["change"] == "removed":
            summary = f"{path}: removed {_short(change['old'])!r}"
        else:
            summary = (f"{path}: {_short(change['old'])!r} -> "
                       f"{_short(change['new'])!r}")
        out.append({**change, "summary": summary})
    return out


def change_summary(old, new, *, ignore=()):
    """Counts plus the :func:`change_list` (for a "since last build" card)."""
    changes = change_list(old, new, ignore=ignore)
    counts = {"added": 0, "removed": 0, "changed": 0}
    for change in changes:
        counts[change["change"]] += 1
    return {"changed": bool(changes), "counts": counts,
            "total": len(changes), "changes": changes}
