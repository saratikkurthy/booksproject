"""Family roles and access codes: viewer < editor < admin (localhost).

Compatible with the existing single-code scheme in web.py:

* codes look the same -- 12 characters from the no-look-alikes alphabet,
  grouped ``XXXX-XXXX-XXXX`` -- and are compared the same way
  (non-alphanumerics stripped, upper-cased), so a code typed without
  dashes or in lower case still works;
* localhost/loopback is admin and needs no code, exactly as web.py's
  ``authorized()`` bypasses the code for loopback today;
* the legacy ``access-code.json`` (``{"code": "<plaintext>"}``) in the
  data dir is migrated to the *editor* role on first use, because that
  code currently grants full control. The plaintext legacy file is
  deleted after migration (pass ``remove_legacy=False`` to keep it, or
  ``migrate_legacy=False`` to not migrate at all) -- so only construct
  a RoleStore once the coordinator actually authenticates through it,
  otherwise the old web.py would mint a fresh code.

Unlike web.py, codes are never stored in plaintext: ``role-codes.json``
holds a per-code random salt and ``sha256(salt + normalised_code)``,
written atomically with 0600 permissions. Verification recomputes the
hash for every stored role and compares with ``hmac.compare_digest``
without early exit. A code already used by another role is rejected,
so a code always maps to exactly one role.

There is deliberately no admin *code*: admin is the person at the Mac
(loopback). ``set_code("admin", ...)`` raises; use ``resolve_role()``.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

VIEWER = "viewer"
EDITOR = "editor"
ADMIN = "admin"
ROLES = (VIEWER, EDITOR, ADMIN)
CODE_ROLES = (VIEWER, EDITOR)  # roles that authenticate with a code
ROLE_RANK = {VIEWER: 1, EDITOR: 2, ADMIN: 3}

ROLES_FILENAME = "role-codes.json"
LEGACY_FILENAME = "access-code.json"  # web.py's single-code file
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # as in web.py

_VIEWER_ACTIONS = frozenset({
    "view", "download", "chat", "search", "notes-read",
})
_EDITOR_ACTIONS = _VIEWER_ACTIONS | frozenset({
    "create", "upload", "start", "resume", "stop", "delete",
    "regenerate", "edit", "settings", "queue", "notes-write", "download-history",
})
_ADMIN_ACTIONS = _EDITOR_ACTIONS | frozenset({
    "manage-codes", "install-tools"})
PERMISSIONS = {VIEWER: _VIEWER_ACTIONS, EDITOR: _EDITOR_ACTIONS,
               ADMIN: _ADMIN_ACTIONS}

_ACTION_ALIASES = {
    "notes_read": "notes-read", "read-notes": "notes-read",
    "read_notes": "notes-read", "notes": "notes-read",
    "notes_write": "notes-write", "write-notes": "notes-write",
    "manage_codes": "manage-codes", "codes": "manage-codes",
    "access-codes": "manage-codes", "access_codes": "manage-codes",
    "install_tools": "install-tools",
    "install-youtube-tools": "install-tools",
    "reorder": "queue", "cancel": "queue", "enqueue": "queue",
    "regenerate-images": "regenerate", "regenerate-bhavam": "regenerate",
}


def normalize_code(code: str) -> str:
    """Same normalisation as web.py's check_code()."""
    return re.sub(r"[^A-Za-z0-9]", "", code or "").upper()


def generate_code() -> str:
    """A new 12-character code grouped 4-4-4, as web.py generates."""
    return "-".join("".join(secrets.choice(_CODE_ALPHABET)
                            for _ in range(4)) for _ in range(3))


def can(role: str | None, action: str) -> bool:
    """May ``role`` perform ``action``? Unknown role/action -> False.

    Viewer: view, download, chat, search, notes-read.
    Editor: viewer + create/upload/start/resume/stop/delete/regenerate/
    edit/settings/queue/notes-write. Admin (localhost only): editor +
    manage-codes/install-tools. Remote editor/viewer codes can never
    install tools.
    """
    action = _ACTION_ALIASES.get((action or "").strip().lower(),
                                 (action or "").strip().lower())
    return action in PERMISSIONS.get(role or "", frozenset())


def actions_for(role: str | None) -> list[str]:
    return sorted(PERMISSIONS.get(role or "", ()))


def _hash(salt_hex: str, code: str) -> str:
    return hashlib.sha256(
        bytes.fromhex(salt_hex) + normalize_code(code).encode()).hexdigest()


class RoleStore:
    """Hashed viewer/editor codes in ``<data_dir>/role-codes.json``.

    ``path`` may be the data directory or the JSON file itself. Every
    operation reloads from disk, so restarts and second instances agree.
    """

    def __init__(self, path: Union[str, Path], *, migrate_legacy: bool = True,
                 remove_legacy: bool = True):
        path = Path(path)
        self.path = path if path.suffix == ".json" else path / ROLES_FILENAME
        self._lock = threading.RLock()
        if migrate_legacy:
            self._migrate_legacy(remove=remove_legacy)

    # -- persistence ------------------------------------------------------
    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        codes = data.get("codes") if isinstance(data, dict) else None
        out = {}
        for role, record in (codes or {}).items():
            if role in CODE_ROLES and isinstance(record, dict) \
                    and record.get("salt") and record.get("hash"):
                out[role] = {"salt": str(record["salt"]),
                             "hash": str(record["hash"]),
                             "created_at": record.get("created_at") or ""}
        return out

    def _save(self, codes: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"version": 1, "codes": codes},
                                  ensure_ascii=False, indent=2),
                       encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.path)

    def _migrate_legacy(self, *, remove: bool) -> bool:
        """Adopt web.py's single plaintext code as the editor code."""
        legacy = self.path.parent / LEGACY_FILENAME
        if legacy == self.path:
            return False
        with self._lock:
            if EDITOR in self._load():
                return False
            try:
                code = json.loads(legacy.read_text(
                    encoding="utf-8")).get("code", "")
            except (OSError, json.JSONDecodeError, AttributeError):
                return False
            if not isinstance(code, str) or len(normalize_code(code)) < 8:
                return False
            self._set_code_locked(EDITOR, code)
            if remove:
                try:
                    legacy.unlink()
                except OSError:
                    pass
            return True

    # -- code management (admin only at the UI layer; see can()) ----------
    def _set_code_locked(self, role: str, code: str) -> str:
        codes = self._load()
        for other, record in codes.items():
            if other != role and hmac.compare_digest(
                    _hash(record["salt"], code), record["hash"]):
                raise ValueError(
                    f"That code is already the {other} code; "
                    "each role needs its own code")
        salt = secrets.token_hex(16)
        codes[role] = {
            "salt": salt, "hash": _hash(salt, code),
            "created_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds")}
        self._save(codes)
        return code

    def set_code(self, role: str, code: str | None = None) -> str:
        """Set ``role``'s code (generated if not given); return plaintext.

        The plaintext is returned once for display and never stored.
        Raises ValueError for admin/unknown roles, codes under 8
        normalised characters, or a code another role already uses.
        """
        if role == ADMIN:
            raise ValueError(
                "Admin is localhost-only and has no access code")
        if role not in CODE_ROLES:
            raise ValueError(f"Unknown role {role!r}")
        code = code or generate_code()
        if len(normalize_code(code)) < 8:
            raise ValueError("Access code must be at least 8 characters")
        with self._lock:
            return self._set_code_locked(role, code)

    def regenerate_code(self, role: str) -> str:
        """Replace ``role``'s code with a fresh one; return plaintext."""
        return self.set_code(role)

    def clear_code(self, role: str) -> bool:
        """Remove ``role``'s code (that role can no longer log in)."""
        with self._lock:
            codes = self._load()
            if role not in codes:
                return False
            del codes[role]
            self._save(codes)
            return True

    def has_code(self, role: str) -> bool:
        return role in self._load()

    def roles_with_codes(self) -> list[str]:
        return [r for r in CODE_ROLES if r in self._load()]

    def code_fingerprint(self, role: str) -> str:
        """Short non-secret id of the current code, '' if none.

        Embed in a login cookie so regenerating a code invalidates
        cookies issued under the old one (web.py does this by deriving
        its cookie token from the plaintext code, which hashed storage
        makes impossible).
        """
        record = self._load().get(role)
        return record["hash"][:16] if record else ""

    # -- verification -------------------------------------------------------
    def verify_code(self, code: str) -> str | None:
        """Role for ``code`` (viewer/editor), or None. Constant-time."""
        if len(normalize_code(code)) < 8:
            return None
        codes = self._load()
        matched = None
        for role in CODE_ROLES:  # no early exit: check every stored code
            record = codes.get(role)
            if record and hmac.compare_digest(
                    _hash(record["salt"], code), record["hash"]):
                matched = role
        return matched

    def resolve_role(self, client_ip: str | None,
                     code: str | None = None) -> str | None:
        """Loopback -> admin (no code, as today); else verify the code."""
        try:
            if client_ip and ipaddress.ip_address(client_ip).is_loopback:
                return ADMIN
        except ValueError:
            pass
        return self.verify_code(code or "")
