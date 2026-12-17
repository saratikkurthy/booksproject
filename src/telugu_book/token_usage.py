"""Persistent per-book local-LLM token accounting.

One ``token_usage.json`` lives in each book's checkpoint folder. Every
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
from pathlib import Path

from .checkpoint import atomic_write_json

TOKEN_USAGE_FILE = "token_usage.json"
CATEGORIES = ("translation", "chat")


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


def read_token_usage(checkpoint_dir: Path) -> dict:
    """Snapshot for the Web UI; never raises, never invents numbers."""
    path = Path(checkpoint_dir) / TOKEN_USAGE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return not_recorded_snapshot()
    if not isinstance(data, dict):
        return not_recorded_snapshot()
    return _normalise(data)


class TokenUsageTracker:
    """Thread-safe, atomic, cumulative token counter for one book."""

    def __init__(self, checkpoint_dir: Path, build: str = ""):
        self.path = Path(checkpoint_dir) / TOKEN_USAGE_FILE
        self._lock = threading.Lock()
        if self.path.exists():
            self._data = read_token_usage(checkpoint_dir)
            if not self._data["recorded"]:
                # Corrupt file: start fresh but admit history is partial
                # rather than pretending the book used zero tokens.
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
            self._save()

    def record(self, category: str, stage: str, model: str,
               prompt_tokens: int, output_tokens: int) -> None:
        if category not in CATEGORIES:
            category = "translation"
        prompt = max(0, int(prompt_tokens or 0))
        output = max(0, int(output_tokens or 0))
        with self._lock:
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
            return json.loads(json.dumps(self._data))

    def _save(self) -> None:
        try:
            atomic_write_json(self.path, self._data)
        except Exception:
            pass  # accounting must never break book processing


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
