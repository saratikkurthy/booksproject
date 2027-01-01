"""Local-only LLM client: Ollama or llama.cpp server on localhost.

No cloud APIs, no API keys. A non-local URL is refused in Config.validate()
and again here, so a typo can never send the book to a remote service.
Uses only the standard library.
"""
from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
import threading
import time
import uuid
import urllib.error
import urllib.request
from urllib.parse import urlparse

from .config import LOCAL_HOSTS


class LLMError(RuntimeError):
    pass


class LLMUnavailableError(LLMError):
    """Ollama itself failed (HTTP 5xx/network), not model content.

    Callers must stop the stage and preserve checkpoints instead of
    retrying every verse and marking hundreds of verses failed.
    """


class LLMRepeatLimitError(LLMError):
    """One request aborted for token repetition; Ollama is still up.

    Deliberately NOT an LLMUnavailableError: neighbouring pages/verses
    can succeed (Sarat's page 74 aborted while 75-77 completed), so
    callers retry that unit with safer settings or fall back for that
    unit only and continue the book. No Ollama restart is needed.
    """


def is_repeat_limit_detail(detail: str) -> bool:
    text = (detail or "").lower()
    return ("token repeat limit" in text or "repeat limit reached" in text
            or ("prediction aborted" in text and "repeat" in text))


def estimate_model_memory_gb(model: str) -> float | None:
    """Rough resident size from the model name, for the fit warning."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", model.lower())
    if not match:
        return None
    params = float(match.group(1))
    lower = model.lower()
    if "q4" in lower:
        bytes_per_param = 0.62
    elif "q5" in lower:
        bytes_per_param = 0.72
    elif "q8" in lower:
        bytes_per_param = 1.05
    elif "f16" in lower or "fp16" in lower:
        bytes_per_param = 2.0
    else:
        bytes_per_param = 0.62  # Ollama default tags are usually Q4_K_M
    return params * bytes_per_param + 2.0  # KV cache / runtime overhead


def system_memory_gb() -> float | None:
    try:
        if sys.platform.startswith("win"):
            import ctypes
            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = _Mem(); stat.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024 ** 3)
            return None
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
            return int(out.strip()) / (1024 ** 3)
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        return None
    return None


def parse_json_response(text: str):
    """Parse JSON from a local model, tolerating code fences / preamble."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = cleaned.find(opener), cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue
    decoder = json.JSONDecoder()
    # Salvage complete indexed triples from truncated JSON. These are
    # either pratipadartha entries {"w": [[token_number, "word",
    # "meaning"], ...]} or compact OCR token edits {"edits":
    # [[line_number, "original", "corrected"], ...]} -- the latter may
    # legitimately contain an empty string (delete line/token), so the
    # "edits" key decides the shape and empties are kept there.
    triples = []
    for match in re.finditer(r"\[\s*\d+\s*,", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if (isinstance(obj, list) and len(obj) == 3
                and isinstance(obj[0], int)
                and all(isinstance(x, str) for x in obj[1:])):
            triples.append(obj)
    if triples:
        if '"edits"' in cleaned:
            return {"edits": triples}
        triples = [t for t in triples if t[1].strip() and t[2].strip()]
        if triples:
            return {"w": triples}
    # Salvage complete compact pairs from truncated JSON. In a verse
    # correction reply these are token edits; otherwise legacy
    # pratipadartha pairs.
    pairs = []
    for match in re.finditer(r"\[\s*\"", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if (isinstance(obj, list) and len(obj) == 2
                and all(isinstance(x, str) and x.strip() for x in obj)):
            pairs.append(obj)
    if pairs:
        return {"edits": pairs} if '"edits"' in cleaned else {"w": pairs}
    # Salvage complete OCR line edits from truncated JSON:
    # {"edits": [[line_number, "corrected line"], ...]}
    edits = []
    for match in re.finditer(r"\[\s*\d+\s*,", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if (isinstance(obj, list) and len(obj) == 2
                and isinstance(obj[0], int) and isinstance(obj[1], str)):
            edits.append(obj)
    if edits:
        return {"edits": edits}
    # Backward compatibility: salvage complete word objects from the old
    # verbose pratipadartha JSON shape.
    words = []
    for match in re.finditer(r"\{\s*\"word\"\s*:", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("word") and obj.get("meaning"):
            words.append(obj)
    if words:
        return {"words": words}
    raise ValueError(f"Model did not return valid JSON: {text[:300]!r}")


def generate_local(llm, system: str, prompt: str, **kwargs) -> str:
    """Call llm.generate, passing context_tokens only if it supports it.

    This keeps injected/test LLM objects with the older generate() signature
    working. Callers must use one uniform context size for a model:
    alternating num_ctx values makes Ollama reload the model repeatedly.
    """
    try:
        params = inspect.signature(llm.generate).parameters
    except (TypeError, ValueError):
        params = {}
    if params and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return llm.generate(system, prompt, **kwargs)


class LocalLLM:
    def __init__(
        self,
        backend: str = "ollama",
        model: str = "qwen2.5:32b-instruct-q4_K_M",
        base_url: str = "http://127.0.0.1:11434",
        timeout: int = 900,
        retries: int = 3,
        think: bool = False,
    ):
        if urlparse(base_url).hostname not in LOCAL_HOSTS:
            raise LLMError(f"Refusing non-local LLM URL: {base_url}")
        self.backend = backend
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.think = think
        self._local = threading.local()
        self._stats_lock = threading.Lock()
        # Optional per-book token accounting (token_usage.py). The
        # pipeline/web layer attaches a tracker plus the stage this
        # client serves; standalone use (setup checks, model test)
        # leaves it None and counts toward no book.
        self.usage_tracker = None
        self.usage_category = "translation"
        self.usage_stage = "generation"
        # Optional unit reference (page/verse/paragraph) for telemetry.
        # Thread-local via set_usage_context(): parallel workers share
        # one client, so a plain attribute would misattribute units.
        self.usage_unit_type = ""
        self.usage_unit_ref = ""
        self.total_stats: dict = {
            "calls": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "eval_seconds": 0.0,
        }

    @property
    def last_stats(self) -> dict:
        """Stats for the calling thread's most recent request.

        Parallel verse workers share one client; a plain attribute would
        let one worker's capped/truncated reply be attributed to another.
        """
        return getattr(self._local, "last_stats", {})

    @last_stats.setter
    def last_stats(self, value: dict) -> None:
        self._local.last_stats = value

    def thread_stats_snapshot(self) -> dict:
        stats = getattr(self._local, "stats", None)
        if stats is None:
            stats = {"calls": 0, "prompt_tokens": 0,
                     "output_tokens": 0, "eval_seconds": 0.0}
            self._local.stats = stats
        return dict(stats)

    def set_usage_context(self, unit_type: str = "",
                          unit_ref: str = "", attempt: int = 1) -> None:
        """Tag this thread's next LLM calls with a unit reference."""
        self._local.usage_context = {
            "unit_type": unit_type or "", "unit_ref": str(unit_ref or ""),
            "attempt": max(1, int(attempt or 1))}

    def clear_usage_context(self) -> None:
        self._local.usage_context = {}

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        last_error: Exception | None = None
        last_detail = ""
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:1000]
                if is_repeat_limit_detail(body):
                    # Per-request repetition abort, not an outage:
                    # retrying the identical request only burns minutes
                    # reproducing the loop. Caller retries safer/falls back.
                    raise LLMRepeatLimitError(
                        f"Local LLM token repeat limit reached for this "
                        f"request (HTTP {exc.code}: {body}); Ollama is "
                        "still running, no restart needed") from exc
                if exc.code < 500:
                    raise LLMError(f"Local LLM HTTP {exc.code}: {body}") from exc
                last_error = exc
                last_detail = f"HTTP {exc.code}: {body}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
                last_detail = str(exc)
            if attempt < self.retries - 1:
                # Give a crashed/overloaded Ollama runner time to recover;
                # immediate retries from every worker make the failure worse.
                time.sleep(5 * (attempt + 1))
        raise LLMUnavailableError(
            f"Local LLM unavailable at {self.base_url} ({last_detail}). "
            "Stopping to preserve checkpoints; restart Ollama, then Resume."
        ) from last_error

    def list_models(self) -> list[str]:
        if self.backend == "ollama":
            data = self._request("GET", "/api/tags")
            return [m.get("name", "") for m in data.get("models", [])]
        data = self._request("GET", "/v1/models")
        return [m.get("id", "") for m in data.get("data", [])]

    def health(self) -> tuple[bool, str]:
        try:
            models = self.list_models()
        except LLMError as exc:
            return False, str(exc)
        if self.backend == "llamacpp":
            return True, f"llama.cpp server reachable; models: {models or 'default'}"
        # Exact tag match required: qwen3:32b being installed must not
        # count as qwen3:30b-a3b... being available, or a run with an
        # unpulled model passes this check and then fails verse by verse.
        # Ollama reports an untagged pull as "<name>:latest".
        def tagged(name: str) -> str:
            name = name.strip()
            return name if ":" in name else f"{name}:latest"

        if tagged(self.model) in {tagged(m) for m in models if m.strip()}:
            return True, f"Ollama reachable; model {self.model} available"
        return False, (
            f"Ollama reachable but model {self.model} not found. "
            f"Run once: ollama pull {self.model}  (installed: {models})"
        )

    def generate(
        self,
        system: str,
        prompt: str,
        json_mode: bool = False,
        json_schema: dict | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        context_tokens: int = 8192,
        images: list[str] | None = None,
        repeat_penalty: float | None = None,
    ) -> str:
        started = time.monotonic()
        user_message: dict = {"role": "user", "content": prompt}
        if images:
            user_message["images"] = images
        messages = [
            {"role": "system", "content": system},
            user_message,
        ]
        if self.backend == "ollama":
            payload: dict = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                # Thinking models (e.g. Qwen3) otherwise spend the output
                # budget reasoning and can break pratipadartha JSON.
                # Non-thinking models ignore this flag.
                "think": self.think,
                # Keep the model resident between the many calls in a book
                # run; reloading a 32B model would dwarf other overheads.
                "keep_alive": "30m",
                "options": {"temperature": temperature,
                            "num_ctx": context_tokens,
                            # Ollama's default batch size. A larger
                            # batch did not prove stable with many
                            # long real-book prompts in parallel.
                            "num_batch": 512,
                            **({"repeat_penalty": repeat_penalty}
                               if repeat_penalty else {}),
                            **({"num_predict": max_tokens + (2048 if self.think else 0)} if max_tokens else {})},
            }
            if json_schema:
                # Ollama structured output: constrain decoding to the
                # schema (e.g. compact OCR edits, maxItems bounded).
                payload["format"] = json_schema
            elif json_mode:
                payload["format"] = "json"
            data = self._request("POST", "/api/chat", payload)
            text = (data.get("message") or {}).get("content", "")
        else:  # llama.cpp OpenAI-compatible local server
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                **({"repeat_penalty": repeat_penalty}
                   if repeat_penalty else {}),
                **({"max_tokens": max_tokens} if max_tokens else {}),
            }
            if json_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "response",
                                    "schema": json_schema}}
            elif json_mode:
                payload["response_format"] = {"type": "json_object"}
            data = self._request("POST", "/v1/chat/completions", payload)
            choices = data.get("choices") or []
            text = (choices[0].get("message") or {}).get("content", "") if choices else ""
        self._record_stats(data, duration_seconds=time.monotonic() - started,
                           response_text=text)
        text = text.strip()
        if not text:
            raise LLMError("Local LLM returned an empty response")
        return text

    def _record_stats(self, data: dict, duration_seconds=None,
                      response_text: str = "") -> None:
        """Record token counts/timing when the local server reports them."""
        prompt_tokens = data.get("prompt_eval_count")
        output_tokens = data.get("eval_count")
        eval_seconds = (data.get("eval_duration") or 0) / 1_000_000_000
        usage = data.get("usage") or {}
        if prompt_tokens is None:
            prompt_tokens = usage.get("prompt_tokens")
        if output_tokens is None:
            output_tokens = usage.get("completion_tokens")
        timings = data.get("timings") or {}
        if not eval_seconds and timings.get("predicted_ms"):
            eval_seconds = timings["predicted_ms"] / 1000
        # Ollama reports done_reason="length" when num_predict cut the
        # reply off; llama.cpp reports finish_reason="length" likewise.
        # Callers that must not accept a truncated reply check this.
        done_reason = data.get("done_reason") or ""
        if not done_reason:
            choices = data.get("choices") or []
            if choices:
                done_reason = choices[0].get("finish_reason") or ""
        self.last_stats = {
            "prompt_tokens": int(prompt_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "eval_seconds": float(eval_seconds or 0),
            "done_reason": done_reason,
        }
        thread_stats = getattr(self._local, "stats", None)
        if thread_stats is None:
            thread_stats = {"calls": 0, "prompt_tokens": 0,
                            "output_tokens": 0, "eval_seconds": 0.0}
            self._local.stats = thread_stats
        thread_stats["calls"] += 1
        thread_stats["prompt_tokens"] += self.last_stats["prompt_tokens"]
        thread_stats["output_tokens"] += self.last_stats["output_tokens"]
        thread_stats["eval_seconds"] += self.last_stats["eval_seconds"]
        with self._stats_lock:
            self.total_stats["calls"] += 1
            self.total_stats["prompt_tokens"] += self.last_stats["prompt_tokens"]
            self.total_stats["output_tokens"] += self.last_stats["output_tokens"]
            self.total_stats["eval_seconds"] += self.last_stats["eval_seconds"]
        # Persist per-book usage for every response that reported
        # tokens -- including empty/truncated replies the caller then
        # rejects or retries, since those tokens were really spent.
        # Requests that failed before a usage-bearing response (HTTP
        # error, repeat-limit abort, network) report no usage and are
        # not counted, rather than estimated.
        tracker = getattr(self, "usage_tracker", None)
        if tracker is not None:
            context = getattr(self._local, "usage_context", {}) or {}
            if not str(response_text or "").strip():
                status = "empty"
            elif done_reason == "length":
                status = "truncated"
            else:
                status = "success"
            try:
                tracker.record(
                    getattr(self, "usage_category", "translation"),
                    getattr(self, "usage_stage", "generation"),
                    self.model,
                    self.last_stats["prompt_tokens"],
                    self.last_stats["output_tokens"],
                    backend=self.backend,
                    duration_seconds=duration_seconds,
                    eval_seconds=self.last_stats["eval_seconds"],
                    status=status,
                    attempt=int(context.get("attempt") or 1),
                    unit_type=(context.get("unit_type")
                               or getattr(self, "usage_unit_type", "")),
                    unit_ref=(context.get("unit_ref")
                              or getattr(self, "usage_unit_ref", "")),
                    event_uuid=uuid.uuid4().hex)
            except TypeError:
                # Older/test tracker with the 5-argument signature.
                try:
                    tracker.record(
                        getattr(self, "usage_category", "translation"),
                        getattr(self, "usage_stage", "generation"),
                        self.model,
                        self.last_stats["prompt_tokens"],
                        self.last_stats["output_tokens"])
                except Exception:
                    pass
            except Exception:
                pass  # accounting must never break generation
