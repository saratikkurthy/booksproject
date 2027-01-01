"""One-click, Web-UI-only installation of the YouTube tools.

The installer is deliberately narrow and is only exposed by ``web.py``
to a localhost/admin request:

* pip installs the project's fixed ``requirements-youtube.txt`` into
  the Python environment that is running the Web UI (normally the
  project's ``.venv``);
* Homebrew installs ``ffmpeg`` only when ffmpeg is missing and an
  existing ``brew`` executable can be found;
* every subprocess uses a fixed argv list (never a shell and never a
  value supplied by the browser), has a timeout, and has its output
  sanitised before it is shown in the UI;
* yt-dlp and the selected local Whisper engine are imported after the
  install, and ffmpeg is executed with ``-version``, before success is
  reported.

No package name, path, URL or command can be supplied through the API.
"""
from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from .youtube import find_tool, youtube_setup_status

PIP_TIMEOUT_SECONDS = 30 * 60
BREW_TIMEOUT_SECONDS = 30 * 60
VERIFY_TIMEOUT_SECONDS = 30
MAX_LOG_LINES = 300
MAX_LOG_LINE_CHARS = 500

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_URL_CREDENTIAL_RE = re.compile(
    r"(https?://)[^/@\s:]+(?::[^/@\s]*)?@", re.IGNORECASE)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(password|passwd|token|secret|api[_-]?key|authorization)"
    r"(\s*[:=]\s*)[^\s,;]+")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")


def sanitize_log_line(line: object) -> str:
    """Make one installer output line safe and bounded for the Web UI."""
    text = _ANSI_RE.sub("", str(line or ""))
    text = "".join(ch if ch == "\t" or ord(ch) >= 32 else " "
                   for ch in text)
    text = _URL_CREDENTIAL_RE.sub(r"\1[redacted]@", text)
    text = _SECRET_ASSIGNMENT_RE.sub(r"\1\2[redacted]", text)
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    try:
        home = str(Path.home())
    except Exception:
        home = ""
    if home and home != "/":
        text = text.replace(home, "~")
    text = text.strip()
    if len(text) > MAX_LOG_LINE_CHARS:
        text = text[:MAX_LOG_LINE_CHARS - 1].rstrip() + "…"
    return text


def find_requirements_file() -> Path | None:
    """Locate the fixed requirements file shipped with the project."""
    candidates: list[Path] = []
    try:
        # src/telugu_book/youtube_setup.py -> project root.
        candidates.append(
            Path(__file__).resolve().parents[2]
            / "requirements-youtube.txt")
    except Exception:
        pass
    try:
        # .venv/bin/python -> project root.
        candidates.append(
            Path(sys.executable).resolve().parents[2]
            / "requirements-youtube.txt")
    except Exception:
        pass
    candidates.append(Path.cwd() / "requirements-youtube.txt")
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _default_status() -> dict:
    return youtube_setup_status(
        which=lambda name: find_tool(name, shutil.which))


def _stream_command(argv: list[str], *, timeout: int,
                    on_line: Callable[[str], None]) -> int:
    """Run fixed argv, streaming sanitised lines, with a hard timeout."""
    env = dict(os.environ)
    env.update({
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONUNBUFFERED": "1",
        "HOMEBREW_NO_AUTO_UPDATE": "1",
        "HOMEBREW_NO_ENV_HINTS": "1",
    })
    process = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
        bufsize=1,
        env=env,
    )
    timed_out = threading.Event()

    def kill_after_timeout() -> None:
        timed_out.set()
        try:
            process.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout, kill_after_timeout)
    timer.daemon = True
    timer.start()
    try:
        assert process.stdout is not None
        for line in process.stdout:
            on_line(line.rstrip("\r\n"))
        return_code = process.wait()
    finally:
        timer.cancel()
        if process.stdout is not None:
            try:
                process.stdout.close()
            except Exception:
                pass
    if timed_out.is_set():
        raise TimeoutError(
            f"Command timed out after {timeout // 60} minutes")
    return int(return_code)


_ENGINE_MODULES = {
    "mlx-whisper": "mlx_whisper",
    "faster-whisper": "faster_whisper",
    "openai-whisper": "whisper",
}


def verify_youtube_tools(status: dict | None = None, *,
                         runner=None,
                         importer=importlib.import_module) -> dict:
    """Import yt-dlp/Whisper and run ffmpeg -version; return details."""
    status = status or _default_status()
    runner = runner or _stream_command
    importlib.invalidate_caches()
    errors: list[str] = []

    yt_dlp_ok = False
    try:
        importer("yt_dlp")
        yt_dlp_ok = True
    except Exception as exc:  # missing/broken native dependency, etc.
        errors.append(
            "yt-dlp could not be imported: "
            + sanitize_log_line(f"{type(exc).__name__}: {exc}"))

    engine_ok = ""
    # Prefer the engine setup detection selected, then any other
    # installed engine that actually imports in this process.
    engines = []
    if status.get("engine"):
        engines.append(str(status["engine"]))
    for engine in status.get("engines") or []:
        if engine not in engines:
            engines.append(str(engine))
    for engine in engines:
        module = _ENGINE_MODULES.get(engine)
        if not module:
            continue
        try:
            importer(module)
            engine_ok = engine
            break
        except Exception as exc:
            errors.append(
                f"{engine} could not be imported: "
                + sanitize_log_line(f"{type(exc).__name__}: {exc}"))
    if not engines:
        errors.append("No local Whisper engine is installed")

    ffmpeg_path = find_tool("ffmpeg") or (
        status.get("ffmpeg_detail")
        if status.get("ffmpeg")
        and str(status.get("ffmpeg_detail") or "").startswith("/")
        else None)
    ffmpeg_ok = False
    if ffmpeg_path:
        lines: list[str] = []
        try:
            code = runner(
                [str(ffmpeg_path), "-version"],
                timeout=VERIFY_TIMEOUT_SECONDS,
                on_line=lambda line: lines.append(
                    sanitize_log_line(line)))
            ffmpeg_ok = code == 0
            if not ffmpeg_ok:
                errors.append(
                    f"ffmpeg -version exited with code {code}")
        except Exception as exc:
            errors.append(
                "ffmpeg could not be run: "
                + sanitize_log_line(f"{type(exc).__name__}: {exc}"))
    else:
        errors.append("ffmpeg was not found")

    return {
        "ok": bool(yt_dlp_ok and engine_ok and ffmpeg_ok),
        "yt_dlp": yt_dlp_ok,
        "ffmpeg": ffmpeg_ok,
        "ffmpeg_path": ffmpeg_path or "",
        "engine": engine_ok,
        "errors": errors,
    }


class YouTubeToolsInstaller:
    """Background, single-flight installer with UI-visible state/log."""

    def __init__(self, *, runner=None, status_provider=None,
                 verifier=None, which=None,
                 python_executable: str | None = None,
                 requirements_path: Path | str | None = None,
                 pip_timeout: int = PIP_TIMEOUT_SECONDS,
                 brew_timeout: int = BREW_TIMEOUT_SECONDS):
        self._runner = runner or _stream_command
        self._status_provider = status_provider or _default_status
        self._verifier = verifier
        self._which = which or (lambda name: find_tool(name, shutil.which))
        self._python = python_executable or sys.executable
        self._requirements_path = (
            Path(requirements_path) if requirements_path is not None
            else None)
        self._pip_timeout = int(pip_timeout)
        self._brew_timeout = int(brew_timeout)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state = self._idle_state()

    @staticmethod
    def _idle_state() -> dict:
        return {
            "status": "idle",  # idle | running | succeeded | failed
            "running": False,
            "step": "",
            "progress": 0,
            "message": "YouTube tools have not been installed from "
                       "this page yet.",
            "next_step": "",
            "error": "",
            "log": [],
            "started_at": None,
            "finished_at": None,
            "setup": None,
            "verification": None,
        }

    def state(self) -> dict:
        with self._lock:
            state = dict(self._state)
            state["log"] = list(self._state.get("log") or [])
            return state

    @property
    def running(self) -> bool:
        with self._lock:
            return bool(self._state.get("running"))

    def start(self) -> tuple[bool, dict]:
        """Start in the background; False if an install is running."""
        with self._lock:
            if self._state.get("running"):
                return False, self._copy_locked()
            self._state = {
                **self._idle_state(),
                "status": "running",
                "running": True,
                "step": "starting",
                "progress": 2,
                "message": "Starting YouTube tools setup…",
                "started_at": time.time(),
            }
            self._thread = threading.Thread(
                target=self._run, name="youtube-tools-install",
                daemon=True)
            thread = self._thread
        thread.start()
        return True, self.state()

    def wait(self, timeout: float | None = None) -> dict:
        """Wait for completion (tests/diagnostics; UI polls state())."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.state()

    # -- state helpers -------------------------------------------------
    def _copy_locked(self) -> dict:
        state = dict(self._state)
        state["log"] = list(self._state.get("log") or [])
        return state

    def _update(self, **fields) -> None:
        with self._lock:
            self._state.update(fields)

    def _log(self, line: object) -> None:
        text = sanitize_log_line(line)
        if not text:
            return
        with self._lock:
            log = list(self._state.get("log") or [])
            log.append(text)
            self._state["log"] = log[-MAX_LOG_LINES:]

    def _fail(self, message: str, next_step: str,
              setup: dict | None = None,
              verification: dict | None = None) -> None:
        self._log(message)
        self._update(
            status="failed", running=False, step="failed",
            progress=100, message=message, error=message,
            next_step=next_step, finished_at=time.time(),
            setup=setup, verification=verification)

    # -- install flow --------------------------------------------------
    def _run(self) -> None:
        try:
            self._install()
        except Exception as exc:  # never leave the UI spinning forever
            message = ("YouTube tools setup failed: "
                       + sanitize_log_line(
                           f"{type(exc).__name__}: {exc}"))
            self._fail(
                message,
                "Check the install log above, keep the computer awake and "
                "connected to the internet, then click Install "
                "YouTube tools again.")

    def _install(self) -> None:
        requirements = self._requirements_path or find_requirements_file()
        if requirements is None or not Path(requirements).is_file():
            self._fail(
                "requirements-youtube.txt was not found in the "
                "Telugu Book folder, so the YouTube tools cannot be "
                "installed from this page.",
                "Install the latest Telugu Book zip over the project "
                "preserving .venv and web-data, relaunch Start "
                "Telugu Book.command, then click Install YouTube "
                "tools again.")
            return

        initial = self._status_provider()
        self._update(setup=initial)
        self._log(
            "Checking YouTube tools: yt-dlp "
            + ("✓" if initial.get("yt_dlp") else "missing")
            + ", ffmpeg "
            + ("✓" if initial.get("ffmpeg") else "missing")
            + ", local Whisper "
            + (str(initial.get("engine")) + " ✓"
               if initial.get("engine") else "missing") + ".")

        # 1) Python packages into the running app's environment.
        self._update(
            step="pip", progress=10,
            message="Installing yt-dlp and local Whisper into the "
                    "Telugu Book environment… This downloads packages "
                    "once and can take several minutes.")
        self._log("Installing Python packages from "
                  "requirements-youtube.txt…")
        pip_argv = [
            str(self._python), "-m", "pip", "install",
            "--disable-pip-version-check", "--no-input",
            "-r", str(requirements),
        ]
        try:
            pip_code = self._runner(
                pip_argv, timeout=self._pip_timeout,
                on_line=self._log)
        except TimeoutError:
            self._fail(
                "Installing yt-dlp/local Whisper timed out.",
                "Keep the computer awake and connected to the internet, "
                "then click Install YouTube tools again. Finished "
                "downloads are reused by pip where possible.",
                setup=self._status_provider())
            return
        except OSError as exc:
            self._fail(
                "Could not start the Python package installer: "
                + sanitize_log_line(exc),
                "Relaunch the Start Telugu Book launcher and click "
                "Install YouTube tools again.",
                setup=self._status_provider())
            return
        importlib.invalidate_caches()
        if pip_code != 0:
            self._fail(
                f"Installing yt-dlp/local Whisper failed "
                f"(pip exited with code {pip_code}).",
                "Check the install log above and your internet "
                "connection, then click Install YouTube tools again.",
                setup=self._status_provider())
            return
        self._log("Python packages installed.")
        self._update(progress=62)

        # 2) ffmpeg through Homebrew (Mac) / winget (Windows), only if missing.
        status = self._status_provider()
        self._update(setup=status)
        if not status.get("ffmpeg"):
            import sys as _sys
            _win = _sys.platform.startswith("win")
            brew = self._which("winget" if _win else "brew")
            if not brew:
                self._fail(
                    "yt-dlp/local Whisper were installed, but ffmpeg "
                    "is still missing and " + ("winget" if _win else "Homebrew") + " was not found, "
                    "so ffmpeg could not be installed "
                    "automatically.",
                    ("Install App Installer from Microsoft Store or "
                     "run Install-Windows.bat, relaunch Start Telugu "
                     "Book.bat, then click Install YouTube tools again."
                     if _win else
                     "Install Homebrew once from https://brew.sh, "
                     "relaunch Start Telugu Book.command, then click "
                     "Install YouTube tools again."),
                    setup=status)
                return
            self._update(
                step="brew", progress=70,
                message="Installing ffmpeg… the OS may show a prompt; "
                        "keep the computer awake.")
            self._log("Installing ffmpeg with " + ("winget" if _win else "Homebrew") + "…")
            try:
                _argv = ([str(brew), "install", "--id", "Gyan.FFmpeg", "-e",
                          "--accept-package-agreements",
                          "--accept-source-agreements", "--silent"]
                         if _win else [str(brew), "install", "ffmpeg"])
                brew_code = self._runner(
                    _argv,
                    timeout=self._brew_timeout,
                    on_line=self._log)
            except TimeoutError:
                self._fail(
                    "Installing ffmpeg timed out.",
                    "Keep the computer awake and connected to the "
                    "internet, answer any macOS prompt, then click "
                    "Install YouTube tools again.",
                    setup=self._status_provider())
                return
            except OSError as exc:
                self._fail(
                    "Could not start package manager to install ffmpeg: "
                    + sanitize_log_line(exc),
                    "Relaunch the Start Telugu Book launcher and click "
                    "Install YouTube tools again.",
                    setup=self._status_provider())
                return
            if brew_code != 0:
                self._fail(
                    f"Installing ffmpeg failed (exited with code {brew_code}).",
                    "Check the install log above, answer any OS prompt, "
                    "then click Install YouTube tools again.",
                    setup=self._status_provider())
                return
            self._log("ffmpeg installed.")
        else:
            self._log("ffmpeg is already installed.")
        self._update(progress=86)

        # 3) Verify in this running server process, so Resume works
        # without recreating the failed YouTube job.
        self._update(
            step="verify", progress=92,
            message="Verifying yt-dlp, ffmpeg and local Whisper…")
        importlib.invalidate_caches()
        status = self._status_provider()
        if self._verifier is not None:
            verification = self._verifier(status)
        else:
            verification = verify_youtube_tools(
                status, runner=self._runner)
        # Refresh after verification (ffmpeg path/engine may now be
        # visible to setup detection in this process).
        status = self._status_provider()
        if not verification.get("ok"):
            details = "; ".join(
                sanitize_log_line(error)
                for error in verification.get("errors") or [])
            self._fail(
                "YouTube tools were installed but verification did "
                "not pass"
                + (f": {details}" if details else "."),
                "Click Install YouTube tools once more. If it still "
                "fails, send the install log above for help; do not "
                "recreate the YouTube job.",
                setup=status, verification=verification)
            return

        engine = verification.get("engine") or status.get("engine") or ""
        message = (
            "YouTube tools installed and verified: yt-dlp ✓ · "
            f"ffmpeg ✓ · local Whisper ({engine}) ✓.")
        self._log(message)
        self._update(
            status="succeeded", running=False, step="done",
            progress=100, message=message, error="",
            next_step="Go to My Books, select the failed YouTube "
                      "job, and click Resume — do not recreate it. "
                      "The transcription model downloads once on "
                      "first use.",
            finished_at=time.time(), setup=status,
            verification=verification)
