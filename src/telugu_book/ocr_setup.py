"""One-click Telugu OCR (Tesseract + tel pack) setup for the Web UI.

Same narrow pattern as youtube_setup: localhost/admin only (enforced
by web.py), fixed Homebrew (Mac) / winget (Windows) argv, no browser-supplied values, timeout,
sanitised log, verified afterwards (``tesseract --list-langs`` must
include ``tel``) so Resume works without recreating the job.
"""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

from .pdf_pages import telugu_ocr_status
from .youtube import find_tool
from .youtube_setup import _stream_command, sanitize_log_line

BREW_TIMEOUT_SECONDS = 30 * 60
MAX_LOG_LINES = 300


class TeluguOcrInstaller:
    """Background, single-flight installer with UI-visible state/log."""

    def __init__(self, *, runner=None, status_provider=None, which=None,
                 brew_timeout: int = BREW_TIMEOUT_SECONDS):
        self._runner = runner or _stream_command
        self._status_provider = status_provider or telugu_ocr_status
        self._which = which or (lambda name: find_tool(name, shutil.which))
        self._brew_timeout = int(brew_timeout)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state = self._idle_state()

    @staticmethod
    def _idle_state() -> dict:
        return {
            "status": "idle", "running": False, "step": "",
            "progress": 0,
            "message": "Telugu OCR has not been installed from "
                       "this page yet.",
            "next_step": "", "error": "", "log": [],
            "started_at": None, "finished_at": None, "setup": None,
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
        with self._lock:
            if self._state.get("running"):
                return False, self.state()
            self._state = {
                **self._idle_state(), "status": "running",
                "running": True, "step": "starting", "progress": 2,
                "message": "Starting Telugu OCR setup…",
                "started_at": time.time(),
            }
            self._thread = threading.Thread(
                target=self._run, name="telugu-ocr-install", daemon=True)
            thread = self._thread
        thread.start()
        return True, self.state()

    def wait(self, timeout: float | None = None) -> dict:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.state()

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

    def _fail(self, message: str, next_step: str, setup=None) -> None:
        self._log(message)
        self._update(status="failed", running=False, step="failed",
                     progress=100, message=message, error=message,
                     next_step=next_step, finished_at=time.time(),
                     setup=setup)

    def _run(self) -> None:
        try:
            self._install()
        except Exception as exc:  # never leave the UI spinning
            self._fail(
                "Telugu OCR setup failed: " + sanitize_log_line(
                    f"{type(exc).__name__}: {exc}"),
                "Check the install log, keep the computer awake/online, "
                "then click Install Telugu OCR again.")

    def _install(self) -> None:
        initial = self._status_provider()
        self._update(setup=initial)
        self._log("Checking Telugu OCR: tesseract "
                  + ("✓" if initial.get("tesseract") else "missing")
                  + ", Telugu (tel) pack "
                  + ("✓" if initial.get("tel") else "missing") + ".")
        if initial.get("tesseract") and initial.get("tel"):
            message = ("Telugu OCR is already installed and verified: "
                       "tesseract ✓ · Telugu (tel) ✓.")
            self._log(message)
            self._update(
                status="succeeded", running=False, step="done",
                progress=100, message=message, error="",
                next_step="Go to My Books and Resume the Telugu "
                          "scanned-PDF job — do not recreate it.",
                finished_at=time.time(), setup=initial)
            return
        import sys as _sys
        if _sys.platform.startswith("win"):
            winget = self._which("winget")
            if not winget:
                self._fail("winget was not found on this Windows PC, so Tesseract could not be installed automatically.",
                    "Install App Installer from Microsoft Store, or run Install-Windows.bat, then click Install Telugu OCR again.", setup=initial)
                return
            from .platform_support import WINGET_PACKAGES, winget_argv
            self._update(step="winget", progress=15, message="Installing Tesseract with winget… Windows may show a prompt; keep the PC awake.")
            self._log("Installing Tesseract (UB-Mannheim, includes language packs) with winget…")
            try:
                code = self._runner(winget_argv(str(winget), WINGET_PACKAGES["tesseract"]), timeout=self._brew_timeout, on_line=self._log)
            except Exception as exc:
                self._fail("Installing Telugu OCR with winget failed: "+sanitize_log_line(exc),
                    "Run Install-Windows.bat, relaunch Start Telugu Book.bat, then click Install Telugu OCR again.", setup=self._status_provider()); return
            if code != 0:
                self._fail(f"Installing Telugu OCR failed (winget exited {code}).",
                    "Check the install log, then click Install Telugu OCR again.", setup=self._status_provider()); return
            self._update(step="verify", progress=90, message="Verifying Telugu (tel) OCR pack…")
            status = self._status_provider()
            if not (status.get("tesseract") and status.get("tel")):
                self._fail("Tesseract installed but Telugu (tel) pack not found. In Tesseract installer choose Additional language data > Telugu, or see WINDOWS.md.",
                    "Relaunch Start Telugu Book.bat and click Install Telugu OCR again; if it still fails, send the install log.", setup=status); return
            message = "Telugu OCR installed and verified: tesseract \u2713 \u00b7 Telugu (tel) \u2713."
            self._log(message)
            self._update(status="succeeded", running=False, step="done", progress=100, message=message, error="",
                next_step="Go to My Books and Resume the Telugu scanned-PDF job — do not recreate it.",
                finished_at=time.time(), setup=status)
            return
        brew = self._which("brew")
        if not brew:
            self._fail(
                "Homebrew was not found on this computer, so Tesseract + "
                "the Telugu (tel) language pack could not be "
                "installed automatically.",
                "Install Homebrew once from https://brew.sh (macOS "
                "may ask for your password), relaunch Start Telugu "
                "Book.command, then click Install Telugu OCR again.",
                setup=initial)
            return
        # Fixed argv only: tesseract + all language packs (incl. tel).
        packages = []
        if not initial.get("tesseract"):
            packages.append("tesseract")
        packages.append("tesseract-lang")
        self._update(
            step="brew", progress=15,
            message="Installing " + " + ".join(packages)
                    + " with Homebrew… macOS may show a prompt; "
                      "keep the computer awake.")
        self._log("Installing " + ", ".join(packages)
                  + " with Homebrew…")
        try:
            code = self._runner(
                [str(brew), "install", *packages],
                timeout=self._brew_timeout, on_line=self._log)
        except TimeoutError:
            self._fail(
                "Installing Telugu OCR with Homebrew timed out.",
                "Keep the Mac awake/online, answer any macOS "
                "prompt, then click Install Telugu OCR again.",
                setup=self._status_provider())
            return
        except OSError as exc:
            self._fail(
                "Could not start Homebrew: " + sanitize_log_line(exc),
                "Relaunch the Start Telugu Book launcher and click "
                "Install Telugu OCR again.",
                setup=self._status_provider())
            return
        if code != 0:
            self._fail(
                f"Installing Telugu OCR failed (brew exited {code}).",
                "Check the install log, answer any macOS prompt, "
                "then click Install Telugu OCR again.",
                setup=self._status_provider())
            return
        self._update(step="verify", progress=90,
                     message="Verifying Telugu (tel) OCR pack…")
        status = self._status_provider()
        if not (status.get("tesseract") and status.get("tel")):
            self._fail(
                "Telugu OCR was installed but verification did not "
                "pass (tesseract --list-langs does not show tel).",
                "Click Install Telugu OCR once more; if it still "
                "fails, send the install log for help.",
                setup=status)
            return
        message = ("Telugu OCR installed and verified: "
                   "tesseract ✓ · Telugu (tel) ✓.")
        self._log(message)
        self._update(
            status="succeeded", running=False, step="done",
            progress=100, message=message, error="",
            next_step="Go to My Books and Resume the Telugu "
                      "scanned-PDF job — do not recreate it.",
            finished_at=time.time(), setup=status)
