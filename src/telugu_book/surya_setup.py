"""One-click Surya OCR setup (Web UI, localhost/admin only).

Fixed argv only: Homebrew ``llama.cpp`` on Mac (Windows: llama-server.exe per WINDOWS.md) if ``llama-server`` is missing,
pip ``surya-ocr`` into the running .venv, then a one-page verification
run which downloads the ~1.4 GB GGUF model on first use.  Sarat
approved the download 2026-12-20; no command prompt is needed.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from pathlib import Path

from .vision_ocr import surya_status, surya_transcribe_image
from .youtube import find_tool
from .youtube_setup import _stream_command, sanitize_log_line

MAX_LOG_LINES = 300
BREW_TIMEOUT = 30 * 60
PIP_TIMEOUT = 30 * 60
MODEL_TIMEOUT = 90 * 60


class SuryaOcrInstaller:
    def __init__(self, *, runner=None, status_provider=None, which=None,
                 python_executable=None, verifier=None):
        self._runner = runner or _stream_command
        self._status = status_provider or (lambda: surya_status(force=True))
        self._which = which or (lambda n: find_tool(n, shutil.which))
        self._python = python_executable or sys.executable
        self._verifier = verifier or self._verify_model
        self._lock = threading.Lock(); self._thread = None
        self._state = self._idle()

    @staticmethod
    def _idle():
        return {"status": "idle", "running": False, "step": "",
                "progress": 0,
                "message": "Surya OCR has not been installed from this page yet.",
                "next_step": "", "error": "", "log": [],
                "started_at": None, "finished_at": None, "setup": None}

    def state(self):
        with self._lock:
            s = dict(self._state); s["log"] = list(s.get("log") or []); return s

    @property
    def running(self):
        with self._lock: return bool(self._state.get("running"))

    def start(self):
        with self._lock:
            if self._state.get("running"): return False, self.state()
            self._state = {**self._idle(), "status": "running",
                           "running": True, "step": "starting", "progress": 2,
                           "message": "Starting Surya OCR setup…",
                           "started_at": time.time()}
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="surya-ocr-install")
            t = self._thread
        t.start(); return True, self.state()

    def wait(self, timeout=None):
        if self._thread: self._thread.join(timeout)
        return self.state()

    def _update(self, **f):
        with self._lock: self._state.update(f)

    def _log(self, line):
        text = sanitize_log_line(line)
        if not text: return
        with self._lock:
            log = list(self._state.get("log") or []); log.append(text)
            self._state["log"] = log[-MAX_LOG_LINES:]

    def _fail(self, msg, nxt, setup=None):
        self._log(msg)
        self._update(status="failed", running=False, step="failed",
                     progress=100, message=msg, error=msg, next_step=nxt,
                     finished_at=time.time(), setup=setup)

    def _verify_model(self):
        """Run Surya once on a tiny page: downloads ~1.4 GB model."""
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (900, 300), "white")
        d = ImageDraw.Draw(img)
        d.text((60, 110), "Surya OCR verification 123", fill="black")
        text = surya_transcribe_image(img, timeout=MODEL_TIMEOUT,
                                      on_line=self._log)
        if not text.strip():
            raise RuntimeError("Surya verification returned no text")
        return text.strip()[:200]

    def _run(self):
        try: self._install()
        except Exception as exc:
            self._fail("Surya OCR setup failed: " + sanitize_log_line(
                f"{type(exc).__name__}: {exc}"),
                "Check the install log, keep the computer awake/online, then "
                "click Install Surya OCR again.")

    def _install(self):
        st = self._status(); self._update(setup=st)
        self._log(f"Checking Surya: surya-ocr {'✓' if st.get('surya_cli') else 'missing'}"
                  f" · llama-server {'✓' if st.get('llama_server') else 'missing'}"
                  f" · model {'✓ cached' if st.get('model_cached') else 'not downloaded yet (~1.4 GB)'}.")
        if not st.get("llama_server"):
            if sys.platform.startswith("win"):
                return self._fail(
                    "llama-server.exe was not found on this Windows PC, so Surya OCR cannot run yet.",
                    "Follow WINDOWS.md 'Surya OCR (optional)': download llama.cpp Windows release, put llama-server.exe in C:\\Program Files\\llama.cpp or on PATH, relaunch Start Telugu Book.bat, then click Install Surya OCR again. Tesseract/Vision OCR work without Surya.", st)
            brew = self._which("brew")
            if not brew:
                return self._fail(
                    "Homebrew was not found, so llama.cpp could not be installed automatically.",
                    "Install Homebrew once from https://brew.sh, relaunch Start Telugu Book.command, then click Install Surya OCR again.", st)
            self._update(step="brew", progress=15,
                         message="Installing llama.cpp with Homebrew… keep the computer awake.")
            self._log("Installing llama.cpp with Homebrew…")
            code = self._runner([str(brew), "install", "llama.cpp"],
                                timeout=BREW_TIMEOUT, on_line=self._log)
            if code != 0:
                return self._fail(f"Installing llama.cpp failed (brew exited {code}).",
                    "Check the install log, then click Install Surya OCR again.",
                    self._status())
        if not self._status().get("surya_cli"):
            self._update(step="pip", progress=35,
                         message="Installing surya-ocr into the app .venv…")
            self._log("Installing surya-ocr into .venv (pip)…")
            code = self._runner(
                [str(self._python), "-m", "pip", "install", "--upgrade",
                 "surya-ocr"], timeout=PIP_TIMEOUT, on_line=self._log)
            if code != 0:
                return self._fail(f"Installing surya-ocr failed (pip exited {code}).",
                    "Check the install log, then click Install Surya OCR again.",
                    self._status())
        st = self._status()
        if not (st.get("surya_cli") and st.get("llama_server")):
            return self._fail("Surya installed but surya_ocr/llama-server was not found afterwards.",
                "Click Install Surya OCR once more; if it still fails, send the install log.", st)
        self._update(step="model", progress=60,
                     message="Downloading/verifying Surya model (~1.4 GB first time; can take several minutes)…")
        self._log("Verifying Surya on a test page — model already cached, reusing it (no redownload)…"
                  if st.get("model_cached") else
                  "Verifying Surya on a test page — first run downloads the ~1.4 GB model…")
        try:
            sample = self._verifier()
        except Exception as exc:
            st = self._status()
            if st.get("surya_cli") and st.get("llama_server") \
                    and st.get("model_cached"):
                # Model already downloaded/cached: a verification
                # sample hiccup (e.g. force-killed llama-server)
                # must not mark the install failed or redownload.
                warn = ("Surya model is downloaded and cached; "
                        "verification sample warning: "
                        + sanitize_log_line(exc))
                self._log(warn)
                st["verified"] = False; st["warning"] = warn
                msg = ("Surya OCR installed: surya-ocr \u2713 \u00b7 "
                       "llama-server \u2713 \u00b7 model cached \u2713 "
                       "(verification sample warning — see log). "
                       "Retry reuses the cached model, no redownload.")
                self._update(status="succeeded", running=False,
                             step="done", progress=100, message=msg,
                             error="", next_step="Go to Scanned PDF "
                             "\u2192 Text PDF, select the source, tick "
                             "Sample first, Check OCR sample, then "
                             "Start pages 1\u20135.",
                             finished_at=time.time(), setup=st)
                return
            return self._fail("Surya model download/verification failed: "
                              + sanitize_log_line(exc),
                "Keep the Mac awake/online, then click Install Surya OCR again (download resumes from cache; a cached model is reused, not redownloaded).",
                st)
        self._log(f"Surya verification text: {sample}")
        st = self._status(); st["verified"] = True
        msg = "Surya OCR installed and verified: surya-ocr ✓ · llama-server ✓ · model ✓."
        self._log(msg)
        self._update(status="succeeded", running=False, step="done",
                     progress=100, message=msg, error="",
                     next_step="Go to Scanned PDF → Text PDF, select the source, tick Sample first, Check OCR sample, then Start pages 1–5.",
                     finished_at=time.time(), setup=st)
