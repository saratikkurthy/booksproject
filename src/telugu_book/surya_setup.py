"""One-click Surya OCR setup (Web UI, localhost/admin only).

No manual step on either OS: Mac installs llama.cpp via Homebrew;
Windows auto-downloads the official llama.cpp Windows CPU release zip
from ggml-org/llama.cpp GitHub releases into %LOCALAPPDATA%\\llama.cpp
(no admin needed; winget ggml.llamacpp is the fallback).  Then pip
``surya-ocr`` into the running .venv and a one-page verification run
which downloads the ~1.4 GB GGUF model on first use.  Sarat approved
the download 2026-12-20; no command prompt is needed.
"""
from __future__ import annotations

import json
import os
import platform as _platform
import re
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

from .vision_ocr import (SURYA_GGUF_REPO, SURYA_MODEL_FILES,
                         invalidate_surya_status, surya_status,
                         surya_transcribe_image)
from .youtube import find_tool
from .youtube_setup import _stream_command, sanitize_log_line

MAX_LOG_LINES = 300
BREW_TIMEOUT = 30 * 60
PIP_TIMEOUT = 30 * 60
MODEL_TIMEOUT = 90 * 60
LLAMA_TIMEOUT = 30 * 60
# Official upstream only; asset picked by fixed pattern, never browser input.
LLAMA_RELEASES_API = ("https://api.github.com/repos/ggml-org/llama.cpp"
                      "/releases?per_page=20")
WINGET_LLAMA_ID = "ggml.llamacpp"
WINGET_VCREDIST_ID = "Microsoft.VCRedist.2015+.x64"


def windows_llama_asset(releases, machine=None):
    """Pick (name, url) of the Windows CPU zip from release metadata."""
    arch = "arm64" if (machine or _platform.machine()).lower() in (
        "arm64", "aarch64") else "x64"
    pat = re.compile(rf"^llama-.*-bin-win-cpu-{arch}\.zip$")
    for rel in releases or []:
        for asset in (rel.get("assets") or []):
            name = asset.get("name") or ""
            url = asset.get("browser_download_url") or ""
            if pat.match(name) and url.startswith(
                    "https://github.com/ggml-org/llama.cpp/releases/"):
                return name, url
    return None


def windows_llama_dir(environ=None):
    env = os.environ if environ is None else environ
    local = env.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / "AppData" / "Local"
    return base / "llama.cpp"


class SuryaOcrInstaller:
    def __init__(self, *, runner=None, status_provider=None, which=None,
                 python_executable=None, verifier=None, platform=None,
                 llama_downloader=None, llama_dir=None):
        self._runner = runner or _stream_command
        self._status = status_provider or (lambda: surya_status(force=True))
        self._which = which or (lambda n: find_tool(n, shutil.which))
        self._python = python_executable or sys.executable
        self._verifier = verifier or self._verify_model
        self._platform = platform or sys.platform
        self._llama_downloader = llama_downloader or self._download_llama
        self._llama_dir = Path(llama_dir) if llama_dir else windows_llama_dir()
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

    # -- Windows: auto-download llama.cpp (no manual step) ----------
    def _download_llama(self, dest_dir):
        """Download official llama.cpp win-cpu zip, extract to dest_dir.

        Returns llama-server.exe Path.  Progress logged + state updated.
        """
        dest_dir = Path(dest_dir)
        req = urllib.request.Request(LLAMA_RELEASES_API, headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "telugu-book-local"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        picked = windows_llama_asset(releases)
        if not picked:
            raise RuntimeError("no Windows CPU llama.cpp release asset found")
        name, url = picked
        self._log(f"Downloading llama.cpp ({name}) from ggml-org/llama.cpp…")
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        zip_path = dest_dir.parent / (name + ".part")
        req = urllib.request.Request(
            url, headers={"User-Agent": "telugu-book-local"})
        done = 0; last_pct = -1
        with urllib.request.urlopen(req, timeout=120) as resp, \
                open(zip_path, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk); done += len(chunk)
                if total:
                    pct = done * 100 // total
                    if pct >= last_pct + 10:
                        last_pct = pct
                        self._update(progress=10 + pct // 5,
                                     message=f"Downloading llama.cpp… {pct}%")
                        self._log(f"llama.cpp download {pct}% "
                                  f"({done // 1048576} MB)")
        staging = dest_dir.parent / (dest_dir.name + ".staging")
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        root = staging.resolve()
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                target = (staging / info.filename).resolve()
                if root not in target.parents and target != root:
                    raise RuntimeError("unsafe path in llama.cpp zip")
            zf.extractall(staging)
        exe = next(staging.rglob("llama-server.exe"), None)
        if exe is None:
            raise RuntimeError("llama-server.exe not in downloaded zip")
        # Flatten: DLLs must sit beside the exe.
        flat = dest_dir.parent / (dest_dir.name + ".flat")
        if flat.exists():
            shutil.rmtree(flat, ignore_errors=True)
        flat.mkdir(parents=True)
        for f in exe.parent.iterdir():
            if f.is_file():
                shutil.copy2(f, flat / f.name)
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        flat.replace(dest_dir)
        shutil.rmtree(staging, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        out = dest_dir / "llama-server.exe"
        self._log(f"llama.cpp installed automatically: {out}")
        return out

    def _install_llama_windows(self):
        """Return None on success, error message on failure."""
        self._update(step="llama", progress=10,
                     message="Downloading llama.cpp for Windows "
                             "automatically (no manual step)…")
        errors = []
        try:
            exe = self._llama_downloader(self._llama_dir)
            if exe and Path(exe).is_file():
                code = self._runner([str(exe), "--version"],
                                    timeout=60, on_line=self._log)
                if code == 0:
                    return None
                errors.append(f"llama-server.exe --version exited {code}")
                # Missing VC++ runtime is the usual cause: auto-install.
                winget = self._which("winget")
                if winget:
                    self._log("Installing Microsoft VC++ runtime via "
                              "winget…")
                    self._runner([str(winget), "install", "--id",
                                  WINGET_VCREDIST_ID, "-e", "--silent",
                                  "--accept-package-agreements",
                                  "--accept-source-agreements"],
                                 timeout=LLAMA_TIMEOUT, on_line=self._log)
                    if self._runner([str(exe), "--version"], timeout=60,
                                    on_line=self._log) == 0:
                        return None
                    errors.append("still fails after VC++ runtime install")
            else:
                errors.append("download did not produce llama-server.exe")
        except Exception as exc:
            errors.append(sanitize_log_line(
                f"{type(exc).__name__}: {exc}"))
            self._log("Direct llama.cpp download failed: " + errors[-1])
        # Fallback: winget package (Vulkan build + VC++ dependency).
        winget = self._which("winget")
        if winget:
            self._update(step="llama", progress=20,
                         message="Installing llama.cpp with winget…")
            self._log(f"Trying winget install {WINGET_LLAMA_ID}…")
            code = self._runner(
                [str(winget), "install", "--id", WINGET_LLAMA_ID, "-e",
                 "--silent", "--accept-package-agreements",
                 "--accept-source-agreements"],
                timeout=LLAMA_TIMEOUT, on_line=self._log)
            if code == 0 and self._status().get("llama_server"):
                return None
            errors.append(f"winget exited {code}")
        else:
            errors.append("winget not found")
        return ("Installing llama.cpp automatically failed ("
                + "; ".join(errors) + ").")


    def _download_model(self):
        """Explicitly download GGUF model+mmproj into HF cache.

        .54: relying on the verification run to download left
        Windows at model_cached=False when that run died on temp
        cleanup.  Download first (resumes from cache), verify after.
        Returns True if the download command succeeded.
        """
        code = (
            "from huggingface_hub import hf_hub_download;"
            f"repo={SURYA_GGUF_REPO!r};"
            f"[print(hf_hub_download(repo, f), flush=True) "
            f"for f in {list(SURYA_MODEL_FILES)!r}]")
        self._update(step="model", progress=55,
                     message="Downloading Surya model (~1.4 GB, "
                             "resumes if interrupted)…")
        self._log(f"Downloading Surya model {SURYA_GGUF_REPO} "
                  f"{', '.join(SURYA_MODEL_FILES)}…")
        rc = self._runner([str(self._python), "-c", code],
                          timeout=MODEL_TIMEOUT, on_line=self._log)
        invalidate_surya_status()
        if rc != 0:
            self._log("Explicit model download did not finish "
                      f"(exit {rc}); verification run will retry "
                      "the download.")
            return False
        return True

    def _install(self):
        st = self._status(); self._update(setup=st)
        self._log(f"Checking Surya: surya-ocr {'✓' if st.get('surya_cli') else 'missing'}"
                  f" · llama-server {'✓' if st.get('llama_server') else 'missing'}"
                  f" · model {'✓ cached' if st.get('model_cached') else 'not downloaded yet (~1.4 GB)'}.")
        if not st.get("llama_server"):
            if self._platform.startswith("win"):
                err = self._install_llama_windows()
                if err:
                    return self._fail(err,
                        "Keep this PC online/awake, then click Install "
                        "Surya OCR again — llama.cpp, surya-ocr and the "
                        "model all install automatically, no manual "
                        "download. Tesseract OCR works without Surya.",
                        self._status())
                st = self._status()
            else:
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
                 "surya-ocr", "huggingface_hub"], timeout=PIP_TIMEOUT, on_line=self._log)
            if code != 0:
                return self._fail(f"Installing surya-ocr failed (pip exited {code}).",
                    "Check the install log, then click Install Surya OCR again.",
                    self._status())
        st = self._status()
        if not (st.get("surya_cli") and st.get("llama_server")):
            return self._fail("Surya installed but surya_ocr/llama-server was not found afterwards.",
                "Click Install Surya OCR once more; if it still fails, send the install log.", st)
        if not st.get("model_cached"):
            self._download_model()
            st = self._status()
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
                "Keep the computer awake/online, then click Install Surya OCR again (download resumes from cache; a cached model is reused, not redownloaded).",
                st)
        self._log(f"Surya verification text: {sample}")
        st = self._status(); st["verified"] = True
        msg = "Surya OCR installed and verified: surya-ocr ✓ · llama-server ✓ · model ✓."
        self._log(msg)
        self._update(status="succeeded", running=False, step="done",
                     progress=100, message=msg, error="",
                     next_step="Go to Scanned PDF → Text PDF, select the source, tick Sample first, Check OCR sample, then Start pages 1–5.",
                     finished_at=time.time(), setup=st)
