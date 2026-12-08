import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.roles import can as role_can
from telugu_book.web import INDEX_HTML, WebApp
from telugu_book.youtube import youtube_setup_status
from telugu_book.youtube_setup import (YouTubeToolsInstaller,
                                       sanitize_log_line)


class FakeInstaller:
    def __init__(self, *, running=False, start_result=True):
        self.running = running
        self.start_result = start_result
        self.start_calls = 0

    def state(self):
        return {"status": "running" if self.running else "idle",
                "running": self.running, "progress": 10 if self.running else 0,
                "message": "fake", "next_step": "", "error": "",
                "log": []}

    def start(self):
        self.start_calls += 1
        if self.start_result:
            self.running = True
        return self.start_result, self.state()


def request(base, method, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


class InstallerUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.requirements = Path(self.tmp.name) / "requirements-youtube.txt"
        self.requirements.write_text("yt-dlp\n", encoding="utf-8")

    def _installer(self, *, runner, status, which, verifier=None):
        return YouTubeToolsInstaller(
            runner=runner,
            status_provider=lambda: dict(status),
            verifier=verifier or (lambda status: {
                "ok": True, "yt_dlp": True, "ffmpeg": True,
                "engine": "mlx-whisper", "error": ""}),
            which=which,
            python_executable="/fake/.venv/bin/python",
            requirements_path=self.requirements)

    def _wait(self, installer):
        installer._thread.join(timeout=10)
        self.assertFalse(installer.running)
        return installer.state()

    def test_fake_pip_and_brew_success_fixed_argv(self):
        status = {"yt_dlp": False, "ffmpeg": False, "engine": None,
                  "audio_ready": False}
        calls = []

        def runner(argv, timeout=None, on_line=None):
            calls.append((list(argv), timeout))
            on_line("installing token=secret-value")
            if argv[1:] == ["install", "ffmpeg"]:
                status["ffmpeg"] = True
            return 0

        installer = self._installer(
            runner=runner, status=status,
            which=lambda name: "/opt/homebrew/bin/brew"
            if name == "brew" else None)
        started, _ = installer.start()
        self.assertTrue(started)
        # Concurrent start is refused while the first is running/finished
        # state is single-flight guarded by the running flag.
        state = self._wait(installer)
        self.assertEqual(state["status"], "succeeded", state)
        self.assertEqual(state["progress"], 100)
        self.assertIn("Resume", state["next_step"])
        self.assertEqual(calls[0][0], [
            "/fake/.venv/bin/python", "-m", "pip", "install",
            "--disable-pip-version-check", "--no-input", "-r",
            str(self.requirements)])
        self.assertEqual(calls[1][0],
                         ["/opt/homebrew/bin/brew", "install", "ffmpeg"])
        self.assertNotIn("secret-value", "\n".join(state["log"]))

    def test_fake_pip_failure(self):
        status = {"yt_dlp": False, "ffmpeg": True, "engine": None,
                  "audio_ready": False}
        installer = self._installer(
            runner=lambda argv, timeout=None, on_line=None: 1,
            status=status, which=lambda name: None)
        installer.start()
        state = self._wait(installer)
        self.assertEqual(state["status"], "failed")
        self.assertIn("yt-dlp/local Whisper failed", state["error"])

    def test_brew_missing_guidance(self):
        status = {"yt_dlp": False, "ffmpeg": False, "engine": None,
                  "audio_ready": False}
        installer = self._installer(
            runner=lambda argv, timeout=None, on_line=None: 0,
            status=status, which=lambda name: None)
        installer.start()
        state = self._wait(installer)
        self.assertEqual(state["status"], "failed")
        self.assertIn("Homebrew was not found", state["error"])
        self.assertIn("brew.sh", state["next_step"])

    def test_sanitize_log_line(self):
        line = sanitize_log_line(
            "\x1b[31mhttps://user:pass@example.com/x "
            "api_key=abc123 Bearer xyz\x1b[0m")
        self.assertNotIn("pass", line)
        self.assertNotIn("abc123", line)
        self.assertNotIn("xyz", line)
        self.assertNotIn("\x1b", line)

    def test_setup_detection_refresh_after_install(self):
        # A package file appearing after a first check (as pip would
        # create it in .venv) is detected without restarting.
        sys.path.insert(0, self.tmp.name)
        self.addCleanup(lambda: sys.path.remove(self.tmp.name))
        sys.modules.pop("mlx_whisper", None)
        which = lambda name: f"/fake/{name}"  # noqa: E731
        before = youtube_setup_status(which=which)
        self.assertFalse(before["engine"])
        (Path(self.tmp.name) / "mlx_whisper.py").write_text(
            "VALUE = 1\n", encoding="utf-8")
        after = youtube_setup_status(which=which)
        self.assertEqual(after["engine"], "mlx-whisper")
        self.assertTrue(after["audio_ready"])
        sys.modules.pop("mlx_whisper", None)


class InstallerEndpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "web-data"

    def _serve(self, app):
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.handler_class())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def _app(self, installer):
        return WebApp(
            self.data, youtube_installer=installer,
            pipeline_runner=lambda config, progress_callback=None: {})

    def test_localhost_can_start_and_payload_is_ignored(self):
        installer = FakeInstaller()
        app = self._app(installer)
        base = self._serve(app)
        status, payload = request(
            base, "POST", "/api/setup/youtube/install",
            {"argv": ["rm", "-rf", "/"], "command": "evil"})
        self.assertEqual(status, 202, payload)
        self.assertEqual(installer.start_calls, 1)
        status, payload = request(base, "GET", "/api/setup/youtube")
        self.assertEqual(status, 200)
        self.assertTrue(payload["can_install"])

    def test_editor_and_viewer_cannot_install(self):
        self.assertFalse(role_can("editor", "install-tools"))
        self.assertFalse(role_can("viewer", "install-tools"))
        self.assertTrue(role_can("admin", "install-tools"))
        for role in ("editor", "viewer"):
            installer = FakeInstaller()
            app = self._app(installer)
            # Simulate a remote family request: role is editor/viewer,
            # not localhost admin.
            app.role_for = lambda ip, cookie, role=role: role
            base = self._serve(app)
            status, payload = request(
                base, "POST", "/api/setup/youtube/install", {})
            self.assertEqual(status, 403, (role, payload))
            self.assertEqual(installer.start_calls, 0)
            status, _ = request(base, "GET", "/api/setup/youtube")
            self.assertEqual(status, 403)

    def test_concurrent_install_conflict(self):
        installer = FakeInstaller(start_result=False)
        app = self._app(installer)
        base = self._serve(app)
        status, payload = request(
            base, "POST", "/api/setup/youtube/install", {})
        self.assertEqual(status, 409)
        self.assertIn("already installing", payload["error"])

    def test_active_job_blocks_install_and_install_blocks_resume(self):
        installer = FakeInstaller()
        app = self._app(installer)
        job = app.manager.create_job(
            {"title": "Busy book", "source_language": "english"},
            {"type": "youtube", "url": "https://youtu.be/abc123XYZ09"})
        job["status"] = "running"
        base = self._serve(app)
        status, payload = request(
            base, "POST", "/api/setup/youtube/install", {})
        self.assertEqual(status, 409)
        self.assertIn("queued/running", payload["error"])
        self.assertEqual(installer.start_calls, 0)

        job["status"] = "failed"
        installer.running = True
        status, payload = request(
            base, "POST", f"/api/jobs/{job['id']}/resume",
            {"options": {}})
        self.assertEqual(status, 409)
        self.assertIn("installing", payload["error"])

    def test_resume_same_failed_youtube_job_after_install(self):
        configs = []

        def runner(config, progress_callback=None):
            configs.append(config)
            config.output_dir.mkdir(parents=True, exist_ok=True)
            (config.output_dir / f"{config.output_name}.pdf").write_bytes(
                b"%PDF-fake")
            (config.output_dir / f"{config.output_name}.docx").write_bytes(
                b"PK-fake")
            return {"chapters": 1, "verses_found": 1,
                    "unreadable_verses": 0, "failed_verses": 0,
                    "images_generated_or_reused": 0, "images_skipped": 0}

        app = WebApp(self.data, youtube_installer=FakeInstaller(),
                     pipeline_runner=runner)
        job = app.manager.create_job(
            {"title": "Failed YouTube", "source_language": "auto",
             "images": False},
            {"type": "youtube",
             "url": "https://www.youtube.com/watch?v=WWTKoM-uZTY"})
        job["status"] = "failed"
        job["error"] = "yt-dlp is not installed"
        app.manager._save(job)
        base = self._serve(app)
        status, payload = request(
            base, "POST", f"/api/jobs/{job['id']}/resume",
            {"options": {"images": False}})
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["job"]["id"], job["id"])
        deadline = time.time() + 10
        while time.time() < deadline and job["status"] not in {
                "done", "failed"}:
            time.sleep(0.05)
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(configs[-1].youtube_url,
                         "https://www.youtube.com/watch?v=WWTKoM-uZTY")

    def test_ui_strings(self):
        for text in (
                "Install YouTube tools",
                "youtubeInstallLog",
                "openYoutubeInstall",
                "Open Settings to install YouTube tools",
                "Family/editor/viewer access cannot install tools",
                "/api/setup/youtube/install",
                "Resume</b> the same failed YouTube job",
                "Settings &amp; Access → Setup status → "
                "Install YouTube tools"):
            self.assertIn(text, INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
