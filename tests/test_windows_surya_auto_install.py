import tempfile, unittest
from pathlib import Path
from telugu_book import APP_BUILD
from telugu_book.surya_setup import (SuryaOcrInstaller,
    windows_llama_asset, windows_llama_dir)
from telugu_book.web import INDEX_HTML

ROOT = Path(__file__).resolve().parents[1]

class WindowsSuryaAutoInstallTests(unittest.TestCase):
    def test_stamp_and_no_manual_step(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        src = (ROOT/"src/telugu_book/surya_setup.py").read_text()
        self.assertNotIn("llama-server.exe was not found", src)
        self.assertNotIn("Follow WINDOWS.md", src)
        self.assertIn("ggml.llamacpp", src)
        win = (ROOT/"WINDOWS.md").read_text()
        self.assertIn("one click, nothing manual", win)
        self.assertNotIn("C:\\Program Files\\llama.cpp", win)
        self.assertIn("no manual step", INDEX_HTML)
        self.assertNotIn("Install Surya OCR on this Mac", INDEX_HTML)

    def test_asset_picker_cpu_arch_official_only(self):
        rels = [{"assets": [
            {"name": "llama-b1-bin-win-cuda-12.4-x64.zip",
             "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b1/x.zip"},
            {"name": "llama-b1-bin-win-cpu-x64.zip",
             "browser_download_url": "https://evil.example/x.zip"},
            {"name": "llama-b2-bin-win-cpu-arm64.zip",
             "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b2/a.zip"},
            {"name": "llama-b2-bin-win-cpu-x64.zip",
             "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b2/x.zip"}]}]
        self.assertEqual(windows_llama_asset(rels, "AMD64")[0],
                         "llama-b2-bin-win-cpu-x64.zip")
        self.assertEqual(windows_llama_asset(rels, "ARM64")[0],
                         "llama-b2-bin-win-cpu-arm64.zip")
        self.assertEqual(str(windows_llama_dir({"LOCALAPPDATA": r"C:\Users\s\AppData\Local"})),
                         r"C:\Users\s\AppData\Local/llama.cpp")

    def _run(self, downloader, runner, which=lambda n: None):
        states = [{"surya_cli": False, "llama_server": False,
                   "model_cached": False, "ready": False}]
        def status():
            return dict(states[-1])
        def run(argv, timeout, on_line):
            code = runner(argv, timeout, on_line)
            if "surya-ocr" in argv:
                states.append({"surya_cli": True, "llama_server": True,
                               "model_cached": True, "ready": True})
            return code
        with tempfile.TemporaryDirectory() as t:
            inst = SuryaOcrInstaller(
                runner=run, status_provider=status, which=which,
                python_executable=r"C:\app\.venv\Scripts\python.exe",
                verifier=lambda: "Surya OCR verification 123",
                platform="win32", llama_downloader=downloader,
                llama_dir=Path(t)/"llama.cpp")
            ok, _ = inst.start(); self.assertTrue(ok)
            return inst.wait(10)

    def test_windows_one_click_download_pip_model(self):
        calls = []
        def downloader(dest):
            dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
            exe = dest/"llama-server.exe"; exe.write_bytes(b"MZ")
            calls.append(("download", str(dest))); return exe
        def runner(argv, timeout, on_line):
            calls.append(argv); on_line("ok"); return 0
        st = self._run(downloader, runner)
        self.assertEqual(st["status"], "succeeded", st)
        self.assertEqual(calls[0][0], "download")
        self.assertTrue(any(a[-1] == "--version" for a in calls[1:]
                            if isinstance(a, list)))
        self.assertTrue(any("surya-ocr" in a for a in calls
                            if isinstance(a, list)))
        self.assertIn("verified", st["message"])

    def test_windows_download_fail_winget_fallback(self):
        calls = []
        def downloader(dest): raise OSError("network down")
        def runner(argv, timeout, on_line):
            calls.append(argv)
            return 0
        # winget success but status never shows llama -> clear failure,
        # no manual instruction
        st = self._run(downloader, runner,
                       which=lambda n: r"C:\Windows\winget.exe")
        self.assertEqual(st["status"], "failed", st)
        self.assertTrue(any("ggml.llamacpp" in a for a in calls))
        self.assertIn("click Install Surya OCR again", st["next_step"])
        self.assertNotIn("WINDOWS.md", st["next_step"])
        self.assertNotIn("Program Files", st["next_step"])

if __name__ == "__main__":
    unittest.main()
