import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from telugu_book import APP_BUILD
import telugu_book.vision_ocr as vo
from telugu_book.platform_support import device_name, firewall_hint
from telugu_book.surya_setup import SuryaOcrInstaller
from telugu_book.web import INDEX_HTML

ROOT = Path(__file__).resolve().parents[1]
BIG = b"x" * 1_000_001

class WindowsSuryaModelCacheV54Tests(unittest.TestCase):
    def test_stamp_and_wording(self):
        self.assertEqual(APP_BUILD,
                         "2026-12-28.54-windows-surya-model-cache")
        self.assertEqual(device_name("win32"), "this Windows PC")
        self.assertEqual(device_name("darwin"), "this Mac")
        self.assertIn("Windows Firewall", firewall_hint("win32"))
        self.assertNotIn("on this Mac", INDEX_HTML)
        web = (ROOT/"src/telugu_book/web.py").read_text()
        self.assertIn("device_name()", web)
        self.assertNotIn("web UI on this Mac", web)

    def test_gguf_repo_cache_windows_paths(self):
        # .53 looked for models--...-2.5; real repo has -gguf suffix
        with tempfile.TemporaryDirectory() as t:
            snap = (Path(t)/"models--datalab-to--surya-ocr-2.5-gguf"
                    /"snapshots"/"abc"); snap.mkdir(parents=True)
            (snap/"surya-2.5.gguf").write_bytes(BIG)
            with patch.dict(os.environ, {"HUGGINGFACE_HUB_CACHE": t}):
                self.assertTrue(vo._surya_model_cached())
        # Windows LOCALAPPDATA hub + blobs layout
        with tempfile.TemporaryDirectory() as t:
            blobs = (Path(t)/"huggingface"/"hub"
                     /"models--datalab-to--surya-ocr-2.5-gguf"/"blobs")
            blobs.mkdir(parents=True)
            (blobs/"deadbeef").write_bytes(BIG)
            env = {"LOCALAPPDATA": t, "HUGGINGFACE_HUB_CACHE": "",
                   "HF_HUB_CACHE": "", "HF_HOME": ""}
            with patch.dict(os.environ, env):
                self.assertTrue(vo._surya_model_cached())

    def test_incomplete_partial_not_cached(self):
        with tempfile.TemporaryDirectory() as t:
            blobs = (Path(t)/"models--datalab-to--surya-ocr-2.5-gguf"
                     /"blobs"); blobs.mkdir(parents=True)
            (blobs/"abc.incomplete").write_bytes(BIG)
            (blobs/"tiny").write_bytes(b"x")
            with patch.dict(os.environ, {"HUGGINGFACE_HUB_CACHE": t}):
                self.assertFalse(vo._surya_model_cached())

    def test_temp_cleanup_errors_ignored(self):
        for fn in ("vision_ocr.py", "docx_book.py", "typed_docx.py"):
            src = (ROOT/"src/telugu_book"/fn).read_text()
            self.assertIn("ignore_cleanup_errors=True", src, fn)
            self.assertNotIn("TemporaryDirectory() as", src, fn)

    def test_installer_downloads_model_explicitly(self):
        calls = []
        states = [{"surya_cli": True, "llama_server": True,
                   "model_cached": False, "ready": False}]
        def status(): return dict(states[-1])
        def runner(argv, timeout, on_line):
            calls.append(argv); on_line("ok")
            if "-c" in argv:  # explicit hf download
                states.append({"surya_cli": True, "llama_server": True,
                               "model_cached": True, "ready": True})
            return 0
        inst = SuryaOcrInstaller(
            runner=runner, status_provider=status,
            which=lambda n: None,
            python_executable=r"C:\app\.venv\Scripts\python.exe",
            verifier=lambda: "Surya OCR verification 123",
            platform="win32")
        ok, _ = inst.start(); self.assertTrue(ok)
        st = inst.wait(10)
        self.assertEqual(st["status"], "succeeded", st)
        dl = [a for a in calls if "-c" in a]
        self.assertEqual(len(dl), 1)
        self.assertIn("datalab-to/surya-ocr-2.5-gguf", dl[0][-1])
        self.assertIn("surya-2.5-mmproj.gguf", dl[0][-1])

if __name__ == "__main__":
    unittest.main()
