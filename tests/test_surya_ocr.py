import unittest
from unittest.mock import patch
from telugu_book.surya_setup import SuryaOcrInstaller
from telugu_book.web import _options_from, INDEX_HTML

class SuryaTests(unittest.TestCase):
    def test_installer_brew_pip_verify(self):
        calls=[]; states=[{"surya_cli":False,"llama_server":False,"model_cached":False,"ready":False},
                        {"surya_cli":False,"llama_server":True,"model_cached":False,"ready":False},
                        {"surya_cli":True,"llama_server":True,"model_cached":True,"ready":True}]
        def status(): return states[min(len(calls),2)] if calls else states[0]
        def runner(argv,timeout,on_line): calls.append(argv); on_line("ok"); return 0
        inst=SuryaOcrInstaller(runner=runner,status_provider=status,
            which=lambda n:"/opt/homebrew/bin/brew",python_executable="/venv/bin/python",
            verifier=lambda:"Surya OCR verification 123")
        ok,_=inst.start(); self.assertTrue(ok); st=inst.wait(5)
        self.assertEqual(st["status"],"succeeded",st)
        self.assertEqual(calls[0][-2:],["install","llama.cpp"])
        self.assertIn("surya-ocr",calls[1])
    def test_default_surya_when_installed(self):
        with patch("telugu_book.web.surya_available",return_value=True):
            o=_options_from({"conversion_mode":"telugu-text","scanned_ocr_language":"telugu"})
        self.assertTrue(o["surya_ocr"])
    def test_ui_installer_visible(self):
        self.assertIn("Install Surya OCR",INDEX_HTML)
        self.assertIn("scannedSurya",INDEX_HTML)
        self.assertIn("pages 1, 2, 5, 51",INDEX_HTML)
if __name__=="__main__": unittest.main()

import json, tempfile
from pathlib import Path
from telugu_book.vision_ocr import _parse_surya_results

class SuryaResultsParserTests(unittest.TestCase):
    def test_results_surya_page_json(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)/"results"/"surya"/"page"; d.mkdir(parents=True)
            (d/"results.json").write_text(json.dumps({"page":{"blocks":[
                {"reading_order":1,"html":"<p>second</p>"},
                {"reading_order":0,"html":"<p>Surya OCR verification 123</p>"},
                {"reading_order":2,"html":"<p>skip</p>","skipped":True}]}}))
            text=_parse_surya_results(t)
            self.assertIn("Surya OCR verification 123",text)
            self.assertLess(text.index("Surya"),text.index("second"))
            self.assertNotIn("skip",text)
    def test_html_fallback(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)/"results"/"surya"/"page"; d.mkdir(parents=True)
            (d/"page.html").write_text("<p>hello <b>telugu</b></p>")
            self.assertIn("hello",_parse_surya_results(t))
    def test_md_fallback_and_empty(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(_parse_surya_results(t),"")
            d=Path(t)/"results"/"surya"/"page"; d.mkdir(parents=True)
            (d/"page.md").write_text("markdown text")
            self.assertIn("markdown text",_parse_surya_results(t))
    def test_verify_warning_when_model_cached(self):
        st={"surya_cli":True,"llama_server":True,"model_cached":True,"ready":True}
        def boom(): raise RuntimeError("Force-killed llama-server")
        inst=SuryaOcrInstaller(runner=lambda *a,**k:0,status_provider=lambda:dict(st),
            which=lambda n:"/bin/brew",python_executable="/venv/bin/python",verifier=boom)
        ok,_=inst.start(); self.assertTrue(ok); s=inst.wait(5)
        self.assertEqual(s["status"],"succeeded",s)
        self.assertIn("cached",s["message"])

import os, time
from unittest.mock import patch as _patch
import telugu_book.vision_ocr as _vo

class SuryaStatusInstantTests(unittest.TestCase):
    def setUp(self): _vo.invalidate_surya_status()
    def tearDown(self): _vo.invalidate_surya_status()
    def test_no_rglob_and_known_model_path(self):
        import inspect
        src = inspect.getsource(_vo._surya_model_cached)
        self.assertNotIn(".rglob(", src)
        with tempfile.TemporaryDirectory() as t:
            snap = (Path(t)/"models--datalab-to--surya-ocr-2.5-gguf"
                    /"snapshots"/"abc"); snap.mkdir(parents=True)
            (snap/"surya-2.5.gguf").write_bytes(b"x"*1_000_001)
            with _patch.dict(os.environ,
                             {"HUGGINGFACE_HUB_CACHE": t}):
                self.assertTrue(_vo._surya_model_cached())
    def test_status_cached_30s_and_force(self):
        calls = []
        def fake_cached(): calls.append(1); return False
        with _patch.object(_vo, "_surya_model_cached", fake_cached), \
             _patch.object(_vo, "_find_surya_cli", lambda: None), \
             _patch.object(_vo, "_find_llama_server", lambda: None):
            a = _vo.surya_status(); b = _vo.surya_status()
            self.assertEqual(len(calls), 1)
            self.assertEqual(a, b); self.assertIn("checked_ms", a)
            _vo.surya_status(force=True)
            self.assertEqual(len(calls), 2)
    def test_ui_instant_check_timeout_retry(self):
        self.assertIn("checkSuryaStatus(false);health()", INDEX_HTML)
        self.assertIn("AbortController", INDEX_HTML)
        self.assertIn("Retry check", INDEX_HTML)
        self.assertIn("timed out after 5 seconds", INDEX_HTML)
        self.assertNotIn('id="installSuryaOcrTop" type="button" '
                         'style="margin-top:10px;font-size:16px;'
                         'padding:10px 20px" disabled', INDEX_HTML)
