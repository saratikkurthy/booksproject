import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from telugu_book.config import Config, normalize_scanned_outputs
from telugu_book.web import JobManager, _options_from, _default_web_options, INDEX_HTML as HTML
from telugu_book.roles import can

class AllFeaturesTests(unittest.TestCase):
    def test_defaults_unchanged_and_new_outputs(self):
        self.assertEqual(normalize_scanned_outputs(None), ("searchable","typed_pdf","txt"))
        self.assertIn("markdown", normalize_scanned_outputs(["markdown","html","audio","chapters"]))
        d=_default_web_options(); self.assertFalse(d["scanned_remove_blank"]); self.assertTrue(d["scanned_bookmarks"])
    def test_options_parse_advanced(self):
        o=_options_from({"conversion_mode":"telugu-text","scanned_ocr_language":"auto","scanned_cleanup":"bw","scanned_remove_blank":"true","scanned_outputs":"searchable,txt,markdown"})
        self.assertEqual(o["scanned_ocr_language"],"auto"); self.assertEqual(o["scanned_cleanup"],"bw"); self.assertTrue(o["scanned_remove_blank"])
    def test_ui_tabs_and_batch(self):
        for x in ["scannedFolder","Side-by-side editor","PDF tools","Search &amp; history","scannedVision","Markdown","Audio narration","Choose folder"]:
            self.assertIn(x, HTML)
    def test_history_role(self):
        self.assertFalse(can("viewer","download-history")); self.assertTrue(can("editor","download-history"))
    def test_manager_history_search_correct(self):
        with tempfile.TemporaryDirectory() as td:
            m=JobManager(Path(td), auto_start_queue=False)
            job={"id":"a"*12,"title":"Book","options":{"conversion_mode":"telugu-text","output_name":"book"}}
            m.jobs[job["id"]]=job; (m.job_dir(job["id"])/"output").mkdir(parents=True)
            m.record_download(job,"book.txt","editor")
            self.assertEqual(m.download_history()[0]["file"],"book.txt")
            verse=type("V",(),{"translation":"hello world","source_text":"hello world","source_page":1,"id":"v000001"})()
            with patch.object(m,"load_book",return_value=([], [verse], [], [])):
                self.assertEqual(m.scanned_search("hello")[0]["page"],1)
                self.assertTrue(m.scanned_correct(job,1,"hello","namaste")["saved"])
    def test_config_auto_language(self):
        c=Config(input_pdf=Path("x.pdf"),output_dir=Path("out"),conversion_mode="telugu-text",scanned_ocr_language="auto")
        c.validate(); self.assertEqual(c.ocr_langs,"tel+hin+eng")
if __name__=="__main__": unittest.main()
