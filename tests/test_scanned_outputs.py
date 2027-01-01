"""Scanned page UI options + selectable outputs (build .9)."""
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book import pipeline
from telugu_book.config import (Config, normalize_scanned_outputs)
from telugu_book.web import INDEX_HTML, JobManager, _options_from

PAGE = ("మొదటి అధ్యాయం\n\n"
        "ఇది తెలుగు పుస్తకంలోని మొదటి పేరా. ఇందులో చాలా పదాలు "
        "ఉన్నాయి, అవి సరిగ్గా చదవబడాలి.")


def section(view_id, next_id):
    return INDEX_HTML.split(f'id="{view_id}"')[1].split(f'id="{next_id}"')[0]


class UiTests(unittest.TestCase):
    def test_polished_page_and_defaults(self):
        page = section("view-scanned", "view-jobs")
        for text in ("scan-hero", "scannedDropzone", "Drop your scanned",
                      "scannedFileInfo", "scannedOcrLanguage",
                      "Telugu (Telugu script, default)", "Telugu + English",
                      "scannedCorrection", "quality-card",
                      "Balanced (recommended)", "outSearchable",
                      "outTxt", "outDocx", "outEpub", "outPlainPdf",
                      "outPageImages", "scannedRecent",
                      "Already scanned books"):
            self.assertIn(text, page)
        # Searchable always on (disabled), TXT default on; the rest
        # opt-in unchecked -- plain-text PDF must not return as a
        # default/confusing secondary.
        self.assertIn('id="outSearchable" checked disabled', page)
        self.assertIn('id="outTxt" checked', page)
        for opt in ("outDocx", "outEpub", "outPlainPdf", "outPageImages"):
            self.assertIn(f'id="{opt}">', page)
            self.assertNotIn(f'id="{opt}" checked', page)
        self.assertIn("not</b> same look", page)
        for text in ("scannedStatusHtml", "pagechips", "sizecards",
                     "previewbox", "renderScannedRecent",
                     "scanned_outputs:outputs",
                     "scanned_ocr_language"):
            self.assertIn(text, INDEX_HTML)


class OptionTests(unittest.TestCase):
    def test_normalize_outputs_always_searchable(self):
        self.assertEqual(normalize_scanned_outputs(None),
                         ("searchable", "typed_pdf", "txt"))
        self.assertEqual(normalize_scanned_outputs("docx,epub"),
                         ("searchable", "docx", "epub"))
        self.assertEqual(normalize_scanned_outputs(["plain_pdf"]),
                         ("searchable", "plain_pdf"))
        with self.assertRaises(ValueError):
            normalize_scanned_outputs(["bogus"])

    def test_config_language_drives_ocr_langs(self):
        for language, langs in (("telugu", "tel"), ("english", "eng"),
                                ("hindi", "hin"), ("sanskrit", "san+hin"),
                                ("telugu-english", "tel+eng")):
            config = Config(conversion_mode="telugu-text",
                            scanned_ocr_language=language)
            config.validate()
            self.assertEqual(config.ocr_langs, langs)
        with self.assertRaises(ValueError):
            Config(conversion_mode="telugu-text",
                   scanned_ocr_language="klingon").validate()

    def test_web_options_defaults_and_selection(self):
        options = _options_from({"conversion_mode": "telugu-text"})
        self.assertEqual(options["scanned_outputs"],
                         ["searchable", "typed_pdf", "txt"])
        self.assertEqual(options["scanned_ocr_language"], "telugu")
        self.assertEqual(options["ocr_langs"], "tel")
        options = _options_from({
            "conversion_mode": "telugu-text",
            "scanned_ocr_language": "english",
            "scanned_outputs": "docx,plain_pdf"})
        self.assertEqual(options["scanned_outputs"],
                         ["searchable", "docx", "plain_pdf"])
        self.assertEqual(options["ocr_langs"], "eng")
        with self.assertRaises(ValueError):
            _options_from({"conversion_mode": "telugu-text",
                           "scanned_outputs": ["bogus"]})

    def test_downloads_only_selected_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp), auto_start_queue=False)
            job = manager.create_job(
                {"conversion_mode": "telugu-text",
                 "scanned_outputs": ["docx", "plain_pdf", "epub",
                                     "page_images"]},
                {"type": "upload", "name": "scan.pdf", "title": "Scan"})
            output = manager.job_dir(job["id"]) / "output"
            output.mkdir(parents=True, exist_ok=True)
            for name in ("telugu-book-searchable-scan.pdf",
                         "telugu-book.txt", "telugu-book.docx",
                         "telugu-book-plain-text.pdf", "telugu-book.epub",
                         "telugu-book-page-images.zip"):
                (output / name).write_bytes(b"x" * 100)
            job["report"] = {"build": "2026-12-08.9-scanned-ui-outputs"}
            labels = [d["label"] for d in manager.public(job)["downloads"]]
            self.assertEqual(labels[0],
                             "Download searchable PDF (original scanned look, smaller)")
            self.assertNotIn("Plain text (TXT)", labels)  # not selected
            self.assertTrue(any("Word document" in x for x in labels))
            self.assertTrue(any("Plain-text PDF (optional" in x
                                for x in labels))
            self.assertTrue(any("EPUB" in x for x in labels))
            self.assertTrue(any("Page images" in x for x in labels))


def run_scanned(tmp, outputs=None, language="telugu", ocr_text=PAGE):
    root = Path(tmp)
    input_pdf = root / "scan.pdf"
    input_pdf.write_bytes(b"%PDF-fake")
    config = Config(input_pdf=input_pdf, output_dir=root / "output",
                    conversion_mode="telugu-text", pages="1-2",
                    ocr_correction=False, output_name="scan-text",
                    scanned_ocr_language=language,
                    scanned_outputs=outputs or ("searchable", "typed_pdf", "txt"))
    seen_langs = []

    def fake_ocr(image, langs, psm=None):
        seen_langs.append(langs)
        return ocr_text

    def fake_searchable(src, pages, out, **kwargs):
        Path(out).write_bytes(b"%PDF-searchable")
        return {"bytes": 15}

    def fake_convert(docx, pdf, font=None):
        Path(pdf).write_bytes(b"%PDF-plain")
        return Path(pdf)

    from PIL import Image
    patches = [
        mock.patch.object(pipeline, "pdf_page_count", return_value=2),
        mock.patch.object(pipeline, "_digital_text", return_value=""),
        mock.patch.object(pipeline, "render_page",
                          return_value=Image.new("RGB", (60, 80), "white")),
        mock.patch.object(pipeline, "preprocess",
                          side_effect=lambda img, split, pre: [img]),
        mock.patch.object(pipeline, "ocr_image", side_effect=fake_ocr),
        mock.patch.object(pipeline, "ocr_image_lines",
                          side_effect=lambda img, langs, **kw: []),
        mock.patch.object(pipeline, "build_searchable_pdf",
                          side_effect=fake_searchable),
        mock.patch.object(pipeline, "convert_docx_to_pdf",
                          side_effect=fake_convert),
    ]
    for patcher in patches:
        patcher.start()
    try:
        report = pipeline.run_pipeline(config)
    finally:
        for patcher in patches:
            patcher.stop()
    return root, report, seen_langs


class PipelineOutputTests(unittest.TestCase):
    def test_default_outputs_searchable_and_txt_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, report, langs = run_scanned(tmp)
            out = root / "output"
            self.assertTrue((out / "scan-text-searchable-scan.pdf").exists())
            self.assertTrue((out / "scan-text.txt").exists())
            for name in ("scan-text.docx", "scan-text.epub",
                         "scan-text-plain-text.pdf",
                         "scan-text-page-images.zip", "scan-text.pdf"):
                self.assertFalse((out / name).exists(), name)
            self.assertEqual(report["scanned_outputs"],
                             ["searchable", "typed_pdf", "txt"])
            self.assertTrue(report["preview_text"])
            self.assertEqual(len(report["page_status"]), 2)
            self.assertTrue(all(x == "tel" for x in langs))

    def test_selected_outputs_generated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, report, _ = run_scanned(
                tmp, outputs=("searchable", "docx", "epub", "plain_pdf",
                              "page_images"))
            out = root / "output"
            for name in ("scan-text-searchable-scan.pdf", "scan-text.docx",
                         "scan-text.epub", "scan-text-plain-text.pdf",
                         "scan-text-page-images.zip"):
                self.assertTrue((out / name).exists(), name)
            self.assertFalse((out / "scan-text.txt").exists())
            with zipfile.ZipFile(out / "scan-text-page-images.zip") as zf:
                self.assertEqual(sorted(zf.namelist()),
                                 ["page-0001.jpg", "page-0002.jpg"])
            with zipfile.ZipFile(out / "scan-text.epub") as zf:
                self.assertIn("mimetype", zf.namelist())
            self.assertIsNotNone(report["docx_bytes"])
            self.assertIsNotNone(report["epub_bytes"])
            self.assertIsNotNone(report["text_pdf_bytes"])

    def test_english_ocr_language(self):
        english = ("Chapter One\n\nThis is the first paragraph of the "
                   "book with plenty of English words to read.")
        with tempfile.TemporaryDirectory() as tmp:
            root, report, langs = run_scanned(
                tmp, language="english", ocr_text=english)
            self.assertTrue(all(x == "eng" for x in langs))
            self.assertEqual(report["scanned_ocr_language"], "english")
            self.assertEqual(report["unreadable_pages"], 0)
            txt = (root / "output" / "scan-text.txt").read_text(
                encoding="utf-8")
            self.assertIn("Chapter One", txt)


if __name__ == "__main__":
    unittest.main()
