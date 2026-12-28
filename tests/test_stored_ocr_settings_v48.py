"""Build .48: stored OCR settings must survive Resume renormalisation.

_options_from's telugu-text defaults checked only this call's
fields, but _config_from_options and _process renormalise with
fields={} + existing=stored options.  So on every run a stored
ocr_correction=True (scanned UI default: "Constrained correction
gemma4:31b -- keep ticked with Surya + Vision voting") was
silently forced OFF in the pipeline config -- constrained
correction never ran -- and then saved back as False; stored
Vision/Surya explicitly unticked were silently forced back ON.
Explicit now means fields OR stored job options; creation
defaults are unchanged.
"""
import unittest
from pathlib import Path
from unittest import mock

from telugu_book import APP_BUILD
from telugu_book.web import _config_from_options, _options_from

EXISTING = {
    "conversion_mode": "telugu-text",
    "scanned_ocr_language": "telugu",
    "scanned_source_kind": "printed",
    "scanned_outputs": ["searchable", "typed_pdf", "txt"],
    "output_name": "telugu-book",
    "pages": "1-5,51,133,184,405",
    "sample": True,
    "model": "gemma4:31b",
    "vision_model": "gemma4:26b",
    "surya_ocr": True,
    "ocr_correction": True,
    "correction_model": "gemma4:31b",
    "workers": 4,
    "source_language": "telugu",
    "scanned_sample_approved": True,
    "scanned_sample_gate": True,
}
SAMPLE_PAGES = "1-5,51,133,184,405"


class StoredOcrSettingsV48(unittest.TestCase):
    def test_build(self):
        self.assertEqual(
            APP_BUILD, "2026-12-28.53-windows-surya-auto-install")

    def test_stored_correction_vision_surya_preserved(self):
        # The _config_from_options / _process renormalisation path.
        opts = _options_from({}, existing=dict(EXISTING))
        self.assertTrue(opts["ocr_correction"])
        self.assertEqual(opts["vision_model"], "gemma4:26b")
        self.assertTrue(opts["surya_ocr"])
        self.assertEqual(opts["output_name"], "telugu-book")
        self.assertEqual(opts["pages"], SAMPLE_PAGES)
        # Idempotent: renormalising the result changes nothing.
        again = _options_from({}, existing=opts)
        self.assertTrue(again["ocr_correction"])
        self.assertEqual(again["vision_model"], "gemma4:26b")
        self.assertTrue(again["surya_ocr"])

    def test_pipeline_config_keeps_constrained_correction(self):
        job = {"id": "chandrika", "title": "Chandrika",
               "source_type": "upload", "options": dict(EXISTING)}
        config = _config_from_options(job, Path("/tmp/job-v48"))
        self.assertTrue(config.ocr_correction)
        self.assertEqual(config.vision_model, "gemma4:26b")
        self.assertTrue(config.surya_ocr)
        self.assertEqual(config.correction_model, "gemma4:31b")
        self.assertEqual(config.pages, SAMPLE_PAGES)
        self.assertTrue(config.sample_mode)
        self.assertEqual(config.output_name, "telugu-book")

    def test_stored_explicit_off_choices_preserved(self):
        # Vision/Surya unticked at creation must not be forced
        # back on just because Surya is installed on this Mac.
        existing = {**EXISTING, "vision_model": None,
                    "surya_ocr": False, "ocr_correction": False}
        with mock.patch("telugu_book.web.surya_available",
                        return_value=True):
            opts = _options_from({}, existing=existing)
        self.assertIsNone(opts["vision_model"])
        self.assertFalse(opts["surya_ocr"])
        self.assertFalse(opts["ocr_correction"])

    def test_resume_ui_tick_restores_correction(self):
        # A job whose stored ocr_correction was already erased to
        # False by a pre-.48 run: ticking Local-LLM OCR correction
        # in Resume settings (fields) must win and then persist.
        existing = {**EXISTING, "ocr_correction": False,
                    "pages": None, "sample": False}
        opts = _options_from(
            {"pages": SAMPLE_PAGES, "sample": True,
             "ocr_correction": True, "vision_model": "gemma4:26b",
             "model": "gemma4:31b", "workers": "4"},
            existing=existing)
        self.assertTrue(opts["ocr_correction"])
        self.assertEqual(opts["output_name"], "telugu-book")
        self.assertTrue(
            _options_from({}, existing=opts)["ocr_correction"])

    def test_creation_defaults_unchanged(self):
        with mock.patch("telugu_book.web.surya_available",
                        return_value=True):
            opts = _options_from({"conversion_mode": "telugu-text"})
        self.assertEqual(opts["vision_model"], "gemma4:26b")
        self.assertTrue(opts["surya_ocr"])
        self.assertFalse(opts["ocr_correction"])
        # Explicit creation choices still win.
        opts = _options_from({
            "conversion_mode": "telugu-text", "vision_model": "",
            "surya_ocr": False, "ocr_correction": True})
        self.assertIsNone(opts["vision_model"])
        self.assertFalse(opts["surya_ocr"])
        self.assertTrue(opts["ocr_correction"])


if __name__ == "__main__":
    unittest.main()
