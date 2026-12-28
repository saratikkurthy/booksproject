"""Handwritten notes -> Text PDF (.31): Telugu/English/Sanskrit/Hindi."""
import unittest
from telugu_book import APP_BUILD
from telugu_book.config import Config, SCANNED_SOURCE_KINDS
from telugu_book.ocr_voting import (vote_engine_texts, weights_for,
    unclear_count, detect_page_language, validate_constrained_edits)
from telugu_book.vision_ocr import vision_prompt, _strip_prompt

CASES = {
 "telugu": ("అధ్యాయం 1 గమనికలు\n[unclear: పదం] ముఖ్యం", "అధ్యాయం 1 గమనికలు\nపదం ముఖ్యం"),
 "english": ("Chapter 1 notes\n[unclear: word] important", "Chapter 1 notes\nword important"),
 "hindi": ("अध्याय १ नोट\n[unclear: शब्द] महत्वपूर्ण", "अध्याय १ नोट\nशब्द महत्वपूर्ण"),
 "sanskrit": ("अध्यायः १ टिप्पणी\n[unclear: शब्दः] मुख्यम्", "अध्यायः १ टिप्पणी\nशब्दः मुख्यम्"),
}
class HandwrittenTests(unittest.TestCase):
 def test_build_and_kinds(self):
  self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
  self.assertEqual(SCANNED_SOURCE_KINDS, ("printed","handwritten","mixed"))
  self.assertEqual(Config().scanned_source_kind, "printed")
  with self.assertRaises(ValueError):
   Config(conversion_mode="telugu-text", scanned_source_kind="x").validate()
 def test_each_language_vision_primary_script_preserved(self):
  for lang,(vis,sur) in CASES.items():
   with self.subTest(lang=lang):
    r = vote_engine_texts({"vision":vis,"surya":sur,"tesseract":"junk junk"},
        page_no=2, source_kind="handwritten", language=lang)
    self.assertEqual(r["base_engine"], "vision")
    self.assertEqual(r["weights"], {"vision":3.0,"surya":2.0,"tesseract":0.5})
    self.assertEqual(r["unclear_count"], 1)
    self.assertEqual(r["detected_language"], lang)
    self.assertIn("[unclear:", r["text"])  # honest, not invented away
    system,prompt = _strip_prompt(lang,0,6,"handwritten")
    self.assertIn("handwritten", system)
    self.assertIn("[unclear: best-guess]", prompt)
    self.assertIn("never transliterate", prompt)
 def test_auto_detect_per_page(self):
  self.assertEqual(detect_page_language("నమస్కారం గమనిక"), "telugu")
  self.assertEqual(detect_page_language("hello notes"), "english")
  self.assertEqual(detect_page_language("नमस्ते नोट"), "hindi/sanskrit (Devanagari)")
  self.assertEqual(detect_page_language("नमस्ते","sanskrit"), "sanskrit")
 def test_mixed_weights_and_printed_unchanged(self):
  self.assertEqual(weights_for("mixed")["vision"], 2.5)
  self.assertEqual(weights_for("printed"), {"surya":3.0,"vision":2.0,"tesseract":0.5})
  r = vote_engine_texts({"surya":"శ్రీ శివాయ గురవే నమః పేజీ","vision":"శ్రీ శివాయ గురవే నమః పేజీ"},
      page_no=10, source_kind="printed", language="telugu")
  self.assertEqual(r["base_engine"], "surya")
 def test_constrained_handwriting_high_confidence_only(self):
  text = "hello wrld note"
  out,applied,rejected = validate_constrained_edits(text,
    [{"line":1,"from":"wrld","to":"world","confidence":0.8}], min_confidence=0.9)
  self.assertEqual((out,applied), (text,[])); self.assertTrue(rejected)
  out,applied,_ = validate_constrained_edits(text,
    [{"line":1,"from":"wrld","to":"world","confidence":0.95}], min_confidence=0.9)
  self.assertIn("world", out)
 def test_web_options_and_ui_visible(self):
  from telugu_book.web import INDEX_HTML, _options_from
  for lang in ("telugu","english","hindi","sanskrit","auto"):
   opts = _options_from({"conversion_mode":"telugu-text",
     "scanned_source_kind":"handwritten","scanned_ocr_language":lang})
   self.assertEqual(opts["scanned_source_kind"], "handwritten")
   self.assertEqual(opts["scanned_ocr_language"], lang)
   self.assertEqual(opts["vision_model"], "gemma4:26b")
  for label in ("Printed book","Handwritten notes","Mixed printed + handwritten",
                "Telugu (Telugu script","English (Latin script)",
                "Hindi (Devanagari script)","Sanskrit (Devanagari script)",
                "Auto — detect per page","moreScannedSourceKind"):
   self.assertIn(label, INDEX_HTML)
  # selector before Select new PDF (not buried)
  self.assertLess(INDEX_HTML.index("What are you converting?"),
                  INDEX_HTML.index("Select new PDF — Drop"))
  # compact 3-card row: small radios inside cards, labels inside, stack mobile
  for css in ('class="quality-cards kind-cards"',
              ".kind-cards{grid-template-columns:repeat(3,minmax(0,1fr))",
              ".quality-card input[type=radio]{width:18px;height:18px",
              ".quality-card>span{flex:1;min-width:0}",
              ".quality-card:has(input:checked)",
              "@media(max-width:760px){.kind-cards{grid-template-columns:1fr}}"):
   self.assertIn(css, INDEX_HTML)
 def test_unclear_count(self):
  self.assertEqual(unclear_count("[unclear] x [unclear: y]"), 2)
if __name__ == "__main__": unittest.main()
