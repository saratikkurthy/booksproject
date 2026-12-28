import unittest
from pathlib import Path
from telugu_book import APP_BUILD
from telugu_book.ocr_voting import VOTING_VERSION, repair_dictionary_words
from telugu_book.precheck import ocr_sample_pages
from telugu_book.telugu_text import TYPED_RENDERER_VERSION
class T(unittest.TestCase):
 def test_build(self):
  self.assertEqual(APP_BUILD,"2026-12-28.53-windows-surya-auto-install")
  self.assertEqual(TYPED_RENDERER_VERSION,27); self.assertEqual(VOTING_VERSION,12)
  self.assertEqual(ocr_sample_pages(481),[1,2,3,5,51])
 def test_repairs(self):
  out,_=repair_dictionary_words("థ్‌శ్రీ శివాయ\nశ్రీయజర్చేలీయ సాల. ఏర ప్రయోగ\nమృతస్య సర్వప్రా యశ్చిత్త విధి:")
  self.assertIn("శ్రీ శివాయ",out); self.assertIn("స్మార్తాపర",out); self.assertIn("సర్వప్రాయశ్చిత్త",out)
 def test_no_sample_checkpoint(self):
  s=Path("src/telugu_book/pipeline.py").read_text()
  self.assertIn("no checkpoint reuse for sample pages",s)
  self.assertIn("forced Surya-only",s); self.assertIn("dpi=400",s)
if __name__=="__main__": unittest.main()
