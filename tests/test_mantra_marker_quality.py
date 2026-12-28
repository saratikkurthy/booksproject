import unittest
from telugu_book import APP_BUILD
from telugu_book.prose_text import (choose_cleaner_ocr, clean_ocr_fragments,
 repair_mantra_ocr, repair_unclear_markers, ocr_candidate_score)
class T(unittest.TestCase):
 def test_build(self): self.assertEqual(APP_BUILD,"2026-12-28.53-windows-surya-auto-install")
 def test_archive_wins_local_fragments(self):
  local="नीचे लिखा मन्त्र पढ़कर आचमन करे।\nटी\nो\nBie CI 57 ## सूर्यश्च मा मन्युश्च रक्षन्ताम्॥"
  arch="नीचे लिखा मन्त्र पढ़कर आचमन करे। सूर्यश्च मा मन्युश्च मन्युपतयश्च पापेभ्यो रक्षन्ताम्॥"
  chosen,src,ls,ars=choose_cleaner_ocr(local,arch,"hindi","auto")
  self.assertEqual(src,"archive"); self.assertNotIn("टी",chosen)
 def test_clean_fragments_mantra_repairs(self):
  t=clean_ocr_fragments("टी\nो\nअमुकगोत्रोत्पन्नोऽसुकशर्माहं कर्म क्रिष्ये॥\n३ wd सत्यं चाभीद्धात्तपसोऽध्यजायत। ततो राज्यजायत।")
  self.assertNotIn("टी",t); self.assertIn("ऽमुकशर्माहं",t); self.assertIn("करिष्ये",t)
  self.assertIn("ऋतं च सत्यं",t); self.assertIn("रात्र्यजायत",t)
 def test_marker_cap_readable(self):
  src="सूर्यश्च मा मन्युश्च मन्युपतयश्च मन्युकृतेभ्यः पापेभ्यो रक्षन्ताम्॥"
  out=repair_unclear_markers("[అస్పష్టంగా ఉంది] సూర్యశ్చ [అస్పష్టంగా ఉంది] మా",src,"hindi")
  self.assertNotIn("అస్పష్టంగా",out)
 def test_score_penalizes_junk(self):
  clean="सूर्यश्च मा मन्युश्च मन्युपतयश्च पापेभ्यो रक्षन्ताम्॥"
  junk=clean+" Bie CI 57 ## टी\nो"
  self.assertLess(ocr_candidate_score(junk),ocr_candidate_score(clean))
if __name__=="__main__": unittest.main()
