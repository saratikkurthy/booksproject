import unittest
from telugu_book import APP_BUILD
from telugu_book.telugu_text import TYPED_RENDERER_VERSION
from telugu_book.ocr_voting import (VOTING_VERSION, repair_dictionary_words,
    split_contents_entries, low_confidence_words, constrained_llm_correct,
    validate_constrained_edits, vote_engine_texts)
class T(unittest.TestCase):
 def test_build(self):
  self.assertEqual(APP_BUILD,"2026-12-28.53-windows-surya-auto-install")
  self.assertEqual(TYPED_RENDERER_VERSION,27); self.assertEqual(VOTING_VERSION,12)
 def test_dictionary(self):
  out,_=repair_dictionary_words("సర్వప్రా యశిత్ర విధి గల్లణీ శ్రీసువర్ణలా కారదాగురుభ్యో")
  self.assertIn("సర్వప్రాయశ్చిత్త",out); self.assertIn("గర్భిణీ",out)
  self.assertIn("శ్రీసువర్చలా",out); self.assertIn("శారదాగురుభ్యో",out)
 def test_heading_split(self):
  e=split_contents_entries("విషయసూచిక మృతస్య పురుషస్య సర్వప్రాయశ్చిత్త విధిః 1\nవిధవా ప్రాయశ్చిత్తమ్ 10")
  self.assertEqual(e[0],"విషయసూచిక"); self.assertIn("మృతస్య",e[1]); self.assertEqual(len(e),3)
 def test_second_pass(self):
  class LLM:
   def __init__(self): self.n=0
   def generate(self,*a,**k):
    self.n+=1
    return '[]' if self.n==1 else '[{"line":1,"from":"ప్రాయశిత్ర","to":"ప్రాయశ్చిత్త","confidence":0.9}]'
  r=constrained_llm_correct(LLM(),"విధవా ప్రాయశిత్ర 10",page_no=5)
  self.assertIn("ప్రాయశ్చిత్త",r["text"]); self.assertTrue(low_confidence_words("విధవా ప్రాయశిత్ర"))
 def test_contents_expected_only(self):
  _,applied,rejected=validate_constrained_edits("విధవా ప్రాయశిత్ర 10",
   [{"line":1,"from":"ప్రాయశిత్ర","to":"అజ్ఞాతపదం","confidence":0.9}],expected_only=True)
  self.assertFalse(applied); self.assertTrue(rejected)
 def test_contents_vote_heading(self):
  text="విషయసూచిక మృతస్య పురుషస్య సర్వప్రాయశిత్ర విధిః 1\n"+"\n".join(f"విధవా ప్రాయశిత్ర {i}" for i in range(6,60,8))
  v=vote_engine_texts({"surya":text},page_no=5)
  self.assertTrue(v["text"].startswith("విషయసూచిక\n")); self.assertIn("ప్రాయశ్చిత్త",v["text"])
if __name__=="__main__": unittest.main()
