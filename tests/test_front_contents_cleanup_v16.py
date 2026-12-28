import unittest
from telugu_book import APP_BUILD
from telugu_book.ocr_voting import (VOTING_VERSION, repair_dictionary_words,
    split_contents_entries, split_front_matter_lines, vote_engine_texts)
from telugu_book.telugu_text import TYPED_RENDERER_VERSION, repair_telugu_ocr

class FrontContentsCleanup(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
        self.assertEqual(VOTING_VERSION, 12)
    def test_garbage_stripped(self):
        self.assertEqual(repair_dictionary_words("థ్‌శ్రీ శివాయ గురవే నమః")[0],
                         "శ్రీ శివాయ గురవే నమః")
        self.assertEqual(repair_dictionary_words("'ఈ/")[0], "")
        self.assertTrue(repair_dictionary_words(
            "_ శ్రీ యజుర్వేదీయ స్మార్తా పర ప్రయోగ చంద్రికా")[0]
            .startswith("శ్రీ యజుర్వేదీయ స్మార్తాపర"))
        self.assertIn("శివానందతీర్థస్వామిభిశ్చ", repair_dictionary_words(
            "2. ప॥। ప॥ శ్రీ శివా£. నందతీర్థస్వామిభిశ్చ")[0])
        self.assertEqual(repair_dictionary_words("సుసం[గ్రధితా")[0], "సుసంగ్రథితా")
    def test_merged_front_split(self):
        lines = split_front_matter_lines(
            "(స ధర్మశాస్త్ర, సవ్యాఖ్యాన భరద్వాజసూత్ర, బ్రహ్మమేధ సముపేతా) "
            "ధర్మశాస్త్ర పురాణా౨_. ది బహుగ్రంథ సమీక్షాదక్ష శతా.\n"
            "నేకస్మార్త షోడశ సంస్కార యాజ్ఞిక శిరోమణినా\n"
            "పూర్వాశ్రమే. శ్రమే")
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[2].startswith("శతాధికనేకస్మార్త"))
        self.assertEqual(lines[3], "పూర్వాశ్రమే")
        self.assertNotIn("పురాణాది ది", " ".join(lines))
    def test_contents_terms(self):
        out = repair_dictionary_words(
            "మృతస్య పురుషస్య సర్వప్రా యశిత్రమే 6\n"
            "ప్రా చ్యాంగగోదానమే 23\nఅలపాత్రదానమే- దశ దానాని 26\n"
            "వాన���ోదకం, తిలోదక, తిలోదకధారాదత్తం 53")[0]
        self.assertIn("సర్వప్రాయశ్చిత్తమ్", out)
        self.assertIn("ప్రాచ్యాంగగోదానమ్", out)
        self.assertIn("తిలపాత్రదానమ్", out)
        self.assertIn("వాసోదకం, తిలోదకం", out)
        entries = split_contents_entries(
            "దుష్టతిధిమరణప్రాయశ్చిత్తమ్ (పూర్వవత) దుష్టగ్రహవారమరణప్రాయశ్చిత్తహోమమ్ 44")
        self.assertEqual(len(entries), 2)
    def test_handwritten_preserved(self):
        # .31 languages: no printed dictionary repair on handwriting.
        for lang, text in [("telugu", "నా నోట్స్ [unclear: పదం]"),
                           ("english", "my notes [unclear: word]"),
                           ("hindi", "मेरे नोट्स"), ("sanskrit", "मम टिप्पणी")]:
            self.assertEqual(repair_telugu_ocr(text, "handwritten"), text)
            r = vote_engine_texts({"vision": text}, page_no=2,
                                  source_kind="handwritten", language=lang)
            self.assertEqual(r["text"], text)
            self.assertEqual(r["weights"]["vision"], 3.0)
if __name__ == "__main__":
    unittest.main()
