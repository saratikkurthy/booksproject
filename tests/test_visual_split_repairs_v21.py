import unittest
from telugu_book.ocr_voting import VOTING_VERSION, clean_ocr_garbage_line
from telugu_book.telugu_text import TYPED_RENDERER_VERSION, repair_telugu_ocr
from telugu_book.typed_docx import _repair_printed_blocks

# .37 sample: pdftotext splits joined words; visual audit showed
# most already joined. Real: :: double colon, (సధర్మశాస్త్ర spacing.
SAMPLE = """(సధర్మశాస్త్ర, సవ్యాఖ్యాన భరద్వాజసూత్ర, బ్రహ్మమేధ సముపేతా)
వ్యయనామ సంవత్సర శ్రా వణ 2006
ప్రా ప్తి స్థా నము:: శ్రీ శివానందతీర్థస్వామి
ప్రాప్తి స్థానము:: శ్రీ శివానందతీర్థస్వామి
2/4. బ్రా డీపేట, గుంటూరు- 522 002
సుమంగలీ ప్రా యశ్చిత్తవిధిః 8
మరణసంస్కారప్రయోగ ప్రా రంభః 16
ప్రా చ్యాంగగోదానమ్ 23
షణ్ణి మిత్తప్రా యశ్చిత్తమ్ 30
దుష్టతిధిమరణప్రాయశ్చిత్తమ్ (పూర్వవత) దుష్ట గ్రహవారమరణప్రాయశ్చిత్తహోమమ్ 44
శిలాప్రతిష్ఠా పనమ్, నిత్యవిధిః 52"""
BAD = ["సధర్మశాస్త్ర", "శ్రా వణ", "స్థా నము", "::", "బ్రా డీపేట",
       "ప్రా యశ్చిత్త", "ప్రా రంభ", "ప్రా చ్యాంగ", "షణ్ణి మిత్త",
       "దుష్ట గ్రహ", "శిలాప్రతిష్ఠా పనమ్"]
GOOD = ["(స ధర్మశాస్త్ర,", "శ్రావణ", "ప్రాప్తి స్థానము: శ్రీ",
        "బ్రాడీపేట", "ప్రాయశ్చిత్తవిధిః", "ప్రారంభః",
        "ప్రాచ్యాంగగోదానమ్", "షణ్ణిమిత్తప్రాయశ్చిత్తమ్",
        "దుష్టగ్రహవార", "శిలాప్రతిష్ఠాపనమ్"]

class VisualSplitV21(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(TYPED_RENDERER_VERSION, 25)
        self.assertEqual(VOTING_VERSION, 11)
    def test_sample_repairs(self):
        out = repair_telugu_ocr(SAMPLE)
        for bad in BAD: self.assertNotIn(bad, out, (bad, out))
        for good in GOOD: self.assertIn(good, out, good)
    def test_line_and_render(self):
        self.assertEqual(clean_ocr_garbage_line("ప్రా ప్తి స్థా నము:: శ్రీ"),
                         "ప్రాప్తి స్థానము: శ్రీ")
        pages=[{"is_contents":False,"blocks":[{"kind":"verse","lines":[SAMPLE]}]}]
        out=_repair_printed_blocks(pages,"printed")[0]["blocks"][0]["lines"][0]
        for bad in BAD: self.assertNotIn(bad, out, (bad,out))
    def test_handwritten_untouched(self):
        pages=[{"is_contents":False,"blocks":[{"kind":"verse","lines":[SAMPLE]}]}]
        out=_repair_printed_blocks(pages,"handwritten")[0]["blocks"][0]["lines"][0]
        self.assertEqual(out, SAMPLE)
if __name__=="__main__": unittest.main()
