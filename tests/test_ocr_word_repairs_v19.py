import unittest
from telugu_book.ocr_voting import VOTING_VERSION, repair_dictionary_words
from telugu_book.telugu_text import TYPED_RENDERER_VERSION, repair_telugu_ocr
from telugu_book.typed_docx import _repair_printed_blocks

SAMPLE = """శ్రీ యజుర్వేదీయ స్నార్తా ల ప్రయోగ చంద్రికా
శ్రీ యజుర్వేదీయ స్మార్తా పర ప్రయోగ చంద్రిక
(స ధర్మశాస్త్ర. సవ్యాఖ్యాన భరద్వాజసూత్ర. బ్రహ్మమేధ సమువీతా)
బ్రహ్మశ్రీ వంగర రామకోటయార్యేణ
పూర్వాల శ్రమే
2. శ్రీసువర్చలా పంచముఖ వీరాంజనేయ పూజాకల్మాద్యపూర్వ గ్రంథకర్తు ణా
బ్రహ్మశ్రీ వంగల కేశవభట్టా ల ర్యాణాం పుత్రేణ
వర్తమాన తురీయాల శ్రమే
ప్రా త్య స్థా నము: శ్రీ శివానందతీర్థస్వామి
మృతస్య పురుషస్య సర్వప్రా యశ్చిత్త విధి: 1
మృతస్య పురుషస్య సర్వప్రా యశిత్రమే 6
సుమంగలీ ప్రా యశిత్రవిధి: 8
విధవా ప్రా యశిత్రమే 10
మరణసంస్కారప్రయోగ ప్రా రంభ: 16
ప్రా చ్యాంగగోదానమే 23
షణ్ణి మిత్తప్రా యశ్చిత్తమ్ 30
ద్విపాత్రిహాన్నక్షత్ర మరణప్రా యశ్చిత్త హోమా: 45
నిత్యకర్ష, ప్రా రంభ: 51
వానిోదకం, తిలోదక, తిలోదకధారాదత్తం 53"""
BAD = ["స్నార్తా","స్మార్తా పర","సమువీతా","వంగర","పూర్వాల","పూజాకల్మా",
       "గ్రంథకర్తు","తురీయాల","ప్రా త్య","యశిత్ర","ప్రా రంభ","ప్రా చ్యాంగ",
       "షణ్ణి మిత్త","నిత్యకర్ష","వానిోదకం","కేశవభట్టా ల"]
GOOD = ["స్మార్తాపర","సముపేతా","వంగల","పూర్వాశ్రమే","పూజాకల్పాద్యపూర్వ",
        "గ్రంథకర్తృణా","కేశవభట్టాచార్యాణాం","తురీయాశ్రమే",
        "ప్రాప్తి స్థానము:","సర్వప్రాయశ్చిత్త విధిః","సర్వప్రాయశ్చిత్తమ్",
        "ప్రాయశ్చిత్తవిధిః","ప్రారంభః","ప్రాచ్యాంగగోదానమ్",
        "షణ్ణిమిత్తప్రాయశ్చిత్తమ్","నిత్యకర్మ","వాసోదకం"]

class WordRepairsV19(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(TYPED_RENDERER_VERSION, 25)
        self.assertEqual(VOTING_VERSION, 11)
    def test_sample_errors_repaired(self):
        out = repair_telugu_ocr(SAMPLE)
        for bad in BAD: self.assertNotIn(bad, out, bad)
        for good in GOOD: self.assertIn(good, out, good)
    def test_render_defence_and_handwritten_preserved(self):
        pages=[{"blocks":[{"kind":"contents","text":"సుమంగలీ ప్రా యశిత్రవిధి: 8"}]}]
        _repair_printed_blocks(pages, "printed")
        self.assertIn("ప్రాయశ్చిత్తవిధిః", pages[0]["blocks"][0]["text"])
        hw=[{"blocks":[{"kind":"verse","text":"సుమంగలీ ప్రా యశిత్రవిధి: [unclear: x]"}]}]
        _repair_printed_blocks(hw, "handwritten")
        self.assertIn("ప్రా యశిత్ర", hw[0]["blocks"][0]["text"])
        self.assertIn("[unclear: x]",
                      repair_telugu_ocr(hw[0]["blocks"][0]["text"],
                                        "handwritten"))
if __name__ == "__main__":
    unittest.main()
