import unittest
from telugu_book.ocr_voting import VOTING_VERSION
from telugu_book.telugu_text import TYPED_RENDERER_VERSION, repair_telugu_ocr
from telugu_book.typed_docx import _expand_contents_blocks, _repair_printed_blocks

# Exact .36 sample lines, in BOTH forms: pdftotext-split form and
# the joined-wrong checkpoint form actually stored (visual audit).
SPLIT = """శ్రీ యజుర్వేదీయ స్మార్తా పర ప్రయోగ చంద్రిక
శ్రీ యజుర్వేదీయ స్నార్తా ల ప్రయోగ చంద్రికా
2. శ్రీసువర్చలా పంచముఖ వీరాంజనేయ పూజాకల్పాద్యపూర్వ గ్రంథకర్తు ణా
బ్రహ్మశ్రీ వంగల కేశవభట్టా ల ర్యాణాం పుత్రేణ
ప్రా త్య స్థా నము: శ్రీ శివానందతీర్థస్వామి
మృతస్య పురుషస్య సర్వప్రా యశ్చిత్త విధిః 1
మరణసంస్కారప్రయోగ ప్రా రంభ: 16
ప్రా చ్యాంగగోదానమే 23
షణ్ణి మిత్తప్రా యశ్చిత్తమ్ 30
వ్యయనామ సంవత్సర శ్రా వణ 2006
2/4. ట్రా డీపేట, గుంటూరు- 522 002"""
JOINED = """శ్రీ యజుర్వేదీయ స్నార్తాల ప్రయోగ చంద్రికా
2. శ్రీసువర్చలా పంచముఖ వీరాంజనేయ పూజాకల్పాద్యపూర్వ గ్రంథకర్తుణా
బ్రహ్మశ్రీ వంగల కేశవభట్టాల ర్యాణాం పుత్రేణ
ప్రాత్య స్థానము: శ్రీ శివానందతీర్థస్వామి
ప్రాచ్యాంగగోదానమే 23
శిలాప్రతిష్ఠాపనమే, నిత్యవిధిః 52
2/4. ట్రాడీపేట, గుంటూరు- 522 002"""
BAD = ["స్మార్తా పర", "స్నార్తా", "గ్రంథకర్తు", "కేశవభట్టాల",
       "కేశవభట్టా ల", "ప్రా త్య", "ప్రాత్య", "ప్రా యశ్చిత్త",
       "ప్రా రంభ", "ప్రా చ్యాంగ", "గోదానమే", "షణ్ణి మిత్త",
       "శ్రా వణ", "ట్రా డీపేట", "ట్రాడీపేట", "పనమే"]
GOOD = ["స్మార్తాపర", "గ్రంథకర్తృణా", "కేశవభట్టాచార్యాణాం",
        "ప్రాప్తి స్థానము:", "సర్వప్రాయశ్చిత్త విధిః", "ప్రారంభః",
        "ప్రాచ్యాంగగోదానమ్", "షణ్ణిమిత్తప్రాయశ్చిత్తమ్", "శ్రావణ",
        "బ్రాడీపేట"]

class JoinedRepairsV20(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(TYPED_RENDERER_VERSION, 24)
        self.assertEqual(VOTING_VERSION, 11)
    def test_split_and_joined_forms_repaired(self):
        for sample in (SPLIT, JOINED):
            out = repair_telugu_ocr(sample)
            for bad in BAD:
                self.assertNotIn(bad, out, (bad, out))
        out = repair_telugu_ocr(SPLIT + "\n" + JOINED)
        for good in GOOD:
            self.assertIn(good, out, good)
        self.assertIn("శిలాప్రతిష్ఠాపనమ్", out)
    def test_render_repairs_cover_front_contents(self):
        pages = [
            {"is_contents": False, "blocks": [
                {"kind": "heading",
                 "text": "శ్రీ యజుర్వేదీయ స్నార్తాల ప్రయోగ చంద్రికా"},
                {"kind": "verse", "lines": [
                    "బ్రహ్మశ్రీ వంగల కేశవభట్టాల ర్యాణాం పుత్రేణ"]}]},
            {"is_contents": True, "blocks": [
                {"kind": "contents",
                 "text": "ప్రా చ్యాంగగోదానమే 23 షణ్ణి మిత్తప్రా యశ్చిత్తమ్ 30"}]},
        ]
        pages = _expand_contents_blocks(pages)
        pages = _repair_printed_blocks(pages, "printed")
        flat = str(pages)
        for bad in ("స్నార్తాల", "కేశవభట్టాల", "ప్రా చ్యాంగ",
                    "షణ్ణి మిత్త", "ప్రా యశ్చిత్త", "గోదానమే"):
            self.assertNotIn(bad, flat, bad)
        for good in ("స్మార్తాపర", "కేశవభట్టాచార్యాణాం",
                     "ప్రాచ్యాంగగోదానమ్", "షణ్ణిమిత్తప్రాయశ్చిత్తమ్"):
            self.assertIn(good, flat, good)
    def test_handwritten_untouched(self):
        hw = [{"is_contents": False, "blocks": [
            {"kind": "verse", "text": "స్నార్తాల [unclear: x]"}]}]
        _repair_printed_blocks(hw, "handwritten")
        self.assertIn("స్నార్తాల", hw[0]["blocks"][0]["text"])
        self.assertIn("[unclear: x]", hw[0]["blocks"][0]["text"])
if __name__ == "__main__":
    unittest.main()
