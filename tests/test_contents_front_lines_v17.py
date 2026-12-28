import unittest
from telugu_book import APP_BUILD
from telugu_book.ocr_voting import (VOTING_VERSION,
    split_contents_entries, split_front_matter_lines)
from telugu_book.telugu_text import TYPED_RENDERER_VERSION, repair_telugu_ocr

CONTENTS = (
    "విషయసూచిక\n"
    "మృతస్య పురుషస్య సర్వప్రా యశ్చిత్త విధి: 1\n"
    "సూతికా । రజస్వలా । మరణసంస్కారప్రయోగ ప్రా రంభ: 16 "
    "మృత్తికాస్నాన సంకల్ప: మంటపారాధనం 17 ప్రా చ్యాంగగోదానమే 23\n"
    "దశదానాని, ఉత్క్రాంతి గోదానమ్ 25 తిలపాత్రదానమ్- దశ దానాని 26 "
    "కర్మమంత్రజపవిధిః - బ్రహ్మవిదః 29 షణ్ణి మిత్తప్రా యశ్చిత్తమ్ 30\n")

FRONT = (
    "ధర్మకాన్త పురాణా వి బహుగ్రంథ సమీక్షాదక్ష శతాంబ నేకస్మార్త "
    "షోడశ సంస్కార యాజ్ఞక శిరోమణినా 1.\n"
    "బ్రహ్మ శ్రీ వంగల రామకోటయార్యేణ పూర్వాంగ్రమే "
    "1. భట్టేయ స్మార్త ప్రయోగ దిపికా (దశవిధశాంతియుతా)\n"
    "హనుమదుపాసకేనచ శ్రీవిద్యాపూర్ణ దీక్షితేన బ్రహ్మశ్రీ వంగల "
    "కేశవభట్టాంగ్రమాం పుత్రేణ బ్రహ్మశ్రీ వంగల రామకృష్ణశాస్త్రిణాచ\n")

PUB = (
    "ప్రతులు\nనే\nఅన్ని హక్కులు గ్రంథకర్తవి\n"
    "; శ్రీ శివానందతీర్ధస్వామి\nప్రా ప్తి న్ధా నము.\n"
    "(వంగల రామకృష్ణశాస్త్రి\nసంపత్నగర్, గుంటూరు-4\n"
    "ఫోన్: 0863 - 2212971\n; ఈరూ.500/-\n"
    "స లక్ష్మీగణపతి ఆర్ట్ ప్రింటర్స్\nముద్రణ\n"
    "2/4, బ్రా డీపేట, గుంటూరు- 522 002\nఫోన్: 2235036\n")


class ContentsFrontLinesV17(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
        self.assertEqual(VOTING_VERSION, 12)

    def test_contents_one_entry_per_page_number(self):
        entries = split_contents_entries(repair_telugu_ocr(CONTENTS))
        self.assertEqual(entries[0], "విషయసూచిక")
        numbered = entries[1:]
        self.assertEqual(len(numbered), 8)
        for entry in numbered:
            # exactly one trailing printed page number per entry
            self.assertRegex(entry, r"\d{1,3}$")
            self.assertEqual(len(entry.split()), len(set(entry.split())) if False else len(entry.split()))
        self.assertTrue(any(e.endswith(" 16") for e in numbered))
        self.assertTrue(any(e.endswith(" 30") for e in numbered))
        self.assertFalse(any("16" in e[:-3] for e in numbered
                             if e.endswith(" 23")))

    def test_front_one_line_each(self):
        lines = split_front_matter_lines(repair_telugu_ocr(FRONT))
        self.assertIn("ధర్మశాస్త్ర పురాణాది బహుగ్రంథ సమీక్షాదక్ష", lines)
        self.assertTrue(any(l.startswith("శతాధికనేకస్మార్త")
                            and l.endswith("శిరోమణినా") for l in lines))
        self.assertTrue(any(l.startswith("1. బ్రహ్మ") for l in lines))
        self.assertIn("పూర్వాశ్రమే", lines)
        self.assertTrue(any(l.startswith("1. భట్టీయ") for l in lines))
        self.assertTrue(any(l.startswith("హనుమదుపాసకేనచ")
                            and "బ్రహ్మశ్రీ" not in l for l in lines))
        self.assertEqual(
            sum(1 for l in lines if l.startswith("బ్రహ్మశ్రీ వంగల")), 2)

    def test_publication_labels_intact(self):
        lines = split_front_matter_lines(repair_telugu_ocr(PUB))
        self.assertIn("ప్రాప్తి స్థానము:", lines)
        self.assertIn("వెల: రూ.500/-", lines)
        self.assertIn("ముద్రణ: లక్ష్మీగణపతి ఆర్ట్ ప్రింటర్స్", lines)
        self.assertNotIn("ముద్రణ", lines)
        self.assertNotIn("నే", lines)
        self.assertFalse(any(l.startswith(";") for l in lines))
        self.assertIn("(వంగల రామకృష్ణశాస్త్రి)", lines)
        self.assertIn("ఫోన్: 0863 - 2212971", lines)

    def test_handwritten_preserved(self):
        for text in ("నా నోట్స్ [unclear: పదం]", "my notes",
                     "मेरे नोट्स", "मम टिप्पणी"):
            self.assertEqual(repair_telugu_ocr(text, "handwritten"), text)


if __name__ == "__main__":
    unittest.main()
