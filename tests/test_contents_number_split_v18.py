import unittest
from telugu_book import APP_BUILD
from telugu_book.ocr_voting import split_contents_entries
from telugu_book.telugu_text import TYPED_RENDERER_VERSION, repair_telugu_ocr
from telugu_book.typed_docx import _expand_contents_blocks

# Exact merged contents from Sarat's .34 sample
# (enhanced-1-telugu-book-sample-fresh-typed-a2cf16a5.pdf, page iv):
# entries 16 onward rendered as one paragraph.  The checkpoint
# paragraph does not end in a digit, which is why the .34
# per-line split never fired.
EXACT = (
    "విషయసూచిక\n"
    "మృతస్య పురుషస్య సర్వప్రా యశ్చిత్త విధి:....1\n"
    "మృతస్య పురుషస్య సర్వప్రా యశిత్రమే....6\n"
    "సుమంగలీ ప్రా యశిత్రవిధి:.... 8\n"
    "విధవా ప్రా యశిత్రమే॥.... 10\n"
    "గర్భిణీ మరణ సంస్కార ప్రయోగ: ॥.... 12\n"
    "సూతికా । రజస్వలా । మరణసంస్కారప్రయోగ ప్రా రంభ: 16 "
    "మృత్తికాస్నాన సంకల్ప: మంటపారాధనం 17 ప్రా చ్యాంగగోదానమే 23\n"
    "దశదానాని, ఉత్క్రాంతి గోదానమ్ 25 తిలపాత్రదానమ్- దశ దానాని 26 "
    "కర్మమంత్రజపవిధిః - బ్రహ్మవిదః 29 షణ్ణి మిత్తప్రా యశ్చిత్తమ్ 30\n"
    "దుష్ట తిధిమరణదోషప్రా యశిత్రమే 32 ధనిష్ఠా పంచకమరణే "
    "కాంస్యపాత్రదానమ్ 33 ప్రేతవిచ్ఛిన్నాసనమ్ 34 పితృమేధ సంకల్ప: 36\n"
    "ప్రేతాలంకరణాదికం, ప్రేతహస్తసంమార్జనమ్ 41 దుష్టతిధిమరణప్రా "
    "యశిత్రమే (పూర్వవత) దుష్టగ్రహవారమరణప్రా యశిత్రహోమమే 44\n"
    "ద్విపాత్రిహాన్నక్షత్ర మరణప్రా యశ్చిత్త హోమా: ధనిష్ఠా పంచకమరణ "
    "ప్రా యశిత్రహోమా: 45 ద్విపుష్కర, త్రిపుష్కర మరణప్రా "
    "యశిత్రహోమా:\n"
    "46 దక్షిణాయనమరణే । కృష్ణపక్షమరణేచ ప్రా యశిత్రహోమా: "
    "దుష్టతిధి వారనక్షత్రయోగే । అత్రపునర్దహనమే....48\n"
    "ప్రేతస్యోపరి స్రు వాదిపాత్రక్షేపణమ్ 49\n"
    "నిత్యకర్ష, ప్రా రంభ: 51\n"
    "శిలాప్రతిష్ఠా పనమే, నిత్యవిధి: 52\n")


class ContentsNumberSplitV18(unittest.TestCase):
    def test_build(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)

    def test_exact_merged_sample_splits_per_number(self):
        entries = split_contents_entries(repair_telugu_ocr(EXACT))
        self.assertEqual(entries[0], "విషయసూచిక")
        numbered = [e for e in entries[1:]
                    if e.rstrip()[-1:].isdigit()]
        nums = [int(e.rsplit(" ", 1)[-1]) for e in numbered]
        for expected in (1, 6, 8, 10, 12, 16, 17, 23, 25, 26, 29,
                         30, 32, 33, 34, 36, 44, 45, 46, 48, 49,
                         51, 52):
            self.assertIn(expected, nums)
        # No entry may contain another entry's page number inside.
        for entry in numbered:
            body = entry.rsplit(" ", 1)[0]
            self.assertFalse(
                any(f" {n} " in f" {body} " for n in nums),
                entry)

    def test_no_final_digit_still_splits(self):
        text = ("విషయసూచిక\n"
                "మొదటి అంశం 16 రెండవ అంశం 17 మూడవ అంశం 23 "
                "నాలుగవ అంశం:")
        entries = split_contents_entries(text)
        self.assertEqual(len(entries), 5)
        self.assertTrue(entries[1].endswith("16"))
        self.assertTrue(entries[3].endswith("23"))

    def test_render_expand_merged_block(self):
        merged = ("సూతికా ప్రారంభ: 16 మృత్తికాస్నానం 17 "
                  "ప్రాచ్యాంగగోదానమ్ 23 దశదానాని 25")
        prepared = [{"is_contents": True, "blocks": [
            {"kind": "heading", "text": "విషయసూచిక", "col": 0},
            {"kind": "contents", "text": merged, "col": 0}]}]
        _expand_contents_blocks(prepared)
        blocks = prepared[0]["blocks"]
        contents = [b for b in blocks if b["kind"] == "contents"]
        self.assertEqual(len(contents), 4)
        for block, num in zip(contents, (16, 17, 23, 25)):
            self.assertTrue(block["text"].endswith(str(num)))

    def test_handwritten_preserved(self):
        for text in ("నా నోట్స్ [unclear: పదం]", "my notes 16",
                     "मेरे नोट्स", "मम टिप्पणी"):
            self.assertEqual(repair_telugu_ocr(text, "handwritten"),
                             text)


if __name__ == "__main__":
    unittest.main()
