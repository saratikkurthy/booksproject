import unittest
from telugu_book.ocr_voting import VOTING_VERSION
from telugu_book.telugu_text import (
    TYPED_RENDERER_VERSION, cover_front_lines, cover_front_size,
    repair_telugu_ocr)
from telugu_book.typed_docx import _page_fit, _repair_printed_blocks

# .38 sample cover: author[:6] cut item 2's continuation
# గ్రంథకర్తృణా, which page 2 has.  Exact page-2 author lines:
AUTHOR = [
    "ధర్మశాస్త్ర పురాణాది బహుగ్రంథ సమీక్షాదక్ష",
    "శతాధికనేకస్మార్త షోడశ సంస్కార యాజ్ఞిక శిరోమణినా",
    "బ్రహ్మశ్రీ వంగల రామకోటయార్యేణ",
    "పూర్వాశ్రమే",
    "1. భట్టీయ స్మార్త ప్రయోగ దీపికా (దశవిధశాంతియుతా)",
    "2. శ్రీసువర్చలా పంచముఖ వీరాంజనేయ పూజాకల్పాద్యపూర్వ",
    "గ్రంథకర్తృణా",
    "హనుమదుపాసకేనచ శ్రీవిద్యాపూర్ణ దీక్షితేన",
    "బ్రహ్మశ్రీ వంగల కేశవభట్టాచార్యాణాం పుత్రేణ",
    "బ్రహ్మశ్రీ వంగల రామకృష్ణశాస్త్రిణాచ",
    "వర్తమాన తురీయాశ్రమే",
    "2. ప॥ ప॥ శ్రీ శివానందతీర్థస్వామిభిశ్చ",
    "సుసంగ్రథితా",
    "సంపత్నగర్, గుంటూరు-4",
    "వ్యయనామ సంవత్సర శ్రావణ 2006",
    "సర్వస్వామ్య సంకలితమ్",
]


class CoverFrontLinesV22(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
        self.assertEqual(VOTING_VERSION, 12)

    def test_cover_not_truncated(self):
        out = cover_front_lines(AUTHOR)
        self.assertGreater(len(out), 6)
        self.assertIn("గ్రంథకర్తృణా", out)
        # Item 2 kept full, followed by its continuation line.
        i = out.index(
            "2. శ్రీసువర్చలా పంచముఖ వీరాంజనేయ "
            "పూజాకల్పాద్యపూర్వ")
        self.assertEqual(out[i + 1], "గ్రంథకర్తృణా")
        self.assertIn("సంపత్నగర్, గుంటూరు-4", out)
        # Publication date/copyright stay on the title page.
        self.assertNotIn("వ్యయనామ సంవత్సర శ్రావణ 2006", out)
        self.assertNotIn("సర్వస్వామ్య సంకలితమ్", out)
        self.assertEqual(len(out), 14)

    def test_size_shrinks_not_truncates(self):
        self.assertEqual(cover_front_size(6), 11.5)
        self.assertLess(cover_front_size(14), 11.5)
        self.assertLess(cover_front_size(20),
                        cover_front_size(14))

    def test_cover_page_fits_one_page(self):
        # Full cover blocks at the shrunk size fit A4 height in
        # the fit estimator (no overflow -> no global shrink).
        blocks = [
            {"kind": "heading", "text": "శ్రీ శివాయ గురవే నమః",
             "size": 13},
            {"kind": "heading",
             "text": "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక",
             "size": 17},
            {"kind": "heading",
             "text": "(స ధర్మశాస్త్ర, సవ్యాఖ్యాన "
                     "భరద్వాజసూత్ర, బ్రహ్మమేధ సముపేతా)",
             "size": 12.5},
        ] + [{"kind": "verse", "text": l,
              "size": cover_front_size(14)}
             for l in cover_front_lines(AUTHOR)]
        page = {"blocks": blocks,
                "images": [{"w": 190, "h": 150}]}
        size, spacing = _page_fit(page, 1.0)
        self.assertGreaterEqual(size, 10.0)

    def test_stale_below_v22_hidden(self):
        from telugu_book.web import JobManager
        def job(v):
            return {"options": {"conversion_mode": "telugu-text"},
                    "report": {"typed_pdf_build":
                               {"renderer_version": v}}}
        self.assertTrue(JobManager._typed_is_stale(job(22)))
        self.assertTrue(JobManager._typed_is_stale(job(25)))
        self.assertTrue(JobManager._typed_is_stale(job(26)))
        self.assertFalse(JobManager._typed_is_stale(job(27)))

    def test_handwritten_untouched(self):
        text = "గ్రంథకర్తృణా [unclear: word]"
        self.assertEqual(
            repair_telugu_ocr(text, "handwritten"), text)
        pages = [{"is_contents": False, "blocks": [
            {"kind": "verse", "lines": [text]}]}]
        out = _repair_printed_blocks(pages, "handwritten")
        self.assertEqual(
            out[0]["blocks"][0]["lines"][0], text)


if __name__ == "__main__":
    unittest.main()
