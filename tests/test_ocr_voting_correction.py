import unittest
from pathlib import Path
from telugu_book import APP_BUILD
from telugu_book.ocr_voting import (ENGINE_WEIGHTS, VOTING_VERSION,
    benchmark_word_score, constrained_llm_correct, page_ocr_mode,
    split_contents_entries, validate_constrained_edits,
    vote_engine_texts)
from telugu_book.telugu_text import TYPED_RENDERER_VERSION

class VotingTests(unittest.TestCase):
    def test_build_renderer(self):
        self.assertEqual(APP_BUILD, "2026-12-28.53-windows-surya-auto-install")
        self.assertEqual(TYPED_RENDERER_VERSION, 27)
    def test_vote_majority_and_dictionary(self):
        r = vote_engine_texts({
            "surya": "శ్రీ యజుర్వేదీయ స్మృతిః ప్రయోగ చంద్రికా\nసంపన్నగర్ గుంటూరు-4",
            "vision": "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక\nసంపత్నగర్ గుంటూరు-4",
            "tesseract": "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రిక\nసంపత్నగర్ గుంటూరు-4",
        }, page_no=51)
        self.assertEqual(r["mode"], "weighted")
        self.assertIn("స్మార్తాపర", r["text"])
        self.assertIn("సంపత్నగర్", r["text"])
        self.assertGreater(r["confidence"], 0.4)
        self.assertTrue(r["corrections"])
    def test_contents_split_merged(self):
        entries = split_contents_entries(
            "iii మృతస్య పురుషస్య సర్వప్రాయశ్చిత్త విధిః 1 "
            "మృతస్య పురుషస్య సర్వప్రాయశ్చిత్తమ్ 6 "
            "సుమంగలీ ప్రాయశ్చిత్తవిధిః 8 విధవా ప్రాయశ్చిత్తమ్ 10")
        self.assertEqual(len(entries), 4)
        self.assertTrue(entries[0].endswith(" 1"))
        self.assertTrue(entries[-1].endswith(" 10"))
    def test_constrained_edits_reject_invention(self):
        text = "శ్రీ యజుర్వేదీయ స్మృతిః ప్రయోగ 2006"
        out, applied, rejected = validate_constrained_edits(text, [
            {"line": 1, "from": "స్మృతిః", "to": "స్మార్తాపర",
             "confidence": 0.95},
            {"line": 1, "from": "2006", "to": "2007",
             "confidence": 0.99},
            {"line": 1, "from": "లేని", "to": "ఉన్న",
             "confidence": 0.99},
            {"line": 1, "from": "ప్రయోగ", "to": "పూర్తిగావేరేపదం",
             "confidence": 0.99},
        ])
        self.assertIn("స్మార్తాపర", out)
        self.assertIn("2006", out)
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(rejected), 3)
    def test_constrained_llm_mock(self):
        class Fake:
            def generate(self, system, prompt, **kw):
                return ('[{"line":1,"from":"స్మృతిః",'
                        '"to":"స్మార్తాపర","confidence":0.9}]')
        r = constrained_llm_correct(
            Fake(), "శ్రీ స్మృతిః ప్రయోగ", page_no=2)
        self.assertIn("స్మార్తాపర", r["text"])
        self.assertEqual(len(r["applied"]), 1)
    def test_benchmark_score(self):
        s = benchmark_word_score({1: "శ్రీ శివాయ గురవే నమః"})
        self.assertGreater(s["dictionary"], 0.5)
        self.assertGreaterEqual(s["expected_hits"], 3)

class WeightedSuryaV28Tests(unittest.TestCase):
    """ .27 sample regressions: Tesseract dragged contents/body
    voting down and page 4 details were lost behind a marker."""
    def test_weights_and_version(self):
        self.assertEqual(ENGINE_WEIGHTS,
                         {"surya": 3.0, "vision": 2.0,
                          "tesseract": 0.5})
        self.assertEqual(VOTING_VERSION, 12)
    def test_tesseract_never_overrides_surya(self):
        base = "శ్రీ యజుర్వేదీయ స్మార్తాపర ప్రయోగ చంద్రికా గ్రంథము"
        # Tesseract alone, even with a dictionary word, loses.
        r = vote_engine_texts({
            "surya": base,
            "tesseract": "శ్రీ యజుర్వేదీయ ధర్మశాస్త్ర ప్రయోగ చంద్రికా గ్రంథము",
        }, page_no=51)
        self.assertIn("స్మార్తాపర", r["text"])
        # Surya+Vision agreement beats Tesseract dictionary word.
        r = vote_engine_texts({
            "surya": base, "vision": base,
            "tesseract": "శ్రీ యజుర్వేదీయ ధర్మశాస్త్ర ప్రయోగ చంద్రికా గ్రంథము",
        }, page_no=51)
        self.assertIn("స్మార్తాపర", r["text"])
        # Vision+Tesseract agreeing on a non-dictionary word
        # (2.5) still loses to Surya (3): no majority drag.
        r = vote_engine_texts({
            "surya": base,
            "vision": "శ్రీ యజుర్వేదీయ తప్పుపదము ప్రయోగ చంద్రికా గ్రంథము",
            "tesseract": "శ్రీ యజుర్వేదీయ తప్పుపదము ప్రయోగ చంద్రికా గ్రంథము",
        }, page_no=51)
        self.assertIn("స్మార్తాపర", r["text"])
        self.assertNotIn("తప్పుపదము", r["text"])
    def test_body_base_is_surya_lines_not_tesseract(self):
        surya = ("మృతస్య పురుషస్య సర్వప్రాయశ్చిత్త విధిః\n"
                 "అథ ప్రాయశ్చిత్తమ్ ప్రారంభః")
        r = vote_engine_texts({
            "surya": surya,
            "vision": surya,
            "tesseract": ("మృతస్య పురుషస్య సర్వప్రా యశ్చిత్త విధి\n"
                          "జంకు లైను అదనము\nమరో జంకు లైను"),
        }, page_no=51)
        self.assertEqual(r["base_engine"], "surya")
        self.assertIn("సర్వప్రాయశ్చిత్త", r["text"])
        self.assertNotIn("ప్రా యశ్చిత్త", r["text"])
        self.assertNotIn("జంకు", r["text"])
    def test_contents_surya_lines_only(self):
        surya = ("విషయసూచిక\n"
                 "మృతస్య పురుషస్య సర్వప్రాయశ్చిత్త విధిః 1\n"
                 "సుమంగలీ ప్రాయశ్చిత్తవిధిః 8\n"
                 "విధవా ప్రాయశ్చిత్తమ్ 10\n"
                 "గర్భిణీ మరణ సంస్కార ప్రయోగః 12")
        r = vote_engine_texts({
            "surya": surya,
            "vision": "విషయసూచిక\nతప్పు అంశము 99",
            "tesseract": ("మృతస్య పురుషస్య సర్వప్రా యశ్చిత్త విధి 1\n"
                          "సుమంగల్ ప్రా యశ్చిత్త 8"),
        }, page_no=5)
        self.assertEqual(r["mode"], "contents-surya")
        self.assertEqual(r["engines"], ["surya"])
        self.assertEqual(set(r["ignored_engines"]),
                         {"vision", "tesseract"})
        self.assertTrue(r["constrained_correction"])  # .29 2nd pass, expected-only
        self.assertIn("విషయసూచిక", r["text"])
        self.assertIn("సర్వప్రాయశ్చిత్త విధిః 1", r["text"])
        self.assertNotIn("ప్రా యశ్చిత్త", r["text"])
        self.assertNotIn("తప్పు", r["text"])
    def test_front_matter_surya_plus_constrained_only(self):
        surya = ("ముద్రణ: 2006\nప్రతులు: 500\n"
                 "అన్ని హక్కులు గ్రంథకర్తవి\n"
                 "ప్రాప్తి స్థానము: సంపత్నగర్, గుంటూరు-4\n"
                 "ఫోన్: 0863-2212971\nవెల: రూ.500/-\n"
                 "లక్ష్మీగణపతి ఆర్ట్ ప్రింటర్స్, బ్రాడీపేట")
        r = vote_engine_texts({
            "surya": surya,
            "vision": "ముద్రణ: 2007\nతప్పు వివరము",
            "tesseract": "ముద్రణ 2006\nపాతలు పక్షాల",
        }, page_no=4)
        self.assertEqual(r["mode"], "front-surya")
        self.assertEqual(r["engines"], ["surya"])
        self.assertTrue(r["constrained_correction"])
        for detail in ("ప్రాప్తి స్థానము", "ఫోన్", "వెల",
                       "ప్రింటర్స్", "బ్రాడీపేట"):
            self.assertIn(detail, r["text"])
        self.assertNotIn("తప్పు", r["text"])
        self.assertEqual(page_ocr_mode({"surya": surya}, 4),
                         "front-surya")
    def test_pipeline_fingerprint_and_skip_markers(self):
        root = Path(__file__).parent.parent
        pipe = (root / "src/telugu_book/pipeline.py").read_text()
        for marker in ('"voting_version": VOTING_VERSION',
                       "contents-surya", "front-surya",
                       "Vision/Tesseract skipped",
                       "weighted vote page"):
            self.assertIn(marker, pipe)
        web = (root / "src/telugu_book/web.py").read_text()
        self.assertIn('renderer_version") or 0) < 27', web)


if __name__ == "__main__":
    unittest.main()
