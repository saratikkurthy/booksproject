import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.studio3 import (
    audio_sync_manifest,
    auto_repair_plan,
    concordance,
    duplicate_verses,
    field_confidence_dashboard,
    ocr_engine_compare,
    pronunciation_glossary,
    quiz_export,
    readability_report,
    separation_override,
    separation_report,
    study_questions,
    summary_levels,
    table_figure_report,
    transliterate_schemes,
    transliteration_export,
)

LONG_TELUGU = ("ధర్మము మానవ జీవితానికి ఆధారము అని ఈ శ్లోకము స్పష్టముగా "
               "చెప్పుచున్నది మరియు దానిని ఆచరించుట వలన శాంతి లభించును.")


def verse(number, **extra):
    data = {
        "id": f"v{number}",
        "number": number,
        "chapter_index": 1,
        "devanagari": "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः",
        "telugu": "ధర్మక్షేత్రే కురుక్షేత్రే సమవేతా యుయుత్సవః",
        "source_text": "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः",
        "translation": LONG_TELUGU,
        "pratipadartha": [
            {"word": "ధర్మక్షేత్రే", "meaning": "ధర్మక్షేత్రమునందు"},
            {"word": "కురుక్షేత్రే", "meaning": "కురుక్షేత్రమునందు"},
        ],
        "tatparyam": LONG_TELUGU,
        "summary": LONG_TELUGU,
        "vivaranam": LONG_TELUGU + " " + LONG_TELUGU,
        "bhavam": LONG_TELUGU + " " + LONG_TELUGU,
        "note": "",
        "speaker_devanagari": "",
        "speaker_telugu": "",
        "kind": "verse",
        "status": "done",
        "quality_flags": [],
        "source_page": 1,
    }
    data.update(extra)
    return data


def book():
    return [
        {"index": 1, "title": "మొదటి అధ్యాయం",
         "verses": [verse(1), verse(2)]},
        {"index": 2, "title": "రెండో అధ్యాయం",
         "verses": [verse(1, id="v101", chapter_index=2,
                          devanagari="कर्मण्येवाधिकारस्ते मा फलेषु कदाचन",
                          tatparyam="కర్మ చేయుటయందే నీకు అధికారము కలదు. "
                                    "ఫలములయందు ఎప్పుడూ లేదు.")]},
    ]


class FieldConfidenceTests(unittest.TestCase):
    def test_good_verse_scores_high_and_shape(self):
        result = field_confidence_dashboard(book())
        json.dumps(result)
        self.assertEqual(result["summary"]["verses"], 3)
        first = result["verses"][0]
        self.assertEqual((first["ref"], first["chapter"], first["number"]),
                         ("1.1", 1, 1))
        self.assertEqual(set(first["fields"]),
                         {"devanagari", "pratipadartha", "tatparyam",
                          "vivaranam", "bhavam"})
        self.assertGreaterEqual(first["overall"], 80)
        self.assertIn("tatparyam", result["summary"]["by_field"])

    def test_missing_placeholder_wrong_script_flags_status(self):
        chapters = [{"index": 1, "verses": [verse(
            1, devanagari="", source_text="", tatparyam="అర్థం తయారుకాలేదు",
            bhavam="only latin text here for bhavam field",
            quality_flags=["tatparyam placeholder meaning"],
            status="failed")]}]
        fields = field_confidence_dashboard(chapters)["verses"][0]["fields"]
        self.assertEqual(fields["devanagari"]["score"], 0)
        self.assertIn("missing", fields["devanagari"]["issues"])
        self.assertIn("placeholder", fields["tatparyam"]["issues"])
        self.assertIn("wrong_script", fields["bhavam"]["issues"])
        self.assertLess(fields["vivaranam"]["score"], 100)  # status penalty

    def test_summary_fallback_for_vivaranam_and_empty(self):
        chapters = [{"verses": [verse(1, vivaranam="", summary=LONG_TELUGU)]}]
        fields = field_confidence_dashboard(chapters)["verses"][0]["fields"]
        self.assertGreater(fields["vivaranam"]["score"], 50)
        empty = field_confidence_dashboard(None)
        self.assertEqual(empty["summary"]["verses"], 0)
        self.assertEqual(empty["summary"]["average"], 0.0)
        json.dumps(empty)

    def test_auto_repair_plan_no_mutation(self):
        chapters = [{"index": 1, "verses": [
            verse(1, tatparyam="", translation="", bhavam="చిన్నది")]}]
        original = copy.deepcopy(chapters)
        plan = auto_repair_plan(chapters, threshold=70)
        json.dumps(plan)
        self.assertEqual(chapters, original)
        fields = {item["field"] for item in plan["items"]}
        self.assertIn("tatparyam", fields)
        self.assertEqual(plan["counts"]["total"], len(plan["items"]))
        self.assertIn("Plan only", plan["note"])
        self.assertTrue(all(i["priority"] in ("high", "medium", "low")
                            for i in plan["items"]))
        self.assertEqual(auto_repair_plan([])["counts"]["total"], 0)


class OcrCompareTests(unittest.TestCase):
    def test_dict_and_list_forms(self):
        good = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः मामकाः पाण्डवाः"
        result = ocr_engine_compare({"tesseract": good,
                                     "vision": good + " च",
                                     "bad": "� � @@##"})
        json.dumps(result)
        self.assertEqual(len(result["engines"]), 3)
        self.assertEqual(len(result["pairwise"]), 3)
        pair = [p for p in result["pairwise"]
                if {p["a"], p["b"]} == {"tesseract", "vision"}][0]
        self.assertGreater(pair["similarity"], 0.9)
        self.assertAlmostEqual(pair["similarity"] + pair["diff_ratio"], 1.0)
        self.assertIn(result["best"], ("tesseract", "vision"))
        listed = ocr_engine_compare([
            {"engine": "a", "text": good, "page": 1},
            {"engine": "a", "text": good, "page": 2},
            {"engine": "b", "text": "", "page": 1}])
        self.assertEqual(listed["best"], "a")
        self.assertEqual(listed["engines"][0]["lines"], 2)
        self.assertGreater(
            listed["engines"][0]["script_counts"]["devanagari"], 0)

    def test_empty(self):
        result = ocr_engine_compare(None)
        self.assertEqual(result["engines"], [])
        self.assertIsNone(result["best"])


class SeparationTests(unittest.TestCase):
    def test_classification(self):
        chapters = [{"index": 1, "verses": [
            verse(1),
            verse(2, kind="", devanagari="अर्जुन उवाच",
                  speaker_devanagari="अर्जुन", speaker_telugu="అర్జునుడు"),
            verse(3, kind="", devanagari="इति श्रीमद्भगवद्गीतासु अध्यायः",
                  note=""),
            verse(4, kind="", devanagari="अयं भाष्यग्रन्थः विस्तरेण वदति"),
            verse(5, kind="", devanagari="[1] पादटिप्पणी अत्र"),
            verse(6, kind="prose", devanagari="कश्चित् गद्यभागः"),
        ]}]
        report = separation_report(chapters)
        json.dumps(report)
        kinds = [item["kind"] for item in report["items"]]
        self.assertEqual(kinds, ["verse", "speaker", "commentary",
                                 "commentary", "footnote", "prose"])
        self.assertEqual(report["counts"]["commentary"], 2)
        self.assertIn("అర్జునుడు", report["speakers"])
        self.assertTrue(report["items"][0]["preview"])

    def test_override_deep_copy_and_validation(self):
        chapters = book()
        changed = separation_override(chapters, "v1", "commentary", "వ్యాసుడు")
        self.assertEqual(changed[0]["verses"][0]["kind"], "commentary")
        self.assertEqual(changed[0]["verses"][0]["speaker_telugu"], "వ్యాసుడు")
        self.assertEqual(chapters[0]["verses"][0]["kind"], "verse")
        with self.assertRaises(ValueError):
            separation_override(chapters, "v1", "chapter")
        with self.assertRaises(ValueError):
            separation_override(chapters, "nope", "verse")
        self.assertEqual(separation_report([])["counts"]["verse"], 0)


class SummaryAndQuestionsTests(unittest.TestCase):
    def test_summary_levels(self):
        result = summary_levels(book())
        json.dumps(result)
        self.assertEqual(len(result["chapters"]), 2)
        self.assertEqual(result["chapters"][0]["verses"], 2)
        self.assertTrue(result["book"]["short"])
        self.assertGreaterEqual(len(result["chapters"][1]["long"]),
                                len(result["chapters"][1]["short"]))
        empty = summary_levels([])
        self.assertEqual(empty["book"], {"short": "", "medium": "",
                                         "long": ""})

    def test_study_questions_and_exports(self):
        chapters = book()
        chapters[0]["verses"][0]["speaker_telugu"] = "ధృతరాష్ట్రుడు"
        result = study_questions(chapters, per_chapter=3)
        json.dumps(result)
        self.assertEqual(result["count"], len(result["questions"]))
        self.assertLessEqual(
            sum(1 for q in result["questions"] if q["chapter"] == 1), 3)
        kinds = {q["kind"] for q in result["questions"]}
        self.assertIn("tatparyam", kinds)
        self.assertIn("word_meaning", kinds)
        md = quiz_export(result, "md")
        self.assertIn("# Study questions", md)
        self.assertIn("Answer:", md)
        csv_text = quiz_export(result["questions"], "csv")
        self.assertTrue(csv_text.startswith("chapter,ref,question"))
        parsed = json.loads(quiz_export(result, "json"))
        self.assertEqual(len(parsed), result["count"])
        with self.assertRaises(ValueError):
            quiz_export(result, "pdf")
        self.assertEqual(study_questions([], 5)["count"], 0)
        self.assertEqual(study_questions(book(), 0)["count"], 0)


class TransliterationTests(unittest.TestCase):
    def test_devanagari_to_all_schemes(self):
        result = transliterate_schemes("कृष्णः उवाच")
        self.assertEqual(result["iast"], "kṛṣṇaḥ uvāca")
        self.assertEqual(result["pronunciation"], "krishnah uvaaca")
        self.assertEqual(result["telugu"], "కృష్ణః ఉవాచ")
        self.assertEqual(transliterate_schemes("धर्मक्षेत्रे")["iast"],
                         "dharmakṣetre")
        self.assertEqual(transliterate_schemes("ज्ञानेन")["iast"], "jñānena")

    def test_telugu_input_and_empty_and_latin(self):
        result = transliterate_schemes("ధర్మః")
        self.assertEqual(result["devanagari"], "धर्मः")
        self.assertEqual(result["iast"], "dharmaḥ")
        self.assertEqual(transliterate_schemes("")["iast"], "")
        latin = transliterate_schemes("dharmaḥ")
        self.assertEqual(latin["pronunciation"], "dharmah")

    def test_export(self):
        md = transliteration_export(book(), scheme="iast", format="md")
        self.assertIn("## 1.1", md)
        self.assertIn("dharmakṣetre", md)
        txt = transliteration_export(book(), scheme="telugu", format="txt")
        self.assertIn("ధర్మక్షేత్రే", txt)
        self.assertEqual(transliteration_export([], "iast", "md"), "")
        with self.assertRaises(ValueError):
            transliteration_export(book(), scheme="urdu")
        with self.assertRaises(ValueError):
            transliteration_export(book(), format="pdf")


class ConcordanceDuplicateTests(unittest.TestCase):
    def test_concordance(self):
        result = concordance(book(), min_count=2, limit=50)
        json.dumps(result)
        terms = {t["term"]: t for t in result["terms"]}
        self.assertIn("धर्मक्षेत्रे", terms)
        self.assertGreaterEqual(terms["धर्मक्षेत्रे"]["count"], 2)
        self.assertIn("1.1", terms["धर्मक्षेत्रे"]["refs"])
        self.assertIn("devanagari", terms["धर्मक्षेत्रे"]["sources"])
        self.assertGreater(result["total_terms"], 0)
        entity_names = {e["name"] for e in result["entities"]}
        self.assertIn("ధర్మక్షేత్రే", entity_names)
        self.assertEqual(concordance([])["terms"], [])

    def test_duplicates_within_and_other_books(self):
        chapters = [{"index": 1, "verses": [
            verse(1), verse(2),
            verse(3, devanagari="धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः च"),
            verse(4, devanagari="योगः कर्मसु कौशलम् इति उक्तम्"),
        ]}]
        other = [{"title": "Other Gita", "chapters": [
            {"index": 1, "verses": [verse(9, id="x9")]}]}]
        result = duplicate_verses(chapters, threshold=0.85,
                                  other_books=other)
        json.dumps(result)
        self.assertGreaterEqual(result["count"], 2)
        exact = [p for p in result["pairs"] if p["kind"] == "exact"]
        self.assertTrue(exact)
        self.assertTrue(any(p["b_book"] == "Other Gita"
                            for p in result["pairs"]))
        self.assertTrue(all(p["similarity"] >= 0.85
                            for p in result["pairs"]))
        self.assertEqual(duplicate_verses([])["count"], 0)


class ReadabilityTableAudioGlossaryTests(unittest.TestCase):
    def test_readability(self):
        long_sentence = " ".join(["ధర్మము"] * 40) + "."
        chapters = [{"index": 1, "verses": [
            verse(1), verse(2, tatparyam=long_sentence, vivaranam="",
                            summary="", bhavam=""),
            verse(3, tatparyam="", translation="", vivaranam="",
                  summary="", bhavam="")]}]
        result = readability_report(chapters)
        json.dumps(result)
        self.assertEqual(result["summary"]["verses"], 3)
        self.assertGreaterEqual(result["verses"][1]["long_sentences"], 1)
        self.assertTrue(result["verses"][1]["suggestions"])
        self.assertEqual(result["verses"][2]["level"], "empty")
        self.assertEqual(readability_report([])["summary"]["verses"], 0)

    def test_table_figure_report(self):
        pages = {
            1: "Intro\n| Name | Count |\n| धर्म | १० |\nFigure 1: Temple plan",
            "2": "a\tb\tc\nచిత్రం 2: దేవాలయం\nplain text",
            3: "no tables here\njust prose lines",
        }
        result = table_figure_report(pages)
        json.dumps(result)
        self.assertEqual(result["counts"]["pages"], 3)
        self.assertGreaterEqual(result["counts"]["tables"], 2)
        self.assertEqual(result["counts"]["figures"], 2)
        self.assertIn("Figure 1", result["figures"][0]["caption"])
        listed = table_figure_report(
            [{"page": 7, "text": "आकृति ३ वर्णनम्"}, "Fig. 4 caption"])
        self.assertEqual(listed["figures"][0]["page"], 7)
        self.assertEqual(table_figure_report(None)["counts"]["pages"], 0)

    def test_audio_sync_manifest(self):
        chapters = book()
        chapters[0]["verses"][1]["timestamp_start"] = 100.0
        chapters[0]["verses"][1]["timestamp_end"] = 104.0
        result = audio_sync_manifest(chapters, seconds_per_word=0.5)
        json.dumps(result)
        first = result["chapters"][0]["verses"][0]
        self.assertEqual(first["start"], 0.0)
        self.assertGreater(first["end"], first["start"])
        self.assertEqual(result["chapters"][0]["verses"][1]["start"], 100.0)
        self.assertGreater(result["total_seconds"], 104.0)
        self.assertIn("Estimate", result["note"])
        self.assertEqual(audio_sync_manifest([])["total_seconds"], 0.0)

    def test_pronunciation_glossary(self):
        result = pronunciation_glossary(book(), limit=10)
        json.dumps(result)
        self.assertTrue(result)
        entry = [e for e in result if e["term"] == "ధర్మక్షేత్రే"][0]
        self.assertEqual(entry["meaning"], "ధర్మక్షేత్రమునందు")
        self.assertEqual(entry["iast"], "dharmakṣetre")
        self.assertIn("1.1", entry["refs"])
        fallback = pronunciation_glossary(
            [{"verses": [verse(1, pratipadartha=[])]}], limit=5)
        self.assertTrue(fallback)
        self.assertEqual(pronunciation_glossary([]), [])


if __name__ == "__main__":
    unittest.main()
