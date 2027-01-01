import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.book_analysis import (
    analyze_metre,
    analyze_sanskrit,
    check_image_prompt_consistency,
    count_aksharas,
    export_parallel,
    export_profiles,
    get_export_profile,
    interlinear_rows,
    normalize_front_back_matter,
    parallel_rows,
    parallel_to_html,
    parallel_to_markdown,
    proofread_telugu,
    proofread_telugu_text,
    sandhi_split_view,
    speaker_entity_index,
    split_aksharas,
    syllable_weights,
    validate_image_prompt,
    validate_isbn,
)
from telugu_book.models import Verse, WordMeaning


def make_verses():
    return [
        Verse(
            id="v000001", global_index=1, chapter_index=1, number="1",
            devanagari="धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः",
            telugu="ధర్మక్షేత్రే కురుక్షేత్రే సమవేతా యుయుత్సవః",
            pratipadartha=[
                WordMeaning("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో"),
                WordMeaning("కురుక్షేత్రే", "కురుక్షేత్రంలో"),
            ],
            tatparyam="ధర్మక్షేత్రంలో యుద్ధం కోరినవారు చేరారు.",
            speaker_devanagari="धृतराष्ट्र उवाच",
            speaker_telugu="ధృతరాష్ట్రుడు పలికెను",
            status="done"),
        Verse(
            id="v000002", global_index=2, chapter_index=1, number="2",
            devanagari="दृष्ट्वा तु पाण्डवानीकम्",
            telugu="దృష్ట్వా తు పాండవానీకమ్",
            tatparyam="పాండవ సైన్యాన్ని చూచి దుర్యోధనుడు పలికెను",
            speaker_telugu="ధృతరాష్ట్రుడు పలికెను",
            status="done"),
    ]


class ProofreadingTests(unittest.TestCase):
    def test_all_mechanical_checks(self):
        report = proofread_telugu_text(
            "ధర్మం ధర్మం గెలిచింది .అది  మంచిది")
        self.assertEqual(
            set(report["counts"]),
            {"repeated_word", "punctuation_spacing", "double_space",
             "missing_terminal_punctuation"})
        self.assertEqual(report["counts"]["punctuation_spacing"], 2)
        self.assertFalse(report["dictionary_used"])
        for issue in report["issues"]:
            self.assertTrue(issue["excerpt"])

    def test_clean_text_and_heading_not_flagged(self):
        self.assertTrue(proofread_telugu_text(
            "ధర్మం గెలిచింది. అందరూ సంతోషించారు!")["ok"])
        # Short heading-like line: no terminal-punctuation complaint.
        self.assertTrue(proofread_telugu_text("మొదటి అధ్యాయం")["ok"])

    def test_mixed_script_token_and_latin_word(self):
        report = proofread_telugu_text(
            "ఇది Rama కథ, ధర్మంdharma అని చెప్పారు.")
        mixed = [i for i in report["issues"]
                 if i["kind"] == "mixed_script"]
        self.assertEqual(len(mixed), 2)
        self.assertEqual(mixed[0]["severity"], "info")

    def test_spelling_only_with_dictionary(self):
        text = "ధర్మం గెలిచిందీ."
        self.assertNotIn("spelling",
                         proofread_telugu_text(text)["counts"])
        report = proofread_telugu_text(
            text, dictionary=["ధర్మం", "గెలిచింది"])
        self.assertTrue(report["dictionary_used"])
        (issue,) = [i for i in report["issues"]
                    if i["kind"] == "spelling"]
        self.assertEqual(issue["word"], "గెలిచిందీ")
        self.assertIn("గెలిచింది", issue["suggestions"])

    def test_verses_fields_and_labels(self):
        report = proofread_telugu(make_verses())
        self.assertEqual(report["verse_count"], 2)
        self.assertEqual(report["fields_checked"], ["tatparyam"])
        # Verse 2 tatparyam lacks terminal punctuation.
        self.assertEqual(report["counts"],
                         {"missing_terminal_punctuation": 1})
        self.assertEqual(report["issues"][0]["label"], "1.2")
        self.assertEqual(report["issues"][0]["verse_id"], "v000002")
        # String input delegates to the text report.
        self.assertTrue(proofread_telugu("ధర్మం గెలిచింది.")["ok"])


class SanskritTests(unittest.TestCase):
    def test_akshara_split_both_scripts(self):
        self.assertEqual(split_aksharas("धर्मक्षेत्रे"),
                         ["ध", "र्म", "क्षे", "त्रे"])
        self.assertEqual(split_aksharas("ధర్మక్షేత్రే"),
                         ["ధ", "ర్మ", "క్షే", "త్రే"])
        self.assertEqual(count_aksharas("कृष्ण"), 2)
        self.assertEqual(count_aksharas("రామః"), 2)
        self.assertEqual(count_aksharas("॥ १ ॥"), 0)

    def test_metre_counts_and_weights(self):
        metre = analyze_metre(
            "धर्मक्षेत्रे कुरुक्षेत्रे ।\n"
            "समवेता युयुत्सवः ॥१॥")
        self.assertEqual(metre["pada_counts"], [8, 8])
        self.assertEqual(metre["total_aksharas"], 16)
        self.assertIn("8-akshara", metre["metre_hint"])
        self.assertTrue(metre["heuristic"])
        self.assertEqual(syllable_weights("राम"), ["G", "X"])
        telugu = analyze_metre("ధర్మక్షేత్రే కురుక్షేత్రే")
        self.assertEqual(telugu["pada_counts"], [8])

    def test_sandhi_from_pratipadartha(self):
        view = sandhi_split_view(make_verses()[0])
        self.assertEqual(view["source"], "pratipadartha")
        self.assertFalse(view["heuristic"])
        self.assertEqual([t["word"] for t in view["tokens"]],
                         ["ధర్మక్షేత్రే", "కురుక్షేత్రే"])
        self.assertEqual(view["tokens"][0]["meaning"], "ధర్మక్షేత్రంలో")
        self.assertIn(" + ", view["split_text"])

    def test_sandhi_token_heuristic_labelled(self):
        view = sandhi_split_view("रामोऽपि वनं गच्छति ।")
        self.assertEqual(view["source"], "token_heuristic")
        self.assertTrue(view["heuristic"])
        self.assertIn("not a verified sandhi", view["label_text"])
        self.assertEqual([t["word"] for t in view["tokens"]],
                         ["रामोऽ", "पि", "वनं", "गच्छति"])
        # Explicit pratipadartha on a bare string wins over heuristic.
        view = sandhi_split_view(
            "रामः", pratipadartha=[{"word": "రామః", "meaning": "రాముడు"}])
        self.assertEqual(view["source"], "pratipadartha")

    def test_speaker_entity_index(self):
        verses = make_verses()
        index = speaker_entity_index(
            verses, entities={"कुरुक्षेत्रे": ["కురుక్షేత్రే"],
                              "अर्जुन": []})
        self.assertEqual(index["total_verses"], 2)
        self.assertEqual(index["verses_with_speaker"], 2)
        (speaker,) = index["speakers"]
        self.assertEqual(speaker["count"], 2)
        self.assertEqual(speaker["labels"], ["1.1", "1.2"])
        self.assertEqual(speaker["name_devanagari"], "धृतराष्ट्र उवाच")
        entities = {e["name"]: e for e in index["entities"]}
        self.assertEqual(entities["कुरुक्षेत्रे"]["verse_count"], 1)
        self.assertGreaterEqual(entities["कुरुक्षेत्रे"]["count"], 2)
        self.assertEqual(entities["अर्जुन"]["count"], 0)

    def test_analyze_sanskrit_aggregate(self):
        result = analyze_sanskrit(make_verses())
        self.assertEqual(result["verse_count"], 2)
        self.assertEqual(
            result["verses"][0]["akshara_count_devanagari"], 16)
        self.assertEqual(result["verses"][0]["akshara_count_telugu"], 16)
        self.assertEqual(result["index"]["speakers"][0]["count"], 2)


class ParallelTests(unittest.TestCase):
    def test_rows_and_interlinear_cells(self):
        rows = parallel_rows(make_verses())
        self.assertEqual(rows[0]["label"], "1.1")
        self.assertIn("ధర్మక్షేత్రే = ధర్మక్షేత్రంలో",
                      rows[0]["pratipadartha_text"])
        interlinear = interlinear_rows(make_verses())
        self.assertEqual(interlinear[0]["alignment"], "pratipadartha")
        self.assertEqual(interlinear[0]["cells"][0]["meaning"],
                         "ధర్మక్షేత్రంలో")
        self.assertEqual(interlinear[1]["alignment"], "positional")
        self.assertEqual(interlinear[1]["cells"][0]["devanagari"],
                         "दृष्ट्वा")
        self.assertEqual(interlinear[1]["cells"][0]["telugu"],
                         "దృష్ట్వా")

    def test_html_export_escapes(self):
        verses = make_verses()
        verses[0].tatparyam = "<script>"
        verses[0].pratipadartha = [WordMeaning("<b>", "a & b")]
        page = parallel_to_html(verses, title="A < B")
        self.assertIn("<!DOCTYPE html>", page)
        self.assertIn("A &lt; B", page)
        self.assertIn("&lt;b&gt;", page)
        self.assertIn("a &amp; b", page)
        self.assertNotIn("<script>", page)
        fragment = parallel_to_html(parallel_rows(verses),
                                    standalone=False)
        self.assertTrue(fragment.startswith("<table"))

    def test_markdown_export_and_dispatch(self):
        md = parallel_to_markdown(make_verses())
        self.assertIn("| Verse | Devanagari | Telugu lipi |", md)
        self.assertIn("| 1.1 | धर्मक्षेत्रे", md)
        self.assertEqual(export_parallel(make_verses(), "md"), md)
        self.assertIn("<table",
                      export_parallel(make_verses(), "html",
                                      standalone=False))
        with self.assertRaises(ValueError):
            export_parallel(make_verses(), "pdf")
        # Pipes in text cannot break the table.
        verses = make_verses()
        verses[0].devanagari = "a | b"
        self.assertIn("a \\| b", parallel_to_markdown(verses))


class FrontBackMatterTests(unittest.TestCase):
    def test_isbn_validation(self):
        self.assertTrue(validate_isbn("978-0-13-468599-1")["valid"])
        self.assertEqual(validate_isbn("9780134685991")["kind"],
                         "ISBN-13")
        self.assertTrue(validate_isbn("0-306-40615-2")["valid"])
        self.assertEqual(validate_isbn("0306406152")["kind"], "ISBN-10")
        self.assertFalse(validate_isbn("9780134685992")["valid"])
        self.assertFalse(validate_isbn("12345")["valid"])
        self.assertFalse(validate_isbn("")["valid"])
        self.assertTrue(validate_isbn("ISBN 978 0 13 468599 1")["valid"])
        self.assertTrue(
            validate_isbn("ISBN-13: 978-0-13-468599-1")["valid"])

    def test_normalize_sections_and_composed_text(self):
        result = normalize_front_back_matter({
            "dedication": "  నాన్నగారికి  \n\n\n\nఅంకితం  ",
            "acknowledgments": {"text": "గురువులకు కృతజ్ఞతలు."},
            "copyright": {"holder": "Sarat", "year": "2026"},
            "colophon": {"publisher": "Home Press", "place": "Hyderabad",
                         "year": 2026},
            "isbn": "978-0-13-468599-1",
        })
        self.assertTrue(result["valid"], result["errors"])
        self.assertTrue(result["isbn_valid"])
        self.assertEqual(result["isbn"], "9780134685991")
        self.assertEqual(result["enabled_sections"],
                         ["dedication", "acknowledgements",
                          "copyright", "colophon"])
        self.assertEqual(result["front"],
                         ["dedication", "acknowledgements", "copyright"])
        self.assertEqual(result["back"], ["colophon"])
        sections = result["sections"]
        self.assertEqual(sections["dedication"]["text"],
                         "నాన్నగారికి\n\nఅంకితం")
        self.assertIn("© 2026 Sarat.", sections["copyright"]["text"])
        self.assertIn("ISBN: 9780134685991",
                      sections["copyright"]["text"])
        self.assertIn("Publisher: Home Press",
                      sections["colophon"]["text"])
        self.assertEqual(sections["colophon"]["position"], "back")
        # Round-trips through its own output.
        again = normalize_front_back_matter(result)
        self.assertEqual(again["enabled_sections"],
                         result["enabled_sections"])
        self.assertEqual(again["sections"]["dedication"]["text"],
                         sections["dedication"]["text"])
        self.assertEqual(again["copyright_fields"]["holder"], "Sarat")
        self.assertEqual(again["colophon_fields"]["publisher"],
                         "Home Press")

    def test_bad_isbn_and_year_reported_not_raised(self):
        result = normalize_front_back_matter(
            copyright={"holder": "Sarat", "year": "26"},
            isbn="9780134685992")
        self.assertFalse(result["valid"])
        self.assertFalse(result["isbn_valid"])
        self.assertEqual({e["field"] for e in result["errors"]},
                         {"isbn", "copyright.year"})

    def test_toggles_flat_fields_and_unknown_keys(self):
        result = normalize_front_back_matter(
            dedication_text="అంకితం", show_dedication=False)
        self.assertFalse(result["sections"]["dedication"]["enabled"])
        self.assertEqual(result["sections"]["dedication"]["text"],
                         "అంకితం")
        self.assertEqual(normalize_front_back_matter()["enabled_sections"],
                         [])
        with self.assertRaises(ValueError):
            normalize_front_back_matter(bogus="x")


class ExportProfileTests(unittest.TestCase):
    def test_profiles_present_and_sane(self):
        profiles = export_profiles()
        self.assertEqual(set(profiles),
                         {"phone", "kindle", "print", "a4", "a5",
                          "large_print"})
        self.assertEqual(profiles["a4"]["width_mm"], 210.0)
        self.assertEqual(profiles["a5"]["height_mm"], 210.0)
        self.assertTrue(profiles["phone"]["reflowable"])
        self.assertTrue(profiles["kindle"]["reflowable"])
        self.assertGreater(profiles["large_print"]["font_size_pt"],
                           profiles["a4"]["font_size_pt"])
        self.assertEqual(profiles["print"]["bleed_mm"], 3)
        for profile in profiles.values():
            self.assertGreater(profile["font_size_pt"], 0)
            self.assertGreater(profile["line_height"], 1)

    def test_get_profile_aliases_and_copy_isolation(self):
        self.assertEqual(get_export_profile("A4")["id"], "a4")
        self.assertEqual(get_export_profile("large-print")["id"],
                         "large_print")
        self.assertEqual(get_export_profile("Kindle")["id"], "kindle")
        profile = get_export_profile("a5")
        profile["font_size_pt"] = 99
        self.assertNotEqual(get_export_profile("a5")["font_size_pt"], 99)
        with self.assertRaises(ValueError):
            get_export_profile("tabloid")


class ImagePromptTests(unittest.TestCase):
    GOOD = ("Rama and Lakshmana in the forest, traditional Indian "
            "miniature painting, gold border, no text, no watermark")

    def test_validate_good_prompt(self):
        result = validate_image_prompt(
            self.GOOD, style="indian_miniature",
            banned_terms=["watermark", "text"])
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["styles"], ["indian_miniature"])
        self.assertEqual(result["warnings"], [])

    def test_validate_errors(self):
        self.assertFalse(validate_image_prompt("")["valid"])
        result = validate_image_prompt(
            "A {scene} with a watermark and TODO",
            required_terms=["miniature"], banned_terms=["watermark"])
        self.assertFalse(result["valid"])
        self.assertEqual({e["kind"] for e in result["errors"]},
                         {"placeholder", "missing_required_term",
                          "banned_term"})
        long_prompt = "word " * 500
        kinds = {e["kind"] for e in
                 validate_image_prompt(long_prompt)["errors"]}
        self.assertIn("too_long", kinds)

    def test_validate_warnings(self):
        result = validate_image_prompt("a temple")
        self.assertTrue(result["valid"])
        self.assertEqual({w["kind"] for w in result["warnings"]},
                         {"too_short", "no_style_term"})
        result = validate_image_prompt(
            "A temple, photorealistic photograph, cartoon style, "
            "temple temple", style="indian_miniature")
        kinds = {w["kind"] for w in result["warnings"]}
        self.assertIn("conflicting_styles", kinds)
        self.assertIn("style_mismatch", kinds)
        self.assertIn("repeated_word", kinds)

    def test_consistency_dominant_and_outliers(self):
        prompts = [
            {"verse_id": "v1", "label": "1.1", "prompt": self.GOOD},
            {"verse_id": "v2", "label": "1.2",
             "prompt": "Sita in a garden, Indian miniature painting, "
                       "soft colours, detailed trees"},
            {"verse_id": "v3", "label": "1.3",
             "prompt": "A battle scene, photorealistic photograph, "
                       "dramatic light, wide shot"},
        ]
        report = check_image_prompt_consistency(prompts)
        self.assertEqual(report["dominant_style"], "indian_miniature")
        self.assertFalse(report["consistent"])
        self.assertEqual([o["verse_id"] for o in report["outliers"]],
                         ["v3"])
        self.assertEqual(report["style_counts"]["indian_miniature"], 2)

    def test_consistency_expected_style_and_duplicates(self):
        report = check_image_prompt_consistency(
            [self.GOOD, self.GOOD], expected_style="indian_miniature")
        self.assertFalse(report["consistent"])
        self.assertIn("duplicate_prompt",
                      {i["kind"] for i in report["issues"]})
        clean = check_image_prompt_consistency(
            [self.GOOD,
             "Hanuman flying, Indian miniature painting, gold sky, "
             "detailed clouds"],
            expected_style="indian_miniature")
        self.assertTrue(clean["consistent"], clean["issues"])
        empty = check_image_prompt_consistency([])
        self.assertTrue(empty["consistent"])
        self.assertEqual(empty["prompt_count"], 0)
        # Verses can be passed directly.
        verses = make_verses()
        verses[0].image_prompt = self.GOOD
        verses[1].image_prompt = ("A palace, Indian miniature "
                                  "painting, detailed pillars, dawn")
        self.assertTrue(
            check_image_prompt_consistency(verses)["consistent"])


if __name__ == "__main__":
    unittest.main()
