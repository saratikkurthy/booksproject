import copy
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.book_studio import (
    apply_accepted_edits,
    approve_sample,
    check_book,
    diff_edits,
    export_custom_dictionary,
    import_custom_dictionary,
    merge_verses,
    move_verse,
    ocr_page_quality,
    parse_custom_dictionary,
    rename_chapter,
    renumber_chapters,
    sample_gate_status,
    segmentation_preview,
    serialize_custom_dictionary,
    split_verse,
    terminology_consistency,
    validate_segmentation,
)
from telugu_book.models import UNREADABLE


def verse(number, text=None, **extra):
    data = {
        "id": f"v{number:06d}" if isinstance(number, int) else str(number),
        "number": str(number),
        "text": text if text is not None else f"श्लोकः {number} धर्मः",
        "pratipadartha": [{"word": "ధర్మః", "meaning": "ధర్మము"}],
        "tatparyam": "ధర్మము గురించి చెప్పబడింది.",
        "vivaranam": "ఈ శ్లోకంలో ధర్మము వివరించబడింది.",
        "bhavam": "ధర్మము మానవ జీవితానికి ఆధారము అని భావము.",
    }
    data.update(extra)
    return data


def book():
    return [
        {"title": "మొదటి అధ్యాయం", "verses": [verse(1), verse(2), verse(3)]},
        {"title": "రెండో అధ్యాయం", "verses": [verse(1, id="v000101"), verse(2, id="v000102")]},
    ]


class OcrPageQualityTests(unittest.TestCase):
    def test_good_devanagari_page_scores_high(self):
        text = "\n".join(
            ["धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः",
             "मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय",
             "दृष्ट्वा तु पाण्डवानीकं व्यूढं दुर्योधनस्तदा"] * 3)
        result = ocr_page_quality(text)
        self.assertGreaterEqual(result["score"], 90)
        self.assertEqual(result["grade"], "excellent")
        self.assertEqual(result["issues"], [])
        self.assertGreater(result["metrics"]["devanagari_chars"], 100)
        json.dumps(result)

    def test_empty_and_unreadable(self):
        result = ocr_page_quality("  \n ")
        self.assertEqual((result["score"], result["grade"]),
                         (0, "unreadable"))
        self.assertEqual(result["issues"][0]["code"], "empty_text")
        result = ocr_page_quality(UNREADABLE)
        codes = [i["code"] for i in result["issues"]]
        self.assertIn("unreadable_marker", codes)

    def test_garbage_and_orphan_marks_penalised(self):
        result = ocr_page_quality("� � � \u093fधर्म \u093eकर्म @@##$$")
        codes = {i["code"] for i in result["issues"]}
        self.assertIn("garbage_characters", codes)
        self.assertIn("orphan_combining_marks", codes)
        self.assertLess(result["score"], 75)

    def test_confidence_fraction_and_percent_blend(self):
        text = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः मामकाः " * 4
        low = ocr_page_quality(text, confidence=0.4)
        high = ocr_page_quality(text, confidence=95)
        self.assertLess(low["score"], high["score"])
        self.assertEqual(low["metrics"]["confidence_percent"], 40.0)
        self.assertIn("low_ocr_confidence",
                      {i["code"] for i in low["issues"]})

    def test_bad_confidence_raises(self):
        with self.assertRaises(ValueError):
            ocr_page_quality("धर्मः", confidence=101)
        with self.assertRaises(ValueError):
            ocr_page_quality("धर्मः", confidence="high")
        with self.assertRaises(ValueError):
            ocr_page_quality(None)


class PreviewAndGateTests(unittest.TestCase):
    def test_preview_counts_gaps_duplicates(self):
        chapters = [
            {"title": "A", "verses": [verse(1), verse(2), verse(2),
                                      verse(5)]},
            {"title": "", "verses": []},
        ]
        preview = segmentation_preview(chapters)
        self.assertEqual(preview["chapter_count"], 2)
        self.assertEqual(preview["verse_count"], 4)
        self.assertEqual(preview["gaps"][0]["missing"], [3, 4])
        self.assertEqual(preview["duplicates"][0]["duplicates"], [2])
        self.assertEqual(preview["empty_chapters"], [1])
        self.assertFalse(preview["ok"])  # duplicate number is an error
        json.dumps(preview, ensure_ascii=False)

    def test_preview_checkpoint_shape_and_devanagari_digits(self):
        chapters = [{
            "index": 3, "title_devanagari": "तृतीयोऽध्यायः",
            "verses": [{"id": "v1", "chapter_index": 3, "number": "१",
                        "devanagari": "धर्मः"},
                       {"id": "v2", "chapter_index": 3, "number": "३",
                        "devanagari": UNREADABLE}],
        }]
        preview = segmentation_preview(chapters)
        row = preview["chapters"][0]
        self.assertEqual(row["chapter_index"], 3)
        self.assertEqual(row["title"], "तृतीयोऽध्यायः")
        self.assertEqual(row["gaps"], [2])
        self.assertEqual(row["unreadable_verses"], 1)

    def test_validate_never_raises_for_bad_shape(self):
        for bad in (None, "x", [42], [{"title": "A"}],
                    [{"title": "A", "verses": "no"}]):
            result = validate_segmentation(bad)
            self.assertFalse(result["ok"])
            self.assertGreater(result["error_count"], 0)

    def test_validate_duplicate_ids_and_empty_text(self):
        chapters = [{"title": "A", "verses": [
            verse(1, id="dup"), verse(2, text="  ", id="dup")]}]
        codes = {i["code"] for i in validate_segmentation(chapters)["issues"]}
        self.assertIn("duplicate_verse_id", codes)
        self.assertIn("empty_verse_text", codes)

    def test_sample_gate_blocks_until_approved(self):
        status = sample_gate_status({})
        self.assertEqual(status["status"], "awaiting_approval")
        self.assertFalse(status["can_run_full"])
        self.assertTrue(status["blocked"])
        self.assertTrue(status["can_run_sample"])

    def test_sample_gate_approved_flag_and_timestamp(self):
        job = approve_sample({}, approved_at="2026-12-09T10:00:00+00:00",
                             approved_by="Sarat")
        self.assertEqual(job["sample_approved_at"],
                         "2026-12-09T10:00:00+00:00")
        status = sample_gate_status(job)
        self.assertTrue(status["approved"])
        self.assertTrue(status["can_run_full"])
        self.assertEqual(status["status"], "approved")

    def test_sample_gate_timestamp_only_and_withdrawn(self):
        self.assertTrue(sample_gate_status(
            {"sample": {"approved_at": "2026-12-09T10:00:00Z"}})["approved"])
        withdrawn = sample_gate_status(
            {"sample_approved": False,
             "sample_approved_at": "2026-12-09T10:00:00Z"})
        self.assertFalse(withdrawn["approved"])
        self.assertIn("approval_withdrawn",
                      {i["code"] for i in withdrawn["issues"]})

    def test_sample_gate_not_required_and_approve_immutability(self):
        self.assertTrue(sample_gate_status(
            {"sample_required": False})["can_run_full"])
        original = {"sample": {"approved": False}}
        approved = approve_sample(
            original,
            approved_at=datetime(2026, 12, 9, tzinfo=timezone.utc))
        self.assertFalse(original["sample"]["approved"])
        self.assertTrue(approved["sample"]["approved"])
        with self.assertRaises(ValueError):
            approve_sample({}, approved_at="not-a-date")
        with self.assertRaises(ValueError):
            sample_gate_status("job")


class SegmentationEditorTests(unittest.TestCase):
    def test_merge_consecutive_preserves_fields_and_input(self):
        chapters = book()
        original = copy.deepcopy(chapters)
        merged = merge_verses(chapters, 0, [1, 0])
        self.assertEqual(chapters, original)  # input untouched
        verses = merged[0]["verses"]
        self.assertEqual(len(verses), 2)
        self.assertIn("श्लोकः 1", verses[0]["text"])
        self.assertIn("श्लोकः 2", verses[0]["text"])
        self.assertEqual(verses[0]["id"], "v000001")
        self.assertEqual(verses[0]["merged_from"],
                         ["v000001", "v000002"])
        self.assertEqual(len(verses[0]["pratipadartha"]), 2)
        self.assertEqual(verses[1]["number"], "3")

    def test_merge_rejects_bad_positions(self):
        chapters = book()
        for positions in ([0], [0, 2], [0, 0], [0, 9]):
            with self.assertRaises(ValueError):
                merge_verses(chapters, 0, positions)
        with self.assertRaises(ValueError):
            merge_verses(chapters, 9, [0, 1])
        with self.assertRaises(ValueError):
            merge_verses("nope", 0, [0, 1])

    def test_split_by_marker_and_offset(self):
        chapters = [{"title": "A", "verses": [
            verse(1, text="प्रथमं पादम् । द्वितीयं पादम्")]}]
        split = split_verse(chapters, 0, 0, marker="।")
        verses = split[0]["verses"]
        self.assertEqual([v["text"] for v in verses],
                         ["प्रथमं पादम्",
                          "द्वितीयं पादम्"])
        # Generated fields cleared on both halves, other fields kept.
        self.assertEqual(verses[0]["tatparyam"], "")
        self.assertEqual(verses[1]["pratipadartha"], [])
        self.assertEqual(verses[1]["split_from"], "v000001")
        self.assertNotIn("id", verses[1])
        self.assertNotIn("number", verses[1])

        by_offset = split_verse(chapters, 0, 0, offset=6)
        self.assertEqual(by_offset[0]["verses"][0]["text"], "प्रथमं")
        kept = split_verse(chapters, 0, 0, marker="।", keep_marker=True)
        self.assertTrue(kept[0]["verses"][1]["text"].startswith("।"))

    def test_split_checkpoint_shape_rederives_telugu_lipi(self):
        chapters = [{"index": 1, "title_telugu": "అధ్యాయం", "verses": [{
            "id": "v000001", "chapter_index": 1, "number": "1",
            "devanagari": "धर्मः कर्म", "telugu": "ధర్మః కర్మ",
            "source_text": "धर्मः कर्म", "status": "done",
            "tatparyam": "పాత అర్థం", "source_page": 7}]}]
        split = split_verse(chapters, 0, 0, marker=" ")
        first, second = split[0]["verses"]
        self.assertEqual(first["devanagari"], "धर्मः")
        self.assertEqual(first["telugu"], "ధర్మః")
        self.assertEqual(second["telugu"], "కర్మ")
        self.assertEqual(first["status"], "pending")
        self.assertEqual(second["source_page"], 7)

    def test_split_rejects_bad_requests(self):
        chapters = book()
        with self.assertRaises(ValueError):
            split_verse(chapters, 0, 0)  # neither marker nor offset
        with self.assertRaises(ValueError):
            split_verse(chapters, 0, 0, marker="x", offset=1)
        with self.assertRaises(ValueError):
            split_verse(chapters, 0, 0, marker="not present")
        with self.assertRaises(ValueError):
            split_verse(chapters, 0, 0, offset=0)
        with self.assertRaises(ValueError):
            split_verse(chapters, 0, 0, offset=10 ** 6)

    def test_move_verse_between_and_within_chapters(self):
        chapters = book()
        chapters[0]["verses"][0]["chapter_index"] = 1
        moved = move_verse(chapters, 0, 0, 1, to_verse_pos=0)
        self.assertEqual(len(moved[0]["verses"]), 2)
        self.assertEqual(moved[1]["verses"][0]["id"], "v000001")
        self.assertEqual(moved[1]["verses"][0]["chapter_index"], 2)
        # Fields preserved.
        self.assertTrue(moved[1]["verses"][0]["bhavam"])
        appended = move_verse(chapters, 0, 2, 1)
        self.assertEqual(appended[1]["verses"][-1]["number"], "3")
        within = move_verse(chapters, 0, 0, 0, to_verse_pos=2)
        self.assertEqual([v["number"] for v in within[0]["verses"]],
                         ["2", "3", "1"])
        with self.assertRaises(ValueError):
            move_verse(chapters, 0, 0, 1, to_verse_pos=99)
        with self.assertRaises(ValueError):
            move_verse(chapters, 0, 99, 1)

    def test_rename_plain_and_checkpoint_shapes(self):
        renamed = rename_chapter(book(), 1, "  కొత్త పేరు  ")
        self.assertEqual(renamed[1]["title"], "కొత్త పేరు")
        checkpoint = [{"index": 1, "title_devanagari": "प्रथमः",
                       "title_telugu": "మొదటిది", "verses": []}]
        self.assertEqual(
            rename_chapter(checkpoint, 0, "द्वितीयः")[0]
            ["title_devanagari"], "द्वितीयः")
        self.assertEqual(
            rename_chapter(checkpoint, 0, "రెండోది")[0]["title_telugu"],
            "రెండోది")
        self.assertEqual(
            rename_chapter(checkpoint, 0, "X", title_key="title_source")[0]
            ["title_source"], "X")
        with self.assertRaises(ValueError):
            rename_chapter(book(), 0, "   ")

    def test_renumber_sequential_preserves_ids_and_text(self):
        chapters = [
            {"index": 7, "title": "A", "verses": [
                verse(9, id="keep-1", global_index=50, chapter_index=7),
                verse(9, id="keep-2", global_index=51, chapter_index=7)]},
            {"title": "B", "verses": [
                verse(4, id="keep-3", global_index=52)]},
        ]
        renumbered = renumber_chapters(chapters)
        self.assertEqual([c["index"] for c in renumbered], [1, 2])
        self.assertEqual(
            [v["number"] for v in renumbered[0]["verses"]], ["1", "2"])
        self.assertEqual(renumbered[1]["verses"][0]["number"], "1")
        self.assertEqual(renumbered[0]["verses"][0]["id"], "keep-1")
        self.assertEqual(
            [v["global_index"] for c in renumbered for v in c["verses"]],
            [1, 2, 3])
        self.assertEqual(renumbered[0]["verses"][0]["chapter_index"], 1)
        self.assertTrue(renumbered[0]["verses"][0]["bhavam"])
        # Original untouched, gaps/duplicates gone.
        self.assertEqual(chapters[0]["index"], 7)
        self.assertTrue(validate_segmentation(renumbered)["ok"])
        with self.assertRaises(ValueError):
            renumber_chapters(chapters, start=0)


class DiffEditTests(unittest.TestCase):
    def test_diff_and_apply_all_none_some(self):
        raw = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता"
        corrected = "धर्मक्षेत्रे कुरुक्षेत्रे समवेताः युयुत्सवः"
        edits = diff_edits(raw, corrected)
        self.assertTrue(edits)
        self.assertTrue(all(e["id"].startswith("e") for e in edits))
        json.dumps(edits, ensure_ascii=False)
        self.assertEqual(
            apply_accepted_edits(raw, edits, [e["id"] for e in edits]),
            corrected)
        self.assertEqual(apply_accepted_edits(raw, edits, []), raw)

    def test_apply_subset_replace_insert_delete(self):
        raw = "alpha beta gamma delta"
        corrected = "alpha BETA gamma epsilon delta zeta"
        edits = diff_edits(raw, corrected)
        kinds = {e["kind"] for e in edits}
        self.assertIn("replace", kinds)
        replace_id = next(e["id"] for e in edits if e["kind"] == "replace")
        self.assertEqual(
            apply_accepted_edits(raw, edits, [replace_id]),
            "alpha BETA gamma delta")

        deleted = diff_edits("one two three", "one three")
        self.assertEqual(deleted[0]["kind"], "delete")
        self.assertEqual(
            apply_accepted_edits("one two three", deleted,
                                 [deleted[0]["id"]]), "one three")
        inserted = diff_edits("one three", "one two three")
        self.assertEqual(inserted[0]["kind"], "insert")
        self.assertEqual(
            apply_accepted_edits("one three", inserted,
                                 [inserted[0]["id"]]), "one two three")

    def test_apply_preserves_untouched_line_breaks(self):
        raw = "प्रथमं पादम्\nद्वितीयं पादम्"
        corrected = "प्रथमं पादम्\nद्वितीयं पादः"
        edits = diff_edits(raw, corrected)
        self.assertEqual(
            apply_accepted_edits(raw, edits, [edits[0]["id"]]),
            corrected)
        self.assertEqual(apply_accepted_edits(raw, edits, []), raw)

    def test_delete_first_token_leaves_no_leading_space(self):
        edits = diff_edits("a b c", "b")
        self.assertEqual(
            apply_accepted_edits("a b c", edits,
                                 [e["id"] for e in edits]), "b")

    def test_identical_texts_have_no_edits(self):
        self.assertEqual(diff_edits("धर्मः कर्म", "धर्मः कर्म"), [])

    def test_apply_rejects_unknown_and_mismatched_edits(self):
        edits = diff_edits("one two", "one TWO")
        with self.assertRaises(ValueError):
            apply_accepted_edits("one two", edits, ["nope"])
        with self.assertRaises(ValueError):
            apply_accepted_edits("different text here", edits,
                                 [edits[0]["id"]])


class CustomDictionaryTests(unittest.TestCase):
    ENTRIES = [
        {"term": "वरुण", "replacement": "", "meaning": "వరుణుడు",
         "variants": ["वरुणः", "वारुण"], "note": "deity"},
        {"term": "धर्म", "replacement": "", "meaning": "ధర్మము, న్యాయము",
         "variants": [], "note": ""},
    ]

    def test_csv_round_trip_with_quoting(self):
        text = serialize_custom_dictionary(self.ENTRIES, format="csv")
        self.assertTrue(text.startswith("term,replacement,meaning"))
        self.assertEqual(parse_custom_dictionary(text), self.ENTRIES)
        self.assertEqual(import_custom_dictionary(text), self.ENTRIES)
        self.assertEqual(export_custom_dictionary(self.ENTRIES), text)

    def test_json_round_trip_and_mapping_shape(self):
        text = serialize_custom_dictionary(self.ENTRIES, format="json")
        self.assertEqual(parse_custom_dictionary(text), self.ENTRIES)
        mapped = parse_custom_dictionary(
            json.dumps({"धर्म": "ధర్మము"}, ensure_ascii=False))
        self.assertEqual(mapped[0]["term"], "धर्म")
        self.assertEqual(mapped[0]["meaning"], "ధర్మము")
        wrapped = parse_custom_dictionary(
            '{"entries": [{"word": "कर्म", "gloss": "పని",'
            ' "aliases": ["कर्मन्"]}]}')
        self.assertEqual(wrapped[0]["variants"], ["कर्मन्"])

    def test_headerless_csv_positional(self):
        entries = parse_custom_dictionary("अद्याय,अध्याय\nसग,सर्ग,విభాగం\n")
        self.assertEqual(entries[0]["replacement"], "अध्याय")
        self.assertEqual(entries[1]["meaning"], "విభాగం")

    def test_dictionary_errors(self):
        for bad, fmt in (("", None), ("{not json", "json"),
                         ("term,meaning\n,ధర్మము\n", "csv"),
                         ("धर्म,ధర్మము\nधर्म,న్యాయము\n", "csv")):
            with self.assertRaises(ValueError):
                parse_custom_dictionary(bad, format=fmt)
        with self.assertRaises(ValueError):
            serialize_custom_dictionary(self.ENTRIES, format="yaml")


class TerminologyTests(unittest.TestCase):
    def test_explicit_and_near_variants_found(self):
        texts = ["వరుణుడు వచ్చెను. వరుణుడు పలికెను.",
                 "వరుణుడూ అక్కడ ఉన్నాడు. ధర్మము గెలిచెను."]
        glossary = [{"term": "వరుణుడు", "variants": ["వరుణుడూ"]},
                    {"term": "ధర్మము"}]
        report = terminology_consistency(texts, glossary)
        self.assertFalse(report["ok"])
        self.assertEqual(report["terms_checked"], 2)
        variants = {i["variant"] for i in report["issues"]}
        self.assertIn("వరుణుడూ", variants)
        issue = report["issues"][0]
        self.assertTrue(issue["explicit"])
        self.assertEqual(issue["locations"][0]["text_index"], 1)

    def test_near_spelling_without_explicit_variant(self):
        report = terminology_consistency(
            "శౌనకుడు వచ్చెను. శౌనకుడూ పలికెను.",
            {"శౌనకుడు": "sage"})
        self.assertEqual([i["variant"] for i in report["issues"]],
                         ["శౌనకుడూ"])
        self.assertFalse(report["issues"][0]["explicit"])

    def test_inflected_forms_not_flagged(self):
        report = terminology_consistency(
            "వరుణుని గురించి వరుణునికి చెప్పెను.", {"వరుణుడు": "deity"})
        # వరుణుని/వరుణునికి share the stem but are inflections; the
        # near-variant rule must not flood the report with them.
        self.assertEqual(report["issues"], [])

    def test_replacement_entry_makes_term_the_variant(self):
        report = terminology_consistency(
            "अद्यायः प्रथमः अध्यायः",
            [{"term": "अद्यायः", "replacement": "अध्यायः"}])
        self.assertEqual(len(report["issues"]), 1)
        self.assertEqual(report["issues"][0]["term"], "अध्यायः")
        self.assertEqual(report["issues"][0]["variant"], "अद्यायः")

    def test_anusvara_spelling_variant_found(self):
        report = terminology_consistency(
            "सङ्कल्पः संकल्पः सङ्कल्पः", {"संकल्पः": "resolve"})
        self.assertEqual(len(report["issues"]), 1)
        self.assertEqual(report["issues"][0]["variant"], "सङ्कल्पः")
        self.assertEqual(report["issues"][0]["count"], 2)

    def test_consistent_text_is_ok(self):
        report = terminology_consistency(
            "ధర్మము కర్మము ధర్మము", {"ధర్మము": "dharma"})
        self.assertTrue(report["ok"])
        self.assertEqual(report["issue_count"], 0)


class CheckBookTests(unittest.TestCase):
    def test_complete_book_is_ok(self):
        report = check_book(book())
        self.assertTrue(report["ok"], report["issues"])
        self.assertEqual(report["summary"]["verse_count"], 5)
        self.assertEqual(report["summary"]["complete_verse_count"], 5)
        json.dumps(report, ensure_ascii=False)

    def test_missing_fields_gaps_duplicates_refs(self):
        chapters = [{"title": "A", "verses": [
            verse(1, tatparyam="", bhavam=""),
            verse(1, pratipadartha=[]),
            verse(4, vivaranam="", summary=""),
        ]}]
        report = check_book(chapters)
        codes = {i["code"] for i in report["issues"]}
        self.assertTrue({
            "missing_tatparyam", "missing_bhavam",
            "missing_pratipadartha", "missing_vivaranam",
            "duplicate_verse_number", "verse_number_gap"} <= codes)
        self.assertFalse(report["ok"])
        summary = report["summary"]
        self.assertEqual(summary["missing_fields"]["tatparyam"], 1)
        self.assertEqual(summary["incomplete_verse_count"], 3)
        missing = next(i for i in report["issues"]
                       if i["code"] == "missing_tatparyam")
        self.assertEqual(missing["chapter_pos"], 0)
        self.assertEqual(missing["verse_number"], 1)
        self.assertEqual(missing["field"], "tatparyam")

    def test_summary_alias_counts_as_vivaranam(self):
        chapters = [{"title": "A", "verses": [
            verse(1, vivaranam="", summary="సారాంశ వివరణ ఇక్కడ ఉంది.")]}]
        report = check_book(chapters)
        self.assertNotIn("missing_vivaranam",
                         {i["code"] for i in report["issues"]})

    def test_non_telugu_script_in_telugu_fields(self):
        chapters = [{"title": "A", "verses": [
            verse(1, tatparyam="धर्मः एव जयति"),
            verse(2, bhavam="ధర్మము dharma అని భావము."),
        ]}]
        report = check_book(chapters)
        by_code = {}
        for issue in report["issues"]:
            by_code.setdefault(issue["code"], []).append(issue)
        self.assertEqual(by_code["field_not_telugu"][0]["field"],
                         "tatparyam")
        self.assertEqual(by_code["field_not_telugu"][0]["scripts"],
                         {"devanagari": 8})
        mixed = by_code["non_telugu_script_in_field"][0]
        self.assertEqual(mixed["field"], "bhavam")
        self.assertEqual(mixed["severity"], "warning")

    def test_placeholder_and_incomplete_pratipadartha(self):
        chapters = [{"title": "A", "verses": [
            verse(1, tatparyam="అర్థం తయారుకాలేదు",
                  pratipadartha=[{"word": "ధర్మః", "meaning": ""}]),
        ]}]
        codes = {i["code"] for i in check_book(chapters)["issues"]}
        self.assertIn("placeholder_meaning", codes)
        self.assertIn("incomplete_pratipadartha_entry", codes)

    def test_unreadable_and_prose_not_faulted_for_verse_fields(self):
        chapters = [{"title": "A", "verses": [
            {"id": "u1", "number": "1", "text": UNREADABLE,
             "kind": "unreadable"},
            {"id": "p1", "number": "2", "text": "A paragraph.",
             "kind": "paragraph", "translation": "ఒక పేరా."},
            {"id": "p2", "number": "3", "text": "Another.",
             "kind": "paragraph", "translation": ""},
        ]}]
        report = check_book(chapters)
        self.assertEqual(report["summary"]["unreadable_count"], 1)
        self.assertEqual(report["summary"]["prose_count"], 2)
        codes = [i["code"] for i in report["issues"]]
        self.assertEqual(codes.count("missing_translation"), 1)
        self.assertNotIn("missing_bhavam", codes)

    def test_term_variants_with_verse_refs(self):
        chapters = [{"title": "A", "verses": [
            verse(1, tatparyam="శౌనకుడు వచ్చెను."),
            verse(2, tatparyam="శౌనకుడూ పలికెను."),
        ]}]
        report = check_book(chapters, glossary={"శౌనకుడు": "sage"})
        self.assertEqual(len(report["term_variants"]), 1)
        refs = report["term_variants"][0]["refs"]
        self.assertEqual(refs[0]["verse_number"], 2)
        self.assertIn("term_variant",
                      {i["code"] for i in report["issues"]})

    def test_check_book_bad_shape_reports_not_raises(self):
        report = check_book(None)
        self.assertFalse(report["ok"])
        self.assertEqual(report["summary"]["verse_count"], 0)


if __name__ == "__main__":
    unittest.main()
