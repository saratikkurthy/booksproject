import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.book_processing import (
    TranslationMemory,
    accessibility_check,
    apply_glossary_overrides,
    apply_glossary_overrides_to_hints,
    approved_pratipadartha_to_tm,
    bibliography_entries,
    build_index,
    compare_model_samples,
    extract_approved_pratipadartha,
    footnotes_from_notes,
    merge_glossary_overrides,
    multi_volume_split,
    pdf_metadata,
    plan_incremental,
    print_options,
    score_verse_output,
    select_verse_range,
    tm_add,
    tm_export,
    tm_import,
    tm_lookup,
    validate_print_options,
)
from telugu_book.models import Chapter, Verse, WordMeaning

SOURCE = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः"
# Long enough Telugu fields to clear the detailed-bhavam floor.
TAT = "ధర్మక్షేత్రమైన కురుక్షేత్రంలో యుద్ధం చేయాలని కోరినవారు అందరూ చేరారు అని చెప్పబడింది"
VIV = (TAT + " ఈ క్షేత్రం ధర్మానికి నిలయం కాబట్టి అక్కడ జరిగే యుద్ధం "
       "కేవలం రాజ్యం కోసం కాదు ధర్మం కోసం అని భావం స్పష్టం అవుతుంది మరింత వివరంగా")
BHAVAM = (VIV + " మనిషి జీవితంలో ప్రతి రోజూ ధర్మం మరియు కోరిక మధ్య పోరాటం "
          "జరుగుతూనే ఉంటుంది అందుకే ఈ శ్లోకం మన అంతరంగ యుద్ధాన్ని కూడా "
          "సూచిస్తుంది అని అర్థం చేసుకోవాలి ధైర్యంగా నిలబడాలి అని బోధిస్తుంది")


def good_verse(**overrides):
    verse = {
        "id": "v000001", "global_index": 1, "chapter_index": 1,
        "number": "1", "devanagari": SOURCE,
        "telugu": "ధర్మక్షేత్రే కురుక్షేత్రే సమవేతా యుయుత్సవః",
        "pratipadartha": [
            {"word": "ధర్మక్షేత్రే", "meaning": "ధర్మక్షేత్రంలో"},
            {"word": "కురుక్షేత్రే", "meaning": "కురుక్షేత్రంలో"},
            {"word": "సమవేతాః", "meaning": "చేరినవారు"},
            {"word": "యుయుత్సవః", "meaning": "యుద్ధం కోరినవారు"},
        ],
        "tatparyam": TAT, "summary": VIV, "bhavam": BHAVAM,
        "status": "done", "source_page": 3,
    }
    verse.update(overrides)
    return verse


def make_book():
    chapter1 = Chapter(index=1, title_devanagari="प्रथमोऽध्यायः",
                       title_telugu="మొదటి అధ్యాయం")
    chapter2 = Chapter(index=2, title_devanagari="द्वितीयोऽध्यायः",
                       title_telugu="రెండో అధ్యాయం")
    chapter3 = Chapter(index=3, title_devanagari="तृतीयोऽध्यायः",
                       title_telugu="మూడో అధ్యాయం")
    verses = []
    for i in range(1, 5):
        verses.append(Verse(
            id=f"v00000{i}", global_index=i, chapter_index=1,
            number=str(i), devanagari=SOURCE, telugu="ధర్మక్షేత్రే",
            pratipadartha=[WordMeaning("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో"),
                           WordMeaning("ధర్మం", "ధర్మము")],
            tatparyam=TAT, summary=VIV, bhavam=BHAVAM,
            note="పాఠాంతరం ఉంది." if i == 1 else "",
            source_page=2 + i, status="done",
            image_path="img1.png" if i == 1 else None,
            image_caption="క్షేత్ర దృశ్యం" if i == 1 else ""))
    verses.append(Verse(
        id="v000005", global_index=5, chapter_index=2, number="1",
        devanagari="दृष्ट्वा तु पाण्डवानीकम्", telugu="దృష్ట్వా తు",
        pratipadartha=[WordMeaning("దృష్ట్వా", "చూచి")],
        tatparyam=TAT, summary=VIV, bhavam=BHAVAM,
        source_page=10, status="pending"))
    verses.append(Verse(
        id="v000006", global_index=6, chapter_index=2, number="2",
        devanagari="", source_text="The river flows.",
        translation="నది ప్రవహిస్తుంది.", telugu="నది ప్రవహిస్తుంది.",
        source_language="english", kind="paragraph",
        source_page=11, status="done"))
    chapters = [chapter1, chapter2, chapter3]
    grouped = [(chapter1, verses[:4]), (chapter2, verses[4:]),
               (chapter3, [])]
    return chapters, verses, grouped


class ScoreTests(unittest.TestCase):
    def test_good_verse_scores_high_and_json(self):
        result = score_verse_output(good_verse(), SOURCE)
        json.dumps(result, ensure_ascii=False)
        self.assertGreaterEqual(result["total"], 85)
        self.assertEqual(result["missing_fields"], [])
        self.assertEqual(result["breakdown"]["completeness"], 40)
        self.assertAlmostEqual(
            sum(result["breakdown"].values()), result["total"], places=1)
        self.assertGreater(result["telugu_ratio"], 0.95)

    def test_empty_and_placeholder_and_mixed_script(self):
        empty = score_verse_output({}, SOURCE)
        self.assertLess(empty["total"], 20)
        self.assertIn("missing tatparyam", empty["issues"])
        bad = score_verse_output(good_verse(
            tatparyam="అర్థం తయారుకాలేదు", bhavam="This is English only text"),
            SOURCE)
        self.assertEqual(bad["placeholder_fields"], ["tatparyam"])
        self.assertLess(bad["breakdown"]["placeholder"], 15)
        self.assertLess(bad["breakdown"]["script"], 25)
        self.assertLess(bad["total"],
                        score_verse_output(good_verse(), SOURCE)["total"])

    def test_short_bhavam_and_vivaranam_issues(self):
        result = score_verse_output(
            good_verse(summary=TAT, bhavam="చిన్న భావం."), SOURCE)
        self.assertIn("vivaranam not longer than tatparyam",
                      result["issues"])
        self.assertIn("bhavam below detailed-length floor", result["issues"])

    def test_prose_mode_only_needs_translation(self):
        result = score_verse_output(
            {"id": "v1", "kind": "paragraph", "source_language": "english",
             "source_text": "The river flows to the sea today.",
             "translation": "నది ఈ రోజు సముద్రంలో కలుస్తుంది."})
        self.assertEqual(result["mode"], "prose")
        self.assertEqual(result["missing_fields"], [])
        self.assertGreater(result["total"], 80)

    def test_verse_object_and_vivaranam_alias(self):
        verse = Verse(id="v1", global_index=1, chapter_index=1, number="1",
                      devanagari=SOURCE, telugu="ధర్మక్షేత్రే",
                      pratipadartha=[WordMeaning("ధర్మం", "ధర్మము")],
                      tatparyam=TAT, summary=VIV, bhavam=BHAVAM)
        self.assertGreater(score_verse_output(verse)["total"], 70)
        alias = good_verse()
        alias["vivaranam"] = alias.pop("summary")
        self.assertNotIn("vivaranam",
                         score_verse_output(alias, SOURCE)["missing_fields"])


class CompareTests(unittest.TestCase):
    def test_winner_rows_and_totals(self):
        samples_a = [good_verse(),
                     good_verse(id="v000002", number="2")]
        samples_b = [good_verse(bhavam="", summary=""),
                     good_verse(id="v000002", number="2",
                                tatparyam="అర్థం తయారుకాలేదు")]
        result = compare_model_samples(samples_a, samples_b,
                                       label_a="gemma", label_b="qwen")
        json.dumps(result, ensure_ascii=False)
        self.assertEqual(result["recommended_winner"], "A")
        self.assertEqual(result["recommended_label"], "gemma")
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(result["rows"][0]["winner"], "A")
        self.assertGreater(result["rows"][0]["delta"], 0)
        self.assertEqual(result["totals"]["a"]["wins"], 2)
        self.assertEqual(result["totals"]["b"]["placeholder_count"], 1)
        self.assertIn("cannot judge", result["note"])

    def test_tie_and_empty_and_wrapper_and_alignment(self):
        tie = compare_model_samples([good_verse()], [good_verse()])
        self.assertEqual(tie["recommended_winner"], "tie")
        empty = compare_model_samples([], [])
        self.assertIsNone(empty["recommended_winner"])
        self.assertEqual(empty["rows"], [])
        wrapped = compare_model_samples(
            {"model": "model-a", "verses": [good_verse()]},
            {"v000001": good_verse(bhavam="")})
        self.assertEqual(wrapped["label_a"], "model-a")
        self.assertEqual(wrapped["rows"][0]["key"], "v000001")
        # Unkeyed samples pair positionally with keyed ones.
        unkeyed = good_verse()
        del unkeyed["id"]
        paired = compare_model_samples([unkeyed], [good_verse()])
        self.assertEqual(len(paired["rows"]), 1)
        self.assertIsNotNone(paired["rows"][0]["delta"])

    def test_missing_side(self):
        result = compare_model_samples(
            [good_verse()], [good_verse(id="v999999", number="9")])
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual({r["winner"] for r in result["rows"]}, {"A", "B"})


class TranslationMemoryTests(unittest.TestCase):
    def test_add_lookup_dedupe_update(self):
        tm = {"version": 1, "entries": []}
        tm_add(tm, "धर्मः", "ధర్మము")
        tm_add(tm, " धर्मः ", "ధర్మం")  # same normalised source+kind
        self.assertEqual(len(tm["entries"]), 1)
        hit = tm_lookup(tm, "धर्मः।")
        self.assertEqual(hit["target"], "ధర్మం")
        self.assertEqual(hit["count"], 2)
        self.assertIsNone(tm_lookup(tm, "कर्म"))
        self.assertIsNone(tm_lookup(tm, "धर्मः", kind="translation"))
        tm_add(tm, "धर्मः", "dharma", kind="translation")
        self.assertEqual(len(tm["entries"]), 2)
        with self.assertRaises(ValueError):
            tm_add(tm, "", "x")
        with self.assertRaises(ValueError):
            tm_add(None, "a", "b")

    def test_export_import_round_trip_and_shapes(self):
        tm = TranslationMemory()
        tm.add("धर्मः", "ధర్మము")
        tm.add("कर्म", "కర్మ")
        exported = tm_export(tm)
        self.assertIn("ధర్మము", exported)
        imported = tm_import(exported)
        self.assertEqual(tm_lookup(imported, "कर्म")["target"], "కర్మ")
        self.assertEqual(len(TranslationMemory.from_json(exported)), 2)
        from_map = tm_import({"धर्मः": "ధర్మము"})
        self.assertEqual(tm_lookup(from_map, "धर्मः")["kind"], "general")
        from_list = tm_import([{"word": "धर्मः", "meaning": "ధర్మము"},
                               {"bad": True}, ["कर्म", "కర్మ"]])
        self.assertEqual(len(from_list["entries"]), 2)
        self.assertEqual(tm_import("")["entries"], [])
        json.dumps(imported, ensure_ascii=False)

    def test_glossary_overrides_exact_term_only(self):
        overrides = {"ధర్మము": "ధర్మం", "धर्मः": "ధర్మః"}
        self.assertEqual(
            apply_glossary_overrides("ధర్మము గొప్పది, ధర్మములో కాదు", overrides),
            "ధర్మం గొప్పది, ధర్మములో కాదు")
        self.assertEqual(
            apply_glossary_overrides_to_hints("धर्मः ≈ ధర్మము", overrides),
            "ధర్మః ≈ ధర్మం")
        self.assertEqual(
            apply_glossary_overrides(["ధర్మము", "కర్మ"], overrides),
            ["ధర్మం", "కర్మ"])
        self.assertEqual(
            apply_glossary_overrides({"ధర్మము": "ధర్మము"}, overrides),
            {"ధర్మం": "ధర్మం"})
        self.assertEqual(apply_glossary_overrides("ధర్మము", {}), "ధర్మము")
        # Longest term wins.
        self.assertEqual(
            apply_glossary_overrides(
                "ధర్మ క్షేత్రం", {"ధర్మ": "X", "ధర్మ క్షేత్రం": "Y"}), "Y")
        self.assertEqual(
            merge_glossary_overrides({"a": "1"}, {"a": "2", "b": "3"}),
            {"a": "2", "b": "3"})

    def test_approved_pratipadartha_extraction(self):
        _chapters, verses, grouped = make_book()
        # Nothing approved -> nothing reused.
        self.assertEqual(extract_approved_pratipadartha(grouped), [])
        entries = extract_approved_pratipadartha(
            grouped, review_overrides={
                "v000001": {"reviewed": True},
                "v000002": {"reviewed": False},
                "v000003": {"reviewed": True, "pratipadartha": [
                    {"word": "కొత్త", "meaning": "కొత్త అర్థం"}]}})
        words = {e["word"] for e in entries}
        self.assertIn("ధర్మక్షేత్రే", words)
        self.assertIn("కొత్త", words)
        tm = approved_pratipadartha_to_tm(
            grouped, approved_ids=["v000001", "v000004"])
        hit = tm_lookup(tm, "ధర్మక్షేత్రే")
        self.assertEqual(hit["target"], "ధర్మక్షేత్రంలో")
        # Verse-level reviewed flag + pipeline shape.
        verses[0].__dict__["reviewed"] = True
        chapters, _v, _g = make_book()
        entries = extract_approved_pratipadartha(chapters, verses=verses)
        self.assertTrue(entries)
        json.dumps(entries, ensure_ascii=False)


class IndexBibliographyFootnoteVolumeTests(unittest.TestCase):
    def test_build_index_from_glossary_and_pratipadartha(self):
        chapters, verses, grouped = make_book()
        index = build_index(grouped, {"ధర్మక్షేత్రే": "ధర్మక్షేత్రంలో",
                                      "లేని పదం": "x"})
        json.dumps(index, ensure_ascii=False)
        by_term = {e["term"]: e for e in index["entries"]}
        self.assertEqual(by_term["ధర్మక్షేత్రే"]["ref_count"], 4)
        self.assertEqual(by_term["ధర్మక్షేత్రే"]["labels"],
                         ["1.1", "1.2", "1.3", "1.4"])
        self.assertIn("pratipadartha",
                      by_term["ధర్మక్షేత్రే"]["refs"][0]["fields"])
        self.assertEqual(by_term["లేని పదం"]["refs"], [])
        # No glossary: terms from pratipadartha; pipeline shape too.
        auto = build_index(chapters, verses=verses)
        self.assertGreater(auto["term_count"], 0)
        capped = build_index(grouped, {"ధర్మక్షేత్రే": "x"},
                             max_refs_per_term=2)
        self.assertEqual(capped["entries"][0]["ref_count"], 2)
        # build_glossary list shape.
        listed = build_index(grouped, [{"word": "దృష్ట్వా",
                                        "meaning": "చూచి", "count": 1,
                                        "verse_ids": ["v000005"]}])
        self.assertEqual(listed["entries"][0]["labels"], ["2.1"])

    def test_bibliography(self):
        entries = bibliography_entries(
            source_note="Scanned from archive.org",
            title="Varuna Purana", author="Anonymous", year="1900",
            publisher="Press", url="https://example.org/book")
        self.assertEqual(len(entries), 1)
        formatted = entries[0]["formatted"]
        self.assertTrue(formatted.startswith("Anonymous. Varuna Purana."))
        self.assertIn("Press, 1900.", formatted)
        self.assertIn("https://example.org/book", formatted)
        self.assertIn("Scanned from archive.org.", formatted)
        # Title repeated in source note is not duplicated; list input.
        entries = bibliography_entries(
            [{"title": "Gita", "source_note": "Gita"},
             "A plain note", {"title": ""}])
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["formatted"], "Gita.")
        self.assertEqual(bibliography_entries(), [])

    def test_footnotes_shapes(self):
        notes = footnotes_from_notes(
            ["మొదటి గమనిక", "", {"text": "రెండో", "verse_id": "v1"},
             "మొదటి గమనిక"])
        # Same text, no verse id on either -> duplicate collapses.
        self.assertEqual([n["number"] for n in notes], [1, 2])
        self.assertEqual(notes[0]["marker"], "[1]")
        self.assertEqual(notes[0]["formatted"], "1. మొదటి గమనిక")
        mapped = footnotes_from_notes({"v1": "అ", "v2": ["అ", "ఆ"]})
        self.assertEqual(len(mapped), 3)  # same text, different verses
        _c, _v, grouped = make_book()
        from_book = footnotes_from_notes(grouped)
        self.assertEqual(len(from_book), 1)
        self.assertEqual(from_book[0]["label"], "1.1")
        self.assertEqual(footnotes_from_notes(None), [])
        json.dumps(from_book, ensure_ascii=False)

    def test_multi_volume_split(self):
        chapters, verses, grouped = make_book()
        by_max = multi_volume_split(grouped, max_chapters_per_volume=2)
        self.assertEqual([v["chapter_indexes"] for v in by_max],
                         [[1, 2], [3]])
        self.assertEqual(by_max[0]["label"], "Volume 1 (Chapters 1-2)")
        self.assertEqual(by_max[0]["verse_count"], 6)
        self.assertEqual(by_max[1]["label"], "Volume 2 (Chapter 3)")
        balanced = multi_volume_split(chapters, volumes=2, verses=verses)
        self.assertEqual([v["chapter_count"] for v in balanced], [2, 1])
        single = multi_volume_split(chapters, verses=verses)
        self.assertEqual(len(single), 1)
        self.assertEqual(multi_volume_split([]), [])
        with self.assertRaises(ValueError):
            multi_volume_split(chapters, volumes=0)
        json.dumps(by_max, ensure_ascii=False)


class IncrementalTests(unittest.TestCase):
    def test_no_scope_processes_incomplete_only(self):
        chapters, verses, _g = make_book()
        plan = plan_incremental(chapters, verses=verses)
        self.assertEqual(plan["process_ids"], ["v000005"])
        self.assertEqual(plan["counts"]["reuse"], 5)
        json.dumps(plan, ensure_ascii=False)

    def test_new_pages_and_missing_page(self):
        _c, _v, grouped = make_book()
        plan = plan_incremental(grouped, new_pages=[10, 99])
        # Page 10 is v000005 (pending) -> process; page 99 missing.
        self.assertIn("v000005", plan["process_ids"])
        self.assertEqual(plan["missing_pages"], [99])
        self.assertTrue(any(u["kind"] == "page" for u in plan["process"]))
        # A complete verse on a new page is reused (checkpoint semantics),
        # unless forced.
        plan = plan_incremental(grouped, new_pages=(3, 4))
        self.assertEqual(plan["process_ids"], [])
        forced = plan_incremental(grouped, new_pages=(3, 4), force=True)
        self.assertEqual(forced["process_ids"], ["v000001", "v000002"])

    def test_chapter_and_verse_ranges_and_missing_chapter(self):
        _c, _v, grouped = make_book()
        plan = plan_incremental(grouped, chapter_range=(2, 4), force=True)
        self.assertEqual(plan["missing_chapters"], [4])
        self.assertIn("v000005", plan["process_ids"])
        self.assertNotIn("v000001", plan["process_ids"])
        plan = plan_incremental(grouped, chapter_range=1,
                                verse_range=(2, 3), force=True)
        self.assertEqual(plan["process_ids"], ["v000002", "v000003"])
        plan = plan_incremental(
            grouped, verse_range={"chapter": 1, "start": 1, "end": 1},
            force=True)
        self.assertEqual(plan["process_ids"], ["v000001"])
        plan = plan_incremental(grouped, verse_range=["2.1"])
        self.assertEqual(plan["process_ids"], ["v000005"])
        with self.assertRaises(ValueError):
            plan_incremental(grouped, chapter_range=(3, 1))

    def test_select_verse_range(self):
        chapters, verses, grouped = make_book()
        selected = select_verse_range(grouped, 1, 2, 3)
        self.assertEqual([v["id"] for v in selected],
                         ["v000002", "v000003"])
        self.assertIsInstance(selected[0]["pratipadartha"][0], dict)
        json.dumps(selected, ensure_ascii=False)
        self.assertEqual(len(select_verse_range(
            chapters, 1, verses=verses)), 4)
        self.assertEqual(
            [v["id"] for v in select_verse_range(grouped, 1, "1.4")],
            ["v000004"])
        self.assertEqual(select_verse_range(grouped, 99), [])
        with self.assertRaises(ValueError):
            select_verse_range(grouped, 1, 3, 2)


class PrintExportTests(unittest.TestCase):
    def test_print_options_valid_and_normalised(self):
        result = print_options({"page_size": "a5", "margins_mm": 12,
                                "bleed_mm": 3, "grayscale": True})
        self.assertTrue(result["valid"], result["errors"])
        options = result["options"]
        self.assertEqual(options["page_size"], "A5")
        self.assertEqual((options["width_mm"], options["height_mm"]),
                         (148.0, 210.0))
        self.assertEqual(options["text_width_mm"], 124.0)
        self.assertTrue(options["grayscale"])
        letter = validate_print_options(page_size="Letter",
                                        orientation="landscape",
                                        margins_mm={"top": 10, "bottom": 10,
                                                    "inner": 20,
                                                    "outer": 15})
        self.assertTrue(letter["valid"], letter["errors"])
        self.assertGreater(letter["options"]["width_mm"],
                           letter["options"]["height_mm"])
        self.assertEqual(letter["options"]["margins_mm"]["left"], 20.0)
        self.assertTrue(print_options()["valid"])  # defaults
        json.dumps(result)

    def test_print_options_errors_and_warnings(self):
        bad = print_options({"page_size": "B5", "margins_mm": -1,
                             "bleed_mm": 99, "grayscale": "maybe"})
        self.assertFalse(bad["valid"])
        self.assertGreaterEqual(len(bad["errors"]), 4)
        squeezed = print_options({"page_size": "A5", "margins_mm": 60})
        self.assertFalse(squeezed["valid"])
        warned = print_options({"margins_mm": 3, "bleed_mm": 1})
        self.assertTrue(warned["valid"])
        self.assertTrue(warned["warnings"])

    def test_pdf_metadata(self):
        metadata = pdf_metadata(
            title="  Varuna   Purana ", author="Anonymous",
            subject="Telugu book", keywords="varuna, purana; Varuna",
            language="te")
        self.assertEqual(metadata["title"], "Varuna Purana")
        self.assertEqual(metadata["keywords"], ["varuna", "purana"])
        self.assertEqual(metadata["pdf_info"]["/Title"], "Varuna Purana")
        self.assertEqual(metadata["pdf_info"]["/Keywords"],
                         "varuna, purana")
        empty = pdf_metadata()
        self.assertEqual(empty["author"], "")  # nothing invented
        self.assertEqual(empty["pdf_info"], {})
        json.dumps(metadata)

    def test_accessibility_check(self):
        chapters, verses, grouped = make_book()
        toc = {"chap_1": 5, "chap_2": 40, "chap_3": 60}
        bookmarks = [{"title": "మొదటి అధ్యాయం", "bookmark": "chap_1"},
                     {"title": "రెండో అధ్యాయం", "bookmark": "chap_2"},
                     {"title": "మూడో అధ్యాయం", "bookmark": "chap_3"}]
        report = accessibility_check(grouped, toc=toc, bookmarks=bookmarks)
        json.dumps(report, ensure_ascii=False)
        self.assertTrue(report["passed"], report["issues"])
        self.assertEqual(report["checks"]["images"]["total"], 1)
        self.assertEqual(len(report["checks"]["images"]["caption_only"]), 1)

        # Missing TOC/bookmarks info is a warning, not a silent pass.
        unchecked = accessibility_check(chapters, verses=verses)
        self.assertTrue(unchecked["passed"])
        self.assertEqual(unchecked["warning_count"], 3)  # toc, bookmarks,
        # caption-only image

        # Untitled chapter, chapter missing from TOC, undescribed image.
        bad_chapters = [Chapter(index=1, title_devanagari="",
                                title_telugu=""),
                        Chapter(index=2, title_devanagari="x",
                                title_telugu="రెండో")]
        bad_verses = [Verse(id="v1", global_index=1, chapter_index=2,
                            number="1", devanagari="x",
                            image_path="scene.png")]
        bad = accessibility_check(
            bad_chapters, toc=[{"title": "రెండో", "bookmark": "chap_2"}],
            bookmarks=["chap_2"], verses=bad_verses)
        self.assertFalse(bad["passed"])
        codes = {i["code"] for i in bad["issues"]}
        self.assertIn("missing_heading", codes)
        self.assertIn("chapter_missing_from_toc", codes)
        self.assertIn("image_missing_alt_text", codes)
        self.assertLess(bad["score"], 100)
        # Alt text satisfies the image check; dict-form toc argument.
        good = accessibility_check(
            grouped, toc={"toc": toc, "bookmarks": bookmarks},
            images=[{"path": "cover.png", "alt_text": "Cover art"}])
        self.assertEqual(good["checks"]["images"]["with_alt_text"], 1)


if __name__ == "__main__":
    unittest.main()
