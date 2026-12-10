import csv
import io
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.models import Chapter, Verse, WordMeaning
from telugu_book.productive import (
    compare_books,
    compare_texts,
    correction_progress,
    daily_goal_progress,
    export_annotations,
    export_chat,
    export_study_notes,
    flashcards_from_pratipadartha,
    flashcards_to_anki_csv,
    format_citation,
    page_copy_text,
    quality_queue,
    quality_summary,
    reading_position,
    reading_progress,
    reading_streak,
    search_books,
    verse_copy_text,
)


def make_book(book_id="job1", title="వరుణ పురాణం"):
    return {
        "id": book_id,
        "title": title,
        "status": "done",
        "chapters": [
            {"index": 1, "title_telugu": "మొదటి అధ్యాయం",
             "title_devanagari": "प्रथमोऽध्यायः"},
            {"index": 2, "title_telugu": "రెండో అధ్యాయం"},
        ],
        "verses": [
            {"id": "v000001", "global_index": 1, "chapter_index": 1,
             "number": "1", "devanagari": "धर्मक्षेत्रे कुरुक्षेत्रे",
             "telugu": "ధర్మక్షేత్రే కురుక్షేత్రే",
             "pratipadartha": [
                 {"word": "ధర్మక్షేత్రే", "meaning": "ధర్మక్షేత్రంలో"},
                 {"word": "కురుక్షేత్రే", "meaning": "కురుక్షేత్రంలో"}],
             "tatparyam": "ధర్మక్షేత్రంలో యోధులు చేరారు.",
             "summary": "వివరణ ఒకటి.", "bhavam": "భావం ఒకటి.",
             "source_page": 3, "status": "done", "quality_flags": []},
            {"id": "v000002", "global_index": 2, "chapter_index": 1,
             "number": "2", "devanagari": "दृष्ट्वा तु पाण्डवानीकम्",
             "telugu": "దృష్ట్వా తు పాండవానీకమ్",
             "pratipadartha": [
                 {"word": "దృష్ట్వా", "meaning": "చూచి"},
                 {"word": "ధర్మక్షేత్రే", "meaning": "ధర్మక్షేత్రంలో"},
                 {"word": "తు", "meaning": "అర్థం తయారుకాలేదు"}],
             "tatparyam": "పాండవ సైన్యాన్ని చూచి పలికెను.",
             "summary": "వివరణ రెండు.", "bhavam": "భావం రెండు.",
             "source_page": 4, "status": "done",
             "quality_flags": ["bhavam too short"]},
            {"id": "v000003", "global_index": 3, "chapter_index": 2,
             "number": "1", "devanagari": "The River flows.",
             "source_text": "The River flows.",
             "translation": "నది ప్రవహిస్తుంది.",
             "telugu": "నది ప్రవహిస్తుంది.",
             "source_language": "english", "kind": "paragraph",
             "source_page": 9, "status": "failed",
             "quality_flags": ["missing translation"]},
        ],
        "notes": [
            {"id": "n1", "verse_id": "v000001", "author": "Family",
             "text": "ముఖ్యమైన శ్లోకం", "bookmark": True,
             "created_at": "2026-12-09T10:00:00Z"},
        ],
        "chat": [
            {"role": "user", "content": "ధర్మక్షేత్రం అంటే ఏమిటి?",
             "time": "2026-12-09T10:01:00Z"},
            {"role": "assistant",
             "content": "ధర్మం నిలిచే క్షేత్రం [Verse 1 (PDF page 3)].",
             "sources": [{"id": "v000001",
                          "label": "Verse 1 (PDF page 3)"}],
             "time": "2026-12-09T10:01:05Z"},
        ],
        "report": {"verses_found": 3, "page_status": [
            {"page": 3, "status": "done", "chars": 500,
             "mean_confidence": 92.0, "low_confidence_lines": 0},
            {"page": 4, "status": "done", "chars": 400,
             "mean_confidence": 45.0, "low_confidence_lines": 6},
        ]},
    }


class ReadingTests(unittest.TestCase):
    def test_progress_counts_book_and_clamps(self):
        book = make_book()
        self.assertEqual(reading_progress(book, 2)["percent"], 66.7)
        self.assertEqual(reading_progress(book, 99)["completed"], 3)
        self.assertTrue(reading_progress(10, 10)["is_complete"])
        self.assertEqual(reading_progress(0, 0)["percent"], 0.0)
        self.assertEqual(reading_progress(None, None)["total"], 0)

    def test_progress_read_ids_ignores_unknown_and_duplicates(self):
        result = reading_progress(make_book(),
                                  read_ids=["v000001", "v000001", "nope"])
        self.assertEqual((result["completed"], result["remaining"]), (1, 2))

    def test_position_by_id_index_and_unknown(self):
        book = make_book()
        pos = reading_position(book, "v000002")
        self.assertEqual((pos["index"], pos["position"], pos["label"]),
                         (1, 2, "1.2"))
        self.assertEqual(pos["previous_id"], "v000001")
        self.assertEqual(pos["next_id"], "v000003")
        self.assertEqual(pos["chapter_title"], "మొదటి అధ్యాయం")
        self.assertEqual(pos["source_page"], 4)
        self.assertFalse(reading_position(book, "missing")["found"])
        self.assertTrue(reading_position(book, current_index=99)["is_last"])
        self.assertEqual(reading_position([])["index"], -1)
        self.assertEqual(reading_position(book)["unit_id"], "v000001")

    def test_position_accepts_dataclasses(self):
        chapter = Chapter(index=1, title_devanagari="अ", title_telugu="అ")
        verse = Verse(id="v1", global_index=1, chapter_index=1, number="1",
                      devanagari="धर्मः", telugu="ధర్మః", source_page=2)
        pos = reading_position({"chapters": [chapter], "verses": [verse]},
                               "v1")
        self.assertEqual((pos["label"], pos["chapter_title"]), ("1.1", "అ"))

    def test_streak_shapes_goal_and_unbroken_today(self):
        activity = {"2026-12-05": 12, "2026-12-06": 3,
                    "2026-12-07": 12, "2026-12-08": 15}
        streak = reading_streak(activity, today="2026-12-09",
                                daily_goal=10)
        # 12-06 missed the goal; today not yet read, streak through 12-08.
        self.assertEqual(streak["current_streak"], 2)
        self.assertEqual(streak["longest_streak"], 2)
        self.assertEqual(streak["active_days"], 4)
        self.assertFalse(streak["goal_met_today"])
        self.assertEqual(streak["last_active_date"], "2026-12-08")

    def test_streak_list_of_dicts_and_future_ignored(self):
        activity = [{"date": "2026-12-08", "verses": 5},
                    {"created_at": "2026-12-09T08:00:00Z", "count": 2},
                    "2026-12-10", date(2026, 12, 7), "garbage", None]
        streak = reading_streak(activity, today=date(2026, 12, 9))
        self.assertEqual(streak["current_streak"], 3)
        self.assertEqual(streak["today_count"], 2)
        self.assertTrue(streak["goal_met_today"])
        self.assertEqual(reading_streak(None, today="2026-12-09")
                         ["current_streak"], 0)

    def test_daily_goal_progress(self):
        result = daily_goal_progress(
            [{"date": "2026-12-09", "pages": 7}], 10, today="2026-12-09")
        self.assertEqual((result["completed"], result["remaining"],
                          result["percent"], result["met"]),
                         (7, 3, 70.0, False))
        self.assertTrue(daily_goal_progress([], 0, today="2026-12-09")["met"])


class ExportTests(unittest.TestCase):
    def test_annotations_markdown_and_txt(self):
        annotations = [
            {"quote": "ధర్మక్షేత్రే", "note": "ముఖ్యం", "label": "1.1",
             "source_page": 3, "author": "Sarat", "color": "yellow",
             "tags": ["gita", "important"], "created_at": "2026-12-09"},
            {"id": "n2", "verse_id": "v000002", "author": "Family",
             "text": "", "bookmark": True},
            {"text": ""}, None, "plain note",
        ]
        md = export_annotations(annotations, book_title="గీత")
        self.assertIn("# Highlights and annotations", md)
        self.assertIn("## 1.1 (page 3)", md)
        self.assertIn("> ధర్మక్షేత్రే", md)
        self.assertIn("ముఖ్యం", md)
        self.assertIn("tags: gita, important", md)
        self.assertIn("bookmark", md)
        self.assertIn("plain note", md)
        txt = export_annotations(annotations, format="txt")
        self.assertIn('"ధర్మక్షేత్రే"', txt)
        self.assertNotIn("##", txt)
        self.assertIn("No highlights", export_annotations([]))
        # notes.json wrapper shape
        self.assertIn("ముఖ్యమైన శ్లోకం",
                      export_annotations({"notes": make_book()["notes"]}))

    def test_chat_export_keeps_sources(self):
        md = export_chat(make_book()["chat"], book_title="వరుణ పురాణం")
        self.assertIn("## Q1", md)
        self.assertIn("ధర్మక్షేత్రం అంటే ఏమిటి?", md)
        self.assertIn("Sources: Verse 1 (PDF page 3)", md)
        txt = export_chat([{"question": "Q?", "answer": "A.",
                            "sources": ["Verse 2"]}], format="text")
        self.assertIn("Answer:", txt)
        self.assertIn("Sources: Verse 2", txt)
        self.assertIn("No chat", export_chat(None))
        with self.assertRaises(ValueError):
            export_chat([], format="pdf")

    def test_combined_study_notes(self):
        book = make_book()
        md = export_study_notes(book["notes"], book["chat"],
                                book_title=book["title"])
        self.assertTrue(md.startswith("# Study notes"))
        self.assertIn("## Highlights and annotations", md)
        self.assertIn("## Chat Q&A", md)
        self.assertIn("ముఖ్యమైన శ్లోకం", md)
        self.assertIn("No highlights", export_study_notes())


class FlashcardTests(unittest.TestCase):
    def test_from_book_dedupes_and_skips_placeholder(self):
        cards = flashcards_from_pratipadartha(make_book())
        self.assertEqual(len(cards), 3)  # repeat merged, placeholder skipped
        first = cards[0]
        self.assertEqual((first["front"], first["back"]),
                         ("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో"))
        self.assertEqual(first["occurrences"], 2)
        self.assertEqual(first["verse_ids"], ["v000001", "v000002"])
        self.assertEqual(first["label"], "1.1")
        self.assertIn("వరుణ_పురాణం", first["tags"])
        self.assertIn("chapter-1", first["tags"])

    def test_sources_reverse_context_limit(self):
        verse = {"id": "v1", "chapter_index": 1, "number": "1",
                 "telugu": "ధర్మః", "pratipadartha": "ధర్మః = ధర్మం; చ = మరియు"}
        cards = flashcards_from_pratipadartha(
            verse, reverse=True, include_context=True)
        self.assertEqual(cards[0]["front"], "ధర్మం")
        self.assertIn("ధర్మః", cards[0]["back"])
        glossary = [{"word": "च", "meaning": "మరియు", "count": 9,
                     "verse_ids": ["v1", "v2"]}]
        card = flashcards_from_pratipadartha(glossary)[0]
        self.assertEqual((card["occurrences"], card["verse_id"]), (9, "v1"))
        self.assertEqual(len(flashcards_from_pratipadartha(
            make_book(), dedupe=False)), 4)
        self.assertEqual(len(flashcards_from_pratipadartha(
            make_book(), limit=1)), 1)
        self.assertEqual(flashcards_from_pratipadartha(None), [])
        # A verse's pratipadartha as WordMeaning objects also works.
        self.assertEqual(
            flashcards_from_pratipadartha([WordMeaning("అ", "ఆ")])[0]
            ["front"], "అ")

    def test_anki_csv(self):
        cards = flashcards_from_pratipadartha(make_book(), limit=1)
        cards.append({"front": 'a,"b"\nline', "back": "<x> & y",
                      "tags": ["two words"]})
        text = flashcards_to_anki_csv(cards)
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(rows[0], ["Front", "Back", "Tags"])
        self.assertEqual(rows[1][0], "ధర్మక్షేత్రే")
        self.assertEqual(rows[2][0], "a,&quot;b&quot;<br>line")
        self.assertEqual(rows[2][1], "&lt;x&gt; &amp; y")
        self.assertEqual(rows[2][2], "two_words")
        plain = flashcards_to_anki_csv(cards, html_breaks=False,
                                       include_header=False)
        self.assertIn('a,""b""', plain)
        self.assertEqual(flashcards_to_anki_csv([]), "Front,Back,Tags\n")
        self.assertEqual(flashcards_to_anki_csv(None, include_tags=False),
                         "Front,Back\n")


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.other = {
            "id": "job2", "title": "గీత",
            "verses": [{"id": "g1", "global_index": 1, "chapter_index": 2,
                        "number": "47", "devanagari": "कर्मण्येवाधिकारस्ते",
                        "telugu": "కర్మణ్యేవాధికారస్తే",
                        "tatparyam": "కర్మ చేయడంలోనే నీకు అధికారం.",
                        "source_page": 20, "kind": "verse"}],
        }
        self.books = [make_book(), self.other]

    def test_cross_book_locations_and_snippets(self):
        results = search_books(self.books, "ధర్మక్షేత్రంలో")
        self.assertTrue(results)
        first = results[0]
        self.assertEqual((first["book_id"], first["book_title"],
                          first["verse_id"], first["label"],
                          first["source_page"]),
                         ("job1", "వరుణ పురాణం", "v000001", "1.1", 3))
        match = first["matches"][0]
        self.assertEqual(
            first["snippet"][match["snippet_start"]:match["snippet_end"]],
            "ధర్మక్షేత్రంలో")
        self.assertEqual(search_books(self.books, "కర్మ")[0]["book_id"],
                         "job2")
        # family notes are searchable
        note_hit = search_books(self.books, "ముఖ్యమైన")
        self.assertEqual(note_hit[0]["field"], "user_note")

    def test_multi_term_and_or_and_filters(self):
        # Both terms in verse 1 (different fields) -> AND matches.
        self.assertTrue(search_books(self.books, "ధర్మక్షేత్రే యోధులు"))
        self.assertEqual(search_books(self.books, "ధర్మక్షేత్రే కర్మ"), [])
        self.assertTrue(search_books(self.books, "ధర్మక్షేత్రే కర్మ",
                                     match_all_terms=False))
        self.assertEqual(
            search_books(self.books, "ధర్మక్షేత్రంలో",
                         fields=["tatparyam"])[0]["field"], "tatparyam")
        self.assertEqual(search_books(self.books, "ధర్మక్షేత్రంలో",
                                      book_ids=["job2"]), [])
        self.assertEqual(search_books(self.books, "నది",
                                      kinds=["verse"]), [])
        self.assertTrue(search_books(self.books, "నది",
                                     kinds=["paragraph"],
                                     source_languages=["english"]))
        self.assertEqual(search_books(self.books, "ధర్మక్షేత్రంలో",
                                      chapter_index=2), [])
        self.assertEqual(search_books(self.books, "ధర్మక్షేత్రంలో",
                                      min_page=10), [])
        self.assertEqual(len(search_books(self.books, "ధర్మక్షేత్రంలో",
                                          limit=1)), 1)
        self.assertEqual(search_books(self.books, "  "), [])
        self.assertEqual(search_books(None, "x"), [])
        # mapping-of-books and single-book shapes
        self.assertTrue(search_books({"job2": self.other}, "కర్మ"))
        self.assertTrue(search_books(self.other, "కర్మ"))


class QualityTests(unittest.TestCase):
    def test_queue_aggregates_flags_failed_and_low_ocr(self):
        queue = quality_queue(make_book())
        kinds = {(item["type"], item["label"]) for item in queue}
        self.assertIn(("quality_flag", "1.2"), kinds)
        self.assertIn(("quality_flag", "Paragraph 1"), kinds)
        self.assertIn(("low_ocr_confidence", "Page 4"), kinds)
        failed = [i for i in queue if i["verse_id"] == "v000003"][0]
        self.assertIn("generation failed", failed["flags"])
        page = [i for i in queue if i["type"] == "low_ocr_confidence"][0]
        self.assertEqual((page["mean_confidence"],
                          page["low_confidence_lines"]), (45.0, 6))
        severities = [i["severity"] for i in queue]
        self.assertEqual(severities, sorted(severities, reverse=True))

    def test_reviewed_excluded_and_progress(self):
        book = make_book()
        book["review_overrides"] = {"v000002": {"reviewed": True}}
        queue = quality_queue(book)
        self.assertNotIn("v000002", [i["verse_id"] for i in queue])
        self.assertIn("v000002", [i["verse_id"] for i in
                                  quality_queue(book, include_reviewed=True)])
        progress = correction_progress(book)
        self.assertEqual((progress["corrected"], progress["remaining"],
                          progress["total"]), (1, 2, 3))
        self.assertEqual(progress["percent"], 33.3)
        self.assertFalse(progress["is_complete"])
        self.assertTrue(correction_progress([])["is_complete"])

    def test_summary_and_flag_counts(self):
        summary = quality_summary([make_book(), make_book("job2", "గీత")])
        self.assertEqual(summary["total_units"], 6)
        self.assertEqual(summary["flagged_units"], 4)
        self.assertEqual(summary["failed_units"], 2)
        self.assertEqual(summary["low_ocr_pages"], 2)
        self.assertEqual(summary["low_ocr_lines"], 12)
        self.assertEqual(summary["flag_counts"]["bhavam too short"], 2)
        self.assertEqual(summary["queue_total"], 6)

    def test_ocr_shapes_fraction_confidence_and_flags_file(self):
        book = {"id": "scan", "title": "స్కాన్", "pages": [
            {"page": 1, "lines": [
                {"text": "తెలుగు పాఠం", "confidence": 0.42,
                 "words": [{"text": "తెలుగు", "confidence": 30},
                           {"text": "పాఠం", "confidence": 95}]}]}]}
        queue = quality_queue(book, ocr_threshold=0.6)
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue[0]["mean_confidence"], 42.0)
        self.assertEqual(queue[0]["low_confidence_words"][0]["text"],
                         "తెలుగు")
        flags_file = [{"id": "v9", "verse": 9, "chapter": 1, "number": "9",
                       "source_page": 5, "flags": ["missing bhavam"]}]
        item = quality_queue(flags_file)[0]
        self.assertEqual((item["verse_id"], item["label"],
                          item["source_page"]), ("v9", "1.9", 5))
        verse = {"id": "v1", "devanagari": "x", "ocr_confidence": 0.5}
        self.assertEqual(quality_queue([verse])[0]["type"],
                         "low_ocr_confidence")


class CompareTests(unittest.TestCase):
    def test_compare_texts(self):
        result = compare_texts("ఒకటి\nరెండు\nమూడు\n",
                               "ఒకటి\nరెండు మారింది\nనాలుగు\n",
                               include_diff=True)
        self.assertFalse(result["identical"])
        self.assertEqual(result["changed_lines"], 2)
        self.assertEqual(result["left"]["lines"], 3)
        self.assertGreater(result["added_words"], 0)
        self.assertIn("@@", result["unified_diff"])
        same = compare_texts("ధర్మం", "ధర్మం")
        self.assertTrue(same["identical"])
        self.assertEqual(same["similarity"], 1.0)
        self.assertEqual(compare_texts(None, "")["left"]["chars"], 0)

    def test_compare_books_by_id(self):
        left = make_book()
        right = make_book()
        right["verses"][0]["tatparyam"] = "మారిన తాత్పర్యం."
        right["verses"] = right["verses"][:2] + [
            dict(right["verses"][2], id="v000004")]
        result = compare_books(left, right)
        self.assertFalse(result["identical"])
        self.assertEqual(result["changed_units"], 1)
        self.assertEqual(result["unchanged_units"], 1)
        self.assertEqual(result["only_left"], ["v000003"])
        self.assertEqual(result["only_right"], ["v000004"])
        self.assertEqual(result["field_change_counts"], {"tatparyam": 1})
        change = result["changes"][0]
        self.assertEqual(change["label"], "1.1")
        self.assertIn("మారిన", change["field_diffs"]["tatparyam"]["right"])
        self.assertTrue(compare_books(left, make_book())["identical"])
        self.assertTrue(compare_books("ధర్మం", "ధర్మం")["identical"])


class CitationTests(unittest.TestCase):
    def test_format_citation_styles(self):
        book = make_book()
        verse = book["verses"][0]
        chapter = book["chapters"][0]
        self.assertEqual(
            format_citation(book, verse, chapter=chapter),
            "వరుణ పురాణం, Chapter 1 (మొదటి అధ్యాయం), Verse 1.1 "
            "(PDF page 3)")
        self.assertEqual(format_citation(book, verse, style="short"),
                         "వరుణ పురాణం 1.1 (p. 3)")
        self.assertIn("*వరుణ పురాణం*",
                      format_citation(book, verse, style="markdown"))
        quoted = format_citation(book, verse, include_quote=True)
        self.assertTrue(quoted.startswith('"ధర్మక్షేత్రే కురుక్షేత్రే" — '))
        self.assertEqual(format_citation("గీత", None, page=20),
                         "గీత (PDF page 20)")
        self.assertEqual(format_citation(), "")
        paragraph = book["verses"][2]
        self.assertIn("Paragraph 1", format_citation(book, paragraph))
        with self.assertRaises(ValueError):
            format_citation(book, verse, style="bibtex")

    def test_verse_and_page_copy_text(self):
        book = make_book()
        text = verse_copy_text(book["verses"][0], book=book,
                               chapter=book["chapters"][0])
        self.assertIn("వరుణ పురాణం — 1.1", text)
        self.assertIn("Devanagari:\nधर्मक्षेत्रे कुरुक्षेत्रे", text)
        self.assertIn("Pratipadartha:\nధర్మక్షేత్రే = ధర్మక్షేత్రంలో", text)
        self.assertIn("— వరుణ పురాణం, Chapter 1", text)
        md = verse_copy_text(book["verses"][0], book_title="గీత",
                             format="markdown", include_citation=False)
        self.assertIn("**Tatparyam:**", md)
        page = {"page": 7, "lines": [{"text": "మొదటి పంక్తి"},
                                     {"text": "రెండో పంక్తి"}]}
        copied = page_copy_text(page, book_title="స్కాన్ పుస్తకం")
        self.assertIn("మొదటి పంక్తి\nరెండో పంక్తి", copied)
        self.assertIn("— స్కాన్ పుస్తకం (PDF page 7)", copied)
        self.assertEqual(page_copy_text("పాఠం", include_citation=False),
                         "పాఠం\n")
        self.assertEqual(page_copy_text(None), "")

    def test_missing_fields_are_safe_everywhere(self):
        for result in (reading_progress({}, None),
                       reading_position({}),
                       quality_queue([{}, None, {"verses": [{}]}]),
                       search_books([{}], "x"),
                       flashcards_from_pratipadartha({})):
            self.assertIsNotNone(result)
        self.assertEqual(quality_summary(None)["total_units"], 0)
        self.assertEqual(compare_books(None, None)["left_units"], 0)


if __name__ == "__main__":
    unittest.main()
