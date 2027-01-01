import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.book_tools import (
    MAX_NOTE_TEXT_CHARS,
    NotesStore,
    add_note,
    build_glossary,
    delete_note,
    list_notes,
    load_notes,
    parse_pratipadartha,
    save_notes,
    search_book,
    update_note,
)
from telugu_book.models import Chapter, Verse, WordMeaning


def make_book():
    chapter1 = Chapter(index=1, title_devanagari="प्रथमोऽध्यायः",
                       title_telugu="మొదటి అధ్యాయం")
    chapter2 = Chapter(index=2, title_devanagari="द्वितीयोऽध्यायः",
                       title_telugu="రెండో అధ్యాయం")
    verse1 = Verse(
        id="v000001", global_index=1, chapter_index=1, number="1",
        devanagari="धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः",
        telugu="ధర్మక్షేత్రే కురుక్షేత్రే సమవేతా యుయుత్సవః",
        pratipadartha=[
            WordMeaning("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో"),
            WordMeaning("కురుక్షేత్రే", "కురుక్షేత్రంలో"),
            WordMeaning("సమవేతాః", "చేరినవారు"),
        ],
        tatparyam="ధర్మక్షేత్రంలో కురుక్షేత్రంలో యుద్ధం కోరినవారు చేరారు.",
        summary="వివరణ: క్షేత్రం ధర్మానికి నిలయం అని చెప్పబడింది.",
        bhavam="భావం: ధర్మం గెలవాలనే ఆకాంక్ష ఇక్కడ కనిపిస్తుంది.",
        note="గమనిక పాఠాంతరం ఉంది.",
        source_page=3, status="done")
    verse2 = Verse(
        id="v000002", global_index=2, chapter_index=1, number="2",
        devanagari="दृष्ट्वा तु पाण्डवानीकम्",
        telugu="దృష్ట్వా తు పాండవానీకమ్",
        pratipadartha=[
            WordMeaning("దృష్ట్వా", "చూచి"),
            WordMeaning("ధర్మక్షేత్రే", "ధర్మక్షేత్రంలో"),  # repeat: glossary
            WordMeaning("తు", "కానీ"),
        ],
        tatparyam="పాండవ సైన్యాన్ని చూచి దుర్యోధనుడు పలికెను.",
        summary="వివరణ రెండు.", bhavam="భావం రెండు.",
        source_page=3, status="done")
    verse3 = Verse(
        id="v000003", global_index=3, chapter_index=2, number="1",
        devanagari="",
        source_text="The River Varuna flows to the Sea.",
        translation="వరుణ నది సముద్రంలో కలుస్తుంది.",
        # Prose mirrors, as the pipeline stores them:
        telugu="వరుణ నది సముద్రంలో కలుస్తుంది.",
        source_language="english", kind="paragraph", status="done")
    verse3.devanagari = verse3.source_text
    chapters = [chapter1, chapter2]
    verses = [verse1, verse2, verse3]
    grouped = [(chapter1, [verse1, verse2]), (chapter2, [verse3])]
    return chapters, verses, grouped


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.chapters, self.verses, self.grouped = make_book()

    def test_telugu_search_grouped_and_pipeline_shapes(self):
        for results, title in (
                (search_book(self.grouped, "ధర్మక్షేత్రంలో"),
                 "మొదటి అధ్యాయం"),
                (search_book(self.chapters, "ధర్మక్షేత్రంలో",
                             verses=self.verses), "మొదటి అధ్యాయం"),
                # Flat verses carry no chapter, so no chapter title.
                (search_book(self.verses, "ధర్మక్షేత్రంలో"), "")):
            self.assertTrue(results)
            self.assertEqual(results[0]["verse_id"], "v000001")
            self.assertEqual(results[0]["label"], "1.1")
            self.assertEqual(results[0]["chapter_title"], title)
            fields = {r["field"] for r in results
                      if r["verse_id"] == "v000001"}
            self.assertIn("pratipadartha", fields)
            self.assertIn("tatparyam", fields)

    def test_devanagari_and_all_fields(self):
        results = search_book(self.grouped, "कुरुक्षेत्रे")
        self.assertEqual([r["field"] for r in results], ["devanagari"])
        for query, field in (("పాఠాంతరం", "note"),
                             ("ఆకాంక్ష", "bhavam"),
                             ("నిలయం", "summary"),
                             ("సముద్రంలో", "translation")):
            results = search_book(self.grouped, query)
            self.assertEqual([r["field"] for r in results], [field], query)

    def test_prose_mirrors_not_duplicated(self):
        results = search_book(self.grouped, "varuna")  # case-insensitive
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["field"], "source_text")
        self.assertEqual(results[0]["label"], "2.1")

    def test_multi_word_and_across_fields(self):
        # One term in devanagari, the other only in tatparyam.
        results = search_book(self.grouped, "धर्मक्षेत्रे చేరారు")
        self.assertEqual({r["verse_id"] for r in results}, {"v000001"})
        self.assertEqual({r["field"] for r in results},
                         {"devanagari", "tatparyam"})
        # A term absent from the verse excludes it entirely.
        self.assertEqual(
            search_book(self.grouped, "धर्मक्षेत्रे సముద్రంలో"), [])

    def test_snippet_offsets_highlight_exactly(self):
        text = "అ" * 200 + " ధర్మం " + "ఆ" * 200
        verse = Verse(id="v000009", global_index=9, chapter_index=1,
                      number="9", devanagari="", tatparyam=text)
        (result,) = search_book([verse], "ధర్మం", snippet_chars=60)
        match = result["matches"][0]
        self.assertEqual(text[result["match_start"]:result["match_end"]],
                         "ధర్మం")
        self.assertEqual(
            result["snippet"][match["snippet_start"]:match["snippet_end"]],
            "ధర్మం")
        self.assertEqual(
            result["snippet_start"] + match["snippet_start"],
            result["match_start"])
        self.assertTrue(result["snippet_truncated_start"])
        self.assertTrue(result["snippet_truncated_end"])

    def test_limit_and_empty_query(self):
        self.assertEqual(search_book(self.grouped, "  "), [])
        self.assertEqual(search_book(self.grouped, "ధర్మ"), 
                         search_book(self.grouped, "ధర్మ", limit=None))
        self.assertEqual(len(search_book(self.grouped, "ధర్మ", limit=2)), 2)
        self.assertEqual(search_book(self.grouped, "ధర్మ", limit=0), [])

    def test_user_notes_searched_and_count_for_and(self):
        notes = [{
            "id": "n1", "verse_id": "v000002", "author": "Amma",
            "text": "ఇది నాన్నగారికి ఇష్టమైన శ్లోకం", "bookmark": True,
        }, {
            "id": "n2", "verse_id": "v999999", "author": "Family",
            "text": "orphan ధర్మం note", "bookmark": False,
        }]
        results = search_book(self.grouped, "నాన్నగారికి", notes=notes)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["field"], "user_note")
        self.assertEqual(results[0]["note_id"], "n1")
        self.assertEqual(results[0]["author"], "Amma")
        self.assertTrue(results[0]["bookmark"])
        self.assertEqual(results[0]["label"], "1.2")
        # AND across verse text + family note.
        results = search_book(self.grouped, "पाण्डवानीकम् నాన్నగారికి",
                              notes=notes)
        self.assertEqual({r["field"] for r in results},
                         {"devanagari", "user_note"})
        # Orphan note still findable.
        results = search_book(self.grouped, "orphan", notes=notes)
        self.assertEqual([r["verse_id"] for r in results], ["v999999"])

    def test_dict_input_from_checkpoints(self):
        book = {"chapters": [c.to_dict() for c in self.chapters],
                "verses": [v.to_dict() for v in self.verses]}
        results = search_book(book, "కురుక్షేత్రంలో")
        self.assertTrue(results)
        self.assertEqual(results[0]["chapter_title"], "మొదటి అధ్యాయం")


class GlossaryTests(unittest.TestCase):
    def setUp(self):
        self.chapters, self.verses, self.grouped = make_book()

    def test_aggregation_count_and_verse_ids(self):
        glossary = build_glossary(self.grouped)
        by_word = {e["word"]: e for e in glossary}
        entry = by_word["ధర్మక్షేత్రే"]
        self.assertEqual(entry["meaning"], "ధర్మక్షేత్రంలో")
        self.assertEqual(entry["count"], 2)
        self.assertEqual(entry["verse_ids"], ["v000001", "v000002"])
        # Sorted by word.
        words = [e["word"] for e in glossary]
        self.assertEqual(words, sorted(words, key=str.casefold))
        # Pipeline shape gives the same glossary.
        self.assertEqual(build_glossary(self.chapters, verses=self.verses),
                         glossary)

    def test_dedupe_normalisation_and_meaning_variants(self):
        verse = Verse(
            id="v000010", global_index=10, chapter_index=1, number="10",
            devanagari="x",
            pratipadartha=[
                WordMeaning(" ధర్మః ", "ధర్మము."),
                WordMeaning("ధర్మః", " ధర్మము "),
                WordMeaning("ధర్మః।", "కర్తవ్యము"),
                WordMeaning("", "అర్థం"),          # malformed: no word
                WordMeaning("పదం", ""),            # malformed: no meaning
                WordMeaning("పదం", "—"),           # placeholder meaning
            ])
        glossary = build_glossary([verse])
        self.assertEqual(len(glossary), 2)
        counts = {e["meaning"]: e["count"] for e in glossary}
        self.assertEqual(counts, {"ధర్మము": 2, "కర్తవ్యము": 1})
        # Same verse listed once even when the entry repeats in it.
        for entry in glossary:
            self.assertEqual(entry["verse_ids"], ["v000010"])
        # min_count / limit / count sort.
        self.assertEqual(len(build_glossary([verse], min_count=2)), 1)
        self.assertEqual(build_glossary([verse], sort="count")[0]["count"], 2)
        self.assertEqual(len(build_glossary([verse], limit=1)), 1)

    def test_string_and_dict_pratipadartha(self):
        self.assertEqual(
            parse_pratipadartha("ధర్మః = ధర్మము; కర్మ = పని; చెత్త; = x; "
                                "ఖాళీ ="),
            [("ధర్మః", "ధర్మము"), ("కర్మ", "పని")])
        verse = {"id": "v000011", "chapter_index": 1, "number": "11",
                 "devanagari": "x",
                 "pratipadartha": "ధర్మః = ధర్మము; కర్మ = పని"}
        glossary = build_glossary([verse])
        self.assertEqual({e["word"] for e in glossary}, {"ధర్మః", "కర్మ"})
        verse["pratipadartha"] = [{"word": "ధర్మః", "meaning": "ధర్మము"},
                                  {"pada": "కర్మ", "artha": "పని"},
                                  "garbage", None, 42]
        self.assertEqual(len(build_glossary([verse])), 2)
        self.assertEqual(build_glossary([]), [])
        self.assertEqual(build_glossary(None), [])


class NotesStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.job_dir = Path(self.tmp.name) / "job1"
        self.store = NotesStore(self.job_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_crud_persistence_and_bookmark(self):
        self.assertEqual(self.store.list_notes(), [])
        note = self.store.add_note("v000001", "  మంచి శ్లోకం  ",
                                   author="Amma", bookmark=True)
        self.assertEqual(note["text"], "మంచి శ్లోకం")
        self.assertEqual(note["author"], "Amma")
        self.assertTrue(note["bookmark"])
        self.assertTrue(note["id"])
        self.assertEqual(note["created_at"], note["updated_at"])
        # Persisted per job dir as notes.json, readable by a new store.
        self.assertTrue((self.job_dir / "notes.json").is_file())
        data = json.loads((self.job_dir / "notes.json").read_text("utf-8"))
        self.assertEqual(data["notes"][0]["id"], note["id"])
        fresh = NotesStore(self.job_dir)
        self.assertEqual(fresh.list_notes(), [note])
        self.assertEqual(fresh.list_notes("v000001"), [note])
        self.assertEqual(fresh.list_notes("v000002"), [])
        self.assertEqual(fresh.list_notes(bookmark=True), [note])
        self.assertEqual(fresh.list_notes(bookmark=False), [])
        self.assertEqual(fresh.get_note(note["id"]), note)
        self.assertIsNone(fresh.get_note("nope"))
        # No temp files left behind by the atomic write.
        self.assertEqual([p.name for p in self.job_dir.iterdir()],
                         ["notes.json"])

        updated = fresh.update_note(note["id"], text="సవరించిన గమనిక",
                                    author="", bookmark=False)
        self.assertEqual(updated["text"], "సవరించిన గమనిక")
        self.assertEqual(updated["author"], "Family")  # default
        self.assertFalse(updated["bookmark"])
        self.assertEqual(updated["created_at"], note["created_at"])
        self.assertGreater(updated["updated_at"], note["updated_at"])
        self.assertEqual(NotesStore(self.job_dir).list_notes(), [updated])

        self.assertTrue(fresh.delete_note(note["id"]))
        self.assertFalse(fresh.delete_note(note["id"]))
        self.assertEqual(fresh.list_notes(), [])

    def test_bookmark_only_and_set_bookmark(self):
        note = self.store.add_note("v000002", "", bookmark=True)
        self.assertEqual(note["author"], "Family")
        self.assertEqual(note["text"], "")
        # Un-bookmarking an empty note / clearing text is rejected.
        with self.assertRaises(ValueError):
            self.store.update_note(note["id"], bookmark=False)
        self.store.delete_note(note["id"])

        created = self.store.set_bookmark("v000003", True, author="Nanna")
        self.assertTrue(created["bookmark"])
        again = self.store.set_bookmark("v000003", True)
        self.assertEqual(again["id"], created["id"])  # reused, not duped
        self.assertIsNone(self.store.set_bookmark("v000003", False))
        self.assertEqual(self.store.list_notes(), [])

        # Clearing a bookmark keeps a note that has text.
        noted = self.store.add_note("v000004", "text", bookmark=True)
        self.store.set_bookmark("v000004", False)
        kept = self.store.get_note(noted["id"])
        self.assertEqual(kept["text"], "text")
        self.assertFalse(kept["bookmark"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.store.add_note("v000001", "   ")  # empty, not bookmark
        with self.assertRaises(ValueError):
            self.store.add_note("../etc", "text")
        with self.assertRaises(ValueError):
            self.store.add_note("", "text")
        with self.assertRaises(ValueError):
            self.store.add_note("v000001", "x" * (MAX_NOTE_TEXT_CHARS + 1))
        with self.assertRaises(ValueError):
            self.store.add_note("v000001", "text", author="a" * 81)
        with self.assertRaises(KeyError):
            self.store.update_note("missing", text="x")
        note = self.store.add_note("v000001", "ok")
        with self.assertRaises(ValueError):
            self.store.update_note(note["id"], text="")
        self.assertEqual(self.store.list_notes(), [note])  # unchanged

    def test_module_level_helpers_and_save_load(self):
        note = add_note(self.job_dir, "v000001", "hello")
        self.assertEqual(load_notes(self.job_dir), [note])
        self.assertEqual(list_notes(self.job_dir, "v000001"), [note])
        changed = update_note(self.job_dir, note["id"], bookmark=True)
        self.assertTrue(changed["bookmark"])
        saved = save_notes(self.job_dir, [
            {"verse_id": "v000002", "text": "bulk", "bookmark": False}])
        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0]["id"] and saved[0]["created_at"])
        self.assertEqual(load_notes(self.job_dir), saved)
        self.assertTrue(delete_note(self.job_dir, saved[0]["id"]))

    def test_corrupt_file_reads_empty_and_is_backed_up(self):
        self.job_dir.mkdir(parents=True)
        (self.job_dir / "notes.json").write_text("{not json", "utf-8")
        self.assertEqual(self.store.list_notes(), [])
        note = self.store.add_note("v000001", "after corruption")
        self.assertEqual(self.store.list_notes(), [note])
        backups = list(self.job_dir.glob("notes.json.corrupt-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text("utf-8"), "{not json")

    def test_bare_list_format_accepted(self):
        self.job_dir.mkdir(parents=True)
        (self.job_dir / "notes.json").write_text(json.dumps([{
            "id": "abc", "verse_id": "v000001", "author": "Amma",
            "text": "old format", "bookmark": True,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }, {"bogus": True}]), "utf-8")
        notes = self.store.list_notes()
        self.assertEqual([n["id"] for n in notes], ["abc"])

    def test_concurrent_adds_from_many_instances(self):
        def add(index):
            NotesStore(self.job_dir).add_note(
                f"v{index:06d}", f"note {index}")

        threads = [threading.Thread(target=add, args=(i,))
                   for i in range(24)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        notes = self.store.list_notes()
        self.assertEqual(len(notes), 24)
        self.assertEqual(len({n["id"] for n in notes}), 24)


if __name__ == "__main__":
    unittest.main()
