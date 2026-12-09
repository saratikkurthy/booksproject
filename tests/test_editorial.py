import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.editorial import (
    STATUSES,
    add_comment,
    allowed_transitions,
    assign,
    can_transition,
    change_list,
    change_summary,
    diff_snapshots,
    export_annotations,
    import_annotations,
    make_snapshot,
    new_workflow,
    normalize_status,
    reopen_comment,
    resolve_comment,
    restore_snapshot,
    transition,
    unassign,
    validate_transition,
    workflow_summary,
)

NOW = "2026-12-09T10:00:00+00:00"


def book(title="వరుణ పురాణం", tatparyam="అర్థం ఒకటి."):
    return {
        "fields": {"title": title, "subtitle": ""},
        "design": {"template": "classic", "margins": [1.9, 1.8]},
        "metadata": {"author": "", "built_at": "t0"},
        "verses": [{"id": "v1", "tatparyam": tatparyam},
                   {"id": "v2", "tatparyam": "అర్థం రెండు."}],
    }


class SnapshotTests(unittest.TestCase):
    def test_make_and_restore_round_trip_isolated(self):
        data = book()
        snap = make_snapshot("before review", data, "Sarat", now=NOW,
                             snapshot_id="snap-1")
        self.assertEqual(snap["id"], "snap-1")
        self.assertEqual(snap["label"], "before review")
        self.assertEqual(snap["actor"], "Sarat")
        self.assertEqual(snap["created_at"], NOW)
        self.assertEqual(len(snap["content_hash"]), 64)
        data["fields"]["title"] = "mutated"
        restored = restore_snapshot(snap)
        self.assertEqual(restored["fields"]["title"], "వరుణ పురాణం")
        restored["verses"][0]["tatparyam"] = "mutated again"
        self.assertEqual(snap["data"]["verses"][0]["tatparyam"],
                         "అర్థం ఒకటి.")
        json.dumps(snap, ensure_ascii=False)  # fully JSON-able

    def test_tuples_normalised_and_bad_data_rejected(self):
        snap = make_snapshot("x", {"pair": (1, 2)}, now=NOW)
        self.assertEqual(snap["data"], {"pair": [1, 2]})
        for bad in ({"s": {1, 2}}, {"o": object()}, {1: "k"},
                    {"n": float("nan")}, {"b": b"bytes"}):
            with self.assertRaises(ValueError):
                make_snapshot("x", bad, now=NOW)
        cyclic = {}
        cyclic["self"] = cyclic
        with self.assertRaises(ValueError):
            make_snapshot("x", cyclic, now=NOW)
        with self.assertRaises(ValueError):
            make_snapshot("  ", {}, now=NOW)

    def test_restore_refuses_tampered_snapshot(self):
        snap = make_snapshot("x", book(), now=NOW)
        snap["data"]["fields"]["title"] = "tampered"
        with self.assertRaises(ValueError):
            restore_snapshot(snap)
        self.assertEqual(
            restore_snapshot(snap, verify=False)["fields"]["title"],
            "tampered")
        with self.assertRaises(ValueError):
            restore_snapshot({"label": "no data"})


class DiffTests(unittest.TestCase):
    def test_nested_list_and_field_changes(self):
        a = make_snapshot("a", book(), now=NOW)
        changed = book(title="కొత్త పేరు", tatparyam="సవరించిన అర్థం.")
        changed["metadata"]["built_at"] = "t1"
        del changed["fields"]["subtitle"]
        changed["design"]["cover"] = "navy"
        changed["verses"].append({"id": "v3", "tatparyam": "మూడు."})
        b = make_snapshot("b", changed, now=NOW)
        diff = diff_snapshots(a, b)
        by_path = {d["path"]: d for d in diff}
        self.assertEqual(by_path["fields.title"]["change"], "changed")
        self.assertEqual(by_path["fields.title"]["old"], "వరుణ పురాణం")
        self.assertEqual(by_path["fields.title"]["new"], "కొత్త పేరు")
        self.assertEqual(
            by_path["verses[0].tatparyam"]["new"], "సవరించిన అర్థం.")
        self.assertEqual(by_path["fields.subtitle"]["change"], "removed")
        self.assertFalse(by_path["fields.subtitle"]["new_present"])
        self.assertEqual(by_path["design.cover"]["change"], "added")
        self.assertFalse(by_path["design.cover"]["old_present"])
        self.assertEqual(by_path["verses[2]"]["change"], "added")
        self.assertEqual(by_path["verses[2]"]["new"]["id"], "v3")
        # Untouched verse/design values produce no entries.
        self.assertNotIn("verses[1].tatparyam", by_path)
        self.assertNotIn("design.template", by_path)

    def test_identical_raw_and_odd_keys_and_type_changes(self):
        self.assertEqual(diff_snapshots(book(), book()), [])
        diff = diff_snapshots({"a.b": 1, "flag": True, "n": 1},
                              {"a.b": 2, "flag": 1, "n": 1.0})
        by_path = {d["path"]: d for d in diff}
        self.assertIn('["a.b"]', by_path)       # dotted key is quoted
        self.assertIn("flag", by_path)          # True -> 1 is a change
        self.assertNotIn("n", by_path)          # 1 -> 1.0 is not
        diff = diff_snapshots({"x": {"deep": 1}}, {"x": "flat"})
        self.assertEqual(diff, [{
            "path": "x", "change": "changed", "old": {"deep": 1},
            "new": "flat", "old_present": True, "new_present": True}])
        # A real None is distinguishable from an absent key.
        diff = diff_snapshots({"x": None}, {})
        self.assertTrue(diff[0]["old_present"])
        self.assertIsNone(diff[0]["old"])

    def test_diff_does_not_alias_inputs(self):
        a, b = book(), book(title="new")
        diff = diff_snapshots(a, b)
        diff[0]["new"] = "mutated"
        self.assertEqual(b["fields"]["title"], "new")


class WorkflowTests(unittest.TestCase):
    def test_statuses_and_transitions(self):
        self.assertEqual(STATUSES,
                         ("draft", "review", "approved", "published"))
        self.assertEqual(normalize_status(" In-Review "), "review")
        self.assertEqual(allowed_transitions("draft"), ["review"])
        for current, target in (("draft", "review"), ("review", "draft"),
                                ("review", "approved"),
                                ("approved", "review"),
                                ("approved", "published"),
                                ("published", "draft")):
            self.assertTrue(can_transition(current, target))
            self.assertTrue(validate_transition(current, target))
        for current, target in (("draft", "approved"),
                                ("draft", "published"),
                                ("draft", "draft"),
                                ("published", "approved"),
                                ("review", "published")):
            self.assertFalse(can_transition(current, target))
            with self.assertRaises(ValueError):
                validate_transition(current, target)
        self.assertFalse(can_transition("bogus", "draft"))
        with self.assertRaises(ValueError):
            normalize_status("bogus")

    def test_transition_and_assignment_history_immutable(self):
        wf = new_workflow(assignee="wife", actor="Sarat", now=NOW)
        self.assertEqual(wf["status"], "draft")
        moved = transition(wf, "review", actor="wife", note="ready",
                           now=NOW)
        self.assertEqual(wf["status"], "draft")  # input untouched
        self.assertEqual(moved["status"], "review")
        self.assertEqual([h["kind"] for h in moved["history"]],
                         ["assignment", "transition"])
        self.assertEqual(moved["history"][-1]["from"], "draft")
        self.assertEqual(moved["history"][-1]["note"], "ready")
        reassigned = assign(moved, "Sarat", actor="wife", now=NOW)
        self.assertEqual(reassigned["assignee"], "Sarat")
        self.assertEqual(unassign(reassigned, now=NOW)["assignee"], "")
        with self.assertRaises(ValueError):
            assign(moved, "  ")
        with self.assertRaises(ValueError):
            transition(moved, "published")

    def test_comments_add_resolve_reopen(self):
        wf = new_workflow(now=NOW)
        wf = add_comment(wf, "wife", "ఈ అర్థం సరిచూడండి",
                         target="verses[0].tatparyam", now=NOW,
                         comment_id="c1")
        wf = add_comment(wf, "Sarat", "cover colour?", now=NOW,
                         comment_id="c2")
        self.assertEqual([c["status"] for c in wf["comments"]],
                         ["open", "open"])
        resolved = resolve_comment(wf, "c1", resolved_by="Sarat",
                                   resolution="fixed", now=NOW)
        self.assertEqual(wf["comments"][0]["status"], "open")
        comment = resolved["comments"][0]
        self.assertEqual((comment["status"], comment["resolved_by"],
                          comment["resolution"]),
                         ("resolved", "Sarat", "fixed"))
        # Resolving again is an idempotent no-op; unknown id raises.
        self.assertEqual(resolve_comment(resolved, "c1", now=NOW),
                         resolved)
        with self.assertRaises(ValueError):
            resolve_comment(resolved, "nope")
        reopened = reopen_comment(resolved, "c1")
        self.assertEqual(reopened["comments"][0]["status"], "open")
        self.assertEqual(reopened["comments"][0]["resolved_by"], "")
        with self.assertRaises(ValueError):
            add_comment(wf, "wife", "   ")
        # Bare comment lists work too and stay lists.
        comments = add_comment([], "wife", "note", now=NOW,
                               comment_id="c9")
        self.assertIsInstance(comments, list)
        self.assertEqual(resolve_comment(comments, "c9", now=NOW)
                         [0]["status"], "resolved")

    def test_open_comments_can_block_approval(self):
        wf = add_comment(new_workflow(status="review"), "wife", "check",
                         now=NOW, comment_id="c1")
        with self.assertRaises(ValueError):
            transition(wf, "approved", block_on_open_comments=True)
        wf = resolve_comment(wf, "c1", now=NOW)
        self.assertEqual(
            transition(wf, "approved",
                       block_on_open_comments=True)["status"], "approved")

    def test_workflow_summary_single_and_aggregate(self):
        wf = add_comment(new_workflow(status="review", assignee="wife"),
                         "wife", "check", now=NOW, comment_id="c1")
        summary = workflow_summary(wf)
        self.assertEqual(summary["status"], "review")
        self.assertEqual(summary["allowed_transitions"],
                         ["draft", "approved"])
        self.assertEqual(summary["comments"],
                         {"total": 1, "open": 1, "resolved": 0})
        self.assertFalse(summary["is_published"])
        aggregate = workflow_summary([
            wf, {"workflow": new_workflow(status="published")},
            "draft", new_workflow(status="published", assignee="wife")])
        self.assertEqual(aggregate["total"], 4)
        self.assertEqual(aggregate["by_status"],
                         {"draft": 1, "review": 1, "approved": 0,
                          "published": 2})
        self.assertEqual(aggregate["by_assignee"],
                         {"wife": 2, "unassigned": 2})
        self.assertEqual(aggregate["published"], 2)
        self.assertEqual(aggregate["open_comments"], 1)


ANNOTATIONS = [
    {"id": "a1", "target": "verses[0]", "field": "tatparyam",
     "author": "wife", "text": "అర్థం, \"సరిచూడండి\"\nరెండో లైన్",
     "status": "open", "created_at": NOW},
    {"target": "design.cover", "author": "Sarat", "text": "gold border",
     "status": "resolved", "created_at": NOW,
     "resolved_by": "Sarat", "resolved_at": NOW},
]


class AnnotationTests(unittest.TestCase):
    def test_json_round_trip(self):
        text = export_annotations(ANNOTATIONS, format="json")
        parsed = json.loads(text)
        self.assertEqual(parsed["version"], 1)
        back = import_annotations(text)
        self.assertEqual(back[0]["text"], ANNOTATIONS[0]["text"])
        self.assertEqual(back[1]["id"], "ann-2")  # missing id filled
        self.assertEqual(back[1]["status"], "resolved")
        self.assertEqual(import_annotations(text, format="json"), back)
        # Bare list JSON and already-parsed values are accepted.
        self.assertEqual(import_annotations(json.dumps(ANNOTATIONS)),
                         back)
        self.assertEqual(import_annotations(copy.deepcopy(ANNOTATIONS)),
                         back)

    def test_csv_round_trip_with_commas_quotes_newlines(self):
        text = export_annotations(ANNOTATIONS, format="csv")
        self.assertTrue(text.startswith(
            "id,target,field,author,text,status,created_at,"
            "resolved_by,resolved_at\n"))
        back = import_annotations(text)  # auto-detected as CSV
        self.assertEqual(back[0]["text"], ANNOTATIONS[0]["text"])
        self.assertEqual(back[0]["target"], "verses[0]")
        self.assertEqual(back[1]["resolved_by"], "Sarat")
        self.assertEqual(import_annotations(text.encode("utf-8")), back)

    def test_import_aliases_and_errors(self):
        rows = import_annotations(
            '[{"verse_id": "v1", "comment": "check", "by": "wife",'
            ' "status": "closed"},'
            ' {"path": "title", "note": "spelling",'
            '  "status": "pending"}]')
        self.assertEqual(rows[0]["target"], "v1")
        self.assertEqual(rows[0]["text"], "check")
        self.assertEqual(rows[0]["status"], "resolved")
        self.assertEqual(rows[1]["status"], "open")
        self.assertEqual(import_annotations(""), [])
        self.assertEqual(export_annotations([], "csv").count("\n"), 1)
        for bad in ('[{"text": "x", "id": "a"}, {"text": "y", "id": "a"}]',
                    '[{"text": "  "}]',
                    '[{"text": "x", "status": "maybe"}]',
                    "{not json"):
            with self.assertRaises(ValueError):
                import_annotations(bad)
        with self.assertRaises(ValueError):
            export_annotations(ANNOTATIONS, format="xml")
        with self.assertRaises(ValueError):
            import_annotations("x", format="xml")


class ChangeListTests(unittest.TestCase):
    def test_since_last_build_with_ignore(self):
        old = make_snapshot("build 1", book(), now=NOW)
        new_data = book(title="కొత్త పేరు")
        new_data["metadata"]["built_at"] = "t1"
        changes = change_list(old, new_data,
                              ignore=("metadata.built_at",))
        self.assertEqual([c["path"] for c in changes], ["fields.title"])
        self.assertIn("fields.title:", changes[0]["summary"])
        self.assertIn("->", changes[0]["summary"])
        summary = change_summary(old, new_data,
                                 ignore=("metadata.built_at",))
        self.assertTrue(summary["changed"])
        self.assertEqual(summary["counts"],
                         {"added": 0, "removed": 0, "changed": 1})
        self.assertEqual(change_list(old, old), [])
        self.assertFalse(change_summary(old, old)["changed"])

    def test_no_previous_build_reports_everything_added(self):
        changes = change_list(None, book())
        self.assertEqual({c["path"] for c in changes},
                         {"fields", "design", "metadata", "verses"})
        self.assertTrue(all(c["change"] == "added" for c in changes))
        self.assertTrue(all("added" in c["summary"] for c in changes))


if __name__ == "__main__":
    unittest.main()
